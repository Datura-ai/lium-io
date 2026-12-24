import asyncio
import json
import os
import subprocess
import time
from types import SimpleNamespace

from services import shared_uplink_probe
from services.shared_uplink_probe import DOWNLOAD_SECONDS, READY, STREAMS, parse_download, shared_uplinks

from tests.test_roce_link_probe_rounds import roce_host


def _node(uuid: str, address: str, ssh_port: int = 22, is_rented: bool = False):
    node = roce_host(uuid, "192.0.2.1", is_rented=is_rented)
    node.executor_info.address, node.executor_info.ssh_port = address, ssh_port
    node.spec["network"] = {"ema_verifyx_download_speed": 200.0}
    return node


class FakeProcess:
    """A node's container: prints READY (or fails to start), then answers after "go"."""

    def __init__(self, name: str, events: list[str], starts: bool, ready_after: float):
        self.name, self.events, self.starts, self.ready_after = name, events, starts, ready_after
        self.stdin = SimpleNamespace(write=lambda text: events.append(f"{name}:{text.strip()}"))
        self.stdout = self._lines()

    async def _lines(self):
        yield "lium_dl_net name=bridge\n"
        await asyncio.sleep(self.ready_after)
        self.events.append(f"{self.name}:{'ready' if self.starts else 'failed'}")
        if self.starts:
            yield f"{READY}\n"

    async def wait(self):
        if not self.starts:
            return SimpleNamespace(stdout="", stderr="docker: no such image")
        return SimpleNamespace(stdout="lium_uplink 60000000 100.0 112.0 \n", stderr="")

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None


class FakeSSH(FakeProcess):
    def create_process(self, command):
        return self


def _fake_nodes(monkeypatch, failing: str = "") -> list[str]:
    events: list[str] = []
    monkeypatch.setattr(
        shared_uplink_probe,
        "_connected",
        lambda info, pkey: FakeSSH(
            info.uuid, events, starts=info.uuid != failing, ready_after=0.05 if info.uuid == "b" else 0
        ),
    )
    return events


def test_only_unrented_nodes_that_share_a_24_are_measured_together():
    results = [
        _node("a", "192.0.2.1", 22),
        _node("b", "192.0.2.1", 23),
        _node("same-node-again", "192.0.2.1", 23),
        _node("c", "192.0.2.9"),
        _node("rented", "192.0.2.8", is_rented=True),
        _node("alone", "203.0.113.1"),
        _node("d", "node.example"),
        _node("e", "node.example", 23),
    ]

    groups = shared_uplinks(results)

    assert list(groups) == ["192.0.2.0/24", "node.example"]
    assert [len(nodes) for nodes in groups.values()] == [3, 2]


def test_no_download_starts_before_every_node_is_ready_and_a_failed_node_holds_nobody(monkeypatch):
    events = _fake_nodes(monkeypatch, failing="c")

    downloads = asyncio.run(
        shared_uplink_probe.measure_together([_node(uuid, "192.0.2.1") for uuid in "abc"], None)
    )

    assert set(events[:3]) == {"a:ready", "b:ready", "c:failed"}
    assert set(events[3:]) == {"a:go", "b:go"}
    assert [(d.executor_uuid, d.together_mbps, d.alone_mbps) for d in downloads] == [
        ("a", 40.0, 200.0),
        ("b", 40.0, 200.0),
        ("c", None, 200.0),
    ]
    assert downloads[2].error == "docker: no such image"


def test_an_uplink_is_measured_once_per_interval_and_logged(monkeypatch):
    events = _fake_nodes(monkeypatch)
    logged: list[dict] = []
    monkeypatch.setattr(shared_uplink_probe.asyncssh, "import_private_key", lambda key: None)
    monkeypatch.setattr(shared_uplink_probe, "get_extra_info", lambda extra: extra)
    monkeypatch.setattr(shared_uplink_probe, "_m", lambda message, extra: logged.append({"message": message, **extra}))
    keys: set[str] = set()

    class FakeRedis:
        async def set(self, key, value, ex, nx):
            if key in keys:
                return False
            keys.add(key)
            return True

    results = [_node("a", "192.0.2.1", 22), _node("b", "192.0.2.1", 23), _node("r", "192.0.2.7", is_rented=True)]
    for _ in range(2):
        asyncio.run(
            shared_uplink_probe.probe_and_log(results, "key", {}, time.monotonic(), FakeRedis(), "miner")
        )

    assert events.count("a:go") == events.count("b:go") == 1
    [line] = logged
    assert line["message"] == "SHARED_UPLINK_DOWNLOAD"
    assert (line["nodes_measured"], line["nodes_rented"], line["nodes_under_floor"]) == (2, 1, 2)
    assert line["total_mbps"] == 80.0
    json.dumps(line)


def _run_script(tmp_path, wget: str, stdin: str) -> str:
    stub = tmp_path / "wget"
    stub.write_text(f"#!/bin/sh\n{wget}\n")
    stub.chmod(0o755)
    return subprocess.run(
        ["sh", "-c", shared_uplink_probe._SCRIPT.replace("/tmp/", f"{tmp_path}/")],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=DOWNLOAD_SECONDS + 5,
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
    ).stdout


def test_the_script_adds_up_its_streams(tmp_path):
    lines = _run_script(tmp_path, "sleep 0.5; head -c 1000000 /dev/zero", "go\n")

    assert lines.splitlines()[0] == READY
    assert lines.splitlines()[1].split()[1] == str(STREAMS * 1000000)
    mbps, error = parse_download(lines)
    assert 0 < mbps <= STREAMS * 8 / 0.5 and error is None


def test_the_script_reports_why_nothing_came(tmp_path):
    lines = _run_script(tmp_path, "echo 'wget: bad address' >&2; exit 1", "go\n")

    mbps, error = parse_download(lines)
    assert mbps is None and "bad address" in error


def test_the_script_downloads_nothing_when_the_session_is_lost(tmp_path):
    assert _run_script(tmp_path, "head -c 1000000 /dev/zero", "").splitlines() == [READY]
