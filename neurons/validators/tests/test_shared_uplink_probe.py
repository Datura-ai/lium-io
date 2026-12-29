import asyncio
import contextlib
import json
import os
import subprocess
import time
from collections import defaultdict
from types import SimpleNamespace

import pytest
from redis.exceptions import LockError
from services import shared_uplink_probe
from services.redis_service import create_started_at_key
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

    def close(self):
        self.events.append(f"{self.name}:close")

    async def wait_closed(self):
        await asyncio.sleep(0.05)
        self.events.append(f"{self.name}:closed")


class FakeSSH(FakeProcess):
    async def create_process(self, command):
        return self

    def is_closed(self):
        return False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None


@contextlib.asynccontextmanager
async def _all(ready):
    yield {}


class FakeLock:
    def __init__(self, locked: set[str], name: str):
        self.locked, self.name, self.is_mine = locked, name, False

    async def acquire(self, blocking: bool) -> bool:
        assert not blocking
        self.is_mine = self.name not in self.locked
        self.locked.add(self.name)
        return self.is_mine

    async def release(self) -> None:
        if not self.is_mine:
            raise LockError("not mine")
        self.locked.remove(self.name)


class FakeRedis:
    """`rented_at_read`: node -> the read of its rental marks from which it shows as rented."""

    def __init__(self, rented_at_read: dict[str, int] | None = None, set=None, locked: str = ""):
        self.rented_at_read, self.reads, self.keys = rented_at_read or {}, defaultdict(int), []
        self.locked, self.filler_create_on = {*locked}, ""
        if set:
            self.set = set

    def executor_create_lock(self, executor_id, ttl_seconds):
        return FakeLock(self.locked, executor_id)

    async def delete(self, key):
        if key in self.keys:
            self.keys.remove(key)

    async def get_pending_pods(self, miner_hotkey, executor_id):
        self.reads[executor_id] += 1
        return [{"pod_id": "filler"}] if executor_id == self.filler_create_on else []

    async def get(self, key):
        if key in self.keys:
            return b"1"
        for name, read in self.rented_at_read.items():
            if key == create_started_at_key("miner", name) and self.reads[name] >= read:
                return b"1.0"
        return None

    async def set(self, key, *_, **__):
        self.keys.append(key)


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
        shared_uplink_probe.measure_together([_node(uuid, "192.0.2.1") for uuid in "abc"], None, _all)
    )

    assert max(events.index("a:ready"), events.index("b:ready")) < min(events.index("a:go"), events.index("b:go"))
    assert "c:go" not in events
    assert [(d.executor_uuid, d.together_mbps, d.alone_mbps) for d in downloads] == [
        ("a", 40.0, 200.0),
        ("b", 40.0, 200.0),
        ("c", None, 200.0),
    ]
    assert downloads[2].error == "docker: no such image"


def _two_uplinks():
    return [_node(uuid, address) for uuid, address in zip("abcd", ("192.0.2.1", "192.0.2.2", "203.0.113.1", "203.0.113.2"))]


def _probe(monkeypatch, results, redis, budget: float = 100) -> None:
    monkeypatch.setattr(shared_uplink_probe.asyncssh, "import_private_key", lambda key: None)
    monkeypatch.setattr(shared_uplink_probe, "budget_left_for_probe", lambda job_started_at: budget)
    asyncio.run(
        shared_uplink_probe.probe_and_log(results, "key", {}, 0, redis, "miner")
    )


def test_a_redis_error_on_one_uplink_leaves_the_other_to_finish_before_the_return(monkeypatch):
    events = _fake_nodes(monkeypatch)

    async def redis_set(key, *_, **__):
        if "203.0.113" in key:
            await asyncio.sleep(0.08)  # the other uplink has started
            raise ConnectionError("redis")
        return True

    _probe(monkeypatch, _two_uplinks(), FakeRedis(set=redis_set))

    assert {"a:go", "b:go", "a:closed", "b:closed"} <= set(events)
    assert {"c:closed", "d:closed"} <= set(events) and not {"c:go", "d:go"} & set(events)


@pytest.mark.parametrize("stage", ["_lines", "wait"], ids=["preparing", "downloading"])
def test_a_probe_out_of_budget_returns_only_after_every_session_has_closed(monkeypatch, stage):
    events = _fake_nodes(monkeypatch)
    monkeypatch.setattr(shared_uplink_probe, "UPLINK_SECONDS", 0)

    async def never_ends(self):
        await asyncio.sleep(60)

    async def never_ready(self):
        await asyncio.sleep(60)
        yield ""

    monkeypatch.setattr(FakeProcess, stage, never_ready if stage == "_lines" else never_ends)
    _probe(monkeypatch, _two_uplinks(), FakeRedis(), budget=0.1)

    assert {event for event in events if event.endswith(":closed")} == {f"{name}:closed" for name in "abcd"}


def test_a_dead_node_holds_neither_the_start_nor_the_return(monkeypatch):
    events = _fake_nodes(monkeypatch, failing="c")
    monkeypatch.setattr(shared_uplink_probe, "CLOSE_TIMEOUT_SECONDS", 0.5)

    async def never_answers(self):
        await asyncio.sleep(0 if self.starts else 60)

    monkeypatch.setattr(FakeProcess, "wait_closed", never_answers)
    monkeypatch.setattr(shared_uplink_probe, "NODE_TIMEOUT_SECONDS", 0.4)

    downloads = asyncio.run(shared_uplink_probe.measure_together(_two_uplinks(), None, _all))

    assert "a:go" in events
    assert [d.together_mbps for d in downloads] == [40.0, 40.0, None, 40.0]


def test_an_uplink_is_measured_once_per_interval_and_logged(monkeypatch):
    events = _fake_nodes(monkeypatch)
    logged: list[dict] = []
    monkeypatch.setattr(shared_uplink_probe.asyncssh, "import_private_key", lambda key: None)
    monkeypatch.setattr(shared_uplink_probe, "get_extra_info", lambda extra: extra)
    monkeypatch.setattr(shared_uplink_probe, "_m", lambda message, extra: logged.append({"message": message, **extra}))
    redis = FakeRedis()
    results = [_node("a", "192.0.2.1", 22), _node("b", "192.0.2.1", 23), _node("r", "192.0.2.7", is_rented=True)]
    for _ in range(2):
        asyncio.run(
            shared_uplink_probe.probe_and_log(results, "key", {}, time.monotonic(), redis, "miner")
        )

    assert events.count("a:go") == events.count("b:go") == 1
    [line] = logged
    assert line["message"] == "SHARED_UPLINK_DOWNLOAD"
    assert (line["nodes_measured"], line["nodes_rented"], line["nodes_under_floor"]) == (2, 1, 2)
    assert line["total_mbps"] == 80.0
    json.dumps(line)


def test_a_node_rented_since_the_cycle_started_downloads_nothing(monkeypatch):
    events = _fake_nodes(monkeypatch)
    results = [_node(uuid, "192.0.2.1", port) for port, uuid in enumerate("abcd")]

    # c before its group starts, d while the group gets ready
    _probe(monkeypatch, results, FakeRedis({"c": 1, "d": 2}))

    assert {event for event in events if event.endswith(":go")} == {"a:go", "b:go"}
    assert not any(event.startswith("c") for event in events) and "d:closed" in events


@pytest.mark.parametrize(
    "rented_at_read, failing", [({"b": 1}, ""), ({"b": 2}, ""), ({}, "b")], ids=["rented", "rented-late", "failed"]
)
def test_one_node_left_downloads_nothing_and_keeps_the_interval_for_a_later_cycle(monkeypatch, rented_at_read, failing):
    results = [_node("a", "192.0.2.1"), _node("b", "192.0.2.2")]
    redis = FakeRedis(rented_at_read)
    events = _fake_nodes(monkeypatch, failing)

    _probe(monkeypatch, results, redis)
    assert not any(event.endswith(":go") for event in events) and redis.keys == []

    redis.rented_at_read = {}
    events = _fake_nodes(monkeypatch)
    _probe(monkeypatch, results, redis)
    assert {"a:go", "b:go"} <= set(events) and len(redis.keys) == 1


def test_a_node_rented_during_the_interval_write_downloads_nothing(monkeypatch):
    events, redis = _fake_nodes(monkeypatch), FakeRedis()

    async def rented_meanwhile(key, *_, **__):
        redis.keys.append(key)
        redis.rented_at_read = {"b": 0}

    redis.set = rented_meanwhile
    _probe(monkeypatch, [_node("a", "192.0.2.1"), _node("b", "192.0.2.2")], redis)

    assert not any(event.endswith(":go") for event in events) and redis.keys == []


def test_the_downloads_start_under_the_create_locks_and_a_node_whose_lock_is_held_is_left_out(monkeypatch):
    redis = FakeRedis(locked="c")
    events = _fake_nodes(monkeypatch)
    held_at_start = []
    release = FakeLock.release

    async def release_after_the_start(lock):
        await asyncio.sleep(0.01)
        held_at_start.append(({"a:go", "b:go"} <= set(events), lock.name))
        await release(lock)

    monkeypatch.setattr(FakeLock, "release", release_after_the_start)
    _probe(monkeypatch, [_node(uuid, "192.0.2.1", port) for port, uuid in enumerate("abc")], redis)

    assert {(True, "a"), (True, "b")} <= set(held_at_start)
    assert "c:go" not in events and redis.locked == {"c"}


def test_every_node_left_out_is_logged_with_its_reason(monkeypatch):
    logged: list[dict] = []
    _fake_nodes(monkeypatch)
    monkeypatch.setattr(shared_uplink_probe, "get_extra_info", lambda extra: extra)
    monkeypatch.setattr(shared_uplink_probe, "_m", lambda message, extra: logged.append(extra))
    redis = FakeRedis({"d": 1, "e": 2}, locked="c")
    redis.filler_create_on = "f"

    _probe(monkeypatch, [_node(uuid, "192.0.2.1", port) for port, uuid in enumerate("abcdef")], redis)

    [line] = logged
    errors = {node["executor_uuid"]: node["error"] for node in line["nodes"]}
    assert errors == {
        "a": None,
        "b": None,
        "c": "create lock held",
        "d": "rented",
        "e": "rented",
        "f": "another create or GPU operation runs",
    }
    assert (line["nodes_measured"], line["nodes_rented"]) == (2, 2)


def test_a_group_with_one_free_node_is_logged_with_the_reasons(monkeypatch):
    logged: list[dict] = []
    events = _fake_nodes(monkeypatch)
    monkeypatch.setattr(shared_uplink_probe, "get_extra_info", lambda extra: extra)
    monkeypatch.setattr(shared_uplink_probe, "_m", lambda message, extra: logged.append(extra))

    _probe(monkeypatch, [_node("a", "192.0.2.1"), _node("b", "192.0.2.2")], FakeRedis({"b": 1}))

    [line] = logged
    assert events == [] and "{'b': 'rented'}" in line["error"]


def _run_script(tmp_path, wget: str, stdin: str, lose_session_after: float | None = None) -> str:
    stub = tmp_path / "wget"
    stub.write_text(f"#!/bin/sh\n{wget}\n")
    stub.chmod(0o755)
    script = subprocess.Popen(
        ["sh", "-c", shared_uplink_probe._SCRIPT.replace("/tmp/", f"{tmp_path}/")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
    )
    script.stdin.write(stdin)
    script.stdin.flush()
    if lose_session_after is None:
        script.wait(timeout=DOWNLOAD_SECONDS + 5)
    else:
        time.sleep(lose_session_after)
        script.stdin.close()
        script.wait(timeout=2)
        script.stdin = None
    return script.communicate(timeout=DOWNLOAD_SECONDS + 5)[0]


def test_the_script_adds_up_its_streams(tmp_path):
    lines = _run_script(tmp_path, "sleep 0.5; head -c 1000000 /dev/zero", "go\n")

    assert lines.splitlines()[0] == READY
    assert lines.splitlines()[1].split()[1] == str(STREAMS * 1000000)
    mbps, error = parse_download(lines)
    assert 0 < mbps <= STREAMS * 8 / 0.5 and error is None


def test_a_stream_asks_for_a_file_that_fits_its_cap():
    # 64-8bits.tflite is 125,162,496 bytes at this revision; a larger file overshoots what `head -c` counts.
    assert shared_uplink_probe._DOWNLOAD_URL.endswith("/64-8bits.tflite") and 125_162_496 <= shared_uplink_probe.STREAM_CAP_BYTES
    assert shared_uplink_probe._DOWNLOAD_URL in shared_uplink_probe._SCRIPT


def test_the_script_reports_why_nothing_came(tmp_path):
    lines = _run_script(tmp_path, "echo 'wget: bad address' >&2; exit 1", "go\n")

    mbps, error = parse_download(lines)
    assert mbps is None and "bad address" in error


def test_the_script_downloads_nothing_when_the_session_is_lost(tmp_path):
    lines = _run_script(tmp_path, "head -c 1000000 /dev/zero", "", lose_session_after=0)

    assert lines.splitlines() == [READY]


def test_the_script_ends_when_the_session_is_lost_during_the_download(tmp_path):
    lines = _run_script(tmp_path, "sleep 5", "go\n", lose_session_after=0.5)

    assert lines.splitlines() == [READY]


def test_a_lost_session_gets_time_to_stop_its_container_before_the_return(monkeypatch):
    _fake_nodes(monkeypatch)
    monkeypatch.setattr(FakeSSH, "is_closed", lambda self: True)
    monkeypatch.setattr(shared_uplink_probe, "STOP_SECONDS", 0.3)

    began = time.monotonic()
    asyncio.run(shared_uplink_probe.measure_together([_node("a", "192.0.2.1")], None, _all))

    assert time.monotonic() - began >= 0.3
