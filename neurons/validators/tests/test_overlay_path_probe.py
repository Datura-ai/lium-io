import asyncio
import subprocess
import time
from types import SimpleNamespace

import pytest
from services import overlay_path_probe
from services.const import LIUM_INFRA_CONTAINER_PREFIXES
from services.overlay_path_probe import OverlayPath

from tests.test_roce_link_probe_rounds import roce_host


class FakeSSH:
    def __init__(self, client_output: str = "", server_exit_status: int = 0):
        self.commands: list[str] = []
        self.client_output = client_output
        self.server_exit_status = server_exit_status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return None

    async def run(self, command, check, timeout):
        self.commands.append(command)
        if "/proc/1/net/udp" in command:
            return SimpleNamespace(stdout="free\n", stderr="", exit_status=0)
        if " run --rm -d " in command:
            return SimpleNamespace(stdout="id\n", stderr="", exit_status=self.server_exit_status)
        if " run --rm " in command:
            return SimpleNamespace(stdout=self.client_output, stderr="", exit_status=0)
        return SimpleNamespace(stdout="", stderr="", exit_status=0)


def _probe(monkeypatch, server: FakeSSH, client: FakeSSH) -> OverlayPath:
    connections = {"a": server, "b": client}
    monkeypatch.setattr(overlay_path_probe, "_connected", lambda info, pkey: connections[info.uuid])
    return asyncio.run(
        overlay_path_probe._probe_pair(roce_host("a", "10.0.1.1"), roce_host("b", "10.0.1.2"), "10.0.1.1", None)
    )


@pytest.mark.parametrize("replies", [0, 5])
def test_the_replies_the_client_counted_are_reported(monkeypatch, replies):
    path = _probe(monkeypatch, FakeSSH(), FakeSSH(client_output=f"replies={replies}\n"))

    assert path.replies == replies


def test_a_server_container_that_did_not_start_says_nothing_of_the_path(monkeypatch):
    path = _probe(monkeypatch, FakeSSH(server_exit_status=125), FakeSSH(client_output="replies=0\n"))

    assert path.replies is None


def test_both_containers_end_by_themselves_and_none_takes_the_overlay_port(monkeypatch):
    server, client = FakeSSH(), FakeSSH(client_output="replies=5\n")

    _probe(monkeypatch, server, client)

    assert server.commands[-1] == overlay_path_probe._REMOVE_CONTAINER
    for ssh in (server, client):
        [run] = [command for command in ssh.commands if " run --rm " in command]
        assert "--entrypoint timeout" in run and "51820" not in run


def test_the_container_name_is_excused_by_the_provider_load_gate():
    assert overlay_path_probe.OVERLAY_PROBE_CONTAINER_NAME.startswith(LIUM_INFRA_CONTAINER_PREFIXES)


@pytest.mark.parametrize("local_address, state", [("00000000:CA6C", "busy"), ("00000000:0035", "free")])
def test_the_overlay_port_state_comes_from_the_local_address(tmp_path, local_address, state):
    table = tmp_path / "udp"
    table.write_text(f"  sl  local_address rem_address\n  1: {local_address} 00000000:CA6C 07\n")
    awk = "awk" + overlay_path_probe._OVERLAY_PORT_STATE.split("|| awk", 1)[1]

    completed = subprocess.run(
        awk.replace("/proc/1/net/udp6", "/dev/null").replace("/proc/1/net/udp", str(table)),
        shell=True, capture_output=True, text=True,
    )

    assert completed.stdout.strip() == state


@pytest.mark.asyncio
async def test_each_host_meets_two_peers_and_the_specs_stay_unchanged(monkeypatch):
    hosts = [roce_host(f"h{index}", f"10.0.1.{index + 1}") for index in range(6)]
    probed: list[str] = []

    async def probe(server, client, server_address, pkey):
        probed.extend([server.executor_info.uuid, client.executor_info.uuid])
        raise OSError("unreachable")

    monkeypatch.setattr(overlay_path_probe, "_probe_pair", probe)
    monkeypatch.setattr(overlay_path_probe.asyncssh, "import_private_key", lambda key: None)

    await overlay_path_probe.probe_and_log(hosts, "key", {}, time.monotonic())

    assert sorted(probed) == sorted([host.executor_info.uuid for host in hosts] * 2)
    assert all(set(host.spec) == {"infiniband_ports"} for host in hosts)


@pytest.mark.asyncio
async def test_no_probe_when_the_cycle_has_no_time_left(monkeypatch):
    hosts = [roce_host("a", "10.0.1.1"), roce_host("b", "10.0.1.2")]
    monkeypatch.setattr(overlay_path_probe, "budget_left_for_probe", lambda started: 5.0)
    monkeypatch.setattr(overlay_path_probe, "_probe_every_round", lambda *_: pytest.fail("probed"))

    await overlay_path_probe.probe_and_log(hosts, "key", {}, 0.0)
