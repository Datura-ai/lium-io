import asyncio
import shlex
import socket
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from itertools import combinations
from types import SimpleNamespace

import pytest
from datura.requests.miner_requests import ExecutorSSHInfo
from services import roce_link_probe
from services.task.models import JobResult


def roce_host(uuid: str, roce_address: str, is_rented: bool = False) -> JobResult:
    return JobResult(
        executor_info=ExecutorSSHInfo(
            uuid=uuid,
            address="192.0.2.1",
            port=8080,
            ssh_username="root",
            ssh_port=22,
            python_path="/usr/bin/python3",
            root_dir="/tmp",
        ),
        score=0,
        job_score=0,
        job_batch_id="batch",
        log_status="info",
        log_text="",
        is_rented=is_rented,
        spec={
            "infiniband_ports": [
                {"link_layer": "Ethernet", "state": "4: ACTIVE", "gids": [f"::ffff:{roce_address}"]}
            ]
        },
    )


def uuids_of(pair: tuple[JobResult, JobResult]) -> frozenset[str]:
    return frozenset(host.executor_info.uuid for host in pair)


def twelve_host_segment_and_a_two_host_segment() -> list[JobResult]:
    large_segment = [roce_host(f"large-{index}", f"10.0.1.{index + 1}") for index in range(12)]
    small_segment = [roce_host("small-a", "10.0.2.1"), roce_host("small-b", "10.0.2.2")]
    return large_segment + small_segment


def test_every_pair_of_a_segment_is_scheduled_once_and_no_host_twice_in_one_round():
    hosts = twelve_host_segment_and_a_two_host_segment()

    rounds = roce_link_probe.rounds_to_measure(hosts)

    scheduled = [uuids_of(pair) for one_round in rounds for pair in one_round]
    large_uuids = [host.executor_info.uuid for host in hosts[:12]]
    expected = {frozenset(pair) for pair in combinations(large_uuids, 2)} | {frozenset({"small-a", "small-b"})}
    assert len(scheduled) == len(expected) == 67
    assert set(scheduled) == expected
    for one_round in rounds:
        hosts_in_round = [uuid for pair in one_round for uuid in uuids_of(pair)]
        assert len(hosts_in_round) == len(set(hosts_in_round))
    # 12 hosts need 11 rounds; the second segment adds none.
    assert len(rounds) == 11


def test_a_small_segment_is_in_the_first_round_next_to_a_large_one():
    rounds = roce_link_probe.rounds_to_measure(twelve_host_segment_and_a_two_host_segment())

    assert frozenset({"small-a", "small-b"}) in [uuids_of(pair) for pair in rounds[0]]


def test_an_odd_segment_and_a_rented_host():
    hosts = [roce_host(uuid, f"10.0.1.{index + 1}") for index, uuid in enumerate("abc")]
    hosts.append(roce_host("rented", "10.0.1.9", is_rented=True))

    rounds = roce_link_probe.rounds_to_measure(hosts)

    assert [len(one_round) for one_round in rounds] == [1, 1, 1]
    assert {uuids_of(pair) for one_round in rounds for pair in one_round} == {
        frozenset("ab"),
        frozenset("ac"),
        frozenset("bc"),
    }


@pytest.mark.asyncio
async def test_pairs_of_one_round_run_together_and_a_host_is_never_in_two_probes(monkeypatch):
    hosts = twelve_host_segment_and_a_two_host_segment()
    busy: set[str] = set()
    most_pairs_at_once = 0
    finished: list[frozenset[str]] = []

    async def measure(server, client, key, log_extra):
        nonlocal most_pairs_at_once
        pair = uuids_of((server, client))
        assert not (busy & pair), "a host is in two probes at once"
        busy.update(pair)
        most_pairs_at_once = max(most_pairs_at_once, len(busy) // 2)
        await asyncio.sleep(0.01)
        busy.difference_update(pair)
        finished.append(pair)
        return 9.0

    monkeypatch.setattr(roce_link_probe, "_measure_pair", measure)

    await roce_link_probe.measure_and_attach(hosts, "key", {}, time.monotonic())

    assert most_pairs_at_once == 7
    # The small segment does not wait for the 66 pairs of the large one.
    assert finished.index(frozenset({"small-a", "small-b"})) < 7
    for host in hosts[:12]:
        assert len(host.spec["roce_link_measurements"]) == 11
    assert [entry["peer_executor_uuid"] for entry in hosts[12].spec["roce_link_measurements"]] == ["small-b"]


@pytest.mark.asyncio
async def test_no_more_pairs_run_at_once_than_the_limit(monkeypatch):
    hosts = twelve_host_segment_and_a_two_host_segment()
    running = 0
    most_pairs_at_once = 0

    async def measure(server, client, key, log_extra):
        nonlocal running, most_pairs_at_once
        running += 1
        most_pairs_at_once = max(most_pairs_at_once, running)
        await asyncio.sleep(0.01)
        running -= 1
        return 9.0

    monkeypatch.setattr(roce_link_probe, "_measure_pair", measure)
    monkeypatch.setattr(roce_link_probe, "PROBE_CONCURRENT_PAIRS", 3)

    await roce_link_probe.measure_and_attach(hosts, "key", {}, time.monotonic())

    assert most_pairs_at_once == 3
    assert all(len(host.spec["roce_link_measurements"]) == 11 for host in hosts[:12])


BANDWIDTH_ROW = " 65536      1000             9.52               9.41                0.017\n"


class FakeHost:
    """One host's SSH session: every command is recorded, the two probe runs answer as told."""

    def __init__(self, bandwidth: str = BANDWIDTH_ROW, overlay_exit_status: int = 0):
        self.commands: list[str] = []
        self.bandwidth = bandwidth
        self.overlay_exit_status = overlay_exit_status

    @property
    def overlay_commands(self) -> list[str]:
        return [command for command in self.commands if "-p 51820:51820/udp" in command]

    async def run(self, command: str, **kwargs) -> SimpleNamespace:
        self.commands.append(command)
        if command in self.overlay_commands:
            return SimpleNamespace(exit_status=self.overlay_exit_status, stdout="", stderr="overlay stderr")
        return SimpleNamespace(exit_status=0, stdout=self.bandwidth, stderr="")


async def measured_pair(monkeypatch, server_ssh: FakeHost, client_ssh: FakeHost) -> list[float | None]:
    hosts = [roce_host("server", "192.0.2.1"), roce_host("client", "192.0.2.2")]

    @asynccontextmanager
    async def connected(executor_info, pkey):
        yield {"server": server_ssh, "client": client_ssh}[executor_info.uuid]

    monkeypatch.setattr(roce_link_probe, "_connected", connected)
    monkeypatch.setattr(roce_link_probe.asyncssh, "import_private_key", lambda key: key)

    await roce_link_probe.measure_and_attach(hosts, "key", {}, time.monotonic())

    return [host.spec["roce_link_measurements"][0]["gigabits_per_second"] for host in hosts]


@pytest.mark.asyncio
async def test_a_pair_whose_overlay_port_carries_keeps_its_bandwidth(monkeypatch):
    server_ssh, client_ssh = FakeHost(), FakeHost()

    gigabits = await measured_pair(monkeypatch, server_ssh, client_ssh)

    assert gigabits == [9.41, 9.41]
    [server_command], [client_command] = server_ssh.overlay_commands, client_ssh.overlay_commands
    # Each side talks to the other's card address, and listens for the token the other one sends.
    server_arguments, client_arguments = shlex.split(server_command)[-5:], shlex.split(client_command)[-5:]
    assert (server_arguments[0], client_arguments[0]) == ("192.0.2.2", "192.0.2.1")
    server_token, client_token = server_arguments[3:]
    assert client_arguments[3:] == [client_token, server_token]
    # A cluster pod sits on a bridge, so a probe on the host network would prove nothing.
    assert "--network host" not in server_command + client_command


@pytest.mark.parametrize("server_status, client_status", [(125, 1), (0, 1), (1, 0)])
@pytest.mark.asyncio
async def test_a_pair_whose_overlay_port_does_not_carry_is_not_proven(monkeypatch, server_status, client_status):
    server_ssh = FakeHost(overlay_exit_status=server_status)
    client_ssh = FakeHost(overlay_exit_status=client_status)

    gigabits = await measured_pair(monkeypatch, server_ssh, client_ssh)

    assert gigabits == [None, None]
    assert server_ssh.commands[-1].startswith("docker rm -f lium_roce_probe")


@pytest.mark.asyncio
async def test_the_overlay_is_not_tried_on_a_pair_without_rdma(monkeypatch):
    server_ssh, client_ssh = FakeHost(), FakeHost(bandwidth="Couldn't connect to 192.0.2.1:18515\n")

    gigabits = await measured_pair(monkeypatch, server_ssh, client_ssh)

    assert gigabits == [None, None]
    assert server_ssh.overlay_commands == client_ssh.overlay_commands == []


@pytest.mark.parametrize("peer_token, reached", [("own", True), ("other", False)])
def test_the_overlay_script_needs_the_peers_own_token(peer_token, reached):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as free:
        free.bind(("", 0))
        port = free.getsockname()[1]

    # Sent to itself over loopback, so what arrives is its own token.
    run = subprocess.run(
        [sys.executable, "-c", roce_link_probe.OVERLAY_PROBE_SCRIPT, "127.0.0.1", str(port), "0.5", "own", peer_token],
        capture_output=True,
        text=True,
    )

    assert (run.returncode == 0) is reached
    assert ("nothing arrived from the peer" in run.stderr) is not reached


def test_the_overlay_script_fails_on_a_port_another_process_holds():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as holder:
        holder.bind(("", 0))
        port = holder.getsockname()[1]

        run = subprocess.run(
            [sys.executable, "-c", roce_link_probe.OVERLAY_PROBE_SCRIPT, "127.0.0.1", str(port), "0.5", "own", "own"],
            capture_output=True,
            text=True,
        )

    assert run.returncode != 0
    assert "Address already in use" in run.stderr
