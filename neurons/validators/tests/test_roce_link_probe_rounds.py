import asyncio
import os
import shlex
import subprocess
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


def test_a_host_with_several_rails_is_dialled_at_the_address_a_rent_dials():
    host = roce_host("a", "10.0.1.9")
    host.spec["infiniband_ports"] += roce_host("a", "10.0.1.10").spec["infiniband_ports"]

    assert roce_link_probe.roce_fabric_host_of(host).roce_address == "10.0.1.10"  # the lowest as text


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


@pytest.mark.parametrize(
    ("command", "queue_pairs", "address"),
    [
        (roce_link_probe._server_command("probe-image", 4), "4", ""),
        (roce_link_probe._client_command("probe-image", "192.0.2.2", 1), "1", " 192.0.2.2"),
    ],
    ids=["server", "client"],
)
def test_both_sides_measure_the_first_rail_with_the_given_queue_pairs(tmp_path, command, queue_pairs, address):
    for name, script in {
        "python3": "echo NCCL_IB_HCA==mlx5_2:1,mlx5_3:1; echo NCCL_IB_GID_INDEX=3",
        "ib_write_bw": 'echo "$@"',
    }.items():
        path = tmp_path / name
        path.write_text(f"#!/bin/sh\n{script}\n")
        path.chmod(0o700)
    argv = shlex.split(command)
    script_arguments = argv[argv.index("-c") :]
    probe = subprocess.run(
        ["bash", *script_arguments],
        env={"PATH": f"{tmp_path}:{os.environ['PATH']}"},
        check=True,
        capture_output=True,
        text=True,
    )
    assert probe.stdout.strip() == f"-d mlx5_2 -i 1 -x 3 -p 18515 -n 1000 -q {queue_pairs} --report_gbits{address}"


def test_the_rate_of_a_run_with_four_queue_pairs_is_read():
    # printed by two bonded hosts, two 25 Gb/s cables each
    output = " 65536      4000             46.25              46.23  \t\t   0.088183\n"
    assert roce_link_probe.measured_gigabits_per_second(output) == 46.23


def failed_run(writes_finished: int, status: int = 12) -> str:
    return (
        " Completion with error at client\n Failed status "
        f"{status}: wr_id 0 syndrom 0x10008\n"
        f"scnt=512, ccnt={writes_finished}\n Failed to complete run_iter_bw function successfully\n"
    )


ONE_QUEUE_PAIR_ROW = " 65536      1000             23.13              23.12              0.044098\n"


@pytest.mark.parametrize(
    ("first_run_errors", "gigabits", "queue_pairs_run"),
    [
        (failed_run(writes_finished=3000), 23.12, ["4", "1"]),
        (failed_run(writes_finished=0), None, ["4"]),
        (failed_run(writes_finished=3000, status=10), 23.12, ["4", "1"]),
        ("Unable to create QP.\n Couldn't create IB resources", 23.12, ["4", "1"]),
        ("Couldn't connect to 192.0.2.1:18515", None, ["4"]),
    ],
    ids=["one bad cable", "nothing arrives", "another error", "no queue pair", "no connection"],
)
@pytest.mark.asyncio
async def test_a_pair_without_a_rate_on_a_live_link_is_measured_with_one_queue_pair(
    monkeypatch, first_run_errors, gigabits, queue_pairs_run
):
    commands: dict[str, list[str]] = {"server": [], "client": []}

    @asynccontextmanager
    async def connected(executor_info, pkey):
        async def run(command, **kwargs):
            commands[executor_info.uuid].append(command)
            if executor_info.uuid == "client" and len(commands["client"]) == 2:
                return SimpleNamespace(stdout=ONE_QUEUE_PAIR_ROW, stderr="")
            return SimpleNamespace(stdout="", stderr=first_run_errors)

        yield SimpleNamespace(run=run)

    monkeypatch.setattr(roce_link_probe, "_connected", connected)
    monkeypatch.setattr(roce_link_probe.asyncssh, "import_private_key", lambda key: key)
    hosts = [roce_host("server", "192.0.2.1"), roce_host("client", "192.0.2.2")]

    await roce_link_probe.measure_and_attach(hosts, "key", {}, time.monotonic())

    assert [host.spec["roce_link_measurements"][0]["gigabits_per_second"] for host in hosts] == [gigabits, gigabits]
    assert [shlex.split(command)[-2] for command in commands["client"]] == queue_pairs_run
    *server_runs, cleanup = commands["server"]
    # each run needs a server of its own: the first one ends with its client
    assert [shlex.split(command)[-1] for command in server_runs] == queue_pairs_run
    assert cleanup.startswith("docker rm -f")


def test_a_new_server_waits_until_docker_has_removed_the_ended_one(tmp_path):
    # `docker inspect` finds the ended container twice, then it is gone
    docker = tmp_path / "docker"
    docker.write_text(
        '#!/bin/sh\necho "$1" >> calls\n'
        '[ "$1" != inspect ] || [ "$(grep -c inspect calls)" -le 2 ]\n'
    )
    docker.chmod(0o700)

    subprocess.run(
        ["sh", "-c", roce_link_probe._server_command("probe-image", 1)],
        cwd=tmp_path,
        env={"PATH": f"{tmp_path}:{os.environ['PATH']}"},
        check=True,
    )

    assert (tmp_path / "calls").read_text().split() == ["rm", "inspect", "inspect", "inspect", "run"]


@pytest.mark.parametrize(
    ("server_arch", "client_arch"),
    [("aarch64", "aarch64"), ("x86_64", "x86_64"), (None, None), ("aarch64", "x86_64"), ("x86_64", "aarch64")],
)
def test_each_side_runs_the_probe_built_for_its_cpu(monkeypatch, server_arch, client_arch):
    # prod 21-23 Dec 2026: all 785 runs on GB10 failed with "no matching manifest for linux/arm64/v8"
    server, client = roce_host("a", "10.0.1.1"), roce_host("b", "10.0.1.2")
    server.spec["machine_arch"], client.spec["machine_arch"] = server_arch, client_arch
    commands: list[str] = []

    class RecordingSSH:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def run(self, command, check, timeout):
            commands.append(command)
            return SimpleNamespace(stdout="", stderr="", exit_status=0)

    monkeypatch.setattr(roce_link_probe, "_connected", lambda info, pkey: RecordingSSH())
    monkeypatch.setattr(roce_link_probe.asyncssh, "import_private_key", lambda key: None)

    asyncio.run(roce_link_probe._measure_pair(server, client, "key", {}))

    runs = [command for command in commands if "docker run" in command]
    assert len(runs) == 4  # four queue pairs, then one
    for command, arch in zip(runs, (server_arch, client_arch) * 2):
        tag = "0.0.2-arm64" if arch == "aarch64" else "0.0.1"
        assert f" daturaai/lium-rdma-probe:{tag} " in command


def test_a_pair_both_hosts_already_carry_is_not_measured_again():
    a, b, c = (roce_host(uuid, f"10.0.1.{index + 1}") for index, uuid in enumerate("abc"))
    measurement = {"gigabits_per_second": 9.0, "peer_address": "", "measured_at": ""}
    a.spec["roce_link_measurements"] = [{**measurement, "peer_executor_uuid": "b"}]
    b.spec["roce_link_measurements"] = [{**measurement, "peer_executor_uuid": "a"}]
    # one side only: the other host's result was replaced after the measurement, so measure again
    c.spec["roce_link_measurements"] = [{**measurement, "peer_executor_uuid": "a"}]

    rounds = roce_link_probe._rounds_not_measured_yet([a, b, c])

    assert {uuids_of(pair) for one_round in rounds for pair in one_round} == {frozenset("ac"), frozenset("bc")}
    assert all(rounds)


@pytest.mark.asyncio
@pytest.mark.parametrize("seconds_left, seconds_for_links", [(300.0, 180.0), (220.0, 180.0), (180.0, 140.0), (25.0, 20.0)])
async def test_the_link_sweep_leaves_time_for_the_overlay_probe(monkeypatch, seconds_left, seconds_for_links):
    timeouts: list[float] = []

    async def wait_for(sweep, timeout):
        sweep.close()
        timeouts.append(timeout)

    monkeypatch.setattr(roce_link_probe.asyncio, "wait_for", wait_for)
    monkeypatch.setattr(roce_link_probe, "seconds_left_for_probes", lambda started: seconds_left)

    await roce_link_probe.measure_and_attach(twelve_host_segment_and_a_two_host_segment(), "key", {}, 0.0)

    assert timeouts == [seconds_for_links]
