import asyncio
import time
from itertools import combinations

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


@pytest.mark.asyncio
@pytest.mark.parametrize("secondary", [19.4, None, TimeoutError()])
async def test_four_qp_is_diagnostic_only(monkeypatch, secondary, caplog):
    hosts = [roce_host("a", "192.0.2.1"), roce_host("b", "192.0.2.2")]
    calls = []

    async def measure(server, client, key, extra, *, four_qp=False):
        calls.append(four_qp)
        if four_qp and isinstance(secondary, Exception):
            raise secondary
        return secondary if four_qp else 9.8

    monkeypatch.setattr(roce_link_probe, "_measure_pair", measure)
    started = time.monotonic()
    rounds = await roce_link_probe.measure_and_attach(hosts, "key", {}, started)
    assert calls == [False]
    with caplog.at_level("INFO", logger=roce_link_probe.logger.name):
        await roce_link_probe.compare_four_qp(rounds, "key", {}, started + 120)
    assert calls == [False, True]
    (comparison,) = [r.msg for r in caplog.records if str(r.msg) == "RoCE link comparison"]
    assert {comparison.extra["server_executor"], comparison.extra["client_executor"]} == {"a", "b"}
    assert comparison.extra["gigabits_per_second"] == 9.8
    assert comparison.extra["four_qp_gigabits_per_second"] == (
        None if isinstance(secondary, Exception) else secondary
    )
    for host in hosts:
        (entry,) = host.spec["roce_link_measurements"]
        assert entry["gigabits_per_second"] == 9.8
        assert entry["four_qp_gigabits_per_second"] == (
            None if isinstance(secondary, Exception) else secondary
        )
        assert host.score == host.job_score == 0


@pytest.mark.asyncio
async def test_comparison_needs_successful_baseline_and_time(monkeypatch):
    hosts = [roce_host("a", "192.0.2.1"), roce_host("b", "192.0.2.2")]

    async def measure(*args, **kwargs):
        assert not kwargs.get("four_qp") or pytest.fail("unexpected comparison")
        return None

    monkeypatch.setattr(roce_link_probe, "_measure_pair", measure)
    started = time.monotonic()
    rounds = await roce_link_probe.measure_and_attach(hosts, "key", {}, started)
    await roce_link_probe.compare_four_qp(rounds, "key", {}, started + 120)
    for host in hosts:
        host.spec["roce_link_measurements"][0]["gigabits_per_second"] = 9.8
    await roce_link_probe.compare_four_qp(rounds, "key", {}, started)


@pytest.mark.parametrize("peer", [None, "192.0.2.2"])
def test_both_endpoints_use_four_queue_pairs_on_first_rail(tmp_path, peer):
    import os
    import shlex
    import subprocess

    for name, script in {
        "python3": "echo NCCL_IB_HCA==mlx5_2:1,mlx5_3:1; echo NCCL_IB_GID_INDEX=3",
        "ib_write_bw": 'echo "$@"',
    }.items():
        path = tmp_path / name
        path.write_text("#!/bin/sh\n" + script + "\n")
        path.chmod(0o700)
    argv = shlex.split(roce_link_probe._four_qp_command(peer))
    result = subprocess.run(
        argv[argv.index("bash") :],
        env={"PATH": f"{tmp_path}:{os.environ['PATH']}"},
        check=True,
        capture_output=True,
        text=True,
    )
    expected = "-d mlx5_2 -i 1 -x 3 -p 18515 -n 1000 --report_gbits -q 4"
    assert result.stdout.strip() == (f"{expected} {peer}" if peer else expected)
