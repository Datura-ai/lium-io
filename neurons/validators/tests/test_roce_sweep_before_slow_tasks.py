"""DAH-8456: a few slow executor tasks of a large miner must not use up the RoCE sweep's budget.

When tasks still run at the moment only the sweep's full budget and its reserve are left, the hosts already done
are measured then; the sweep at the end of the job measures only the pairs still missing.
"""

import asyncio
import time
from itertools import combinations
from uuid import uuid4

import pytest
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse

from core.config import settings
import services.miner_service as miner_service
from services import overlay_path_probe, roce_link_probe
from services.task.models import JobResult
from tests.test_rented_executor_not_listed import request, rest_service  # noqa: F401
from tests.test_roce_link_probe_rounds import roce_host
from tests.test_express_lane import _job_result

# Seconds from the job start to the moment only the sweep's own budget and its reserve are left.
EARLY_SWEEP_AFTER_SECONDS = 0.2
SLOW_TASK_SECONDS = 0.6
FAST = [str(uuid4()) for _ in range(3)]
SLOW = str(uuid4())


@pytest.fixture
def early_sweep_soon(monkeypatch):
    monkeypatch.setattr(
        settings,
        "JOB_TIME_OUT",
        roce_link_probe.CYCLE_JOB_WAIT_SECONDS
        + roce_link_probe.PROBE_TAIL_MARGIN_SECONDS
        + roce_link_probe.PROBE_BUDGET_SECONDS
        + roce_link_probe.EARLY_SWEEP_RESERVE_SECONDS
        + EARLY_SWEEP_AFTER_SECONDS,
    )


@pytest.fixture
def real_sweep(rest_service, monkeypatch):  # noqa: F811
    # the shared fixture stubs the sweep out
    monkeypatch.setattr(miner_service, "measure_and_attach", roce_link_probe.measure_and_attach)
    return rest_service


@pytest.fixture
def probes(real_sweep, monkeypatch) -> list[frozenset[str]]:
    measured: list[frozenset[str]] = []

    async def measure(server: JobResult, client: JobResult, key: str, log_extra: dict) -> float:
        await asyncio.sleep(0.01)
        measured.append(frozenset({server.executor_info.uuid, client.executor_info.uuid}))
        return 9.0

    monkeypatch.setattr(roce_link_probe, "_measure_pair", measure)
    return measured


@pytest.fixture
def budgets(monkeypatch) -> list[float]:
    given: list[float] = []
    real = roce_link_probe.seconds_left_for_probes

    def spy(job_started_at: float) -> float:
        given.append(real(job_started_at))
        return given[-1]

    monkeypatch.setattr(roce_link_probe, "seconds_left_for_probes", spy)
    # the overlay probe reads the same time: count only the link sweeps
    monkeypatch.setattr(overlay_path_probe, "budget_left_for_probe", lambda job_started_at: 0.0)
    return given


def runs(service, slow_is_roce: bool, on_slow_end=None) -> None:
    async def create_task(miner_info, executor_info, **_) -> JobResult:
        uuid = executor_info.uuid
        if uuid != SLOW:
            return roce_host(uuid, f"10.0.1.{FAST.index(uuid) + 1}")
        await asyncio.sleep(SLOW_TASK_SECONDS)
        if on_slow_end is not None:
            on_slow_end()
        return roce_host(uuid, "10.0.1.9") if slow_is_roce else _job_result(uuid)

    service.task_service.create_task.side_effect = create_task


def pairs_of(uuids: list[str]) -> set[frozenset[str]]:
    return {frozenset(pair) for pair in combinations(uuids, 2)}


def peers_in_spec(out: dict) -> dict[str, list[str]]:
    return {
        result.executor_info.uuid: [entry["peer_executor_uuid"] for entry in result.spec.get("roce_link_measurements") or []]
        for result in out["results"]
    }


@pytest.mark.asyncio
async def test_finished_hosts_are_measured_with_the_full_budget_before_a_slow_task_ends(
    rest_service, early_sweep_soon, probes, budgets  # noqa: F811
):
    measured_when_slow_ended: list[frozenset[str]] = []
    rest_service.miner_returns(*FAST, SLOW)
    runs(rest_service, slow_is_roce=False, on_slow_end=lambda: measured_when_slow_ended.extend(probes))

    out = await request(rest_service, RentedExecutorsResponse(executors={}))

    assert set(measured_when_slow_ended) == pairs_of(FAST)
    assert budgets[0] - roce_link_probe.EARLY_SWEEP_RESERVE_SECONDS > roce_link_probe.PROBE_BUDGET_SECONDS - 1
    assert len(probes) == 3
    assert {uuid: sorted(peers) for uuid, peers in peers_in_spec(out).items()} == {
        **{uuid: sorted(set(FAST) - {uuid}) for uuid in FAST},
        SLOW: [],
    }


@pytest.mark.asyncio
async def test_a_cut_off_early_sweep_leaves_time_for_the_end_sweep_and_the_overlay_probe(early_sweep_soon, monkeypatch):
    now = [0.0]
    timeouts: list[float] = []

    async def cut_off(sweep, timeout):
        sweep.close()
        timeouts.append(timeout)
        now[0] += timeout
        raise asyncio.TimeoutError

    async def host(uuid: str, seconds: float) -> JobResult:
        await asyncio.sleep(seconds)
        return roce_host(uuid, f"10.0.1.{[*FAST, SLOW].index(uuid) + 1}")

    monkeypatch.setattr(roce_link_probe, "seconds_left_for_probes", lambda started: 240.0 - now[0])
    monkeypatch.setattr(roce_link_probe.asyncio, "wait_for", cut_off)
    tasks = [asyncio.ensure_future(host(uuid, 0)) for uuid in FAST] + [
        asyncio.ensure_future(host(SLOW, SLOW_TASK_SECONDS))
    ]

    results = await roce_link_probe.gather_with_early_sweep(tasks, "key", {}, time.monotonic())
    await roce_link_probe.measure_and_attach(results, "key", {}, 0.0)

    assert timeouts == [180.0, 20.0]
    assert 240.0 - now[0] == roce_link_probe.OVERLAY_PROBE_SECONDS


@pytest.mark.asyncio
async def test_a_fast_cycle_runs_one_sweep_as_before(rest_service, probes, budgets):  # noqa: F811
    rest_service.miner_returns(*FAST)
    runs(rest_service, slow_is_roce=False)

    out = await request(rest_service, RentedExecutorsResponse(executors={}))

    assert len(budgets) == 1
    assert sorted(probes, key=sorted) == sorted(pairs_of(FAST), key=sorted)
    assert all(len(peers) == 2 for peers in peers_in_spec(out).values())


@pytest.mark.asyncio
async def test_an_early_sweep_that_raises_costs_nothing_and_the_end_sweep_measures(
    rest_service, early_sweep_soon, probes, monkeypatch  # noqa: F811
):
    real = roce_link_probe.rounds_to_measure
    calls: list[int] = []

    def raises_first(results):
        calls.append(len(results))
        if len(calls) == 1:
            raise RuntimeError("boom")
        return real(results)

    monkeypatch.setattr(roce_link_probe, "rounds_to_measure", raises_first)
    rest_service.miner_returns(*FAST, SLOW)
    runs(rest_service, slow_is_roce=False)

    out = await request(rest_service, RentedExecutorsResponse(executors={}))

    assert {result.executor_info.uuid for result in out["results"]} == {*FAST, SLOW}
    assert len(calls) == 2
    assert set(probes) == pairs_of(FAST)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_during_sweep", [True, False])
async def test_a_cancelled_job_returns_only_after_every_probe_and_task_cleaned_up(
    rest_service, real_sweep, early_sweep_soon, monkeypatch, cancel_during_sweep  # noqa: F811
):
    running: set[str] = set()
    probe_started = asyncio.Event()
    slow_started = asyncio.Event()

    async def run_until_cancelled(name: str, started: asyncio.Event) -> None:
        running.add(name)
        started.set()
        try:
            await asyncio.sleep(60)
        finally:
            await asyncio.sleep(0.05)
            running.discard(name)

    async def measure_forever(server: JobResult, client: JobResult, key: str, log_extra: dict) -> float:
        await run_until_cancelled(f"probe-{server.executor_info.uuid}", probe_started)
        return 9.0

    async def create_task(miner_info, executor_info, **_) -> JobResult:
        uuid = executor_info.uuid
        if uuid != SLOW:
            return roce_host(uuid, f"10.0.1.{FAST.index(uuid) + 1}")
        await run_until_cancelled(SLOW, slow_started)
        return _job_result(uuid)

    monkeypatch.setattr(roce_link_probe, "_measure_pair", measure_forever)
    rest_service.task_service.create_task.side_effect = create_task
    rest_service.miner_returns(*FAST, SLOW)
    job = asyncio.create_task(request(rest_service, RentedExecutorsResponse(executors={})))
    await asyncio.wait_for((probe_started if cancel_during_sweep else slow_started).wait(), timeout=2)
    assert SLOW in running

    job.cancel()
    await job

    assert running == set()


@pytest.mark.asyncio
async def test_a_roce_host_that_ends_late_is_measured_at_the_end_and_no_pair_twice(
    rest_service, early_sweep_soon, probes  # noqa: F811
):
    measured_when_slow_ended: list[frozenset[str]] = []
    rest_service.miner_returns(*FAST, SLOW)
    runs(rest_service, slow_is_roce=True, on_slow_end=lambda: measured_when_slow_ended.extend(probes))

    out = await request(rest_service, RentedExecutorsResponse(executors={}))

    assert set(measured_when_slow_ended) == pairs_of(FAST)
    assert len(probes) == len(set(probes)) == 6
    assert set(probes) == pairs_of([*FAST, SLOW])
    assert all(len(peers) == 3 for peers in peers_in_spec(out).values())
