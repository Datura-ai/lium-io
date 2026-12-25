"""DAH-8886: the wave's check of a node stops between two steps for a recheck of that node, and the wave leaves
a node to the recheck that holds it."""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse
from services.node_check_locks import NodeOfMiner
from services.redis_service import gpu_uuid_key
from services.task.checks import rental_probe
from services.task.checks.node_account import HOST_KEY_PART
from services.task.messages import GpuFingerprintMessages, render_message
from services.task.models import JobResult
from services.task.pipeline import CheckResult, Context, Pipeline, RecheckYieldRequest, YieldedToRecheck

from core.wave_node_results import RecordedVerdict, WaveNodeResults
from tests.helpers import build_state
from tests.test_express_lane import _cycle_inputs, _job_result, _payload, _request, job_files_root  # noqa: F401

pytest_plugins = ["fixtures.incentive_fixtures", "fixtures.rest_miner_fixtures"]

BATCH = "2026-09-06 16:40:00"
PUBLISHED_GPU_UUID = "GPU-4f1c2d3e-0a1b-4c5d-8e9f-001122334455"
SPECS_OF_AN_IDLE_NODE = {"gpu": {"details": [{"uuid": PUBLISHED_GPU_UUID}]}}


class _Sink:
    async def emit(self, event: object) -> None:
        pass


class _StepThatRecords:
    fatal = True

    def __init__(self, check_id: str, steps_run: list[str], on_completion: bool = False) -> None:
        self.check_id = check_id
        self.steps_run = steps_run
        self.on_completion = on_completion

    async def run(self, ctx: Context) -> CheckResult:
        self.steps_run.append(self.check_id)
        event = render_message(GpuFingerprintMessages.UUID_OK, ctx=ctx, check_id=self.check_id, what={})
        return CheckResult(passed=True, event=event)


class _StepDuringWhichTheRecheckIsRequested(_StepThatRecords):
    async def run(self, ctx: Context) -> CheckResult:
        ctx.recheck_yield_request.requested.set()
        return await super().run(ctx)


def _context_of_a_wave_check(
    context_factory,
    scraped_specs: dict,
    published_gpu_uuids: frozenset[str] | None,
    node_is_kept_for_the_wave: bool = False,
) -> Context:
    return context_factory(
        state=build_state(specs=scraped_specs),
        recheck_yield_request=RecheckYieldRequest(
            asyncio.Event(), published_gpu_uuids, lambda: node_is_kept_for_the_wave
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "published_gpu_uuids",
    [frozenset({gpu_uuid_key(PUBLISHED_GPU_UUID)}), None],
    ids=["the-published-cards", "nothing-published-since-the-restart"],
)
async def test_the_wave_check_stops_before_its_next_step_and_skips_the_completion_checks(
    context_factory, published_gpu_uuids: frozenset[str] | None
) -> None:
    steps_run: list[str] = []
    ctx = _context_of_a_wave_check(context_factory, SPECS_OF_AN_IDLE_NODE, published_gpu_uuids)
    pipeline = Pipeline(
        [
            _StepDuringWhichTheRecheckIsRequested("first", steps_run),
            _StepThatRecords("second", steps_run),
            _StepThatRecords("after_the_run", steps_run, on_completion=True),
        ],
        _Sink(),
    )

    with pytest.raises(YieldedToRecheck):
        await pipeline.run(ctx)

    assert steps_run == ["first"]


@pytest.mark.parametrize(
    ("scraped_specs", "published_gpu_uuids"),
    [
        pytest.param({}, frozenset({gpu_uuid_key(PUBLISHED_GPU_UUID)}), id="the-node-is-not-scraped-yet"),
        pytest.param({"gpu": {"details": []}}, None, id="no-gpu-scraped-and-nothing-published"),
        pytest.param({"gpu": {"details": []}}, frozenset(), id="no-gpu-scraped-and-none-published"),
        pytest.param(
            {"gpu": {"details": [{"uuid": "GPU-00000000-0000-4000-8000-000000000001"}]}},
            frozenset({gpu_uuid_key(PUBLISHED_GPU_UUID)}),
            id="other-gpus-than-last-published",
        ),
        pytest.param(
            {**SPECS_OF_AN_IDLE_NODE, "infiniband_ports": [{"state": "ACTIVE"}]},
            frozenset({gpu_uuid_key(PUBLISHED_GPU_UUID)}),
            id="a-fabric-port-is-listed",
        ),
    ],
)
@pytest.mark.asyncio
async def test_the_wave_finishes_its_own_check_of_a_node_it_must_measure_itself(
    context_factory, scraped_specs: dict, published_gpu_uuids: frozenset[str] | None
) -> None:
    steps_run: list[str] = []
    ctx = _context_of_a_wave_check(context_factory, scraped_specs, published_gpu_uuids)
    pipeline = Pipeline(
        [_StepDuringWhichTheRecheckIsRequested("first", steps_run), _StepThatRecords("second", steps_run)], _Sink()
    )

    await pipeline.run(ctx)

    assert steps_run == ["first", "second"]


def _wave_results() -> WaveNodeResults:
    return WaveNodeResults(BATCH, None, lambda node: None)


@pytest.fixture
def yielded_executor_ids() -> set[str]:
    return set()


@pytest.fixture
def miner_task_result(yielded_executor_ids: set[str]) -> Callable[[str], JobResult]:
    def task_result_of(executor_id: str) -> JobResult:
        if executor_id in yielded_executor_ids:
            raise YieldedToRecheck
        return _job_result(executor_id)

    return task_result_of


@pytest.mark.asyncio
async def test_the_wave_finishes_its_check_of_a_node_it_keeps_for_itself(context_factory) -> None:
    steps_run: list[str] = []
    ctx = _context_of_a_wave_check(
        context_factory,
        SPECS_OF_AN_IDLE_NODE,
        frozenset({gpu_uuid_key(PUBLISHED_GPU_UUID)}),
        node_is_kept_for_the_wave=True,
    )
    pipeline = Pipeline(
        [_StepDuringWhichTheRecheckIsRequested("first", steps_run), _StepThatRecords("second", steps_run)], _Sink()
    )

    await pipeline.run(ctx)

    assert steps_run == ["first", "second"]


@pytest.mark.asyncio
async def test_the_wave_finishes_its_check_of_a_node_that_passed_an_idle_check_in_it(context_factory) -> None:
    steps_run: list[str] = []
    ctx = _context_of_a_wave_check(
        context_factory, SPECS_OF_AN_IDLE_NODE, frozenset({gpu_uuid_key(PUBLISHED_GPU_UUID)})
    ).model_copy(update={"idle_checks_passed": (rental_probe.RentalProbeCheck.check_id,)})
    pipeline = Pipeline(
        [_StepDuringWhichTheRecheckIsRequested("first", steps_run), _StepThatRecords("second", steps_run)], _Sink()
    )

    await pipeline.run(ctx)

    assert steps_run == ["first", "second"]


@pytest.mark.asyncio
async def test_a_passed_node_account_check_does_not_keep_the_wave_check_from_yielding(context_factory) -> None:
    steps_run: list[str] = []
    ctx = _context_of_a_wave_check(
        context_factory, SPECS_OF_AN_IDLE_NODE, frozenset({gpu_uuid_key(PUBLISHED_GPU_UUID)})
    ).model_copy(update={"idle_checks_passed": (HOST_KEY_PART,)})
    pipeline = Pipeline(
        [_StepDuringWhichTheRecheckIsRequested("first", steps_run), _StepThatRecords("second", steps_run)], _Sink()
    )

    with pytest.raises(YieldedToRecheck):
        await pipeline.run(ctx)

    assert steps_run == ["first"]


async def _wave_job_whose_check_of_a_node_yielded(rest_miner_service, wave_results: WaveNodeResults) -> asyncio.Task:
    wave_job = asyncio.create_task(_request(rest_miner_service, wave_results=wave_results))
    for _ in range(20):
        await asyncio.sleep(0)
    return wave_job


@pytest.mark.asyncio
async def test_a_node_whose_wave_check_yielded_has_no_row_and_is_free_for_the_recheck(
    rest_miner_service, yielded_executor_ids
):
    yielded, checked = str(uuid4()), str(uuid4())
    yielded_executor_ids.add(yielded)
    rest_miner_service.miner_returns(yielded, checked)
    wave_results = _wave_results()
    wave_job = await _wave_job_whose_check_of_a_node_yielded(rest_miner_service, wave_results)

    recheck_lease = rest_miner_service.locks.take_for_recheck(yielded, "miner-a")
    recheck_result = _job_result(yielded)
    recheck_result.run_id = recheck_lease.run_id
    wave_results.accept(RecordedVerdict(recheck_result, "miner-a", "miner-coldkey", 0.0))
    wave_results.note_recheck_of_node_ended(
        NodeOfMiner.of("miner-a", yielded), wave_checks_node_left_without_verdict=True
    )
    job = await asyncio.wait_for(wave_job, timeout=5)

    assert recheck_lease is not None
    assert {row.executor_info.uuid for row in job["results"]} == {checked}
    assert not wave_results.was_checked_by_wave("miner-a", yielded)


@pytest.mark.asyncio
async def test_the_wave_checks_a_node_it_yielded_after_all_when_its_recheck_gave_no_verdict(
    rest_miner_service, yielded_executor_ids
) -> None:
    yielded = str(uuid4())
    yielded_executor_ids.add(yielded)
    rest_miner_service.miner_returns(yielded)
    wave_results = _wave_results()
    wave_job = await _wave_job_whose_check_of_a_node_yielded(rest_miner_service, wave_results)
    yielded_executor_ids.clear()

    wave_results.note_recheck_of_node_ended(
        NodeOfMiner.of("miner-a", yielded), wave_checks_node_left_without_verdict=True
    )
    job = await asyncio.wait_for(wave_job, timeout=5)

    assert {row.executor_info.uuid for row in job["results"]} == {yielded}
    assert wave_results.was_checked_by_wave("miner-a", yielded)


@pytest.mark.asyncio
async def test_the_wave_leaves_a_node_to_the_recheck_that_holds_it(rest_miner_service):
    held_by_a_recheck, free = str(uuid4()), str(uuid4())
    rest_miner_service.miner_returns(held_by_a_recheck, free)
    rest_miner_service.locks.take_for_recheck(held_by_a_recheck, "miner-a")
    wave_results = _wave_results()
    wave_job = await _wave_job_whose_check_of_a_node_yielded(rest_miner_service, wave_results)

    wave_results.note_recheck_of_node_ended(
        NodeOfMiner.of("miner-a", held_by_a_recheck), wave_checks_node_left_without_verdict=False
    )
    job = await asyncio.wait_for(wave_job, timeout=5)

    assert {row.executor_info.uuid for row in job["results"]} == {free}


@pytest.mark.asyncio
async def test_the_wave_does_not_check_a_node_a_recheck_already_gave_it_a_verdict_for(rest_miner_service):
    rechecked, unchecked = str(uuid4()), str(uuid4())
    rest_miner_service.miner_returns(rechecked, unchecked)
    wave_results = _wave_results()
    recheck_result = _job_result(rechecked)
    recheck_result.run_id = 1
    wave_results.accept(RecordedVerdict(recheck_result, "miner-a", "miner-coldkey", 0.0))

    job = await _request(rest_miner_service, wave_results=wave_results)

    assert {row.executor_info.uuid for row in job["results"]} == {unchecked}


@pytest.mark.asyncio
async def test_the_wave_checks_a_node_whose_recheck_verdict_was_reached_at_another_price(rest_miner_service) -> None:
    rechecked = str(uuid4())
    rest_miner_service.miner_returns(rechecked)
    wave_results = _wave_results()
    recheck_result = _job_result(rechecked)
    recheck_result.run_id = 1
    recheck_result.executor_info.price_per_gpu = 9.75
    wave_results.accept(RecordedVerdict(recheck_result, "miner-a", "miner-coldkey", 0.0))

    job = await _request(rest_miner_service, wave_results=wave_results)

    assert {row.executor_info.uuid for row in job["results"]} == {rechecked}


@pytest.mark.asyncio
async def test_a_node_the_wave_checks_for_two_miners_is_no_longer_asked_to_yield(rest_miner_service) -> None:
    node = str(uuid4())
    rest_miner_service.miner_returns(node)
    other_miners_wave_lease = rest_miner_service.locks.take_for_wave(node, "miner-b")
    rest_miner_service.locks.ask_wave_to_yield(node, "miner-b")
    wave_results = _wave_results()

    await _request(rest_miner_service, wave_results=wave_results)

    assert not other_miners_wave_lease.yield_requested.is_set()
    assert wave_results.keeps_node_for_the_wave(node)


@pytest.mark.asyncio
async def test_only_the_waves_check_can_be_asked_to_yield(rest_miner_service):
    node = str(uuid4())
    rest_miner_service.miner_returns(node)
    rest_miner_service.spec_publisher.published_gpu_uuids[node] = {"gpu-a"}
    recheck_lease = rest_miner_service.locks.take_for_recheck(node, "miner-a")

    await _request(rest_miner_service, executor_id=node, express_lease=recheck_lease)
    rechecks_yield_request = rest_miner_service.task_service.create_task.await_args.kwargs["recheck_yield_request"]
    rest_miner_service.locks.release(recheck_lease)
    await _request(rest_miner_service, wave_results=_wave_results())
    waves_yield_request = rest_miner_service.task_service.create_task.await_args.kwargs["recheck_yield_request"]

    assert rechecks_yield_request is None
    assert waves_yield_request.gpu_uuids_last_published_for_node == frozenset({"gpu-a"})


@pytest.mark.asyncio
async def test_a_recheck_keeps_its_lease_until_the_lane_releases_it(rest_miner_service):
    node = str(uuid4())
    rest_miner_service.miner_returns(node)
    recheck_lease = rest_miner_service.locks.take_for_recheck(node, "miner-a")

    job = await _request(rest_miner_service, executor_id=node, express_lease=recheck_lease)

    [row] = job["results"]
    assert row.run_id == recheck_lease.run_id
    assert rest_miner_service.locks.recheck_leases() == [recheck_lease]


@pytest.mark.parametrize("teardown_is_cancelled", [False, True])
@pytest.mark.asyncio
async def test_a_checked_node_is_free_only_once_its_probe_container_is_gone(
    rest_miner_service, monkeypatch, teardown_is_cancelled
):
    node = str(uuid4())
    container_removed = asyncio.Event()
    teardown = asyncio.create_task(container_removed.wait())
    monkeypatch.setitem(rental_probe._RUNNING_TEARDOWN_OF_NODE, NodeOfMiner.of("miner-a", node), teardown)
    wave_lease = rest_miner_service.locks.take_for_wave(node, "miner-a")

    rest_miner_service.release_lease_once_probe_container_is_gone(wave_lease)
    taken_while_the_container_is_removed = rest_miner_service.locks.take_for_recheck(node, "miner-a")
    if teardown_is_cancelled:
        teardown.cancel()
    else:
        container_removed.set()
    await asyncio.wait([teardown])
    await asyncio.sleep(0)  # the done callback runs on the next loop turn

    assert taken_while_the_container_is_removed is None
    assert rest_miner_service.locks.take_for_recheck(node, "miner-a") is not None


@pytest.mark.asyncio
async def test_the_one_waiting_for_a_released_node_is_told_only_once_the_node_is_free(
    rest_miner_service, monkeypatch
) -> None:
    node = str(uuid4())
    container_removed = asyncio.Event()
    teardown = asyncio.create_task(container_removed.wait())
    monkeypatch.setitem(rental_probe._RUNNING_TEARDOWN_OF_NODE, NodeOfMiner.of("miner-a", node), teardown)
    recheck_lease = rest_miner_service.locks.take_for_recheck(node, "miner-a")
    node_was_free_when_told: list[bool] = []

    rest_miner_service.release_lease_once_probe_container_is_gone(
        recheck_lease,
        on_released=lambda: node_was_free_when_told.append(rest_miner_service.locks.recheck_lease_of(node) is None),
    )
    told_while_the_container_is_removed = bool(node_was_free_when_told)
    container_removed.set()
    await asyncio.wait([teardown])
    await asyncio.sleep(0)

    assert not told_while_the_container_is_removed
    assert node_was_free_when_told == [True]


@pytest.mark.asyncio
async def test_waiting_for_one_nodes_teardown_gives_up_at_its_limit_and_leaves_the_teardown_running(monkeypatch):
    node = str(uuid4())
    teardown = asyncio.create_task(asyncio.Event().wait())
    monkeypatch.setitem(rental_probe._RUNNING_TEARDOWN_OF_NODE, NodeOfMiner.of("miner-a", node), teardown)

    await rental_probe.wait_for_teardown_of_node(NodeOfMiner.of("miner-a", node), max_seconds=0.01)

    assert not teardown.done()
    teardown.cancel()


@pytest.mark.asyncio
async def test_one_miners_running_teardown_does_not_hold_the_other_miners_lease_of_the_same_executor_id(
    rest_miner_service, monkeypatch: pytest.MonkeyPatch
) -> None:
    node = str(uuid4())
    first_miners_teardown = asyncio.create_task(asyncio.Event().wait())
    monkeypatch.setitem(rental_probe._RUNNING_TEARDOWN_OF_NODE, NodeOfMiner.of("miner-a", node), first_miners_teardown)
    first_miners_lease = rest_miner_service.locks.take_for_wave(node, "miner-a")
    second_miners_lease = rest_miner_service.locks.take_for_wave(node, "miner-b")

    rest_miner_service.release_lease_once_probe_container_is_gone(second_miners_lease)
    rest_miner_service.release_lease_once_probe_container_is_gone(first_miners_lease)

    assert not rest_miner_service.locks.is_checked_by_wave_for_another_miner(node, "miner-a")
    assert rest_miner_service.locks.is_checked_by_wave_for_another_miner(node, "miner-b")
    first_miners_teardown.cancel()


@pytest.mark.asyncio
async def test_a_checked_node_with_other_gpus_than_published_is_kept_for_the_wave(rest_miner_service) -> None:
    node = str(uuid4())
    rest_miner_service.miner_returns(node)
    rest_miner_service.spec_publisher.published_gpu_uuids[node] = {"gpu-of-the-last-published-spec"}
    wave_results = _wave_results()

    await _request(rest_miner_service, wave_results=wave_results)

    assert wave_results.keeps_node_for_the_wave(node)


async def _wave_job_started_while_a_recheck_holds_the_node(rest_miner_service, wave_results: WaveNodeResults):
    wave_job = asyncio.create_task(_request(rest_miner_service, wave_results=wave_results))
    for _ in range(20):
        await asyncio.sleep(0)
    return wave_job


@pytest.mark.asyncio
async def test_the_wave_checks_another_miners_copy_of_a_node_once_its_recheck_ends(rest_miner_service) -> None:
    node = str(uuid4())
    rest_miner_service.miner_returns(node)
    recheck_of_the_other_miner = rest_miner_service.locks.take_for_recheck(node, "miner-b")
    wave_results = _wave_results()
    wave_job = await _wave_job_started_while_a_recheck_holds_the_node(rest_miner_service, wave_results)
    waited_for_the_recheck = not wave_job.done()
    recheck_ended_at = datetime.now(UTC)

    rest_miner_service.locks.release(recheck_of_the_other_miner)
    job = await wave_job

    assert waited_for_the_recheck
    assert {row.executor_info.uuid for row in job["results"]} == {node}
    assert job["results"][0].check_started_at >= recheck_ended_at
    assert wave_results.keeps_node_for_the_wave(node)


@pytest.mark.asyncio
async def test_the_wave_checks_its_miners_node_once_the_recheck_that_held_it_ended_without_a_verdict(
    rest_miner_service,
) -> None:
    node = str(uuid4())
    rest_miner_service.miner_returns(node)
    recheck_lease = rest_miner_service.locks.take_for_recheck(node, "miner-a")
    wave_results = _wave_results()
    wave_job = await _wave_job_started_while_a_recheck_holds_the_node(rest_miner_service, wave_results)

    wave_results.note_recheck_of_node_ended(NodeOfMiner.of("miner-a", node), wave_checks_node_left_without_verdict=True)
    await asyncio.sleep(0)
    rest_miner_service.locks.release(recheck_lease)
    job = await asyncio.wait_for(wave_job, timeout=5)

    assert {row.executor_info.uuid for row in job["results"]} == {node}


@pytest.mark.asyncio
async def test_the_wave_checks_a_node_rented_since_its_recheck_began_once_the_recheck_ends(rest_miner_service) -> None:
    node = str(uuid4())
    rest_miner_service.miner_returns(node)
    recheck_lease = rest_miner_service.locks.take_for_recheck(node, "miner-a")
    rented_at_wave_start = RentedExecutorsResponse(
        executors={
            node: RentedExecutor(
                miner_hotkey="miner-a", executor_ip_address="192.0.2.20", executor_ip_port="8080", pods=[]
            )
        }
    )
    wave_job = asyncio.create_task(
        rest_miner_service.request_job_to_miner(
            payload=_payload(),
            encrypted_files=_cycle_inputs().encrypted_files,
            rented_data=rented_at_wave_start,
            default_docker_image_digests={},
            wave_results=WaveNodeResults(BATCH, rented_at_wave_start, lambda node: None),
        )
    )
    for _ in range(20):
        await asyncio.sleep(0)
    waited_for_the_recheck = not wave_job.done()

    rest_miner_service.locks.release(recheck_lease)
    job = await wave_job

    assert waited_for_the_recheck
    assert {row.executor_info.uuid for row in job["results"]} == {node}
