"""DAH-8886: an express recheck and the wave meet on one node; real MinerService, ExpressLane and publisher,
only the node's check itself is held open and answered by the test."""

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from core.miner_wave import MinerWave, WaveResults
from payload_models.payloads import MinerJobRequestPayload
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse, RentedPod
from protocol.vc_protocol.validator_requests import PodSshResult
from services import pod_ssh_probe
from services.executor_rollout import withhold_rental_change_verdicts
from services.miner_service import MinerService
from services.node_check_locks import CheckOwner, NodeOfMiner
from services.redis_service import MACHINE_SPEC_CHANNEL
from services.task.availability import RunningOutageTally
from services.task.checks import rental_probe
from services.task.checks.rented_pod_ssh import ConnectOutcome
from services.task.models import JobResult
from services.task.service import HeldReset, TaskService
from test_express_lane import (  # noqa: F401  (job_files_root is autouse)
    _cycle_inputs,
    _Harness,
    _job_result,
    _Neuron,
    _portal_executor,
    _rented_executor,
    job_files_root,
)

pytest_plugins = ["fixtures.incentive_fixtures", "fixtures.rest_miner_fixtures"]

EARLIER_BATCH = "2026-12-24 11:00:00"
WAVE_BATCH = "2026-12-24 15:00:00"
NOTHING_RENTED = RentedExecutorsResponse(executors={})


@dataclass
class _RunningCheck:
    executor_id: str
    job_batch_id: str
    first_pass: bool
    deadline_monotonic: float | None
    result: asyncio.Future[JobResult]

    def finish(
        self,
        *,
        passed: bool,
        failure_reason_code: str | None = None,
        failure_findings: tuple[str, ...] = ("EXECUTOR_UNREACHABLE",),
        **fields: object,
    ) -> None:
        job_result = _job_result(self.executor_id, score=1.0 if passed else 0.0, job_batch_id=self.job_batch_id)
        job_result.failure_reason_code = failure_reason_code
        job_result.availability_errors = [] if passed else [{"reason_code": code} for code in failure_findings]
        self.result.set_result(job_result.model_copy(update=fields))


@pytest.fixture
def miner_task_result():
    return _job_result


class _Stand:
    def __init__(self, service: MinerService, monkeypatch: pytest.MonkeyPatch, *nodes: str) -> None:
        self.service = service
        self.checks: list[_RunningCheck] = []
        service.miner_returns(*nodes)
        service.spec_publisher.redis_service.publish = AsyncMock(return_value=1)
        service.task_service.create_task = self._create_task
        service.task_service.held_resets = {}
        service.task_service.drop_held_resets_of_node = lambda *args: TaskService.drop_held_resets_of_node(
            service.task_service, *args
        )
        request_job_to_miner = service.request_job_to_miner
        self.harness = _Harness(
            monkeypatch,
            {"miner-a": [_portal_executor(node, registered_seconds_ago=7 * 86400) for node in nodes]},
            [_Neuron("miner-a")],
            miner_service=service,
        )
        service.request_job_to_miner = request_job_to_miner
        self.harness.inputs = _cycle_inputs(job_batch_id=EARLIER_BATCH)
        self.wave_job: asyncio.Task | None = None

    async def _create_task(self, miner_info, executor_info, first_pass=False, deadline_monotonic=None, **_) -> JobResult:
        check = _RunningCheck(
            executor_info.uuid,
            miner_info.job_batch_id,
            first_pass,
            deadline_monotonic,
            asyncio.get_running_loop().create_future(),
        )
        self.checks.append(check)
        return await check.result

    async def request_recheck(self, node: str) -> int:
        await self.harness.redis_service.mark_executors_validated([node])
        await self.harness.redis_service.request_executor_recheck(node)
        return await self.harness.lane.tick()

    async def settle_express(self) -> None:
        await asyncio.gather(*self.harness.lane._tasks)

    def start_wave(self, rented: RentedExecutorsResponse = NOTHING_RENTED) -> None:
        self.service.wave_results.open(WAVE_BATCH, rented)
        self.service.outage_tally = RunningOutageTally(WAVE_BATCH)
        self.count_healthy_nodes(9)
        self.wave_job = asyncio.create_task(
            self.service.request_job_to_miner(
                payload=MinerJobRequestPayload(
                    job_batch_id=WAVE_BATCH,
                    miner_hotkey="miner-a",
                    miner_coldkey="miner-coldkey",
                    miner_address="192.0.2.10",
                    miner_port=8091,
                ),
                encrypted_files=self.harness.inputs.encrypted_files,
                rented_data=rented,
                default_docker_image_digests={},
            )
        )

    def count_healthy_nodes(self, count: int) -> None:
        healthy = [_job_result(f"healthy-{number}", job_batch_id=WAVE_BATCH) for number in range(count)]
        for result in healthy:
            result.availability_errors = []
        self.service.outage_tally.add(healthy, "miner-b")

    async def end_wave(self) -> WaveResults:
        start = SimpleNamespace(
            inputs=SimpleNamespace(job_batch_id=WAVE_BATCH), miners=[SimpleNamespace(hotkey="miner-a", coldkey="c")]
        )
        return await MinerWave(self.service, {}).collect_results({self.wave_job: "miner-a"}, start)

    async def until(self, is_true: Callable[[], bool]) -> None:
        async with asyncio.timeout(5):
            while not is_true():
                await asyncio.sleep(0)

    async def until_checks_started(self, count: int) -> None:
        await self.until(lambda: len(self.checks) == count)

    async def let_the_wave_reach_the_lock(self) -> None:
        listings = self.service.wave_results._listings
        await self.until(lambda: bool(listings))
        for _ in range(20):
            await asyncio.sleep(0)

    def published(self) -> list[tuple[str, float]]:
        return [
            (call.args[1]["job_batch_id"], call.args[1]["score"])
            for call in self.service.spec_publisher.redis_service.publish.await_args_list
            if call.args[0] == MACHINE_SPEC_CHANNEL
        ]


@pytest.fixture
def stand(rest_miner_service: MinerService, monkeypatch: pytest.MonkeyPatch) -> Callable[..., _Stand]:
    return lambda *nodes: _Stand(rest_miner_service, monkeypatch, *nodes)


@pytest.mark.asyncio
async def test_a_recheck_that_ended_between_two_waves_is_published_and_the_next_wave_checks_afresh(stand) -> None:
    node = str(uuid4())
    recheck = stand(node)
    assert await recheck.request_recheck(node) == 1
    await recheck.until_checks_started(1)
    recheck.checks[0].finish(passed=True)
    await recheck.settle_express()
    assert recheck.published() == [(EARLIER_BATCH, 1.0)]

    recheck.start_wave()
    await recheck.until_checks_started(2)
    recheck.checks[1].finish(passed=False)
    wave = await recheck.end_wave()

    assert [row.score for row in wave.results_by_hotkey["miner-a"]] == [0.0]


@pytest.mark.asyncio
@pytest.mark.parametrize("wave_is_open", [False, True])
async def test_a_mount_only_check_publishes_nothing_and_is_asked_once_per_window(stand, wave_is_open: bool) -> None:
    """DAH-9195: the renter's refund for the outage is the same with and without the early check."""
    node = str(uuid4())
    recheck = stand(node)
    redis_service = recheck.harness.redis_service
    await redis_service.mark_executors_validated([node])
    if wave_is_open:
        recheck.service.wave_results.open(WAVE_BATCH, NOTHING_RENTED)
    assert await redis_service.request_executor_recheck_once(node, 1800, mount_only=True)
    assert await recheck.harness.lane.tick() == 1
    await recheck.until_checks_started(1)
    recheck.checks[0].finish(passed=True)
    await recheck.settle_express()

    recheck.service.spec_publisher.redis_service.publish.assert_not_awaited()
    assert not recheck.service.wave_results.has_check(NodeOfMiner.of("miner-a", node))
    assert await redis_service.get_executor_recheck_requests() == set()
    assert not await redis_service.request_executor_recheck_once(node, 1800, mount_only=True)
    assert await redis_service.request_executor_recheck_once(node, 1800)  # another caller's window is its own
    assert not await redis_service.is_mount_only_recheck(node)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_running", [False, True])
async def test_a_mount_only_request_adds_no_run_to_a_publishing_one(stand, is_running: bool) -> None:
    node = str(uuid4())
    recheck = stand(node)
    redis_service = recheck.harness.redis_service
    await redis_service.mark_executors_validated([node])
    await redis_service.request_executor_recheck(node)
    if is_running:
        assert await recheck.harness.lane.tick() == 1
        await recheck.until_checks_started(1)
    assert await redis_service.request_executor_recheck_once(node, 1800, mount_only=True)
    assert await redis_service.get_executor_recheck_generation(node) == 1
    if not is_running:
        assert await recheck.harness.lane.tick() == 1
        await recheck.until_checks_started(1)
    recheck.checks[0].finish(passed=True)
    await recheck.settle_express()

    assert await redis_service.get_executor_recheck_requests() == set()
    assert await recheck.harness.lane.tick() == 0
    assert recheck.published() == [(EARLIER_BATCH, 1.0)]


@pytest.mark.asyncio
@pytest.mark.parametrize("passed", [True, False])
async def test_a_recheck_that_crosses_the_wave_start_is_the_waves_check_of_the_node(stand, passed: bool) -> None:
    node = str(uuid4())
    recheck = stand(node)
    published_availability = recheck.service.spec_publisher.cycle_published_availability
    published_availability["miner-a", node] = []
    await recheck.request_recheck(node)
    await recheck.until_checks_started(1)

    recheck.start_wave()
    await recheck.let_the_wave_reach_the_lock()
    recheck.checks[0].finish(passed=passed)
    await recheck.settle_express()
    wave = await recheck.end_wave()

    assert len(recheck.checks) == 1
    [row] = wave.results_by_hotkey["miner-a"]
    assert (row.job_batch_id, row.is_successful) == (WAVE_BATCH, passed)
    assert recheck.published() == [(WAVE_BATCH, 1.0 if passed else 0.0)]
    # a failure is an early report of the cycle, which its outage check can still undo
    published_early = set() if passed else {NodeOfMiner.of("miner-a", node)}
    assert recheck.service.outage_tally.published_early == published_early
    assert published_availability["miner-a", node] == []  # the list from before the cycle, for that undo


@pytest.mark.asyncio
@pytest.mark.parametrize("why", ["too-few-readings", "our-own-outage", "inside-rollout-window", "push-mid-cycle"])
async def test_a_failure_the_wave_may_not_report_early_waits_for_the_cycles_report(stand, why: str) -> None:
    node = str(uuid4())
    recheck = stand(node)
    await recheck.request_recheck(node)
    await recheck.until_checks_started(1)
    recheck.start_wave()
    await recheck.let_the_wave_reach_the_lock()
    if why == "too-few-readings":
        recheck.service.outage_tally = RunningOutageTally(WAVE_BATCH)
    elif why == "our-own-outage":
        for number in range(9):
            healthy_node = NodeOfMiner.of("miner-b", f"healthy-{number}")
            recheck.service.outage_tally._is_unreachable_by_node[healthy_node] = True
    elif why == "inside-rollout-window":
        recheck.service.outage_tally = None
    else:
        recheck.service.outage_tally.rollout_digest = "sha256:" + "a" * 64
        recheck.service.outage_tally.rollout_began = True

    recheck.checks[0].finish(passed=False)
    await recheck.settle_express()
    wave = await recheck.end_wave()

    assert recheck.published() == []
    assert [row.is_successful for row in wave.results_by_hotkey["miner-a"]] == [False]
    if recheck.service.outage_tally is not None:
        assert recheck.service.outage_tally.published_early == set()
    assert await recheck.harness.redis_service.get_executor_recheck_requests() == {node}  # its retry still runs
    assert recheck.harness.lane._recheck_pending[node].failed_runs == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("is_inside_rollout_window", [True, False])
async def test_a_failure_with_no_availability_finding_is_published_at_once(stand, is_inside_rollout_window: bool) -> None:
    node = str(uuid4())
    recheck = stand(node)
    await recheck.request_recheck(node)
    await recheck.until_checks_started(1)
    recheck.start_wave()
    await recheck.let_the_wave_reach_the_lock()
    # too few readings to trust the outage share, or no share at all
    recheck.service.outage_tally = None if is_inside_rollout_window else RunningOutageTally(WAVE_BATCH)

    recheck.checks[0].finish(passed=False, failure_findings=())
    await recheck.settle_express()
    published_before_wave_end = recheck.published()
    await recheck.end_wave()

    assert published_before_wave_end == [(WAVE_BATCH, 0.0)]
    if recheck.service.outage_tally is not None:
        assert recheck.service.outage_tally.published_early == {NodeOfMiner.of("miner-a", node)}


@pytest.mark.asyncio
@pytest.mark.parametrize("reason_code", ["RENTAL_NOT_VERIFIED", "EXECUTOR_IMAGE_OUTDATED"])
async def test_a_failure_the_cycle_end_may_withhold_is_published_at_once_and_stays_withholdable(stand, reason_code: str) -> None:
    node = str(uuid4())
    recheck = stand(node)
    await recheck.request_recheck(node)
    await recheck.until_checks_started(1)
    recheck.start_wave()
    await recheck.let_the_wave_reach_the_lock()

    recheck.checks[0].finish(passed=False, failure_reason_code=reason_code, failure_findings=())
    await recheck.settle_express()
    published_before_the_cycle_end = recheck.published()
    wave = await recheck.end_wave()

    assert len(published_before_the_cycle_end) == 1
    assert recheck.service.outage_tally.published_early == set()  # else the rental-change rule would skip the node
    assert [row.failure_reason_code for row in wave.results_by_hotkey["miner-a"]] == [reason_code]


@pytest.mark.asyncio
@pytest.mark.parametrize("wave_reported_it_unreachable", [False, True])
async def test_a_failure_published_at_once_is_not_scored_when_the_nodes_rental_changed(
    stand, wave_reported_it_unreachable: bool
) -> None:
    node = str(uuid4())
    recheck = stand(node)
    await recheck.request_recheck(node)
    await recheck.until_checks_started(1)
    recheck.start_wave()
    await recheck.let_the_wave_reach_the_lock()
    tally = recheck.service.outage_tally
    if wave_reported_it_unreachable:
        tally.published_early.add(NodeOfMiner.of("miner-a", node))
    recheck.checks[0].finish(passed=False, failure_reason_code="RENTAL_NOT_VERIFIED", failure_findings=())
    await recheck.settle_express()
    wave = await recheck.end_wave()
    rental_started = NOTHING_RENTED.model_copy(update={"all_filler_containers_by_executor": {node: ["filler-1"]}})

    standing, withheld = await withhold_rental_change_verdicts(
        wave.results_by_hotkey, NOTHING_RENTED, rental_started, recheck.harness.redis_service, tally.published_early
    )

    assert recheck.published() == [(WAVE_BATCH, 0.0)]
    assert [verdict.result.executor_info.uuid for verdict in withheld] == [node]
    assert standing["miner-a"] == []


@pytest.mark.asyncio
async def test_a_recheck_right_after_the_waves_failure_replaces_it_while_the_miners_other_node_is_checked(stand) -> None:
    node, slow_node = str(uuid4()), str(uuid4())
    node_of_miner = NodeOfMiner.of("miner-a", node)
    recheck = stand(node, slow_node)
    recheck.start_wave()
    await recheck.until_checks_started(2)
    checks = {check.executor_id: check for check in recheck.checks}
    checks[node].finish(passed=False)
    await recheck.until(lambda: not recheck.service.node_locks.is_held(node))
    recheck.service.outage_tally.published_early.add(node_of_miner)
    recheck.service.outage_tally._is_unreachable_by_node[node_of_miner] = True
    held_of_slow_node = HeldReset(slow_node, {"miner_hotkey": "miner-a"})
    recheck.service.task_service.held_resets[WAVE_BATCH] = [
        HeldReset(node, {"miner_hotkey": "miner-a"}),
        held_of_slow_node,
    ]

    assert await recheck.request_recheck(node) == 1
    await recheck.until_checks_started(3)
    recheck.checks[2].finish(passed=True)
    await recheck.settle_express()
    checks[slow_node].finish(passed=True)
    wave = await recheck.end_wave()

    assert recheck.checks[2].first_pass is False
    assert recheck.published() == [(WAVE_BATCH, 1.0)]
    assert {row.executor_info.uuid: row.score for row in wave.results_by_hotkey["miner-a"]} == {node: 1.0, slow_node: 1.0}
    assert recheck.service.task_service.held_resets[WAVE_BATCH] == [held_of_slow_node]
    assert recheck.service.outage_tally.published_early == set()
    assert recheck.service.outage_tally.unreachable_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("why", ["rented", "no-verdict"])
async def test_the_wave_checks_a_node_itself_after_a_recheck_that_cannot_count_for_it(stand, why: str) -> None:
    node = str(uuid4())
    recheck = stand(node)
    await recheck.request_recheck(node)
    await recheck.until_checks_started(1)
    rented = RentedExecutorsResponse(executors={node: _rented_executor()}) if why == "rented" else NOTHING_RENTED
    recheck.start_wave(rented)
    await recheck.let_the_wave_reach_the_lock()

    recheck_ended_at = datetime.now(UTC)
    if why == "rented":
        recheck.checks[0].finish(passed=True)
    else:
        recheck.checks[0].finish(passed=False, failure_reason_code="GPU_POWER_TIER_STATE_UNKNOWN")
    await recheck.settle_express()
    await recheck.until_checks_started(2)
    recheck.checks[1].finish(passed=True)
    wave = await recheck.end_wave()

    assert recheck.checks[1].deadline_monotonic is not None  # what is left of the node's time after the wait
    assert recheck.published() == []  # the cycle publishes the wave's own row
    [row] = wave.results_by_hotkey["miner-a"]
    assert row.job_batch_id == WAVE_BATCH
    assert row.check_started_at >= recheck_ended_at  # the wait for the lock is not part of the check
    assert await recheck.harness.redis_service.get_executor_recheck_requests() == {node}  # its own answer still comes
    if why == "rented":
        assert recheck.harness.lane._recheck_runs[node] == 0  # the run without an answer spends none of the budget


@pytest.mark.asyncio
async def test_a_recheck_that_ends_after_the_wave_was_collected_is_only_published(stand, monkeypatch) -> None:
    node = str(uuid4())
    recheck = stand(node)
    await recheck.request_recheck(node)
    await recheck.until_checks_started(1)
    recheck.start_wave()
    await recheck.let_the_wave_reach_the_lock()
    monkeypatch.setattr(recheck.harness.settings, "JOB_TIME_OUT", 50.05)  # the wave stops waiting 50 s before it
    wave = await recheck.end_wave()

    recheck.checks[0].finish(passed=True)
    await recheck.settle_express()

    assert wave.results_by_hotkey == {}
    assert recheck.published() == [(EARLIER_BATCH, 1.0)]


def _rented_by(node: str, *pod_ids: str, gpu_count: int | None = 1) -> RentedExecutorsResponse:
    pods = [RentedPod(pod_id=pod_id, container_name=pod_id, ssh_port=40100, gpu_count=gpu_count) for pod_id in pod_ids]
    return RentedExecutorsResponse(executors={node: _rented_executor().model_copy(update={"pods": pods})})


@pytest.mark.asyncio
@pytest.mark.parametrize("passed", [True, False])
async def test_a_rented_node_is_rechecked_beside_an_open_wave_and_published_at_once(
    stand, monkeypatch, passed: bool
) -> None:
    node, slow_node = str(uuid4()), str(uuid4())
    rented = _rented_by(node, "pod-1")
    recheck = stand(node, slow_node)
    recheck.harness.lane.backend_client.get_all_rented_executors.return_value = rented
    recheck.service.is_rented_fleet_reachable = False
    monkeypatch.setattr(recheck.harness.settings, "RENTED_POD_SSH_PROBE_ENABLED", True)
    refused = ConnectOutcome(PodSshResult.REFUSED, 111)
    monkeypatch.setattr(pod_ssh_probe, "tcp_connect_fault", AsyncMock(return_value=refused))
    recheck.start_wave(rented)
    recheck.service.outage_tally.rented_executor_ids = frozenset({node})
    await recheck.until_checks_started(2)
    checks = {check.executor_id: check for check in recheck.checks}
    checks[node].finish(passed=not passed, is_rented=True, rental_pod_ids=["pod-1"], rented_gpu_count=1)
    await recheck.until(lambda: not recheck.service.node_locks.is_held(node))

    assert await recheck.request_recheck(node) == 1
    await recheck.until_checks_started(3)
    recheck.checks[2].finish(passed=passed, is_rented=True, rental_pod_ids=["pod-1"], rented_gpu_count=1)
    await recheck.settle_express()
    published_before_wave_end = recheck.published()
    checks[slow_node].finish(passed=True)
    wave = await recheck.end_wave()

    assert published_before_wave_end == [(WAVE_BATCH, 1.0 if passed else 0.0)]
    row = next(row for row in wave.results_by_hotkey["miner-a"] if row.executor_info.uuid == node)
    assert row.is_successful is passed
    assert [(seen.pod_id, seen.result, seen.fleet_ok) for seen in row.pod_ssh] == [
        ("pod-1", PodSshResult.REFUSED, False)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_probe_enabled", [True, False])
async def test_a_recheck_without_a_working_pod_ssh_probe_is_published_with_no_observations(
    stand, monkeypatch, is_probe_enabled: bool
) -> None:
    node = str(uuid4())
    recheck = stand(node)
    recheck.harness.lane.backend_client.get_all_rented_executors.return_value = _rented_by(node, "pod-1")
    monkeypatch.setattr(recheck.harness.settings, "RENTED_POD_SSH_PROBE_ENABLED", is_probe_enabled)
    monkeypatch.setattr(pod_ssh_probe, "tcp_connect_fault", AsyncMock(side_effect=RuntimeError("no sockets left")))
    await recheck.request_recheck(node)
    await recheck.until_checks_started(1)

    recheck.checks[0].finish(passed=True, is_rented=True)
    await recheck.settle_express()

    [call] = [
        call
        for call in recheck.service.spec_publisher.redis_service.publish.await_args_list
        if call.args[0] == MACHINE_SPEC_CHANNEL
    ]
    assert call.args[1]["pod_ssh"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pods_at_start", "pods_now"),
    [((), ("pod-1",)), (("pod-1",), ()), (("pod-1",), ("pod-2",))],
    ids=["rented-since", "rental-ended", "another-pod"],
)
async def test_a_node_whose_rental_changed_is_rechecked_once_the_cycle_is_recorded(
    stand, monkeypatch, pods_at_start: tuple[str, ...], pods_now: tuple[str, ...]
) -> None:
    node, other_node = str(uuid4()), str(uuid4())
    recheck = stand(node, other_node)
    monkeypatch.setattr(recheck.harness.settings, "EXPRESS_LANE_MAX_IN_FLIGHT", 1)
    at_start = _rented_by(node, *pods_at_start) if pods_at_start else NOTHING_RENTED
    recheck.service.wave_results.open(WAVE_BATCH, at_start)
    recheck.harness.lane.backend_client.get_all_rented_executors.return_value = (
        _rented_by(node, *pods_now) if pods_now else NOTHING_RENTED
    )

    assert await recheck.request_recheck(node) == 0
    assert await recheck.request_recheck(other_node) == 1  # the waiting node holds no launch slot
    await recheck.until_checks_started(1)
    recheck.checks[0].finish(passed=True)
    await recheck.settle_express()
    recheck.service.wave_results.close()
    assert await recheck.harness.lane.tick() == 0  # the cycle has not recorded its nodes yet
    recheck.service.wave_results.note_cycle_recorded()

    assert await recheck.harness.lane.tick() == 1
    await recheck.until_checks_started(2)
    assert recheck.checks[1].executor_id == node
    recheck.checks[1].finish(passed=True, is_rented=bool(pods_now))
    await recheck.settle_express()
    assert len(recheck.published()) == 2


@pytest.mark.asyncio
async def test_a_new_node_the_wave_checked_gets_no_first_pass_before_the_cycle_records_it(stand) -> None:
    new_node, validated_node = str(uuid4()), str(uuid4())
    recheck = stand(new_node)
    await recheck.harness.redis_service.mark_executors_validated([validated_node])
    recheck.start_wave()
    await recheck.until_checks_started(1)
    recheck.checks[0].finish(passed=False)
    await recheck.end_wave()
    recheck.harness.portal_api.get_all_executors.return_value = {"miner-a": [_portal_executor(new_node)]}

    assert await recheck.harness.lane.tick() == 0

    recheck.service.wave_results.note_cycle_recorded()
    assert await recheck.harness.lane.tick() == 1
    await recheck.until_checks_started(2)
    recheck.checks[1].finish(passed=True)
    await recheck.settle_express()
    assert recheck.checks[1].first_pass is True


@pytest.mark.asyncio
async def test_a_node_stays_locked_until_its_probe_container_is_removed_and_other_nodes_do_not_wait(
    stand, monkeypatch
) -> None:
    node, other_node = str(uuid4()), str(uuid4())
    recheck = stand(node, other_node)
    is_removed = asyncio.Event()
    lease = recheck.service.node_locks.take(NodeOfMiner.of("miner-a", node), CheckOwner.WAVE)
    teardown = asyncio.create_task(is_removed.wait(), name=rental_probe._teardown_task_name(lease.node))
    monkeypatch.setattr(rental_probe, "_TEARDOWNS_AFTER_VERDICT", {teardown})

    recheck.service.release_node_check(lease)
    recheck.start_wave()
    await recheck.until_checks_started(1)

    assert recheck.checks[0].executor_id == other_node
    assert recheck.service.node_locks.is_held(node)
    is_removed.set()
    await recheck.until_checks_started(2)
    assert recheck.checks[1].executor_id == node
    for check in recheck.checks:
        check.finish(passed=True)
    assert len((await recheck.end_wave()).results_by_hotkey["miner-a"]) == 2


@pytest.mark.asyncio
async def test_a_node_whose_lock_is_never_freed_costs_the_wave_only_that_node(stand, monkeypatch) -> None:
    node, other_node = str(uuid4()), str(uuid4())
    recheck = stand(node, other_node)
    recheck.service.node_locks.take(NodeOfMiner.of("miner-a", node), CheckOwner.EXPRESS)
    monkeypatch.setattr(recheck.harness.settings, "JOB_TIME_OUT", 120.2)
    started = time.monotonic()

    recheck.start_wave()
    await recheck.until_checks_started(1)
    recheck.checks[0].finish(passed=True)
    wave = await recheck.end_wave()

    assert [row.executor_info.uuid for row in wave.results_by_hotkey["miner-a"] if row.is_successful] == [other_node]
    assert time.monotonic() - started < 5
