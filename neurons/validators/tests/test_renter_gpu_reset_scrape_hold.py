"""DAH-4658: a scrape that finds no GPU while the renter resets them (or just after) is held, not a 0.

8x H200, 23 Oct: `nvidia-smi -r` on all 8 cards ran ~45 s, a cycle's scrape listed 0 GPUs and failed with
SCRAPE_FAILED_NO_GPU, and the node scored 0. The gpu_reset mark was never read: the scrape is fatal and ends the
pipeline before the checks that skip on it. The mark was also gone by the time a scrape that ended just after the
reset was judged.
"""
import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import redis.asyncio as aioredis
from core.config import settings
from core.validator import Validator
from core.wave_rollout import WaveRollout
from datura.requests.miner_requests import ExecutorSSHInfo
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from neurons.validators.src.services.task.messages import MachineSpecMessages as Msg
from neurons.validators.src.services.task.messages import RentalVerificationMessages
from protocol.vc_protocol.compute_requests import (
    FillerRevenueByGpuConfig,
    RentedExecutor,
    RentedExecutorsResponse,
    RentedPod,
)
from protocol.vc_protocol.validator_requests import ContainerState, PodContainerState
from services.executor_rollout import (
    ExecutorRolloutTracker,
    _idle_passes,
    carry_renter_gpu_reset_results,
    remember_rented_scored_results,
    session_kept_hotkeys,
)
from services.machine_spec_publisher import MachineSpecPublisher
from services.miner_service import MinerService
from services.redis_service import (
    RedisService,
    last_scored_result_key,
)
from services.task.messages import (
    GpuPowerLimitMessages,
    VerifyXMessages,
)
from services.task.models import JobResult, build_msg

NEW = "sha256:" + "b" * 64


def _executor(uuid: str) -> ExecutorSSHInfo:
    return ExecutorSSHInfo(
        uuid=uuid,
        address="203.0.113.5",
        port=8080,
        ssh_username="root",
        ssh_port=2200,
        python_path="/usr/bin/python3",
        root_dir="/root/app",
    )


def _failed(
    uuid: str,
    reason: str | None,
    *,
    observed_digest: str | None = None,
    image_status: str | None = None,
) -> JobResult:
    """A result the way TaskService builds one for a run that ended without a score."""
    spec = None
    report = None
    if observed_digest is not None or image_status is not None:
        spec = {
            "docker": {
                "container_id": "c1",
                "containers": [{"container_id": "c1", "name": "executor-executor-1", "digest": observed_digest}],
            }
        }
    if image_status is not None:
        report = {
            "status": image_status,
            "observed_digest": observed_digest,
            "expected_ref": "daturaai/compute-subnet-executor:latest",
            "expected_digest": NEW,
        }
    return JobResult(
        spec=spec,
        executor_info=_executor(uuid),
        score=0,
        job_score=0,
        job_batch_id="batch-1",
        log_status="error",
        log_text="x",
        failure_reason_code=reason,
        executor_image_report=report,
    )


def _scored(uuid: str) -> JobResult:
    return JobResult(
        spec={},
        executor_info=_executor(uuid),
        score=1.0,
        job_score=1.0,
        job_batch_id="batch-1",
        log_status="info",
        log_text="ok",
        gpu_model="H100",
        gpu_count=8,
    )


def _validator_process(tracker: ExecutorRolloutTracker) -> Validator:
    validator_process = Validator()
    validator_process.miner_service = _miner_service({})
    validator_process.rollout = WaveRollout(tracker, validator_process.miner_service.task_service, {})
    return validator_process


def _miner_service(published: dict[tuple[str, str], list[dict]]) -> MinerService:
    service = MinerService.__new__(MinerService)
    service.spec_publisher = MachineSpecPublisher(AsyncMock())
    service.spec_publisher.cycle_published_availability = published
    service.spec_publisher.publish_machine_specs = AsyncMock()
    service.task_service = SimpleNamespace(take_held_resets=lambda job_batch_id: [])
    return service
POD_ID = "pod-1"


def _redis_service() -> RedisService:
    service = RedisService.__new__(RedisService)
    service.redis = FakeRedis(server=FakeServer())
    service.lock = asyncio.Lock()
    service.publish = AsyncMock()
    return service


@pytest.fixture(autouse=True)
def _lock_release_without_lua(monkeypatch):
    # fakeredis runs no Lua without lupa (not a dependency): release the pod lock with a plain DEL
    monkeypatch.setattr(aioredis.lock.Lock, "do_release", lambda self, expected_token: self.redis.delete(self.name))


# the cycle's job block, and the one of the cycle before it, which vouched for the kept result it wrote
JOB_BLOCK = 7500
PREV_BLOCK = JOB_BLOCK - settings.BLOCKS_FOR_JOB


def _rented_scored(uuid: str):
    """A rented result with the nested models a real run carries, so the Redis round trip is the real one."""
    result = _scored(uuid)
    result.is_rented = True
    result.spec = {"gpu": {"count": 8, "details": [{"name": "H100"}]}}
    result.validation_event = build_msg(event="Validation completed", reason="VALIDATION_COMPLETED", severity="info", impact="")
    result.pod_states = [
        PodContainerState(pod_id=POD_ID, container_state=ContainerState.RUNNING, observed_at=datetime.now(UTC))
    ]
    result.rental_pod_ids = [POD_ID]
    result.rented_gpu_count = 8
    return result


async def _carry_then_withhold(service, results, rented_executor_ids=frozenset({"node-1"})):
    """The cycle's order: carry before the duplicate pass and the GPU count, withhold after."""
    job_results = {"5Miner": results}
    # the snapshot and the cycle-end read list the same rental (pod POD_ID) on the same nodes: nothing changed
    at_end = _rented_executors(*rented_executor_ids)
    await carry_renter_gpu_reset_results(job_results, service, rented_executor_ids, at_end, {}, at_end, job_block=JOB_BLOCK)
    validator_process = _validator_process(ExecutorRolloutTracker(redis_service=MagicMock(), grace_cycles=0))
    window = MagicMock(covers=lambda _: False)
    return await validator_process.rollout.withhold_verdicts_for_rollout(job_results, 7500, "batch-2", window)


@pytest.mark.asyncio
async def test_a_carried_score_takes_the_pay_flags_of_this_cycle_and_a_fresh_ban():
    service = _redis_service()
    previous = _rented_scored("node-1")
    previous.spec["gpu"]["details"][0]["uuid"] = "GPU-banned"
    previous.is_spot = previous.is_on_spot_pay_list = previous.provider_discord_connected = True
    previous.gpu_model = "NVIDIA H100 80GB HBM3"
    previous.default_job_owner, previous.has_lium_filler, previous.filler_revenue_per_gpu_hour = "miner", False, 9.0
    await remember_rented_scored_results({"5Miner": [previous]}, service, job_block=PREV_BLOCK)
    held = _failed("node-1", Msg.SCRAPE_GPU_RESET_IN_PROGRESS.reason)
    held.is_spot = held.is_on_spot_pay_list = held.provider_discord_connected = False
    held.is_provider_email_held = held.is_new_rentals_paused = held.is_flex = True
    held.default_job_owner, held.has_lium_filler = "lium", True
    job_results = {"5Miner": [held]}
    rented_data = _rented_executors(
        "node-1",
        banned_provider_guids=["GPU-banned"],
        filler_revenue_by_gpu_config=[
            FillerRevenueByGpuConfig(base_model="H100", gpu_count=8, usd_per_gpu_hour=2.5, gpu_hours=10_000)
        ],
    )

    await carry_renter_gpu_reset_results(job_results, service, {"node-1"}, rented_data, {}, rented_data, job_block=JOB_BLOCK)

    [carried] = job_results["5Miner"]
    assert carried.carried_for_renter_gpu_reset is True
    assert (carried.is_spot, carried.is_on_spot_pay_list, carried.provider_discord_connected) == (False, False, False)
    assert carried.is_provider_email_held is True
    assert carried.is_flex is True
    assert carried.is_provider_banned is True
    assert (carried.is_new_rentals_paused, carried.default_job_owner, carried.has_lium_filler) == (True, "lium", True)
    # this cycle's filler average for the carried configuration (8x H100), not the held scrape's
    assert carried.filler_revenue_per_gpu_hour == 2.5
    assert carried.filler_revenue_usd_per_hour == 2.5 * 10_000 / 24


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason", [RentalVerificationMessages.NO_TASK_TIME.reason, VerifyXMessages.NO_TASK_TIME.reason]
)
async def test_a_second_no_task_time_cycle_without_a_pass_between_is_withheld(reason):
    # review: a node that stalls its checks past the task's time cannot keep its last pass's score
    service = _redis_service()
    await remember_rented_scored_results({"5Miner": [_rented_scored("node-1")]}, service, job_block=PREV_BLOCK)

    first, _ = await _carry_then_withhold(service, [_failed("node-1", reason)])
    await remember_rented_scored_results(first, service, job_block=PREV_BLOCK)
    second, withheld = await _carry_then_withhold(
        service, [_failed("node-1", reason)]
    )

    assert [r.carried_for_renter_gpu_reset for r in first["5Miner"]] == [True]
    assert second == {"5Miner": []}
    assert [w.result.executor_info.uuid for w in withheld] == ["node-1"]
    assert session_kept_hotkeys(withheld) == set()


def _rented_executors(*executor_ids: str, **fields) -> RentedExecutorsResponse:
    rented = RentedExecutor(
        miner_hotkey="5Miner",
        executor_ip_address="203.0.113.5",
        executor_ip_port="22",
        pods=[RentedPod(pod_id=POD_ID, container_name="tenant-123", gpu_count=8)],
    )
    return RentedExecutorsResponse(executors={executor_id: rented for executor_id in executor_ids}, **fields)


def _listed(**pods: int | None) -> RentedExecutorsResponse:
    """node-1 as the backend lists it: no rental when no pod is given, else one rental with these pods' GPU counts."""
    if not pods:
        return RentedExecutorsResponse(executors={})
    return RentedExecutorsResponse(
        executors={
            "node-1": RentedExecutor(
                miner_hotkey="5Miner",
                executor_ip_address="203.0.113.5",
                executor_ip_port="22",
                pods=[RentedPod(pod_id=pod_id, container_name=pod_id, gpu_count=n, status="RUNNING") for pod_id, n in pods.items()],
            )
        }
    )


def _kept(pods: dict[str, int | None] | None) -> JobResult:
    """The node's last pass as ResultHandler kept it: scored idle ({}), rented with these pods, or before the field (None)."""
    result = _scored("node-1")
    if pods is None:
        return result
    result.is_rented = bool(pods)
    result.rental_pod_ids = sorted(pods)
    result.rented_gpu_count = sum(n for n in pods.values() if n) or None if pods else None
    return result


NO_TIME = RentalVerificationMessages.NO_TASK_TIME.reason
SEEN_RENTED = RentalVerificationMessages.RENTED_SINCE_THE_SNAPSHOT.reason
GPU_RESET = Msg.SCRAPE_GPU_RESET_IN_PROGRESS.reason
POWER_TIER = GpuPowerLimitMessages.TIER_STATE_UNKNOWN.reason

# (kept pass, snapshot, what the held cycle saw, cycle-end read, carried): one row per rental timeline. The rule:
# a kept pass carries only for the exact rental state, no rental or the same pod ids, seen at the cycle's start and
# at its end read, with no change seen during it.
RENTAL_TIMELINES = [
    ({}, {}, NO_TIME, {}, True),  # no rental all along
    ({"pod-a": 8}, {"pod-a": 8}, NO_TIME, {"pod-a": 8}, True),  # rented the whole cycle by the same rental
    ({"pod-a": 2}, {"pod-a": 2}, NO_TIME, {"pod-a": 2}, True),  # split node, the same 2-GPU rental throughout
    ({"pod-a": 8}, {"pod-a": 8}, GPU_RESET, {"pod-a": 8}, True),  # the renter's own GPU reset, same rental
    ({}, {}, SEEN_RENTED, {"pod-a": 2}, False),  # starts after the snapshot, still rented at the end read
    ({}, {}, NO_TIME, {"pod-a": 2}, False),  # starts after the snapshot, the check never saw it
    ({}, {}, SEEN_RENTED, {}, False),  # starts and ends inside the cycle
    ({"pod-a": 8}, {"pod-a": 8}, NO_TIME, {}, False),  # ends before the end read
    ({"pod-a": 8}, {"pod-a": 8}, NO_TIME, {"pod-b": 8}, False),  # a new rental replaces the old one inside the cycle
    ({"pod-a": 8}, {"pod-b": 8}, NO_TIME, {"pod-b": 8}, False),  # the kept pass was scored with the old rental
    ({"pod-a": 2}, {"pod-a": 2, "pod-b": 2}, NO_TIME, {"pod-a": 2, "pod-b": 2}, False),  # split node, a second rental
    ({"pod-a": 2}, {"pod-a": 2}, NO_TIME, {"pod-a": 3}, False),  # same pod, other GPU count: not the same allocation
    ({"pod-a": 8}, {"pod-a": 8}, NO_TIME, {"pod-a": None}, False),  # the end read cannot count the rental's GPUs
    ({"pod-a": None}, {"pod-a": None}, NO_TIME, {"pod-a": None}, False),  # nobody knows the rented GPU count
    (None, {}, NO_TIME, {}, False),  # a pass kept before rental pod ids were recorded
    ({}, {}, GPU_RESET, {}, False),  # the GPU-reset carry stands for a rented node only
    ({}, {}, NO_TIME, None, False),  # no end read
    ({"pod-a": 8}, {"pod-a": 8}, NO_TIME, None, False),  # no end read for a rented node
    ({"pod-a": 2}, {"pod-a": 2}, GPU_RESET, None, True),  # no end read: the reset's own scrape saw the start rental
    ({}, {}, SEEN_RENTED, None, False),  # a rental seen starting, then no end read
    # stand check at c795850: an unconfirmed power tier on a rented node carries on the start snapshot, as on main
    ({"pod-a": 8}, {"pod-a": 8}, POWER_TIER, None, True),
    ({}, {}, POWER_TIER, None, False),  # the power-tier carry stands for a rented node only
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("kept", "start", "reason", "end", "carried"), RENTAL_TIMELINES)
async def test_a_kept_pass_carries_only_for_the_exact_rental_state_seen_at_both_ends_of_the_cycle(
    kept, start, reason, end, carried
):
    """Reviews at 1601cba and 1b092ea: one rule for every hold, over each rental timeline. A carried pass is paid from
    the pool its rental state put it in, so any other state is withheld, never scored or paid, and the kept pass is
    dropped: the state it was scored with is gone."""
    service = _redis_service()
    await remember_rented_scored_results({"5Miner": [_kept(kept)]}, service, job_block=PREV_BLOCK)
    job_results = {"5Miner": [_failed("node-1", reason)]}

    await carry_renter_gpu_reset_results(
        job_results, service, set(), _listed(**start), {}, None if end is None else _listed(**end), job_block=JOB_BLOCK
    )

    [result] = job_results["5Miner"]
    assert result.carried_for_renter_gpu_reset is carried
    if carried:
        assert (result.is_rented, result.rented_gpu_count) == (bool(kept), _kept(kept).rented_gpu_count)
    else:
        # dropped when the state the pass was scored with is gone, a change seen by the cycle itself included; kept
        # when a read is missing and nothing was seen to change, and for an idle pass a GPU-reset hold cannot use
        dropped = reason == SEEN_RENTED or (end is not None and reason != GPU_RESET) or not _kept(kept).is_rented
        assert (await service.get(last_scored_result_key("5Miner", "node-1")) is None) is dropped
    assert ("5Miner", "node-1") not in _idle_passes  # an idle pass is taken by the cycle that reads it
