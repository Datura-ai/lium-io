"""DAH-7118: a cycle the rental-change rule (DAH-6564) withholds credits the node's last real pass instead, under the
ticket's spec of 30 Nov 15:32Z: (1) only what the rule withholds, (3) a real pass of the cycle before on the same
cycle-start layout, (4) the cap counted once and written before the swap, (5) the cycle-end pay flags and layout."""

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from core.config import settings
from core.validator import Validator
from core.wave_rollout import WaveRollout
from datura.requests.miner_requests import ExecutorSSHInfo
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from protocol.vc_protocol.compute_requests import (
    RentedExecutor,
    RentedExecutorsResponse,
    RentedPod,
)
from services.executor_rollout import (
    ExecutorRolloutTracker,
    RolloutWindow,
    carry_rental_change_passes,
    remember_rented_scored_results,
)
from services.machine_spec_publisher import MachineSpecPublisher
from services.miner_service import MinerService
from services.redis_service import (
    RedisService,
)
from services.task.models import JobResult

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


def _redis_service() -> RedisService:
    service = RedisService.__new__(RedisService)
    service.redis = FakeRedis(server=FakeServer())
    service.lock = asyncio.Lock()
    service.publish = AsyncMock()
    return service


MINER = "5Miner"


NODE = "node-1"


PORTS, RENTAL, GPU_USAGE = "INSUFFICIENT_PORTS", "RENTAL_NOT_VERIFIED", "GPU_USAGE_HIGH"


def _listed(
    pods: dict[str, list[str]] | None = None,
    fillers: dict[str, list[str]] | None = None,
    hotkey: str = MINER,
    ip: str = "203.0.113.5",
    port: str = "8080",
    owners: dict[str, str] | None = None,
    pod_fields: dict | None = None,
) -> RentedExecutorsResponse:
    executors = {
        uuid: RentedExecutor(
            miner_hotkey=hotkey,
            executor_ip_address=ip,
            executor_ip_port=port,
            pods=[RentedPod(pod_id=pod_id, container_name=f"c-{pod_id}", **(pod_fields or {})) for pod_id in ids],
        )
        for uuid, ids in (pods or {}).items()
    }
    return RentedExecutorsResponse(
        executors=executors, all_filler_containers_by_executor=fillers or {}, executor_owner_hotkeys=owners or {}
    )


def _fail(reason: str, uuid: str = NODE, batch: str = "batch-1", **fields):
    result = _failed(uuid, reason)
    result.job_batch_id = batch
    for name, value in fields.items():
        setattr(result, name, value)
    return result


OLD = "sha256:" + "a" * 64


T0 = datetime(2026, 9, 11, 7, 50, tzinfo=UTC)


J0 = 7500  # job block of the cycle in which the change is seen


class _FakeRedis:
    """The two RedisService calls the tracker makes, over a dict that outlives a tracker."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.store[key] = value

    async def publish(self, channel: str, message: dict) -> None:
        pass


def _tracker(redis: _FakeRedis, grace_cycles: int = 2) -> ExecutorRolloutTracker:
    return ExecutorRolloutTracker(redis_service=redis, grace_cycles=grace_cycles)


def _open_window(cycles_seen: int = 1, grace_cycles: int = 2) -> RolloutWindow:
    """The window as the tracker reports it in the cycle the change was seen (cycles_seen=1)."""
    return RolloutWindow(
        digest=NEW,
        previous_digest=OLD,
        started_at=T0,
        opened_job_block=J0,
        cycles_seen=cycles_seen,
        grace_cycles=grace_cycles,
    )


BLOCK = 1000
NO_ROLLOUT = RolloutWindow(
    digest=None, previous_digest=None, started_at=None, opened_job_block=None, cycles_seen=0, grace_cycles=0
)


@pytest.fixture(autouse=True)
def _enabled(monkeypatch):
    monkeypatch.setattr(settings, "RENTAL_CHANGE_CARRY_ENABLED", True)


def _owned(listed, owner):
    listed.default_job_owner_by_executor = {NODE: owner} if owner else {}
    return listed


def _idle_pass(batch="b0"):
    passed = _scored(NODE)
    passed.job_batch_id = batch
    passed.rental_pod_ids = []
    return passed


async def _previous_cycle(service, *results, block=BLOCK - 75):
    await remember_rented_scored_results({MINER: list(results)}, service, job_block=block)


async def _carry(results, start, end, service, block=BLOCK):
    cycle = {MINER: list(results)}
    await carry_rental_change_passes(cycle, service, start, end, {MINER: None}, set(), NO_ROLLOUT, job_block=block)
    return cycle[MINER]


def _filler_started(owner="lium", pods=None):
    return _listed(pods=pods), _owned(_listed(pods=pods, fillers={NODE: ["filler_a"]}), owner)


@pytest.mark.asyncio
async def test_a_credited_pass_is_used_once():
    service = _redis_service()
    await _previous_cycle(service, _idle_pass())
    [credited] = await _carry([_fail(GPU_USAGE)], *_filler_started(), service)
    await _previous_cycle(service, credited, block=BLOCK)
    failed = _fail(GPU_USAGE, batch="batch-2")

    assert await _carry([failed], *_filler_started(), service, block=BLOCK + 75) == [failed]
