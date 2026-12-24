"""The executor's verified-job record keeps the GPU anchor across every write, except a full set change (DAH-3457).

Through the real RedisService methods on a fakeredis server, in the order the ResultHandler calls them.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from neurons.validators.src.services.task.result_handler import ResultHandler
from services.redis_service import (
    RedisService,
)

from tests.helpers import build_state, default_executor

EXECUTOR = "11111111-1111-1111-1111-111111111111"


def _redis_service() -> RedisService:
    service = RedisService.__new__(RedisService)
    service.redis = FakeRedis(server=FakeServer())
    service.lock = asyncio.Lock()
    return service


OTHER = "22222222-2222-2222-2222-222222222222"


async def _holder(service, gpu_uuid):
    raw = await service.redis.get(f"gpu_anchor:holder:{gpu_uuid}")
    return raw.decode() if raw else None


async def _reanchor_result(service, context_factory, hotkey, executor_id, uuids, record, cleared=True):
    """The ResultHandler's result for a cycle whose identity checks cleared a re-anchor onto `uuids`, each seen free
    (`cleared` False: the identity check refused it, as a shadow cycle still passes)."""
    ctx = context_factory(
        executor=default_executor().model_copy(update={"uuid": executor_id}),
        miner_hotkey=hotkey,
        state=build_state(
            gpu_uuids=uuids,
            gpu_model_count=f"A100:{len(uuids.split(','))}",
            specs={"gpu": {"count": len(uuids.split(",")), "details": [{"uuid": u} for u in uuids.split(",")]}},
        ),
        verified=record,
        score=5.0,
        job_score=3.0,
        gpu_reanchor=True,
        gpu_reanchor_identity_cleared=cleared,
        gpu_reanchor_hardware_cleared=True,
        gpu_anchor_holders_seen={u: None for u in uuids.split(",")},
    )
    return await ResultHandler(redis_service=service, dry_run=False).handle_result(
        context=ctx,
        miner_info=SimpleNamespace(miner_hotkey=hotkey, job_batch_id="batch-1"),
        executor_info=ctx.executor,
        verified_job_info=record,
        log_text="x",
        success=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", [False, True], ids=["shadow", "enforce"])
async def test_the_node_losing_a_card_taken_in_the_same_cycle_keeps_its_old_anchor_and_scores_zero(
    context_factory, monkeypatch, enforce
):
    """Two nodes taking one fresh card in the same cycle: both checks saw it free; the second write finds another
    holder, keeps its old anchor (the next cycle's check refuses it) and its result scores 0 (shadow: unchanged)."""
    from core.config import settings

    monkeypatch.setattr(settings, "GPU_ATTESTATION_IDENTITY_ENFORCEMENT_ENABLED", enforce)
    service = _redis_service()
    service.publish = AsyncMock()
    await service.set_verified_job_info("hk", EXECUTOR, uuids="gpu-001", holders_seen={"gpu-001": None})
    await service.set_verified_job_info("hk2", OTHER, uuids="gpu-009", holders_seen={"gpu-009": None})
    first = await service.get_verified_job_info("hk", EXECUTOR)
    second = await service.get_verified_job_info("hk2", OTHER)

    winning = await _reanchor_result(service, context_factory, "hk", EXECUTOR, "gpu-005", first)
    losing = await _reanchor_result(service, context_factory, "hk2", OTHER, "gpu-005", second)
    assert (winning.score, winning.job_score) == (5.0, 3.0)
    if enforce:
        assert losing.score == 0 and losing.job_score == 0 and losing.log_status == "warning"
    else:
        assert (losing.score, losing.job_score) == (5.0, 3.0)
    # the result keeps the scrape for scoring and the checks; in every mode the lost set's specs are published as
    # None, so the backend keeps the stored node (and its rentals) and its GPU sync never takes the refused set
    assert winning.spec["gpu"] == losing.spec["gpu"] == {"count": 1, "details": [{"uuid": "gpu-005"}]}
    from services.machine_spec_publisher import published_spec

    assert published_spec(winning) == winning.spec
    assert published_spec(losing) is None
    # in every mode the lost write keeps the old anchor and adds nothing to the count the index build ranks records by
    after = await service.get_verified_job_info("hk2", OTHER)
    assert (after["uuids"], after["count"]) == (second["uuids"], second["count"])
    assert await _holder(service, "gpu-005") == f"hk:{EXECUTOR}"
    assert await _holder(service, "gpu-009") == f"hk2:{OTHER}"
