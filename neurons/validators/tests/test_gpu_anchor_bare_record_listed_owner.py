"""A record from before the per-hotkey key (bare executor id) gives its cards only to the hotkey the backend lists for
that id, by the move in get_verified_job_info; a take-back never reaches it, and a pass that could not finish its
identity reads takes nothing back."""
from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import pytest

from services.redis_service import VERIFIED_JOB_COUNT_KEY

from tests.helpers import make_context
from tests.test_gpu_anchor_build_holders import _cycle, _holder, _mark
from tests.test_gpu_attestation_identity_check import NEW, FakeCa
from tests.test_verified_job_anchor_record import _redis_service

E = "exec-e"  # an executor id whose record is from before the per-hotkey key (bare)


@pytest.fixture
def context_factory():
    def _factory(**overrides):
        return make_context(**overrides)

    return _factory


@pytest.mark.asyncio
async def test_another_hotkey_with_a_bare_records_executor_id_never_takes_its_card_and_the_listed_owner_gets_it(
    context_factory,
):
    ca = FakeCa()
    service = _redis_service()
    # bare record of the id (listed owner hk-a), and a record of hk-b under the same id, both anchoring NEW pre-index
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, E, json.dumps({"count": 50, "uuids": NEW}))
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, f"hk-b:{E}", json.dumps({"count": 2, "uuids": NEW}))
    assert await service.backfill_gpu_anchor_holders() is True
    assert await _holder(service, NEW) == E
    # hk-b (not the listed hotkey) passes first: the bare record is another node's, so its entry stays
    assert await service.get_verified_job_info("hk-b", E, "hk-a") == {"count": 2, "uuids": NEW}
    assert (await _cycle(context_factory, ca, service, f"hk-b:{E}")).passed is True
    assert await _holder(service, NEW) == E
    # the listed owner's move repoints the entry to it, and it keeps passing on its card
    merged = await service.get_verified_job_info("hk-a", E, "hk-a")
    assert merged["uuids"] == NEW and await _holder(service, NEW) == f"hk-a:{E}"
    assert (await _cycle(context_factory, ca, service, f"hk-a:{E}")).passed is True
    assert await _holder(service, NEW) == f"hk-a:{E}"


@pytest.mark.asyncio
async def test_the_listed_owners_move_alone_gives_it_the_bare_card_before_its_write(context_factory):
    service = _redis_service()
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, E, json.dumps({"count": 50, "uuids": NEW}))
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, f"hk-a:{E}", json.dumps({"count": 1, "uuids": NEW}))
    assert await service.backfill_gpu_anchor_holders() is True
    assert await _holder(service, NEW) == E
    await service.get_verified_job_info("hk-a", E, "hk-a")
    assert await _holder(service, NEW) == f"hk-a:{E}"
    assert (await _mark(service, f"hk-a:{E}")).startswith("build:")


@pytest.mark.asyncio
async def test_a_pass_whose_identity_record_read_failed_after_the_holders_were_read_takes_nothing_back(
    context_factory,
):
    ca = FakeCa()
    service = _redis_service()
    dead, live = "hk:exec-dead", "hk:exec-live"
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, dead, json.dumps({"count": 50, "uuids": NEW}))
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, live, json.dumps({"count": 2, "uuids": NEW}))
    assert await service.backfill_gpu_anchor_holders() is True
    assert await _holder(service, NEW) == dead
    built = await _mark(service, live)
    with patch.object(service, "hmget", AsyncMock(side_effect=RuntimeError("read failed"))):
        result = await _cycle(context_factory, ca, service, live)
    assert result.passed is True and result.event.what_we_saw["identity_unread"] is True
    assert "gpu_anchor_holders_seen" not in result.updates
    assert await _holder(service, NEW) == dead
    assert await _mark(service, live) == built  # no renewal this cycle


@pytest.mark.asyncio
async def test_a_bare_mark_without_expiry_is_carried_without_expiry():
    service = _redis_service()
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, E, json.dumps({"count": 5, "uuids": NEW}))
    await service.redis.set(f"gpu_anchor:holder:{NEW.lower()}", E)
    await service.redis.set(f"gpu_identity:pass:{E}", "build:1")
    await service.get_verified_job_info("hk-a", E, "hk-a")
    assert await _mark(service, f"hk-a:{E}") == "build:1"
    assert await service.redis.pttl(f"gpu_identity:pass:hk-a:{E}") == -1
