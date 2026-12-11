"""A take-back stays within the node's own hotkey: a bare record is no hotkey's, so only its listed owner's move takes
its cards. A pass mark carried by the move keeps its remaining time and is never made permanent, and an identity
check that could not finish its reads hands on no holders."""
from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, patch

import pytest
from redis.asyncio.client import Pipeline as AioPipeline

from services.redis_service import VERIFIED_JOB_COUNT_KEY

from tests.helpers import make_context
from tests.test_gpu_attestation_identity_check import NEW, FakeCa, _ctx, _hw, _run
from tests.test_verified_job_anchor_record import _redis_service

BARE = "exec-e"


@pytest.fixture
def context_factory():
    def _factory(**overrides):
        return make_context(**overrides)

    return _factory


async def _holder(service, gpu_uuid):
    raw = await service.redis.get(f"gpu_anchor:holder:{gpu_uuid.lower()}")
    return raw.decode() if raw else None


async def _record(service, field):
    raw = await service.redis.hget(VERIFIED_JOB_COUNT_KEY, field)
    return json.loads(raw) if raw else {}


async def _mark(service, holder):
    raw = await service.redis.get(f"gpu_identity:pass:{holder}")
    return raw.decode() if raw else None


def _node(context_factory, ca, service, hotkey, executor, gpus, verified, reanchor=False):
    ctx = _ctx(context_factory, ca, lambda n: [_hw(u, serial=None) for u in gpus], gpus=tuple(gpus), redis=service)
    return ctx.model_copy(
        update={
            "executor": ctx.executor.model_copy(update={"uuid": executor, "address": f"{executor}.test"}),
            "miner_hotkey": hotkey,
            "gpu_reanchor": reanchor,
            "verified": verified or {},
        }
    )


async def _cycle(context_factory, ca, service, hotkey, executor, listed, gpus=(NEW,), enforce=True):
    """One cycle as the pipeline runs it: the record read (with the backend's listing), the check, the pass write."""
    record = await service.get_verified_job_info(hotkey, executor, listed)
    result = await _run(_node(context_factory, ca, service, hotkey, executor, gpus, record), ca, enforce, anchor=False)
    if result.passed:
        await service.set_verified_job_info(
            hotkey, executor, prev_info=record, uuids=",".join(gpus),
            holders_seen=result.updates.get("gpu_anchor_holders_seen"),
            attested=result.updates.get("gpu_attested_cards"), hw=result.updates.get("gpu_hw_cards"),
        )
    return result


# --- another hotkey with the bare record's executor id never takes its card, whichever node cycles first


@pytest.mark.asyncio
@pytest.mark.parametrize("order", ["unlisted_first", "listed_first"])
async def test_another_hotkey_with_the_bare_records_executor_id_never_takes_its_entry_from_the_listed_owner(
    context_factory, order
):
    ca = FakeCa()
    service = _redis_service()
    # before the index: the listed owner's record under the bare id, and another hotkey's record with the same id
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, BARE, json.dumps({"count": 50, "uuids": NEW}))
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, f"hk-x:{BARE}", json.dumps({"count": 2, "uuids": NEW}))
    assert await service.backfill_gpu_anchor_holders() is True
    assert await _holder(service, NEW) == BARE
    if order == "listed_first":
        assert (await _cycle(context_factory, ca, service, "hk-v", BARE, "hk-v")).passed is True
        assert await _holder(service, NEW) == f"hk-v:{BARE}"  # the merge repointed it before the write
    # the hotkey the backend does not list passes, and the entry stays where it was
    assert (await _cycle(context_factory, ca, service, "hk-x", BARE, "hk-v")).passed is True
    assert await _holder(service, NEW) == (f"hk-v:{BARE}" if order == "listed_first" else BARE)
    if order == "unlisted_first":
        # the listed owner's move then repoints the entry to it, and it passes on its card
        owner = await _cycle(context_factory, ca, service, "hk-v", BARE, "hk-v")
        assert owner.passed is True and (await _record(service, f"hk-v:{BARE}"))["uuids"] == NEW
        assert await _holder(service, NEW) == f"hk-v:{BARE}"


@pytest.mark.asyncio
async def test_an_executor_id_ending_in_a_bare_records_id_never_takes_its_card(context_factory):
    ca = FakeCa()
    service = _redis_service()
    odd = f"junk:{BARE}"  # not the bare id, though its field ends in it
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, BARE, json.dumps({"count": 50, "uuids": NEW}))
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, f"hk-x:{odd}", json.dumps({"count": 2, "uuids": NEW}))
    assert await service.backfill_gpu_anchor_holders() is True
    assert (await _cycle(context_factory, ca, service, "hk-x", odd, None)).passed is True
    assert await _holder(service, NEW) == BARE


# --- the carried mark's remaining time


@pytest.mark.asyncio
async def test_a_bare_mark_gone_by_its_pttl_read_is_not_carried():
    """The value was read, then PTTL said the key is gone (it expired between the two reads): nothing is carried."""
    service = _redis_service()
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, BARE, json.dumps({"count": 5, "uuids": NEW}))
    assert await service.backfill_gpu_anchor_holders() is True

    async def gone(self, name):
        return -2

    with patch.object(AioPipeline, "pttl", gone):
        await service.get_verified_job_info("hk-v", BARE, "hk-v")
    assert await _mark(service, f"hk-v:{BARE}") is None
    assert await _holder(service, NEW) == f"hk-v:{BARE}"


@pytest.mark.asyncio
async def test_a_bare_mark_that_expires_between_the_value_read_and_its_pttl_leaves_no_permanent_mark():
    service = _redis_service()
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, BARE, json.dumps({"count": 5, "uuids": NEW}))
    await service.redis.set(f"gpu_anchor:holder:{NEW.lower()}", BARE)
    await service.redis.set(f"gpu_identity:pass:{BARE}", "build:1", px=150)
    orig = AioPipeline.pttl

    async def slow(self, name):
        await asyncio.sleep(0.4)
        return await orig(self, name)

    with patch.object(AioPipeline, "pttl", slow):
        await service.get_verified_job_info("hk-v", BARE, "hk-v")
    assert await service.redis.pttl(f"gpu_identity:pass:hk-v:{BARE}") == -2  # no mark, never one without expiry


# --- an identity check that could not finish its reads hands on no holders


@pytest.mark.asyncio
async def test_an_identity_check_whose_write_failed_hands_on_no_holders_and_takes_nothing_back(context_factory):
    ca = FakeCa()
    service = _redis_service()
    dead, live = "hk:exec-old", "hk:exec-new"  # the same hotkey's record it no longer runs, and its running node
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, dead, json.dumps({"count": 50, "uuids": NEW}))
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, live, json.dumps({"count": 2, "uuids": NEW}))
    assert await service.backfill_gpu_anchor_holders() is True
    assert await _holder(service, NEW) == dead
    record = await _record(service, live)
    with patch.object(service, "write_atomically", AsyncMock(side_effect=RuntimeError("down"))):
        result = await _run(_node(context_factory, ca, service, "hk", "exec-new", [NEW], record), ca, True, anchor=False)
    assert result.passed is True and result.event is not None
    assert "gpu_anchor_holders_seen" not in result.updates
    assert (await _mark(service, live)).startswith("build:")  # its own mark was not renewed this cycle
    await service.set_verified_job_info(
        "hk", "exec-new", prev_info=record, uuids=NEW, holders_seen=result.updates.get("gpu_anchor_holders_seen")
    )
    assert await _holder(service, NEW) == dead
