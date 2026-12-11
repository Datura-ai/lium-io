"""Cards the one-time anchor index gave to a record: who may take them back, and what a record move carries.

Through the real identity check and RedisService methods on a fakeredis server.
"""
from __future__ import annotations

import json
import time

import pytest

from services.redis_service import GPU_HOLDER_RELEASE_SECONDS, VERIFIED_JOB_COUNT_KEY

from tests.helpers import make_context
from tests.test_gpu_attestation_identity_check import NEW, OLD, FakeCa, _ctx, _hw, _identity_of, _row, _run
from tests.test_verified_job_anchor_record import _redis_service

BARE = "exec-x"
WINNER = "hk-v:exec-v"  # the build's pick (higher count), a live node
LOSER = "hk-a:exec-a"  # another record anchoring the same card before the index existed
EXTRA = "GPU-77777777-7777-4777-8777-777777777777"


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


async def _mark(service, field):
    raw = await service.redis.get(f"gpu_identity:pass:{field}")
    return raw.decode() if raw else None


def _node(context_factory, ca, service, field, gpus, verified, card=None):
    hotkey, _, executor = field.rpartition(":")
    rows = (lambda n: [_row(u, card, n) for u in gpus]) if card else (lambda n: [_hw(u, serial=None) for u in gpus])
    ctx = _ctx(context_factory, ca, rows, gpus=tuple(gpus), redis=service)
    return ctx.model_copy(
        update={
            "executor": ctx.executor.model_copy(update={"uuid": executor, "address": f"{executor}.test"}),
            "miner_hotkey": hotkey,
            "gpu_reanchor": False,
            "verified": verified or {},
        }
    )


async def _cycle(context_factory, ca, service, field, gpus=(NEW,), enforce=False, card=None):
    """One cycle of the node at `field` on its own anchor (attesting `card` if given): the identity check, then (if it
    passed) the pass write."""
    hotkey, _, executor = field.rpartition(":")
    record = await _record(service, field)
    result = await _run(_node(context_factory, ca, service, field, gpus, record, card), ca, enforce, anchor=False)
    if result.passed:
        await service.set_verified_job_info(
            hotkey, executor, prev_info=record, uuids=",".join(gpus),
            holders_seen=result.updates.get("gpu_anchor_holders_seen"),
            attested=result.updates.get("gpu_attested_cards"), hw=result.updates.get("gpu_hw_cards"),
        )
    return result


# --- two live nodes under different hotkeys the build ranked: the build's pick stands whoever passes first


@pytest.mark.asyncio
async def test_a_node_the_build_ranked_second_never_takes_the_card_from_a_live_node_under_another_hotkey(
    context_factory,
):
    ca = FakeCa()
    service = _redis_service()
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, WINNER, json.dumps({"count": 40, "uuids": NEW}))
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, LOSER, json.dumps({"count": 2, "uuids": NEW}))
    assert await service.backfill_gpu_anchor_holders() is True
    assert await _holder(service, NEW) == WINNER and (await _mark(service, WINNER)).startswith("build:")
    # the second-ranked node's cycle runs before the build's pick has passed once
    assert (await _cycle(context_factory, ca, service, LOSER)).passed is True
    assert await _holder(service, NEW) == WINNER
    assert (await _cycle(context_factory, ca, service, WINNER)).passed is True
    # the second-ranked node then moves its set (adds a free card, keeps NEW): the entry stays with the build's pick
    loser = await _record(service, LOSER)
    lost = await service.set_verified_job_info(
        "hk-a", "exec-a", prev_info={**loser, "uuids": ""}, uuids=f"{NEW},{EXTRA}",
        holders_seen={NEW.lower(): WINNER, EXTRA.lower(): None},
    )
    assert lost is False and (await _record(service, LOSER))["anchored_at"] > 0
    assert await _holder(service, NEW) == WINNER
    assert (await _cycle(context_factory, ca, service, WINNER)).passed is True


# --- moving a record from before the per-hotkey key into the listed hotkey's record


@pytest.mark.asyncio
@pytest.mark.parametrize("merge", [False, True], ids=["no_merge", "merge"])
async def test_a_merge_into_a_record_with_another_anchor_releases_the_cards_it_does_not_anchor(context_factory, merge):
    ca = FakeCa()
    service = _redis_service()
    live = "hk-l:exec-l"  # a live node that anchored NEW before the index too; the build ranked the bare record first
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, BARE, json.dumps({"count": 50, "uuids": NEW}))
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, live, json.dumps({"count": 1, "uuids": NEW}))
    assert await service.backfill_gpu_anchor_holders() is True
    assert await _holder(service, NEW) == BARE
    if merge:
        # a cycle of the bare id's owner before the listing anchored other, free cards and passed its check
        await service.set_verified_job_info("owner-hk", BARE, uuids=OLD, holders_seen={OLD.lower(): None})
        await service.redis.set(f"gpu_identity:pass:owner-hk:{BARE}", str(time.time()))
        merged = await service.get_verified_job_info("owner-hk", BARE, "owner-hk")
        assert merged["uuids"] == OLD and merged["count"] == 51
        assert await _holder(service, OLD) == f"owner-hk:{BARE}"
        assert await _holder(service, NEW) is None and await _mark(service, BARE) is None
    # the live node passes on its own anchor: it fills a released entry, and never takes one from the bare record
    assert (await _cycle(context_factory, ca, service, live)).passed is True
    assert await _holder(service, NEW) == (live if merge else BARE)
    if merge:
        # across hotkeys the holder's attested card is held against a claim attesting that same card
        card = ca.card()
        await service.redis.set(f"gpu_anchor:attested:{NEW.lower()}", f"{live} {_identity_of(ca, card)}")
        taker = await _cycle(context_factory, ca, service, "taker-hk:exec-t", enforce=True, card=card)
        assert not taker.passed and await _holder(service, NEW) == live
        # shadow keeps the score, and the anchor write still never takes the held card
        taker = await _cycle(context_factory, ca, service, "taker-hk:exec-t", card=card)
        assert taker.passed and await _holder(service, NEW) == live
        assert (await _cycle(context_factory, ca, service, live)).passed is True


@pytest.mark.asyncio
async def test_a_moved_record_keeps_the_pass_mark_the_index_gave_it_with_its_time_left():
    service = _redis_service()
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, BARE, json.dumps({"count": 50, "uuids": NEW}))
    assert await service.backfill_gpu_anchor_holders() is True
    built = await _mark(service, BARE)
    assert built.startswith("build:")
    await service.get_verified_job_info("owner-hk", BARE, "owner-hk")
    assert await _holder(service, NEW) == f"owner-hk:{BARE}"
    assert await _mark(service, f"owner-hk:{BARE}") == built and await _mark(service, BARE) is None
    assert 0 < await service.redis.pttl(f"gpu_identity:pass:owner-hk:{BARE}") <= GPU_HOLDER_RELEASE_SECONDS * 1000


@pytest.mark.asyncio
async def test_a_record_left_beside_its_identical_copy_is_moved_once_not_added_twice():
    service = _redis_service()
    record = {"count": 50, "failed": 1, "spec": "1x", "uuids": NEW}
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, BARE, json.dumps(record))
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, f"owner-hk:{BARE}", json.dumps(record))  # written, never deleted
    merged = await service.get_verified_job_info("owner-hk", BARE, "owner-hk")
    assert (merged["count"], merged["failed"]) == (50, 1)
    assert await service.redis.hget(VERIFIED_JOB_COUNT_KEY, BARE) is None
