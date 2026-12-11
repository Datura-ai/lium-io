"""A node's hold on its cards and the verdicts about them rest only on what is anchored and what was read:

- a passing check renews the hold only when it covered every card the record anchors;
- a judgement that records nothing is returned only on a read that still holds at its end;
- whether a card's entry was taken after a node's own anchor is decided by order numbers that never tie;
- a node that passes listing only some of its anchored cards re-anchors to them in that cycle: it holds the rest with
  no gap, and the dropped card is free to another record only from that write on.
"""
from __future__ import annotations

import time

import pytest
import redis.asyncio.client

from tests.helpers import make_context
from tests.test_gpu_anchor_cross_hotkey_needs_attestation import _attests, _cycle, _get, _identity_of
from tests.test_gpu_attestation_identity_check import NEW, OLD, FakeCa, _ctx, _hw, _judge, _refused, _row
from tests.test_verified_job_anchor_record import _redis_service


@pytest.fixture
def context_factory():
    def _factory(**overrides):
        return make_context(**overrides)

    return _factory


def _hw_rows(*gpus):
    return lambda n: [_hw(u) for u in gpus]


@pytest.mark.asyncio
async def test_a_pass_on_cards_not_anchored_yet_does_not_renew_the_hold_on_the_anchored_ones(context_factory):
    ca = FakeCa()
    service = _redis_service()
    assert (await _cycle(context_factory, ca, service, "hk-a", "exec-a", _hw_rows(OLD), (OLD,))).passed
    mark = "gpu_identity:pass:hk-a:exec-a"
    await service.redis.set(mark, "earlier")
    # a replacement set passes the check, and its anchor write never commits
    other = await _cycle(
        context_factory, ca, service, "hk-a", "exec-a", _hw_rows(NEW), (NEW,), reanchor=True, write=False
    )
    assert other.passed
    assert await _get(service, mark) == "earlier"
    # a pass over the anchored cards renews it
    assert (await _cycle(context_factory, ca, service, "hk-a", "exec-a", _hw_rows(OLD), (OLD,))).passed
    assert await _get(service, mark) != "earlier"


@pytest.mark.asyncio
async def test_a_judgement_whose_read_changed_before_its_end_reads_again(context_factory):
    ca = FakeCa()
    card = ca.card()
    identity = await _identity_of(context_factory, ca, card)
    service = _redis_service()
    ctx = _ctx(context_factory, ca, _attests(card), gpus=(NEW,), redis=service)
    ctx = ctx.model_copy(
        update={
            "executor": ctx.executor.model_copy(update={"uuid": "exec-b", "address": "exec-b.test"}),
            "miner_hotkey": "hk-b",
            "verified": {},
        }
    )
    assert await service.backfill_gpu_anchor_holders() is True  # built: the judgement's first read is its only one
    real = service.mget
    taken = []

    async def mget(keys):
        values = await real(keys)
        if not taken:
            # another hotkey's anchor write takes the card with its proof right after the judgement's first read
            taken.append(True)
            await service._write_record(
                "hk-a:exec-a", lambda current: {"count": 1, "uuids": NEW}, {}, passed=True, attested={NEW: identity}
            )
            await service.redis.set("gpu_identity:pass:hk-a:exec-a", str(time.time()))
        return values

    service.mget = mget
    assert await _judge(ctx, ca) == "cards_withheld"
    assert taken


@pytest.mark.asyncio
async def test_an_entry_taken_in_the_same_second_as_the_anchor_it_took_from_still_holds(context_factory, monkeypatch):
    ca = FakeCa()
    service = _redis_service()
    now = int(time.time())
    monkeypatch.setattr(time, "time", lambda: float(now))  # both anchors are set in one second
    assert (await _cycle(context_factory, ca, service, "hk", "exec-a", _hw_rows(NEW), (NEW,))).passed
    await service.redis.delete("gpu_identity:pass:hk:exec-a")  # its hold lapsed
    assert (await _cycle(context_factory, ca, service, "hk", "exec-b", _hw_rows(NEW), (NEW,))).passed
    assert await _get(service, f"gpu_anchor:holder:{NEW.lower()}") == "hk:exec-b"
    monkeypatch.undo()
    # the node the card was taken from still anchors it: the card is held against it, not scored for it
    again = await _cycle(context_factory, ca, service, "hk", "exec-a", _hw_rows(NEW), (NEW,), write=False)
    assert _refused(again) and again.event.what_we_saw["refused"]["listed_by_another_node"] == [NEW]


@pytest.mark.asyncio
async def test_of_two_anchor_writes_racing_for_a_free_card_the_one_ordered_later_holds_it(monkeypatch):
    """The first write has read and watched the card's entry and drawn its number when the second commits whole: the
    first aborts, reads again and loses the claim; the entry carries the number of the write that took it."""
    service = _redis_service()
    await service.set_verified_job_info("hk", "e1", uuids=OLD, holders_seen={OLD.lower(): None})
    record = await service.get_verified_job_info("hk", "e1", "hk")
    real = redis.asyncio.client.Pipeline.incr
    drawn = []

    async def incr(pipe, name, *args, **kwargs):
        value = await real(pipe, name, *args, **kwargs)
        if name == "gpu_anchor:seq" and not drawn:
            drawn.append(value)
            # the second writer commits whole, between the first one's watch and its commit
            assert not await service.set_verified_job_info("hk", "e2", uuids=NEW, holders_seen={NEW.lower(): None})
        return value

    monkeypatch.setattr(redis.asyncio.client.Pipeline, "incr", incr)
    lost = await service.set_verified_job_info(
        "hk", "e1", prev_info={**record, "uuids": ""}, uuids=NEW, holders_seen={NEW.lower(): None}
    )
    monkeypatch.undo()

    assert drawn and lost is True
    assert await _get(service, f"gpu_anchor:holder:{NEW.lower()}") == "hk:e2"
    assert int(await _get(service, f"gpu_anchor:since:{NEW.lower()}")) > drawn[0]
    assert (await service.get_verified_job_info("hk", "e1", "hk"))["uuids"] == OLD


async def _two_card_node(context_factory, ca, service):
    """hk-a's node anchors NEW and OLD, each attested; returns their cards."""
    kept, dropped = ca.card(), ca.card()
    rows = lambda n: [_row(NEW, kept, n), _row(OLD, dropped, n)]  # noqa: E731
    assert (await _cycle(context_factory, ca, service, "hk-a", "exec-a", rows, (NEW, OLD))).passed
    return kept, dropped


async def _drops_one(context_factory, ca, service, kept):
    return await _cycle(context_factory, ca, service, "hk-a", "exec-a", _attests(kept), (NEW,))


@pytest.mark.asyncio
async def test_a_node_that_drops_a_card_and_passes_holds_the_rest_under_a_new_anchor_in_that_cycle(context_factory):
    ca = FakeCa()
    service = _redis_service()
    kept, _ = await _two_card_node(context_factory, ca, service)
    mark = "gpu_identity:pass:hk-a:exec-a"
    await service.redis.set(mark, "earlier")
    assert (await _drops_one(context_factory, ca, service, kept)).passed
    assert (await service.get_verified_job_info("hk-a", "exec-a", "hk-a"))["uuids"] == NEW
    assert await _get(service, mark) != "earlier"  # renewed by the re-anchor's own write
    assert await _get(service, f"gpu_anchor:holder:{NEW.lower()}") == "hk-a:exec-a"
    assert await _get(service, f"gpu_anchor:holder:{OLD.lower()}") is None


@pytest.mark.asyncio
async def test_after_a_drop_another_node_listing_the_remaining_card_is_refused(context_factory):
    ca = FakeCa()
    service = _redis_service()
    kept, _ = await _two_card_node(context_factory, ca, service)
    assert (await _drops_one(context_factory, ca, service, kept)).passed
    spoof = await _cycle(context_factory, ca, service, "hk-s", "exec-s", _attests(kept), (NEW,))
    assert _refused(spoof) and spoof.event.what_we_saw["refused"]["listed_by_another_node"] == [NEW]


@pytest.mark.asyncio
async def test_the_dropped_card_can_be_claimed_by_another_record_only_after_the_re_anchor(context_factory):
    ca = FakeCa()
    service = _redis_service()
    kept, dropped = await _two_card_node(context_factory, ca, service)
    rows = lambda n: [_row(OLD, dropped, n)]  # noqa: E731
    early = await _cycle(context_factory, ca, service, "hk-o", "exec-o", rows, (OLD,))
    assert _refused(early)
    assert (await _drops_one(context_factory, ca, service, kept)).passed
    assert (await _cycle(context_factory, ca, service, "hk-o", "exec-o", rows, (OLD,))).passed
    assert await _get(service, f"gpu_anchor:holder:{OLD.lower()}") == "hk-o:exec-o"
