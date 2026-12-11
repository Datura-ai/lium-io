"""A node's hold on its cards and the verdicts about them rest only on what is anchored and what was read:

- a passing check renews the hold only when it covered every card the record anchors;
- a judgement that records nothing is returned only on a read that still holds at its end;
- whether a card's entry was taken after a node's own anchor is decided by order numbers that follow commit order;
- a pass listing only some of the anchored cards keeps the whole anchor (DAH-3457), and the card that comes back
  passes again.
"""
from __future__ import annotations

import json
import time

import pytest

from core.config import settings
from services.redis_service import (
    BUILD_PASS_TAG,
    KEY_HW,
    KEY_IDENTITY,
    KEY_SERIAL,
    KEY_UUID,
    VERIFIED_JOB_COUNT_KEY,
    anchor_uuids,
    entry_taken_after_anchor,
)
from tests.helpers import make_context
from tests.test_gpu_anchor_cross_hotkey_needs_attestation import _attests, _before_exec, _cycle, _get, _identity_of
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
async def test_the_hold_is_renewed_on_the_record_as_stored_not_as_the_cycle_first_read_it(context_factory):
    # no other holder: the pass mark still rests on the node's own record read with the keys, not the cycle's copy
    ca = FakeCa()
    service = _redis_service()
    kept, _ = await _two_card_node(context_factory, ca, service)
    mark = "gpu_identity:pass:hk-a:exec-a"
    await service.redis.set(mark, "earlier")
    stale = {"count": 1, "uuids": NEW}
    assert (await _cycle(context_factory, ca, service, "hk-a", "exec-a", _attests(kept), (NEW,), verified=stale,
                         write=False)).passed
    assert await _get(service, mark) == "earlier"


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


async def _rec(service, field):
    raw = await service.redis.hget(VERIFIED_JOB_COUNT_KEY, field)
    return json.loads(raw) if raw else {}


@pytest.mark.asyncio
async def test_of_two_anchor_writes_racing_for_a_free_card_the_first_to_commit_holds_it(monkeypatch):
    """The first write has read and watched the card's entry when the second commits whole: the first aborts, reads
    again and loses the claim; the entry carries the number of the write that took it."""
    service = _redis_service()
    await service.set_verified_job_info("hk", "e1", uuids=OLD, holders_seen={OLD.lower(): None})
    record = await service.get_verified_job_info("hk", "e1", "hk")

    async def second():
        assert not await service.set_verified_job_info("hk", "e2", uuids=NEW, holders_seen={NEW.lower(): None})

    calls = _before_exec(monkeypatch, second)
    lost = await service.set_verified_job_info(
        "hk", "e1", prev_info={**record, "uuids": ""}, uuids=NEW, holders_seen={NEW.lower(): None}
    )
    monkeypatch.undo()

    assert len(calls) == 3 and lost is True  # the first's commit, the second's, the first's retry
    assert await _get(service, f"gpu_anchor:holder:{NEW.lower()}") == "hk:e2"
    assert int(await _get(service, f"gpu_anchor:since:{NEW.lower()}")) == (await _rec(service, "hk:e2"))["anchor_seq"]
    assert (await service.get_verified_job_info("hk", "e1", "hk"))["uuids"] == OLD


@pytest.mark.asyncio
async def test_a_retake_committed_after_a_coexisting_anchor_is_ordered_after_it(monkeypatch):
    """X (hk-a) retakes card C from its own hotkey's index-built holder H; N (hk-b) coexists onto C and commits whole
    between X's read and X's commit (its entry write is a no-op). X's take comes after N's anchor, and so does its
    number."""
    service = _redis_service()
    key = NEW.lower()
    holder, x, n = "hk-a:e-h", "hk-a:e-x", "hk-b:e-n"
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, holder, json.dumps({"count": 1, "uuids": NEW}))
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, x, json.dumps({"count": 1, "uuids": NEW}))
    await service.redis.set(f"gpu_anchor:holder:{key}", holder)
    await service.redis.set(f"gpu_identity:pass:{holder}", f"{BUILD_PASS_TAG}{time.time()}")

    async def coexist():
        assert await service._write_record(n, lambda cur: {"count": 1, "uuids": NEW}, {key: holder}, passed=True) is False

    _before_exec(monkeypatch, coexist)
    lost = await service._write_record(x, lambda cur: {**cur, "count": 2}, {key: holder}, passed=True)
    monkeypatch.undo()

    assert lost is False
    assert await _get(service, f"gpu_anchor:holder:{key}") == x
    since, n_rec = await _get(service, f"gpu_anchor:since:{key}"), await _rec(service, n)
    assert n_rec.get("anchor_seq") is not None
    assert entry_taken_after_anchor(since, await _rec(service, x), n_rec), (since, n_rec)


@pytest.mark.asyncio
async def test_the_anchor_write_keeps_a_hardware_pin_written_after_the_checks_read():
    service = _redis_service()
    key = NEW.lower()
    theirs = json.dumps({"name": "other", "serial": "S-OTHER"})
    await service.redis.set(f"{KEY_HW}:{key}", theirs)
    # the check read no pin (`pin` None); one was written before the anchor write
    await service._write_record(
        "hk:e", lambda cur: {"count": 1, "uuids": NEW}, {key: None}, passed=True,
        hw={NEW: {"hw": {"name": "mine", "serial": "S-MINE"}, "serial": "S-MINE", "pin": None}},
    )
    assert await _get(service, f"gpu_anchor:holder:{key}") == "hk:e"
    assert await _get(service, f"{KEY_HW}:{key}") == theirs


UPPER = "GPU-" + NEW[4:].upper()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("listed", "pinned_under"),
    [(NEW, NEW.lower()), (NEW, NEW), (UPPER, UPPER), (UPPER, NEW)],
    ids=["normalized", "nvml-as-listed", "listed-spelling", "nvml-other-listing"],
)
async def test_the_anchor_write_takes_no_card_whose_uuid_pin_this_write_does_not_prove(listed, pinned_under):
    # a pin written before the normalized key is under the listed or NVML spelling, as the check reads it
    service = _redis_service()
    key = NEW.lower()
    await service.redis.set(f"{KEY_UUID}:{pinned_under}", "identity-of-another-card")
    lost = await service._write_record("hk:e", lambda cur: {"count": 1, "uuids": listed}, {key: None}, passed=True)
    assert lost is True
    assert await _get(service, f"gpu_anchor:holder:{key}") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", [False, True])
async def test_the_anchor_write_takes_no_card_whose_serial_names_another_card_under_enforcement(monkeypatch, enforce):
    monkeypatch.setattr(settings, "GPU_ATTESTATION_IDENTITY_ENFORCEMENT_ENABLED", enforce)
    service = _redis_service()
    key = NEW.lower()
    await service.redis.set(f"{KEY_SERIAL}:S-MINE", OLD.lower())
    lost = await service._write_record(
        "hk:e", lambda cur: {"count": 1, "uuids": NEW}, {key: None}, passed=True,
        hw={NEW: {"hw": {"name": "mine", "serial": "S-MINE"}, "serial": "S-MINE", "pin": None}},
    )
    # a serial is NVML's word, so outside enforcement it never reserves a card; its pin is still never taken over
    assert lost is enforce
    assert await _get(service, f"gpu_anchor:holder:{key}") == (None if enforce else "hk:e")
    assert await _get(service, f"{KEY_SERIAL}:S-MINE") == OLD.lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("write", ["failed_cycle", "reset"])
async def test_a_re_anchor_that_is_not_a_pass_takes_no_card_whose_serial_names_another_card(monkeypatch, write):
    """The failing-cycle write and the reset write move the anchor too, so they check the serials of the cards they
    take as a pass does."""
    monkeypatch.setattr(settings, "GPU_ATTESTATION_IDENTITY_ENFORCEMENT_ENABLED", True)
    service = _redis_service()
    key = NEW.lower()
    await service.redis.set(f"{KEY_SERIAL}:S-MINE", "gpu-elsewhere")
    hw = {NEW: {"hw": {"name": "mine", "serial": "S-MINE"}, "serial": "S-MINE", "pin": None}}
    prev = {"count": 1, "uuids": ""}
    if write == "failed_cycle":
        lost = await service.set_verified_job_info(
            "hk", "e", prev_info=prev, success=False, uuids=NEW, holders_seen={key: None}, hw=hw
        )
    else:
        service.publish = _no_publish
        lost = await service.clear_verified_job_info("hk", "e", prev_info=prev, reanchor_uuids=NEW, holders_seen={key: None}, hw=hw)
    assert lost is True
    assert await _get(service, f"gpu_anchor:holder:{key}") is None
    assert await _get(service, f"{KEY_SERIAL}:S-MINE") == "gpu-elsewhere"


@pytest.mark.asyncio
@pytest.mark.parametrize("write", ["failed_cycle", "reset"])
@pytest.mark.parametrize(("pinned_to", "lost_claim"), [("GPU-ELSEWHERE", True), (NEW, False)], ids=["other", "own"])
async def test_a_re_anchor_that_is_not_a_pass_takes_no_card_whose_attested_identity_pins_another_card(
    write, pinned_to, lost_claim
):
    """The failing-cycle write and the reset write prove nothing, so the identity the check attested for a card they
    take is read under the write: bound to another card, the claim is lost; bound to this card, it stands."""
    service = _redis_service()
    key = NEW.lower()
    await service.redis.set(f"{KEY_IDENTITY}:identity-i", pinned_to)
    prev = {"count": 1, "uuids": ""}
    attested = {NEW: "identity-i"}
    if write == "failed_cycle":
        lost = await service.set_verified_job_info(
            "hk", "e", prev_info=prev, success=False, uuids=NEW, holders_seen={key: None}, attested=attested
        )
    else:
        service.publish = _no_publish
        lost = await service.clear_verified_job_info(
            "hk", "e", prev_info=prev, reanchor_uuids=NEW, holders_seen={key: None}, attested=attested
        )
    assert lost is lost_claim
    assert await _get(service, f"gpu_anchor:holder:{key}") == (None if lost_claim else "hk:e")
    assert await _get(service, f"{KEY_IDENTITY}:identity-i") == pinned_to


async def _no_publish(*args, **kwargs):
    return None


@pytest.mark.asyncio
async def test_the_anchor_write_renews_the_hardware_pin_the_check_read():
    service = _redis_service()
    key = NEW.lower()
    read = json.dumps({"name": "mine", "serial": "S-MINE", "capacity": 80000})
    await service.redis.set(f"{KEY_HW}:{key}", read)
    hw = {"name": "mine", "serial": "S-MINE", "capacity": 80100}
    await service._write_record(
        "hk:e", lambda cur: {"count": 1, "uuids": NEW}, {key: None}, passed=True,
        hw={NEW: {"hw": hw, "serial": "S-MINE", "pin": read}},
    )
    assert json.loads(await _get(service, f"{KEY_HW}:{key}")) == hw


async def _two_card_node(context_factory, ca, service):
    """hk-a's node anchors NEW and OLD, each attested; returns their cards."""
    kept, dropped = ca.card(), ca.card()
    rows = lambda n: [_row(NEW, kept, n), _row(OLD, dropped, n)]  # noqa: E731
    assert (await _cycle(context_factory, ca, service, "hk-a", "exec-a", rows, (NEW, OLD))).passed
    return kept, dropped


async def _drops_one(context_factory, ca, service, kept):
    return await _cycle(context_factory, ca, service, "hk-a", "exec-a", _attests(kept), (NEW,))


@pytest.mark.asyncio
async def test_a_success_write_listing_fewer_cards_keeps_the_full_anchor():
    """A rented node whose scrape lost one card still ends its cycle with success (GPU_MISSING is non-fatal under a
    live rental): DAH-3457, the anchor outlives every write."""
    service = _redis_service()
    await service.set_verified_job_info("hk", "e", uuids=f"{NEW},{OLD}", holders_seen={NEW.lower(): None, OLD.lower(): None})
    record = await _rec(service, "hk:e")
    await service.set_verified_job_info("hk", "e", prev_info=record, success=True, uuids=NEW, holders_seen={NEW.lower(): "hk:e"})
    assert sorted(anchor_uuids(await _rec(service, "hk:e"))) == sorted([NEW.lower(), OLD.lower()])
    assert await _get(service, f"gpu_anchor:holder:{OLD.lower()}") == "hk:e"


@pytest.mark.asyncio
async def test_the_card_that_comes_back_after_a_partial_listing_passes_again(context_factory):
    ca = FakeCa()
    service = _redis_service()
    kept, dropped = await _two_card_node(context_factory, ca, service)
    assert (await _drops_one(context_factory, ca, service, kept)).passed
    back = await _cycle(context_factory, ca, service, "hk-a", "exec-a", lambda n: [_row(NEW, kept, n), _row(OLD, dropped, n)], (NEW, OLD))
    assert back.passed and not _refused(back)
    assert sorted(anchor_uuids(await _rec(service, "hk-a:exec-a"))) == sorted([NEW.lower(), OLD.lower()])


@pytest.mark.asyncio
async def test_after_a_drop_another_node_listing_the_remaining_card_is_refused(context_factory):
    ca = FakeCa()
    service = _redis_service()
    kept, _ = await _two_card_node(context_factory, ca, service)
    assert (await _drops_one(context_factory, ca, service, kept)).passed
    spoof = await _cycle(context_factory, ca, service, "hk-s", "exec-s", _attests(kept), (NEW,))
    assert _refused(spoof) and spoof.event.what_we_saw["refused"]["listed_by_another_node"] == [NEW]


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", [True, False])
async def test_a_node_missing_a_card_past_its_release_keeps_its_other_cards_against_an_unattested_lister(
    context_factory, enforce
):
    """The node's pass mark lapses (it renews only over every anchored card). A node under another hotkey listing its
    remaining card with no attestation is reported by the card's pin; it never holds the card against the node."""
    ca = FakeCa()
    service = _redis_service()
    kept, dropped = await _two_card_node(context_factory, ca, service)
    assert (await _drops_one(context_factory, ca, service, kept)).passed
    await service.redis.delete("gpu_identity:pass:hk-a:exec-a")  # past GPU_HOLDER_RELEASE_SECONDS
    lister = await _cycle(context_factory, ca, service, "hk-y", "exec-y", lambda n: [_hw(NEW, serial=None)], (NEW,),
                          enforce=enforce)
    assert "identity_changed" in lister.event.what_we_saw["findings"]
    assert lister.passed is not enforce
    back = await _cycle(context_factory, ca, service, "hk-a", "exec-a", lambda n: [_row(NEW, kept, n), _row(OLD, dropped, n)], (NEW, OLD))
    assert back.passed and not _refused(back)
