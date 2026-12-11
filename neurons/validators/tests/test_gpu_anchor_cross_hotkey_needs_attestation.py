"""A card is held against a node under another hotkey only by a holder with the proof: its own anchor write recorded it,
with the card's attested identity, for a card whose index entry it held and that its passing cycle attested with no
finding. The attestation binds a card, not the UUID string the host pairs it with, so the proof holds the entry only
against a claim attesting that same card; a claim on another card or none is no UUID ownership either way, and the
card pins report it. The proof only defends an entry: a claim under another hotkey never takes the entry of a live
holder, attested or not, and coexists with it as before the anchor index. Same-hotkey rules are unchanged."""
from __future__ import annotations

import inspect
import json
import re
import time
from pathlib import Path

import pytest
import redis.asyncio.client
from cryptography.hazmat.primitives.asymmetric import ec

from services import redis_service as redis_service_module
from services.redis_service import (
    GPU_HOLDER_RELEASE_SECONDS,
    VERIFIED_JOB_COUNT_KEY,
    ReadChanged,
    anchor_uuids,
    gpu_identity_pass_key,
    queue_record_write,
)
from services.task.checks.gpu_attestation_identity import IDENTITY_READ_ATTEMPTS, KEY_HW, KEY_SERIAL

from tests.helpers import make_context
from tests.test_gpu_attestation_identity_check import NEW, OLD, FakeCa, _ctx, _hw, _judge, _refused, _row, _run
from tests.test_gpu_anchor_take_back_same_hotkey_only import _holder
from tests.test_verified_job_anchor_record import _redis_service

DAY = 24 * 3600
VARIANT = NEW.lower()  # the same card key (gpu_uuid_key) in another spelling
RTX = [{"uuid": NEW, "name": "NVIDIA GeForce RTX 4090", "capacity": 24564}]


@pytest.fixture
def context_factory():
    def _factory(**overrides):
        return make_context(**overrides)

    return _factory


async def _get(service, key):
    raw = await service.redis.get(key)
    return raw.decode() if isinstance(raw, bytes) else raw


async def _proof(service, gpu_uuid):
    """The record a card's proof names (the proof is "<record> <attested identity>")."""
    raw = await _get(service, f"gpu_anchor:attested:{gpu_uuid.lower()}")
    return raw.split(" ")[0] if raw else None


async def _backdate(service, field, seconds):
    record = json.loads(await service.redis.hget(VERIFIED_JOB_COUNT_KEY, field))
    record["anchored_at"] = int(time.time()) - seconds
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, field, json.dumps(record))


async def _cycle(context_factory, ca, service, hotkey, executor, rows_for, gpus, *, enforce=True, details=None,
                 write=True, verified=None, reanchor=False):
    """One cycle as the pipeline runs it: the record read (listed owner = this hotkey), the identity check, and on a
    pass the record write with the holders read and the cards attested (a re-anchor clears the old anchor first)."""
    record = await service.get_verified_job_info(hotkey, executor, hotkey) if verified is None else verified
    ctx = _ctx(context_factory, ca, rows_for, gpus=tuple(gpus), redis=service, details=details)
    ctx = ctx.model_copy(
        update={
            "executor": ctx.executor.model_copy(update={"uuid": executor, "address": f"{executor}.test"}),
            "miner_hotkey": hotkey,
            "verified": record or {},
            "gpu_reanchor": reanchor,
        }
    )
    result = await _run(ctx, ca, enforce, anchor=False)
    if result.passed and write:
        await service.set_verified_job_info(
            hotkey, executor, prev_info={**record, "uuids": ""} if reanchor else record, uuids=",".join(gpus),
            holders_seen=result.updates.get("gpu_anchor_holders_seen"),
            attested=result.updates.get("gpu_attested_cards"),
            hw=result.updates.get("gpu_hw_cards"),
        )
    return result


class _Fleet:
    """One validator's Redis and one card per UUID; `attest` says whether the node's host attests its cards."""

    def __init__(self):
        self.ca = FakeCa()
        self.service = _redis_service()
        self.cards = {}

    def rows(self, gpus, attest):
        def rows_for(nonce):
            return [
                _row(u, self.cards.setdefault(u, self.ca.card()), nonce) if attest else _hw(u, serial=None)
                for u in gpus
            ]

        return rows_for

    async def cycle(self, context_factory, hotkey, executor, *, attest, gpus=(NEW,), enforce=True, write=True,
                    reanchor=False):
        return await _cycle(context_factory, self.ca, self.service, hotkey, executor, self.rows(gpus, attest), gpus,
                            enforce=enforce, write=write, reanchor=reanchor)


@pytest.mark.asyncio
@pytest.mark.parametrize("claimant_attests", [True, False])
async def test_an_unattested_first_anchor_never_refuses_the_node_under_another_hotkey(context_factory, claimant_attests):
    fleet = _Fleet()
    assert (await fleet.cycle(context_factory, "hk-a", "exec-a", attest=False)).passed
    assert await _holder(fleet.service, NEW) == "hk-a:exec-a"

    result = await fleet.cycle(context_factory, "hk-b", "exec-b", attest=claimant_attests)
    assert result.passed and not _refused(result)
    # the two coexist: the live holder keeps its entry, and the claimant gets no proof for an entry it does not hold
    assert await _holder(fleet.service, NEW) == "hk-a:exec-a"
    assert await _proof(fleet.service, NEW) is None


@pytest.mark.asyncio
async def test_an_attested_anchor_still_refuses_an_attested_claim_under_another_hotkey(context_factory):
    fleet = _Fleet()
    assert (await fleet.cycle(context_factory, "hk-a", "exec-a", attest=True)).passed

    result = await fleet.cycle(context_factory, "hk-b", "exec-b", attest=True)
    assert _refused(result)
    assert result.event.what_we_saw["refused"]["listed_by_another_node"] == [NEW]
    assert await _holder(fleet.service, NEW) == "hk-a:exec-a"


@pytest.mark.asyncio
async def test_an_unattested_claim_against_an_attested_holder_is_not_held_and_the_card_pin_reports_it(context_factory):
    fleet = _Fleet()
    assert (await fleet.cycle(context_factory, "hk-a", "exec-a", attest=True)).passed

    # no attested card, so the holder's proof holds nothing against it; the card's pin still sees the attestation gone
    result = await fleet.cycle(context_factory, "hk-b", "exec-b", attest=False, enforce=False)
    assert result.passed and not _refused(result)
    assert "identity_changed" in result.event.what_we_saw["findings"]
    assert await _holder(fleet.service, NEW) == "hk-a:exec-a"


@pytest.mark.asyncio
async def test_attestation_that_starts_later_holds_across_hotkeys_from_the_first_attested_pass(context_factory):
    """Unattested to attested between cycles: nothing is held against another hotkey before the holder's first
    attested passing cycle, and the card is held from that cycle on against a claim attesting that card (the claim
    before it is not written)."""
    fleet = _Fleet()
    assert (await fleet.cycle(context_factory, "hk-a", "exec-a", attest=False)).passed
    assert (await fleet.cycle(context_factory, "hk-b", "exec-b", attest=True, write=False)).passed

    assert (await fleet.cycle(context_factory, "hk-a", "exec-a", attest=True)).passed
    assert await _holder(fleet.service, NEW) == "hk-a:exec-a"
    assert await _proof(fleet.service, NEW) == "hk-a:exec-a"
    assert _refused(await fleet.cycle(context_factory, "hk-b", "exec-b", attest=True))


@pytest.mark.asyncio
async def test_attestation_that_goes_dark_keeps_the_proof_until_it_runs_out_and_is_never_renewed(context_factory):
    """Attested to unavailable between cycles: the dark cycle is the identity_changed finding and renews no proof, so
    the card stays held across hotkeys only until the last proof runs out (as long as a pass mark); then the claim
    coexists with the still-passing holder."""
    fleet = _Fleet()
    assert (await fleet.cycle(context_factory, "hk-a", "exec-a", attest=True)).passed
    key = f"gpu_anchor:attested:{NEW.lower()}"
    ttl = await fleet.service.redis.pttl(key)
    assert 0 < ttl <= GPU_HOLDER_RELEASE_SECONDS * 1000

    dark = await fleet.cycle(context_factory, "hk-a", "exec-a", attest=False, enforce=False)
    assert "identity_changed" in dark.event.what_we_saw["findings"]
    assert 0 < await fleet.service.redis.pttl(key) <= ttl
    assert _refused(await fleet.cycle(context_factory, "hk-b", "exec-b", attest=True))

    await fleet.service.redis.delete(key)  # the proof ran out (GPU_HOLDER_RELEASE_SECONDS)
    result = await fleet.cycle(context_factory, "hk-b", "exec-b", attest=True, enforce=False)
    assert result.passed and not _refused(result)
    assert await _holder(fleet.service, NEW) == "hk-a:exec-a"


# --- the proof defends an entry its record holds; it never takes one


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", [False, True], ids=["shadow", "enforced"])
async def test_an_attesting_claim_under_a_live_unattested_holders_uuid_coexists_and_never_evicts_it(
    context_factory, enforce
):
    fleet = _Fleet()
    # the holder, bare metal (no attestation), anchors NEW a day earlier
    assert (await fleet.cycle(context_factory, "hk-a", "exec-a", attest=False, enforce=enforce)).passed
    await _backdate(fleet.service, "hk-a:exec-a", DAY)
    claim = await fleet.cycle(context_factory, "hk-b", "exec-b", attest=True, enforce=enforce)
    assert claim.passed and not _refused(claim)
    assert await _holder(fleet.service, NEW) == "hk-a:exec-a"
    assert await _proof(fleet.service, NEW) is None
    # the holder's next cycle on its unchanged anchor passes
    back = await fleet.cycle(context_factory, "hk-a", "exec-a", attest=False, enforce=enforce)
    assert back.passed and not _refused(back)
    assert await _holder(fleet.service, NEW) == "hk-a:exec-a"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("listed", "details"),
    [(VARIANT, None), (NEW, RTX), (NEW, None)],
    ids=["variant_spelling", "same_spelling_copied_model", "same_spelling_own_model"],
)
async def test_an_attesting_claim_on_a_live_unattested_holders_uuid_never_becomes_its_proof_or_holder(
    context_factory, listed, details
):
    ca = FakeCa()
    service = _redis_service()
    # the holder: a node that cannot attest, anchored on NEW and passing, enforcement on
    for _ in range(2):
        assert (await _cycle(context_factory, ca, service, "hk-v", "exec-v", lambda n: [_hw(NEW, serial=None)],
                             (NEW,), details=RTX)).passed
    await _backdate(service, "hk-v:exec-v", 600)
    fresh = ca.card()
    await _cycle(context_factory, ca, service, "hk-a", "exec-a", lambda n: [_row(listed, fresh, n)], (listed,),
                 details=[{**d, "uuid": listed} for d in details] if details else None)
    assert await _proof(service, NEW) is None
    assert await _get(service, f"gpu_anchor:holder:{NEW.lower()}") == "hk-v:exec-v"
    victim = await _cycle(context_factory, ca, service, "hk-v", "exec-v", lambda n: [_hw(NEW, serial=None)], (NEW,),
                          details=RTX, write=False)
    assert victim.passed is True and not _refused(victim)


@pytest.mark.asyncio
async def test_a_cycle_that_claims_nothing_never_overwrites_an_attested_holders_proof(context_factory):
    ca = FakeCa()
    service = _redis_service()
    real, own, fresh = ca.card(), ca.card(), ca.card()
    assert (await _cycle(context_factory, ca, service, "hk-h", "exec-h", lambda n: [_row(NEW, real, n)], (NEW,))).passed
    assert await _proof(service, NEW) == "hk-h:exec-h"
    await _backdate(service, "hk-h:exec-h", 600)
    assert (await _cycle(context_factory, ca, service, "hk-a", "exec-a", lambda n: [_row(OLD, own, n)], (OLD,))).passed
    record = json.loads(await service.redis.hget(VERIFIED_JOB_COUNT_KEY, "hk-a:exec-a"))
    # a cycle of that node listing one more card (not a re-anchor): the held card in another spelling, other evidence
    await _cycle(context_factory, ca, service, "hk-a", "exec-a", lambda n: [_row(OLD, own, n), _row(VARIANT, fresh, n)],
                 (OLD, VARIANT), write=False, verified=record)
    assert await _proof(service, NEW) == "hk-h:exec-h"
    # a second node of that hotkey claiming the card on other evidence: the proof holds nothing against another card,
    # the card's pin fails it, and the holder keeps its entry and keeps passing
    claim = await _cycle(context_factory, ca, service, "hk-a", "exec-b", lambda n: [_row(VARIANT, fresh, n)], (VARIANT,))
    assert not claim.passed and not _refused(claim) and "identity_changed" in claim.event.what_we_saw["findings"]
    assert await _get(service, f"gpu_anchor:holder:{NEW.lower()}") == "hk-h:exec-h"
    back = await _cycle(context_factory, ca, service, "hk-h", "exec-h", lambda n: [_row(NEW, real, n)], (NEW,),
                        write=False)
    assert back.passed is True and not _refused(back)


@pytest.mark.asyncio
async def test_a_record_moving_its_anchor_off_a_card_drops_the_proof_that_names_it(context_factory):
    fleet = _Fleet()
    assert (await fleet.cycle(context_factory, "hk-a", "exec-a", attest=True)).passed
    assert await _proof(fleet.service, NEW) == "hk-a:exec-a"
    moved = await fleet.cycle(context_factory, "hk-a", "exec-a", attest=False, gpus=(OLD,), enforce=False, reanchor=True)
    assert moved.passed
    assert await _holder(fleet.service, NEW) is None
    assert await _proof(fleet.service, NEW) is None


# --- identity pins are read in the card key's spelling


@pytest.mark.asyncio
async def test_a_pin_written_under_one_spelling_is_read_under_another(context_factory):
    ca = FakeCa()
    service = _redis_service()
    hw = _hw(NEW, serial=None)
    assert (await _cycle(context_factory, ca, service, "hk-v", "exec-v", lambda n: [hw], (NEW,), details=RTX)).passed
    assert await _get(service, f"gpu_identity:hw:{NEW.lower()}") is not None
    other = await _cycle(context_factory, ca, service, "hk-a", "exec-a", lambda n: [{**hw, "uuid": VARIANT}],
                         (VARIANT,), enforce=False, write=False)
    assert "hardware_changed_under_uuid" in other.event.what_we_saw["findings"]


@pytest.mark.asyncio
async def test_a_pin_left_under_the_listed_spelling_from_before_is_still_read(context_factory):
    ca = FakeCa()
    service = _redis_service()
    card, other = ca.card(), ca.card()
    assert (await _cycle(context_factory, ca, service, "hk-v", "exec-v", lambda n: [_row(NEW, card, n)], (NEW,))).passed
    # as a pin written before the card key: under the listed spelling only
    identity = await _get(service, f"gpu_identity:uuid:{NEW.lower()}")
    await service.redis.delete(f"gpu_identity:uuid:{NEW.lower()}")
    await service.redis.set(f"gpu_identity:uuid:{NEW}", identity)
    result = await _cycle(context_factory, ca, service, "hk-v", "exec-v", lambda n: [_row(NEW, other, n)], (NEW,),
                          enforce=False, write=False)
    assert "identity_changed" in result.event.what_we_saw["findings"]


@pytest.mark.asyncio
async def test_a_live_node_coexisting_over_a_lapsed_holder_takes_the_entry_and_a_later_claim_only_coexists(
    context_factory,
):
    ca = FakeCa()
    service = _redis_service()
    fresh = ca.card()
    # the entry's holder: an older record of the card (anchored first), later gone
    assert (await _cycle(context_factory, ca, service, "hk-o", "exec-o", lambda n: [_hw(NEW, serial=None)],
                         (NEW,))).passed
    await _backdate(service, "hk-o:exec-o", 2 * DAY)
    # a live node under another hotkey lists the card while the old record still passes: it coexists
    assert (await _cycle(context_factory, ca, service, "hk-g", "exec-g", lambda n: [_hw(NEW, serial=None)],
                         (NEW,))).passed
    await _backdate(service, "hk-g:exec-g", DAY)
    assert await _holder(service, NEW) == "hk-o:exec-o"
    await service.redis.delete("gpu_identity:pass:hk-o:exec-o")  # the old record's 14 days are up
    assert (await _cycle(context_factory, ca, service, "hk-g", "exec-g", lambda n: [_hw(NEW, serial=None)],
                         (NEW,))).passed
    # the live node holds its card from its first pass after the lapse
    assert await _holder(service, NEW) == "hk-g:exec-g"
    # a third hotkey's node with a fresh attesting card lists the UUID: it only coexists and gets no proof
    await _cycle(context_factory, ca, service, "hk-a", "exec-a", lambda n: [_row(NEW, fresh, n)], (NEW,))
    assert await _holder(service, NEW) == "hk-g:exec-g"
    assert await _proof(service, NEW) is None
    # the live node's next cycle on its unchanged anchor passes
    back = await _cycle(context_factory, ca, service, "hk-g", "exec-g", lambda n: [_hw(NEW, serial=None)], (NEW,),
                        write=False)
    assert back.passed and not _refused(back)


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_attests", [True, False], ids=["owner_attests", "owner_bare"])
async def test_a_live_owner_coexisting_with_a_lapsed_holder_takes_the_entry_and_a_later_attesting_claim_never_evicts_it(
    context_factory, owner_attests
):
    ca = FakeCa()
    service = _redis_service()
    real, fresh = ca.card(), ca.card()
    owner_rows = (lambda n: [_row(NEW, real, n)]) if owner_attests else (lambda n: [_hw(NEW, serial=None)])
    # the old holder (e.g. the card's previous hotkey), bare metal, anchors NEW first
    assert (await _cycle(context_factory, ca, service, "hk-d", "exec-d", lambda n: [_hw(NEW, serial=None)],
                         (NEW,))).passed
    await _backdate(service, "hk-d:exec-d", 2 * DAY)
    # the card's live owner under another hotkey coexists with it (the rule)
    first = await _cycle(context_factory, ca, service, "hk-o", "exec-o", owner_rows, (NEW,))
    assert first.passed and not _refused(first)
    assert await _holder(service, NEW) == "hk-d:exec-d"
    await _backdate(service, "hk-o:exec-o", DAY)
    # the old holder stops passing for 14 days; the owner keeps passing every cycle
    await service.redis.delete("gpu_identity:pass:hk-d:exec-d")
    for _ in range(2):
        assert (await _cycle(context_factory, ca, service, "hk-o", "exec-o", owner_rows, (NEW,))).passed
    # the owner takes the entry on its first pass after the lapse, its pins on the next and, attested, the proof
    assert await _holder(service, NEW) == "hk-o:exec-o"
    owner_proof = "hk-o:exec-o" if owner_attests else None
    assert await _proof(service, NEW) == owner_proof
    if owner_attests:
        assert await _get(service, f"gpu_identity:uuid:{NEW.lower()}") is not None
    # a third hotkey's node lists NEW with a fresh attesting card: it coexists, takes nothing and gets no proof
    await _cycle(context_factory, ca, service, "hk-c", "exec-c", lambda n: [_row(NEW, fresh, n)], (NEW,))
    assert await _holder(service, NEW) == "hk-o:exec-o"
    assert await _proof(service, NEW) == owner_proof
    # the live owner's next cycle on its unchanged anchor passes
    back = await _cycle(context_factory, ca, service, "hk-o", "exec-o", owner_rows, (NEW,), write=False)
    assert back.passed and not _refused(back)


@pytest.mark.asyncio
@pytest.mark.parametrize("listed", [NEW, NEW.lower()], ids=["pin_spelling", "other_spelling"])
async def test_an_old_pin_under_the_nvml_spelling_is_read_whatever_spelling_the_node_lists(context_factory, listed):
    ca = FakeCa()
    service = _redis_service()
    old_card, other = ca.card(), ca.card()
    assert (await _cycle(context_factory, ca, service, "hk-v", "exec-v", lambda n: [_row(NEW, old_card, n)],
                         (NEW,))).passed
    identity = await _get(service, f"gpu_identity:uuid:{NEW.lower()}")
    # as before the card key: the pin under NVML's spelling only; the old node's entry since released
    await service.redis.delete(f"gpu_identity:uuid:{NEW.lower()}", f"gpu_anchor:holder:{NEW.lower()}",
                               f"gpu_anchor:attested:{NEW.lower()}")
    await service.redis.set(f"gpu_identity:uuid:{NEW}", identity)
    result = await _cycle(context_factory, ca, service, "hk-a", "exec-a", lambda n: [_row(listed, other, n)],
                          (listed,), enforce=False)
    assert "identity_changed" in result.event.what_we_saw["findings"]
    assert await _proof(service, NEW) is None


# --- a live lister takes its kept card's entry from a holder that is not live for it, same hotkey included


async def _age_pass(service, holder, seconds):
    """The holder's pass mark is still there (inside GPU_HOLDER_RELEASE_SECONDS), but its last pass was `seconds` ago:
    a holder rebooting or between cycles."""
    await service.redis.set(f"gpu_identity:pass:{holder}", str(time.time() - seconds), ex=GPU_HOLDER_RELEASE_SECONDS)


async def _lapse(service, holder):
    """The holder's pass mark ran out: it has not passed for GPU_HOLDER_RELEASE_SECONDS."""
    await service.redis.delete(f"gpu_identity:pass:{holder}")


def _bare(n):
    return [_hw(NEW, serial=None)]


@pytest.mark.asyncio
async def test_a_same_hotkey_lister_takes_its_entry_back_from_a_lapsed_sibling_and_a_third_hotkey_only_coexists(
    context_factory,
):
    ca = FakeCa()
    service = _redis_service()
    fresh = ca.card()
    # exec-1 anchors NEW; its pass mark runs out
    assert (await _cycle(context_factory, ca, service, "hk-x", "exec-1", _bare, (NEW,))).passed
    await _backdate(service, "hk-x:exec-1", 2 * DAY)
    await _lapse(service, "hk-x:exec-1")
    # the same machine as exec-2 under the same hotkey takes NEW
    assert (await _cycle(context_factory, ca, service, "hk-x", "exec-2", _bare, (NEW,))).passed
    assert await _holder(service, NEW) == "hk-x:exec-2"
    await _backdate(service, "hk-x:exec-2", DAY)
    await _lapse(service, "hk-x:exec-2")
    # back as exec-1 (its anchor kept NEW): its pass takes the entry back from exec-2, whose mark ran out
    assert (await _cycle(context_factory, ca, service, "hk-x", "exec-1", _bare, (NEW,))).passed
    assert await _holder(service, NEW) == "hk-x:exec-1"
    # a third hotkey's fresh attesting card lists NEW: it only coexists, and the lister keeps passing
    other = await _cycle(context_factory, ca, service, "hk-c", "exec-c", lambda n: [_row(NEW, fresh, n)], (NEW,))
    assert other.passed and not _refused(other)
    assert await _holder(service, NEW) == "hk-x:exec-1" and await _proof(service, NEW) is None
    back = await _cycle(context_factory, ca, service, "hk-x", "exec-1", _bare, (NEW,), write=False)
    assert back.passed and not _refused(back)


@pytest.mark.asyncio
async def test_a_same_hotkey_lister_gets_a_lapsed_siblings_entry_and_a_third_hotkey_claim_only_coexists(context_factory):
    ca = FakeCa()
    service = _redis_service()
    fresh = ca.card()
    assert (await _cycle(context_factory, ca, service, "hk-e", "exec-1", _bare, (NEW,))).passed
    await _backdate(service, "hk-e:exec-1", 3 * DAY)
    # both records anchored NEW before the one-time index (the index picked the earlier exec-1)
    sibling = json.loads(await service.redis.hget(VERIFIED_JOB_COUNT_KEY, "hk-e:exec-1"))
    sibling["anchored_at"] = int(time.time()) - 2 * DAY
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, "hk-e:exec-2", json.dumps(sibling))
    # exec-1 passed after the index (a real mark), then stopped; its 14 days are up
    await service.redis.delete("gpu_identity:pass:hk-e:exec-1")
    assert (await _cycle(context_factory, ca, service, "hk-e", "exec-2", _bare, (NEW,))).passed
    assert await _holder(service, NEW) == "hk-e:exec-2"
    claim = await _cycle(context_factory, ca, service, "hk-c", "exec-c", lambda n: [_row(NEW, fresh, n)], (NEW,))
    assert claim.passed and not _refused(claim)
    assert await _holder(service, NEW) == "hk-e:exec-2" and await _proof(service, NEW) is None
    back = await _cycle(context_factory, ca, service, "hk-e", "exec-2", _bare, (NEW,), write=False)
    assert back.passed and not _refused(back)


@pytest.mark.asyncio
async def test_a_holder_back_after_its_sibling_took_its_card_takes_it_back_once_the_siblings_pass_mark_runs_out(
    context_factory,
):
    """After deploy: e2 holds and its pass mark runs out; e1 (same hotkey) takes the entry; e2 returns while e1 is
    rebooting inside its pass mark and is refused; once e1's mark runs out e2 takes the entry back, and a third hotkey
    never evicts it. The same hotkey has no shorter timer than another one."""
    ca = FakeCa()
    service = _redis_service()
    fresh = ca.card()
    assert (await _cycle(context_factory, ca, service, "hk-y", "e2", _bare, (NEW,))).passed
    await _backdate(service, "hk-y:e2", 2 * DAY)
    await _lapse(service, "hk-y:e2")
    assert (await _cycle(context_factory, ca, service, "hk-y", "e1", _bare, (NEW,))).passed
    assert await _holder(service, NEW) == "hk-y:e1"
    await _backdate(service, "hk-y:e1", DAY)
    # e1 passing, then rebooting 70 minutes after its last pass: e2 back on its unchanged anchor is refused and the
    # entry stays with its sibling while the mark lasts
    for since_last_pass in (0, 70 * 60):
        await _age_pass(service, "hk-y:e1", since_last_pass)
        early = await _cycle(context_factory, ca, service, "hk-y", "e2", _bare, (NEW,))
        assert not early.passed and _refused(early)
        assert await _holder(service, NEW) == "hk-y:e1"
    await _lapse(service, "hk-y:e1")
    assert (await _cycle(context_factory, ca, service, "hk-y", "e2", _bare, (NEW,))).passed
    assert await _holder(service, NEW) == "hk-y:e2"
    third = await _cycle(context_factory, ca, service, "hk-c", "exec-c", lambda n: [_row(NEW, fresh, n)], (NEW,))
    assert third.passed and not _refused(third)
    assert await _holder(service, NEW) == "hk-y:e2"
    back = await _cycle(context_factory, ca, service, "hk-y", "e2", _bare, (NEW,), write=False)
    assert back.passed and not _refused(back)


# --- a pinned card's downgrade: evidence that is unavailable or invalid where the card attested before


async def _proved_and_pinned(context_factory, ca, service, card):
    """hk-h:exec-h holds NEW with its proof and the card's pins, anchored two days ago."""
    assert (await _cycle(context_factory, ca, service, "hk-h", "exec-h", lambda n: [_row(NEW, card, n)], (NEW,))).passed
    await _backdate(service, "hk-h:exec-h", 2 * DAY)
    assert await _proof(service, NEW) == "hk-h:exec-h"
    assert await _get(service, f"gpu_identity:uuid:{NEW.lower()}") is not None


def _downgraded(ca, kind):
    if kind == "invalid":  # a chain no NVIDIA root signed
        return lambda n: [_row(NEW, ca.card(), n, signer=ec.generate_private_key(ec.SECP384R1()))]
    return _bare


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["invalid", "unavailable"])
async def test_a_reanchor_onto_a_pinned_card_with_invalid_or_no_evidence_is_refused_in_shadow(context_factory, kind):
    ca = FakeCa()
    service = _redis_service()
    await _proved_and_pinned(context_factory, ca, service, ca.card())
    assert (await _cycle(context_factory, ca, service, "hk-c", "exec-c", lambda n: [_row(OLD, ca.card(), n)], (OLD,))).passed
    await _backdate(service, "hk-c:exec-c", DAY)

    result = await _cycle(context_factory, ca, service, "hk-c", "exec-c", _downgraded(ca, kind), (NEW,), enforce=False,
                          reanchor=True)
    assert _refused(result) and "identity_changed" in result.event.what_we_saw["findings"]
    assert anchor_uuids(json.loads(await service.redis.hget(VERIFIED_JOB_COUNT_KEY, "hk-c:exec-c"))) == [OLD.lower()]
    assert await _holder(service, NEW) == "hk-h:exec-h"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["invalid", "unavailable"])
async def test_a_rented_nodes_new_card_that_is_pinned_with_invalid_or_no_evidence_is_withheld_in_shadow(
    context_factory, kind
):
    ca = FakeCa()
    service = _redis_service()
    await _proved_and_pinned(context_factory, ca, service, ca.card())
    own = ca.card()
    assert (await _cycle(context_factory, ca, service, "hk-c", "exec-c", lambda n: [_row(OLD, own, n)], (OLD,))).passed
    new_rows = _downgraded(ca, kind)
    ctx = _ctx(context_factory, ca, lambda n: [_row(OLD, own, n), *new_rows(n)], gpus=(OLD, NEW), redis=service)
    ctx = ctx.model_copy(
        update={
            "executor": ctx.executor.model_copy(update={"uuid": "exec-c", "address": "exec-c.test"}),
            "miner_hotkey": "hk-c",
            "verified": await service.get_verified_job_info("hk-c", "exec-c", "hk-c"),
        }
    )
    assert await _judge(ctx, ca, enforce=False) == "cards_withheld"


# --- a card a pass takes with its proof is pinned by the same write


@pytest.mark.asyncio
async def test_a_card_taken_with_its_proof_is_pinned_in_the_same_write_and_refuses_an_unattested_reanchor_at_once(
    context_factory,
):
    ca = FakeCa()
    service = _redis_service()
    # a bare holder lapses (no pass mark); an attesting node under another hotkey takes NEW with its proof
    assert (await _cycle(context_factory, ca, service, "hk-d", "exec-d", _bare, (NEW,))).passed
    await _backdate(service, "hk-d:exec-d", 3 * DAY)
    await service.redis.delete("gpu_identity:pass:hk-d:exec-d")
    card = ca.card()
    assert (await _cycle(context_factory, ca, service, "hk-h", "exec-h", lambda n: [_row(NEW, card, n)], (NEW,))).passed
    assert await _holder(service, NEW) == "hk-h:exec-h" and await _proof(service, NEW) == "hk-h:exec-h"
    identity = await _get(service, f"gpu_identity:uuid:{NEW.lower()}")
    assert identity is not None
    assert await _get(service, f"gpu_identity:id:{identity}") == NEW.lower()
    await _backdate(service, "hk-h:exec-h", 2 * DAY)

    # before the taker's next pass, an unattested re-anchor of another hotkey onto NEW is refused by the pin
    result = await _cycle(context_factory, ca, service, "hk-c", "exec-c", _bare, (NEW,), enforce=False, reanchor=True)
    assert _refused(result) and "identity_changed" in result.event.what_we_saw["findings"]
    assert await _holder(service, NEW) == "hk-h:exec-h"


async def _take_with_proof(service):
    """A delayed anchor write of hk-h:exec-h taking NEW with its proof, attested as `mine`."""
    return await service._write_record(
        "hk-h:exec-h", lambda current: {"count": 1, "uuids": NEW}, {}, passed=True, attested={NEW: "mine"}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("bound", ["uuid_on_another_card", "identity_on_another_uuid"])
async def test_an_anchor_moving_onto_a_card_whose_pin_binds_another_card_is_a_lost_claim(bound):
    service = _redis_service()
    key, value = _binding(bound)
    await service.redis.set(key, value)

    assert await _take_with_proof(service)

    assert await _holder(service, NEW) is None and await _proof(service, NEW) is None
    assert not anchor_uuids(json.loads(await service.redis.hget(VERIFIED_JOB_COUNT_KEY, "hk-h:exec-h")))
    assert await _get(service, key) == value
    assert await _get(service, _other_pin(bound)) is None


def _binding(bound):
    if bound == "uuid_on_another_card":
        return f"gpu_identity:uuid:{NEW.lower()}", "theirs"
    return "gpu_identity:id:mine", "gpu-elsewhere"


def _other_pin(bound):
    return "gpu_identity:id:mine" if bound == "uuid_on_another_card" else f"gpu_identity:uuid:{NEW.lower()}"


@pytest.mark.asyncio
@pytest.mark.parametrize("bound", ["uuid_on_another_card", "identity_on_another_uuid"])
async def test_a_pass_on_a_card_already_anchored_whose_pin_binds_another_card_gives_it_no_proof(bound):
    service = _redis_service()
    await _take_with_proof(service)
    await service.redis.delete("gpu_anchor:attested:" + NEW.lower(), *_binding_keys())
    key, value = _binding(bound)
    await service.redis.set(key, value)

    assert not await _take_with_proof(service)

    assert await _holder(service, NEW) == "hk-h:exec-h" and await _proof(service, NEW) is None
    assert await _get(service, key) == value
    assert await _get(service, _other_pin(bound)) is None


def _binding_keys():
    return f"gpu_identity:uuid:{NEW.lower()}", "gpu_identity:id:mine"


def _before_exec(monkeypatch, action):
    """Runs `action` once, on another connection, right before the first EXEC of a watching pipeline."""
    real = redis.asyncio.client.Pipeline.execute
    calls = []

    async def execute(pipe, *args, **kwargs):
        if pipe.watching:
            calls.append(True)
            if len(calls) == 1:
                await action()
        return await real(pipe, *args, **kwargs)

    monkeypatch.setattr(redis.asyncio.client.Pipeline, "execute", execute)
    return calls


@pytest.mark.asyncio
async def test_a_binding_written_between_the_anchor_writes_read_and_commit_is_kept(monkeypatch):
    service = _redis_service()

    async def bind():
        await service.redis.set(f"gpu_identity:uuid:{NEW.lower()}", "theirs")

    calls = _before_exec(monkeypatch, bind)

    await _take_with_proof(service)

    assert len(calls) == 2  # the commit aborted once and the retry re-read the pins
    assert await _get(service, f"gpu_identity:uuid:{NEW.lower()}") == "theirs"
    assert await _get(service, "gpu_identity:id:mine") is None


@pytest.mark.asyncio
async def test_an_anchor_write_reads_an_identity_pin_in_another_spelling_of_the_card_as_this_card():
    service = _redis_service()
    await service.redis.set("gpu_identity:id:mine", NEW)  # the card in its listed spelling, as the check reads it

    assert not await _take_with_proof(service)

    assert await _get(service, f"gpu_identity:uuid:{NEW.lower()}") == "mine"
    assert await _get(service, "gpu_identity:id:mine") == NEW.lower()


def _attests(card):
    return lambda n: [_row(NEW, card, n)]


async def _identity_of(context_factory, ca, card):
    probe = await _cycle(context_factory, ca, _redis_service(), "hk-p", "exec-p", _attests(card), (NEW,), write=False)
    return next(iter(probe.updates["gpu_attested_cards"].values()))


async def _holder_keeps_its_binding(context_factory, ca, service, card_x, identity_x):
    assert await _holder(service, NEW) == "hk-a:exec-a" and await _proof(service, NEW) == "hk-a:exec-a"
    assert await _get(service, f"gpu_identity:uuid:{NEW.lower()}") == identity_x
    assert await _get(service, f"gpu_identity:id:{identity_x}") == NEW.lower()
    nxt = await _cycle(context_factory, ca, service, "hk-a", "exec-a", _attests(card_x), (NEW,), enforce=False)
    assert nxt.passed and not nxt.event.what_we_saw["findings"]


@pytest.mark.asyncio
async def test_the_checks_pin_write_keeps_a_binding_committed_after_its_read(context_factory):
    ca = FakeCa()
    card_x, card_y = ca.card(), ca.card()
    identity_x = await _identity_of(context_factory, ca, card_x)
    service = _redis_service()
    real = service.write_atomically
    taken = []

    async def take_then_write(writes):
        # another node's anchor write takes the free card with its proof after this check read the pins
        if not taken:
            taken.append(True)
            assert not await service._write_record(
                "hk-a:exec-a", lambda current: {"count": 1, "uuids": NEW}, {}, passed=True, attested={NEW: identity_x}
            )
        return await real(writes)

    service.write_atomically = take_then_write
    await _cycle(context_factory, ca, service, "hk-b", "exec-b", _attests(card_y), (NEW,), enforce=False, write=False)
    service.write_atomically = real

    assert taken
    await _holder_keeps_its_binding(context_factory, ca, service, card_x, identity_x)


@pytest.mark.asyncio
async def test_a_binding_written_just_before_the_checks_commit_aborts_it_and_the_retry_keeps_it(
    context_factory, monkeypatch
):
    ca = FakeCa()
    card_x, card_y = ca.card(), ca.card()
    identity_x = await _identity_of(context_factory, ca, card_x)
    service = _redis_service()

    async def take():
        assert not await service._write_record(
            "hk-a:exec-a", lambda current: {"count": 1, "uuids": NEW}, {}, passed=True, attested={NEW: identity_x}
        )

    calls = _before_exec(monkeypatch, take)
    result = await _cycle(context_factory, ca, service, "hk-b", "exec-b", _attests(card_y), (NEW,), write=False)
    monkeypatch.undo()

    await _holder_keeps_its_binding(context_factory, ca, service, card_x, identity_x)
    # the check's EXEC (aborted) and the take's own; the second decision has a finding and only confirms its read
    assert len(calls) == 2
    assert not result.passed and "identity_changed" in result.event.what_we_saw["findings"]


def _before_a_uuid_pin_exec(monkeypatch, action):
    """Runs `action` once, right before the EXEC of the first pipeline that queues a SET of a card's UUID pin."""
    real = redis.asyncio.client.Pipeline.execute
    fired = []

    async def execute(pipe, *args, **kwargs):
        queued = [a for a, _ in pipe.command_stack]
        if not fired and any(a[0] == "SET" and str(a[1]).startswith("gpu_identity:uuid:") for a in queued):
            fired.append(True)
            await action()
        return await real(pipe, *args, **kwargs)

    monkeypatch.setattr(redis.asyncio.client.Pipeline, "execute", execute)
    return fired


@pytest.mark.asyncio
async def test_the_loser_of_a_claim_race_keeps_no_pins(context_factory, monkeypatch):
    ca = FakeCa()
    card_x, card_y = ca.card(), ca.card()
    identity_x = await _identity_of(context_factory, ca, card_x)
    identity_y = await _identity_of(context_factory, ca, card_y)
    service = _redis_service()

    async def take():
        # another hotkey's anchor write takes the free card with its proof, right before this node's anchor write commits
        assert not await service._write_record(
            "hk-a:exec-a", lambda current: {"count": 1, "uuids": NEW}, {}, passed=True, attested={NEW: identity_x}
        )

    fired = _before_a_uuid_pin_exec(monkeypatch, take)
    result = await _cycle(context_factory, ca, service, "hk-b", "exec-b", _attests(card_y), (NEW,), enforce=False)
    monkeypatch.undo()

    assert fired and result.passed  # its check read a free card; its anchor write lost the entry
    assert await _get(service, f"gpu_identity:id:{identity_y}") is None
    assert await _get(service, f"gpu_identity:hw:{NEW.lower()}") is None
    await _holder_keeps_its_binding(context_factory, ca, service, card_x, identity_x)


def _set_before_the_checks_write(service, key, value, every=False):
    """Sets `key` on another connection after the check's read and before its write: once, or (`every`) to a new
    value before each write."""
    real = service.write_atomically
    calls = []

    async def write(writes):
        if every or not calls:
            await service.redis.set(key, f"{value}{len(calls)}" if every else value)
        calls.append(True)
        return await real(writes)

    service.write_atomically = write
    return calls


async def _pass_mark(service, holder):
    return await _get(service, gpu_identity_pass_key(holder))


@pytest.mark.asyncio
async def test_a_uuid_pin_bound_to_another_card_after_the_checks_read_fails_the_check_with_no_pass_mark(
    context_factory,
):
    ca = FakeCa()
    service = _redis_service()
    _set_before_the_checks_write(service, f"gpu_identity:uuid:{NEW.lower()}", "theirs")

    result = await _cycle(context_factory, ca, service, "hk-b", "exec-b", _attests(ca.card()), (NEW,), write=False)

    assert not result.passed and "identity_changed" in result.event.what_we_saw["findings"]
    assert "gpu_attested_cards" not in result.updates
    assert await _pass_mark(service, "hk-b:exec-b") is None
    assert await _get(service, f"gpu_identity:uuid:{NEW.lower()}") == "theirs"


@pytest.mark.asyncio
async def test_a_serial_bound_to_another_card_after_the_checks_read_is_reported_and_kept(context_factory):
    ca = FakeCa()
    card = ca.card()
    service = _redis_service()
    serial_key = f"{KEY_SERIAL}:1650123456789"
    _set_before_the_checks_write(service, serial_key, "gpu-elsewhere")

    def rows(n):
        return [{**_row(NEW, card, n), "serial": "1650123456789"}]

    result = await _cycle(context_factory, ca, service, "hk-b", "exec-b", rows, (NEW,), write=False)

    assert not result.passed and "serial_moved" in result.event.what_we_saw["findings"]
    assert await _pass_mark(service, "hk-b:exec-b") is None
    assert await _get(service, serial_key) == "gpu-elsewhere"


@pytest.mark.asyncio
async def test_hardware_pinned_to_the_uuid_after_the_checks_read_is_reported_and_kept(context_factory):
    ca = FakeCa()
    service = _redis_service()
    hw_key = f"{KEY_HW}:{NEW.lower()}"
    other = json.dumps({"name": "NVIDIA A100", "capacity": 40960})
    _set_before_the_checks_write(service, hw_key, other)

    result = await _cycle(context_factory, ca, service, "hk-b", "exec-b", _attests(ca.card()), (NEW,), write=False)

    assert not result.passed and "hardware_changed_under_uuid" in result.event.what_we_saw["findings"]
    assert await _pass_mark(service, "hk-b:exec-b") is None
    assert await _get(service, hw_key) == other


@pytest.mark.asyncio
async def test_one_uuid_listed_in_two_spellings_on_two_cards_is_reported_and_pins_neither(context_factory):
    ca = FakeCa()
    a, b = ca.card(), ca.card()
    service = _redis_service()

    def rows(n):
        return [_row(NEW, a, n), _row(VARIANT, b, n)]

    result = await _cycle(context_factory, ca, service, "hk-b", "exec-b", rows, (NEW, VARIANT), write=False)

    assert not result.passed and "duplicate_uuid" in result.event.what_we_saw["findings"]
    assert await _get(service, f"gpu_identity:uuid:{NEW.lower()}") is None


@pytest.mark.asyncio
async def test_a_check_whose_decided_keys_change_before_every_commit_is_withheld_not_judged(context_factory):
    ca = FakeCa()
    service = _redis_service()
    calls = _set_before_the_checks_write(service, f"gpu_identity:uuid:{NEW.lower()}", "theirs", every=True)

    # the run ends as a validator Redis fault (VALIDATOR_REDIS_UNAVAILABLE): no verdict, no score
    with pytest.raises(ReadChanged):
        await _cycle(context_factory, ca, service, "hk-b", "exec-b", _attests(ca.card()), (NEW,), write=False)

    assert len(calls) == IDENTITY_READ_ATTEMPTS
    assert await _pass_mark(service, "hk-b:exec-b") is None


async def _write_record_as_the_validator_does(service, field, record):
    async with service.redis.pipeline(transaction=True) as other:
        queue_record_write(other, field, json.dumps(record))
        await other.execute()


def test_every_src_write_of_a_verified_record_goes_through_queue_record_write():
    # a write outside the helper would skip the version bump, and no watching write would abort on it
    src = Path(redis_service_module.__file__).parents[1]
    helper = inspect.getsource(queue_record_write)
    writes = re.compile(
        r"\.(hset|hsetnx|hmset|hdel|hincrby|hincrbyfloat|delete|unlink|rename|renamenx|eval|evalsha)\("
        r"\s*(VERIFIED_JOB_COUNT_KEY|[\"']verified_job_counts[\"'])"
    )
    hits = []
    for path in sorted(src.rglob("*.py")):
        text = path.read_text().replace(helper, "")
        hits += [f"{path.relative_to(src)}: {m.group(0)}" for m in writes.finditer(text)]

    assert writes.search(helper)
    assert hits == []


@pytest.mark.asyncio
async def test_a_reset_lost_to_exhaustion_is_neither_written_nor_published_and_the_next_cycle_writes_it(monkeypatch):
    service = _redis_service()
    field, before = "hk-r:exec-r", {"count": 3, "uuids": NEW}
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, field, json.dumps(before))
    published = []

    async def publish(channel, message):
        published.append(message)

    service.publish = publish
    calls = _write_before_every_exec(monkeypatch, service, field)

    with pytest.raises(ReadChanged):
        await service.clear_verified_job_info("hk-r", "exec-r", prev_info=before)
    monkeypatch.undo()
    # the record still holds what asked for the reset, so the next cycle derives it again
    left = json.loads(await service.redis.hget(VERIFIED_JOB_COUNT_KEY, field))
    await service.clear_verified_job_info("hk-r", "exec-r", prev_info=left)

    assert len(calls) == 5 and left["count"] == 5
    assert json.loads(await service.redis.hget(VERIFIED_JOB_COUNT_KEY, field))["count"] == 0
    assert len(published) == 1


def _write_before_every_exec(monkeypatch, service, field):
    """Another client writes `field`'s record (as every record write does: the record and its version key in one
    transaction) after the anchor write's reads and before each of its EXECs."""
    real = redis.asyncio.client.Pipeline.execute
    calls = []

    async def execute(pipe, *args, **kwargs):
        if pipe.watching:
            calls.append(True)
            await _write_record_as_the_validator_does(service, field, {"count": len(calls)})
        return await real(pipe, *args, **kwargs)

    monkeypatch.setattr(redis.asyncio.client.Pipeline, "execute", execute)
    return calls


@pytest.mark.asyncio
async def test_an_anchor_write_whose_record_changes_before_every_commit_takes_nothing(monkeypatch):
    service = _redis_service()
    calls = _write_before_every_exec(monkeypatch, service, "hk-h:exec-h")

    with pytest.raises(ReadChanged):
        await _take_with_proof(service)
    monkeypatch.undo()

    assert len(calls) == 5
    assert await _holder(service, NEW) is None and await _proof(service, NEW) is None
    assert await _get(service, f"gpu_identity:uuid:{NEW.lower()}") is None


@pytest.mark.asyncio
async def test_another_nodes_record_write_between_the_watch_and_the_commit_does_not_abort_the_anchor_write(monkeypatch):
    service = _redis_service()
    calls = _write_before_every_exec(monkeypatch, service, "hk-z:exec-z")

    assert await _take_with_proof(service) is False
    monkeypatch.undo()

    assert len(calls) == 1  # committed on the first EXEC
    assert await _holder(service, NEW) == "hk-h:exec-h" and await _proof(service, NEW) == "hk-h:exec-h"


@pytest.mark.asyncio
async def test_a_holders_record_write_between_the_watch_and_the_commit_aborts_and_the_retry_decides_again(monkeypatch):
    """The claimed card's live holder (same hotkey, passing) moves its own anchor off the card before the claim
    commits: the first read held the card, the retry reads the new record and the claim takes it."""
    service = _redis_service()
    await service.redis.hset(VERIFIED_JOB_COUNT_KEY, "hk-h:exec-o", json.dumps({"count": 1, "uuids": NEW}))
    await service.redis.set(f"gpu_anchor:holder:{NEW.lower()}", "hk-h:exec-o")
    await service.redis.set(gpu_identity_pass_key("hk-h:exec-o"), str(time.time()))
    real = redis.asyncio.client.Pipeline.execute
    calls = []

    async def execute(pipe, *args, **kwargs):
        if pipe.watching and not calls:
            calls.append(True)
            await _write_record_as_the_validator_does(service, "hk-h:exec-o", {"count": 1, "uuids": OLD})
        elif pipe.watching:
            calls.append(True)
        return await real(pipe, *args, **kwargs)

    monkeypatch.setattr(redis.asyncio.client.Pipeline, "execute", execute)
    lost = await service._write_record(
        "hk-h:exec-h", lambda current: {"count": 1, "uuids": NEW}, {NEW.lower(): "hk-h:exec-o"}, passed=True
    )
    monkeypatch.undo()

    assert len(calls) == 2  # the first EXEC aborted, the retry committed
    assert lost is False and await _holder(service, NEW) == "hk-h:exec-h"


@pytest.mark.asyncio
async def test_a_card_that_only_coexists_gets_no_pin_from_the_write(context_factory):
    fleet = _Fleet()
    assert (await fleet.cycle(context_factory, "hk-a", "exec-a", attest=False)).passed
    # an attesting claim under another hotkey coexists with the live bare holder: no entry, so no proof and no pin
    assert (await fleet.cycle(context_factory, "hk-b", "exec-b", attest=True)).passed
    assert await _holder(fleet.service, NEW) == "hk-a:exec-a"
    assert await _proof(fleet.service, NEW) is None
    assert await _get(fleet.service, f"gpu_identity:uuid:{NEW.lower()}") is None


def _run_before_the_checks_first_write(service, other_check):
    """Runs `other_check` (another node's whole identity check) after this check's read and before its first write."""
    real = service.write_atomically
    calls = []

    async def write(writes):
        if not calls:
            service.write_atomically = real
            await other_check()
            service.write_atomically = write
        calls.append(True)
        return await real(writes)

    service.write_atomically = write
    return calls


@pytest.mark.asyncio
async def test_two_lapsed_siblings_re_anchoring_onto_each_others_cards_in_one_cycle_take_each_entry_once(
    context_factory,
):
    """Two nodes of one hotkey, both lapsed, each holding the card the other now lists. The second node's whole cycle
    (check and anchor write) runs between the first check's read and its write. A pass on cards not anchored yet holds
    nothing, so the first check decides again on what is there now and passes too; each entry is taken once, by its
    node's own anchor write, and no card is ever anchored by two records."""
    fleet = _Fleet()
    assert (await fleet.cycle(context_factory, "hk", "e1", attest=False, gpus=(OLD,))).passed
    assert (await fleet.cycle(context_factory, "hk", "e2", attest=False, gpus=(NEW,))).passed
    for holder in ("hk:e1", "hk:e2"):
        await fleet.service.redis.delete(gpu_identity_pass_key(holder))

    second = []

    async def e2_moves_onto_e1s_card():
        second.append(await fleet.cycle(context_factory, "hk", "e2", attest=False, gpus=(OLD,), reanchor=True))

    calls = _run_before_the_checks_first_write(fleet.service, e2_moves_onto_e1s_card)
    first = await fleet.cycle(context_factory, "hk", "e1", attest=False, gpus=(NEW,), reanchor=True)

    assert second[0].passed and first.passed
    assert len(calls) == 2  # the first commit found the entry it read changed and the check read again
    assert await _holder(fleet.service, OLD) == "hk:e2" and await _holder(fleet.service, NEW) == "hk:e1"
    records = await fleet.service.redis.hgetall(VERIFIED_JOB_COUNT_KEY)
    anchored = [u for raw in records.values() for u in anchor_uuids(json.loads(raw))]
    assert sorted(anchored) == sorted([OLD.lower(), NEW.lower()])  # each card under one record


@pytest.mark.asyncio
async def test_a_holders_proof_renewed_with_the_same_pins_between_the_read_and_the_write_refuses_the_claim(
    context_factory,
):
    """Under another hotkey only the holder's proof holds the card. Its proof lapsed when the claim read it, and the
    holder's own anchor write renews it (the pins it binds unchanged) before the claim commits: the claim decides
    again on the renewed proof and is refused."""
    fleet = _Fleet()
    assert (await fleet.cycle(context_factory, "hk-a", "exec-a", attest=True)).passed
    proof_key = f"gpu_anchor:attested:{NEW.lower()}"
    proof = await _get(fleet.service, proof_key)
    assert proof and proof.startswith("hk-a:exec-a ")
    await fleet.service.redis.delete(proof_key)

    async def holder_renews_its_proof():
        await fleet.service.redis.set(proof_key, proof)

    calls = _run_before_the_checks_first_write(fleet.service, holder_renews_its_proof)
    result = await fleet.cycle(context_factory, "hk-b", "exec-b", attest=True, write=False)

    assert len(calls) == 2
    assert _refused(result) and result.event.what_we_saw["refused"]["listed_by_another_node"] == [NEW]
    assert await _pass_mark(fleet.service, "hk-b:exec-b") is None


@pytest.mark.asyncio
async def test_nothing_a_claimant_does_under_its_own_hotkey_releases_another_hotkeys_holder(context_factory):
    """The claimant fails a cycle, lists other cards, and has its record reset: the holder's pass mark is untouched
    and the claim is still refused; only the mark running out lets the claim in."""
    fleet = _Fleet()
    assert (await fleet.cycle(context_factory, "hk-a", "exec-a", attest=True)).passed
    mark = await _pass_mark(fleet.service, "hk-a:exec-a")
    ttl = await fleet.service.redis.ttl(gpu_identity_pass_key("hk-a:exec-a"))

    assert not (await fleet.cycle(context_factory, "hk-b", "exec-b", attest=False)).passed  # a failing cycle
    assert (await fleet.cycle(context_factory, "hk-b", "exec-b", attest=True, gpus=(OLD,))).passed  # other cards
    record = await fleet.service.get_verified_job_info("hk-b", "exec-b", "hk-b")
    fleet.service.publish = _noop_publish
    await fleet.service.clear_verified_job_info("hk-b", "exec-b", prev_info=record)
    assert await _pass_mark(fleet.service, "hk-a:exec-a") == mark
    assert 0 < await fleet.service.redis.ttl(gpu_identity_pass_key("hk-a:exec-a")) <= ttl
    claim = await fleet.cycle(context_factory, "hk-b", "exec-b", attest=True, reanchor=True)
    assert _refused(claim) and await _holder(fleet.service, NEW) == "hk-a:exec-a"

    await _lapse(fleet.service, "hk-a:exec-a")
    claim = await fleet.cycle(context_factory, "hk-b", "exec-b", attest=True, reanchor=True)
    assert claim.passed and not _refused(claim) and await _holder(fleet.service, NEW) == "hk-b:exec-b"


async def _noop_publish(channel, message):
    return None


async def _noop():
    return None


@pytest.mark.asyncio
async def test_the_check_that_builds_the_anchor_index_commits_on_its_first_read(context_factory):
    fleet = _Fleet()
    assert await _get(fleet.service, "gpu_anchor:holders_built") is None
    calls = _run_before_the_checks_first_write(fleet.service, _noop)

    assert (await fleet.cycle(context_factory, "hk-a", "exec-a", attest=True, write=False)).passed

    assert len(calls) == 1  # the index it built is what it decided on: no read spent on its own build
    assert await _pass_mark(fleet.service, "hk-a:exec-a") is not None
