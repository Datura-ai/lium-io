"""The per-card pins (identity, hardware, serial) are written only by the anchor write, for the cards its entry names
after it: a refused, held or lost cycle pins none, so it cannot bind a card's serial (or identity) to its own UUID and
fail the real owner's later re-anchor. A failure write renews only owned pins, and only after a clean identity read."""
from __future__ import annotations

import pytest

from services.task.checks.gpu_attestation_identity import KEY_SERIAL

from tests.helpers import make_context
from tests.test_gpu_anchor_cross_hotkey_needs_attestation import _attests, _cycle, _get, _identity_of
from tests.test_gpu_attestation_identity_check import NEW, OLD, FakeCa, _hw, _refused, _row
from tests.test_verified_job_anchor_record import _redis_service


@pytest.fixture
def context_factory():
    def _factory(**overrides):
        return make_context(**overrides)

    return _factory


EXTRA = "GPU-77777777-7777-4777-8777-777777777777"
FILLER = "GPU-11111111-1111-1111-1111-111111111111"
SERIAL = "1650123456789"


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", [False, True])
async def test_a_refused_placeholder_cycle_pins_no_serial_and_the_real_owners_reanchor_passes(context_factory, enforce):
    ca = FakeCa()
    service = _redis_service()

    refused = await _cycle(
        context_factory, ca, service, "hk-x", "exec-x",
        lambda n: [_hw(FILLER), _hw(OLD, serial=SERIAL)], (FILLER, OLD), enforce=enforce, reanchor=True,
    )
    owner = await _cycle(
        context_factory, ca, service, "hk-y", "exec-y",
        lambda n: [_hw(NEW, serial=SERIAL)], (NEW,), enforce=enforce, reanchor=True,
    )

    assert _refused(refused)
    assert "serial_moved" not in owner.event.what_we_saw["findings"]
    assert owner.passed is True
    assert await _get(service, f"{KEY_SERIAL}:{SERIAL}") == NEW.lower()


async def _pins(service, gpu_uuid, identity=None):
    u = gpu_uuid.lower()
    keys = [f"gpu_identity:uuid:{u}", f"gpu_identity:hw:{u}", *([f"gpu_identity:id:{identity}"] if identity else [])]
    return [await _get(service, k) for k in keys]


@pytest.mark.asyncio
async def test_a_shadow_hold_pins_no_card_of_the_refused_set(context_factory):
    ca = FakeCa()
    held, extra = ca.card(), ca.card()
    service = _redis_service()
    assert (await _cycle(context_factory, ca, service, "hk-a", "exec-a", _attests(held), (NEW,))).passed
    # another hotkey lists the held card (attesting it) beside a free one; shadow keeps its score
    claim = await _cycle(
        context_factory, ca, service, "hk-b", "exec-b",
        lambda n: [_row(NEW, held, n), _row(EXTRA, extra, n)], (NEW, EXTRA), enforce=False, reanchor=True,
    )
    assert claim.passed and claim.event.what_we_saw["card_hold_shadow"] == [NEW]
    assert await _pins(service, EXTRA, await _identity_of(context_factory, ca, extra)) == [None, None, None]
    assert await _get(service, f"gpu_anchor:holder:{EXTRA.lower()}") is None


async def _later_check_failed(context_factory, ca, service, card):
    """A cycle of hk-a's node whose identity check ran on `card`, then a later check failed: the failure write."""
    record = await service.get_verified_job_info("hk-a", "exec-a", "hk-a")
    result = await _cycle(
        context_factory, ca, service, "hk-a", "exec-a", _attests(card), (NEW,), enforce=False, write=False
    )
    await service.set_verified_job_info(
        "hk-a", "exec-a", prev_info=record, success=False,
        holders_seen=result.updates.get("gpu_anchor_holders_seen"),
        attested=result.updates.get("gpu_attested_cards"), hw=result.updates.get("gpu_hw_cards"),
    )
    return result


@pytest.mark.asyncio
@pytest.mark.parametrize("finding", [False, True], ids=["clean", "identity_finding"])
async def test_a_later_check_failure_renews_the_owned_pins_only_after_a_clean_identity_read(context_factory, finding):
    ca = FakeCa()
    card, other = ca.card(), ca.card()
    service = _redis_service()
    assert (await _cycle(context_factory, ca, service, "hk-a", "exec-a", _attests(card), (NEW,))).passed
    keys = [f"gpu_identity:uuid:{NEW.lower()}", f"gpu_identity:hw:{NEW.lower()}"]
    for k in keys:
        await service.redis.pexpire(k, 5000)
    result = await _later_check_failed(context_factory, ca, service, other if finding else card)
    assert bool(result.event.what_we_saw["findings"]) is finding
    for k in keys:
        assert (await service.redis.pttl(k) > 5000) is not finding  # renewed only on the clean read
    assert await _get(service, keys[0]) == await _identity_of(context_factory, ca, card)
