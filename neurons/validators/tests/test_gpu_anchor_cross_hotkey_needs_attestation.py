"""A card is held against a node under another hotkey only when the holder's own identity check proved it by
attestation. A UUID the host reports without that proof is no ownership across hotkeys: two hotkeys can list it, as
before the anchor index. Same-hotkey rules are unchanged."""
from __future__ import annotations

import pytest

from tests.helpers import make_context
from tests.test_gpu_attestation_identity_check import NEW, FakeCa, _ctx, _hw, _refused, _row, _run
from tests.test_gpu_anchor_take_back_same_hotkey_only import _holder
from tests.test_verified_job_anchor_record import _redis_service


@pytest.fixture
def context_factory():
    def _factory(**overrides):
        return make_context(**overrides)

    return _factory


class _Fleet:
    """One validator's Redis and one card per UUID; `attest` says which nodes' hosts can attest the card."""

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

    async def cycle(self, context_factory, hotkey, executor, *, attest, gpus=(NEW,), enforce=True, write=True):
        """One cycle as the pipeline runs it: the record read, the check, the record write on a pass (`write`)."""
        record = await self.service.get_verified_job_info(hotkey, executor, hotkey)
        ctx = _ctx(context_factory, self.ca, self.rows(gpus, attest), gpus=tuple(gpus), redis=self.service)
        ctx = ctx.model_copy(
            update={
                "executor": ctx.executor.model_copy(update={"uuid": executor, "address": f"{executor}.test"}),
                "miner_hotkey": hotkey,
                "verified": record or {},
            }
        )
        result = await _run(ctx, self.ca, enforce)
        if result.passed and write:
            await self.service.set_verified_job_info(
                hotkey, executor, prev_info=record, uuids=",".join(gpus),
                holders_seen=result.updates.get("gpu_anchor_holders_seen"),
            )
        return result


@pytest.mark.asyncio
@pytest.mark.parametrize("genuine_attests", [True, False])
async def test_an_unattested_first_anchor_never_refuses_the_node_under_another_hotkey(context_factory, genuine_attests):
    fleet = _Fleet()
    assert (await fleet.cycle(context_factory, "hk-a", "exec-a", attest=False)).passed
    assert await _holder(fleet.service, NEW) == "hk-a:exec-a"

    result = await fleet.cycle(context_factory, "hk-b", "exec-b", attest=genuine_attests)
    assert result.passed and not _refused(result)
    assert await _holder(fleet.service, NEW) == "hk-b:exec-b"


@pytest.mark.asyncio
async def test_an_attested_anchor_still_refuses_an_attested_claim_under_another_hotkey(context_factory):
    fleet = _Fleet()
    assert (await fleet.cycle(context_factory, "hk-a", "exec-a", attest=True)).passed

    result = await fleet.cycle(context_factory, "hk-b", "exec-b", attest=True)
    assert _refused(result)
    assert result.event.what_we_saw["refused"]["listed_by_another_node"] == [NEW]
    assert await _holder(fleet.service, NEW) == "hk-a:exec-a"


@pytest.mark.asyncio
async def test_an_unattested_claim_against_an_attested_holder_is_refused(context_factory):
    fleet = _Fleet()
    assert (await fleet.cycle(context_factory, "hk-a", "exec-a", attest=True)).passed

    result = await fleet.cycle(context_factory, "hk-b", "exec-b", attest=False)
    assert _refused(result)
    assert await _holder(fleet.service, NEW) == "hk-a:exec-a"


@pytest.mark.asyncio
async def test_attestation_that_starts_later_holds_across_hotkeys_from_the_first_attested_pass(context_factory):
    """Unattested to attested between cycles: nothing is held against another hotkey before the holder's first
    attested passing cycle, and the card is held from that cycle on (the claim before it is not written)."""
    fleet = _Fleet()
    assert (await fleet.cycle(context_factory, "hk-a", "exec-a", attest=False)).passed
    assert (await fleet.cycle(context_factory, "hk-b", "exec-b", attest=False, write=False)).passed

    assert (await fleet.cycle(context_factory, "hk-a", "exec-a", attest=True)).passed
    assert await _holder(fleet.service, NEW) == "hk-a:exec-a"
    assert _refused(await fleet.cycle(context_factory, "hk-b", "exec-b", attest=False))


@pytest.mark.asyncio
async def test_attestation_that_goes_dark_keeps_the_proof_until_it_runs_out_and_is_never_renewed(context_factory):
    """Attested to unavailable between cycles: the dark cycle is the identity_changed finding and renews no proof, so
    the card stays held across hotkeys only until the last proof runs out (as long as a pass mark), then is released."""
    fleet = _Fleet()
    assert (await fleet.cycle(context_factory, "hk-a", "exec-a", attest=True)).passed
    key = f"gpu_anchor:attested:{NEW.lower()}"
    ttl = await fleet.service.redis.pttl(key)
    assert 0 < ttl <= 14 * 24 * 3600 * 1000

    dark = await fleet.cycle(context_factory, "hk-a", "exec-a", attest=False, enforce=False)
    assert "identity_changed" in dark.event.what_we_saw["findings"]
    assert 0 < await fleet.service.redis.pttl(key) <= ttl
    assert _refused(await fleet.cycle(context_factory, "hk-b", "exec-b", attest=False))

    await fleet.service.redis.delete(key)  # the proof's 14 days are up
    # shadow: the card's own UUID pin still reports the missing attestation, which is a finding, not ownership
    result = await fleet.cycle(context_factory, "hk-b", "exec-b", attest=False, enforce=False)
    assert result.passed and not _refused(result)
    assert await _holder(fleet.service, NEW) == "hk-b:exec-b"
