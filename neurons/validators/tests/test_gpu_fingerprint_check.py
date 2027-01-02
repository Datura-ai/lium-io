"""GpuFingerprintCheck: the anchored GPU UUID set of a listed node (DAH-3457).

A full set of other cards (same count) is re-anchored and passes, and so are cards added beside every anchored one
while no pod runs; any other change resets verification (GPU_MISSING when only anchored cards are missing). Nothing breaks the
anchor for good.
"""

import json
from unittest.mock import patch

import pytest

from neurons.validators.src.services.task.checks.gpu_fingerprint import GpuFingerprintCheck
from neurons.validators.src.services.task.messages import GpuFingerprintMessages as Msg, render_message
from neurons.validators.src.services.task.pipeline import CheckResult, Pipeline

from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse, RentedPod
from tests.helpers import build_context_config, build_services, build_state, default_executor



def _live_rental() -> RentedExecutorsResponse:
    executor = default_executor()
    return RentedExecutorsResponse(
        executors={
            executor.uuid: RentedExecutor(
                miner_hotkey="miner-hotkey",
                executor_ip_address=executor.address,
                executor_ip_port=str(executor.port),
                pods=[RentedPod(pod_id="pod-1", container_name="pod_p1")],
            )
        },
        banned_guids=[],
    )


def _ctx(context_factory, *, prev_uuids: str, current_uuids: str, anchor_broken: bool = False, rented=None):
    from tests.test_rented_gpu_drop_check import _attest_ssh

    verified = {"uuids": prev_uuids} if prev_uuids else {}
    if anchor_broken:
        verified["anchor_broken"] = True
    return context_factory(
        services=build_services(),
        config=build_context_config(),
        state=build_state(gpu_uuids=current_uuids, rented_data=rented),
        verified=verified,
        ssh=_attest_ssh([{"uuid": u, "cert_rc": 3} for u in current_uuids.split(",") if u]),
    )


async def _run(context_factory, **kwargs):
    return await GpuFingerprintCheck().run(_ctx(context_factory, **kwargs))


@pytest.mark.parametrize(
    "prev_uuids,current_uuids,expected_pass,expected_reason,expect_clear",
    [
        ("", "", True, Msg.UUID_OK.reason, False),
        ("", "gpu-001", True, Msg.UUID_OK.reason, False),
        ("gpu-001", "", True, Msg.UUID_OK.reason, False),
        ("gpu-001,gpu-002", "gpu-001,gpu-002", True, Msg.UUID_OK.reason, False),
        ("gpu-002,gpu-001", "gpu-001,gpu-002", True, Msg.UUID_OK.reason, False),  # sorted comparison
        ("gpu-001,gpu-002", "gpu-001,gpu-003", True, Msg.UUID_OK.reason, False),  # same count: re-anchored, no move
        ("gpu-001,gpu-002", "gpu-003,gpu-004", True, Msg.UUID_OK.reason, False),  # whole set other cards
        ("gpu-001", "gpu-001,gpu-002", True, Msg.UUID_OK.reason, False),  # a card added, no rental: re-anchored
        ("gpu-001,gpu-002", "gpu-001,gpu-003,gpu-004", False, Msg.UUID_CHANGED.reason, True),  # more cards, one gone
        ("gpu-001,gpu-002", "gpu-003", False, Msg.UUID_CHANGED.reason, True),  # fewer cards, one foreign
    ],
)
@pytest.mark.asyncio
async def test_a_full_set_change_or_added_cards_pass_and_any_other_change_fails(
    prev_uuids, current_uuids, expected_pass, expected_reason, expect_clear, context_factory
):
    """Regression: a full set of other cards or added cards fail or are held instead of re-verifying, a set that
    lost cards passes, or a first verification (no anchor yet) fails."""
    result = await _run(context_factory, prev_uuids=prev_uuids, current_uuids=current_uuids)

    assert result.passed is expected_pass
    assert result.event.reason_code == expected_reason
    assert "gpu_anchor_broken" not in result.updates
    if expect_clear:
        assert result.updates.get("clear_verified_job_info") is True
    else:
        assert "clear_verified_job_info" not in result.updates
    changed = set(prev_uuids.split(",")) != set(current_uuids.split(","))
    reanchored = bool(prev_uuids and current_uuids) and expected_pass and changed
    assert result.updates.get("gpu_reanchor", False) is reanchored
    # DAH-7595: the move is reported only on a re-anchor to a disjoint set (a partial change re-anchors without it),
    # with the anchored set it replaced and the set now anchored
    moved = reanchored and set(prev_uuids.split(",")).isdisjoint(current_uuids.split(","))
    expected_moved = (
        {"previous": sorted(set(prev_uuids.split(","))), "current": sorted(set(current_uuids.split(",")))}
        if moved
        else None
    )
    assert result.updates.get("gpu_set_moved") == expected_moved


@pytest.mark.asyncio
async def test_only_missing_cards_are_gpu_missing_and_an_old_broken_mark_is_ignored(context_factory):
    """Regression: a changed set marks the anchor broken for good, or a mark written by that retired rule keeps
    failing a node whose set reads clean."""
    missing = await _run(context_factory, prev_uuids="gpu-001,gpu-002", current_uuids="gpu-001")
    assert missing.passed is False and missing.event.reason_code == Msg.GPU_MISSING.reason
    assert missing.updates["clear_verified_job_info"] is True and "gpu_anchor_broken" not in missing.updates

    old_mark = await _run(
        context_factory, prev_uuids="gpu-001,gpu-002", current_uuids="gpu-001,gpu-002", anchor_broken=True
    )
    assert old_mark.passed is True and old_mark.event.reason_code == Msg.UUID_OK.reason


@pytest.mark.parametrize(
    "kwargs",
    [
        {"prev_uuids": "gpu-001,gpu-002", "current_uuids": "gpu-001"},
        {"prev_uuids": "gpu-001,gpu-002", "current_uuids": "gpu-001,gpu-003,gpu-004"},
    ],
)
@pytest.mark.asyncio
async def test_a_changed_set_under_a_live_rental_fails_without_stopping_the_rented_checks(
    kwargs, context_factory
):
    """Regression (27 Oct): a rented node back from a reboot under a new GPU UUID halted here every cycle, so the
    rented-pod checks never ran again while the backend still showed the pod RUNNING."""
    idle = await GpuFingerprintCheck().run(_ctx(context_factory, **kwargs))
    rented = await GpuFingerprintCheck().run(_ctx(context_factory, rented=_live_rental(), **kwargs))

    assert (idle.passed, idle.fatal) == (False, None)
    assert "gpu_fingerprint_passed" not in idle.updates
    assert (rented.passed, rented.fatal) == (False, False)
    assert rented.updates == {**idle.updates, "gpu_fingerprint_passed": False}
    # a rented node cannot be deleted, but its cards can be put back at once (GPU_MISSING asks for no removal)
    if rented.event.reason_code == Msg.UUID_CHANGED.reason:
        assert rented.event.remediation.startswith("Put in as many cards of the same model as before")
        assert "wait until no rental is open on the node, then remove it" in rented.event.remediation


@pytest.mark.asyncio
async def test_cards_added_under_a_live_rental_are_not_re_anchored(context_factory):
    result = await _run(
        context_factory, prev_uuids="gpu-001", current_uuids="gpu-001,gpu-002", rented=_live_rental()
    )
    assert (result.passed, result.fatal) == (False, False)
    assert result.event.reason_code == Msg.UUID_CHANGED.reason
    assert "gpu_reanchor" not in result.updates


class _RentedHalt:
    """Stands in for TenantEnforcementCheck: a rented node's run ends here with a rented score."""

    check_id = "executor.validate.rented_state"
    fatal = True

    async def run(self, ctx):
        event = render_message(Msg.UUID_OK, ctx=ctx, check_id=self.check_id, what={})
        return CheckResult(
            passed=True, event=event, halt=True, updates={"rented": True, "score": 1.0, "job_score": 1.0, "success": True}
        )


class _Sink:
    async def emit(self, event):
        pass


@pytest.mark.parametrize("rented", [False, True])
@pytest.mark.asyncio
async def test_the_run_still_ends_as_the_fingerprint_failure_after_the_rented_checks(rented, context_factory):
    ctx = _ctx(
        context_factory,
        prev_uuids="gpu-001,gpu-002",
        current_uuids="gpu-001",
        rented=_live_rental() if rented else None,
    )
    ok, events, end = await Pipeline([GpuFingerprintCheck(), _RentedHalt()], _Sink()).run(ctx)

    assert ok is False
    assert events[-1].reason_code == Msg.GPU_MISSING.reason
    assert [e.check_id for e in events] == (
        ["executor.validate.rented_state", "gpu.validate.fingerprint"] if rented else ["gpu.validate.fingerprint"]
    )
    assert (end.rented, end.score, end.success, end.clear_verified_job_info) == (False, 0.0, False, True)


@pytest.mark.parametrize(
    "prev_spec,current_spec,reanchored",
    [
        ("NVIDIA H100 80GB HBM3:2", "NVIDIA B300 SXM6 AC:2", False),  # another model: another machine
        ("NVIDIA B300 SXM6 AC:2", "NVIDIA B300 SXM6 PC:2", True),  # one card under two datacenter names
        ("NVIDIA H100 80GB HBM3:2", "NVIDIA H100 80GB HBM3:2", True),
        # a rented dropout respecs the record to one card but keeps both UUIDs: the same model is still re-anchored
        ("NVIDIA A100 80GB PCIe:1", "NVIDIA A100 80GB PCIe:2", True),
    ],
)
@pytest.mark.asyncio
async def test_a_full_set_is_re_anchored_only_onto_the_records_model(
    prev_spec, current_spec, reanchored, context_factory
):
    """Regression (DAH-7001): other cards of another model were re-anchored here, so any run that ended before the
    spec change decision saved them as the node's cards and the next cycle verified the other model under the node."""
    ctx = context_factory(
        services=build_services(),
        config=build_context_config(),
        state=build_state(gpu_uuids="gpu-003,gpu-004", gpu_model_count=current_spec),
        verified={"uuids": "gpu-001,gpu-002", "spec": prev_spec},
    )

    result = await GpuFingerprintCheck().run(ctx)

    assert result.passed is True
    assert result.updates.get("gpu_reanchor", False) is reanchored


# --- a partial swap names its added cards to the backend (which moves a rented pod onto them) only once vetted ------

KEPT = "GPU-0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d"
GONE = "GPU-5d6e7f80-9a1b-4c2d-8e3f-4a5b6c7d8e9f"
ADDED = "GPU-7e8f9a0b-1c2d-4e3f-8a4b-5c6d7e8f9a0b"
SECOND = "GPU-8f9a0b1c-2d3e-4f4a-8b5c-6d7e8f9a0b1c"


async def _partial_swap(
    context_factory, added, redis=None, enforce=False, prev=f"{KEPT},{GONE}", current=None, is_rented=True
):
    # by default one anchored card kept, one gone, and one more card than anchored: not a full set change
    current = current or f"{KEPT},{added},{SECOND}"
    ctx = _ctx(
        context_factory, prev_uuids=prev, current_uuids=current, rented=_live_rental() if is_rented else None
    )
    if redis is not None:
        ctx = ctx.model_copy(update={"services": build_services(redis=redis)})
    with patch("neurons.validators.src.services.task.checks.gpu_attestation_identity.settings") as s:
        s.DRY_RUN = False
        s.GPU_ATTESTATION_IDENTITY_ENFORCEMENT_ENABLED = enforce
        s.CC_VBIOS_MINIMUMS = {}
        s.CC_VBIOS_MINIMUM_ENFORCEMENT_ENABLED = False
        return await GpuFingerprintCheck().run(ctx)


async def _hold(redis, holder, card):
    """`card` anchored by `holder`, which passed its identity check just now."""
    import time

    for key in {card, card.lower()}:  # the listed and the lower-case spelling
        await redis.set(f"gpu_anchor:holder:{key}", holder)
    await redis.hset("verified_job_counts", holder, json.dumps({"uuids": card}))
    await redis.set(f"gpu_identity:pass:{holder}", str(time.time()))


@pytest.mark.asyncio
async def test_a_clean_partial_swap_under_a_rental_names_the_added_card(context_factory):
    result = await _partial_swap(context_factory, ADDED)
    assert result.event.reason_code == Msg.UUID_CHANGED.reason
    assert result.event.what_we_saw["unexpected"] == sorted([ADDED, SECOND])
    assert result.event.what_we_saw["current"] == f"{KEPT},{ADDED},{SECOND}"
    assert "faults" not in result.event.what_we_saw


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", [False, True], ids=["shadow", "enforce"])
@pytest.mark.parametrize(
    "held_elsewhere",
    [None, "miner-hotkey:executor-999", "other-hotkey:executor-999"],
    ids=["filler", "same-hotkey-live-holder", "another-hotkeys-pinned-card"],
)
async def test_a_spoofed_added_card_in_a_partial_swap_is_never_named(context_factory, held_elsewhere, enforce):
    from tests.helpers import FakeRedis

    redis = FakeRedis()
    added = ADDED if held_elsewhere else "GPU-11111111-1111-1111-1111-111111111111"
    if held_elsewhere:
        # same hotkey: the live holder holds the card against any listing. Another hotkey: its proof holds nothing
        # against an unattested listing, so what withholds the card is its pin (it attested before, unavailable now)
        holder = held_elsewhere
        await _hold(redis, holder, ADDED)
        if holder.startswith("other-hotkey:"):
            await redis.set(f"gpu_anchor:attested:{ADDED.lower()}", f"{holder} card-identity")
            await redis.set(f"gpu_identity:uuid:{ADDED.lower()}", "card-identity")
            await redis.set("gpu_identity:id:card-identity", ADDED.lower())
    # a card really gone besides the held one: fails in both modes
    result = await _partial_swap(context_factory, added, redis, enforce)
    seen = result.event.what_we_saw
    assert result.event.reason_code == Msg.UUID_CHANGED.reason and result.passed is False
    assert seen["unexpected"] == [] and seen["faults"] == ["cards_withheld"]
    # the whole added set is withheld: the backend gets no card of it to move the pod onto
    assert seen["current"] == KEPT and seen["missing"] == [GONE]


@pytest.mark.asyncio
@pytest.mark.parametrize("enforce", [False, True], ids=["shadow", "enforce"])
@pytest.mark.parametrize("also_added", [None, SECOND], ids=["only-the-held-card", "and-a-card-not-held"])
@pytest.mark.parametrize("is_rented", [False, True], ids=["idle", "rented"])
async def test_an_added_card_another_nodes_anchor_holds_fails_the_node_in_every_mode(
    context_factory, enforce, also_added, is_rented
):
    from tests.helpers import FakeRedis

    redis = FakeRedis()
    await _hold(redis, "miner-hotkey:executor-999", ADDED)
    current = ",".join([KEPT, GONE, ADDED, *([also_added] if also_added else [])])
    result = await _partial_swap(context_factory, ADDED, redis, enforce, current=current, is_rented=is_rented)
    seen = result.event.what_we_saw
    # never named to the backend and never anchored, in any mode
    assert ADDED not in seen["current"] and not result.updates.get("gpu_reanchor")
    assert seen["faults"] == ["cards_withheld"]
    assert result.passed is False and result.event.reason_code == Msg.UUID_CHANGED.reason


@pytest.mark.asyncio
async def test_a_partial_swap_names_its_added_cards_while_another_record_is_indexed_for_a_kept_one(context_factory):
    import time

    from tests.helpers import FakeRedis

    # the index build gave the node's kept card to another record that anchors it too: that is no claim
    redis = FakeRedis()
    redis.store["gpu_anchor:holders_built"] = "1"
    for key in {KEPT, KEPT.lower()}:  # the listed and the lower-case spelling
        await redis.set(f"gpu_anchor:holder:{key}", "other-hotkey:executor-999")
    await redis.hset("verified_job_counts", "other-hotkey:executor-999", json.dumps({"uuids": KEPT}))
    await redis.set("gpu_identity:pass:other-hotkey:executor-999", str(time.time()))
    own = f"miner-hotkey:{default_executor().uuid}"
    await redis.hset("verified_job_counts", own, json.dumps({"uuids": f"{KEPT},{GONE}"}))
    seen = (await _partial_swap(context_factory, ADDED, redis)).event.what_we_saw
    assert seen["unexpected"] == sorted([ADDED, SECOND]) and "faults" not in seen
    assert seen["current"] == f"{KEPT},{ADDED},{SECOND}"


@pytest.mark.asyncio
async def test_a_partial_swap_is_withheld_only_while_the_record_is_unreadable(context_factory):
    from tests.helpers import FakeRedis

    redis = FakeRedis(failing=True)
    unread = (await _partial_swap(context_factory, ADDED, redis)).event.what_we_saw
    # not judged is told apart from refused
    assert unread["unexpected"] == [] and unread["faults"] == ["identity_unread"]
    redis.failing = False
    assert (await _partial_swap(context_factory, ADDED, redis)).event.what_we_saw["unexpected"] == sorted([ADDED, SECOND])
