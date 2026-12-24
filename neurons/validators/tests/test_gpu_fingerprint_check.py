"""GpuFingerprintCheck: the anchored GPU UUID set of a listed node (DAH-3457).

A full set of other cards (same count) is re-anchored and passes; a set that lost or gained cards
resets verification (GPU_MISSING when only anchored cards are missing). Nothing breaks the
anchor for good.
"""

import json
from unittest.mock import patch

import pytest
from neurons.validators.src.services.task.checks.gpu_fingerprint import (
    GpuFingerprintCheck,
)
from neurons.validators.src.services.task.messages import GpuFingerprintMessages as Msg
from protocol.vc_protocol.compute_requests import (
    RentedExecutor,
    RentedExecutorsResponse,
    RentedPod,
)

from tests.helpers import (
    build_context_config,
    build_services,
    build_state,
    default_executor,
)


def _attest_ssh(rows: list[dict]):
    from types import SimpleNamespace

    from neurons.validators.src.services.task.checks.gpu_attestation_identity import (
        ATTEST_MARKER,
    )

    async def run(cmd, *args, **kwargs):
        return SimpleNamespace(exit_status=0, stdout=ATTEST_MARKER + json.dumps(rows) + "\n", stderr="")

    return SimpleNamespace(run=run)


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
    verified = {"uuids": prev_uuids} if prev_uuids else {}
    if anchor_broken:
        verified["anchor_broken"] = True
    return context_factory(
        services=build_services(),
        config=build_context_config(),
        state=build_state(gpu_uuids=current_uuids, rented_data=rented),
        verified=verified,
    )


KEPT = "GPU-0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d"
GONE = "GPU-5d6e7f80-9a1b-4c2d-8e3f-4a5b6c7d8e9f"
ADDED = "GPU-7e8f9a0b-1c2d-4e3f-8a4b-5c6d7e8f9a0b"
SECOND = "GPU-8f9a0b1c-2d3e-4f4a-8b5c-6d7e8f9a0b1c"


async def _partial_swap(context_factory, added, redis=None, enforce=False, prev=f"{KEPT},{GONE}", current=None):
    # by default one anchored card kept, one gone, and one more card than anchored: not a full set change
    current = current or f"{KEPT},{added},{SECOND}"
    pass

    ctx = _ctx(context_factory, prev_uuids=prev, current_uuids=current, rented=_live_rental())
    ctx = ctx.model_copy(update={"ssh": _attest_ssh([{"uuid": u, "cert_rc": 3} for u in current.split(",")])})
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
@pytest.mark.parametrize("enforce", [False, True], ids=["shadow", "enforce"])
@pytest.mark.parametrize("also_added", [None, SECOND], ids=["only-the-held-card", "and-a-card-not-held"])
async def test_an_added_card_another_nodes_anchor_holds_fails_the_node_in_every_mode(
    context_factory, enforce, also_added
):
    from tests.helpers import FakeRedis

    redis = FakeRedis()
    await _hold(redis, "miner-hotkey:executor-999", ADDED)
    current = ",".join([KEPT, GONE, ADDED, *([also_added] if also_added else [])])
    result = await _partial_swap(context_factory, ADDED, redis, enforce, current=current)
    seen = result.event.what_we_saw
    # never named to the backend and never anchored, in any mode
    assert ADDED not in seen["current"] and not result.updates.get("gpu_reanchor")
    assert seen["faults"] == ["cards_withheld"]
    assert result.passed is False and result.event.reason_code == Msg.UUID_CHANGED.reason
