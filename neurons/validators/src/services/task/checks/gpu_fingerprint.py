from __future__ import annotations

import logging

from redis.exceptions import RedisError
from services.gpu_spec_table import H100_PCIE, H100_SXM, normalize_gpu_model
from services.redis_service import GPU_ANCHOR_KEY, GPUS_TAKEN_OUT_PREFIX, RedisWrites

from core.config import settings

from ..messages import GpuFingerprintMessages as Msg, render_message
from ..pipeline import CheckResult, Context
from .banned_provider import has_live_rental
from .gpu_attestation_identity import new_cards_withheld
from .rental_probe import revoke_rental_probe_pass

logger = logging.getLogger(__name__)

# What a differing set that is not a full change is: only cards missing, or other cards among fewer or more.
# Written into the reset evidence as `anchor_hard_would_be` (the backend tells a missing card from the rest by it).
DECISION_GPU_MISSING = "GPU_MISSING"
DECISION_ANCHOR_BROKEN = "ANCHOR_BROKEN"


def full_set_changed(anchor: list[str], current: list[str]) -> bool:
    """The node lists as many distinct cards as it was anchored with, but not the same ones (a VM host can get
    other physical GPUs on a reboot). Not a fault, rented or idle: GpuFingerprintCheck re-anchors the node to the
    new set and verifies it the same cycle, and GpuLossHoldCheck holds nothing for it. Fewer cards is a dropout."""
    return bool(anchor) and len(current) == len(anchor) and set(current) != set(anchor)


def cards_added(anchor: list[str], current: list[str]) -> bool:
    """Every anchored card is still listed, with more cards beside them: the owner put GPUs into the same machine."""
    return bool(anchor) and set(anchor) < set(current)


async def cards_taken_out(ctx: Context, anchor: list[str], current: list[str]) -> bool:
    """An idle node lists only some of its anchored cards and its provider said in the portal that the rest were taken
    out. Without that word a missing card is a dropout. A card put back later is an added one (`cards_added`).
    One word covers one removal: it ends once a card it covered, or the whole anchored set, is listed."""
    if not anchor or not current:
        return False
    from .rented_gpu_drop import judge_rented_gpus

    # the loss hold's own judgement of the scrape: a set it rejects never takes the provider's word
    is_removal = set(current) < set(anchor) and not has_live_rental(ctx) and not judge_rented_gpus(
        rented_gpu_count=None,
        anchor_uuids=[],
        nvml_count=ctx.state.gpu_count or 0,
        listed_uuids=current,
        listed_count=len(current),
        scrape_error=(ctx.state.specs or {}).get("gpu_scrape_error"),
    )
    key = f"{GPUS_TAKEN_OUT_PREFIX}:{ctx.executor.uuid}"
    left = ",".join(current)
    try:
        approval = await ctx.services.redis.get(key)
        approval = approval.decode() if isinstance(approval, bytes) else approval
        if not approval:
            return False
        if set(anchor) <= set(current) or (approval != "1" and set(current) - set(approval.split(","))):
            if not settings.DRY_RUN:
                await ctx.services.redis.delete(key)
            return False
        if not is_removal:
            return False
        if approval == "1":
            # the provider's word covers the first clean smaller set seen live, through the reset and re-anchor
            if not settings.DRY_RUN:
                await ctx.services.redis.write_atomically(RedisWrites().set(key, left, keepttl=True))
            return True
        return approval == left
    except (RedisError, OSError):
        logger.warning("Redis unavailable: missing GPUs judged as a dropout", exc_info=True, extra=ctx.default_extra)
        return False


# DAH-6546: the same GPU under two datacenter names, one explicit pair as the backend's GPU-set move treats it
# (executor_gpu.py _swap_model); never a broad grouping, which could let a node swap to a weaker GPU without a reset
_SAME_MODEL = {H100_SXM: H100_PCIE, "NVIDIA B300 SXM6 PC": "NVIDIA B300 SXM6 AC"}


def as_listed(spec: str) -> str:
    # DAH-5677: an H100 SXM-on-PCIe-adapter node verified before as "H100 80GB HBM3:N" is listed as "H100 PCIe:N" now
    # a spec stored before a naming rule existed (a raw driver name) compares as the model it maps to now
    model, sep, count = spec.rpartition(":")
    if not sep:
        return spec
    model = normalize_gpu_model(model)
    return f"{_SAME_MODEL.get(model, model)}{sep}{count}"


def listed_model(spec: str) -> str:
    # the model only: a rented dropout respecs the record's count but keeps every anchored UUID (DAH-7001)
    return as_listed(spec).rpartition(":")[0]


def _same_model(ctx: Context) -> bool:
    previous = (ctx.verified or {}).get("spec")
    current = ctx.state.gpu_model_count
    return not previous or not current or listed_model(previous) == listed_model(current)


def split_uuids(csv: str) -> list[str]:
    """The distinct UUIDs of a comma-joined list, sorted.

    A UUID listed twice is one card read twice (`gpu_uuids` is joined from `gpu_details[*].uuid` by the
    scrape), never a second card, so one copy counts.
    """
    return sorted({u for u in csv.split(",") if u})


def _failed(ctx: Context, event, updates: dict) -> CheckResult:
    """A failed check; under a live rental the run continues to the rented-pod checks and the score gate
    (calculate_scores) zeroes the node instead of the halt."""
    if not has_live_rental(ctx):
        return CheckResult(passed=False, event=event, updates=updates)
    return CheckResult(passed=False, event=event, updates={**updates, "gpu_fingerprint_passed": False}, fatal=False)


class GpuFingerprintCheck:
    """Compare the anchored GPU UUID set with the latest scrape.

    The anchor is the `uuids` value of the executor's verified-job record: written on the first successful
    verification and kept by every later write, including the reset (`clear_verified_job_info` copies it),
    except on a full set change.

    A full set of other cards (`full_set_changed`: as many cards as anchored, other UUIDs) is not a fault in
    either mode: the check passes, `gpu_reanchor` makes the new set the anchor, and nothing is reset. Only cards
    of the record's model (as listed) are re-anchored; other cards of another model pass here unanchored and
    SpecChangeCheck fails them. The same
    GPU UUIDs listed by two nodes at once is judged by DuplicateExecutorCheck, not here.

    Cards of the record's model added beside every anchored one (`cards_added`) on a node with no live rental take
    the same path, so the node keeps its ID: SpecChangeCheck resets it once for the new count, the next cycle anchors
    and verifies the set.
    So do fewer cards once the provider said the missing ones were taken out (`cards_taken_out`).

    Any other difference (cards missing, or cards added under a live rental) is fatal with a verification reset and
    keeps the anchor: GPU_MISSING (DAH-3457) when only anchored cards are missing, GPU_UUID_CHANGED otherwise. The node passes again on the first cycle that shows the full set. This check runs
    before SpecChangeCheck (pipeline_factory), so every such change is filed here, and SpecChangeCheck only fires
    when the UUIDs match but the model:count string differs. Added cards another node's anchor holds fail it the same
    way in every mode, and stay unnamed (new_cards_withheld).

    Every failure is fatal only when no renter's pod is running. Under a live rental the score is zeroed
    through `gpu_fingerprint_passed` instead and the run goes on to the rented-pod checks, so a pod on a
    node whose cards changed is still checked (container state, resources, throughput, sensor).

    Both sets are compared as distinct UUIDs. A scrape that lists one anchored card twice matches the anchor
    (`duplicate_uuid: true` on the event, one warning in the log). A scrape with zero cards passes this check
    and leaves the anchor unchanged. Neither is read as a set change.
    """

    check_id = "gpu.validate.fingerprint"
    replays_after_session_drop = True
    fatal = True

    async def run(self, ctx: Context) -> CheckResult:
        verified = ctx.verified or {}
        prev_uuids = verified.get(GPU_ANCHOR_KEY) or ""
        current_uuids = ctx.state.gpu_uuids or ""

        anchor = split_uuids(prev_uuids)
        current = split_uuids(current_uuids)
        # A duplicated scrape is not a set change (split_uuids keeps one copy). It is logged and flagged on the
        # event so the rows show how often the scrape does this. A scrape with zero cards never reaches the
        # comparison. Neither one touches the stored anchor.
        listed = [u for u in current_uuids.split(",") if u]
        duplicated = len(listed) != len(current)
        if duplicated:
            logger.warning(
                "GPU UUID listed twice in the scrape of executor %s; one copy counts: %s",
                ctx.executor.uuid,
                current_uuids,
            )
        seen = {"duplicate_uuid": True} if duplicated else {}

        if (
            full_set_changed(anchor, current)
            or (
                cards_added(anchor, current)
                and not has_live_rental(ctx)
                and _same_model(ctx)
                and not await new_cards_withheld(ctx)
            )
            or await cards_taken_out(ctx, anchor, current)
        ):
            prev_spec = verified.get("spec") or ""
            current_spec = ctx.state.gpu_model_count or ""
            if prev_spec and current_spec and listed_model(prev_spec) != listed_model(current_spec):
                # other cards of another model are another machine: never anchored under this node, whatever ends
                # the run; SpecChangeCheck fails it (DAH-7001)
                event = render_message(
                    Msg.UUID_OK,
                    ctx=ctx,
                    check_id=self.check_id,
                    what={"gpu_uuids": current_uuids, "previous": prev_uuids, "reanchored": False, **seen},
                )
                return CheckResult(passed=True, event=event)
            # not a fault (owner decision, 29 Oct): anchor the new set and verify it now, rented or idle
            logger.info("GPU set of executor %s changed; re-anchored: %s", ctx.executor.uuid, current_uuids)
            # other cards: the last probe proved the old ones, so the node is listed again on a probe of these
            await revoke_rental_probe_pass(ctx, "GPU set changed")
            event = render_message(
                Msg.UUID_OK,
                ctx=ctx,
                check_id=self.check_id,
                what={"gpu_uuids": current_uuids, "previous": prev_uuids, "reanchored": True, **seen},
            )
            updates = {"gpu_reanchor": True}
            # DAH-7595: set when no card of the anchored set is left (the node moved); a partial change may still be the
            # same machine
            if set(anchor).isdisjoint(current):
                updates["gpu_set_moved"] = {"previous": anchor, "current": current}
            return CheckResult(passed=True, event=event, updates=updates)

        if anchor and current and anchor != current:
            missing = sorted(set(anchor) - set(current))
            unexpected = sorted(set(current) - set(anchor))
            decision = DECISION_GPU_MISSING if not unexpected else DECISION_ANCHOR_BROKEN
            withheld = {}
            if unexpected and (fault := await new_cards_withheld(ctx)):
                # the backend moves a rented pod onto the cards this event names: never onto ones the identity check
                # would refuse or could not judge (judged afresh every cycle)
                logger.warning("%s: new GPUs not named, pod not moved onto them", fault, extra=ctx.default_extra)
                listed = [u for u in listed if u not in unexpected]
                withheld = {"faults": [fault]}
                unexpected = []
            what = {
                "previous": prev_uuids,
                "current": ",".join(listed) if withheld else current_uuids,
                "missing": missing,
                "unexpected": unexpected,
                **withheld,
                **seen,
            }
            if decision == DECISION_GPU_MISSING:
                event = render_message(Msg.GPU_MISSING, ctx=ctx, check_id=self.check_id, what=what)
            else:
                event = render_message(
                    Msg.UUID_CHANGED, ctx=ctx, check_id=self.check_id, what={**what, "anchor_hard_would_be": decision}
                )
            return _failed(
                ctx,
                event,
                {
                    "clear_verified_job_info": True,
                    # tells a missing card (a renter's GPU reset can cause it) from a swap
                    "clear_verified_job_evidence": {"anchor_hard_would_be": decision},
                },
            )

        event = render_message(
            Msg.UUID_OK,
            ctx=ctx,
            check_id=self.check_id,
            what={"gpu_uuids": current_uuids, **seen},
        )
        return CheckResult(passed=True, event=event)
