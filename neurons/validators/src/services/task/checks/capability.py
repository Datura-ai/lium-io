from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from core.config import settings
from core.utils import _m, get_extra_info
from services.const import DEFAULT_JOB_OWNER_LIUM, GPU_WEDGE_SWEEP_MEMORY_MAX_MIB, SECONDS_PER_BLOCK
from services.gpu_spec_table import normalize_gpu_model
from services.gpu_wedge import COMPUTE_APPS_QUERY_COMMAND, GPU_QUERY_COMMAND, NVIDIA_SMI_QUERY_TIMEOUT_SECONDS
from services.matrix_validation_service import ALL_CARDS_FAILED_ERROR_PREFIX, UUID_MISMATCH_ERROR_PREFIX

from ..availability import ReachSource, ReachTarget
from ..check_schedule import CheckSchedule, Measurement
from ..invalidation import CAPABILITY_RULE
from ..messages import CapabilityMessages as Msg, MessageTemplate, render_message
from ..pipeline import CheckResult, Context
from .gpu_fingerprint import split_uuids
from .gpu_model_truth import (
    FULL_CHECK_FAILED,
    NOT_MEASURED,
    WORK_PROOF_FAILED,
    GpuModelMismatch,
    full_check_failed,
    gpu_model_mismatch,
    gpu_model_mismatches,
    judged_cards,
    not_measured,
    reported_gpu_model,
    unmeasured_cards,
    work_proof_failed,
)
from .matmul_speed_log import log_matmul_speed
from .rental_probe import has_standing_failure, revoke_rental_probe_pass_for_card_refusal
from .rental_owner import uuid_listed_under_another_miner, rental_of_this_node
from .sshd_bootstrap import remove_lium_fillers
from .task_time import log_allcards_task_time

if TYPE_CHECKING:
    from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
    from services.matrix_validation_service import AllCardsProbe, ValidationResult

logger = logging.getLogger(__name__)

# DAH-6241: each node's last GPU model verdict, one entry per card below its reported model, so a
# node that runs a filler (no full matmul) is still judged by the last answer each card gave. Keyed
# by miner and executor, as the post-rental recheck marker is. A sample that found no room or timed
# out keeps an empty verdict for a day; after any other sample with no answer, the next cycle stops
# Lium's filler once and runs the full check (DAH-6332).
GPU_MODEL_VERDICT_KEY = "gpu_model_verdict:{miner_hotkey}:{executor_uuid}"
GPU_MODEL_VERDICT_TTL_SECONDS = 7 * 24 * 60 * 60
GPU_MODEL_NO_VERDICT_TTL_SECONDS = 24 * 60 * 60
GPU_MODEL_FULL_CHECK_DUE_KEY = "gpu_model_full_check_due:{miner_hotkey}:{executor_uuid}"
# A full check (with the all-cards proof) owed on a filler-only node, and on how many turns since the last
# passing full check its cards stayed busy after the filler stopped; at the limit the node fails until that check runs.
GPU_MODEL_FULL_CHECK_PENDING_KEY = "gpu_model_full_check_pending:{miner_hotkey}:{executor_uuid}"
GPU_MODEL_PRECONDITION_MISSES_KEY = "gpu_model_precondition_misses:{miner_hotkey}:{executor_uuid}"
GPU_MODEL_PRECONDITION_MISS_LIMIT = 3

# The last full all-cards work proof that passed: its expiry is the key's own TTL, so only a pass sets or extends it
# (a skip, a busy card or a lost connection never does). A node with no live pass is not offered on a deferral.
ALLCARDS_PASS_KEY = "allcards_pass:{miner_hotkey}:{executor_uuid}"
ALLCARDS_PASS_VALID_SECONDS = 24 * 60 * 60
# The job cycle of this node's last deferral: the cycle right after it is its one retry, and a deferral there fails it.
# A deferral in any later cycle is a new first one (the retry already happened, or a rental took that cycle).
ALLCARDS_DEFERRED_KEY = "allcards_deferred:{miner_hotkey}:{executor_uuid}"

# DAH-9162: on these nodes Default Job is paused once a day, so the all-cards proof runs on idle cards.
DEFAULT_JOB_PAUSE_CANARY_PERCENT = 10
DEFAULT_JOB_PAUSE_ASKED_KEY = "default_job_pause_asked:{miner_hotkey}:{executor_uuid}"
DEFAULT_JOB_PAUSE_ASKED_AT_MOST_ONCE_PER_SECONDS = 24 * 60 * 60
# The all-cards proof gave a verdict on these cards since this boot.
ALLCARDS_JUDGED_KEY = "allcards_judged:{miner_hotkey}:{executor_uuid}:{cards_and_boot}"
ALLCARDS_JUDGED_VALID_SECONDS = 24 * 60 * 60
# The SM count each card of a node gave in its last run pinned to it, and the metrics of the node's last full matmul.
CARD_SM_COUNTS_KEY = "card_sm_counts:{miner_hotkey}:{executor_uuid}"
CARD_SM_COUNTS_VALID_SECONDS = 30 * 24 * 60 * 60


@dataclass(frozen=True)
class CapabilityMeasurement(Measurement):
    gpu_metrics: dict | None


class CapabilityCheck:
    """Run the containerised GPU capability probe (nvidia-smi in Docker).

    This executes the same `validate_gpu_model_and_process_job` command used before, which
    verifies that containers can see the GPUs. Failing it previously zeroed the score, so
    keeping it prevents miners from hiding driver issues behind a good scrape.
    """

    check_id = "gpu.validate.capability"
    fatal = True
    schedule = CheckSchedule(interval=timedelta(hours=2), invalidate_rule=CAPABILITY_RULE)

    def updates_from_measurement(self, ctx: Context, measurement: CapabilityMeasurement) -> dict[str, Any]:
        if measurement.gpu_metrics is None:
            return {}
        return {"state": replace(ctx.state, gpu_metrics=measurement.gpu_metrics)}

    async def _filler_sample(
        self, ctx: Context, specs: dict, filler_container: str, seen: bool, mismatches: list[GpuModelMismatch]
    ) -> CheckResult:
        """A node held by a filler is judged by a small matmul sample beside it, not the full check."""
        what_filler: dict = {"filler_container": filler_container}
        gpu_metrics = None
        cycle = _filler_cycle_index(ctx)
        # a node with no verdict yet is sampled now, not at its turn up to a day later
        unjudged = not seen and settings.FILLER_MATMUL_SAMPLE_EVERY_N_CYCLES > 0
        # a card that failed its work-proof is sampled again every cycle, so it clears as soon as it passes
        failed_cards = [m.card_index for m in mismatches if m.kind == WORK_PROOF_FAILED]
        on_turn = _filler_matmul_sample_due(ctx, cycle)
        if failed_cards or unjudged or on_turn:
            sample, found = await _filler_matmul_sample(
                ctx,
                specs,
                cycle,
                failed_cards[0] if failed_cards else None,
                rotate_every_cycle=not (on_turn and seen),
            )
            what_filler["matmul_sample"] = sample
            card = sample.get("card_index", 0)
            if "sm_count" in sample:
                gpu_metrics = await node_gpu_metrics(ctx, specs, None, {card: sample["sm_count"]})
            if _filler_sample_failed_card(sample):
                # stored like a mismatch: the node fails every cycle until a run on this card passes
                mismatches = await judge_gpu_model(ctx, [work_proof_failed(specs, card)], {card})
            elif found is not None:
                mismatches = await judge_gpu_model(ctx, found, {card})
            elif sample.get("passed") and card in failed_cards:
                # a right answer from the failed card clears it, numbers or not
                mismatches = await judge_gpu_model(ctx, [], {card})
            elif not seen and sample.get("passed"):
                # a right answer without numbers is still a verdict
                mismatches = await judge_gpu_model(ctx, [], set())
            elif not seen and sample.get("error_kind") in ("no_memory", "timeout"):
                # a card the filler leaves no room on fails every time: retry once a day, not every cycle
                await _store_gpu_model_verdict(ctx, mismatches, GPU_MODEL_NO_VERDICT_TTL_SECONDS)
            elif not seen and sample.get("error_kind") in ("no_answer", "wrong_answer"):
                # a broken card answers the same way every time and an interrupted sample comes back
                # empty: neither is a verdict, so the full check gets one with Lium's filler stopped; a filler
                # not ours to stop keeps the once-a-day pace
                if _lium_owns_the_filler(ctx):
                    await _mark_full_check_due(ctx, card)
                else:
                    await _store_gpu_model_verdict(ctx, mismatches, GPU_MODEL_NO_VERDICT_TTL_SECONDS)
        if mismatches:
            # the node earns nothing, so Lium's filler no longer runs on it (as SshdBootstrapCheck)
            rented_data = ctx.state.rented_data
            if not settings.DRY_RUN and rented_data.get_default_job_owner(ctx.executor.uuid) == DEFAULT_JOB_OWNER_LIUM:
                what_filler["removed_fillers"] = await remove_lium_fillers(
                    ctx, rented_data.get_filler_containers(ctx.executor.uuid)
                )
            return gpu_model_mismatch_result(
                ctx, self.check_id, {**mismatches[0].as_dict(), **what_filler, "transport": "filler"}
            )
        event = render_message(
            Msg.FILLER_SKIPPED,
            ctx=ctx,
            check_id=self.check_id,
            what=what_filler,
        )
        updates = {"state": replace(ctx.state, gpu_metrics=gpu_metrics)} if gpu_metrics is not None else {}
        return CheckResult(passed=True, event=event, updates=updates)

    async def _lium_workload_result(
        self, ctx: Context, probe: dict, stopped: tuple[str, ...] = ()
    ) -> CheckResult | None:
        """A pass when the backend now lists a workload (a filler or a rental) holding the node's cards,
        so busy cards are explained rather than failed; None when it lists none."""
        lium_workload = await lium_workload_live_now(ctx, ignore=stopped)
        if lium_workload is None:
            return None
        event = render_message(
            Msg.RENTED_SKIPPED,
            ctx=ctx,
            check_id=self.check_id,
            what={"workload": lium_workload.kind, "containers": list(lium_workload.container_names), "probe": probe},
        )
        # The fresh snapshot replaces the stale one, so RentalVerificationCheck and
        # GpuFaultProbeCheck later in the cycle see the same workload this waiver saw.
        return CheckResult(
            passed=True, event=event, updates={"state": replace(ctx.state, rented_data=lium_workload.snapshot)}
        )

    async def _filler_full_check_result(
        self, ctx: Context, specs: dict, filler_container: str
    ) -> _FillerFullCheck:
        """On a filler-only node, stop Lium's filler when a full check is due. Returns this cycle's result when
        the full check does not run (a filler sample, a pending check, unread or busy cards), else result None."""
        stop = _FullCheckStop()
        seen, mismatches = await stored_gpu_model_verdict(ctx)
        pending = await _full_check_pending(ctx)
        if not seen:
            if pending and await _full_check_due_card(ctx) is None:
                stop = await _stop_filler_for_full_check(ctx)
            else:
                stop = await _stop_filler_when_full_check_due(ctx)
        elif not mismatches:
            if pending or _filler_matmul_sample_due(ctx, _filler_cycle_index(ctx)):
                stop = await _stop_filler_for_full_check(ctx)
        if not stop.fillers:
            # no stop: an owed full check, or cards still busy after the stop on enough turns since the last passing
            # full check, fails
            # the node until the all-cards proof runs; otherwise the small sample beside the filler judges it
            if not mismatches and allcards_enforced() and (
                pending or (stop.cards_free is False and await _count_precondition_miss(ctx))
            ):
                if not pending:
                    await _set_full_check_pending(ctx, True)
                what = {"filler_container": filler_container, "full_check_pending": True}
                event = render_message(Msg.VERIFY_FAILED_VRAM_UNAVAILABLE, ctx=ctx, check_id=self.check_id, what=what)
                return _FillerFullCheck(CheckResult(passed=False, event=event), stop)
            return _FillerFullCheck(await self._filler_sample(ctx, specs, filler_container, seen, mismatches), stop)
        if stop.cards_free is None:
            # the cards could not be read after the stop: no full check on cards the filler may still hold
            what = {"stopped_fillers_for_full_check": list(stop.fillers), "cards_unread": True}
            event = render_message(Msg.VERIFY_FAILED, ctx=ctx, check_id=self.check_id, what=what)
            return _FillerFullCheck(CheckResult(passed=False, event=event), stop)
        if not stop.cards_free:
            what = {"stopped_fillers_for_full_check": list(stop.fillers), "cards_busy": True}
            # a scheduled stop (no failed card) whose cards stayed busy counts a turn; at the limit the node
            # fails unless a workload the backend lists explains the busy cards
            if stop.due_card is None and (pending or await _count_precondition_miss(ctx)):
                await _set_full_check_pending(ctx, True)
                listed_fillers = tuple(ctx.state.rented_data.get_filler_containers(ctx.executor.uuid))
                waived = await self._lium_workload_result(ctx, what, listed_fillers)
                if waived is not None:
                    return _FillerFullCheck(waived, stop)
                event = render_message(Msg.VERIFY_FAILED_VRAM_UNAVAILABLE, ctx=ctx, check_id=self.check_id, what=what)
                return _FillerFullCheck(CheckResult(passed=False, event=event), stop)
            event = render_message(Msg.FULL_CHECK_INCONCLUSIVE, ctx=ctx, check_id=self.check_id, what=what)
            return _FillerFullCheck(CheckResult(passed=True, event=event), stop)
        return _FillerFullCheck(None, stop)

    async def run(self, ctx: Context) -> CheckResult:
        specs = ctx.state.specs
        if not specs:
            event = render_message(
                Msg.NO_SPECS,
                ctx=ctx,
                check_id=self.check_id,
            )
            return CheckResult(passed=False, event=event)

        filler_container = get_filler_only_container(ctx)
        stop = _FullCheckStop()
        if filler_container:
            filler_check = await self._filler_full_check_result(ctx, specs, filler_container)
            if filler_check.result is not None:
                if filler_check.result.passed:
                    await _ask_to_pause_default_job_for_all_cards_proof(ctx)
                return filler_check.result
            stop = filler_check.stop

        validation_service = ctx.services.validation

        # DAH-3011: a first, unscored verification sizes the matmul from a VRAM budget instead of
        # the whole card (same challenge/seal/UUID check). The keyword is only passed on that path
        # so the scored call is byte-for-byte today's.
        sizing = {"vram_budget_mb": settings.FIRST_PASS_MATMUL_VRAM_MB} if ctx.config.first_pass else {}

        result = None
        failure_reason = None
        # The liumd transport already ran this challenge through `liumd run` and judged it with
        # the SSH path's own functions. In enforce a failed judgement has already ended the run,
        # and a pass is consumed here; in shadow only a pass is consumed and anything else runs
        # over SSH as before.
        allcards_skip = None
        local = ctx.state.liumd_matmul
        transport = "ssh"
        if local is not None:
            result = local
            transport = "liumd"
            if getattr(local, "all_cards", None) is None:
                # liumd skips the all-cards run for the same reasons; the verdict then names the reason
                allcards_skip = await _allcards_skip_reason(ctx)
        else:
            allcards_skip = await _allcards_skip_reason(ctx)
            if allcards_skip is None and ((specs.get("gpu") or {}).get("count") or 0) > 1:
                log_allcards_task_time(ctx, "ssh")
            try:
                result = await validation_service.validate_gpu_model_and_process_job(
                    ssh_client=ctx.ssh,
                    executor_info=ctx.executor,
                    default_extra=ctx.default_extra,
                    machine_spec=specs,
                    **({"probe_all_cards": False} if allcards_skip else {}),
                    **sizing,
                )
            except Exception as exc:
                failure_reason = str(exc)
        allcards = await judge_all_cards(ctx, specs, result, allcards_skip, removed_fillers=stop.fillers)
        # a node of several cards is measured only by the proof of them all
        all_cards_proven = allcards is None or allcards.outcome == ALLCARDS_PASSED
        card_metrics = getattr(result, "card_metrics", None)
        card_sm_counts = sm_counts(card_metrics)
        card_refused = getattr(getattr(result, "all_cards", None), "card_refused", False)
        if allcards is not None and allcards.outcome != ALLCARDS_DEFERRED:
            await _redis_set(ctx, _allcards_judged_key(ctx), ALLCARDS_JUDGED_VALID_SECONDS)
        if allcards is not None and not allcards_enforced():
            # shadow: the verdict is logged, never acted on
            verdict_log = allcards.as_dict()
            if await _all_cards_run_follows_a_default_job_pause(ctx):
                # the run we emptied the cards for: what it says about each card is logged too, and only logged
                verdict_log["after_default_job_pause"] = True
                verdict_log["card_refused"] = card_refused
                verdict_log["gpu_model_mismatches"] = [
                    mismatch.as_dict() for mismatch in gpu_model_mismatches(specs, None, card_metrics)
                ]
                card_metrics, card_refused = None, False
            logger.info(_m("All-cards verdict (shadow)", extra=get_extra_info({**ctx.default_extra, **verdict_log})))
            allcards = None

        # Shadow line: the speed this run measured next to the reported model. Log only.
        log_matmul_speed(specs, result, transport=transport, default_extra=ctx.default_extra)

        if result and result.success:
            # DAH-6241: a correct answer from a card that is not the reported model earns nothing
            measured_cards = judged_cards(result.metrics, card_metrics)
            # not measured fails on card 0 of the full matmul only (prod-measured); other cards are logged
            no_numbers = sorted(unmeasured_cards(specs, result.metrics, card_metrics) - measured_cards - {0})
            mismatches = await judge_gpu_model(
                ctx,
                gpu_model_mismatches(specs, result.metrics, card_metrics),
                measured_cards,
                unmeasured_cards(specs, result.metrics),
            )
            mismatches = await _remeasure_carried_mismatch(ctx, specs, mismatches, measured_cards)
            logged = {"no_numbers_cards": no_numbers} if no_numbers else {}
            if stop.fillers:
                logged["stopped_fillers_for_full_check"] = list(stop.fillers)
                if stop.due_card is not None and stop.due_card not in measured_cards and not mismatches:
                    # the full check proved other cards (card 0 with all-cards off): the card whose sample failed
                    # is judged now, while its filler is stopped
                    due_sample: dict = {"vram_budget_mb": settings.FILLER_MATMUL_SAMPLE_VRAM_MB, "reason": "full_check_due_card"}
                    mismatches = await _judge_due_card(ctx, specs, stop.due_card, due_sample, mismatches)
                    logged["due_card_sample"] = due_sample
            if mismatches:
                return gpu_model_mismatch_result(
                    ctx,
                    self.check_id,
                    {**mismatches[0].as_dict(), "sealed": result.sealed, "transport": transport, **logged},
                )
            if not allcards_skip:
                # only a run that included the all-cards proof completes the owed full check
                await _set_full_check_pending(ctx, False)
            if card_refused:
                # unenforced, the all-cards run does not fail the node; the probe that relists it checks each card
                await revoke_rental_probe_pass_for_card_refusal(ctx, "a claimed card could not run the all-cards work-proof")
            what: dict = {"metrics": result.metrics, "transport": transport, **logged}
            if sizing:
                what["first_pass_vram_budget_mb"] = sizing["vram_budget_mb"]
            if allcards is not None:
                what["allcards"] = allcards.as_dict()
            event = render_message(
                Msg.VERIFY_OK,
                ctx=ctx,
                check_id=self.check_id,
                what=what,
            )
            # Carry FP32 TFLOPS metrics into pipeline state so ResultHandler can nest them
            # in the published specs. Only on success and only when present (fail-safe:
            # None leaves state untouched and no gpu_metrics key is ever published).
            state_changes: dict = {}
            gpu_metrics = None
            if result.metrics is not None:
                gpu_metrics = await node_gpu_metrics(ctx, specs, result.metrics, card_sm_counts)
            if gpu_metrics is not None:
                state_changes["gpu_metrics"] = gpu_metrics
            if allcards is not None and not allcards.listed:
                state_changes["allcards_not_proven"] = True
            updates: dict = {"state": replace(ctx.state, **state_changes)} if state_changes else {}
            return CheckResult(
                passed=True,
                event=event,
                updates=updates,
                measurement=(
                    CapabilityMeasurement(gpu_metrics) if all_cards_proven and not ctx.config.first_pass else None
                ),
            )

        # Build detailed failure information
        failure_details = {}
        if result is not None:
            failure_details = {
                "error": result.error_message,
                "expected_uuid": result.expected_uuid,
                "returned_uuid": result.returned_uuid,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "stderr_tail": _tail(result.stderr),
                "metrics": result.metrics,
            }
        elif failure_reason:
            failure_details = {"error": failure_reason}
        if stop.fillers:
            failure_details["stopped_fillers_for_full_check"] = list(stop.fillers)
            if _probe_gave_wrong_answer(result):
                # stored like any mismatch: until a full check passes, the node fails and Lium's filler is removed
                failed = full_check_failed(specs, 0)
                await judge_gpu_model(ctx, [failed], {0})
                return gpu_model_mismatch_result(
                    ctx, self.check_id, {**failed.as_dict(), "transport": transport, **failure_details}
                )
            if stop.due_card is not None:
                # DAH-6332
                event = render_message(Msg.FULL_CHECK_INCONCLUSIVE, ctx=ctx, check_id=self.check_id, what=failure_details)
                return CheckResult(passed=True, event=event)

        if allcards is not None and allcards.outcome == ALLCARDS_DEFERRED and not allcards_skip:
            # the all-cards run failed on cards that were not the node's to give this cycle: no verdict on them yet.
            # A skipped run proved nothing, so a failed single-card run is judged below like any other
            return _allcards_deferred_result(ctx, self.check_id, allcards, failure_details)
        if allcards is not None:
            failure_details["allcards"] = allcards.as_dict()

        if _probe_gave_no_answer(result):
            waived = await self._lium_workload_result(ctx, failure_details, stop.fillers)
            if waived is not None:
                return waived

        template = _failure_template(result)
        event = render_message(
            template,
            ctx=ctx,
            check_id=self.check_id,
            what=failure_details,
        )
        return CheckResult(passed=False, event=event)


ALLCARDS_PASSED = "passed"
ALLCARDS_FAILED = "failed"
ALLCARDS_DEFERRED = "deferred"


@dataclass(frozen=True)
class AllCardsVerdict:
    """This cycle's all-cards work-proof verdict on a multi-card node.

    `deferred`: the cards gave no verdict this cycle (`reason` says why); `listed` is whether the node may still be
    offered this cycle, which only a live last pass and no earlier deferral allow.
    """

    outcome: Literal["passed", "failed", "deferred"]
    reason: str = ""
    listed: bool = True
    snapshot: RentedExecutorsResponse | None = None

    def as_dict(self) -> dict:
        return {"outcome": self.outcome, "reason": self.reason, "listed": self.listed}


async def _allcards_skip_reason(ctx: Context) -> str | None:
    """Why the all-cards run does not start this cycle, or None when it does.

    `rented_at_snapshot`: the cycle snapshot lists a rental of this node, so its cards may still be loaded by it even
    when the rental ended mid-cycle; the cards prove themselves in the first idle cycle, before the node is offered.
    `standing_probe_failure`: the all-cards run (up to minutes on a large node) would leave the rental probe, the only
    check that clears the failure, too little cycle time to ever run. Either way the single-card run still proves
    card 0 and the node is not offered this cycle. Enforcement off, a rented snapshot skips nothing: the run only
    logs, as before DAH-6978.
    """
    rental = rental_of_this_node(ctx)
    if allcards_enforced() and rental is not None and rental.pods:
        return "rented_at_snapshot"
    if await has_standing_failure(ctx):
        return "standing_probe_failure"
    return None


async def judge_all_cards(
    ctx: Context,
    specs: dict,
    result: ValidationResult | None,
    skip_reason: str | None,
    *,
    removed_fillers: Sequence[str] = (),
) -> AllCardsVerdict | None:
    """The all-cards verdict of this cycle, or None on a single-card node or a run that failed before the proof.

    A card that gave no answer is not proven this cycle only when the backend has a Lium workload (rental, filler,
    default job) assigned to that very card now; a workload on other cards says nothing about it. A wrong answer
    is never waived, nor is a card's channel cut on a live connection, nor a run over the wall clock with every
    card answering. A lost connection to the whole node defers too. A deferral is bounded: one retry in the next idle
    cycle, and the node is offered meanwhile only on a live last pass.
    """
    gpu_count = (specs.get("gpu") or {}).get("count") or 0
    if gpu_count <= 1:
        return None
    if skip_reason:
        return AllCardsVerdict(ALLCARDS_DEFERRED, skip_reason, listed=False)
    probe = getattr(result, "all_cards", None) if result is not None else None
    if probe is None:
        # a success without the proof (the local transport) proves card 0 only
        return AllCardsVerdict(ALLCARDS_DEFERRED, "not_run", listed=False) if result is not None and result.success else None
    if probe.passed:
        await record_all_cards_pass(ctx)
        return AllCardsVerdict(ALLCARDS_PASSED)
    unanswered = probe.unanswered_cards
    if probe.wrong_answer or not unanswered:
        return await _all_cards_failed(ctx, probe.failure_reason)
    snapshot = None
    if probe.connection_lost:
        reason = "connection_lost"
    else:
        # removed_fillers: the fillers this cycle stopped for the full check; the backend can still list them, but they
        # hold no card (as in the post-rental recheck)
        on_workload, snapshot = await unanswered_cards_on_lium_workload(
            ctx, specs, probe, removed_fillers=removed_fillers
        )
        if not on_workload:
            return await _all_cards_failed(ctx, probe.failure_reason)
        reason = "lium_workload"
    cycle = _filler_cycle_index(ctx)
    deferred = await _deferred_cycle(ctx)
    if deferred == cycle - 1:
        return await _all_cards_failed(ctx, f"{probe.failure_reason}; deferred last time too")
    # a repeat evaluation in the deferral's own cycle gets the same deferral; the retry is still the next cycle
    if deferred != cycle:
        await _redis_set(ctx, ALLCARDS_DEFERRED_KEY, _cycle_seconds() * 2, value=str(cycle))
    listed = await _redis_flag(ctx, ALLCARDS_PASS_KEY, default=False)
    return AllCardsVerdict(ALLCARDS_DEFERRED, reason, listed=listed, snapshot=snapshot)


async def _all_cards_failed(ctx: Context, reason: str) -> AllCardsVerdict:
    """A failed proof ends the last pass: a deferral in any later cycle then keeps the node off offers until a new
    full pass, instead of listing it on the pass from before the failure (arhangel66 review 6052994856)."""
    if not settings.DRY_RUN:
        try:
            await ctx.services.redis.delete(_allcards_key(ctx, ALLCARDS_PASS_KEY))
        except Exception as exc:  # noqa: BLE001
            logger.warning(_m("All-cards pass clear failed", extra=get_extra_info({**ctx.default_extra, "error": str(exc)})))
    return AllCardsVerdict(ALLCARDS_FAILED, reason)


async def record_all_cards_pass(ctx: Context) -> None:
    """Every card passed the full all-cards proof: a fresh pass, and any deferral is spent."""
    await _redis_set(ctx, ALLCARDS_PASS_KEY, ALLCARDS_PASS_VALID_SECONDS)
    if settings.DRY_RUN:
        return
    try:
        await ctx.services.redis.delete(_allcards_key(ctx, ALLCARDS_DEFERRED_KEY))
    except Exception as exc:  # noqa: BLE001 — the next deferral then fails a node that has passed: fail closed
        logger.warning(_m("All-cards deferral clear failed", extra=get_extra_info({**ctx.default_extra, "error": str(exc)})))


def _is_default_job_pause_canary(ctx: Context) -> bool:
    return _filler_sample_offset(ctx) % 100 < DEFAULT_JOB_PAUSE_CANARY_PERCENT


async def _ask_to_pause_default_job_for_all_cards_proof(ctx: Context) -> None:
    # a canary node of several cards that only Lium's Default Job holds, with no all-cards verdict today
    if settings.DRY_RUN or allcards_enforced() or not _lium_owns_the_filler(ctx):
        return
    gpu_count = (ctx.state.specs.get("gpu") or {}).get("count") or 0
    if gpu_count <= 1 or not _is_default_job_pause_canary(ctx) or await has_standing_failure(ctx):
        return
    if await _full_check_due_card(ctx) is not None:
        return  # the next pass stops the filler itself and judges that card
    if await _redis_flag(ctx, _allcards_judged_key(ctx), default=True):
        return
    try:
        first_ask_today = await ctx.services.redis.set(
            _allcards_key(ctx, DEFAULT_JOB_PAUSE_ASKED_KEY),
            str(int(time.time())),
            ex=DEFAULT_JOB_PAUSE_ASKED_AT_MOST_ONCE_PER_SECONDS,
            nx=True,
        )
    except Exception as exc:
        logger.warning(_m("Default Job pause mark failed", extra=get_extra_info({**ctx.default_extra, "error": str(exc)})))
        return
    if not first_ask_today:
        return
    answer = await ctx.services.backend.pause_default_job(
        miner_hotkey=ctx.miner_hotkey, executor_uuid=ctx.executor.uuid
    )
    paused = answer.paused if answer is not None else None
    logger.info(_m("Default Job pause asked", extra=get_extra_info({**ctx.default_extra, "paused": paused})))


async def _all_cards_run_follows_a_default_job_pause(ctx: Context) -> bool:
    # a canary asked within the last two cycles; Default Job is back on the node after that
    if not _is_default_job_pause_canary(ctx):
        return False
    try:
        asked_at = await ctx.services.redis.get(_allcards_key(ctx, DEFAULT_JOB_PAUSE_ASKED_KEY))
        return asked_at is not None and time.time() - int(asked_at) <= _cycle_seconds() * 2
    except Exception as exc:  # unknown: treat the run as one that follows a pause
        logger.warning(_m("Default Job pause read failed", extra=get_extra_info({**ctx.default_extra, "error": str(exc)})))
        return True


def _allcards_judged_key(ctx: Context) -> str:
    cards_and_boot = [*split_uuids(ctx.state.gpu_uuids or ""), str(ctx.state.specs.get("boot_id"))]
    return ALLCARDS_JUDGED_KEY.format(
        miner_hotkey=ctx.miner_hotkey,
        executor_uuid=ctx.executor.uuid,
        cards_and_boot=zlib.crc32(",".join(cards_and_boot).encode()),
    )


def _allcards_key(ctx: Context, template: str) -> str:
    return template.format(miner_hotkey=ctx.miner_hotkey, executor_uuid=ctx.executor.uuid)


async def _redis_flag(ctx: Context, template: str, *, default: bool) -> bool:
    try:
        return await ctx.services.redis.get(_allcards_key(ctx, template)) is not None
    except Exception as exc:  # noqa: BLE001
        logger.warning(_m("All-cards state read failed", extra=get_extra_info({**ctx.default_extra, "error": str(exc)})))
        return default


async def _deferred_cycle(ctx: Context) -> int | None:
    """The job cycle of this node's last deferral; None when there is none or it cannot be read (a read error
    then defers as a first deferral, and the pass expiry still bounds the listing)."""
    try:
        raw = await ctx.services.redis.get(_allcards_key(ctx, ALLCARDS_DEFERRED_KEY))
        return int(raw) if raw is not None else None
    except Exception as exc:  # noqa: BLE001
        logger.warning(_m("All-cards state read failed", extra=get_extra_info({**ctx.default_extra, "error": str(exc)})))
        return None


def _cycle_seconds() -> int:
    return settings.BLOCKS_FOR_JOB * SECONDS_PER_BLOCK


async def _redis_set(ctx: Context, template: str, ttl_seconds: int, *, value: str | None = None) -> None:
    if settings.DRY_RUN:
        return
    try:
        await ctx.services.redis.set(
            _allcards_key(ctx, template), value if value is not None else datetime.now().isoformat(), ex=ttl_seconds
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(_m("All-cards state write failed", extra=get_extra_info({**ctx.default_extra, "error": str(exc)})))


def sm_counts(card_metrics: dict[int, dict] | None) -> dict[int, int]:
    return {card: int(card_metrics[card]["sm_count"]) for card in judged_cards(None, card_metrics)}


async def node_gpu_metrics(
    ctx: Context, specs: dict, metrics: dict | None, card_sm_counts: dict[int, int]
) -> dict | None:
    """The metrics to publish for the node: those of its last full matmul (`metrics`, or the stored ones when this cycle
    ran none), with the lowest SM count of its cards. Cards of one name can differ, the full matmul reads one of them, and
    the runs pinned to a card (`card_sm_counts`) are rare, so each card's last count is kept. None publishes nothing, and
    the backend keeps what it has: a failed read must not raise the count."""
    uuids = [card.get("uuid") for card in (specs.get("gpu") or {}).get("details") or []]
    if len(uuids) < 2:
        return metrics
    try:
        raw = await ctx.services.redis.get(_allcards_key(ctx, CARD_SM_COUNTS_KEY))
        stored = json.loads(raw) if raw else {}
    except Exception as exc:  # noqa: BLE001
        logger.warning(_m("Card SM counts read failed", extra=get_extra_info({**ctx.default_extra, "error": str(exc)})))
        return None
    counts = {uuid: count for uuid, count in stored.get("counts", {}).items() if uuid in uuids}
    counts.update({uuids[card]: count for card, count in card_sm_counts.items() if card < len(uuids)})
    if metrics is None and stored.get("uuids") == uuids:
        metrics = stored.get("metrics")
    await _redis_set(
        ctx,
        CARD_SM_COUNTS_KEY,
        CARD_SM_COUNTS_VALID_SECONDS,
        value=json.dumps({"uuids": uuids, "counts": counts, "metrics": metrics}),
    )
    if metrics is None or not counts:
        return metrics
    return {**metrics, "sm_count": min([*sm_counts({0: metrics}).values(), *counts.values()])}


async def unanswered_cards_on_lium_workload(
    ctx: Context, specs: dict, probe: AllCardsProbe, *, removed_fillers: Sequence[str] = ()
) -> tuple[bool, RentedExecutorsResponse | None]:
    """Whether every card that gave no answer has a Lium workload assigned to it by the backend now (that card was
    not the node's to give this cycle), and the fresh snapshot read. Shared by CapabilityCheck and the post-rental
    recheck, so both judge the same run the same way. `removed_fillers`: the filler containers the caller removed
    before the run; the backend can still list them, but they hold no card."""
    if probe.channel_cut_on_live_connection:
        return False, None
    assigned, snapshot = await _lium_workload_gpu_uuids(ctx, removed_fillers=removed_fillers)
    details = (specs.get("gpu") or {}).get("details") or []
    card_uuids = [
        ((details[i].get("uuid") or "") if i < len(details) else "").strip().lower() for i in probe.unanswered_cards
    ]
    return bool(card_uuids) and all(uuid and uuid in assigned for uuid in card_uuids), snapshot


async def _lium_workload_gpu_uuids(
    ctx: Context, *, removed_fillers: Sequence[str] = ()
) -> tuple[set[str], RentedExecutorsResponse | None]:
    """The GPU UUIDs the backend has a Lium workload assigned to on this node right now (lower case), and the fresh
    snapshot they came from. Only the backend's assignment counts, never the node's word; no answer is no card.
    Fillers count by container name, as in `lium_workload_live_now`: one listed under a name the caller did not
    remove (started since) holds cards."""
    try:
        fresh = await ctx.services.backend.get_rented_executors_now()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Rented-executors re-read failed; the all-cards verdict stands: %s", exc)
        return set(), None
    if fresh is None:
        return set(), None
    uuids: list[str] = []
    other_fillers = [name for name in fresh.get_filler_containers(ctx.executor.uuid) if name not in removed_fillers]
    if (other_fillers or not removed_fillers) and not uuid_listed_under_another_miner(ctx, fresh):
        uuids += fresh.get_filler_gpu_uuids(ctx.executor.uuid)
    rental = rental_of_this_node(ctx, rented_data=fresh)
    for pod in rental.pods if rental else []:
        uuids += pod.gpu_uuids or []
    return {u.strip().lower() for u in uuids if u}, fresh


def _allcards_deferred_result(
    ctx: Context, check_id: str, allcards: AllCardsVerdict, failure_details: dict
) -> CheckResult:
    template = Msg.RENTED_SKIPPED if allcards.reason == "lium_workload" else Msg.ALLCARDS_DEFERRED
    event = render_message(
        template,
        ctx=ctx,
        check_id=check_id,
        what={"allcards": allcards.as_dict(), "probe": failure_details},
        impact=None if allcards.listed else Msg.ALLCARDS_DEFERRED_WITHOUT_PASS_IMPACT,
    )
    state_changes: dict = {"allcards_not_proven": not allcards.listed}
    if allcards.snapshot is not None:
        # later checks in the cycle see the workload this verdict saw
        state_changes["rented_data"] = allcards.snapshot
    return CheckResult(passed=True, event=event, updates={"state": replace(ctx.state, **state_changes)})


# What the probe answers when it never reached the UUID step: the wrapper prints "UUID:  None"
# after a failed cudaMalloc, and the service reports that as a mismatch against 'None'.
_NO_UUID = frozenset({"", "none", "null"})


def _probe_gave_no_answer(result: ValidationResult | None) -> bool:
    """True when the probe timed out or came back without any UUID.

    A returned UUID that does not match is the anti-spoof case and is never waived: the expected
    UUID is a per-call nonce, so a genuine executor never answers a wrong one. An exception on
    the validator's side (result None) is not the card's doing either.
    """
    if result is None:
        return False
    if result.timed_out:
        return True
    if not (result.error_message or "").startswith(UUID_MISMATCH_ERROR_PREFIX):
        return False
    return (result.returned_uuid or "").strip().lower() in _NO_UUID


def _probe_gave_wrong_answer(result: ValidationResult | None) -> bool:
    """True when a card answered and the answer was wrong. No answer, a timeout, no free memory or an
    error on the validator's side (SSH, our cipher, our exception) is not."""
    if result is None or result.validator_error or result.timed_out:
        return False
    if (result.error_message or "").startswith(ALL_CARDS_FAILED_ERROR_PREFIX):
        return result.all_cards is not None and result.all_cards.wrong_answer
    return not _probe_gave_no_answer(result)


@dataclass(frozen=True)
class _LiumWorkload:
    """A workload the backend says holds this node's cards right now: which kind (`filler` or
    `pod`), the container names it listed, sorted, and the snapshot it came from."""

    kind: Literal["filler", "pod"]
    container_names: tuple[str, ...]
    snapshot: RentedExecutorsResponse


async def lium_workload_live_now(ctx: Context, ignore: tuple[str, ...] = ()) -> _LiumWorkload | None:
    """Ask the backend whether a workload it started holds this node's cards right now.

    `rented_data` is read once, at cycle start. A filler the backend starts right after a rental
    closes, or a pod created during the cycle, is absent from that snapshot, so the probe runs
    against a busy card and cannot allocate (DAH-3480: 60 of 267 `GPU_VERIFY_FAILED` "Failed to
    allocate" rows in 48 h had a filler created after the snapshot and live at probe time; 0 fell
    inside a rental the snapshot knew about). DAH-2757 closed the same race for the GPU usage
    gate. Asked only after a failed probe, never on the healthy path; one call, 30 s timeout, no
    retry, and a backend that does not answer keeps the failure (fail closed).

    What counts is the backend's list, never the node's: a filler container it runs on the node
    (a default job, Lium's or the miner's own, both already exempt from the probe when the
    snapshot knows them), or a pod it lists (BROKEN and DELETING pods are not listed). The same
    two lists are what `TenantEnforcementCheck` and the filler skip above trust at cycle start,
    so this grants at most the one cycle the snapshot missed.
    """
    try:
        fresh = await ctx.services.backend.get_rented_executors_now()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Rented-executors re-read failed; the probe verdict stands: %s", exc)
        return None
    if fresh is None:
        return None
    executor_uuid = ctx.executor.uuid
    filler_containers = [name for name in fresh.get_filler_containers(executor_uuid) if name not in ignore]
    if filler_containers and not uuid_listed_under_another_miner(ctx, fresh):
        return _LiumWorkload(
            kind="filler", container_names=tuple(sorted(filler_containers)), snapshot=fresh
        )
    rented_executor = rental_of_this_node(ctx, rented_data=fresh)
    if rented_executor and rented_executor.pods:
        return _LiumWorkload(
            kind="pod",
            container_names=tuple(sorted(pod.container_name for pod in rented_executor.pods)),
            snapshot=fresh,
        )
    return None


STDERR_TAIL_CHARS = 300

# The native verifier prints "Failed to allocate d_A: <cudaGetErrorString>" for any cudaMalloc
# failure, so the error string after the colon is what tells the cases apart. The executor then
# answers no uuid at all, which the service reports as "UUID mismatch: expected '<uuid>', got
# 'None'" — the wrong story for the provider. Each case is its own reason code (#1335 and #1352
# settled this on 11 Sep: nothing downstream enumerates the code, and GPU_VERIFY_TIMEOUT already
# works this way). Order matters: the specific CUDA errors are matched before the out-of-memory
# markers.
#
# cudaErrorSystemNotReady (802): CUDA cannot initialise although nvidia-smi works — on HGX
# H100/H200 boards the NVLink fabric is not ready (Fabric Manager / fabric partition / driver).
# ticket-0318 (DAH-3362): a 1x H200 node failed every cycle with exactly this string.
# Message forms only: the verifier formats every error with cudaGetErrorString, never the enum
# name, and the executor's wrapper writes nothing of its own to stderr.
_CUDA_NOT_READY_MARKERS = ("system not yet initialized",)
# cudaErrorNoDevice (100), or cudaErrorInsufficientDriver (35) — what the statically linked CUDA
# runtime in the native verifier reports when the toolkit mounted no libcuda into the container (or
# the host driver is older than that runtime): the probe runs inside the executor container and
# finds no usable GPU there.
_CONTAINER_GPU_ACCESS_MARKERS = (
    "no CUDA-capable device",
    "CUDA driver version is insufficient for CUDA runtime version",
)
# cudaMalloc failing for memory (DAH-3264: 49 such verdicts on 31 executors in 26 h); the message
# form only — cudaGetErrorString(cudaErrorMemoryAllocation) is "out of memory".
_VRAM_UNAVAILABLE_MARKERS = ("out of memory",)


def _tail(text: str | None, limit: int = STDERR_TAIL_CHARS) -> str:
    text = (text or "").strip()
    return text[-limit:] if len(text) > limit else text


def _failure_template(result: ValidationResult | None) -> MessageTemplate:
    """Pick the reason for a failed capability probe.

    A timeout keeps its own reason. An answer with no uuid is classified by what stderr/stdout
    says: CUDA not ready (fabric) → `VERIFY_FAILED_CUDA_NOT_READY`, no CUDA device →
    `VERIFY_FAILED_NO_CUDA_DEVICE`, out of memory → `VERIFY_FAILED_VRAM_UNAVAILABLE`.
    Each is its own reason code, as `GPU_VERIFY_TIMEOUT` is. A returned uuid that does not match
    — the anti-spoof case; the expected uuid is a per-call nonce, so a genuine executor never
    answers a wrong one — stays the generic `VERIFY_FAILED`, whatever stderr says. So does any
    failure the service reported for another reason (a sealed result that failed authentication)
    and anything unrecognised.
    """
    if result is None:
        return Msg.VERIFY_FAILED
    if result.timed_out:
        return Msg.VERIFY_TIMEOUT
    # Only the service's "UUID mismatch" failure is the probe's own answer. Its other empty-uuid
    # results (a sealed blob that failed authentication, a stdout that could not be parsed) are
    # not allocation failures, and stderr is miner-controlled: they keep the generic reason.
    if not (result.error_message or "").startswith(UUID_MISMATCH_ERROR_PREFIX):
        return Msg.VERIFY_FAILED
    returned = (result.returned_uuid or "").strip().lower()
    if returned not in _NO_UUID:
        return Msg.VERIFY_FAILED
    output = f"{result.stderr or ''}\n{result.stdout or ''}".lower()
    for markers, template in (
        (_CUDA_NOT_READY_MARKERS, Msg.VERIFY_FAILED_CUDA_NOT_READY),
        (_CONTAINER_GPU_ACCESS_MARKERS, Msg.VERIFY_FAILED_NO_CUDA_DEVICE),
        (_VRAM_UNAVAILABLE_MARKERS, Msg.VERIFY_FAILED_VRAM_UNAVAILABLE),
    ):
        if any(m.lower() in output for m in markers):
            return template
    return Msg.VERIFY_FAILED


def _filler_cycle_index(ctx: Context) -> int:
    """The job cycle (BLOCKS_FOR_JOB blocks), from the cycle's job_batch_id (its job block time) so
    every check of one cycle agrees; the wall clock when the id is unset or does not parse."""
    try:
        at = datetime.strptime(ctx.config.job_batch_id, "%Y-%m-%d %H:%M:%S").timestamp()
    except (TypeError, ValueError):
        at = time.time()
    return int(at) // _cycle_seconds()


def _filler_sample_offset(ctx: Context) -> int:
    return zlib.crc32(ctx.executor.uuid.encode())


def _filler_matmul_sample_due(ctx: Context, cycle: int) -> bool:
    """Once every FILLER_MATMUL_SAMPLE_EVERY_N_CYCLES cycles per node; never when 0. Chosen from
    the clock and the executor uuid, not a counter, so validator restarts do not reset it."""
    every = settings.FILLER_MATMUL_SAMPLE_EVERY_N_CYCLES
    if every <= 0:
        return False
    return (cycle + _filler_sample_offset(ctx)) % every == 0


async def _filler_matmul_sample(
    ctx: Context, specs: dict, cycle: int, card_index: int | None = None, *, rotate_every_cycle: bool
) -> tuple[dict, list[GpuModelMismatch] | None]:
    """A filler-only node skips the matmul for as long as the filler runs, so a card that left the
    node after the filler started is never challenged. This runs the same challenge on a small VRAM
    budget beside the filler and records the answer. A record only: the filler holds the cards, so
    a failed sample proves nothing by itself and the check result never depends on it.

    Each sample is pinned to one claimed card, the next one in rotation, so every card is sampled
    within the budget, or `card_index` when given (a card whose work-proof failed). One card per
    sample costs what an unpinned sample did; every card in one sample could run past the job timeout
    on a wedged node. An out-of-turn sample (a node with no verdict yet) moves to the next card every
    cycle, so a retry never hits the same card for the whole rotation step."""
    sample: dict = {"vram_budget_mb": settings.FILLER_MATMUL_SAMPLE_VRAM_MB}
    details = (specs.get("gpu") or {}).get("details") or []
    if details:
        every = max(settings.FILLER_MATMUL_SAMPLE_EVERY_N_CYCLES, 1)
        sample_index = (cycle + _filler_sample_offset(ctx)) // (1 if rotate_every_cycle else every)
        if card_index is None or not 0 <= card_index < len(details):
            card_index = sample_index % len(details)
        found = await _card_matmul_sample(ctx, specs, card_index, sample)
    else:
        found = await _card_matmul_sample(ctx, specs, None, sample)
    logger.warning(_m("FILLER_MATMUL_SAMPLE", extra=get_extra_info({**ctx.default_extra, **sample})))
    return sample, found


async def _card_matmul_sample(
    ctx: Context, specs: dict, card_index: int | None, sample: dict
) -> list[GpuModelMismatch] | None:
    """The sealed challenge on a small VRAM budget, pinned to the reported card at `card_index`
    (unpinned when the specs list no card). Records the run in `sample`; answers the card's GPU
    model mismatches, or None when the run gave no verdict."""
    found: list[GpuModelMismatch] | None = None
    gpu_uuid = None
    details = (specs.get("gpu") or {}).get("details") or []
    if card_index is not None:
        gpu_uuid = details[card_index].get("uuid") or ""
        sample.update(card_index=card_index, card_count=len(details), gpu_uuid=gpu_uuid)
    try:
        result = await ctx.services.validation.validate_gpu_model_and_process_job(
            ssh_client=ctx.ssh,
            executor_info=ctx.executor,
            default_extra=ctx.default_extra,
            machine_spec=specs,
            vram_budget_mb=settings.FILLER_MATMUL_SAMPLE_VRAM_MB,
            probe_all_cards=False,
            gpu_uuid=gpu_uuid,
        )
        sample.update(
            passed=bool(result.success),
            timed_out=bool(result.timed_out),
            error=result.error_message or None,
        )
        if result.success:
            # the same sealed cc and SM count as the full matmul, read off the sampled card
            card_index = sample.get("card_index", 0)
            if judged_cards(result.metrics):  # the pinned card is device 0 of its run
                mismatch = gpu_model_mismatch(specs, result.metrics, card_index)
                found = [mismatch] if mismatch else []
                sample["gpu_model_mismatch"] = mismatch.as_dict() if mismatch else None
                sample["sm_count"] = int(result.metrics["sm_count"])
            elif unmeasured_cards(specs, None, {card_index: result.metrics}):
                sample["no_numbers"] = True
        else:
            sample["error_kind"] = _sample_error_kind(result)
            sample["wrong_answer"] = _probe_gave_wrong_answer(result)
    except Exception as exc:
        sample.update(passed=False, timed_out=False, error=str(exc), error_kind="validator_error")
    return found


async def _remeasure_carried_mismatch(
    ctx: Context, specs: dict, mismatches: list[GpuModelMismatch], measured_cards: set[int]
) -> list[GpuModelMismatch]:
    """A stored mismatch on a card this run did not measure (all-cards off: the matmul ran on
    card 0 only) is measured again on that card, pinned, one card per cycle, so a card that was
    put right clears and a stored mismatch never stands unmeasured. A run with no verdict keeps
    it."""
    carried = [m.card_index for m in mismatches if m.card_index not in measured_cards]
    if not carried:
        return mismatches
    sample: dict = {"vram_budget_mb": settings.FILLER_MATMUL_SAMPLE_VRAM_MB, "reason": "carried_gpu_model_mismatch"}
    found = await _card_matmul_sample(ctx, specs, carried[0], sample)
    logger.warning(_m("GPU_MODEL_MISMATCH_REMEASURE", extra=get_extra_info({**ctx.default_extra, **sample})))
    if found is not None:
        return await judge_gpu_model(ctx, found, {carried[0]})
    answer_clears = (WORK_PROOF_FAILED, FULL_CHECK_FAILED)
    if sample.get("passed") and any(m.card_index == carried[0] and m.kind in answer_clears for m in mismatches):
        # a right answer from a card whose work-proof failed clears that failure, numbers or not (as the filler
        # path does); any other verdict on the card stands
        kept = [m for m in mismatches if m.card_index == carried[0] and m.kind not in answer_clears]
        return await judge_gpu_model(ctx, kept, {carried[0]})
    return mismatches  # no_numbers is only logged here: no prod data yet for a pinned sample



def gpu_model_mismatch_result(ctx: Context, check_id: str, what: dict) -> CheckResult:
    """DAH-6241 (Rustam, 12 Nov): a card below its reported model fails the node with score 0, clears its verified
    job info and is an availability entry, so the node is hidden and not relisted once a rental ends. With a renter's
    pod running it is not fatal: the rental runs on and is still verified."""
    rental = rental_of_this_node(ctx)
    event = render_message(
        {
            NOT_MEASURED: Msg.GPU_MODEL_NOT_MEASURED,
            WORK_PROOF_FAILED: Msg.GPU_WORK_PROOF_FAILED,
            FULL_CHECK_FAILED: Msg.GPU_WORK_PROOF_FAILED,
        }.get(what.get("kind"), Msg.GPU_MODEL_MISMATCH),
        ctx=ctx,
        check_id=check_id,
        what={**what, "reach_source": str(ReachSource.VALIDATOR), "reach_target": str(ReachTarget.GPU)},
    )
    return CheckResult(
        passed=False,
        event=event,
        updates={"gpu_model_passed": False, "clear_verified_job_info": True},
        fatal=not (rental is not None and rental.pods),
    )


def _gpu_model_verdict_key(ctx: Context) -> str:
    return GPU_MODEL_VERDICT_KEY.format(miner_hotkey=ctx.miner_hotkey, executor_uuid=ctx.executor.uuid)


def _full_check_due_key(ctx: Context) -> str:
    return GPU_MODEL_FULL_CHECK_DUE_KEY.format(miner_hotkey=ctx.miner_hotkey, executor_uuid=ctx.executor.uuid)


async def _mark_full_check_due(ctx: Context, card_index: int) -> None:
    if settings.DRY_RUN:
        return
    try:
        await ctx.services.redis.set(_full_check_due_key(ctx), str(card_index), ex=GPU_MODEL_NO_VERDICT_TTL_SECONDS)
    except Exception as exc:
        logger.warning(_m("GPU full check mark failed", extra=get_extra_info({**ctx.default_extra, "error": str(exc)})))


def _full_check_pending_key(ctx: Context) -> str:
    return GPU_MODEL_FULL_CHECK_PENDING_KEY.format(miner_hotkey=ctx.miner_hotkey, executor_uuid=ctx.executor.uuid)


async def _full_check_pending(ctx: Context) -> bool:
    try:
        return await ctx.services.redis.get(_full_check_pending_key(ctx)) is not None
    except Exception:
        return False


async def _set_full_check_pending(ctx: Context, pending: bool) -> bool:
    """Whether the mark was written (or cleared)."""
    if settings.DRY_RUN:
        return False
    try:
        if pending:
            await ctx.services.redis.set(_full_check_pending_key(ctx), "1", ex=GPU_MODEL_VERDICT_TTL_SECONDS)
        else:
            await ctx.services.redis.delete(_full_check_pending_key(ctx))
            await ctx.services.redis.delete(_precondition_misses_key(ctx))
    except Exception as exc:
        logger.warning(_m("GPU pending mark failed", extra=get_extra_info({**ctx.default_extra, "error": str(exc)})))
        return False
    return True


def _precondition_misses_key(ctx: Context) -> str:
    return GPU_MODEL_PRECONDITION_MISSES_KEY.format(miner_hotkey=ctx.miner_hotkey, executor_uuid=ctx.executor.uuid)


async def _count_precondition_miss(ctx: Context) -> bool:
    """Count one more turn whose cards stayed busy after the stop; True at the limit, so one slow
    release does not fail a node."""
    if settings.DRY_RUN:
        return False
    try:
        turns = int(await ctx.services.redis.get(_precondition_misses_key(ctx)) or 0) + 1
        await ctx.services.redis.set(_precondition_misses_key(ctx), str(turns), ex=GPU_MODEL_VERDICT_TTL_SECONDS)
    except Exception as exc:
        logger.warning(_m("GPU precondition count failed", extra=get_extra_info({**ctx.default_extra, "error": str(exc)})))
        return False
    return turns >= GPU_MODEL_PRECONDITION_MISS_LIMIT


async def _full_check_due_card(ctx: Context) -> int | None:
    """The card whose filler sample gave no answer or a wrong one, when the full check is due; else None."""
    try:
        raw = await ctx.services.redis.get(_full_check_due_key(ctx))
        return None if raw is None else int(raw)
    except Exception:
        return None


async def _judge_due_card(
    ctx: Context, specs: dict, card: int, sample: dict, mismatches: list[GpuModelMismatch]
) -> list[GpuModelMismatch]:
    """Judge the card whose filler sample failed, on idle cards after the stop (DAH-6332 review). A run with no
    verdict keeps the node on the once-a-day pace instead of the week a verdict earns; a proven wrong answer is
    stored and fails the node until a full check on the card passes, as on card 0."""
    if card >= len((specs.get("gpu") or {}).get("details") or []):
        return mismatches  # the specs no longer list that card: the full check's verdict stands
    found = await _card_matmul_sample(ctx, specs, card, sample)
    if found is not None:
        return await judge_gpu_model(ctx, found, {card})
    if sample.get("passed"):
        return await judge_gpu_model(ctx, [], {card})
    if sample.get("wrong_answer"):
        return await judge_gpu_model(ctx, [full_check_failed(specs, card)], {card})
    _, stored, measured_ok, read_ok = await _read_gpu_model_verdict(ctx)
    if read_ok:
        await _store_gpu_model_verdict(ctx, stored, GPU_MODEL_NO_VERDICT_TTL_SECONDS, measured_ok)
    return mismatches


def _lium_owns_the_filler(ctx: Context) -> bool:
    rented_data = ctx.state.rented_data
    return rented_data is not None and rented_data.get_default_job_owner(ctx.executor.uuid) == DEFAULT_JOB_OWNER_LIUM


@dataclass(frozen=True)
class _FullCheckStop:
    """Lium's fillers stopped this cycle so the full check runs on idle cards, and the card whose
    filler sample failed; empty when the filler path runs as before."""

    fillers: tuple[str, ...] = ()
    due_card: int | None = None
    cards_free: bool | None = True


class _FillerFullCheck(NamedTuple):
    """This cycle's result when the full check does not run (else None), and the filler stop."""

    result: CheckResult | None
    stop: _FullCheckStop


async def _stop_filler_for_full_check(ctx: Context) -> _FullCheckStop:
    """On a judged filler-only node's sample turn, or while a full check is owed, stop Lium's filler so the
    full check, all-cards proof included, runs on idle cards instead of one pinned card beside the filler."""
    if settings.DRY_RUN or not allcards_enforced() or not _lium_owns_the_filler(ctx):
        return _FullCheckStop()
    # a verdict store we cannot read could not keep the owed mark either: leave the filler running
    _, _, _, read_ok = await _read_gpu_model_verdict(ctx)
    if not read_ok:
        return _FullCheckStop()
    fillers = ctx.state.rented_data.get_filler_containers(ctx.executor.uuid)
    was_pending = await _full_check_pending(ctx)
    # set before anything is stopped, so a cycle that ends at any later point keeps it;
    # only a passing all-cards run clears it. Not saved: nothing is stopped, the next cycle tries again.
    if not await _set_full_check_pending(ctx, True):
        return _FullCheckStop()
    removed = tuple(await remove_lium_fillers(ctx, fillers))
    cards_free = bool(removed) and set(removed) == set(fillers) and await _cards_free(ctx)
    if cards_free is False and not was_pending:
        # busy cards go through the precondition miss count instead
        with contextlib.suppress(Exception):
            await ctx.services.redis.delete(_full_check_pending_key(ctx))
    return _FullCheckStop(removed, cards_free=cards_free)


# how long the cards get to release their memory after the filler stops
_CARDS_FREE_WAIT_SECONDS = 10
_CARDS_FREE_POLL_SECONDS = 2


async def _cards_free(ctx: Context) -> bool | None:
    """Whether every card is idle after the filler stopped. A failed or empty nvidia-smi read is retried and gives
    False at the deadline; only an exception while reading gives None."""
    deadline = time.monotonic() + _CARDS_FREE_WAIT_SECONDS
    no_process = False
    while True:
        try:
            gpus = await ctx.ssh.run(GPU_QUERY_COMMAND, timeout=NVIDIA_SMI_QUERY_TIMEOUT_SECONDS)
            rows = [line.split(",") for line in (gpus.stdout or "").splitlines() if line.strip()]
            no_process = False
            if gpus.exit_status == 0 and rows:
                if all(_card_memory_free(row) for row in rows):
                    return True
                apps = await ctx.ssh.run(COMPUTE_APPS_QUERY_COMMAND, timeout=NVIDIA_SMI_QUERY_TIMEOUT_SECONDS)
                no_process = apps.exit_status == 0 and not (apps.stdout or "").strip()
        except Exception:
            return None
        if time.monotonic() >= deadline:
            return no_process  # memory still held but no process holds it: the release is late, the cards are free
        await asyncio.sleep(_CARDS_FREE_POLL_SECONDS)


def _card_memory_free(row: list[str]) -> bool:
    return len(row) == 3 and row[2].strip().isdigit() and int(row[2]) <= GPU_WEDGE_SWEEP_MEMORY_MAX_MIB


async def _stop_filler_when_full_check_due(ctx: Context) -> _FullCheckStop:
    """DAH-6332: the cycle after a filler sample with no verdict, stop Lium's filler on the node once so
    the full GPU check runs on idle cards; the default job places a filler again afterwards. The node
    then keeps the once-a-day pace unless the full check stores a real verdict, so a node is never
    stopped every cycle. Another owner's filler is not ours to stop: its node keeps being sampled.
    """
    due_card = await _full_check_due_card(ctx)
    if due_card is None or settings.DRY_RUN or not _lium_owns_the_filler(ctx):
        return _FullCheckStop()
    rented_data = ctx.state.rented_data
    removed = await remove_lium_fillers(ctx, rented_data.get_filler_containers(ctx.executor.uuid))
    if not removed:
        return _FullCheckStop()  # the filler still holds the cards: the mark stays and the next cycle tries again
    with contextlib.suppress(Exception):
        await ctx.services.redis.delete(_full_check_due_key(ctx))
    await _store_gpu_model_verdict(ctx, [], GPU_MODEL_NO_VERDICT_TTL_SECONDS)
    return _FullCheckStop(tuple(removed), due_card)


async def _read_gpu_model_verdict(ctx: Context) -> tuple[bool, list[GpuModelMismatch], set[int], bool]:
    """(a verdict is stored, the stored mismatches, the cards with a measured pass since their last
    miss, the read worked). A mismatch stored for a model the node no longer reports on that card
    is no verdict: the node is judged again."""
    try:
        raw = await ctx.services.redis.get(_gpu_model_verdict_key(ctx))
        if raw is None:
            return False, [], set(), True
        stored = json.loads(raw)
        # a work-proof failure stored under enforcement stops failing the node the moment enforcement is off
        mismatches = [
            m
            for m in (GpuModelMismatch(**m) for m in stored.get("mismatches") or [])
            if m.kind != WORK_PROOF_FAILED or allcards_enforced()
        ]
        measured_ok = {int(i) for i in stored.get("measured_ok") or []}
    except Exception as exc:
        logger.warning(_m("GPU model verdict read failed", extra=get_extra_info({**ctx.default_extra, "error": str(exc)})))
        return True, [], set(), False
    current = [
        m
        for m in mismatches
        if normalize_gpu_model(m.reported_gpu_model)
        == normalize_gpu_model(reported_gpu_model(ctx.state.specs, m.card_index))
    ]
    return len(current) == len(mismatches), current, measured_ok, True


async def stored_gpu_model_verdict(ctx: Context) -> tuple[bool, list[GpuModelMismatch]]:
    """(a verdict is stored, the stored mismatches). A Redis error reads as a stored pass: the
    node is neither failed nor sampled out of turn for it."""
    seen, mismatches, _, _ = await _read_gpu_model_verdict(ctx)
    return seen, mismatches


async def judge_gpu_model(
    ctx: Context,
    found: list[GpuModelMismatch],
    measured_cards: set[int],
    unmeasured: set[int] = frozenset(),
) -> list[GpuModelMismatch]:
    """Store and return the node's mismatches after a run that judged `measured_cards`. A stored
    mismatch of a card this run did not judge stands: a pass on one card never clears another.
    A judged card in `unmeasured` (its run gave no numbers) passes once after a measured pass and
    is NOT_MEASURED after that. After a failed read nothing is written, so one failed GET never
    erases a stored mismatch."""
    _, stored, measured_ok, read_ok = await _read_gpu_model_verdict(ctx)
    failed = {m.card_index for m in found}
    measured_ok = (measured_ok - failed) | (measured_cards - failed)
    mismatches = [m for m in stored if m.card_index not in measured_cards] + found
    for card in sorted(unmeasured - measured_cards):
        if card in measured_ok:
            measured_ok.discard(card)  # one miss is tolerated; the next one fails
        elif all(m.card_index != card for m in mismatches):
            mismatches.append(not_measured(ctx.state.specs, card))
    if read_ok:
        await _store_gpu_model_verdict(ctx, mismatches, GPU_MODEL_VERDICT_TTL_SECONDS, measured_ok)
    return mismatches


async def refresh_gpu_model_verdict(ctx: Context) -> None:
    """Keep a standing mismatch alive while only read (a rented node): it ends with a pass, not the TTL."""
    if settings.DRY_RUN:
        return
    try:
        await ctx.services.redis.expire(_gpu_model_verdict_key(ctx), GPU_MODEL_VERDICT_TTL_SECONDS)
    except Exception as exc:
        logger.warning(_m("GPU model verdict refresh failed", extra=get_extra_info({**ctx.default_extra, "error": str(exc)})))


async def _store_gpu_model_verdict(
    ctx: Context, mismatches: list[GpuModelMismatch], ttl_seconds: int, measured_ok: set[int] = frozenset()
) -> None:
    if settings.DRY_RUN:
        return
    payload = json.dumps({"mismatches": [m.as_dict() for m in mismatches], "measured_ok": sorted(measured_ok)})
    try:
        await ctx.services.redis.set(_gpu_model_verdict_key(ctx), payload, ex=ttl_seconds)
    except Exception as exc:
        logger.warning(_m("GPU model verdict write failed", extra=get_extra_info({**ctx.default_extra, "error": str(exc)})))


def _sample_error_kind(result: ValidationResult) -> str:
    """no_memory: the probe could not allocate VRAM (the filler holds the card), not a wrong
    answer. Same classification as the scored capability failure. An SSH or cipher failure on our
    side is validator_error, so it never reads like a spoof."""
    if result.validator_error:
        return "validator_error"
    template = _failure_template(result)
    if template is Msg.VERIFY_FAILED_VRAM_UNAVAILABLE:
        return "no_memory"
    if template is Msg.VERIFY_TIMEOUT:
        return "timeout"
    if template is Msg.VERIFY_FAILED:
        return "wrong_answer"
    return "no_answer"  # no CUDA device / CUDA not ready


def _filler_sample_failed_card(sample: dict) -> bool:
    """A filler sample whose pinned card gave no answer or a wrong one, under all-cards enforcement.

    `no_memory` and `timeout` stay a record only. Rationale: DAH-6576.
    """
    return allcards_enforced() and sample.get("error_kind") in ("no_answer", "wrong_answer")


def allcards_enforced() -> bool:
    """The all-cards work proof fails nodes; off, it runs in shadow and only logs its verdict."""
    return settings.MATMUL_ALLCARDS_ENFORCEMENT_ENABLED


def get_filler_only_container(ctx: Context) -> str | None:
    rented_data = ctx.state.rented_data
    if not rented_data:
        return None

    filler_container = rented_data.get_filler_container(ctx.executor.uuid)
    rented_executor = rented_data.executors.get(ctx.executor.uuid)
    has_customer_rental = bool(rented_executor and rented_executor.pods)
    return filler_container if filler_container and not has_customer_rental else None
