"""The liumd transport for the GPU checks, in shadow or enforce.

`VALIDATOR_LIUMD_MATMUL` and `VALIDATOR_LIUMD_VERIFYX` select the mode per step. In `shadow` the
SSH check has already decided; this run repeats the step through `liumd run` on a sampled cycle
(`LIUMD_SHADOW_EVERY_N_CYCLES`) and only logs the comparison. In `enforce` the SSH step is not
run: this check is fatal, fail-closed, and a passing answer is left in `ctx.state.liumd_matmul` / `ctx.state.liumd_verifyx`
for the consuming check.

The challenge objects and the judging are the SSH checks' own: `prepare_all_cards`,
`judge_card_output`, `judge_all_cards`, `judge_primary` and `VerifyXValidationService.judge_step`.
This file only builds the intent, runs liumd, checks the chain and maps the answer. It carries no
thresholds, per-card reasons or all-cards retry.
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import Any

from datura.requests.validator_requests import DeviceChallenge, MatmulStep, VerifyXStep
from services.liumd_chain import chain_problem
from services.liumd_exec_client import LiumdExecClient, LiumdRefusal
from services.executor_api_client import (
    DETAIL_MAX_CHARS,
    EXECUTOR_DEADLINE_MARGIN_SECONDS,
    LiumdAnswer,
    LiumdUnavailable,
    StepEvidence,
    build_intent,
    executor_deadline_s,
)
from services.matrix_validation_service import (
    AllCardsPlan,
    AllCardsProbe,
    ELAPSED_SOURCE_EXECUTOR,
    MATMUL_ALLCARDS_MAX_CONCURRENT_CARDS,
    MATRIX_VERIFY_TIMEOUT_SECONDS,
    MatmulChallenge,
    ValidationResult,
)
from services.verifyx_validation_service import VerifyXChallenge, VerifyXResponse

from core.config import settings
from core.utils import _m, get_extra_info

from ..messages import LiumdVerifyMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .capability import (
    _allcards_skip_reason,
    _probe_gave_no_answer,
    allcards_enforced,
    get_filler_only_container,
)
from .rented_mid_cycle import renter_pod_created_since_cycle_start
from .task_time import log_allcards_task_time, task_seconds_left

logger = logging.getLogger(__name__)

LIUMD_VERIFY_OUTCOME_EVENT = "[liumd_verify] outcome"

# Below these, the step is not started: shadow skips it, enforce fails closed.
_MIN_MATMUL_SECONDS = 60
_MIN_VERIFYX_SECONDS = 150


class _NothingToSend(Exception):
    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


class LiumdVerifyCheck:
    """One signed `liumd run` for the selected steps.

    `mode="enforce"` is fatal and fail-closed: a primary refusal, timeout, missing step, failed
    judgement or broken chain fails the node, and the SSH step is not run. `mode="shadow"` is
    log-only: the SSH step has already decided, this run only records the comparison.
    """

    def __init__(self, client_factory=None, *, mode: str = "shadow"):
        if mode not in ("shadow", "enforce"):
            raise ValueError(f"unknown liumd mode {mode!r}")
        self.mode = mode
        self.check_id = f"executor.liumd_{mode}"
        self.fatal = mode == "enforce"
        self._client_factory = client_factory or self._default_client

    @staticmethod
    def _default_client(ctx: Context, timeout_s: float) -> LiumdExecClient:
        return LiumdExecClient(ctx.config.validator_keypair, timeout_s=timeout_s)

    async def run(self, ctx: Context) -> CheckResult:
        steps = None
        if self.mode == "shadow":
            try:
                step = await self._due(ctx)
            except Exception as exc:  # noqa: BLE001 — a cadence read drops this sample, never the node
                return self._skipped(ctx, f"cadence_error: {type(exc).__name__}: {exc}")
            if step is None:
                return self._skipped(ctx, "not a sampled cycle")
            try:
                pod = await renter_pod_created_since_cycle_start(ctx)
            except Exception as exc:  # noqa: BLE001 — an unread mark drops this sample, never the node
                return self._skipped(ctx, f"rental_check_error: {type(exc).__name__}: {exc}")
            if pod:
                return self._skipped(ctx, f"renter pod since cycle start: {pod}")
            steps = (step,)
        try:
            return await self._run(ctx, steps=steps)
        except Exception as exc:  # noqa: BLE001 — the step reports its own failure, never crashes the cycle
            if self.mode == "enforce":
                return self._fail(ctx, "internal_error", f"{type(exc).__name__}: {exc}")
            return self._fallback(ctx, "call", "internal_error", f"{type(exc).__name__}: {exc}")

    @staticmethod
    def _shadow_steps() -> list[str]:
        steps = []
        if settings.VALIDATOR_LIUMD_MATMUL == "shadow":
            steps.append("matmul")
        if settings.VALIDATOR_LIUMD_VERIFYX == "shadow":
            steps.append("verifyx")
        return steps

    async def _due(self, ctx: Context) -> str | None:
        """The step this sampled cycle runs, or None when this is not a sampled cycle."""
        steps = self._shadow_steps()
        if not steps:
            return None
        every = max(1, int(settings.LIUMD_SHADOW_EVERY_N_CYCLES))
        key = f"liumd_shadow_cycle:{ctx.executor.uuid}"
        try:
            counter = await ctx.services.redis.incr(key, ex=7 * 24 * 3600)
        except Exception:  # noqa: BLE001 — a missing cadence store skips the sample, never fails the node
            logger.info(
                _m(
                    "[liumd_shadow] cadence unavailable",
                    extra=get_extra_info({**ctx.default_extra, "executor_uuid": ctx.executor.uuid}),
                )
            )
            return None
        if counter % every != 0:
            return None
        if len(steps) == 1:
            return steps[0]
        return steps[(counter // every - 1) % len(steps)]

    def _selected(self, steps=None) -> tuple[bool, bool]:
        matmul = settings.VALIDATOR_LIUMD_MATMUL == self.mode
        verifyx = settings.VALIDATOR_LIUMD_VERIFYX == self.mode
        if steps is not None:
            matmul = matmul and "matmul" in steps
            verifyx = verifyx and "verifyx" in steps
        return matmul, verifyx

    def _cards_cap_seconds(self, cards_count: int) -> float:
        # The SSH path's per-card cap, one wave at a time, plus each worker's startup and the
        # client's margin. The executor's own matmul timeout is the same per-card cap, so a wave
        # that runs to it still reaches us.
        waves = -(-cards_count // MATMUL_ALLCARDS_MAX_CONCURRENT_CARDS)
        return float(
            waves * MATRIX_VERIFY_TIMEOUT_SECONDS
            + cards_count * 5
            + EXECUTOR_DEADLINE_MARGIN_SECONDS
        )

    def _primary_cap_seconds(self) -> float:
        return float(MATRIX_VERIFY_TIMEOUT_SECONDS + EXECUTOR_DEADLINE_MARGIN_SECONDS)

    def _verifyx_cap_seconds(self) -> float:
        if self.mode == "enforce":
            return float(settings.LIUMD_ENFORCE_VERIFYX_TIMEOUT_SECONDS)
        return float(settings.LIUMD_SHADOW_VERIFYX_TIMEOUT_SECONDS)

    def _cap_seconds(self, want_matmul: bool, want_verifyx: bool, cards_count: int = 0) -> float:
        matmul = 0.0
        if want_matmul:
            matmul = self._primary_cap_seconds()
            if cards_count:
                matmul += self._cards_cap_seconds(cards_count)
        return matmul + (self._verifyx_cap_seconds() if want_verifyx else 0.0)

    def _floor_seconds(self, want_matmul: bool, want_verifyx: bool, cards_count: int = 0) -> float:
        matmul = 0
        if want_matmul:
            matmul = _MIN_MATMUL_SECONDS * (2 if cards_count else 1)
        return matmul + (_MIN_VERIFYX_SECONDS if want_verifyx else 0)

    async def _run(self, ctx: Context, steps=None) -> CheckResult:
        want_matmul, want_verifyx = self._selected(steps)
        if not (want_matmul or want_verifyx):
            return self._skipped(ctx, "disabled")
        specs = ctx.state.specs
        if not specs:
            return self._miss(ctx, "no_specs", "no specs to build a challenge from")
        if get_filler_only_container(ctx):
            return self._skipped(ctx, "filler only")
        if ctx.config.validator_keypair is None:
            return self._miss(ctx, "no_keypair", "pipeline has no validator keypair to sign with")

        primary: MatmulChallenge | None = None
        cards: AllCardsPlan | None = None
        verifyx_challenge: VerifyXChallenge | None = None
        matmul_step: MatmulStep | None = None
        verifyx_step = None
        fallbacks: dict[str, str] = {}

        try:
            if want_matmul:
                try:
                    matmul_step, primary, cards = self._prepare_matmul(
                        ctx, specs, await _allcards_skip_reason(ctx)
                    )
                except _NothingToSend as exc:
                    fallbacks["matmul"] = exc.reason
                    self._metric(ctx, "fallback", "matmul", exc.reason, detail=exc.detail)
            if want_verifyx:
                try:
                    verifyx_step, verifyx_challenge = self._prepare_verifyx(ctx, specs)
                except _NothingToSend as exc:
                    fallbacks["verifyx"] = exc.reason
                    self._metric(ctx, "fallback", "verifyx", exc.reason, detail=exc.detail)

            if matmul_step is None and verifyx_step is None:
                return self._miss(
                    ctx,
                    next(iter(fallbacks.values()), "not_prepared"),
                    "; ".join(f"{k}={v}" for k, v in fallbacks.items()),
                )

            margin = 60.0 if self.mode == "shadow" else 30.0
            if cards is not None and cards.challenges:
                log_allcards_task_time(ctx, "liumd")
            left = float(task_seconds_left(ctx)) - margin
            rest_floor = _MIN_MATMUL_SECONDS + (_MIN_VERIFYX_SECONDS if want_verifyx else 0)
            while True:
                cards_asked = cards is not None and bool(cards.challenges)
                cards_count = len(cards.challenges) if cards_asked else 0
                budget = min(self._cap_seconds(want_matmul, want_verifyx, cards_count), left)
                floor = self._floor_seconds(want_matmul, want_verifyx, cards_count)
                short = None
                if budget < floor:
                    short = f"{budget:.0f}s left below the {floor}s floor"
                elif cards_asked:
                    cards_budget = min(self._cards_cap_seconds(cards_count), budget - rest_floor)
                if short is None:
                    break
                if not cards_asked or self._allcards_decides(ctx, "no_task_time", short):
                    return self._miss(ctx, "no_task_time", short)
                # the cards do not fit: send the primary card alone, as with an unbuildable plan
                cards.close()
                cards = None
                matmul_step = matmul_step.model_copy(update={"devices": None, "primary": True})

            split = cards_asked and matmul_step is not None
            card_answer: LiumdAnswer | None = None
            cards_elapsed_s: float | None = None
            problem = specs_problem = None
            card_problem = card_specs_problem = None
            timed_out_cards = None
            if split:
                # The all-cards verdict fails a node whose cards serialise, so its wall clock is
                # timed here: the executor's own timing is the one thing this check cannot trust.
                # Shadow sends the same two calls, so it exercises what enforce runs.
                cards_wire = matmul_step.model_copy(update={"primary": False})
                primary_wire = matmul_step.model_copy(update={"devices": None, "primary": True})
                started = time.perf_counter()
                try:
                    card_answer = await self._call(ctx, cards_budget, cards_wire, None)
                except _NothingToSend as exc:
                    # A timeout leaves every card unanswered. CapabilityCheck decides whether
                    # the current workload covers them. A timeout alone is not a lost connection.
                    if exc.reason == "timeout" and allcards_enforced():
                        timed_out_cards = ctx.services.validation.judge_all_cards(
                            cards,
                            [
                                {"card_index": index, "ok": False, "reason": "timeout"}
                                for index in range(cards_count)
                            ],
                            time.perf_counter() - started,
                        )
                    elif self._allcards_decides(ctx, exc.reason, exc.detail):
                        return self._miss(ctx, exc.reason, exc.detail)
                    cards.close()
                    cards = None
                    matmul_step = primary_wire
                    # Cancellation may have consumed the time originally reserved for the primary.
                    budget = min(
                        self._cap_seconds(want_matmul, want_verifyx),
                        task_seconds_left(ctx) - margin,
                    )
                    if budget < rest_floor:
                        return self._miss(ctx, "no_task_time", f"{budget:.1f}s left below the {rest_floor}s floor")
                else:
                    cards_elapsed_s = time.perf_counter() - started
            if card_answer is not None:
                # Parse-level nonce, executor and schema errors above are call misses.
                # A parsed answer must pass chain and specs checks even in all-cards shadow.
                if self.mode == "enforce":
                    failure = self._enforced_answer(ctx, card_answer)
                    if failure is not None:
                        return failure
                else:
                    card_problem, card_specs_problem = self._log_shadow_answer(ctx, card_answer)
                answer = await self._exchange(
                    ctx, budget - cards_budget, primary_wire, verifyx_step
                )
                if isinstance(answer, CheckResult):
                    return answer
                if self.mode == "enforce":
                    failure = self._enforced_answer(ctx, answer)
                    if failure is not None:
                        return failure
                else:
                    answer_problem, answer_specs_problem = self._log_shadow_answer(ctx, answer)
                    problem = (
                        "; ".join(x for x in (card_problem, answer_problem) if x) or None
                    )
                    specs_problem = (
                        "; ".join(
                            x for x in (card_specs_problem, answer_specs_problem) if x
                        )
                        or None
                    )
            else:
                answer = await self._exchange(ctx, budget, matmul_step, verifyx_step)
                if isinstance(answer, CheckResult):
                    return answer
                if self.mode == "enforce":
                    problem, specs_problem = self._answer_problem(ctx, answer)
                    if problem:
                        return self._fail(ctx, problem, "the answer's chain did not verify")
                    if specs_problem:
                        return self._fail(
                            ctx, specs_problem, "the answer's specs do not match this node's specs"
                        )
                else:
                    problem, specs_problem = self._log_shadow_answer(ctx, answer)

            answers = [answer] if card_answer is None else [card_answer, answer]
            matmul_result = None
            verifyx_response = None
            if matmul_step is not None and primary is not None:
                matmul_result = await self._consume_matmul(
                    ctx,
                    card_answer.step("matmul") if card_answer is not None else answer.step("matmul"),
                    answer.step("matmul"),
                    primary,
                    cards,
                    fallbacks,
                    cards_elapsed_s=cards_elapsed_s,
                    combined=card_answer is None,
                )
                # Never defer a wrong primary proof.
                if timed_out_cards is not None and matmul_result is not None and (
                    matmul_result.success or _probe_gave_no_answer(matmul_result)
                ):
                    matmul_result = ctx.services.validation.all_cards_failure(timed_out_cards)
            if verifyx_step is not None and verifyx_challenge is not None:
                verifyx_response = self._consume_verifyx(
                    ctx, answer, verifyx_challenge, fallbacks
                )

            wanted = [
                name
                for name, asked in (("matmul", want_matmul), ("verifyx", want_verifyx))
                if asked
            ]
            if self.mode == "enforce":
                values = {"matmul": matmul_result, "verifyx": verifyx_response}
                for name in wanted:
                    value = values[name]
                    if value is None:
                        return self._fail(
                            ctx,
                            f"{name}_{fallbacks.get(name, 'missing')}",
                            "the answer did not produce a judged result",
                        )
                steps_seen = {name: step.status for name, step in answer.steps.items()}
                if card_answer is not None:
                    steps_seen["matmul_cards"] = card_answer.step("matmul").status
                what = {
                    "round_trip_ms": sum(a.round_trip_ms for a in answers),
                    "executor_elapsed_ms": sum(a.elapsed_ms for a in answers),
                    "executor_version": answer.executor_version,
                    "steps": steps_seen,
                    "consumed": wanted,
                    "fallbacks": fallbacks,
                    "deadline_hit": any(a.deadline_hit for a in answers),
                }
                return CheckResult(
                    passed=True,
                    event=render_message(Msg.CONSUMED, ctx=ctx, check_id=self.check_id, what=what),
                    updates={
                        "state": replace(
                            ctx.state,
                            liumd_matmul=matmul_result,
                            liumd_verifyx=verifyx_response,
                        )
                    },
                )

            comparison = self._shadow_what(
                ctx, answers, matmul_result, verifyx_response, wanted
            )
            if problem:
                comparison["match"] = False
                comparison["chain"] = problem
            if specs_problem:
                comparison["match"] = False
                comparison["specs"] = specs_problem
            self._metric(
                ctx,
                "shadow",
                "+".join(wanted),
                "match" if comparison["match"] else "mismatch",
                **comparison,
            )
            return CheckResult(
                passed=True,
                event=render_message(Msg.SHADOW, ctx=ctx, check_id=self.check_id, what=comparison),
            )
        finally:
            if primary is not None:
                primary.close()
            if cards is not None:
                cards.close()

    async def _exchange(
        self,
        ctx: Context,
        budget: float,
        matmul: MatmulStep | None,
        verifyx: VerifyXStep | None,
    ) -> "LiumdAnswer | CheckResult":
        try:
            return await self._call(ctx, budget, matmul, verifyx)
        except _NothingToSend as exc:
            return self._miss(ctx, exc.reason, exc.detail)

    async def _call(
        self,
        ctx: Context,
        budget: float,
        matmul: MatmulStep | None,
        verifyx: VerifyXStep | None,
    ) -> LiumdAnswer:
        """One liumd run; raises _NothingToSend when no answer came back."""
        intent = build_intent(
            executor_uuid=ctx.executor.uuid,
            miner_hotkey=ctx.miner_hotkey,
            matmul=matmul,
            verifyx=verifyx,
            parallel_gpu=False,
            deadline_s=executor_deadline_s(int(budget)),
        )
        for name in ("docker", "ports", "inspector"):
            intent["steps"][name] = False
        client = self._client_factory(ctx, budget)
        try:
            answer = await client.run(ctx.ssh, intent)
        except LiumdUnavailable as exc:
            raise _NothingToSend(exc.reason, exc.detail) from exc
        if isinstance(answer, LiumdRefusal):
            raise _NothingToSend(
                f"refused_{answer.error}", f"exit {answer.exit_status}: {answer.detail}"
            )
        return answer

    def _answer_problem(self, ctx: Context, answer: LiumdAnswer) -> tuple[str | None, str | None]:
        return (
            chain_problem(
                nonce=answer.nonce,
                specs=answer.raw_specs,
                raw_steps=answer.raw_steps,
                chain=answer.chain,
            ),
            self._specs_problem(ctx, answer),
        )

    def _enforced_answer(self, ctx: Context, answer: LiumdAnswer) -> CheckResult | None:
        problem, specs_problem = self._answer_problem(ctx, answer)
        if problem:
            return self._fail(ctx, problem, "the answer's chain did not verify")
        if specs_problem:
            return self._fail(
                ctx, specs_problem, "the answer's specs do not match this node's specs"
            )
        return None

    def _log_shadow_answer(
        self, ctx: Context, answer: LiumdAnswer
    ) -> tuple[str | None, str | None]:
        problem, specs_problem = self._answer_problem(ctx, answer)
        if problem:
            self._metric(ctx, "fallback", "chain", problem)
        if specs_problem:
            self._metric(ctx, "fallback", "specs", specs_problem)
        return problem, specs_problem

    @staticmethod
    def _specs_problem(ctx: Context, answer: LiumdAnswer) -> str | None:
        """The GPU count and UUIDs the answer sealed against the ones this cycle already read."""
        try:
            from .machine_spec_scrape import normalize_liumd_specs

            fresh = normalize_liumd_specs(answer.raw_specs or {})
            claimed = (ctx.state.specs or {}).get("gpu") or {}
            got = fresh.get("gpu") or {}
            if int(got.get("count") or 0) != int(claimed.get("count") or 0):
                return "gpu_count"
            claimed_uuids = sorted(str(d.get("uuid")) for d in (claimed.get("details") or []))
            got_uuids = sorted(str(d.get("uuid")) for d in (got.get("details") or []))
            if claimed_uuids != got_uuids:
                return "gpu_uuid"
        except Exception:  # noqa: BLE001 — an unreadable answer is a failed link, not ours
            return "specs_unreadable"
        return None

    def _shadow_what(
        self,
        ctx: Context,
        answers: list[LiumdAnswer],
        matmul: ValidationResult | None,
        verifyx: VerifyXResponse | None,
        wanted: list[str],
    ) -> dict[str, Any]:
        answer = answers[-1]
        what: dict[str, Any] = {
            "steps": wanted,
            "match": True,
            "executor_version": answer.executor_version,
            "round_trip_ms": sum(item.round_trip_ms for item in answers),
            "executor_elapsed_ms": sum(item.elapsed_ms for item in answers),
            "deadline_hit": any(item.deadline_hit for item in answers),
        }
        if "matmul" in wanted:
            ssh = getattr(ctx.state, "gpu_metrics", None) or {}
            metrics = (matmul.metrics if matmul else None) or {}
            what.update(
                ssh_ok=bool(ssh),
                liumd_ok=bool(matmul and matmul.success),
                ssh_tflops=ssh.get("fp32_tflops"),
                liumd_tflops=metrics.get("fp32_tflops"),
            )
            what["match"] = what["ssh_ok"] == what["liumd_ok"]
            one, two = what["ssh_tflops"], what["liumd_tflops"]
            if all(isinstance(v, (int, float)) for v in (one, two)) and one and two:
                what["match"] = what["match"] and abs(one - two) <= max(one, two) * 0.15
        if "verifyx" in wanted:
            ssh = (ctx.state.specs or {}).get("network") or {}
            liumd = ((verifyx.data if verifyx else None) or {}).get("network") or {}
            what.update(
                ssh_ok=bool(ssh),
                liumd_ok=bool(verifyx and (verifyx.data or {}).get("success")),
                ssh_download=ssh.get("ema_verifyx_download_speed"),
                liumd_download=liumd.get("download_speed"),
            )
            what["match"] = what["match"] and what["ssh_ok"] == what["liumd_ok"]
            one, two = what["ssh_download"], what["liumd_download"]
            if all(isinstance(v, (int, float)) for v in (one, two)) and one and two:
                what["match"] = what["match"] and abs(one - two) <= max(one, two) * 0.25
        return what

    def _prepare_matmul(
        self, ctx: Context, specs: dict, allcards_skip: str | None = None
    ) -> tuple[MatmulStep, MatmulChallenge, AllCardsPlan | None]:
        sizing = (
            {"vram_budget_mb": settings.FIRST_PASS_MATMUL_VRAM_MB} if ctx.config.first_pass else {}
        )
        try:
            primary = ctx.services.validation.prepare_matmul_challenge(
                specs, ctx.default_extra, **sizing
            )
        except Exception as exc:  # a native library error is ours, not the node's
            raise _NothingToSend("prepare_failed", f"{type(exc).__name__}: {exc}") from exc
        if not primary.params.cipher_text:
            primary.close()
            raise _NothingToSend("cipher_generation_failed", "matmul cipher text is empty")
        # the SSH path's rules (checks/capability.py): a skip reason keeps the all-cards run off this
        # cycle, and an unprobeable claim fails the node only under all-cards enforcement
        cards = None
        if allcards_skip is None:
            cards = ctx.services.validation.prepare_all_cards(specs, ctx.default_extra)
        if isinstance(cards, AllCardsProbe):
            if self._allcards_decides(ctx, cards.failure_reason):
                primary.close()
                raise _NothingToSend("allcards_unbuildable", cards.failure_reason)
            cards = None
        try:
            devices = (
                [
                    DeviceChallenge(
                        index=index,
                        uuid=cards.card_uuids[index],
                        dim_n=challenge.params.dim_n,
                        dim_k=challenge.params.dim_k,
                        seed=challenge.params.seed,
                        cipher_text=challenge.params.cipher_text,
                    )
                    for index, challenge in enumerate(cards.challenges)
                ]
                if cards is not None and cards.challenges
                else None
            )
            step = MatmulStep(
                dim_n=primary.params.dim_n,
                dim_k=primary.params.dim_k,
                seed=primary.params.seed,
                cipher_text=primary.params.cipher_text,
                devices=devices,
                primary=True,
            )
        except Exception:
            primary.close()
            if cards is not None:
                cards.close()
            raise
        return step, primary, cards

    async def _consume_matmul(
        self,
        ctx: Context,
        cards_step: StepEvidence,
        primary_step: StepEvidence,
        primary: MatmulChallenge,
        cards: AllCardsPlan | None,
        fallbacks: dict[str, str],
        *,
        cards_elapsed_s: float | None = None,
        combined: bool,
    ) -> ValidationResult | None:
        data = cards_step.data or {}
        cards_asked = cards is not None and bool(cards.challenges)
        if primary_step.status != "ok" and not cards_asked:
            fallbacks["matmul"] = f"step_{primary_step.status}"
            self._metric(
                ctx, "fallback", "matmul", fallbacks["matmul"], step_ms=primary_step.ms
            )
            return None

        all_cards = None
        if cards_asked:
            evidence = {}
            per_card = data.get("per_card")
            if not isinstance(per_card, list):
                per_card = []
            for card in per_card:
                index = card.get("card_index") if isinstance(card, dict) else None
                if type(index) is not int or not 0 <= index < len(cards.challenges) or index in evidence:
                    evidence.clear()
                    break
                evidence[index] = card
            reason = "malformed_card_index" if per_card and not evidence else f"cards_{cards_step.status}"
            if not evidence and self._allcards_decides(ctx, reason, "no usable per-card evidence"):
                fallbacks["matmul"] = reason
                self._metric(
                    ctx, "fallback", "matmul", fallbacks["matmul"], step_ms=cards_step.ms
                )
                return None
            cards_asked = bool(evidence)

        if cards_asked:
            card_outcomes = []
            for index, challenge in enumerate(cards.challenges):
                card = evidence.get(index) or {}
                card_outcomes.append(
                    ctx.services.validation.judge_card_output(
                        index,
                        challenge,
                        status=card.get("status") or "missing",
                        stdout=card.get("stdout") or "",
                        stderr=card.get("stderr_tail") or "",
                        exit_status=card.get("exit_status"),
                    )
                )
            if cards_elapsed_s is not None:
                wall_clock_s = cards_elapsed_s
            else:
                timing = data.get("timing") or {}
                wall_ms = timing.get("wall_clock_ms")
                wall_clock_s = float(wall_ms or 0) / 1000.0 or cards_step.ms / 1000.0
            all_cards = ctx.services.validation.judge_all_cards(
                cards, card_outcomes, wall_clock_s
            )
            self._metric(
                ctx,
                "allcards",
                "matmul",
                "passed" if all_cards.passed else "failed",
                detail=all_cards.failure_reason,
                gpu_count=len(cards.challenges),
                elapsed_seconds=round(wall_clock_s, 3),
                per_card=card_outcomes,
            )
            failure = ctx.services.validation.all_cards_failure(all_cards)
            if failure is not None:
                self._metric(
                    ctx,
                    "consumed",
                    "matmul",
                    "allcards_failed",
                    detail=all_cards.failure_reason,
                )
                return failure

        if cards_asked:
            if combined:
                primary_evidence = data.get("primary")
            else:
                primary_evidence = {
                    "status": primary_step.status,
                    "stdout": primary_step.stdout,
                    "stderr_tail": primary_step.stderr_tail,
                    "ms": primary_step.ms,
                }
            if not primary_evidence:
                fallbacks["matmul"] = "primary_missing"
                self._metric(
                    ctx, "fallback", "matmul", "primary_missing", step_ms=primary_step.ms
                )
                return None
            primary_status = primary_evidence.get("status")
            primary_stdout = primary_evidence.get("stdout")
            primary_stderr = primary_evidence.get("stderr_tail")
            primary_ms = primary_evidence.get("ms") or 0
        else:
            primary_status = primary_step.status
            primary_stdout = primary_step.stdout
            primary_stderr = primary_step.stderr_tail
            primary_ms = primary_step.ms
        if primary_status != "ok" or not (primary_stdout or "").strip():
            reason = f"primary_{primary_status or 'empty'}"
            fallbacks["matmul"] = reason
            self._metric(ctx, "fallback", "matmul", reason, step_ms=primary_step.ms)
            return None
        judged = ctx.services.validation.judge_primary(
            primary,
            stdout=primary_stdout or "",
            stderr=primary_stderr or "",
            elapsed_seconds=primary_ms / 1000.0 or None,
            elapsed_source=ELAPSED_SOURCE_EXECUTOR,
            all_cards=all_cards,
        )
        if not judged.success:
            fallbacks["matmul"] = "local_failed"
            self._metric(
                ctx, "fallback", "matmul", "local_failed", detail=judged.error_message or ""
            )
            return judged
        self._metric(ctx, "consumed", "matmul", "ok", step_ms=primary_ms)
        return judged

    def _prepare_verifyx(self, ctx: Context, specs: dict) -> tuple[VerifyXStep, VerifyXChallenge]:
        overrides = (
            {
                "memory_max_test_gb": settings.FIRST_PASS_VERIFYX_MEMORY_MAX_TEST_GB,
                "storage_throughput_test_gb": settings.FIRST_PASS_VERIFYX_STORAGE_TEST_GB,
            }
            if ctx.config.first_pass
            else None
        )
        try:
            challenge = ctx.services.verifyx.prepare_verifyx_challenge(
                specs, ctx.default_extra, overrides
            )
        except Exception as exc:
            raise _NothingToSend("prepare_failed", f"{type(exc).__name__}: {exc}") from exc
        step = VerifyXStep(seed=challenge.seed, cipher_text=challenge.cipher_text)
        return step, challenge

    def _consume_verifyx(
        self,
        ctx: Context,
        answer: LiumdAnswer,
        challenge: VerifyXChallenge,
        fallbacks: dict[str, str],
    ) -> VerifyXResponse | None:
        step = answer.step("verifyx")
        response, reason = ctx.services.verifyx.judge_step(
            challenge,
            status=step.status,
            ms=step.ms,
            stdout=step.stdout,
            stderr_tail=step.stderr_tail,
            exit_status=step.exit_status,
            default_extra=ctx.default_extra,
            record_tally=self.mode != "shadow",
        )
        if response is not None:
            if reason:
                fallbacks["verifyx"] = reason
                self._metric(ctx, "fallback", "verifyx", reason, step_ms=step.ms)
            else:
                self._metric(ctx, "consumed", "verifyx", "ok", step_ms=step.ms)
            return response
        fallbacks["verifyx"] = reason or "local_failed"
        self._metric(ctx, "fallback", "verifyx", fallbacks["verifyx"], step_ms=step.ms)
        return None

    def _skipped(self, ctx: Context, why: str) -> CheckResult:
        return CheckResult(
            passed=True,
            event=render_message(Msg.SKIPPED, ctx=ctx, check_id=self.check_id, what={"why": why}),
        )

    @staticmethod
    def _allcards_decides(ctx: Context, reason: str, detail: str = "") -> bool:
        """The one gate on a missed all-cards run (unbuildable, no time, no answer, no evidence).

        True when all-cards enforcement is on and the miss decides the node, as before. Off, the
        verdict is logged and the caller sends or judges the primary card alone, as the SSH path
        does (capability.py drops the verdict, all_cards_failure returns None).
        """
        if allcards_enforced():
            return True
        fields = {"outcome": "failed", "reason": reason, **({"detail": detail} if detail else {})}
        logger.info(
            _m("All-cards verdict (shadow)", extra=get_extra_info({**ctx.default_extra, **fields}))
        )
        return False

    def _miss(self, ctx: Context, reason: str, detail: str = "") -> CheckResult:
        if self.mode == "enforce":
            return self._fail(ctx, reason, detail)
        return self._skipped(ctx, f"{reason}: {detail}" if detail else reason)

    def _fail(self, ctx: Context, reason: str, detail: str = "") -> CheckResult:
        self._metric(ctx, "failed", "call", reason, detail=detail)
        return CheckResult(
            passed=False,
            event=render_message(
                Msg.ENFORCE_FAILED,
                ctx=ctx,
                check_id=self.check_id,
                what={"reason": reason, "detail": detail[:DETAIL_MAX_CHARS]},
            ),
        )

    def _fallback(self, ctx: Context, step: str, reason: str, detail: str) -> CheckResult:
        detail = detail[:DETAIL_MAX_CHARS]
        self._metric(ctx, "fallback", step, reason, detail=detail)
        return CheckResult(
            passed=True,
            event=render_message(
                Msg.FALLBACK,
                ctx=ctx,
                check_id=self.check_id,
                what={"step": step, "reason": reason, "detail": detail},
            ),
        )

    def _metric(
        self, ctx: Context, outcome: str, step: str, reason: str, detail: str = "", **fields: Any
    ) -> None:
        logger.info(
            _m(
                "[liumd_shadow] outcome" if self.mode == "shadow" else LIUMD_VERIFY_OUTCOME_EVENT,
                extra=get_extra_info(
                    {
                        **ctx.default_extra,
                        "outcome": outcome,
                        "step": step,
                        "reason": reason,
                        "detail": detail[:DETAIL_MAX_CHARS],
                        "first_pass": ctx.config.first_pass,
                        **fields,
                    }
                ),
            )
        )
