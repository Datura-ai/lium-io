"""The liumd transport for the GPU checks, in shadow or enforce.

`VALIDATOR_LIUMD_MATMUL` and `VALIDATOR_LIUMD_VERIFYX` select the mode per step. In `shadow` the
SSH check has already decided; this run repeats the step through `liumd run` on a sampled cycle
(`LIUMD_SHADOW_EVERY_N_CYCLES`) and only logs the comparison. In `enforce` the SSH step is not
run: this check is fatal, fail-closed, and a passing answer is left in `ctx.state.local_verify`
for the consuming check.

The challenge objects are the ones the SSH checks build (`prepare_matmul_challenge`,
`_card_challenge`, `prepare_verifyx_challenge`), and the answers are judged by the functions
those checks end in (`evaluate_matmul_output`, `evaluate_verifyx_capture`). The chain is checked
first: specs, matmul and VerifyX are sealed in order, so changing one link breaks it and every
later one. The all-cards work-proof keeps its per-card outcomes, wall-clock and one retry.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from typing import Any

from datura.requests.validator_requests import DeviceChallenge, MatmulStep, VerifyXStep
from services.gpu_spec_table import matmul_probe_vram_mb
from services.liumd_chain import chain_problem, compare_metrics, json_dumps
from services.liumd_exec_client import LiumdExecClient, LiumdRefusal
from services.local_verify_client import (
    DETAIL_MAX_CHARS,
    LocalVerifyAnswer,
    LocalVerifyOutcome,
    LocalVerifyUnavailable,
    build_intent,
    executor_deadline_s,
)
from services.matrix_validation_service import (
    ALL_CARDS_FAILED_ERROR_PREFIX,
    ELAPSED_SOURCE_EXECUTOR,
    GPU_HELD_BY_ANOTHER_WORKLOAD_MARKERS,
    MATMUL_ALLCARDS_MAX_CONCURRENT_CARDS,
    MATMUL_ALLCARDS_WALL_CLOCK_SECONDS,
    UUID_MISMATCH_ERROR_PREFIX,
    MatmulChallenge,
    ValidationResult,
)
from services.verifyx_validation_service import (
    VERIFYX_COMMAND_TIMEOUT_SECONDS,
    SSHCapture,
    VerifyXChallenge,
)

from core.config import settings
from core.utils import _m, get_extra_info

from ..messages import LocalVerifyMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .capability import get_filler_only_container
from .task_time import task_seconds_left

logger = logging.getLogger(__name__)

LIUMD_VERIFY_OUTCOME_EVENT = "[liumd_verify] outcome"

# The per-card failures that are not the node's refusal: slowness, the transport, our own error.
_NOT_THE_NODES_REFUSAL = frozenset({"timeout", "timeout_after_retry", "validator_error"})

# Below these, the step is not started: shadow skips it, enforce fails closed.
_MIN_MATMUL_SECONDS = 60
_MIN_VERIFYX_SECONDS = 150


class _NothingToSend(Exception):
    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


@dataclass
class _CardsPlan:
    challenges: list[MatmulChallenge]
    model: str
    sized_vram_mb: int
    uuids: list[str]


class LiumdVerifyCheck:
    """One signed `liumd run` for the selected steps.

    `mode="enforce"` is fatal and fail-closed: any refusal, timeout, missing step, failed
    judgement or broken chain fails the node, and the SSH step is not run. `mode="shadow"` is
    log-only: the SSH step has already decided, this run only records the comparison.
    """

    def __init__(self, client_factory=None, *, mode: str = "shadow", steps=None):
        if mode not in ("shadow", "enforce"):
            raise ValueError(f"unknown liumd mode {mode!r}")
        self.mode = mode
        self.steps = tuple(steps) if steps else None
        self.check_id = f"executor.liumd_{mode}"
        self.fatal = mode == "enforce"
        self._client_factory = client_factory or self._default_client

    @staticmethod
    def _default_client(ctx: Context, timeout_s: float) -> LiumdExecClient:
        return LiumdExecClient(ctx.config.validator_keypair, timeout_s=timeout_s)

    async def run(self, ctx: Context) -> CheckResult:
        if self.mode == "shadow" and self.steps is None:
            try:
                step = await self._due(ctx)
            except Exception as exc:  # noqa: BLE001
                return self._skipped(ctx, f"cadence_error: {type(exc).__name__}: {exc}")
            if step is None:
                return self._skipped(ctx, "not a sampled cycle")
            inner = LiumdVerifyCheck(self._client_factory, mode="shadow", steps=(step,))
            return await inner.run(ctx)
        try:
            return await self._run(ctx)
        except Exception as exc:  # noqa: BLE001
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

    def _selected(self) -> tuple[bool, bool]:
        matmul = settings.VALIDATOR_LIUMD_MATMUL == self.mode
        verifyx = settings.VALIDATOR_LIUMD_VERIFYX == self.mode
        if self.steps is not None:
            matmul = matmul and "matmul" in self.steps
            verifyx = verifyx and "verifyx" in self.steps
        return matmul, verifyx

    def _cap_seconds(self, want_matmul: bool, want_verifyx: bool) -> float:
        caps = []
        if want_matmul:
            caps.append(
                float(
                    settings.LIUMD_ENFORCE_MATMUL_TIMEOUT_SECONDS
                    if self.mode == "enforce"
                    else settings.LIUMD_SHADOW_MATMUL_TIMEOUT_SECONDS
                )
            )
        if want_verifyx:
            caps.append(
                float(
                    settings.LIUMD_ENFORCE_VERIFYX_TIMEOUT_SECONDS
                    if self.mode == "enforce"
                    else settings.LIUMD_SHADOW_VERIFYX_TIMEOUT_SECONDS
                )
            )
        return sum(caps)

    async def _run(self, ctx: Context) -> CheckResult:
        want_matmul, want_verifyx = self._selected()
        if not (want_matmul or want_verifyx):
            return self._skipped(ctx, "disabled")
        specs = ctx.state.specs
        if not specs:
            return self._miss(ctx, "no_specs", "no specs to build a challenge from")
        if get_filler_only_container(ctx):
            return self._miss(ctx, "filler_only", "filler-only node")
        if ctx.config.validator_keypair is None:
            return self._miss(ctx, "no_keypair", "pipeline has no validator keypair to sign with")

        margin = 60.0 if self.mode == "shadow" else 30.0
        budget = min(
            self._cap_seconds(want_matmul, want_verifyx), float(task_seconds_left(ctx)) - margin
        )
        floor = (_MIN_MATMUL_SECONDS if want_matmul else 0) + (
            _MIN_VERIFYX_SECONDS if want_verifyx else 0
        )
        if budget < floor:
            return self._miss(ctx, "no_task_time", f"{budget:.0f}s left below the {floor}s floor")

        primary: MatmulChallenge | None = None
        cards: _CardsPlan | None = None
        verifyx_challenge: VerifyXChallenge | None = None
        matmul_step: MatmulStep | None = None
        verifyx_step = None
        fallbacks: dict[str, str] = {}

        try:
            if want_matmul:
                try:
                    matmul_step, primary, cards = self._prepare_matmul(ctx, specs)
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

            intent = build_intent(
                executor_uuid=ctx.executor.uuid,
                miner_hotkey=ctx.miner_hotkey,
                matmul=matmul_step,
                verifyx=verifyx_step,
                parallel_gpu=False,
                deadline_s=executor_deadline_s(int(budget)),
            )
            for name in ("docker", "ports", "inspector"):
                intent["steps"][name] = False

            client = self._client_factory(ctx, budget)
            try:
                answer = await client.run(ctx.ssh, intent)
            except LocalVerifyUnavailable as exc:
                return self._miss(ctx, exc.reason, exc.detail)
            if isinstance(answer, LiumdRefusal):
                return self._miss(
                    ctx,
                    f"refused_{answer.error}",
                    f"exit {answer.exit_status}: {answer.detail}",
                )

            problem = chain_problem(
                nonce=answer.nonce,
                specs=answer.raw_specs,
                raw_steps=answer.raw_steps,
                chain=answer.chain,
            )
            specs_problem = self._specs_problem(ctx, answer)
            if problem:
                if self.mode == "enforce":
                    return self._fail(ctx, problem, "the answer's chain did not verify")
                self._metric(ctx, "fallback", "chain", problem)
            if specs_problem:
                if self.mode == "enforce":
                    return self._fail(
                        ctx, specs_problem, "the answer's specs do not match this node's specs"
                    )
                self._metric(ctx, "fallback", "specs", specs_problem)

            outcome = LocalVerifyOutcome(
                round_trip_ms=answer.round_trip_ms,
                executor_elapsed_ms=answer.elapsed_ms,
                executor_version=answer.executor_version,
                fallbacks=fallbacks,
            )
            if matmul_step is not None and primary is not None:
                await self._judge_matmul(ctx, client, answer, primary, cards, outcome, budget)
            if verifyx_step is not None and verifyx_challenge is not None:
                self._judge_verifyx(ctx, answer, verifyx_challenge, outcome)

            wanted = [
                name
                for name, asked in (("matmul", want_matmul), ("verifyx", want_verifyx))
                if asked
            ]
            if self.mode == "enforce":
                for name in wanted:
                    value = getattr(outcome, name)
                    if value is None:
                        return self._fail(
                            ctx,
                            f"{name}_{outcome.fallbacks.get(name, 'missing')}",
                            "the judged step did not pass",
                        )
                    if name == "matmul" and not value.success:
                        return self._fail(ctx, "matmul_failed", value.error_message or "")
                what = {
                    "round_trip_ms": outcome.round_trip_ms,
                    "executor_elapsed_ms": outcome.executor_elapsed_ms,
                    "executor_version": outcome.executor_version,
                    "steps": {name: step.status for name, step in answer.steps.items()},
                    "consumed": wanted,
                    "fallbacks": outcome.fallbacks,
                    "deadline_hit": answer.deadline_hit,
                }
                return CheckResult(
                    passed=True,
                    event=render_message(Msg.CONSUMED, ctx=ctx, check_id=self.check_id, what=what),
                    updates={"state": replace(ctx.state, local_verify=outcome)},
                )

            comparison = self._shadow_what(ctx, answer, outcome, wanted)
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
                detail=json_dumps(comparison.get("diff") or {}),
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
                for challenge in cards.challenges:
                    challenge.close()

    @staticmethod
    def _specs_problem(ctx: Context, answer: LocalVerifyAnswer) -> str | None:
        """The GPU count and UUIDs the answer sealed against the ones this cycle already read."""
        try:
            from .machine_spec_scrape import normalize_liumd_specs

            fresh = normalize_liumd_specs(answer.raw_specs or {})
        except Exception:  # noqa: BLE001 — an unreadable answer is a failed link, not ours
            return "specs_unreadable"
        claimed = (ctx.state.specs or {}).get("gpu") or {}
        got = fresh.get("gpu") or {}
        if int(got.get("count") or 0) != int(claimed.get("count") or 0):
            return "gpu_count"
        claimed_uuids = sorted(str(d.get("uuid")) for d in (claimed.get("details") or []))
        got_uuids = sorted(str(d.get("uuid")) for d in (got.get("details") or []))
        if claimed_uuids != got_uuids:
            return "gpu_uuid"
        return None

    def _shadow_what(
        self,
        ctx: Context,
        answer: LocalVerifyAnswer,
        outcome: LocalVerifyOutcome,
        wanted: list[str],
    ) -> dict[str, Any]:
        what: dict[str, Any] = {
            "steps": wanted,
            "executor_version": outcome.executor_version,
            "round_trip_ms": outcome.round_trip_ms,
            "executor_elapsed_ms": outcome.executor_elapsed_ms,
            "deadline_hit": answer.deadline_hit,
            "match": True,
            "diff": {},
        }
        if "matmul" in wanted:
            ssh_metrics = getattr(ctx.state, "gpu_metrics", None) or {}
            liumd = outcome.matmul
            liumd_metrics = (liumd.metrics if liumd else None) or {}
            metrics_match, metrics_diff = compare_metrics(ssh_metrics, liumd_metrics)
            claimed = int((ctx.state.specs.get("gpu") or {}).get("count") or 0)
            cards = len((liumd.card_metrics if liumd else None) or {})
            what.update(
                {
                    "ssh_ok": bool(ssh_metrics),
                    "liumd_ok": bool(liumd and liumd.success),
                    "ssh_uuid": (ssh_metrics or {}).get("uuid"),
                    "liumd_uuid": (liumd.returned_uuid if liumd else None),
                    "claimed_cards": claimed,
                    "liumd_cards": cards,
                    "diff": metrics_diff,
                }
            )
            what["match"] = (
                what["match"]
                and what["ssh_ok"] == what["liumd_ok"]
                and (claimed <= 1 or cards == claimed)
                and metrics_match
            )
        if "verifyx" in wanted:
            ssh_net = ctx.state.specs.get("network") or {}
            liumd_net = ((outcome.verifyx.data if outcome.verifyx else None) or {}).get(
                "network"
            ) or {}
            pairs = {
                "download_speed": ("ema_verifyx_download_speed", 0.25),
                "upload_speed": ("ema_verifyx_upload_speed", 0.25),
                "capacity_download_speed": ("ema_verifyx_download_speed", 0.25),
            }
            diff: dict[str, Any] = {}
            for field, (ssh_field, tolerance) in pairs.items():
                one = liumd_net.get(field)
                two = ssh_net.get(ssh_field)
                if isinstance(one, (int, float)) and isinstance(two, (int, float)) and two:
                    if abs(one - two) > max(abs(one), abs(two)) * tolerance + 1.0:
                        diff[field] = [one, two]
            what.update(
                {
                    "ssh_ok": bool(ssh_net),
                    "liumd_ok": bool(
                        outcome.verifyx and (outcome.verifyx.data or {}).get("success")
                    ),
                    "diff": {**(what.get("diff") or {}), **diff},
                }
            )
            what["match"] = what["match"] and what["ssh_ok"] == what["liumd_ok"] and not diff
        return what

    def _prepare_matmul(
        self, ctx: Context, specs: dict
    ) -> tuple[MatmulStep, MatmulChallenge, _CardsPlan | None]:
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
        cards = None
        if settings.MATMUL_ALLCARDS_CHECK_ENABLED:
            try:
                cards = self._prepare_cards(ctx, specs)
            except _NothingToSend:
                primary.close()
                raise
        devices = (
            [
                DeviceChallenge(
                    index=index,
                    uuid=cards.uuids[index],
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
        return step, primary, cards

    def _prepare_cards(self, ctx: Context, specs: dict) -> _CardsPlan | None:
        gpu = specs.get("gpu") or {}
        count = gpu.get("count") or 0
        details = gpu.get("details") or []
        if count <= 1:
            return None
        if not details:
            raise _NothingToSend(
                "allcards_unbuildable", f"{count} cards claimed with no card details"
            )
        model = details[0].get("name") or ""
        sized = matmul_probe_vram_mb(model, details[0].get("capacity"))
        if not sized:
            raise _NothingToSend(
                "allcards_unbuildable", f"no work-proof size for GPU model {model!r}"
            )
        uuids = [
            (details[index].get("uuid") or "") if index < len(details) else ""
            for index in range(count)
        ]
        challenges: list[MatmulChallenge] = []
        try:
            for uuid in uuids:
                challenge = ctx.services.validation.prepare_card_challenge(
                    model, sized, uuid, ctx.default_extra
                )
                if challenge is None:
                    raise _NothingToSend(
                        "allcards_unbuildable", "cipher text generation failed (native error)"
                    )
                challenges.append(challenge)
        except Exception:
            for challenge in challenges:
                challenge.close()
            raise
        return _CardsPlan(challenges=challenges, model=model, sized_vram_mb=sized, uuids=uuids)

    async def _judge_matmul(
        self,
        ctx: Context,
        client: LiumdExecClient,
        answer: LocalVerifyAnswer,
        primary: MatmulChallenge,
        cards: _CardsPlan | None,
        outcome: LocalVerifyOutcome,
        budget: float,
    ) -> None:
        step = answer.step("matmul")
        data = step.data or {}
        cards_asked = cards is not None and bool(cards.challenges)
        if step.status != "ok" and not cards_asked:
            outcome.fallbacks["matmul"] = f"step_{step.status}"
            self._metric(ctx, "fallback", "matmul", outcome.fallbacks["matmul"], step_ms=step.ms)
            return

        card_outcomes: list[dict[str, Any]] = []
        wall_clock_s = 0.0
        if cards_asked:
            evidence = {int(card.get("card_index")): card for card in (data.get("per_card") or [])}
            card_outcomes = [
                self._card_outcome(index, evidence.get(index), challenge, ctx)
                for index, challenge in enumerate(cards.challenges)
            ]
            timing = data.get("timing") or {}
            wall_ms = timing.get("wall_clock_ms")
            wall_clock_s = float(wall_ms or 0) / 1000.0 or step.ms / 1000.0
            # Shadow never retries: a retry is a second call and doubles the sampled time.
            if self.mode == "enforce" and self._cards_need_retry(
                card_outcomes, wall_clock_s, len(cards.challenges)
            ):
                retry = await self._retry_cards(
                    ctx, client, primary, cards, budget, answer.round_trip_ms
                )
                if retry is not None:
                    card_outcomes, wall_clock_s = retry

            waves = math.ceil(len(cards.challenges) / MATMUL_ALLCARDS_MAX_CONCURRENT_CARDS)
            threshold = MATMUL_ALLCARDS_WALL_CLOCK_SECONDS * waves
            failed = [card for card in card_outcomes if not card["ok"]]
            passed = not failed and wall_clock_s <= threshold
            if failed:
                reason = f"{len(failed)}/{len(cards.challenges)} card(s) failed device work-proof"
            elif wall_clock_s > threshold:
                reason = (
                    f"aggregate wall-clock {wall_clock_s:.1f}s over {threshold}s "
                    f"(serialisation on fewer real cards than claimed)"
                )
            else:
                reason = ""
            no_answer = bool(card_outcomes) and all(
                not card["ok"] and card.get("reason") != "wrong_answer" for card in card_outcomes
            )
            wrong_answer = any(card.get("reason") == "wrong_answer" for card in card_outcomes)
            card_refused = any(
                not card["ok"]
                and card.get("reason") not in _NOT_THE_NODES_REFUSAL
                and not str(card.get("reason", "")).startswith("ssh_error")
                for card in card_outcomes
            )
            self._metric(
                ctx,
                "allcards",
                "matmul",
                "passed" if passed else "failed",
                detail=reason,
                gpu_count=len(cards.challenges),
                elapsed_seconds=round(wall_clock_s, 3),
                threshold_seconds=threshold,
                per_card=card_outcomes,
            )
            if settings.MATMUL_ALLCARDS_ENFORCEMENT_ENABLED and not passed:
                outcome.matmul = ValidationResult(
                    success=False,
                    error_message=f"{ALL_CARDS_FAILED_ERROR_PREFIX}: {reason}",
                    all_cards_no_answer=no_answer,
                    all_cards_wrong_answer=wrong_answer,
                )
                self._metric(ctx, "consumed", "matmul", "allcards_failed", detail=reason)
                return
        else:
            card_refused = False

        if cards_asked:
            primary_evidence = data.get("primary")
            if not primary_evidence:
                outcome.fallbacks["matmul"] = "primary_missing"
                self._metric(ctx, "fallback", "matmul", "primary_missing", step_ms=step.ms)
                return
            primary_status = primary_evidence.get("status")
            primary_stdout = primary_evidence.get("stdout")
            primary_stderr = primary_evidence.get("stderr_tail")
            primary_ms = primary_evidence.get("ms") or 0
        else:
            primary_status = step.status
            primary_stdout = step.stdout
            primary_stderr = step.stderr_tail
            primary_ms = step.ms
        if primary_status != "ok" or not (primary_stdout or "").strip():
            reason = f"primary_{primary_status or 'empty'}"
            outcome.fallbacks["matmul"] = reason
            self._metric(ctx, "fallback", "matmul", reason, step_ms=step.ms)
            return
        judged = ctx.services.validation.evaluate_matmul_output(
            primary,
            stdout=(primary_stdout or "").strip(),
            stderr=(primary_stderr or "").strip(),
        )
        if not judged.success:
            outcome.fallbacks["matmul"] = "local_failed"
            self._metric(
                ctx, "fallback", "matmul", "local_failed", detail=judged.error_message or ""
            )
            return
        judged.elapsed_seconds = primary_ms / 1000.0 or None
        judged.elapsed_source = ELAPSED_SOURCE_EXECUTOR
        judged.all_cards_card_refused = card_refused
        if cards_asked:
            judged.card_metrics = {
                card["card_index"]: card["metrics"] for card in card_outcomes if card.get("metrics")
            }
        outcome.matmul = judged
        self._metric(ctx, "consumed", "matmul", "ok", step_ms=primary_ms)

    @staticmethod
    def _cards_need_retry(
        card_outcomes: list[dict[str, Any]], wall_clock_s: float, count: int
    ) -> bool:
        waves = math.ceil(count / MATMUL_ALLCARDS_MAX_CONCURRENT_CARDS)
        timed_out = any(card.get("reason") == "timeout" for card in card_outcomes)
        slow = wall_clock_s > MATMUL_ALLCARDS_WALL_CLOCK_SECONDS * waves and all(
            card["ok"] for card in card_outcomes
        )
        no_wrong = all(card.get("reason") != "wrong_answer" for card in card_outcomes)
        return (timed_out or slow) and no_wrong

    async def _retry_cards(
        self,
        ctx: Context,
        client: LiumdExecClient,
        primary: MatmulChallenge,
        cards: _CardsPlan,
        budget: float,
        first_round_trip_ms: int,
    ) -> tuple[list[dict[str, Any]], float] | None:
        remaining = budget - first_round_trip_ms / 1000.0 - 10.0
        if remaining < 30.0:
            return None
        fresh: list[MatmulChallenge] = []
        try:
            for uuid in cards.uuids:
                challenge = ctx.services.validation.prepare_card_challenge(
                    cards.model, cards.sized_vram_mb, uuid, ctx.default_extra
                )
                if challenge is None:
                    return None
                fresh.append(challenge)
            step = MatmulStep(
                dim_n=primary.params.dim_n,
                dim_k=primary.params.dim_k,
                seed=primary.params.seed,
                cipher_text=primary.params.cipher_text,
                devices=[
                    DeviceChallenge(
                        index=index,
                        uuid=cards.uuids[index],
                        dim_n=challenge.params.dim_n,
                        dim_k=challenge.params.dim_k,
                        seed=challenge.params.seed,
                        cipher_text=challenge.params.cipher_text,
                    )
                    for index, challenge in enumerate(fresh)
                ],
                primary=False,
            )
            intent = build_intent(
                executor_uuid=ctx.executor.uuid,
                miner_hotkey=ctx.miner_hotkey,
                matmul=step,
                verifyx=None,
                parallel_gpu=False,
                deadline_s=executor_deadline_s(int(remaining)),
            )
            for name in ("docker", "ports", "inspector"):
                intent["steps"][name] = False
            retry_client = self._client_factory(ctx, remaining)
            try:
                answer = await retry_client.run(ctx.ssh, intent)
            except LocalVerifyUnavailable as exc:
                self._metric(ctx, "fallback", "matmul", "retry_failed", detail=exc.detail)
                return None
            if isinstance(answer, LiumdRefusal):
                self._metric(ctx, "fallback", "matmul", "retry_refused", detail=answer.detail)
                return None
            data = answer.step("matmul").data or {}
            evidence = {int(card.get("card_index")): card for card in (data.get("per_card") or [])}
            outcomes = [
                self._card_outcome(index, evidence.get(index), challenge, ctx)
                for index, challenge in enumerate(fresh)
            ]
            for outcome in outcomes:
                outcome["retried"] = True
                if outcome.get("reason") == "timeout":
                    outcome["reason"] = "timeout_after_retry"
            timing = data.get("timing") or {}
            wall_ms = timing.get("wall_clock_ms")
            return outcomes, float(wall_ms or 0) / 1000.0
        except Exception as exc:  # noqa: BLE001 — keep the first run's evidence
            self._metric(
                ctx,
                "fallback",
                "matmul",
                "retry_error",
                detail=f"{type(exc).__name__}: {exc}",
            )
            return None
        finally:
            for challenge in fresh:
                challenge.close()

    @staticmethod
    def _card_outcome(
        index: int, card: dict[str, Any] | None, challenge: MatmulChallenge, ctx: Context
    ) -> dict[str, Any]:
        if card is None:
            return {"card_index": index, "ok": False, "reason": "missing"}
        status = card.get("status") or "missing"
        if status == "timeout":
            return {"card_index": index, "ok": False, "reason": "timeout"}
        if status != "ok":
            exit_status = card.get("exit_status")
            reason = f"exit_status={exit_status}" if exit_status is not None else f"step_{status}"
            return {"card_index": index, "ok": False, "reason": reason}
        stdout = (card.get("stdout") or "").strip()
        stderr = (card.get("stderr_tail") or "").strip()
        if not stdout:
            return {"card_index": index, "ok": False, "reason": "empty_output"}
        output = f"{stderr}\n{stdout}".lower()
        vram_busy = any(marker in output for marker in GPU_HELD_BY_ANOTHER_WORKLOAD_MARKERS)
        try:
            judged = ctx.services.validation.evaluate_matmul_output(
                challenge, stdout=stdout, stderr=stderr
            )
        except Exception:
            return {"card_index": index, "ok": False, "reason": "validator_error"}
        if not judged.success:
            no_answer = (judged.error_message or "").startswith(UUID_MISMATCH_ERROR_PREFIX) and (
                (judged.returned_uuid or "").strip().lower() in ("", "none", "null")
            )
            return {
                "card_index": index,
                "ok": False,
                "reason": (
                    ("vram_busy" if vram_busy else "no_answer") if no_answer else "wrong_answer"
                ),
                "error": (judged.error_message or "")[:200],
                "stderr_tail": (judged.stderr or "")[-200:],
            }
        outcome = {"card_index": index, "ok": True, "reason": ""}
        outcome["seal_ok"] = bool(judged.sealed)
        if outcome["seal_ok"] and judged.metrics:
            outcome["metrics"] = judged.metrics
        return outcome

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

    def _judge_verifyx(
        self,
        ctx: Context,
        answer: LocalVerifyAnswer,
        challenge: VerifyXChallenge,
        outcome: LocalVerifyOutcome,
    ) -> None:
        step = answer.step("verifyx")
        if step.status != "ok" or step.stdout is None:
            outcome.fallbacks["verifyx"] = f"step_{step.status}"
            self._metric(ctx, "fallback", "verifyx", outcome.fallbacks["verifyx"], step_ms=step.ms)
            return
        if step.ms > VERIFYX_COMMAND_TIMEOUT_SECONDS * 1000:
            outcome.fallbacks["verifyx"] = "step_overtime"
            self._metric(ctx, "fallback", "verifyx", "step_overtime", step_ms=step.ms)
            return
        response = ctx.services.verifyx.evaluate_verifyx_capture(
            challenge,
            SSHCapture(
                stdout=step.stdout,
                stderr=step.stderr_tail,
                exit_status=step.exit_status,
            ),
            ctx.default_extra,
        )
        if response.data and response.data.get("success"):
            outcome.verifyx = response
            self._metric(ctx, "consumed", "verifyx", "ok", step_ms=step.ms)
            return
        outcome.fallbacks["verifyx"] = "local_failed"
        self._metric(
            ctx,
            "fallback",
            "verifyx",
            "local_failed",
            detail=response.error or json_errors(response.data),
            step_ms=step.ms,
        )

    def _skipped(self, ctx: Context, why: str) -> CheckResult:
        return CheckResult(
            passed=True,
            event=render_message(Msg.SKIPPED, ctx=ctx, check_id=self.check_id, what={"why": why}),
        )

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


def json_errors(data: dict[str, Any] | None) -> str:
    if not data:
        return ""
    errors = data.get("errors") or []
    return "; ".join(str(error) for error in errors)[:DETAIL_MAX_CHARS]
