from __future__ import annotations

import asyncio
import logging
import shlex
import time
from dataclasses import replace
from typing import Any

import asyncssh

from core.utils import _m, get_extra_info
from services.const import SECONDS_PER_BLOCK
from services.inspector_validation_service import InspectorValidationResponse
from services.redis_service import RENTAL_PROBE_PODS_PREFIX

from core.config import settings

from ..inspector_verdict import (
    InspectorVerdict,
    build_verdict,
    host_write_findings,
    lium_pod_uuid,
    unmatched_pod_names,
)
from ..messages import InspectorMessages as Msg
from ..messages import TenantEnforcementMessages, render_message
from ..pipeline import CheckResult, Context
from ..models import ValidationEvent
from ..runner import SSHCommandRunner
from .node_account import NodeAccountCheck
from .task_time import task_seconds_left
from protocol.vc_protocol.compute_requests import RentedPod

logger = logging.getLogger(__name__)

# Outcomes in which the sensor saw nothing of the rental: an error, a failed canary, a stopped
# collector, or one that only just started (the collector is restarted before every read, so a host
# that kills it always reads as just started).
BLIND_OUTCOMES = frozenset(
    {"ERROR", "CANARY_FAILED", "COLLECTOR_NOT_RUNNING", "COLLECTOR_RECENTLY_STARTED"}
)
BLIND_STREAK_KEY_PREFIX = "inspector:blind_streak"
BLIND_STREAK_TTL_SECONDS = 24 * 60 * 60
# backend questions per round about pod-named containers that are not rented pods
_MAX_POD_LOOKUPS = 20
# the whole ownership decision (presence reads and backend lookups) ends within this, and never eats the time the
# rented-pod checks and scoring after this check need
_OWNERSHIP_DECISION_SECONDS = 30
_LATER_CHECKS_RESERVE_SECONDS = 180
_MIN_OWNERSHIP_DECISION_SECONDS = 1
# a reconnect after a stalled read ends this long before the task is cancelled, so the run's result is kept
_RECONNECT_RESULT_MARGIN_SECONDS = 5


class InspectorRentedCheck:
    check_id = "executor.validate.inspector_rented"
    # a replay that is also blind would count this cycle in the blind streak twice
    replays_after_session_drop = False
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        rented_executor = (
            ctx.state.rented_data.executors.get(ctx.executor.uuid)
            if ctx.state.rented_data
            else None
        )
        rented_pods = rented_executor.pods if rented_executor else []
        if not rented_pods:
            event = render_message(
                Msg.SKIPPED,
                ctx=ctx,
                check_id=self.check_id,
                what={"executor_uuid": ctx.executor.uuid},
            )
            return CheckResult(passed=True, event=event)

        extra = {
            **ctx.default_extra,
            "rented": True,
            "rented_pods": [{"name": p.container_name, "pod_id": p.pod_id} for p in rented_pods],
        }

        sensor_attested = _sensor_attested(ctx)
        result = await ctx.services.inspector.validate_rented_executor(
            ctx.services.shell,
            ctx.ssh,
            ctx.executor,
            ctx.default_extra,
            sensor_attested=sensor_attested,
        )

        if result.error:
            diagnostics = result.diagnostics or {}
            event = render_message(
                result.message or Msg.VALIDATION_ERROR,
                ctx=ctx,
                check_id=self.check_id,
                what={
                    "error": result.error,
                    **diagnostics,
                },
                extra=extra,
            )
            inspector_event = _build_inspector_event(
                ctx, event, rented_pods, result, outcome="ERROR"
            )
            await _record_blind_streak(ctx, "ERROR")
            return CheckResult(
                passed=True,
                event=event,
                updates={
                    "default_extra": extra,
                    "state": replace(ctx.state, inspector_event=inspector_event),
                },
            )

        report = dict(result.report or {})
        findings = _findings(report)
        if findings is None:
            # a report whose findings are not a list of objects is a broken sensor, not a
            # provider caught in the act — it must not be recorded as a MALICIOUS finding
            event = render_message(
                Msg.VALIDATION_ERROR,
                ctx=ctx,
                check_id=self.check_id,
                what={
                    "error": "inspector report findings are not a list of objects",
                    "findings_type": type(report.get("findings")).__name__,
                    "findings_preview": repr(report.get("findings"))[:200],
                },
                extra=extra,
            )
            inspector_event = _build_inspector_event(
                ctx, event, rented_pods, result, outcome="ERROR", report=report
            )
            await _record_blind_streak(ctx, "ERROR")
            return CheckResult(
                passed=True,
                event=event,
                updates={
                    "default_extra": extra,
                    "state": replace(ctx.state, inspector_event=inspector_event),
                },
            )
        from services.docker_service import SshSessionMayStillBeTakenError

        warnings = _collector_start_warnings(report)
        rented_pod_ids = [p.pod_id for p in rented_pods]
        transport_error = None
        session: dict[str, Any] = {}
        account_events: list[ValidationEvent] = []
        names = unmatched_pod_names(findings, rented_pod_ids)
        try:
            off_platform_names = await _off_platform_names(ctx, names, rented_pods)
        except SshSessionMayStillBeTakenError as exc:
            off_platform_names = set()
            transport_error, session, account_events = await _fresh_session_after_stall(ctx, exc)
        verdict = build_verdict(
            report,
            findings,
            rented_pod_ids=rented_pod_ids,
            sensor_attested=sensor_attested,
            off_platform_names=off_platform_names,
            rented_container_ids={p.container_id: p.pod_id for p in rented_pods if p.container_id},
        )
        if verdict.provider_origin:
            # a finding seen while the canary failed or the collector was down or just started
            # does not show the sensor saw everything, so that cycle still counts as blind
            await _record_blind_streak(ctx, _sensor_outcome(report, warnings))
            finding = self._record_provider_origin(
                ctx,
                verdict=verdict,
                report=report,
                warnings=warnings,
                rented_pods=rented_pods,
                result=result,
                extra=extra,
            )
            updates = {**finding.updates, **session}
            if transport_error is None:
                return finding.model_copy(update={"updates": updates})
            event = render_message(
                TenantEnforcementMessages.EXECUTOR_TRANSPORT_UNREACHABLE,
                ctx=ctx,
                check_id=self.check_id,
                what={"executor_uuid": ctx.executor.uuid, "transport_error": transport_error},
            )
            return CheckResult(
                passed=False, fatal=True, event=event, extra_events=[finding.event, *account_events], updates=updates
            )

        clean_what: dict[str, Any] = {
            "summary": report.get("summary", {}),
            "canary_ok": report.get("canary_ok"),
            "verdict": verdict.as_payload().model_dump(),
        }
        if verdict.platform_findings:
            # every finding was one of our own execs seen from a host whose Tetragon lost the
            # sshd ancestry — recorded, not malicious (the 8 Sep false positives); the findings
            # themselves are in the inspector event's report
            clean_what["platform_findings"] = len(verdict.platform_findings)
        if _canary_failed(report):
            outcome = "CANARY_FAILED"
            event = render_message(
                Msg.CANARY_FAILED,
                ctx=ctx,
                check_id=self.check_id,
                what=clean_what,
                extra=extra,
            )
        elif _collector_not_running(report):
            outcome = "COLLECTOR_NOT_RUNNING"
            event = render_message(
                Msg.COLLECTOR_NOT_RUNNING,
                ctx=ctx,
                check_id=self.check_id,
                what={
                    **clean_what,
                    "health": report.get("health") or {},
                },
                extra=extra,
            )
        elif warnings:
            outcome = "COLLECTOR_RECENTLY_STARTED"
            event = render_message(
                Msg.COLLECTOR_RECENTLY_STARTED,
                ctx=ctx,
                check_id=self.check_id,
                what={
                    **clean_what,
                    "warnings": warnings,
                },
                extra=extra,
            )
        elif verdict.platform_findings:
            outcome = "CLEAN"
            event = render_message(
                Msg.PLATFORM_ORIGIN_ONLY,
                ctx=ctx,
                check_id=self.check_id,
                what=clean_what,
                extra=extra,
            )
        else:
            outcome = "CLEAN"
            event = render_message(
                Msg.CLEAN,
                ctx=ctx,
                check_id=self.check_id,
                what=clean_what,
                extra=extra,
            )
        inspector_event = _build_inspector_event(
            ctx, event, rented_pods, result, outcome=outcome, report=report, verdict=verdict
        )
        await _record_blind_streak(ctx, outcome)
        return CheckResult(
            passed=True,
            event=event,
            updates={
                "default_extra": extra,
                "state": replace(ctx.state, inspector_event=inspector_event),
                **session,
            },
        )

    def _record_provider_origin(
        self,
        ctx: Context,
        *,
        verdict: InspectorVerdict,
        report: dict[str, Any],
        warnings: list[dict[str, Any]],
        rented_pods: list[RentedPod],
        result: InspectorValidationResponse,
        extra: dict[str, Any],
    ) -> CheckResult:
        """A provider-origin verdict becomes the MALICIOUS event and the inspector event that
        carries its evidence. It is a record only: the check passes, nothing reaches the score
        and no renter or backend is asked to act. A host write into or read of a rented pod is
        logged only."""
        interference = host_write_findings(
            report, verdict.provider_findings, [p.pod_id for p in rented_pods]
        )
        if interference is None:
            writes, reads = [], []
            logger.info(
                _m(
                    "INSPECTOR_INTERFERENCE_UNSUPPORTED",
                    extra=get_extra_info(
                        {**ctx.default_extra, "provider_findings": len(verdict.provider_findings)}
                    ),
                )
            )
        else:
            writes, reads = interference
        if writes or reads:
            logger.warning(
                _m(
                    "INSPECTOR_HOST_WRITE" if writes else "INSPECTOR_HOST_READ",
                    extra=get_extra_info(
                        {
                            **ctx.default_extra,
                            "host_writes": len(writes),
                            "host_reads": len(reads),
                            "commands": [
                                str(f.get("command"))[:160] for f in (writes + reads)[:5]
                            ],
                        }
                    ),
                )
            )
        if verdict.affected_pod_ids:
            impact = "Provider-origin access to a rented pod recorded; score unchanged"
        else:
            impact = "Provider-origin finding on a container that is not a rented pod recorded; score unchanged"
        what: dict[str, Any] = {
            "findings": verdict.provider_findings,
            "platform_findings": len(verdict.platform_findings),
            "verdict": verdict.as_payload().model_dump(),
            "summary": report.get("summary", {}),
            "canary_ok": report.get("canary_ok"),
        }
        if warnings:
            what["warnings"] = warnings
        event = render_message(
            Msg.MALICIOUS_FINDINGS,
            ctx=ctx,
            check_id=self.check_id,
            impact=impact,
            what=what,
            extra=extra,
        )
        inspector_event = _build_inspector_event(
            ctx, event, rented_pods, result, outcome="MALICIOUS", report=report, verdict=verdict
        )
        return CheckResult(
            passed=True,
            event=event,
            updates={
                "default_extra": extra,
                "state": replace(ctx.state, inspector_event=inspector_event),
            },
        )


async def _off_platform_names(ctx: Context, names: set[str], rented_pods: list[RentedPod]) -> set[str]:
    """The pod-named containers shown never to have been a Lium pod on this executor. Both must hold: every rented
    pod here is present under its own name, and the name holds no pod id, or the id is neither a probe this
    validator recorded on the executor nor a pod the backend ever had here. Any missing, failed or unclear answer
    keeps the finding a provider finding, as without this check; past the first few names nothing more is asked.
    Bounded by the task's remaining time: a decision cut short is no answer, so the findings stay provider findings
    and the pipeline goes on only if the SSH session is free."""
    if not names:
        return set()
    seconds = min(_OWNERSHIP_DECISION_SECONDS, task_seconds_left(ctx) - _LATER_CHECKS_RESERVE_SECONDS)
    if seconds < _MIN_OWNERSHIP_DECISION_SECONDS:
        return set()
    deadline = asyncio.get_running_loop().time() + seconds
    try:
        if not await _rented_pods_present(ctx, rented_pods, deadline):
            return set()
        async with asyncio.timeout_at(deadline):
            return await _never_lium_pods(ctx, names)
    except TimeoutError:
        logger.warning(_m("INSPECTOR_OWNERSHIP_DECISION_TIMED_OUT", extra=get_extra_info(ctx.default_extra)))
        return set()


async def _fresh_session_after_stall(
    ctx: Context, stalled: Exception
) -> tuple[str | None, dict[str, Any], list[ValidationEvent]]:
    """A presence read stalled with its channel maybe still open, so this connection (MaxSessions=1) may refuse every
    later channel. The stuck connection is closed and the checks after this one run on a fresh one. The optional
    decision is not read again there: a second stall could take that session too, so the findings stay provider
    findings, as for any unclear answer. Only a reconnect that fails, finds no task time left, or reaches a machine
    the account check refuses ends the run, and then on a closed connection, so no later step waits on the stuck
    channel or runs on another account's machine.
    Returns the transport error (None once reconnected), the session updates and any event to keep."""
    ctx.ssh.close()
    if ctx.reconnect is None:
        return str(stalled), {}, []
    try:
        async with asyncio.timeout(task_seconds_left(ctx) - _RECONNECT_RESULT_MARGIN_SECONDS):
            fresh = await ctx.reconnect()
    except (asyncssh.Error, OSError) as exc:  # TimeoutError is an OSError
        return f"{stalled}; reconnect failed: {type(exc).__name__}", {}, []
    session = {"ssh": fresh, "runner": SSHCommandRunner(fresh, max_retries=1)}
    # a relay could send the second dial to another machine: the fresh session is verified like the first one
    account = await NodeAccountCheck().run(ctx.model_copy(update=session))
    if not account.passed:
        fresh.close()
        return f"{stalled}; reconnect failed the node account check", account.updates, [account.event]
    logger.warning(_m("INSPECTOR_OWNERSHIP_READ_STALLED_FRESH_SESSION", extra=get_extra_info(ctx.default_extra)))
    return None, session, []


async def _never_lium_pods(ctx: Context, names: set[str]) -> set[str]:
    try:
        recorded = await ctx.services.redis.hgetall(f"{RENTAL_PROBE_PODS_PREFIX}{ctx.executor.uuid}") or {}
    except Exception:
        logger.warning(_m("INSPECTOR_PROBE_RECORD_UNREADABLE", extra=get_extra_info(ctx.default_extra)), exc_info=True)
        return set()
    probe_ids = {raw.decode() if isinstance(raw, bytes) else str(raw) for raw in recorded}
    never: set[str] = set()
    for name in sorted(names)[:_MAX_POD_LOOKUPS]:
        pod_id = lium_pod_uuid(name)
        if pod_id is None:
            never.add(name)
            continue
        if pod_id in probe_ids:
            continue
        try:
            answer = await ctx.services.backend.get_pod_existed_on_executor(pod_id, ctx.executor.uuid)
        except Exception:
            continue
        if answer is not None and answer.existed is False:
            never.add(name)
    return never


async def _rented_pods_present(ctx: Context, rented_pods: list[RentedPod], deadline: float) -> bool:
    """True only when `docker inspect` shows every rented pod's container under its own name and under the id the
    validator created it with. A pod with no recorded id, or an unclear answer, is not presence: a name alone can
    belong to a replacement container."""
    from services.docker_service import SshSessionMayStillBeTakenError, _run_closing_channel_on_timeout

    for pod in rented_pods:
        name = pod.docker_container_name
        remaining = deadline - asyncio.get_running_loop().time()
        if not pod.container_id or remaining < _MIN_OWNERSHIP_DECISION_SECONDS:
            return False
        try:
            # The helper budgets opening, waiting for the command and confirming closure separately.
            result = await _run_closing_channel_on_timeout(
                ctx.ssh,
                f"/usr/bin/docker inspect -f '{{{{.Id}}}} {{{{.Name}}}}' {shlex.quote(name)}",
                remaining / 3,
            )
        except (SshSessionMayStillBeTakenError, TimeoutError):
            raise
        except Exception:
            return False
        fields = str(result.stdout or "").split()
        if result.exit_status != 0 or len(fields) != 2 or fields[1] != f"/{name}":
            return False
        if not fields[0].startswith(pod.container_id):
            return False
    return True


async def _record_blind_streak(ctx: Context, outcome: str) -> None:
    """Counts the rented cycles in a row whose inspector outcome saw nothing of the rental and logs
    the streak from INSPECTOR_BLIND_STREAK_LIMIT on. A record only: it never fails the check or the
    score. A collector that only just started counts as blind."""
    key = f"{BLIND_STREAK_KEY_PREFIX}:{ctx.miner_hotkey}:{ctx.executor.uuid}"
    try:
        if outcome not in BLIND_OUTCOMES:
            await ctx.services.redis.delete(key)
            return
        streak = int(await ctx.services.redis.get(key) or 0) + 1
        await ctx.services.redis.set(key, str(streak), ex=BLIND_STREAK_TTL_SECONDS)
    except Exception:
        logger.warning(
            _m("INSPECTOR_BLIND_STREAK_UNAVAILABLE", extra=get_extra_info(ctx.default_extra)),
            exc_info=True,
        )
        return
    if streak >= settings.INSPECTOR_BLIND_STREAK_LIMIT:
        logger.warning(
            _m(
                "INSPECTOR_BLIND_STREAK",
                extra=get_extra_info({**ctx.default_extra, "streak": streak, "outcome": outcome}),
            )
        )


def _build_inspector_event(
    ctx: Context,
    event: ValidationEvent,
    rented_pods: list[RentedPod],
    result: InspectorValidationResponse,
    *,
    outcome: str,
    report: dict[str, Any] | None = None,
    verdict: InspectorVerdict | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "executor_id": ctx.executor.uuid,
        "miner_hotkey": ctx.miner_hotkey,
        "job_batch_id": ctx.config.job_batch_id or "",
        "pod_ids": [p.pod_id for p in rented_pods],
        "outcome": outcome,
        "reason_code": event.reason_code,
        "pipeline_id": event.pipeline_id,
        "trace_id": event.trace_id,
        "when": event.when.isoformat(),
    }
    if result.error:
        payload["report"] = None
        payload["error"] = {**(result.diagnostics or {}), "error": result.error}
        payload["context"] = {}
    else:
        payload["report"] = report
        payload["error"] = None
        # `context` is the one free-form field InspectorEventRequest carries to the backend;
        # the verdict rides there (evidence hashes, sensor state, affected pods) so a reader
        # does not have to re-derive the classification.
        payload["context"] = {
            **(result.diagnostics or {}),
            **({"verdict": verdict.as_payload().model_dump()} if verdict is not None else {}),
        }
    return payload


def _sensor_attested(ctx: Context) -> bool:
    # The sensor (libinspector.so + Tetragon) ships inside the executor image. On a dstack CVM
    # the image is part of the measured stack — but only when ENABLE_ATTESTATION_WHITELIST is on
    # does the validator compare that stack against TDX_WHITELIST (attestation_service._verify_tdx);
    # with the flag off (prod today) a passed attestation says the quote is genuine, not that the
    # image is ours, so the report is not from a measured binary and the shell checksum stays.
    # Elsewhere the checksum was read through the provider's own shell and proves nothing — say
    # so in the verdict.
    return bool(ctx.tdx_attestation_passed) and settings.ENABLE_ATTESTATION_WHITELIST


def _sensor_outcome(report: dict[str, Any], warnings: list[dict[str, Any]]) -> str:
    """The blind-streak outcome of a cycle with a provider-origin finding."""
    if _canary_failed(report):
        return "CANARY_FAILED"
    if _collector_not_running(report):
        return "COLLECTOR_NOT_RUNNING"
    if warnings:
        return "COLLECTOR_RECENTLY_STARTED"
    return "MALICIOUS"


def _canary_failed(report: dict[str, Any]) -> bool:
    return report.get("canary_ok") is False


def _collector_not_running(report: dict[str, Any]) -> bool:
    health = report.get("health") or {}
    return not health.get("collector_started_unix")


def _collector_start_warnings(report: dict[str, Any]) -> list[dict[str, Any]]:
    health = report.get("health") or {}
    collector_started = health.get("collector_started_unix")
    if not collector_started:
        return []

    age = int(time.time()) - int(collector_started)
    if age >= settings.BLOCKS_FOR_JOB * SECONDS_PER_BLOCK:
        return []

    return [
        {
            "reason": "INSPECTOR_COLLECTOR_RECENTLY_STARTED",
            "collector_age_seconds": age,
            "collector_started_unix": collector_started,
            "impact": "Inspector collection window may be incomplete",
        }
    ]


def _findings(report: dict[str, Any]) -> list[dict[str, Any]] | None:
    """The report's findings as a list of objects, or None when the report is malformed."""
    findings = report.get("findings")
    if findings is None:
        findings = []
    if not isinstance(findings, list) or not all(isinstance(item, dict) for item in findings):
        return None
    return findings
