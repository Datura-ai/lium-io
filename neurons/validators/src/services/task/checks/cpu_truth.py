from __future__ import annotations

import asyncssh

from core.config import settings

from ..messages import CpuTruthMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context

# Advertised cores may exceed the kernel-present population by this many before it is called a spoof.
# `present` (== the population lscpu counts in `CPU(s):`) and the advertised count are the SAME
# population, so an honest host — even one with cores offlined — matches exactly; this slack only
# absorbs a benign hotplug/measurement race. Observed spoofs advertise 4-8x their real cores (176
# vs 44), far outside any slack, so the margin never masks a real lie. The predicate is provisional:
# the emitted RAW counts let ops recalibrate from fleet data.
CPU_TRUTH_MARGIN_CORES = 4
# Reading one sysfs file is instant on a live host; without a bound a wedged host would hold the
# check open for the executor's whole validation budget. A timeout lands in the *_unknown path
# (asyncssh raises the builtin TimeoutError, itself an OSError), so the host is never failed for it.
CPU_TRUTH_READ_TIMEOUT_SECONDS = 15


class CpuTruthCheck:
    """Compare the advertised CPU(s) count against the kernel-present population.

    The scrape reports `CPU(s):` from a `lscpu` a userspace wrapper can rewrite. This check reads,
    over ``ctx.ssh``, the kernel-present CPU population (`/sys/devices/system/cpu/present`, the same
    population lscpu counts) — one SSH read, the like-with-like comparison.

    Non-fatal: a genuine mismatch fails and zeroes the score. Never fails on an inability to measure
    (SSH error, unreadable population, missing advertised count) — those return passed=True with a distinct *_unknown reason.
    """

    check_id = "host.validate.cpu_truth"
    replays_after_session_drop = True
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        # compare advertised CPU(s) against the kernel-present population over ssh
        advertised = advertised_cpu_count(ctx)
        if advertised is None:
            return self._unknown(ctx, reason="advertised CPU count missing from specs")

        source = "ssh"
        present = host_snapshot_present(ctx) if settings.VALIDATOR_LIUMD_HOST_FACTS else None
        if present is not None:
            source = "liumd_snapshot"
        else:
            try:
                present = await self._read_present(ctx.ssh)
            except (asyncssh.Error, OSError) as exc:
                return self._unknown(
                    ctx, reason="ssh transport error", details={"error": repr(exc)}
                )

        if present is None:
            return self._unknown(
                ctx,
                reason="kernel-present CPU population unreadable",
                details={"advertised": advertised},
            )

        what = {
            "executor_uuid": ctx.executor.uuid,
            "advertised": advertised,
            "present": present,
            "source": source,
            "margin_cores": CPU_TRUTH_MARGIN_CORES,
        }
        if advertised - present > CPU_TRUTH_MARGIN_CORES:
            event = render_message(
                Msg.CPU_MISMATCH,
                ctx=ctx,
                check_id=self.check_id,
                what=what,
            )
            # The check is non-fatal, so passed=False alone changes nothing in the pipeline, and
            # zeroing `score` here would be overwritten by ScoreCheck further down. The verdict
            # travels as a context flag that calculate_scores gates on, like the TDX one.
            # DAH-2742: the verification is deliberately kept — a host that really overstates its
            # cores fails every cycle and the stale-executor sweep deactivates it anyway.
            return CheckResult(passed=False, event=event, updates={"cpu_truth_passed": False})

        event = render_message(Msg.CPU_OK, ctx=ctx, check_id=self.check_id, what=what)
        return CheckResult(passed=True, event=event)

    async def _read_present(self, ssh) -> int | None:
        # kernel-present CPU population — the authoritative like-with-like comparison
        res = await ssh.run(
            "cat /sys/devices/system/cpu/present", timeout=CPU_TRUTH_READ_TIMEOUT_SECONDS
        )
        if getattr(res, "exit_status", 1) != 0:
            return None
        return _count_cpu_list((getattr(res, "stdout", "") or "").strip())

    def _unknown(self, ctx: Context, *, reason: str, details: dict | None = None) -> CheckResult:
        event = render_message(
            Msg.CPU_UNKNOWN,
            ctx=ctx,
            check_id=self.check_id,
            what={"executor_uuid": ctx.executor.uuid, "reason": reason, **(details or {})},
        )
        return CheckResult(passed=True, event=event)


def host_snapshot_present(ctx: Context) -> int | None:
    """The kernel-present CPU population from the typed host snapshot, when it was collected."""
    collected = ctx.state.host_snapshot
    cpu = collected.get("snapshot", {}).get("cpu") if isinstance(collected, dict) else None
    value = cpu.get("present_threads") if isinstance(cpu, dict) else None
    try:
        present = int(value)
    except (TypeError, ValueError):
        return None
    return present if present > 0 else None


def advertised_cpu_count(ctx: Context) -> int | None:
    # the core count the miner reported this cycle, or None when the scrape produced no usable value
    cpu = (ctx.state.specs or {}).get("cpu") or {}
    try:
        count = int(cpu.get("count"))
    except (TypeError, ValueError):
        return None
    return count if count > 0 else None


def _count_cpu_list(spec: str) -> int | None:
    # count entries in a Linux CPU-list string, e.g. "0-127" -> 128, "0-19,40-59" -> 40, "0" -> 1
    if not spec:
        return None
    total = 0
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            low, _, high = part.partition("-")
            try:
                total += int(high) - int(low) + 1
            except ValueError:
                return None
        else:
            try:
                int(part)
            except ValueError:
                return None
            total += 1
    return total or None
