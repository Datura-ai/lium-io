from __future__ import annotations

import functools
import json
import shlex
from pathlib import Path
from typing import Any

from services import executor_payload

from ..messages import GpuFaultProbeMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .capability import get_filler_only_container

# The probe runs on the executor's own interpreter, standard library only, and ships over stdin the way
# the scrape source does (DAH-2794): nothing to upload, nothing the miner has to update.
PROBE_SOURCE_PATH = Path(__file__).resolve().parents[3] / "miner_jobs" / "gpu_fault_probe.py"


# read on first use, not at import
@functools.cache
def probe_source() -> str:
    return PROBE_SOURCE_PATH.read_text()


PROBE_JSON_MARKER = "GPU_FAULT_PROBE_JSON:"
# Measured on a healthy 1x RTX 4090 (driver 580): 5.3 s in-script, 6.6 s over SSH, 7 rounds on a 2 GB
# working set. A hung card is caught INSIDE the probe: the workers share one wall-clock budget (--seconds
# + 30 s + 5 s per extra GPU) and are drained together, so every card gets the whole budget and a verdict —
# a worker still running at the deadline is an error (scored UNKNOWN), one that crashes in its kernels is a
# fault (on the post-rental recheck a hang in the kernels is a fault too). This cap sits above the device
# count's fork (30 s poll + two 5 s joins), the largest budget (MAX_GPU_COUNT = 16
# GPUs: 4 + 105 s) and the parent's bounded tail after the drain (one reap grace, two NVML snapshots in a fork
# with their own deadline, two dmesg reads: 47 s when everything hangs at once): 196 s —
# test_the_ssh_cap_sits_above_the_probes_own_largest_deadline adds it up — and only catches
# an interpreter that never printed or an SSH channel that stalled;
# the runner sets error_type "timeout" for any asyncio.TimeoutError around ssh.run, so that path cannot
# tell a transport stall from a hung host and is scored UNKNOWN, like the other no-report outcomes.
PROBE_TIMEOUT_SECONDS = 205
PROBE_SECONDS = 4
# the probe's setup error for a card whose memory is taken (miner_jobs/gpu_fault_probe.py): the card is busy, a
# renter's pod on a split node or another process, so the probe never started on it; not a silent card
BUSY_VRAM_ERROR_PREFIX = "not enough free VRAM"
OUTPUT_TAIL_CHARS = 800
# the report is executor-controlled: bound what is copied into the event
MAX_FAULT_LINES = 16
MAX_FAULT_CHARS = 300
MAX_NVML_GPUS = 16
MAX_XID_LINES = 5
MAX_XID_CHARS = 200


# A probe with no verdict passes: the timeout, the missing report and the report that is not ok or
# fault are each innocent once. They are also all a host can produce at will (kill the interpreter,
# print another status), so a node could sit on "no verdict" for good. Cycles in a row without a
# verdict are counted per (miner hotkey, executor uuid), per process, and judged like a fault from this many on.
UNKNOWN_STREAK_LIMIT = 5
_unknown_streak: dict[tuple[str, str], int] = {}
# the streak's own advice: the probe never gave an answer, so nothing says the card is bad; most often the
# CUDA library is missing or broken (35014785: no libcuda, 54 cycles, 15-16 Nov), not the card
UNKNOWN_STREAK_REMEDIATION = (
    "The kernel-fault probe could not run or finish on this idle node for several checks in a row, so its GPUs "
    "could not be checked. The error names the cause: a missing or unloadable CUDA driver library "
    "(libcuda.so.1), cuInit failing, a driver and library version mismatch, or kernels that hang. Check "
    "`nvidia-smi` and `ldconfig -p | grep libcuda` on the host and repair the NVIDIA driver install; reseat or "
    "replace a card only if its kernels still hang after that."
)


def forget_unknown_streak(ctx: Context) -> None:
    """A cycle that does not probe the node (rented, or a filler holds it) ends a no-verdict run: the
    no-verdicts on either side of it are not in a row. Without this, a healthy card that hangs once on the
    first idle cycle after each rental (7b3527db, 14-15 Nov: five such hangs hours apart, a rental or a
    filler between each) adds up to a streak."""
    _unknown_streak.pop((ctx.miner_hotkey, ctx.executor.uuid), None)


class GpuFaultProbeCheck:
    """Run the kernel-fault probe on the executor's GPUs after the matmul has passed (DAH-3035).

    A cuBLAS matmul reads and writes memory sequentially and verifies one number; a card whose memory
    subsystem faults under indexed access renders nothing (Blender: "Illegal address in CUDA queue" on
    both OptiX and CUDA, 6 Sep) yet passes it and stays listed. The probe (miner_jobs/gpu_fault_probe.py)
    gathers, scatters, atomics and pointer-chases through a random permutation of a ~2 GB working set,
    round-trips pinned memory through the copy engines, verifies every result on the device, and reads
    uncorrected ECC / remapped rows / recovery action from NVML before and after.

    It always runs; a fault always fails the (fatal) check. A probe that could not run
    (no libcuda, cuInit, JIT) passes with GPU_FAULT_PROBE_UNKNOWN: inability to measure is not a fault.
    """

    check_id = "gpu.validate.fault_probe"
    # a replay that is also a no-verdict would count this cycle's unknown streak twice
    replays_after_session_drop = False
    fatal = True

    def __init__(self, is_post_rental_recheck: bool = False, heat_seconds: int = 0):
        # is_post_rental_recheck: probe even beside an active filler (the post-rental recheck, DAH-4482)
        self.is_post_rental_recheck = is_post_rental_recheck
        # DAH-8759: dense load on every card at once after the fault rounds
        self.heat_seconds = heat_seconds

    async def run(self, ctx: Context) -> CheckResult:
        filler_container = get_filler_only_container(ctx)
        # the recheck only probes beside a filler after it removed the node's Lium fillers
        if filler_container and not self.is_post_rental_recheck:
            forget_unknown_streak(ctx)
            event = render_message(
                Msg.FILLER_SKIPPED,
                ctx=ctx,
                check_id=self.check_id,
                what={"filler_container": filler_container},
            )
            return CheckResult(passed=True, event=event)

        command = f"{shlex.quote(executor_payload.EXECUTOR_PYTHON)} -I - --seconds {PROBE_SECONDS}"
        if self.is_post_rental_recheck:
            # the recheck after a rental: a card that hangs its kernels every cycle must not list again
            command += " --hang-in-kernels-is-fault"
        if self.heat_seconds:
            command += f" --heat-seconds {self.heat_seconds}"
        timeout = PROBE_TIMEOUT_SECONDS + self.heat_seconds
        run = await ctx.runner.run(command, timeout=timeout, retryable=False, stdin_text=probe_source())
        report = _parse_report(run.stdout)
        what: dict[str, Any] = {
            "executor_uuid": ctx.executor.uuid,
            "duration_ms": run.duration_ms,
            "exit_code": run.exit_code,
        }

        if run.error_type == "timeout":
            # no verdict came back: the SSH channel stalled or the interpreter hung outside its workers.
            # A card that hangs its worker is reported by the probe itself, so this is not a GPU fault.
            what.update(
                error=f"probe did not finish in {timeout}s (SSH timeout, no verdict)",
                stdout_tail=run.stdout[-OUTPUT_TAIL_CHARS:],
                stderr_tail=run.stderr[-OUTPUT_TAIL_CHARS:],
            )
            return self._no_verdict(ctx, what)
        if report is None:
            # the interpreter never printed a verdict: an SSH error, a python that could not run stdlib
            # code, or a crash in the parent process. Not something the GPU is blamed for.
            what.update(
                error=run.error_message or "no probe report in output",
                stdout_tail=run.stdout[-OUTPUT_TAIL_CHARS:],
                stderr_tail=run.stderr[-OUTPUT_TAIL_CHARS:],
            )
            return self._no_verdict(ctx, what)

        what["probe"] = _summary(report)
        status = report.get("status")
        if status in ("ok", "fault"):
            forget_unknown_streak(ctx)
        if status == "ok":
            return CheckResult(
                passed=True,
                event=render_message(Msg.PROBE_OK, ctx=ctx, check_id=self.check_id, what=what),
            )
        if status == "fault":
            from .post_rental_gpu_recheck import restart_gpu_loss_load  # it imports this module

            await restart_gpu_loss_load(ctx)
            faults = _cap(report.get("faults"))
            error = (
                "; ".join(str(fault) for fault in faults if fault is not None)
                if isinstance(faults, list)
                else ""
            )
            return self._fault_verdict(ctx, what, error=error or "fault", report=report)
        what["error"] = _cap(report.get("error")) or f"probe status {_cap(status)!r}"
        return self._no_verdict(ctx, what, counts_toward_streak=not _only_busy_vram(report))

    def _no_verdict(
        self, ctx: Context, what: dict[str, Any], counts_toward_streak: bool = True
    ) -> CheckResult:
        """UNKNOWN, counted. From UNKNOWN_STREAK_LIMIT cycles in a row it is judged like a fault. A post-rental recheck is a
        second probe in the same cycle, and a card too busy to probe (counts_toward_streak=False) is not
        a silent one, so neither counts: the streak is left as it was."""
        if self.is_post_rental_recheck or not counts_toward_streak:
            return CheckResult(
                passed=True,
                event=render_message(Msg.UNKNOWN, ctx=ctx, check_id=self.check_id, what=what),
            )
        key = (ctx.miner_hotkey, ctx.executor.uuid)
        streak = _unknown_streak.get(key, 0) + 1
        _unknown_streak[key] = streak
        if streak >= UNKNOWN_STREAK_LIMIT:
            what["unknown_streak"] = streak
            error = f"probe gave no verdict {streak} cycles in a row: {what.get('error')}"
            return self._fault_verdict(
                ctx, what, error=error, report=None, remediation=UNKNOWN_STREAK_REMEDIATION
            )
        return CheckResult(
            passed=True,
            event=render_message(Msg.UNKNOWN, ctx=ctx, check_id=self.check_id, what=what),
        )

    def _fault_verdict(
        self,
        ctx: Context,
        what: dict[str, Any],
        *,
        error: str,
        report: dict[str, Any] | None,
        remediation: str | None = None,
    ) -> CheckResult:
        what["error"] = error[: MAX_FAULT_LINES * MAX_FAULT_CHARS]
        if report is not None:
            what["xid"] = _capped_xid(report.get("xid"))
        event = render_message(
            Msg.PROBE_FAILED,
            ctx=ctx,
            check_id=self.check_id,
            what=what,
            remediation=remediation,
        )
        return CheckResult(passed=False, event=event)


def _only_busy_vram(report: dict[str, Any]) -> bool:
    """True when every card that gave no verdict could not get the memory to start (a busy card): a healthy
    node under a 3-day split rental ran 4 cycles of that (aa801f3e, 31 Oct-3 Nov)."""
    devices = report.get("devices")
    cards_without_verdict = (
        [d for d in devices if isinstance(d, dict) and d.get("status") != "ok"]
        if isinstance(devices, list)
        else []
    )
    return bool(cards_without_verdict) and all(
        d.get("status") == "error"
        and isinstance(d.get("error"), str)
        and d["error"].startswith(BUSY_VRAM_ERROR_PREFIX)
        for d in cards_without_verdict
    )


def _parse_report(stdout: str) -> dict[str, Any] | None:
    # the last marker line wins; the probe prints exactly one, but stdout is executor-controlled
    for line in reversed(stdout.splitlines()):
        if line.startswith(PROBE_JSON_MARKER):
            try:
                parsed = json.loads(line[len(PROBE_JSON_MARKER) :])
            except (ValueError, TypeError):
                return None
            return parsed if isinstance(parsed, dict) else None
    return None


def _cap(value: Any) -> Any:
    """Bound anything copied out of the executor-written report: strings cut, lists cut and capped
    element-wise, numbers and None kept, dicts and everything else dropped."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value[:MAX_FAULT_CHARS]
    if isinstance(value, list):
        return [
            _cap(item) if isinstance(item, (str, bool, int, float)) or item is None else None
            for item in value[:MAX_FAULT_LINES]
        ]
    return None


def _capped_list(value: Any, limit: int) -> list[Any]:
    return value[:limit] if isinstance(value, list) else []


def _summary(report: dict[str, Any]) -> dict[str, Any]:
    # what the operator needs from the report without the per-round noise: verdict, timing, devices, NVML
    # deltas — every scalar and list bounded by _cap, since the executor wrote the report
    devices = []
    for device in _capped_list(report.get("devices"), MAX_NVML_GPUS):
        if not isinstance(device, dict):
            continue
        devices.append(
            {
                key: _cap(device.get(key))
                for key in (
                    "index",
                    "name",
                    "status",
                    "error",
                    "rounds",
                    "work_s",
                    "elapsed_s",
                    "working_set_mb",
                    "jit_ms",
                    "heat_s",
                    "heat_error",
                )
                if key in device
            }
        )
    return {
        "status": _cap(report.get("status")),
        "elapsed_s": _cap(report.get("elapsed_s")),
        "devices": devices,
        "faults": _cap(report.get("faults")),
        "nvml_after": _capped_nvml(report.get("nvml_after")),
    }


def _capped_nvml(snapshot: Any) -> dict[str, Any] | None:
    if not isinstance(snapshot, dict):
        return None
    gpus = []
    for gpu in _capped_list(snapshot.get("gpus"), MAX_NVML_GPUS):
        if isinstance(gpu, dict):
            gpus.append(
                {
                    key: _cap(gpu[key])
                    for key in (
                        "index",
                        "uuid",
                        "pci_bus_id",
                        "ecc_uncorrected",
                        "remapped_rows",
                        "recovery_action",
                    )
                    if key in gpu
                }
            )
    capped: dict[str, Any] = {"available": bool(snapshot.get("available")), "gpus": gpus}
    if snapshot.get("error") is not None:
        capped["error"] = str(snapshot["error"])[:MAX_FAULT_CHARS]
    return capped


def _capped_xid(xid: Any) -> dict[str, Any] | None:
    if not isinstance(xid, dict):
        return None
    capped: dict[str, Any] = {"available": bool(xid.get("available"))}
    if isinstance(xid.get("count"), int):
        capped["count"] = xid["count"]
    if isinstance(xid.get("last"), list):
        capped["last"] = [str(line)[:MAX_XID_CHARS] for line in xid["last"][-MAX_XID_LINES:]]
    if isinstance(xid.get("other_new"), list):
        # new Xid lines on other cards (or of application types): evidence, not this executor's fault
        capped["other_new"] = [
            str(line)[:MAX_XID_CHARS] for line in xid["other_new"][-MAX_XID_LINES:]
        ]
    if xid.get("error") is not None:
        capped["error"] = str(xid["error"])[:MAX_FAULT_CHARS]
    return capped
