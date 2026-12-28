"""GPU_THERMAL_THROTTLE: a busy GPU held far below its clock by a thermal or hardware slowdown.

A card whose cooling has failed keeps its utilisation near 100% while NVML drops its graphics clock to a
fraction of the maximum (support ticket-0492: an H100 at 345-650 MHz instead of ~1980 MHz for two days,
86-87 C with SW thermal slowdown set, ~230 W against a 700 W limit). The matmul tolerance is loose on purpose
and the other GPU checks read power, count and VRAM, so nothing else sees it.

Pure data: reads, per GPU, what MachineSpecScrapeCheck left in ``ctx.state.gpu_details`` (``temperature``,
``graphics_speed``, ``max_graphics_speed``, ``clocks_event_reasons``, ``gpu_utilization``). A GPU is flagged
when it is at least ``MIN_UTILIZATION_PCT`` busy and either

- a thermal or hardware slowdown bit of the clocks-event reasons is set, or
- its graphics clock is below ``MIN_CLOCK_RATIO`` of its max clock while no SW power-cap bit explains it
  (a power cap set on purpose also holds the clock down; GpuPowerLimitCheck judges that). A power-cap bit
  with the power limit still at the card's default explains nothing: that is a host power fault. On a 700 W module
  a cap from 70% of the default on explains it no better (DAH-8845, below).

An idle card is not judged: an idle card downclocks by design. A scrape that predates these readings, or a
driver that lacks the calls, leaves the fields missing and the GPU is not judged either.

A GPU whose clock is below ``MIN_CLOCK_RATIO`` of its max WITH a thermal or hardware slowdown bit set has
collapsed (ticket-0492: 345 MHz of 1980 at 95 C): on a node that is not rented the check fails (fatal, score 0,
GPU_THERMAL_COLLAPSE, an availability entry that hides it at once) until the host fixes its cooling, so it is
not listed to the next renter. A rented node
only gets the warning, so this check never touches a running rental. Every other finding (a thermal bit at a
near-full clock, a low clock with no slowdown bit) is the non-fatal GPU_THERMAL_THROTTLE warning, score
unchanged. It runs right after the scrape, before the rented short-circuit (TenantEnforcementCheck), so rented
nodes are judged too.

A collapse is remembered, so the node cannot pass on an idle card (28 Oct, 8x H200 c63f453b: collapsed at 345 MHz
on every rented cycle, read idle and scored 1.0 the cycle after the renter left). Every collapse, rented or not,
writes the collapsed UUIDs to Redis (``gpu_thermal_hold:<hotkey>:<executor uuid>``, THERMAL_HOLD_SECONDS from the
last collapse). An unrented cycle with marked GPUs still unproven fails as a collapse does (held_from_rental). A
marked GPU is cleared by a busy reading that is not collapsed and carries the clocks and reasons judge_gpu needs, or
when a scrape whose every row has a UUID no longer lists it (replaced); the reading is the scrape's, taken before
the matmul, so on an idle node only a filler or the host's own load at scrape time clears it. DAH-6469: an unrented
node held with no new collapse and no filler gets that load from the validator, every such cycle: the kernel-fault
probe runs dense FMA work on every card (``--heat-seconds``), and after LOAD_WARMUP_SECONDS, with the load still
running, a fresh encrypted machine scrape reads the cards (``scrape_gpu_details``); its rows are judged like the
cycle's scrape (collapsed renews). The load is then killed and its exit awaited, within LOAD_KILL_SECONDS, so the
usage checks after this one see neither it nor its rows: ctx.state keeps the pre-load scrape. A card clears only on a
busy judgeable reading without a thermal slowdown bit; a load that ended before the reading came back proves
nothing, and a cycle with less time left than the whole sequence skips it. No reading leaves the hold, and the TTL
stays the fallback. A dry run writes nothing; a Redis that cannot be read is no hold.

The event names the cause from the driver's own reason bits, never "heat" for a slowdown the driver does not call
thermal: HW_SLOWDOWN (0x8) is also raised by a power brake from the power supply (0x80 then says so) or a power
spike, so 0x8 alone is "a hardware slowdown" whose fix may be power delivery, not fans. The block decision is the
same for every cause: a busy card under half its clock gives the renter a fraction of its speed either way.

DAH-7770: a hardware power brake (0x80) keeps the reported clock at max, so the low-clock rule never sees it. A busy
card with the brake bit is a finding on its own (a warning), and collapses as above once a busy reading in a later
cycle sees the same GPU braked again with no busy unbraked reading between (``gpu_power_brake_seen``). Only a brake
reported together with HW_SLOWDOWN (0x88, 0x8c) is confirmed so; a bare 0x80 stays a warning until its prod count is
known. A held card clears only on a busy reading without the brake too.

DAH-8845: a 700 W module (H100, H200) keeps about two thirds of its max clock under full load even at 70% of its
power. One that reaches its power cap under half of it gives the renter less than half its speed, whether the cap is
70% or 100%. Such a reading is confirmed like a brake: a warning first, a collapse once a busy reading in a later
cycle sees it again. A light load hides the fault: under the validator's own load such a card ran at 90% of its clock,
but at its 630 W cap, where a healthy module needs under 400 W. So a module held for this clears only on a reading
under that load and below its cap, whatever a renter's load shows. The load needs a free node, so a rented one passes
and sends the hold marked APPLIES_WHEN_FREE: no new rental starts there, the running ones and their score stay.

A GPU whose clocks a renter locked (DAH-4663, a ``gpu_clock_lock:<uuid>`` record in Redis) is spared only the
low-clock finding: the lock holds its clock down on purpose, but a thermal or hardware slowdown is still judged.
The record is read only when a GPU was flagged.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shlex
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from services import executor_payload
from services.gpu_clocks import clock_locked_gpu_uuids

from core.config import settings
from core.utils import _m, get_extra_info

from ..availability import APPLIES_WHEN_FREE, ReachSource, ReachTarget, availability_errors
from ..messages import GpuThermalThrottleMessages as Msg
from ..messages import MessageTemplate, render_message
from ..pipeline import CheckResult, Context
from .capability import get_filler_only_container
from .gpu_fault_probe import PROBE_SECONDS, PROBE_TIMEOUT_SECONDS, probe_source
from .machine_spec_scrape import MachineSpecScrapeCheck, scrape_gpu_details
from .rental_owner import rental_of_this_node
from .rented_gpu_drop import GPU_DROP_REDIS_ERRORS
from .task_time import task_seconds_left

logger = logging.getLogger(__name__)

# nvmlClocksEventReasons bits (nvml.h; the same values as the older nvmlClocksThrottleReasons).
CLOCKS_EVENT_REASON_SW_POWER_CAP = 0x4
CLOCKS_EVENT_REASON_HW_SLOWDOWN = 0x8
CLOCKS_EVENT_REASON_SW_THERMAL_SLOWDOWN = 0x20
CLOCKS_EVENT_REASON_HW_THERMAL_SLOWDOWN = 0x40
CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN = 0x80

THERMAL_REASON_NAMES = {
    CLOCKS_EVENT_REASON_HW_SLOWDOWN: "hw_slowdown",
    CLOCKS_EVENT_REASON_SW_THERMAL_SLOWDOWN: "sw_thermal_slowdown",
    CLOCKS_EVENT_REASON_HW_THERMAL_SLOWDOWN: "hw_thermal_slowdown",
}

# Only a busy card is judged: an idle one drops its clock on purpose.
MIN_UTILIZATION_PCT = 80
# Below half the max clock under load is a collapse, not boost variation (ticket-0492: ~17-33%).
MIN_CLOCK_RATIO = 0.5
# A power limit at least this share of the card's default counts as the default (not lowered on purpose).
POWER_CAP_DEFAULT_RATIO = 0.98
# DAH-8845: a 700 W module (H100, H200) keeps about two thirds of its max clock at 70% of its power, so there the
# cap excuses no clock under half of it.
MODULE_DEFAULT_WATTS = 700
MODULE_CAP_RATIO = 0.7
# Each cause judge_gpu can name: its words in the event title, and what the provider should check. A card can
# report several causes at once, so no text rules out another cause's fix.
CAUSES: dict[str, tuple[str, str]] = {
    "thermal": (
        "overheating",
        "The driver reports a thermal slowdown: the core or the memory is too hot (nvidia-smi shows no memory "
        "temperature on many GDDR6X cards, so a normal core temperature does not rule it out). Fix the cooling: "
        "fans, thermal pads, airflow, datacenter temperature.",
    ),
    "power_brake": (
        "a power brake",
        "The driver reports a hardware power brake: the power supply or the board asked the card to slow down. "
        "Check the power supply, the GPU power cables and the PDU.",
    ),
    "hw_slowdown": (
        "a hardware slowdown",
        "The driver reports a hardware slowdown without saying why: heat, a power brake from the power supply, or "
        "a power spike. Check `Clocks Event Reasons` (`Clocks Throttle Reasons` on older drivers) in `nvidia-smi -q -d PERFORMANCE`, then the power supply and "
        "cables as well as the cooling.",
    ),
    "power_cap": (
        "its power cap",
        "The card reaches its power cap at less than half its clock, or under a load that leaves a healthy card far "
        "below the cap, although its power limit is at or near the default: the board or the power supply cannot "
        "deliver the power, or the card wastes it. Check the power supply, the GPU power cables and the board the "
        "GPU sits on.",
    ),
    "low_clock": (
        "an unreported cause",
        "The driver reports no slowdown reason for the low clock. Check `nvidia-smi -q -d PERFORMANCE,CLOCK` for "
        "application clocks or a clock lock set on the host.",
    ),
}
THERMAL_HOLD_KEY_PREFIX = "gpu_thermal_hold"
THERMAL_HOLD_SECONDS = 7 * 24 * 3600
# DAH-6469: the validator's own load on a held node's cards: dense FMA work (the probe's --heat-seconds) after the
# fault rounds. Under real filler load the first collapsed scrape came 3 min after the start at the fastest, so the
# cards are read after that long under it; a card whose cooling still fails heats into its slowdown inside it.
LOAD_PROBE_SECONDS = 180
# the probe's fault rounds plus its workers' fork, JIT and allocation (seconds on a healthy node) before the heat
LOAD_START_SECONDS = PROBE_SECONDS + 30
LOAD_WARMUP_SECONDS = LOAD_START_SECONDS + LOAD_PROBE_SECONDS
# the remote kill and the wait for every load process to exit, then the same again for the SSH call to return
LOAD_KILL_SECONDS = 30
# the load's processes: the probe and its forked workers share the command line; the bracket keeps the pattern from
# matching the shell that runs pkill
LOAD_PROCESS_PATTERN = "-I - --seconds [0-9.]* --heat-second[s] "
LOAD_KILL_COMMAND = (
    f"pkill -9 -f -- {shlex.quote(LOAD_PROCESS_PATTERN)};"
    f" for _ in $(seq {LOAD_KILL_SECONDS}); do pgrep -f -- {shlex.quote(LOAD_PROCESS_PATTERN)} >/dev/null || exit 0;"
    " sleep 1; done; exit 1"
)
# a thermal slowdown or power brake bit on a busy reading: the card is still braking, so the reading proves nothing
THERMAL_SLOWDOWN_REASONS = CLOCKS_EVENT_REASON_SW_THERMAL_SLOWDOWN | CLOCKS_EVENT_REASON_HW_THERMAL_SLOWDOWN
HOLD_REASONS = THERMAL_SLOWDOWN_REASONS | CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN
# DAH-7770: a power brake keeps the reported clock at max, so it collapses a card only once a second busy reading of
# the same GPU confirms it (a short power switchover does not hold a healthy node). The first sighting is kept here
# until a busy reading without the brake; a sighting older than a day is not the same brake.
BRAKE_SEEN_KEY_PREFIX = "gpu_power_brake_seen"
BRAKE_SEEN_SECONDS = 24 * 3600


def _now() -> float:
    return datetime.now(UTC).timestamp()


def _to_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def judge_gpu(detail: dict[str, Any], own_load: bool = False) -> dict[str, Any] | None:
    """The throttle finding for one gpu_details row, or None when the GPU is fine or cannot be judged.

    own_load: the row was read under the validator's load, which a healthy module runs far below its power cap."""
    utilization = _to_number(detail.get("gpu_utilization"))
    if utilization is None or utilization < MIN_UTILIZATION_PCT:
        return None

    reasons_value = _to_number(detail.get("clocks_event_reasons"))
    reasons = int(reasons_value) if reasons_value is not None else None
    clock = _to_number(detail.get("graphics_speed"))
    max_clock = _to_number(detail.get("max_graphics_speed"))

    thermal_reasons = (
        [name for bit, name in THERMAL_REASON_NAMES.items() if reasons & bit]
        if reasons is not None
        else []
    )
    clock_ratio = clock / max_clock if clock is not None and max_clock else None
    power_capped = reasons is not None and bool(reasons & CLOCKS_EVENT_REASON_SW_POWER_CAP)
    # A power cap excuses a low clock only when the limit was set below the card's default (GpuPowerLimitCheck
    # judges that). At the default limit, a cap holding a busy card under half its clock is a host power fault.
    limit = _to_number(detail.get("power_limit"))
    default_limit = _to_number(detail.get("power_default_limit"))
    module = default_limit == MODULE_DEFAULT_WATTS
    cap_at_default = (
        power_capped
        and limit is not None
        and bool(default_limit)
        and limit >= default_limit * (MODULE_CAP_RATIO if module else POWER_CAP_DEFAULT_RATIO)
    )
    low_clock = (
        clock_ratio is not None
        and clock_ratio < MIN_CLOCK_RATIO
        and (not power_capped or cap_at_default)
    )
    slow_module = _module_at_cap(detail) and (low_clock or own_load)
    # judged on its own bit: under the brake NVML keeps reporting the max clock, with or without HW_SLOWDOWN
    power_brake = reasons is not None and bool(reasons & CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN)

    if not thermal_reasons and not low_clock and not power_brake and not slow_module:
        return None
    causes = []
    if reasons is not None and reasons & (CLOCKS_EVENT_REASON_SW_THERMAL_SLOWDOWN | CLOCKS_EVENT_REASON_HW_THERMAL_SLOWDOWN):
        causes.append("thermal")
    if reasons is not None and reasons & CLOCKS_EVENT_REASON_HW_POWER_BRAKE_SLOWDOWN:
        causes.append("power_brake")
    if not causes and thermal_reasons:  # HW_SLOWDOWN alone: the driver did not say which
        causes.append("hw_slowdown")
    if not causes:
        causes.append("power_cap" if power_capped else "low_clock")
    return {
        "uuid": detail.get("uuid"),
        "name": detail.get("name"),
        "utilization_pct": utilization,
        "temperature_c": _to_number(detail.get("temperature")),
        "graphics_clock_mhz": clock,
        "max_graphics_clock_mhz": max_clock,
        "clock_ratio": round(clock_ratio, 3) if clock_ratio is not None else None,
        "clocks_event_reasons": hex(reasons) if reasons is not None else None,
        "reasons": thermal_reasons
        + (["hw_power_brake_slowdown"] if power_brake else [])
        + (["clock_below_half_of_max"] if low_clock else []),
        "causes": causes,
        "power_brake": power_brake,
        "slow_module": slow_module,
        # Only the brake reported with HW_SLOWDOWN (0x88, 0x8c) is confirmed into a hold: it is the only class the
        # prod log replay covers (review 6223273500). A bare 0x80 is never logged on main, so it only warns for now.
        # A slow module is confirmed the same way (DAH-8845).
        "brake_confirmable": (power_brake and bool(reasons & CLOCKS_EVENT_REASON_HW_SLOWDOWN)) or slow_module,
        # Hard evidence of a heat fault: half the clock gone AND the driver says why. A brake at full clock
        # collapses only once confirmed (GpuThermalThrottleCheck._confirm_brakes).
        "collapsed": bool(thermal_reasons)
        and clock_ratio is not None
        and clock_ratio < MIN_CLOCK_RATIO,
    }


def _clears_hold(detail: dict[str, Any]) -> bool:
    """A busy, judgeable reading with no thermal slowdown or power brake bit: only that proves a held card (DAH-6469,
    DAH-7770). A ratio at or above MIN_CLOCK_RATIO with the bit set is a card still braking (H100, 7 Nov: 0.682 with
    the bit, collapsed again an hour later at 0.439; a power brake reports the full clock)."""
    return _judgeable_busy(detail) and not int(_to_number(detail.get("clocks_event_reasons")) or 0) & HOLD_REASONS


def _module_at_cap(detail: dict[str, Any]) -> bool:
    """A 700 W module (H100, H200) at its power cap (DAH-8845)."""
    reasons = int(_to_number(detail.get("clocks_event_reasons")) or 0)
    return _to_number(detail.get("power_default_limit")) == MODULE_DEFAULT_WATTS and bool(
        reasons & CLOCKS_EVENT_REASON_SW_POWER_CAP
    )


def _judgeable_busy(detail: dict[str, Any]) -> bool:
    """A busy reading with every field judge_gpu needs to see a collapse."""
    utilization = _to_number(detail.get("gpu_utilization"))
    return (
        utilization is not None
        and utilization >= MIN_UTILIZATION_PCT
        and _to_number(detail.get("graphics_speed")) is not None
        and bool(_to_number(detail.get("max_graphics_speed")))
        and _to_number(detail.get("clocks_event_reasons")) is not None
    )


def _naming_causes(template: MessageTemplate, findings: list[dict[str, Any]], title: str) -> MessageTemplate:
    """The template with its title and remediation naming the causes the driver reported for these GPUs.

    No findings (a held node whose collapse was in an earlier cycle) keeps the template's neutral words."""
    causes = list(dict.fromkeys(cause for finding in findings for cause in finding["causes"]))
    if not causes:
        return template
    return replace(
        template,
        event=f"{title} {' and '.join(CAUSES[cause][0] for cause in causes)}",
        remediation=" ".join(CAUSES[cause][1] for cause in causes) + " " + (template.remediation or ""),
    )


def _scrape_timeout(ctx: Context) -> int:
    return ctx.config.machine_scrape_timeout or MachineSpecScrapeCheck.DEFAULT_TIMEOUT


def _load_probe_seconds(ctx: Context) -> int:
    """The whole load sequence: the warm-up, the scrape under the load, then the kill and its exit."""
    return LOAD_WARMUP_SECONDS + _scrape_timeout(ctx) + 2 * LOAD_KILL_SECONDS + 10


class GpuThermalThrottleCheck:
    """Warn about a busy GPU held below its clock by a thermal/hardware slowdown; fail an unrented node on a collapse."""

    check_id = "gpu.validate.thermal_throttle"
    fatal = True  # only the GPU_THERMAL_COLLAPSE result fails; every other result passes

    async def run(self, ctx: Context) -> CheckResult:
        throttled = [
            finding
            for finding in (
                judge_gpu(detail)
                for detail in ctx.state.gpu_details or []
                if isinstance(detail, dict)
            )
            if finding is not None
        ]
        if throttled:
            # DAH-4663: a renter's own clock lock holds the clock down on purpose: its low clock alone is not the
            # host's fault, a slowdown bit still is (a record a failed -rgc left behind hides no heat fault)
            locked = await clock_locked_gpu_uuids(ctx.services.redis, [str(f["uuid"]) for f in throttled])
            throttled = [
                finding
                for finding in throttled
                if finding["uuid"] not in locked or finding["reasons"] != ["clock_below_half_of_max"]
            ]
        scrape_braked = [finding for finding in throttled if finding["brake_confirmable"]]
        confirmed = await self._confirm_brakes(ctx, scrape_braked)
        # sightings this cycle's scrape adds now: the load reading must not count them as an earlier cycle's
        first_seen_now = {finding["uuid"] for finding in scrape_braked} - confirmed
        for finding in throttled:
            if finding["uuid"] in confirmed:
                finding["collapsed"] = True
        rented_executor = rental_of_this_node(ctx)
        rented = bool(rented_executor and rented_executor.pods)
        collapsed = [finding for finding in throttled if finding["collapsed"]]
        held, slow, since = await self._update_hold(ctx, collapsed)
        load_probe: dict[str, Any] | None = None
        if (
            held
            and not collapsed
            and not rented
            and not get_filler_only_container(ctx)
            # the load needs its whole sequence; a cycle without it leaves the hold to the next one (or the TTL)
            and task_seconds_left(ctx) >= _load_probe_seconds(ctx)
        ):
            readings = await self._load_probe(ctx)
            probe_findings = [f for f in (judge_gpu(row, own_load=True) for row in readings) if f is not None]
            for finding in probe_findings:
                # a held card still braking under the validator's load: the hold already confirms it
                if finding["brake_confirmable"] and finding["uuid"] in held:
                    finding["collapsed"] = True
            if readings:
                # the load reading keeps the brake sightings as the cycle's own would: a clean one forgets them, and
                # a brake an earlier cycle saw too confirms the GPU
                under_load = await self._confirm_brakes(
                    ctx, [f for f in probe_findings if f["brake_confirmable"]], readings
                )
                for finding in probe_findings:
                    if finding["uuid"] in under_load - first_seen_now:
                        finding["collapsed"] = True
            collapsed = [finding for finding in probe_findings if finding["collapsed"]]
            throttled = throttled + probe_findings
            if readings:
                held, slow, since = await self._update_hold(ctx, collapsed, readings)
            load_probe = {"seconds": LOAD_PROBE_SECONDS, "readings": len(readings), "still_held": held}
        if (collapsed or held) and not rented:
            what: dict[str, Any] = {
                # an availability entry, as GpuLossHoldCheck's: the backend hides the node this cycle
                "reach_source": str(ReachSource.VALIDATOR),
                "reach_target": str(ReachTarget.GPU),
                "executor_uuid": ctx.executor.uuid,
                "gpus": throttled,
                "collapsed_count": len(collapsed),
                "min_clock_ratio": MIN_CLOCK_RATIO,
            }
            if not collapsed:
                what.update(held_from_rental=True, held_gpu_uuids=held, held_since=since)
            if load_probe is not None:
                what["load_probe"] = load_probe
            # a power brake confirmed at full clock never collapsed the clock, so the title must not say so
            low_clock = any(f["clock_ratio"] is not None and f["clock_ratio"] < MIN_CLOCK_RATIO for f in collapsed)
            event = render_message(
                _naming_causes(Msg.COLLAPSED, collapsed, "GPU clock collapsed by" if low_clock else "GPU held back by"),
                ctx=ctx,
                check_id=self.check_id,
                what=what,
            )
            return CheckResult(
                passed=False,
                event=event,
                updates={
                    "score": 0.0,
                    "job_score": 0.0,
                    "score_warning": " WARNING: a busy GPU is held below half its clock or under a power brake",
                },
            )
        updates: dict[str, Any] = {}
        if slow:  # rented, or the hold would have failed the node above
            updates["state"] = replace(ctx.state, slow_module_hold=self._slow_module_hold(ctx, slow, since))
        if throttled:
            event = render_message(
                _naming_causes(Msg.THROTTLED, throttled, "GPU throttled under load by"),
                ctx=ctx,
                check_id=self.check_id,
                what={"gpus": throttled, "throttled_count": len(throttled)},
            )
            # Non-fatal and passed: the warning event is the signal; nothing downstream reads a verdict.
            return CheckResult(passed=True, event=event, updates=updates)

        event = render_message(
            Msg.OK,
            ctx=ctx,
            check_id=self.check_id,
            what={"gpu_count": len(ctx.state.gpu_details or [])},
        )
        return CheckResult(passed=True, event=event, updates=updates)

    def _slow_module_hold(self, ctx: Context, slow: list[str], since: str | None) -> dict[str, Any]:
        """The entry a rented node with a slow module sends (service.settle_availability_errors, DAH-8845)."""
        event = render_message(
            _naming_causes(Msg.COLLAPSED, [{"causes": ["power_cap"]}], "GPU held back by"),
            ctx=ctx,
            check_id=self.check_id,
            what={
                "reach_source": str(ReachSource.VALIDATOR),
                "reach_target": str(ReachTarget.GPU),
                "executor_uuid": ctx.executor.uuid,
                "held_gpu_uuids": slow,
                "held_since": since,
            },
        )
        entry = availability_errors([event])[0].model_dump(mode="json")
        wait = "Wait until every rental on the node ends before work that shuts it down."
        return {**entry, "remediation": f"{wait} {event.remediation}", APPLIES_WHEN_FREE: True}

    async def _load_probe(self, ctx: Context) -> list[dict[str, Any]]:
        """The cards' rows from an encrypted scrape taken under the validator's load; [] when there is no such reading.

        The load is killed, and its exit awaited, before this returns, whatever happened."""
        scrape_timeout = _scrape_timeout(ctx)
        # the load outlasts the warm-up and the whole scrape; it is killed as soon as the reading is back
        heat_seconds = LOAD_PROBE_SECONDS + (LOAD_START_SECONDS - PROBE_SECONDS) + scrape_timeout + LOAD_KILL_SECONDS
        load = asyncio.create_task(
            ctx.runner.run(
                f"{shlex.quote(executor_payload.EXECUTOR_PYTHON)} -I - --seconds {PROBE_SECONDS} --heat-seconds {heat_seconds}",
                timeout=PROBE_TIMEOUT_SECONDS + heat_seconds,
                retryable=False,
                stdin_text=probe_source(),
            )
        )
        try:
            await asyncio.sleep(LOAD_WARMUP_SECONDS)
            if load.done():
                return []
            readings = await scrape_gpu_details(ctx, scrape_timeout)
            # a load that ended (a fault, an error, a killed probe) before the reading came back may not have been on
            # the cards when they were read
            return [] if load.done() else readings
        finally:
            await asyncio.shield(self._stop_load(ctx, load))

    async def _stop_load(self, ctx: Context, load: asyncio.Task) -> None:
        if not load.done():
            kill = await ctx.runner.run(LOAD_KILL_COMMAND, timeout=LOAD_KILL_SECONDS + 10, retryable=False)
            if not kill.success:
                logger.warning(
                    _m(
                        "GPU_THERMAL_LOAD_KILL_FAILED",
                        extra=get_extra_info(
                            {**ctx.default_extra, "exit_code": kill.exit_code, "stderr": kill.stderr[-200:]}
                        ),
                    )
                )
        try:
            await asyncio.wait_for(load, LOAD_KILL_SECONDS)
        except asyncio.TimeoutError:
            pass  # wait_for cancelled the SSH call; the remote processes are already gone or logged above

    async def _confirm_brakes(
        self,
        ctx: Context,
        braked: list[dict[str, Any]],
        readings: list[dict[str, Any]] | None = None,
    ) -> set[str]:
        """The GPUs braked in this reading that a busy reading in an earlier cycle saw braked too, with no busy
        reading without the brake between them (DAH-7770); keeps the first sightings in Redis.

        readings: the rows of the scrape under the validator's load instead of the cycle's scrape."""
        key = f"{BRAKE_SEEN_KEY_PREFIX}:{ctx.miner_hotkey}:{ctx.executor.uuid}"
        now = _now()
        stored: Any = {}
        try:
            raw = await ctx.services.redis.get(key)
            stored = json.loads(raw) if raw else {}
        except (*GPU_DROP_REDIS_ERRORS, TypeError, ValueError):
            self._log_redis_unavailable(ctx, "read")
        # uuid -> first sighting; each one ages out on its own, since rewriting the key renews its TTL for every GPU
        # (a list from before per-GPU times has none, so it is dropped)
        seen: dict[str, float] = {
            uuid: at
            for uuid, at in (stored.items() if isinstance(stored, dict) else ())
            if isinstance(uuid, str) and isinstance(at, (int, float)) and now - at < BRAKE_SEEN_SECONDS
        }
        braked_uuids = {finding["uuid"] for finding in braked if isinstance(finding["uuid"], str)}
        rows = ctx.state.gpu_details if readings is None else readings
        clean = {detail.get("uuid") for detail in rows or [] if isinstance(detail, dict) and _clears_hold(detail)}
        seen_now = {uuid: at for uuid, at in seen.items() if uuid not in clean}
        seen_now.update({uuid: now for uuid in braked_uuids if uuid not in seen_now})
        # A dry run shares Redis with the live validator, so it leaves the live sightings alone.
        if not settings.DRY_RUN and seen_now != stored:
            try:
                if seen_now:
                    await ctx.services.redis.set(key, json.dumps(seen_now, sort_keys=True), ex=BRAKE_SEEN_SECONDS)
                else:
                    await ctx.services.redis.delete(key)
            except GPU_DROP_REDIS_ERRORS:
                self._log_redis_unavailable(ctx, "write")
        return braked_uuids & seen.keys()

    async def _update_hold(
        self,
        ctx: Context,
        collapsed: list[dict[str, Any]],
        readings: list[dict[str, Any]] | None = None,
    ) -> tuple[list[str], list[str], str | None]:
        """The marked GPUs still unproven after this reading, the slow modules among them (DAH-8845), and since when;
        keeps the Redis mark in step.

        readings: the rows of the scrape under the validator's load instead of the cycle's scrape (DAH-6469)."""
        key = f"{THERMAL_HOLD_KEY_PREFIX}:{ctx.miner_hotkey}:{ctx.executor.uuid}"
        mark: dict[str, Any] = {}
        try:
            raw = await ctx.services.redis.get(key)
            mark = json.loads(raw) if raw else {}
            if not isinstance(mark, dict):
                mark = {}
        except (*GPU_DROP_REDIS_ERRORS, TypeError, ValueError):
            self._log_redis_unavailable(ctx, "read")
        marked = {uuid for uuid in mark.get("gpus") or [] if isinstance(uuid, str)}
        collapsed_uuids = {f["uuid"] for f in collapsed if isinstance(f["uuid"], str)}
        slow = {*(mark.get("slow") or []), *(f["uuid"] for f in collapsed if f["slow_module"])}
        rows = ctx.state.gpu_details if readings is None else readings
        details = [detail for detail in rows or [] if isinstance(detail, dict)]
        # only a busy reading judge_gpu can judge proves a card; one missing a clock or the reasons is not clean
        # a slow module passes half its clock under a light load: only the validator's own load proves it (DAH-8845)
        proven = {
            detail.get("uuid")
            for detail in details
            if _clears_hold(detail)
            # the cap bit alone: the hold already names the module, and a probe can lack its default limit
            and (
                detail.get("uuid") not in slow
                or (
                    readings is not None
                    and not int(_to_number(detail["clocks_event_reasons"])) & CLOCKS_EVENT_REASON_SW_POWER_CAP
                    and judge_gpu(detail, own_load=True) is None
                )
            )
        }
        present = [detail.get("uuid") for detail in details]
        # a marked card the scrape no longer lists was replaced (a lost card is GpuLossHoldCheck's);
        # a row without a uuid could be any marked card, so then none counts as replaced
        # the rows under load only clear a card by its own clean reading: replacement is the cycle's scrape's call
        if readings is None and present and all(isinstance(uuid, str) and uuid for uuid in present):
            marked_now = marked & set(present)
        else:
            marked_now = marked
        held = (marked_now - (proven - collapsed_uuids)) | collapsed_uuids
        since = mark.get("since") if marked else datetime.now(UTC).isoformat()
        # A dry run shares Redis with the live validator, so it leaves the live hold alone.
        if settings.DRY_RUN or (held == marked and not collapsed_uuids):
            return sorted(held), sorted(slow & held), since
        try:
            if held:
                # every collapse renews the TTL
                mark = {"gpus": sorted(held), "slow": sorted(slow & held), "since": since}
                await ctx.services.redis.set(key, json.dumps(mark), ex=THERMAL_HOLD_SECONDS)
            else:
                await ctx.services.redis.delete(key)
        except GPU_DROP_REDIS_ERRORS:
            self._log_redis_unavailable(ctx, "write")
        return sorted(held), sorted(slow & held), since

    @staticmethod
    def _log_redis_unavailable(ctx: Context, on: str) -> None:
        logger.warning(
            _m(
                "GPU_THERMAL_HOLD_REDIS_UNAVAILABLE",
                extra=get_extra_info({**ctx.default_extra, "on": on}),
            ),
            exc_info=True,
        )
