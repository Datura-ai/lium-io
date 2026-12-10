from math import isfinite

from scheduler.checks.base import CONTAINER_PROBE_START_BLOCKERS, Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.idle_disk_write import ProbeIdleDiskWrite
from scheduler.targets import Node
from services.task.checks.idle_disk_write import INTERVAL_SECONDS, SPECS_KEY, parse_disk


class IdleDiskWriteCheck(Check):
    name = "idle_disk_write"
    family = Family.HOST_CONFIG
    target_kind = TargetKind.IDLE_NODE
    start_blockers = CONTAINER_PROBE_START_BLOCKERS
    period_seconds = INTERVAL_SECONDS

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ProbeIdleDiskWrite()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # Only a completed write in the probe container's writable layer measures the renter's disk.
        reading = check_input.readings[ProbeIdleDiskWrite]
        measured = parse_disk(reading.output)
        if (reading.status != "measured" or measured.bytes <= 0 or measured.mb_per_s is None
                or not isfinite(measured.mb_per_s) or measured.mb_per_s <= 0):
            return Decision(Verdict.UNKNOWN, reason="disk_write_unmeasured")
        return Decision(Verdict.OK, spec_values={SPECS_KEY: measured.mb_per_s})
