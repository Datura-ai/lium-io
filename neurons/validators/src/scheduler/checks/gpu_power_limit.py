from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.targets import Node
from services.const import DEFAULT_JOB_OWNER_LIUM
from services.gpu_power_limit import RENTED_MIN_POWER_LIMIT_RATIO
from services.task.checks.gpu_power_limit import classify_gpu_power_limits


class GpuPowerLimitCheck(Check):
    name = "gpu_power_limit"
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # The current watts come from the host. The wave owns saved caps, repairs and rental-start history.
        if check_input.backend_data.default_job_owner == DEFAULT_JOB_OWNER_LIUM:
            return Decision(Verdict.UNKNOWN, reason="filler_cap_history_required")
        cards = check_input.readings[ReadMachineSpecs].gpu_details
        if not cards:
            return Decision(Verdict.UNKNOWN, reason="no_cards_read")
        floors = {"": RENTED_MIN_POWER_LIMIT_RATIO} if check_input.target.is_rented else {}
        measured, incomplete, unsupported, below_floor = classify_gpu_power_limits(cards, floors)
        evidence = {"measurements": measured, "incomplete": incomplete, "unsupported": unsupported}
        if below_floor:
            return Decision(Verdict.UNKNOWN, reason="cap_history_required", evidence=evidence)
        if incomplete:
            return Decision(Verdict.FAILED, reason="incomplete_power_limits", evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
