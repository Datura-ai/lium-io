from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.gpu_power_records import ReadGpuPowerRestoreRecords
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.targets import Node
from services.const import DEFAULT_JOB_OWNER_LIUM
from services.gpu_power_limit import RENTED_MIN_POWER_LIMIT_RATIO
from services.redis_service import RedisService
from services.task.messages import GpuPowerLimitMessages
from services.task.checks.gpu_power_limit import classify_gpu_power_limits


class GpuPowerLimitCheck(Check):
    name = "gpu_power_limit"
    family = Family.READS
    target_kind = TargetKind.NODE

    def __init__(self, redis_service: RedisService) -> None:
        self.redis_service = redis_service

    def get_needed_commands(self, target: Node) -> list[Command]:
        if target.default_job_owner == DEFAULT_JOB_OWNER_LIUM:
            return [ReadMachineSpecs(), ReadGpuPowerRestoreRecords(target.executor_id, self.redis_service)]
        return [ReadMachineSpecs()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # A change of filler ownership invalidates the association between the restore record and the live watts.
        node = check_input.target
        if node.default_job_owner != check_input.backend_data.default_job_owner:
            return Decision(Verdict.UNKNOWN, reason="default_job_owner_changed")
        if node.default_job_owner == DEFAULT_JOB_OWNER_LIUM:
            observed = check_input.readings[ReadGpuPowerRestoreRecords]
            return Decision(Verdict.OK, reason=GpuPowerLimitMessages.SKIPPED_ACTIVE_LIUM_FILLER.reason,
                            evidence={"host_watts": {record.gpu_uuid: record.watts for record in observed.records
                                                     if record.executor_id == node.executor_id}})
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
