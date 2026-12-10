from dataclasses import dataclass, field

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command, ValidatorCommand
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.targets import Node
from services.redis_service import RedisService
from services.task.checks.gpu_usage import _find_violation, _held_vram_without_owner, _is_wedge_candidate
from services.task.messages import GpuUsageMessages


@dataclass(frozen=True)
class ReadGpuResetMarks(ValidatorCommand):
    miner_hotkey: str
    executor_id: str
    redis_service: RedisService = field(compare=False, repr=False)

    async def run_on_validator(self) -> list[dict]:
        return await self.redis_service.gpu_reset_marks(self.miner_hotkey, self.executor_id)


class GpuUsageCheck(Check):
    name = "gpu_usage"
    family = Family.READS
    target_kind = TargetKind.NODE

    def __init__(self, redis_service: RedisService) -> None:
        self.redis_service = redis_service

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs(), ReadGpuResetMarks(target.miner_hotkey, target.executor_id, self.redis_service)]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # A busy process needs ownership evidence. An empty process table still needs complete card readings.
        machine = check_input.readings[ReadMachineSpecs]
        processes = machine.specs.get("gpu_processes")
        cards = machine.gpu_details
        fields = ("gpu_utilization", "memory_utilization", "memory_used_mb")
        if (not isinstance(processes, list) or not all(isinstance(process, dict) for process in processes)
                or not cards or len(cards) != machine.gpu_count or machine.specs.get("gpu_scrape_error")
                or any(not card.get("uuid") or any(type(card.get(key)) not in (float, int) for key in fields)
                       for card in cards)):
            return Decision(Verdict.UNKNOWN, reason="incomplete_gpu_usage")
        if check_input.readings[ReadGpuResetMarks]:
            return Decision(Verdict.UNKNOWN, reason="gpu_reset_in_progress")
        if processes:
            violation = _find_violation(cards, processes)
            return Decision(Verdict.UNKNOWN, reason="requires_process_ownership",
                            evidence={"process_count": len(processes), "usage_above_limit": violation is not None})
        if any(_is_wedge_candidate(card) for card in cards) or _held_vram_without_owner(cards, processes, set()):
            return Decision(Verdict.UNKNOWN, reason="requires_live_gpu_recheck")
        return Decision(Verdict.OK, reason=GpuUsageMessages.USAGE_OK.reason, evidence={"process_count": 0})
