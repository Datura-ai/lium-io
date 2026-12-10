from dataclasses import dataclass, field

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command, ValidatorCommand
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.targets import Node
from services.redis_service import RedisService
from services.task.checks.spec_change import gpu_inventory_changed


@dataclass(frozen=True)
class ReadPreviouslyVerifiedSpec(ValidatorCommand):
    miner_hotkey: str
    executor_id: str
    listed_owner_hotkey: str | None
    redis_service: RedisService = field(compare=False, repr=False)

    async def run_on_validator(self) -> str | None:
        previous = await self.redis_service.get_verified_job_info(
            self.miner_hotkey, self.executor_id, self.listed_owner_hotkey, migrate_legacy=False,
        )
        return previous.get("spec")


class SpecChangeCheck(Check):
    name = "spec_change"
    family = Family.READS
    target_kind = TargetKind.NODE

    def __init__(self, redis_service: RedisService) -> None:
        self.redis_service = redis_service

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs(), ReadPreviouslyVerifiedSpec(
            target.miner_hotkey, target.executor_id, target.listed_owner_hotkey, self.redis_service,
        )]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # The original registration's verified inventory and this pass's independently measured model and count.
        previous = check_input.readings[ReadPreviouslyVerifiedSpec]
        current: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        evidence = {"previous": previous, "current": current.gpu_model_count}
        if not current.gpu_model_count:
            return Decision(Verdict.UNKNOWN, reason="unread_inventory", evidence=evidence)
        if gpu_inventory_changed(previous, current.gpu_model_count):
            return Decision(Verdict.FAILED, reason="spec_changed", evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
