from dataclasses import dataclass, field

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command, ValidatorCommand
from scheduler.targets import Node
from services.redis_service import RedisService
from services.task.checks.duplicate_executor import registration_is_duplicate


@dataclass(frozen=True)
class ReadDuplicateRegistration(ValidatorCommand):
    miner_hotkey: str
    executor_id: str
    redis_service: RedisService = field(compare=False, repr=False)

    async def run_on_validator(self) -> bool:
        return await registration_is_duplicate(self.redis_service, self.miner_hotkey, self.executor_id)


class DuplicateExecutorCheck(Check):
    name = "duplicate_executor"
    family = Family.READS
    target_kind = TargetKind.NODE

    def __init__(self, redis_service: RedisService) -> None:
        self.redis_service = redis_service

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadDuplicateRegistration(target.miner_hotkey, target.executor_id, self.redis_service)]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        if check_input.readings[ReadDuplicateRegistration]:
            return Decision(Verdict.FAILED, reason="duplicate_executor")
        return Decision(Verdict.OK)
