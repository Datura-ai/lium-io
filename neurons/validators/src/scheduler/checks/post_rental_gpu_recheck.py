from dataclasses import dataclass, field

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command, ValidatorCommand
from scheduler.targets import Node
from services.redis_service import RedisService
from services.task.checks.post_rental_gpu_recheck import marker_key
from services.task.messages import PostRentalGpuRecheckMessages


@dataclass(frozen=True)
class PostRentalGpuRequirement:
    required: bool


@dataclass(frozen=True)
class ReadPostRentalGpuRequirement(ValidatorCommand):
    miner_hotkey: str
    executor_id: str
    redis_service: RedisService = field(compare=False, repr=False)

    async def run_on_validator(self) -> PostRentalGpuRequirement:
        raw = await self.redis_service.get(marker_key(self.miner_hotkey, self.executor_id))
        return PostRentalGpuRequirement(raw is not None)


class PostRentalGpuRecheckCheck(Check):
    name = "post_rental_gpu_recheck"
    family = Family.READS
    target_kind = TargetKind.IDLE_NODE

    def __init__(self, redis_service: RedisService) -> None:
        self.redis_service = redis_service

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadPostRentalGpuRequirement(target.miner_hotkey, target.executor_id, self.redis_service)]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        requirement = check_input.readings[ReadPostRentalGpuRequirement]
        if not requirement.required:
            return Decision(Verdict.OK, reason=PostRentalGpuRecheckMessages.NO_MARKER.reason)
        return Decision(Verdict.UNKNOWN, reason="requires_every_card_recheck")
