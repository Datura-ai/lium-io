from dataclasses import dataclass, field

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command, ValidatorCommand
from scheduler.targets import Node
from services.redis_service import HALF_STARTED_STOP_INDEX_PREFIX, RedisService


@dataclass(frozen=True)
class ReadPendingHalfStartedStops(ValidatorCommand):
    executor_id: str
    redis_service: RedisService = field(compare=False, repr=False)

    async def run_on_validator(self) -> int:
        records = await self.redis_service.hgetall(f"{HALF_STARTED_STOP_INDEX_PREFIX}{self.executor_id}")
        return len(records)


class HalfStartedStopRetryCheck(Check):
    name = "half_started_stops"
    family = Family.READS
    target_kind = TargetKind.NODE

    def __init__(self, redis_service: RedisService) -> None:
        self.redis_service = redis_service

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadPendingHalfStartedStops(target.executor_id, self.redis_service)]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        count = check_input.readings[ReadPendingHalfStartedStops]
        if count:
            return Decision(Verdict.UNKNOWN, reason="requires_stop_retry", evidence={"pending": count})
        return Decision(Verdict.OK, reason="no_pending_stops")
