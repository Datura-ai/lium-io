from dataclasses import dataclass, field

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command, ValidatorCommand
from scheduler.targets import Node
from services.const import DEFAULT_JOB_OWNER_LIUM
from services.redis_service import RedisService, sshd_bootstrap_failed_key
from services.task.messages import SshdBootstrapMessages


@dataclass(frozen=True)
class ReadSshdBootstrapFailure(ValidatorCommand):
    miner_hotkey: str
    executor_id: str
    redis_service: RedisService = field(compare=False, repr=False)

    async def run_on_validator(self) -> bool:
        return bool(await self.redis_service.get(sshd_bootstrap_failed_key(self.miner_hotkey, self.executor_id)))


class SshdBootstrapCheck(Check):
    name = "sshd_bootstrap"
    family = Family.READS
    target_kind = TargetKind.NODE

    def __init__(self, redis_service: RedisService) -> None:
        self.redis_service = redis_service

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadSshdBootstrapFailure(target.miner_hotkey, target.executor_id, self.redis_service)]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # A live tenant skips the filler probe. An earlier failure alone cannot prove the current state.
        node, backend = check_input.target, check_input.backend_data
        if node.rental_registration_conflict or node.rental_snapshot_at is None:
            return Decision(Verdict.UNKNOWN, reason="rental_ownership_unconfirmed")
        if node.is_rented and node.rental_pod_ids:
            return Decision(Verdict.OK, reason=SshdBootstrapMessages.OK.reason)
        if check_input.readings[ReadSshdBootstrapFailure]:
            return Decision(Verdict.UNKNOWN, reason="requires_bootstrap_reprobe", evidence={"failure_recorded": True})
        if backend.filler_containers is None or (backend.default_job_owner == DEFAULT_JOB_OWNER_LIUM and backend.filler_containers):
            return Decision(Verdict.UNKNOWN, reason="requires_filler_check")
        return Decision(Verdict.OK, reason=SshdBootstrapMessages.OK.reason)
