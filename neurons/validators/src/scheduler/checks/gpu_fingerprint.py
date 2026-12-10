from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.commands.verified_gpu_inventory import ReadVerifiedGpuInventory
from scheduler.targets import Node
from services.redis_service import RedisService
from services.task.checks.gpu_fingerprint import full_set_changed, split_uuids


class GpuFingerprintCheck(Check):
    name = "gpu_fingerprint"
    family = Family.READS
    target_kind = TargetKind.NODE

    def __init__(self, redis_service: RedisService) -> None:
        self.redis_service = redis_service

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs(), ReadVerifiedGpuInventory(
            target.miner_hotkey, target.executor_id, target.listed_owner_hotkey, self.redis_service,
        )]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # The verified registration and the card identifiers returned by the current machine read.
        previous = split_uuids(check_input.readings[ReadVerifiedGpuInventory].gpu_uuids or "")
        current = split_uuids(check_input.readings[ReadMachineSpecs].gpu_uuids)
        evidence = {"previous": previous, "current": current}
        if not current:
            return Decision(Verdict.UNKNOWN, reason="unread_inventory", evidence=evidence)
        if previous and previous != current and not full_set_changed(previous, current):
            return Decision(Verdict.FAILED, reason="gpu_set_changed", evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
