import json
from dataclasses import dataclass, field
from typing import Any

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command, FollowUpCommand, NodeCommand
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.targets import Node
from services.gpu_clocks import CLOCK_LOCK_KEY_PREFIX
from services.redis_service import RedisService
from services.task.checks.gpu_clock_lock import is_stale_clock_lock


@dataclass(frozen=True)
class ReadGpuClockLocks(FollowUpCommand):
    redis_service: RedisService = field(compare=False, repr=False)

    def get_needed_node_commands(self) -> list[NodeCommand]:
        return [ReadMachineSpecs()]

    async def run_after_node_readings(self, readings_by_command: dict[Command, Any]) -> dict[str, dict]:
        # Read only the records belonging to the cards in this machine observation.
        card_locks = {}
        for gpu in readings_by_command[ReadMachineSpecs()].gpu_details:
            if gpu_uuid := gpu.get("uuid"):
                raw = await self.redis_service.get(f"{CLOCK_LOCK_KEY_PREFIX}{gpu_uuid}")
                if raw is not None:
                    card_locks[gpu_uuid] = json.loads(raw)
        return card_locks


class GpuClockLockCheck(Check):
    name = "gpu_clock_lock"
    family = Family.READS
    target_kind = TargetKind.IDLE_NODE

    def __init__(self, redis_service: RedisService) -> None:
        self.redis_service = redis_service

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs(), ReadGpuClockLocks(self.redis_service)]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        cards = check_input.readings[ReadMachineSpecs].gpu_details
        if not cards or any(not card.get("uuid") for card in cards):
            return Decision(Verdict.UNKNOWN, reason="incomplete_inventory")
        locks = check_input.readings[ReadGpuClockLocks]
        stale = [uuid for uuid, record in locks.items()
                 if is_stale_clock_lock(record, check_input.target.rental_pod_ids, check_input.checked_at)]
        if stale:
            return Decision(Verdict.UNKNOWN, reason="requires_clock_reset", evidence={"gpu_uuids": stale})
        return Decision(Verdict.OK, evidence={"observed_gpu_count": len(cards)})
