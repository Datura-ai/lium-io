from dataclasses import dataclass, field
from typing import Any

from scheduler.commands.base import Command, FollowUpCommand, NodeCommand
from scheduler.commands.machine_specs import ReadMachineSpecs
from services.gpu_power_limit import GpuPowerRestoreReadResult, read_gpu_power_restore_records
from services.redis_service import RedisService


@dataclass(frozen=True)
class ReadGpuPowerRestoreRecords(FollowUpCommand):
    executor_id: str
    redis_service: RedisService = field(compare=False, repr=False)

    def get_needed_node_commands(self) -> list[NodeCommand]:
        return [ReadMachineSpecs()]

    async def run_after_node_readings(self, readings_by_command: dict[Command, Any]) -> GpuPowerRestoreReadResult:
        # The lookup uses the actual cards on this registration. The stored pre-cap limit is separate from the live watts.
        cards = readings_by_command[ReadMachineSpecs()].gpu_details
        uuids = list(dict.fromkeys(card["uuid"] for card in cards if isinstance(card.get("uuid"), str) and card["uuid"]))
        return await read_gpu_power_restore_records(
            self.redis_service, uuids, log_extra={"executor_uuid": self.executor_id}, require_complete=True,
        )
