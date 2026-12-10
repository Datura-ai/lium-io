from dataclasses import dataclass
from typing import Any

from scheduler.commands.base import Command, FollowUpCommand, NodeCommand
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from services.collateral_status import CollateralStatus, get_collateral_status_reader


@dataclass(frozen=True)
class ReadCollateralStatus(FollowUpCommand):
    miner_hotkey: str
    executor_id: str

    def get_needed_node_commands(self) -> list[NodeCommand]:
        return [ReadMachineSpecs()]

    async def run_after_node_readings(self, readings_by_command: dict[Command, Any]) -> CollateralStatus:
        # the scraped GPU model and count, priced against what the contract holds for this executor;
        # a read our side could not make comes back as `read_failed`, not as an exception
        machine_specs: MachineSpecsReading = readings_by_command[ReadMachineSpecs()]
        gpu_model = machine_specs.gpu_details[0].get("name") if machine_specs.gpu_details else None
        collateral_status, _is_from_cache = await get_collateral_status_reader().status(
            miner_hotkey=self.miner_hotkey,
            executor_uuid=self.executor_id,
            gpu_model=gpu_model,
            gpu_count=machine_specs.gpu_count,
        )
        return collateral_status
