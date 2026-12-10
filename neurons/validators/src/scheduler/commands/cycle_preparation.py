from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from scheduler.commands.base import ValidatorCommand
from services.executor_image_policy import ExpectedImageSnapshot

if TYPE_CHECKING:
    from core.express_lane import CycleInputs


@dataclass(frozen=True)
class CyclePreparation:
    job_block: int
    image_policy: ExpectedImageSnapshot | None
    has_scrape_source: bool
    has_upload_directory: bool


@dataclass(frozen=True)
class ReadCyclePreparation(ValidatorCommand):
    cycle_inputs: Callable[[], CycleInputs | None]

    def cycle_identity(self) -> dict | None:
        # A forced cycle may prepare new inputs on the same chain block.
        cycle = self.cycle_inputs()
        if cycle is None or cycle.job_block is None:
            return None
        return {"job_block": cycle.job_block, "job_batch_id": cycle.job_batch_id, "started_at": cycle.started_at}

    async def run_on_validator(self) -> CyclePreparation | None:
        # Only policy and asset presence leave the validator's cycle inputs.
        cycle = self.cycle_inputs()
        if cycle is None or cycle.job_block is None:
            return None
        return CyclePreparation(cycle.job_block, cycle.executor_image_snapshot,
                                bool(cycle.encrypted_files.machine_scrape_source), bool(cycle.encrypted_files.tmp_directory))
