import asyncio
import logging
from contextvars import ContextVar

from pydantic_core import to_jsonable_python

from daos.base import BaseDao
from models.validation_observation import ValidationObservation

logger = logging.getLogger(__name__)
wave_attempt_id: ContextVar[str | None] = ContextVar("wave_attempt_id", default=None)
scheduler_pass_id: ContextVar[str | None] = ContextVar("scheduler_pass_id", default=None)
pending_writes: set[asyncio.Task] = set()


async def save_observation(observation: ValidationObservation) -> None:
    try:
        async with asyncio.timeout(10), BaseDao().get_session() as session:
            session.add(observation)
    except Exception:
        logger.exception("Could not save validation observation")


def queue_observation(source: str, payload: dict) -> None:
    # Freeze mutable values before the wave scores or reuses them.
    try:
        observation = ValidationObservation(source=source, payload=to_jsonable_python(payload))
        task = asyncio.create_task(save_observation(observation))
        pending_writes.add(task)
        task.add_done_callback(pending_writes.discard)
    except Exception:
        logger.exception("Could not snapshot validation observation")


def snapshot_wave_attempt(miners, miner_coldkeys, job_block, job_batch_id, all_job_results) -> None:
    try:
        batches = {}
        for hotkey, results in all_job_results.items():
            batches[hotkey] = []
            for result in results:
                snapshot = result.model_dump(mode="json")
                for name in (
                    "duplicate_kept_by", "duplicate_shares_kept_row", "observed_at",
                    "carried_for_renter_gpu_reset", "carried_for_rental_change", "session_lost_in_port_check",
                    "incentive_logs", "zero_incentive_reasons", "_mixed_formula_inputs",
                ):
                    snapshot[name] = getattr(result, name)
                batches[hotkey].append({"result": snapshot, "checks": result._wave_checks})
        queue_observation("wave_attempt", {
            "attempt_id": wave_attempt_id.get(), "miners": [miner.hotkey for miner in miners], "miner_coldkeys": miner_coldkeys,
            "job_block": job_block, "job_batch_id": job_batch_id, "batches": batches,
        })
    except Exception:
        logger.exception("Could not snapshot wave attempt")
