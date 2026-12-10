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


def snapshot_node_results(results_by_miner) -> dict:
    # Preserve check outcomes and the fields excluded from JobResult serialization.
    batches = {}
    for hotkey, results in results_by_miner.items():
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
    return batches


def snapshot_wave_attempt(miners, miner_coldkeys, job_block, job_batch_id, all_job_results) -> None:
    try:
        queue_observation("wave_attempt", {
            "attempt_id": wave_attempt_id.get(), "miners": [miner.hotkey for miner in miners], "miner_coldkeys": miner_coldkeys,
            "job_block": job_block, "job_batch_id": job_batch_id, "batches": snapshot_node_results(all_job_results),
        })
    except Exception:
        logger.exception("Could not snapshot wave attempt")


def snapshot_missing_node_results(result_missing, job_batch_id: str) -> None:
    # The wave produced these pod observations after scoring, for rentals absent from the job results.
    try:
        queue_observation("wave_missing_results", {
            "attempt_id": wave_attempt_id.get(), "job_batch_id": job_batch_id,
            "batches": snapshot_node_results(result_missing),
        })
    except Exception:
        logger.exception("Could not snapshot missing node results")
