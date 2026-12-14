import asyncio
import dataclasses
import logging

import bittensor
from payload_models.payloads import MinerJobRequestPayload

from core.config import settings
from core.express_lane import CycleInputs
from core.utils import _m, get_extra_info
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.executor_rollout import WithheldVerdict
from services.miner_service import MinerService
from services.task.models import JobResult

logger = logging.getLogger("core.validator")


@dataclasses.dataclass(frozen=True)
class WaveStart:
    """What a cycle starts its wave with: the miners it asks, the inputs they get and the rented list it read."""

    miners: list[bittensor.NeuronInfo]
    rented_executors: RentedExecutorsResponse
    inputs: CycleInputs
    started_at: float
    cpu_started_at: float


@dataclasses.dataclass
class WaveResults:
    """The miners' answers collected before the cycle's wait ran out, by miner hotkey."""

    results_by_hotkey: dict[str, list[JobResult]]
    coldkeys: dict[str, str | None]
    timed_out_miners: int


@dataclasses.dataclass(frozen=True)
class SettledWave:
    """The wave's results after the cycle-end carries, the duplicate pass and the rollout withhold."""

    results_by_hotkey: dict[str, list[JobResult]]
    withheld_results: list[WithheldVerdict]
    total_gpu_model_count_map: dict
    would_credit: list[tuple[str, JobResult, dict]]


class MinerWave:
    def __init__(self, miner_service: MinerService, default_extra: dict) -> None:
        self.miner_service = miner_service
        self.default_extra = default_extra
        # DAH-6951: the wave's early unreachable publishes, run off the miner jobs' path
        self.early_publishes: set[asyncio.Task] = set()

    def launch_jobs(self, start: WaveStart) -> dict[asyncio.Task, str]:
        # one job per miner, keyed to the miner's hotkey for the timeout and no-result logs
        return {
            asyncio.create_task(
                self.request_wave_job(
                    payload=MinerJobRequestPayload(
                        job_batch_id=start.inputs.job_batch_id,
                        miner_hotkey=miner.hotkey,
                        miner_coldkey=miner.coldkey,
                        miner_address=miner.axon_info.ip,
                        miner_port=miner.axon_info.port,
                    ),
                    encrypted_files=start.inputs.encrypted_files,
                    rented_data=start.rented_executors,
                    default_docker_image_digests=start.inputs.default_image_digests,
                    executor_image_snapshot=start.inputs.executor_image_snapshot,
                )
            ): miner.hotkey
            for miner in start.miners
        }

    async def collect_results(self, jobs: dict[asyncio.Task, str], job_batch_id: str) -> WaveResults:
        # the miners' answers that came in before the cycle's wait ran out; the rest are cancelled
        wave = WaveResults(results_by_hotkey={}, coldkeys={}, timed_out_miners=0)

        # asyncio.wait rejects an empty set.
        if jobs:
            done, pending = await asyncio.wait(list(jobs), timeout=settings.JOB_TIME_OUT - 50)
        else:
            done, pending = set(), set()

        for task in done:
            self._record_job_result(task, jobs[task], job_batch_id, wave)

        for task in pending:
            extra = {**self.default_extra, "miner_hotkey": jobs[task], "job_batch_id": job_batch_id}
            logger.error(_m("[sync] Job_Timeout", extra=get_extra_info(extra)))
            task.cancel()
        wave.timed_out_miners = len(pending)

        # DAH-6951: no early publish may land after the cycle publishes its final results.
        await self.stop_early_publishes()
        return wave

    def _record_job_result(
        self, task: asyncio.Task, miner_hotkey: str, job_batch_id: str, wave: WaveResults
    ) -> None:
        # A missing or failed reply must leave the other miners' results intact.
        try:
            reply = task.result()
            if not reply:
                extra = {**self.default_extra, "miner_hotkey": miner_hotkey, "job_batch_id": job_batch_id}
                logger.error(_m("[sync] No_Job_Result", extra=get_extra_info(extra)))
                return

            miner_hotkey = reply.get("miner_hotkey")
            job_results: list[JobResult] = reply.get("results", [])
            extra = {**self.default_extra, "miner_hotkey": miner_hotkey, "results": len(job_results)}
            logger.info(_m("[sync] Job_Result", extra=get_extra_info(extra)))
            wave.results_by_hotkey[miner_hotkey] = job_results
            wave.coldkeys[miner_hotkey] = reply.get("miner_coldkey")
        except Exception as exc:
            extra = {**self.default_extra, "job_batch_id": job_batch_id, "error": str(exc)}
            logger.error(_m("[sync] Error processing job result", extra=get_extra_info(extra)))

    async def request_wave_job(self, **kwargs) -> dict | None:
        """One miner's wave request; its new executors that passed are listed now, and its unrented nodes that
        failed with an availability error are hidden now (DAH-5635), not at the cycle's end."""
        job = await self.miner_service.request_job_to_miner(**kwargs, hold_rollout_resets=True)
        await self.miner_service.publish_new_executors_at_pass(job)
        # DAH-6951: off the job's path: its registry read must not hold the job's results past the cycle's wait
        publish = asyncio.create_task(self.miner_service.publish_unreachable_early(job))
        self.early_publishes.add(publish)
        publish.add_done_callback(self.early_publishes.discard)
        return job

    async def stop_early_publishes(self) -> None:
        for publish in self.early_publishes:
            publish.cancel()
        await asyncio.gather(*self.early_publishes, return_exceptions=True)
