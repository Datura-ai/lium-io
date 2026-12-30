import asyncio
import dataclasses
import logging

import bittensor
from payload_models.payloads import MinerJobRequestPayload

from core.config import settings
from core.express_lane import CycleInputs
from core.log_message import StructuredLogger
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
        self.log = StructuredLogger(logger, default_extra)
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

    async def collect_results(self, jobs: dict[asyncio.Task, str], start: WaveStart) -> WaveResults:
        # the miners' answers that came in before the cycle's wait ran out; the rest are cancelled
        job_batch_id = start.inputs.job_batch_id
        wave = WaveResults(results_by_hotkey={}, coldkeys={}, timed_out_miners=0)

        # asyncio.wait rejects an empty set.
        if jobs:
            done, pending = await asyncio.wait(list(jobs), timeout=settings.JOB_TIME_OUT - 50)
        else:
            done, pending = set(), set()

        for task in done:
            self._record_job_result(task, jobs[task], job_batch_id, wave)

        for task in pending:
            self.log.error("[sync] Job_Timeout", miner_hotkey=jobs[task], job_batch_id=job_batch_id)
            task.cancel()
        wave.timed_out_miners = len(pending)

        # DAH-8886: closed in the same step it is read in, so an express check that ends later is the next cycle's
        self.miner_service.wave_results.close()
        for miner in start.miners:
            wave_rows = wave.results_by_hotkey.get(miner.hotkey, [])
            newest_rows = self.miner_service.wave_results.with_newer_express_results(miner.hotkey, wave_rows)
            if newest_rows:
                wave.results_by_hotkey[miner.hotkey] = newest_rows
                wave.coldkeys[miner.hotkey] = wave.coldkeys.get(miner.hotkey) or miner.coldkey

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
                self.log.error(
                    "[sync] No_Job_Result", miner_hotkey=miner_hotkey, job_batch_id=job_batch_id
                )
                return

            miner_hotkey = reply.get("miner_hotkey")
            job_results: list[JobResult] = reply.get("results", [])
            self.log.info("[sync] Job_Result", miner_hotkey=miner_hotkey, results=len(job_results))
            wave.results_by_hotkey[miner_hotkey] = job_results
            wave.coldkeys[miner_hotkey] = reply.get("miner_coldkey")
        except Exception as exc:
            self.log.error("[sync] Error processing job result", job_batch_id=job_batch_id, error=str(exc))

    async def request_wave_job(self, **kwargs) -> dict | None:
        """One miner's wave request; its new executors that passed are listed now, and its unrented nodes that
        failed with an availability error are hidden now (DAH-5635), not at the cycle's end."""
        job = await self.miner_service.request_job_to_miner(**kwargs, hold_rollout_resets=True)
        # DAH-6951: off the job's path: a slow Redis or registry must not hold the job's results past the cycle's wait
        publish = asyncio.create_task(self._publish_early(job))
        self.early_publishes.add(publish)
        publish.add_done_callback(self.early_publishes.discard)
        return job

    async def _publish_early(self, job: dict | None) -> None:
        await self.miner_service.publish_gpu_set_changes(job)
        await self.miner_service.publish_new_executors_at_pass(job)
        await self.miner_service.publish_unreachable_early(job)

    async def stop_early_publishes(self) -> None:
        for publish in self.early_publishes:
            publish.cancel()
        await asyncio.gather(*self.early_publishes, return_exceptions=True)
