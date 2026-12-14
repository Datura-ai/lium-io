import dataclasses
import logging

import redis.exceptions

from core.utils import _m, get_extra_info
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.default_docker_image_digest_service import (
    fetch_executor_image_digest,
)
from services.executor_image_policy import (
    ExpectedImageSnapshot,
    normalize_sha256_digest,
)
from services.executor_rollout import (
    ROLLOUT_GRACE,
    ExecutorRolloutTracker,
    RolloutWindow,
    WithheldVerdict,
    rollout_grace_reason,
    withhold_rental_change_verdicts,
    withhold_renter_gpu_reset_verdicts,
    withhold_rollout_verdicts,
    withhold_session_lost_verdicts,
)
from services.redis_service import ReadChanged
from services.task.availability import RunningOutageTally
from services.task.models import VALIDATOR_REDIS_UNAVAILABLE
from services.task_service import JobResult, TaskService

logger = logging.getLogger("core.validator")


def snapshot_with_rollout_digests(
    snapshot: ExpectedImageSnapshot, rollout_window: RolloutWindow, job_block: int
) -> ExpectedImageSnapshot:
    # the expected image snapshot that also accepts the digests a rollout still in progress leaves on nodes
    if rollout_window.previous_reads_current(job_block):
        # DAH-6560: no OUTDATED mark for the release Watchtower is still rolling out (8 cycles;
        # the verdict-withholding window above stays at its own 2-cycle cap)
        snapshot = dataclasses.replace(
            snapshot,
            rollout_previous_digest=normalize_sha256_digest(rollout_window.previous_digest),
        )
    earlier = rollout_window.earlier_reading_current(job_block)
    if earlier:
        snapshot = dataclasses.replace(
            snapshot,
            rollout_earlier_digests=tuple(filter(None, map(normalize_sha256_digest, earlier))),
        )
    return snapshot


class WaveRollout:
    def __init__(self, tracker: ExecutorRolloutTracker, task_service: TaskService, default_extra: dict):
        self.tracker = tracker
        self.task_service = task_service
        self.default_extra = default_extra

    async def fetch_executor_digest_or_none(self) -> str | None:
        """The registry digest of EXECUTOR_IMAGE_REF, or None when it cannot be read.

        None makes the image check skip this cycle and (DAH-3405) leaves the rollout window as it
        was. Called at cycle start and, since DAH-3405, once more at cycle end; each call is a
        token GET and a manifest HEAD against Docker Hub, each with a 30-s timeout.
        """
        try:
            return await fetch_executor_image_digest()
        except Exception as exc:
            logger.error(
                _m(
                    "[sync] executor image digest fetch failed; image check skips this cycle and "
                    "the rollout window is left as it was",
                    extra=get_extra_info({**self.default_extra, "error": str(exc)}),
                ),
            )
            return None

    async def observe_executor_rollout(
        self,
        executor_digest: str | None,
        job_block: int,
        fallback: RolloutWindow | None = None,
    ) -> RolloutWindow:
        """DAH-3405: tell the tracker what the registry says now, in cycle `job_block`.

        Called at cycle start (a push between cycles) and again at cycle end (a push during the
        cycle — the 11 Sep case) with the start's window as `fallback`. When Redis fails the
        cycle keeps what it already knew; without that, it behaves as before this change: every
        failure is a verdict.
        """
        try:
            return await self.tracker.observe(executor_digest, job_block)
        except Exception as exc:
            logger.error(
                _m(
                    "[rollout-grace] rollout state unreadable; "
                    + ("the window seen at cycle start stands" if fallback else "every verdict stands this cycle"),
                    extra=get_extra_info({**self.default_extra, "error": str(exc)}),
                ),
            )
            if fallback is not None:
                return fallback
            return RolloutWindow(
                digest=executor_digest,
                previous_digest=None,
                started_at=None,
                opened_job_block=None,
                cycles_seen=0,
                grace_cycles=0,
            )

    async def withhold_verdicts_for_rollout(
        self,
        all_job_results: dict[str, list[JobResult]],
        job_block: int,
        job_batch_id: str,
        window: RolloutWindow,
        rented_at_start: RentedExecutorsResponse | None = None,
        rented_at_end: RentedExecutorsResponse | None = None,
        tally: RunningOutageTally | None = None,
    ) -> tuple[dict[str, list[JobResult]], list[WithheldVerdict]]:
        # Use the same cycle-end window as the rental-change carry, including a mid-cycle rollout.
        standing, withheld_results = withhold_rollout_verdicts(all_job_results, window, job_block)
        await self.record_withheld_verdicts(window, withheld_results, job_batch_id, job_block)
        # decided with the window that withholds the verdicts, before anything of this cycle is published
        await self.send_held_verified_job_resets(job_batch_id, window, job_block)
        standing, held_for_gpu_reset = withhold_renter_gpu_reset_verdicts(standing)
        standing, session_lost = withhold_session_lost_verdicts(standing)
        rental_changed = []
        if rented_at_start is not None:
            standing, rental_changed = await withhold_rental_change_verdicts(
                standing, rented_at_start, rented_at_end, self.tracker.redis_service, tally.published_early if tally else set()
            )
        return standing, withheld_results + held_for_gpu_reset + session_lost + rental_changed

    async def send_held_verified_job_resets(self, job_batch_id: str, window: RolloutWindow, job_block: int) -> None:
        """DAH-3405: decide every verified-job reset cycle `job_batch_id`'s wave runs held back: a reset is dropped
        when the rollout window withholds its own result (rollout_grace_reason), and sent otherwise. Each result is
        judged on itself, whether or not it reached the cycle end (a miner job cancelled at the wait timeout, a
        session-lost verdict): what would withhold its verdict drops its reset, nothing else does. A run that raised
        after holding its reset is judged on its error result. A reset Redis cannot take (a connection or timeout
        error, or a watched write whose keys kept changing past its retries) makes its run VALIDATOR_REDIS_UNAVAILABLE,
        as the same error did at base: the next withhold step takes
        that verdict out of the cycle, so the node is neither scored nor published without its reset, and the next
        cycle checks it again. Any other error ends the run as base's generic pipeline error did."""
        for held in self.task_service.take_held_resets(job_batch_id):
            if held.result is not None and rollout_grace_reason(held.result, window, job_block) is not None:
                continue
            try:
                # reconciled with the record as it is now, in one transaction: a later pass of the node this cycle
                # may have written it, an express pass may write it meanwhile (DAH-6951)
                await self.tracker.redis_service.clear_verified_job_info(**held.reset, held=True)
            except Exception as exc:
                if held.result is not None:
                    if isinstance(exc, (redis.exceptions.ConnectionError, redis.exceptions.TimeoutError, ReadChanged)):
                        held.result.failure_reason_code = VALIDATOR_REDIS_UNAVAILABLE
                        held.result.availability_errors = None
                    else:
                        # any other error ends the run as base's generic pipeline error did: scored, not withheld
                        held.result.failure_reason_code = None
                        held.result.availability_errors = []
                        held.result.log_status = "error"
                logger.error(
                    _m(
                        "[rollout-grace] could not send a held verified-job reset",
                        extra=get_extra_info(
                            {**self.default_extra, "executor_uuid": held.executor_id, "error": str(exc)}
                        ),
                    ),
                )

    async def record_withheld_verdicts(
        self,
        window: RolloutWindow,
        withheld_results: list[WithheldVerdict],
        job_batch_id: str,
        job_block: int,
    ) -> None:
        """DAH-3405: one line per cycle inside the window, and the window's running total."""
        if not window.covers(job_block):
            return
        withheld_count = len(withheld_results)
        logger.warning(
            _m(
                "[rollout-grace] cycle inside the executor image rollout window",
                extra=get_extra_info(
                    {
                        **self.default_extra,
                        "outcome": ROLLOUT_GRACE,
                        "job_batch_id": job_batch_id,
                        "job_block": job_block,
                        "withheld_executors": withheld_count,
                        **window.as_extra(),
                    }
                ),
            ),
        )
        try:
            await self.tracker.record_withheld(withheld_count)
        except Exception as exc:
            logger.error(
                _m(
                    "[rollout-grace] could not record the withheld count",
                    extra=get_extra_info({**self.default_extra, "error": str(exc)}),
                ),
            )
