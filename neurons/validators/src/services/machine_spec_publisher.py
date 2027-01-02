import asyncio
import logging
import time
from datetime import UTC, datetime, timedelta
from weakref import WeakValueDictionary

from core.config import settings
from core.log_message import StructuredLogger
from protocol.vc_protocol.validator_requests import bound_pod_states, chunk_pod_states
from services.check_requests import CheckRequestRecorder
from services.node_check_locks import NodeOfMiner
from services.redis_service import MACHINE_SPEC_CHANNEL, POD_STATES_CHANNEL, RedisService
from services.task.availability import (
    AvailabilityErrorCode,
    is_partial_report,
    list_after_report,
)
from services.task.checks.duplicate_executor import _gpu_uuids
from services.task.models import JobResult
from services.wave_node_results import has_verdict

log = StructuredLogger(logging.getLogger("services.miner_service"))

# rows the wave builds from the miner's answer alone, without checking the node (DAH-6596)
MINER_ANSWER_REASON_CODES = frozenset(
    {AvailabilityErrorCode.EXECUTOR_UNREACHABLE_BY_MINER, AvailabilityErrorCode.RENTED_EXECUTOR_NOT_LISTED}
)


def published_spec(result: JobResult) -> dict | None:
    """The spec as published to the backend: the scrape, or None when the GPU anchor refused the scraped set."""
    return None if result.specs_withheld else result.spec


def _check_started_at(result: JobResult) -> str | None:
    """The one value every report of a node check carries (its spec and each pod-states chunk), so they never differ."""
    return result.check_started_at.isoformat() if result.check_started_at else None


def _looked_at(result: JobResult) -> datetime | None:
    """When the look at the node behind this report began: its check, or the miner's answer that it cannot be reached."""
    if result.failure_reason_code in MINER_ANSWER_REASON_CODES:
        return datetime.now(UTC) - timedelta(seconds=time.monotonic() - result.observed_at)
    return result.check_started_at


def build_machine_spec(
    result: JobResult,
    *,
    miner_hotkey: str,
    miner_coldkey: str,
    netuid: int,
    batch_total: int | None,
    sent_at: float,
    pod_states: list[dict] | None,
) -> dict[str, object]:
    # null: this run holds no image verdict
    tdx_passed: bool | None = result.tdx_attestation_passed
    if tdx_passed and not settings.ENABLE_ATTESTATION_WHITELIST and result.executor_image_report is None:
        tdx_passed = None
    # One executor's Redis message, including unscored reports and explicit null fields.
    return {
        "specs": published_spec(result),
        "miner_hotkey": miner_hotkey,
        "miner_coldkey": miner_coldkey,
        "executor_uuid": result.executor_info.uuid,
        "executor_ip": result.executor_info.address,
        "executor_port": result.executor_info.port,
        "executor_ssh_port": result.executor_info.ssh_port,
        "price_per_gpu": result.executor_info.price_per_gpu,
        "ssh_host_key": (
            result.executor_info.ssh_host_key if result.ssh_host_key_verified else None
        ),
        "score": result.score,
        "synthetic_job_score": result.job_score,
        "job_batch_id": result.job_batch_id,
        "netuid": netuid,
        "scored_at": result.scored_at.isoformat() if result.scored_at else None,
        "incentive": result.incentive if result.incentive is not None else 0.0,
        "incentive_rented": result.incentive_rented,
        "incentive_idle": result.incentive_idle,
        "incentive_source": result.incentive_source,
        "node_state_at_cycle": result.node_state_at_cycle,
        "incentive_formula_version": result.incentive_formula_version,
        "incentive_formula_inputs": result.incentive_formula_inputs,
        "log_status": result.log_status,
        "log_text": result.full_log_text,
        "validation_event": (
            result.validation_event.model_dump(mode="json") if result.validation_event else None
        ),
        # [] means this cycle reported no catalogued zero-incentive reason.
        "incentive_reasons": [
            reason.model_dump(mode="json") for reason in result.zero_incentive_reasons
        ],
        "collateral_deposited": result.collateral_deposited,
        "ssh_pub_keys": result.ssh_pub_keys,
        "attestation_digest": result.attestation_digest,
        "tee_type": result.tee_type,
        "tdx_attestation_passed": tdx_passed,
        "gpu_attestation_passed": result.gpu_attestation_passed,
        "executor_image": result.executor_image_report,
        "sent_at": sent_at,
        "batch_total": batch_total,
        "availability_errors": result.availability_errors,
        # DAH-3338: None when the cycle observed no rented pod and reaped nothing.
        # The spec carries at most the backend's bound; the rest of the list goes
        # in PodStatesReport chunks, or waits for the next cycle.
        "pod_states": pod_states,
        # None when the cycle's probe saw no rented pod with an ssh_port on this node
        "pod_ssh": (
            [observation.model_dump(mode="json") for observation in result.pod_ssh]
            if result.pod_ssh is not None
            else None
        ),
        "host_runtime_fault": result.host_runtime_fault,
        "kernel_gpu_uuids_read": result.kernel_gpu_uuids_read,
        "sysbox_daemon_down": result.sysbox_daemon_down,
        "rented_pod_faults": result.rented_pod_faults,
        "rental_held_failures": [
            event.model_dump(mode="json") for event in result.rental_held_failures
        ],
        "idle_checks_passed": result.idle_checks_passed,
        "check_started_at": _check_started_at(result),
    }


class MachineSpecPublisher:
    def __init__(self, redis_service: RedisService):
        self.redis_service = redis_service
        self.check_requests = CheckRequestRecorder(redis_service)
        # executor uuid -> GPU UUIDs of the spec this process last published for it (empty after a restart)
        self.published_gpu_uuids: dict[str, set[str]] = {}
        # executor uuid (lower case) -> the job_batch_id the express lane last published it under. That cycle has no
        # result of its own for the node, and its observations-only EXECUTOR_RESULT_MISSING would replace the lane's.
        self.express_published: dict[str, str] = {}
        # the same uuid -> the miner hotkey that pass was for: two miners can report one uuid (review 4565706519)
        self.express_published_miner: dict[str, str] = {}
        # the same uuid -> time.monotonic() of that pass: a miner-answer row of the wave built before it is stale
        self.express_passed_at: dict[str, float] = {}
        # DAH-5635: (miner hotkey, executor uuid) -> the availability errors this process's last cycle publish sent for
        # it; two miners can report one uuid, and the backend tells their nodes apart by hotkey (review 4491025362)
        self.cycle_published_availability: dict[tuple[str, str], list[dict]] = {}
        # DAH-8886: JobResult.run_id of the newest delivered check of each node, and of the newest delivered with a score
        self.newest_published_run_id: dict[NodeOfMiner, int] = {}
        self.newest_scored_run_id: dict[NodeOfMiner, int] = {}
        # executors (lower case) that passed their last check, by the last published cycle and the express checks
        # after it; None until the first cycle since start is published
        self.passing_executor_ids: set[str] | None = None
        # one report of a node at a time; a lock nobody holds or waits for is dropped
        self._publish_locks: WeakValueDictionary[NodeOfMiner, asyncio.Lock] = WeakValueDictionary()

    def express_passed(self, executor_uuid: str, job_batch_id: str, miner_hotkey: str) -> bool:
        uuid = str(executor_uuid).lower()
        return (
            self.express_published.get(uuid) == job_batch_id and self.express_published_miner.get(uuid) == miner_hotkey
        )

    def _express_passed_after_miner_answer(self, result: JobResult, miner_hotkey: str) -> bool:
        """A row from the miner's answer (it could not reach the node, or left the rented node out) that the miner gave
        before an express pass of that node under the same cycle id and miner: the pass is newer and stands (DAH-6596)."""
        uuid = str(result.executor_info.uuid).lower()
        return (
            result.failure_reason_code in MINER_ANSWER_REASON_CODES
            and self.express_passed(uuid, result.job_batch_id, miner_hotkey)
            and self.express_passed_at.get(uuid, float("-inf")) > result.observed_at
        )

    def is_outdated(self, result: JobResult, miner_hotkey: str) -> bool:
        # an unscored report of an older check than the backend has, or of one it already has with its score
        node = NodeOfMiner.of(miner_hotkey, result.executor_info.uuid)
        return (
            result.run_id is not None
            and result.scored_at is None
            and (
                result.run_id < self.newest_published_run_id.get(node, 0)
                or result.run_id <= self.newest_scored_run_id.get(node, 0)
            )
        )

    def note_cycle_results(
        self, job_batch_id: str, publication: dict[str, list[JobResult]], withheld_executor_ids: set[str]
    ) -> None:
        # the whole set anew: a node without a result is not passing, one with a withheld result keeps the benefit of the doubt
        passing_executor_ids = set(withheld_executor_ids)
        executor_ids_with_result: set[str] = set()
        for miner_hotkey, results in publication.items():
            for result in results:
                node = NodeOfMiner.of(miner_hotkey, result.executor_info.uuid)
                is_older_than_express_check = self._express_passed_after_miner_answer(result, miner_hotkey) or (
                    result.run_id is not None and result.run_id < self.newest_published_run_id.get(node, 0)
                )
                passed = (
                    node.executor_id in self.express_published
                    if is_older_than_express_check
                    else result.score > 0 or result.job_score > 0
                )
                executor_ids_with_result.add(node.executor_id)
                if passed:
                    passing_executor_ids.add(node.executor_id)
        # an express pass that came after the wave was collected has no row in the cycle
        passing_executor_ids |= {
            executor_id
            for executor_id, batch in self.express_published.items()
            if batch == job_batch_id and executor_id not in executor_ids_with_result
        }
        self.passing_executor_ids = passing_executor_ids

    async def publish_machine_specs(
        self,
        results: list[JobResult],
        miner_hotkey: str,
        miner_coldkey: str,
        *,
        is_whole_miner_batch: bool = True,
        remember_availability: bool = False,
        published_early: bool = False,
        is_express_run: bool = False,
    ):
        """Publish machine specs to compute app connector process.

        `remember_availability` records a partial publish's full availability list (an express run) for the outage
        restore, as the whole batch's is. Any other partial publish with a finding forgets the recorded list: the
        backend merges it, so the copy is stale, and the restore then leaves the stored list alone (review
        4523252162). `published_early` is the early unreachable publish, the one the restore undoes: it keeps it.
        `is_express_run`: a delivered pass is recorded as the express lane's (`express_passed`).

        `is_whole_miner_batch` False leaves `batch_total` unset: the backend's delivery metrics
        (DAH-2792) take a miner's expected spec count from the first spec per (validator,
        job_batch_id, miner), so a spec that is not the miner's whole batch for that id must not
        set it.
        """
        # checked again here: an express pass can land after the wave built the row (review 4582945951)
        results = [result for result in results if not self._express_passed_after_miner_answer(result, miner_hotkey)]
        if not results:
            return

        miner_log = log.bind(miner_hotkey=miner_hotkey)
        batch_log = miner_log.bind(job_batch_id=results[0].job_batch_id, results=len(results))
        if settings.DRY_RUN:
            batch_log.info("DRY_RUN: Skipping publish_machine_specs to compute app")
            return

        batch_log.info("Publishing machine specs to compute app connector process")
        batch_total = len(results) if is_whole_miner_batch else None
        for result in results:
            await self._publish_machine_spec(
                result,
                miner_hotkey,
                miner_coldkey,
                batch_total=batch_total,
                remember_availability=is_whole_miner_batch or remember_availability,
                published_early=published_early,
                is_express_run=is_express_run,
                miner_log=miner_log,
            )

    async def _publish_machine_spec(
        self,
        result: JobResult,
        miner_hotkey: str,
        miner_coldkey: str,
        *,
        batch_total: int | None,
        remember_availability: bool,
        published_early: bool,
        is_express_run: bool,
        miner_log: StructuredLogger,
    ) -> None:
        # one node's report, sent and recorded with no other report of the node in between
        node = NodeOfMiner.of(miner_hotkey, result.executor_info.uuid)
        async with self._publish_locks.setdefault(node, asyncio.Lock()):
            if self._express_passed_after_miner_answer(result, miner_hotkey):
                return
            if batch_total is None and self.is_outdated(result, miner_hotkey):
                miner_log.info(
                    "Report not published: a newer check of the node is already out",
                    executor_uuid=result.executor_info.uuid,
                    job_batch_id=result.job_batch_id,
                )
                return
            try:
                spec = build_machine_spec(
                    result,
                    miner_hotkey=miner_hotkey,
                    miner_coldkey=miner_coldkey,
                    netuid=settings.BITTENSOR_NETUID,
                    batch_total=batch_total,
                    sent_at=time.time(),
                    pod_states=self._pod_states_capped_for_spec(result, miner_log),
                )
                receivers = await self.redis_service.publish(MACHINE_SPEC_CHANNEL, spec)
            except Exception as e:
                miner_log.error(
                    f"Error publishing machine specs of {miner_hotkey} to compute app connector process",
                    error=str(e),
                    exc_info=True,
                )
                return
            newest_published_run_id = self.newest_published_run_id.get(node, 0)
            # a run whose session was lost has only findings: a full check from before it is still news
            if receivers and result.run_id is not None and not result.session_lost_in_port_check:
                self.newest_published_run_id[node] = max(result.run_id, newest_published_run_id)
                if result.scored_at is not None:
                    self.newest_scored_run_id[node] = max(result.run_id, self.newest_scored_run_id.get(node, 0))
            if result.run_id is not None and result.run_id < newest_published_run_id:
                # the backend keeps the newer check, and so does the state below
                await self._publish_pod_states_report(result, miner_hotkey=miner_hotkey, miner_log=miner_log)
                return
            if receivers and has_verdict(result) and (looked_at := _looked_at(result)) is not None:
                self.check_requests.close_answered(
                    result, miner_hotkey=miner_hotkey, looked_at=looked_at, is_express_run=is_express_run
                )
            if receivers and is_express_run and (result.score > 0 or result.job_score > 0):
                # Only a pass has the pod check billing needs; a failed or lost run leaves the cycle's
                # result-missing fallback in place (review 4558671509).
                self.express_published[node.executor_id] = result.job_batch_id
                self.express_published_miner[node.executor_id] = miner_hotkey
                self.express_passed_at[node.executor_id] = time.monotonic()
                if self.passing_executor_ids is not None:
                    self.passing_executor_ids.add(node.executor_id)
            elif receivers and is_express_run and self.passing_executor_ids is not None:
                self.passing_executor_ids.discard(node.executor_id)
            # review 4510532986: recorded only once published, so a failed publish leaves the backend's list in place
            published_key = (miner_hotkey, node.executor_id)
            if remember_availability and result.availability_errors is not None:
                after = list_after_report(
                    result.availability_errors,
                    self.cycle_published_availability.get(published_key),
                    is_partial_report(result),
                    # the backend's own rule (worker.py)
                    image_read=bool(
                        spec["executor_image"].get("observed_digest")
                        if spec["executor_image"]
                        else spec["tdx_attestation_passed"]
                    ),
                )
                if receivers and after is not None:
                    # what the backend now holds, not only what was sent: a partial report leaves the codes it lacks
                    self.cycle_published_availability[published_key] = after
                else:
                    # review 4523252153: no connector listening, or a partial report on a list this process never
                    # published, so the backend's list is unknown
                    # shortcut: a receiver is not a backend ack; restore from backend state if one is ever exposed
                    self.cycle_published_availability.pop(published_key, None)
            elif result.availability_errors and not published_early:
                self.cycle_published_availability.pop(published_key, None)
            # only a passed spec moves the backend to these UUIDs; a failed one must not hide the recovery
            # a withheld spec sent no cards, so the backend did not move to these UUIDs
            if receivers and result.is_successful and not result.specs_withheld and (gpu_uuids := _gpu_uuids(result)):
                self.published_gpu_uuids[node.executor_id] = set(gpu_uuids)
            await self._publish_pod_states_report(result, miner_hotkey=miner_hotkey, miner_log=miner_log)

    @staticmethod
    def _pod_states_capped_for_spec(
        result: JobResult, miner_log: StructuredLogger
    ) -> list[dict] | None:
        if result.pod_states is None:
            return None
        bounded = bound_pod_states(result.pod_states)
        if len(bounded) < len(result.pod_states):
            miner_log.warning(
                "pod_states over the spec's bound; every state goes in the PodStatesReport chunks",
                executor_uuid=result.executor_info.uuid,
                pod_states=len(result.pod_states),
                in_spec=len(bounded),
            )
        return [state.model_dump(mode="json") for state in bounded]

    async def publish_pod_states(self, result: JobResult, miner_hotkey: str) -> None:
        """DAH-7816: what a run with no verdict (withheld, or held for the cycle end) observed of its pods still goes
        out, in the PodStatesReport alone: no spec, so no verdict is published, and the backend still learns a
        container it is deleting is gone."""
        await self._publish_pod_states_report(
            result, miner_hotkey=miner_hotkey, miner_log=log.bind(miner_hotkey=miner_hotkey)
        )

    async def _publish_pod_states_report(
        self, result: JobResult, *, miner_hotkey: str, miner_log: StructuredLogger
    ) -> None:
        """DAH-3338: every state of the cycle, in chunks of POD_STATES_MAX_ITEMS, right after the spec.

        The chunks carry what the spec carries and what did not fit it; the backend's write is
        idempotent, so the overlap changes nothing. A publish that fails loses that chunk for this
        cycle only: a reaped id is re-sent from its queue, an observed state is observed again.
        """
        if not result.pod_states:
            return
        chunks = chunk_pod_states(result.pod_states)
        for index, chunk in enumerate(chunks):
            try:
                await self.redis_service.publish(
                    POD_STATES_CHANNEL,
                    {
                        "miner_hotkey": miner_hotkey,
                        "executor_uuid": result.executor_info.uuid,
                        "job_batch_id": result.job_batch_id,
                        "chunk_index": index,
                        "chunk_total": len(chunks),
                        "pod_states": [state.model_dump(mode="json") for state in chunk],
                        "check_started_at": _check_started_at(result),
                        "sent_at": time.time(),
                    },
                )
            except Exception as e:
                miner_log.error(
                    "Error publishing pod states report chunk to compute app connector process",
                    executor_uuid=result.executor_info.uuid,
                    chunk_index=index,
                    chunk_total=len(chunks),
                    error=str(e),
                    exc_info=True,
                )
