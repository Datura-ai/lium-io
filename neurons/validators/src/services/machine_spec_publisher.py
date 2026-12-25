import asyncio
import logging
import time
from weakref import WeakValueDictionary

from core.config import settings
from core.log_message import StructuredLogger
from protocol.vc_protocol.validator_requests import bound_pod_states, chunk_pod_states
from services.node_check_locks import NodeOfMiner
from services.redis_service import MACHINE_SPEC_CHANNEL, POD_STATES_CHANNEL, RedisService
from services.task.availability import (
    AvailabilityErrorCode,
    is_partial_report,
    list_after_report,
)
from services.task.checks.duplicate_executor import _gpu_uuids
from services.task.models import JobResult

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
        "tdx_attestation_passed": result.tdx_attestation_passed,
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
        # DAH-8886: the newest check of each node this process published (JobResult.run_id); a report of an older
        # check is stale
        self.newest_published_run_id: dict[NodeOfMiner, int] = {}
        self.newest_scored_run_id: dict[NodeOfMiner, int] = {}
        # one report of a node at a time: its freshness is read, it is sent and recorded with nothing in between;
        # a lock nobody holds or waits for is dropped
        self._publish_lock_by_node: WeakValueDictionary[NodeOfMiner, asyncio.Lock] = WeakValueDictionary()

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

    async def publish_machine_specs(
        self,
        results: list[JobResult],
        miner_hotkey: str,
        miner_coldkey: str,
        *,
        is_whole_miner_batch: bool = True,
        remember_availability: bool = False,
        published_early: bool = False,
        is_express_lane_run: bool = False,
    ):
        """Publish machine specs to compute app connector process.

        `is_express_lane_run` (DAH-8886): a pass that went out is recorded as the express lane's (`express_passed`),
        under the node's publish lock, so no miner-answer row of the wave slips between the send and the record.

        `remember_availability` records a partial publish's full availability list (an express run) for the outage
        restore, as the whole batch's is. Any other partial publish with a finding forgets the recorded list: the
        backend merges it, so the copy is stale, and the restore then leaves the stored list alone (review
        4523252162). `published_early` is the early unreachable publish, the one the restore undoes: it keeps it.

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
        for result in results:
            node = NodeOfMiner.of(miner_hotkey, result.executor_info.uuid)
            publish_lock = self._publish_lock_by_node.setdefault(node, asyncio.Lock())
            async with publish_lock:
                await self._publish_machine_spec_of_node(
                    result,
                    node,
                    miner_coldkey,
                    batch_total=len(results) if is_whole_miner_batch else None,
                    remember_availability=remember_availability,
                    published_early=published_early,
                    is_express_lane_run=is_express_lane_run,
                    miner_log=miner_log,
                )

    def _is_from_older_check_than_published(self, result: JobResult, node: NodeOfMiner) -> bool:
        # a row built without checking the node (the miner's answer, a missing result) has no run and is never older
        newest_published_run_id = self.newest_published_run_id.get(node)
        return (
            result.run_id is not None
            and newest_published_run_id is not None
            and result.run_id < newest_published_run_id
        )

    def _is_unscored_report_of_an_already_scored_check(self, result: JobResult, node: NodeOfMiner) -> bool:
        # the cycle's scored copy of this run (or of a later one) is out: an early report after it would undo it
        newest_scored_run_id = self.newest_scored_run_id.get(node)
        return (
            result.run_id is not None
            and result.scored_at is None
            and newest_scored_run_id is not None
            and result.run_id <= newest_scored_run_id
        )

    async def _publish_machine_spec_of_node(
        self,
        result: JobResult,
        node: NodeOfMiner,
        miner_coldkey: str,
        *,
        batch_total: int | None,
        remember_availability: bool,
        published_early: bool,
        is_express_lane_run: bool,
        miner_log: StructuredLogger,
    ) -> None:
        # one node's report; an unscored one of an older check is not sent, a scored one is sent but not recorded
        miner_hotkey = node.miner_hotkey
        is_whole_miner_batch = batch_total is not None
        if self._express_passed_after_miner_answer(result, miner_hotkey):
            # an express pass that went out while this row waited for the node's lock
            return
        is_from_older_check = self._is_from_older_check_than_published(result, node)
        is_stale_unscored_report = (
            is_from_older_check and result.scored_at is None
        ) or self._is_unscored_report_of_an_already_scored_check(result, node)
        if is_stale_unscored_report and not is_whole_miner_batch:
            miner_log.info(
                "Stale report not published: a newer check of the node is already out",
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
        await self._publish_pod_states_report(result, miner_hotkey=miner_hotkey, miner_log=miner_log)
        if receivers and result.run_id is not None and result.scored_at is not None:
            self.newest_scored_run_id[node] = max(result.run_id, self.newest_scored_run_id.get(node, result.run_id))
        if is_from_older_check:
            # the backend orders reports itself; what this process holds stays the newer check's
            return
        self._remember_newest_published_check(result, node, receivers, is_express_lane_run)
        self._remember_what_the_backend_now_holds_for_node(
            result,
            node,
            receivers,
            keeps_availability_list=is_whole_miner_batch or remember_availability,
            published_early=published_early,
        )

    def _remember_newest_published_check(
        self, result: JobResult, node: NodeOfMiner, receivers: int, is_express_lane_run: bool
    ) -> None:
        # no connector took the report: the node stays open to an older check's report and the missing-result row
        if receivers and result.run_id is not None:
            self.newest_published_run_id[node] = result.run_id
        if receivers and is_express_lane_run and (result.score > 0 or result.job_score > 0):
            # Only a pass has the pod check billing needs; a failed or lost run leaves the cycle's
            # result-missing fallback in place (review 4558671509).
            self.express_published[node.executor_id] = result.job_batch_id
            self.express_published_miner[node.executor_id] = node.miner_hotkey
            self.express_passed_at[node.executor_id] = time.monotonic()

    def _remember_what_the_backend_now_holds_for_node(
        self,
        result: JobResult,
        node: NodeOfMiner,
        receivers: int,
        *,
        keeps_availability_list: bool,
        published_early: bool,
    ) -> None:
        # review 4510532986: recorded only once published, so a failed publish leaves the backend's list in place
        published_key = (node.miner_hotkey, node.executor_id)
        if keeps_availability_list and result.availability_errors is not None:
            after = list_after_report(
                result.availability_errors,
                self.cycle_published_availability.get(published_key),
                is_partial_report(result),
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
