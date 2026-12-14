import logging
import time

from core.config import settings
from core.utils import _m, get_extra_info
from protocol.vc_protocol.validator_requests import bound_pod_states, chunk_pod_states
from services.redis_service import MACHINE_SPEC_CHANNEL, POD_STATES_CHANNEL, RedisService
from services.task.availability import (
    AvailabilityErrorCode,
    is_partial_report,
    list_after_report,
)
from services.task.checks.duplicate_executor import _gpu_uuids
from services.task.models import JobResult

logger = logging.getLogger("services.miner_service")

# rows the wave builds from the miner's answer alone, without checking the node (DAH-6596)
MINER_ANSWER_REASON_CODES = frozenset(
    {AvailabilityErrorCode.EXECUTOR_UNREACHABLE_BY_MINER, AvailabilityErrorCode.RENTED_EXECUTOR_NOT_LISTED}
)


def published_spec(result: JobResult) -> dict | None:
    """The spec as published to the backend: the scrape, or None when the GPU anchor refused the scraped set."""
    return None if result.specs_withheld else result.spec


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
        "rented_pod_faults": result.rented_pod_faults,
        "rental_held_failures": [
            event.model_dump(mode="json") for event in result.rental_held_failures
        ],
        "idle_checks_passed": result.idle_checks_passed,
        "check_started_at": (
            result.check_started_at.isoformat() if result.check_started_at else None
        ),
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
    ):
        """Publish machine specs to compute app connector process.

        `remember_availability` records a partial publish's full availability list (an express run) for the outage
        restore, as the whole batch's is. Any other partial publish with a finding forgets the recorded list: the
        backend merges it, so the copy is stale, and the restore then leaves the stored list alone (review
        4523252162). `published_early` is the early unreachable publish, the one the restore undoes: it keeps it.

        `is_whole_miner_batch` False leaves `batch_total` unset: the backend's delivery metrics
        (DAH-2792) take a miner's expected spec count from the first spec per (validator,
        job_batch_id, miner), so a spec that is not the miner's whole batch for that id must not
        set it.
        """
        default_extra = {
            "miner_hotkey": miner_hotkey,
        }
        # checked again here: an express pass can land after the wave built the row (review 4582945951)
        results = [result for result in results if not self._express_passed_after_miner_answer(result, miner_hotkey)]
        if not results:
            return

        if settings.DRY_RUN:
            logger.info(
                _m(
                    "DRY_RUN: Skipping publish_machine_specs to compute app",
                    extra=get_extra_info({**default_extra, "job_batch_id": results[0].job_batch_id, "results": len(results)}),
                ),
            )
            return

        logger.info(
            _m(
                "Publishing machine specs to compute app connector process",
                extra=get_extra_info({**default_extra, "job_batch_id": results[0].job_batch_id, "results": len(results)}),
            ),
        )
        batch_total = len(results) if is_whole_miner_batch else None
        for result in results:
            try:
                spec = build_machine_spec(
                    result,
                    miner_hotkey=miner_hotkey,
                    miner_coldkey=miner_coldkey,
                    netuid=settings.BITTENSOR_NETUID,
                    batch_total=batch_total,
                    sent_at=time.time(),
                    pod_states=self._pod_states_capped_for_spec(result, default_extra),
                )
                receivers = await self.redis_service.publish(MACHINE_SPEC_CHANNEL, spec)
            except Exception as e:
                logger.error(
                    _m(
                        f"Error publishing machine specs of {miner_hotkey} to compute app connector process",
                        extra=get_extra_info({**default_extra, "error": str(e)}),
                    ),
                    exc_info=True,
                )
                continue
            # review 4510532986: recorded only once published, so a failed publish leaves the backend's list in place
            published_key = (miner_hotkey, str(result.executor_info.uuid).lower())
            if (is_whole_miner_batch or remember_availability) and result.availability_errors is not None:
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
            if result.is_successful and not result.specs_withheld and (gpu_uuids := _gpu_uuids(result)):
                self.published_gpu_uuids[str(result.executor_info.uuid).lower()] = set(gpu_uuids)
            await self._publish_pod_states_report(result, miner_hotkey=miner_hotkey, default_extra=default_extra)

    @staticmethod
    def _pod_states_capped_for_spec(result: JobResult, default_extra: dict) -> list[dict] | None:
        if result.pod_states is None:
            return None
        bounded = bound_pod_states(result.pod_states)
        if len(bounded) < len(result.pod_states):
            logger.warning(
                _m(
                    "pod_states over the spec's bound; every state goes in the PodStatesReport chunks",
                    extra=get_extra_info(
                        {
                            **default_extra,
                            "executor_uuid": result.executor_info.uuid,
                            "pod_states": len(result.pod_states),
                            "in_spec": len(bounded),
                        }
                    ),
                )
            )
        return [state.model_dump(mode="json") for state in bounded]

    async def publish_pod_states(self, result: JobResult, miner_hotkey: str) -> None:
        """DAH-7816: what a run with no verdict (withheld, or held for the cycle end) observed of its pods still goes
        out, in the PodStatesReport alone: no spec, so no verdict is published, and the backend still learns a
        container it is deleting is gone."""
        await self._publish_pod_states_report(
            result, miner_hotkey=miner_hotkey, default_extra={"miner_hotkey": miner_hotkey}
        )

    async def _publish_pod_states_report(self, result: JobResult, *, miner_hotkey: str, default_extra: dict) -> None:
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
                        "sent_at": time.time(),
                    },
                )
            except Exception as e:
                logger.error(
                    _m(
                        "Error publishing pod states report chunk to compute app connector process",
                        extra=get_extra_info(
                            {
                                **default_extra,
                                "executor_uuid": result.executor_info.uuid,
                                "chunk_index": index,
                                "chunk_total": len(chunks),
                                "error": str(e),
                            }
                        ),
                    ),
                    exc_info=True,
                )
