import asyncio
import logging
import time
from collections.abc import Container
from datetime import UTC, datetime
from typing import Annotated

import bittensor
from clients.validator_portal_api import first_owner_hotkeys_read
from datura.requests.miner_requests import (
    AcceptSSHKeyRequest,
    ExecutorSSHInfo,
    FailedRequest,
)
from datura.requests.validator_requests import (
    ExecutorListResponse,
    SimpleValidatorRequest,
    SSHPubKeySubmitRequest,
)
from fastapi import Depends
from payload_models.payloads import (
    MinerJobEnryptedFiles,
    MinerJobRequestPayload,
)

from core.config import settings
from core.utils import _m, get_extra_info
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.attestation_service import AttestationService
from services.default_docker_image_digest_service import fetch_executor_image_digest
from services.executor_image_policy import ExpectedImageSnapshot, normalize_sha256_digest
from services.node_host import (
    for_payload_miner,
)
from services.redis_service import RedisService
from services.efa_link_probe import measure_and_attach as measure_and_attach_efa
from services.roce_link_probe import CYCLE_JOB_WAIT_SECONDS, PROBE_TAIL_MARGIN_SECONDS, measure_and_attach
from services.ssh_service import SSHService
from services.task.checks.duplicate_executor import _gpu_uuids
from services.task.checks.rental_probe import wait_for_teardowns_after_verdict
from services.task.availability import (
    RunningOutageTally,
)
from services.task.messages import TenantEnforcementMessages
from services.task_service import TaskService, JobResult
from services.upload_nonce import upload_nonce_for_miner

from clients.miner_rest import REST_SSH_SUBMIT_TIMEOUT, MinerRestClient, get_error_details, is_miner_unreachable_error, miner_base_url, parse_miner_response
from services.miner_results import MinerResults
from services.machine_spec_publisher import MachineSpecPublisher

logger = logging.getLogger(__name__)

def _log_miner_bindings(msg: AcceptSSHKeyRequest, default_extra: dict) -> None:
    """DAH-6740: log each executor's answer on whether our key was issued for its miner, to count before it is
    enforced. unknown: an older executor or miner sent none; unrecognised (set by the model): any other value."""
    bindings: dict[str, str] = {}
    for executor in msg.executors:
        # the first entry per uuid, as _first_entry_per_uuid keeps it for verification
        bindings.setdefault(str(executor.uuid), executor.ssh_key_miner_binding or "unknown")
    if bindings:
        logger.info(_m("ssh_key_miner_binding", extra=get_extra_info({**default_extra, "bindings": bindings})))


JOB_LENGTH = 30

# HTTP timeout constants for REST API calls
REST_EXECUTOR_LIST_TIMEOUT = 5  # the miner's POST /executors is a DB read

# DAH-2958: who is verifying an executor right now (values of MinerService.in_flight).
CYCLE_LANE = "cycle"
EXPRESS_LANE = "express"
# The wave verified it this cycle and its result is not yet in the validated set (the cycle
# seeds that set once, after scoring and publishing — minutes after the miner's wave returned).
# Kept in in_flight so the express lane does not run the same node a second time meanwhile.
CYCLE_DONE = "cycle-done"
# DAH-6137: a rented node whose pod was left on its old GPUs fails the check; the backend
# moves the pod to the new cards and recreates it within ~30 s, so the wave (or a provider's
# express recheck) checks it once more after this wait (12 Nov: the express recheck could not run beside the wave's claim, and the node
# waited ~19 min for the next wave's publish).
POD_GPUS_GONE_RERUN_DELAY_SECONDS = 60
# A rerun starts only with at least this much of the miner's job budget left.
POD_GPUS_GONE_RERUN_MIN_SECONDS = 240


def _pod_left_on_old_gpus(result) -> bool:
    """The result failed because a rented pod still runs on GPUs the node no longer has, or its container could not
    be read right after the node's GPUs changed (DAH-6546: the backend is often recreating it then)."""
    if not isinstance(result, JobResult) or result.is_successful:
        return False
    event = result.validation_event
    if event is not None and event.reason_code == "GPU_LOST_POD_UNREAD":
        return True
    return any(
        error.get("reason_code") == "GPU_LOST"
        and "pod_gpus_gone" in ((error.get("what_we_saw") or {}).get("faults") or [])
        for error in result.availability_errors or []
    )


class MinerService:
    def __init__(
        self,
        ssh_service: Annotated[SSHService, Depends(SSHService)],
        task_service: Annotated[TaskService, Depends(TaskService)],
        redis_service: Annotated[RedisService, Depends(RedisService)],
        attestation_service: Annotated[AttestationService, Depends(AttestationService)],
    ):
        self.ssh_service = ssh_service
        self.task_service = task_service
        self.redis_service = redis_service
        self.rest = MinerRestClient()
        self.spec_publisher = MachineSpecPublisher(redis_service)
        self.results = MinerResults(self.spec_publisher.express_passed)
        self.attestation_service = attestation_service
        # DAH-2958: executor uuid -> CYCLE_LANE | EXPRESS_LANE while its pipeline is running, then
        # CYCLE_DONE until the cycle's publish is recorded. The wave and the express lane run in
        # this one process, so a plain dict is the whole coordination: each lane skips what the
        # other holds.
        self.in_flight: dict[str, str] = {}
        # miner hotkey -> job_batch_id of the wave that has not received that miner's executor
        # list yet. The express lane publishes under the cycle's job_batch_id; it waits for the
        # wave's list of the node's miner, or the wave could verify and publish the node again
        # under the same id once the lane let go of it.
        self.miners_awaiting_wave_list: dict[str, str] = {}
        # The express lane's queue (its live _pending map): new executors it will verify within
        # minutes. The wave leaves them to it too, not only the ones it is running: in the wave a
        # new node waits its turn and runs the full check, 7-15 min to listed (DAH-5601).
        self.express_queued: Container[str] = frozenset()
        # DAH-5635: the running cycle's outage share for publish_unreachable_early; None = publish nothing early
        self.outage_tally: RunningOutageTally | None = None

    def start_awaiting_wave_lists(self, job_batch_id: str, miner_hotkeys: list[str]) -> None:
        """Validator.sync(), in the same step that publishes the cycle's inputs to the lane."""
        self.miners_awaiting_wave_list = {hotkey: job_batch_id for hotkey in miner_hotkeys}

    def _stop_awaiting_wave_list(self, payload: MinerJobRequestPayload) -> None:
        """The wave has this miner's list, or its request ended without one. An older wave's
        request that outlived its cycle leaves the current wave's entry alone."""
        if self.miners_awaiting_wave_list.get(payload.miner_hotkey) == payload.job_batch_id:
            del self.miners_awaiting_wave_list[payload.miner_hotkey]

    def _claim_for_cycle(
        self,
        payload: MinerJobRequestPayload,
        executors: list[ExecutorSSHInfo],
        default_extra: dict,
    ) -> list[ExecutorSSHInfo]:
        """The wave takes every executor the miner returned, minus those the express lane is
        verifying or has queued, so a new node's hardware tests never run twice concurrently
        (DAH-2958). The lane holds only executors registered after the first cycle since start
        that no cycle has published yet, so a long-known executor's scoring is untouched.

        An executor uuid the miner lists more than once is kept once (its first entry): each entry
        starts its own pipeline, and a repeat would be validated, and counted in its idle tier,
        twice in one cycle.
        """
        self._stop_awaiting_wave_list(payload)
        executors = self._first_entry_per_uuid(executors, default_extra)
        claimed: list[ExecutorSSHInfo] = []
        for executor in executors:
            if (
                self.in_flight.get(executor.uuid) == EXPRESS_LANE
                or executor.uuid in self.express_queued
            ):
                logger.info(
                    _m(
                        "Executor left to the express lane this cycle",
                        extra=get_extra_info({**default_extra, "executor_uuid": executor.uuid}),
                    ),
                )
                continue
            self.in_flight[executor.uuid] = CYCLE_LANE
            claimed.append(executor)
        return claimed

    @staticmethod
    def _first_entry_per_uuid(
        executors: list[ExecutorSSHInfo], default_extra: dict
    ) -> list[ExecutorSSHInfo]:
        unique: dict[str, ExecutorSSHInfo] = {}
        repeats: dict[str, int] = {}
        for executor in executors:
            if executor.uuid in unique:
                repeats[executor.uuid] = repeats.get(executor.uuid, 0) + 1
                continue
            unique[executor.uuid] = executor
        for executor_uuid, dropped in repeats.items():
            logger.warning(
                _m(
                    "Executor listed twice by miner; scored once",
                    extra=get_extra_info(
                        {
                            **default_extra,
                            "executor_uuid": executor_uuid,
                            "listed_count": dropped + 1,
                            "dropped_count": dropped,
                        }
                    ),
                ),
            )
        return list(unique.values())

    def _only_requested(
        self, executors: list[ExecutorSSHInfo], executor_id: str, default_extra: dict
    ) -> list[ExecutorSSHInfo]:
        """The express lane asked the miner for one executor; run the pipeline on that one only.
        A miner that answers with more (an old miner ignoring the filter, or a misbehaving one)
        would otherwise get every extra executor verified here, concurrently with the wave that
        holds its claim, and the extra results are discarded by the caller anyway (DAH-2958).
        Repeats of the requested uuid are dropped too: each entry would start its own pipeline."""
        requested = [executor for executor in executors if executor.uuid == executor_id]
        if len(requested) != len(executors):
            logger.warning(
                _m(
                    "Miner returned executors the express lane did not ask for; ignoring them",
                    extra=get_extra_info(
                        {
                            **default_extra,
                            "executor_uuid": executor_id,
                            "ignored": [e.uuid for e in executors if e.uuid != executor_id],
                        }
                    ),
                )
            )
        return self._first_entry_per_uuid(requested, default_extra)

    async def _rerun_pods_left_on_old_gpus(
        self,
        payload: MinerJobRequestPayload,
        executors: list[ExecutorSSHInfo],
        raw_results: list,
        run,
        job_started_at: float,
        default_extra: dict,
        publish_early: bool = True,
        job_timeout: float | None = None,
    ) -> None:
        """DAH-6137: check once more, in place in ``raw_results``, each node whose pod was left on
        its old GPUs, once the backend has had time to recreate the pod on the new cards, and
        (a wave only: an express run publishes its own result next) publish a pass at once
        (spec-only, as publish_gpu_set_changes; the cycle's publish carries the same result).
        Kept to the miner's job budget; a rerun with no result (an error or a timeout) keeps the first."""
        stranded = [i for i, result in enumerate(raw_results) if _pod_left_on_old_gpus(result)]
        if not stranded:
            return
        budget = (
            (job_timeout or settings.JOB_TIME_OUT)
            - CYCLE_JOB_WAIT_SECONDS
            - PROBE_TAIL_MARGIN_SECONDS
            - (time.monotonic() - job_started_at)
            - POD_GPUS_GONE_RERUN_DELAY_SECONDS
        )
        extra = {**default_extra, "executor_uuids": [str(executors[i].uuid) for i in stranded]}
        if budget < POD_GPUS_GONE_RERUN_MIN_SECONDS:
            logger.info(_m("Pod left on old GPUs: no time to check again", extra=get_extra_info(extra)))
            return
        await asyncio.sleep(POD_GPUS_GONE_RERUN_DELAY_SECONDS)
        timeout = min(settings.JOB_TIME_OUT - 120, budget)
        reruns = await asyncio.gather(
            *(run(executors[i], timeout) for i in stranded), return_exceptions=True
        )
        for i, rerun in zip(stranded, reruns):
            # DAH-6546: a rerun that ran its checks is the latest verdict, failed or not; a pod still on the old GPUs
            # fails it with its own pod_gpus_gone event, and its rented-GPU drop report moves the pod as the first run's
            # did. An errored run (create_task's log_status "error") has no verdict, nor has one whose SSH session died
            # (its later checks never ran, review 4602277079), nor has one whose login uid could not be read (it ran no
            # check): the first stands.
            if (
                isinstance(rerun, JobResult)
                and rerun.log_status != "error"
                and rerun.failure_reason_code != TenantEnforcementMessages.EXECUTOR_TRANSPORT_UNREACHABLE.reason
            ):
                raw_results[i] = rerun
        passed = [r for r in reruns if isinstance(r, JobResult) and r.is_successful]
        logger.info(
            _m(
                "Pod left on old GPUs: checked again",
                extra=get_extra_info({**extra, "passed": [str(r.executor_info.uuid) for r in passed]}),
            )
        )
        if not passed or not publish_early:
            return
        try:
            await self.spec_publisher.publish_machine_specs(
                passed, payload.miner_hotkey, payload.miner_coldkey, is_whole_miner_batch=False
            )
        except Exception as exc:
            # never costs the miner its wave: the cycle still publishes the node
            logger.error(
                _m(
                    "Pod left on old GPUs: early publish failed",
                    extra=get_extra_info({**extra, "error": str(exc)}),
                )
            )

    def _release_cycle_claims(self, executors: list[ExecutorSSHInfo]) -> None:
        """The wave is done with these executors; they stay in in_flight as CYCLE_DONE until the
        cycle has seeded the validated set (forget_cycle_done), so the lane keeps skipping them."""
        for executor in executors:
            if self.in_flight.get(executor.uuid) == CYCLE_LANE:
                self.in_flight[executor.uuid] = CYCLE_DONE

    def forget_cycle_done(self) -> None:
        """Called by the cycle right after it recorded its published executors as validated."""
        for executor_id in [e for e, lane in self.in_flight.items() if lane == CYCLE_DONE]:
            del self.in_flight[executor_id]

    async def publish_new_executors_at_pass(self, job: dict | None) -> None:
        """A wave result that passed, for an executor no cycle has published yet, is published as
        soon as its miner answers, spec-only like the express lane's (no scored_at): at the cycle's
        end it waited for the slowest miner in the fleet, 9-14 min (a node verified at 17:51 was
        listed at 18:03). The cycle still scores and publishes it as today. Never fails the wave."""
        if not job:
            return
        try:
            validated = await self.redis_service.get_validated_executors()
            if not validated:
                # cold set (fresh box or Redis wipe): every executor would look new; the cycle publishes
                return
            new = [
                result
                for result in job.get("results", [])
                if result.is_successful
                and not result.is_rented
                and result.executor_info.uuid not in validated
            ]
            if not new:
                return
            await self.spec_publisher.publish_machine_specs(
                new, job["miner_hotkey"], job["miner_coldkey"], is_whole_miner_batch=False
            )
            logger.info(
                _m(
                    "[sync] New executors published at pass, ahead of the cycle",
                    extra=get_extra_info(
                        {
                            "miner_hotkey": job["miner_hotkey"],
                            "executor_uuids": [r.executor_info.uuid for r in new],
                        }
                    ),
                )
            )
        except Exception as exc:
            logger.warning(
                _m(
                    "[sync] Could not publish new executors at pass; the cycle publishes them",
                    extra=get_extra_info({"error": str(exc)}),
                )
            )

    @for_payload_miner
    async def request_job_to_miner(
        self,
        payload: MinerJobRequestPayload,
        encrypted_files: MinerJobEnryptedFiles,
        rented_data: RentedExecutorsResponse,
        default_docker_image_digests: dict[str, str],
        executor_image_snapshot: ExpectedImageSnapshot | None = None,
        executor_id: str | None = None,
        first_pass: bool = False,
        job_timeout: float | None = None,
        hold_rollout_resets: bool = False,
    ):
        """See _route_job_to_miner. A wave request that ends before the miner's list arrived
        (unreachable, refused, timed out) settles its miners_awaiting_wave_list entry too."""
        try:
            job = await self._route_job_to_miner(
                payload,
                encrypted_files,
                rented_data,
                default_docker_image_digests,
                executor_image_snapshot,
                executor_id=executor_id,
                first_pass=first_pass,
                job_timeout=job_timeout,
                hold_rollout_resets=hold_rollout_resets,
            )
            if executor_id is None:
                await self.publish_gpu_set_changes(job)
            return job
        finally:
            if executor_id is None:
                self._stop_awaiting_wave_list(payload)

    async def _route_job_to_miner(
        self,
        payload: MinerJobRequestPayload,
        encrypted_files: MinerJobEnryptedFiles,
        rented_data: RentedExecutorsResponse,
        default_docker_image_digests: dict[str, str],
        executor_image_snapshot: ExpectedImageSnapshot | None = None,
        executor_id: str | None = None,
        first_pass: bool = False,
        job_timeout: float | None = None,
        hold_rollout_resets: bool = False,
    ):
        """Request job to miner over the miner's REST API.

        executor_id (DAH-2958): None asks the miner for every executor it has for this validator
        (the cycle); a uuid asks for that one executor only (the express lane) — the miner already
        filters register_pubkey on it, exactly as it does for the rental key-submit.
        first_pass (DAH-3011): this is the executor's first, unscored verification; handed to
        TaskService.create_task, where it shrinks the probes. The cycle never sets it.
        job_timeout: the caller's own timeout around this call when shorter than JOB_TIME_OUT (an express recheck's
        deadline); the pod-left-on-old-GPUs rerun must finish inside it.
        hold_rollout_resets (DAH-6951): set by the cycle's wave only; handed to TaskService.create_task.
        """
        logger.info(
            _m(
                "Routing request_job_to_miner to REST API",
                extra=get_extra_info({
                    "miner_hotkey": payload.miner_hotkey,
                }),
            ),
        )
        return await self._request_job_to_miner(
            payload,
            encrypted_files,
            rented_data,
            default_docker_image_digests,
            executor_image_snapshot,
            executor_id=executor_id,
            first_pass=first_pass,
            job_timeout=job_timeout,
            hold_rollout_resets=hold_rollout_resets,
        )

    async def publish_gpu_set_changes(self, job: dict | None) -> None:
        """Publish at once a passed node that lost a GPU UUID since the spec last published for it.

        The backend rents the GPU UUIDs of the spec it has, and the cycle publishes only once every
        miner is done (up to ~15 min later); until then every rent of such a node fails the gpu_flags
        guard (a card back under a new UUID, 27 Oct). Spec-only like the express lane, scored_at None;
        the cycle's publish overwrites it. A UUID another of the miner's executors reports too waits for
        the cycle's duplicate pass.
        """
        try:
            if not job or not job.get("miner_coldkey"):
                return
            results: list[JobResult] = job.get("results") or []
            changed = []
            for result in results:
                published = self.spec_publisher.published_gpu_uuids.get(str(result.executor_info.uuid).lower())
                current = set(_gpu_uuids(result))
                if not (published and current and result.is_successful) or published <= current:
                    continue
                elsewhere = {
                    uuid
                    for other in results
                    if other is not result and other.is_successful
                    for uuid in _gpu_uuids(other)
                }
                if not current & elsewhere:
                    changed.append(result)
            if not changed:
                return
            logger.info(
                _m(
                    "Publishing nodes whose GPU UUIDs changed ahead of the cycle",
                    extra=get_extra_info(
                        {
                            "miner_hotkey": job["miner_hotkey"],
                            "executor_uuids": [str(result.executor_info.uuid) for result in changed],
                        }
                    ),
                ),
            )
            await self.spec_publisher.publish_machine_specs(
                changed, job["miner_hotkey"], job["miner_coldkey"], is_whole_miner_batch=False
            )
        except Exception as exc:
            # never costs the miner its cycle result: the cycle still publishes the node
            logger.error(
                _m("Early publish of changed GPU UUIDs failed", extra=get_extra_info({"error": str(exc)})),
                exc_info=True,
            )

    async def publish_unreachable_early(self, job: dict | None) -> None:
        """DAH-5635: publish an unrented node that failed with an availability error as soon as its
        miner answers, spec-only like publish_gpu_set_changes (scored_at None), so the backend hides
        it now and not after the slowest miner in the fleet (a node lost at 13:26 was hidden at 13:36
        and failed a rent meanwhile). ``outage_tally`` decides what may go (RunningOutageTally); the
        cycle's publish overwrites it. Never fails the wave."""
        tally = self.outage_tally
        if not job or tally is None:
            return
        try:
            early = tally.add(job.get("results") or [])
            # DAH-6951: a run whose verified-job reset is still held waits for the cycle end, which decides the reset
            # first: a reset Redis refuses withholds the run, so it must not have hidden the node already
            held = {id(h.result) for h in self.task_service.held_resets.get(tally.job_batch_id, [])}
            early = [result for result in early if id(result) not in held]
            if not early or not job.get("miner_coldkey"):
                return
            if await self._rollout_window_may_open(tally):
                # DAH-6951: held for the cycle end, which publishes these only if the rollout withhold lets them stand
                return
            # recorded before the publish: a node hidden by a partial publish must be re-listable too
            tally.published_early.update(str(result.executor_info.uuid) for result in early)
            await self.spec_publisher.publish_machine_specs(
                early, job["miner_hotkey"], job["miner_coldkey"], is_whole_miner_batch=False, published_early=True
            )
            logger.info(
                _m(
                    "[sync] Unreachable nodes published ahead of the cycle",
                    extra=get_extra_info(
                        {
                            "miner_hotkey": job["miner_hotkey"],
                            "executor_uuids": [str(result.executor_info.uuid) for result in early],
                        }
                    ),
                )
            )
        except Exception as exc:
            # never costs the miner its cycle result: the cycle still publishes the node
            logger.error(
                _m("Early publish of unreachable nodes failed", extra=get_extra_info({"error": str(exc)})),
                exc_info=True,
            )

    @staticmethod
    async def _rollout_window_may_open(tally: RunningOutageTally) -> bool:
        """DAH-6951: True when this cycle's end may open an executor rollout window, which withholds an unreachable
        verdict: the registry digest moved since cycle start (a push mid-cycle). Nothing goes early then, as in a
        cycle that starts inside a window. Each early publish reads the registry itself, so a push after an earlier
        publish's read is still seen; a seen push holds for the rest of the cycle. A registry that cannot be read
        opens no window at the cycle end either (observe_executor_rollout keeps the window it had), so it holds
        nothing. No rollout_digest (no window can open this cycle, RolloutWindow.a_new_window_may_open): no read."""
        if tally.rollout_digest is None or tally.rollout_began:
            return tally.rollout_began
        # read for this publish: an earlier read cannot see a push that landed after it
        try:
            digest = normalize_sha256_digest(await fetch_executor_image_digest())
        except Exception:
            digest = None
        # monotonic: an older read finishing after a newer one never clears a push the newer one saw
        tally.rollout_began |= digest is not None and digest != tally.rollout_digest
        return tally.rollout_began

    async def list_executor_ids(self, miner: bittensor.NeuronInfo) -> list[str] | None:
        """The executor uuids a miner lists for this validator, or None when it does not answer.

        The miner's POST /executors (verify_simple_validator_signature: the signed headers, plus the
        legacy signature over our own hotkey for miners that predate DAH-6430) is
        a read of its executor table that installs nothing on the nodes, unlike the cycle's
        ssh-pubkey-submit. The express lane asks self-hosted miners, whose new nodes the portal
        snapshot does not list.
        """
        my_key: bittensor.Keypair = settings.get_bittensor_wallet().get_hotkey()
        extra = {"miner_hotkey": miner.hotkey}
        try:
            request = SimpleValidatorRequest(
                signature=f"0x{my_key.sign(my_key.ss58_address).hex()}",
                validator_hotkey=my_key.ss58_address,
            )
            status, data = await self.rest.request(
                method="POST",
                url=f"{miner_base_url(miner.axon_info.ip, miner.axon_info.port)}/executors",
                json_data=request.model_dump(),
                headers={"Content-Type": "application/json", **self.rest.auth_headers(my_key, miner.hotkey)},
                timeout=REST_EXECUTOR_LIST_TIMEOUT,
                log_extra=extra,
                operation_name="executor list",
            )
            if status != 200 or data is None:
                raise ValueError(f"status {status}")
            return [executor.uuid for executor in ExecutorListResponse.model_validate(data).executors]
        except Exception as exc:
            logger.info(
                _m(
                    "[express] Miner did not list its executors",
                    extra=get_extra_info({**extra, "error": str(exc) or type(exc).__name__}),
                )
            )
            return None

    async def _request_job_to_miner(
        self,
        payload: MinerJobRequestPayload,
        encrypted_files: MinerJobEnryptedFiles,
        rented_data: RentedExecutorsResponse,
        default_docker_image_digests: dict[str, str],
        executor_image_snapshot: ExpectedImageSnapshot | None = None,
        executor_id: str | None = None,
        first_pass: bool = False,
        job_timeout: float | None = None,
        hold_rollout_resets: bool = False,
    ):
        """REST API version of request_job_to_miner."""
        # DAH-2667: what the RoCE probe subtracts from the cycle's own wait, so a job that already
        # spent most of it takes a shorter sweep instead of overrunning and scoring the miner zero.
        job_started_at: float = time.monotonic()
        my_key: bittensor.Keypair = settings.get_bittensor_wallet().get_hotkey()
        default_extra = {
            "job_batch_id": payload.job_batch_id,
            "miner_hotkey": payload.miner_hotkey,
            "miner_address": payload.miner_address,
            "miner_port": payload.miner_port,
        }

        try:
            logger.info(_m("Requesting job to miner via REST API", extra=get_extra_info(default_extra)))
            
            # Generate SSH key
            private_key, public_key = self.ssh_service.generate_ssh_key(my_key.ss58_address)

            # G3 — every wave carries a challenge that executors must echo in TDX
            # report_data[32:64] / GPU evidence. The nonce is covered by
            # validator_signature so it cannot be stripped or swapped.
            nonce_hex = upload_nonce_for_miner(payload.miner_hotkey)
            attestation_nonce = await self.attestation_service.maybe_issue_nonce(nonce_hex)

            # Prepare request
            await first_owner_hotkeys_read()  # DAH-6740: never sign against the empty map of a restart
            ssh_request = SSHPubKeySubmitRequest(
                public_key=public_key,
                validator_signature=self.rest.sign_validator_pubkey(my_key, public_key, nonce=nonce_hex),
                validator_miner_signature=self.rest.sign_validator_pubkey(
                    my_key, public_key, nonce=nonce_hex, miner_hotkey=payload.miner_hotkey
                ),
                owner_hotkey_signatures=self.rest.owner_hotkey_signatures(
                    my_key, public_key, nonce_hex, payload.miner_hotkey
                ),
                miner_hotkey=payload.miner_hotkey,
                executor_id=executor_id,
                nonce=nonce_hex,
            )
            
            # Make REST API call
            base_url = miner_base_url(payload.miner_address, payload.miner_port)
            headers = self.rest.auth_headers(my_key, payload.miner_hotkey)
            headers["Content-Type"] = "application/json"
            
            status, response_data = await self.rest.request(
                method="POST",
                url=f"{base_url}/api/validator/ssh-pubkey-submit",
                json_data=self.rest.serialize_request(ssh_request),
                headers=headers,
                timeout=REST_SSH_SUBMIT_TIMEOUT,
                log_extra=default_extra,
                operation_name="SSH key submit",
            )

            if status != 200 or response_data is None:
                return self.results.build_failed_job_result(
                    payload,
                    "Failed to submit SSH key to miner via REST API",
                )

            msg = parse_miner_response(response_data)
            # DAH-6596: what the miner's answer says is as old as the answer, not as the rows built from it after the run
            answered_at = time.monotonic()
            # every check below connects to an address from this answer, so it looked at the node no earlier
            answered_wall_at = datetime.now(UTC)

            # Track whether SSH key was successfully accepted
            ssh_key_accepted = False
            
            if isinstance(msg, AcceptSSHKeyRequest):
                ssh_key_accepted = True
                logger.info(
                    _m(
                        "Received AcceptSSHKeyRequest for miner via REST API. Running tasks for executors",
                        extra=get_extra_info(
                            {**default_extra, "executors": len(msg.executors)}
                        ),
                    ),
                )
                _log_miner_bindings(msg, default_extra)
                if not self.results.should_process_miner_answer(payload, rented_data, msg, executor_id):
                    return self.results.build_failed_job_result(
                        payload,
                        "Miner returned zero executors in AcceptSSHKeyRequest",
                    )
                executors = (
                    self._claim_for_cycle(payload, msg.executors, default_extra)
                    if executor_id is None
                    else self._only_requested(msg.executors, executor_id, default_extra)
                )
                # DAH-3019: one start report for the whole miner, as its executors are launched.
                self.task_service.report_verification_started(payload, executors)
                async def run(executor_info, timeout: float = settings.JOB_TIME_OUT - 120):
                    # each node check's own start dates its published result; the filler re-check inside the run keeps
                    # the answer time, the newest moment the node's address is known
                    check_started_at = datetime.now(UTC)
                    result = await asyncio.wait_for(
                        self.task_service.create_task(
                            miner_info=payload,
                            executor_info=executor_info,
                            keypair=my_key,
                            private_key=private_key.decode("utf-8"),
                            public_key=public_key.decode("utf-8"),
                            encrypted_files=encrypted_files,
                            rented_data=rented_data,
                            default_docker_image_digests=default_docker_image_digests,
                            executor_image_snapshot=executor_image_snapshot,
                            attestation_nonce=attestation_nonce,
                            first_pass=first_pass,
                            hold_rollout_resets=hold_rollout_resets,
                            # DAH-5933 review: an express recheck's wait ends before JOB_TIME_OUT; the checks budget against it
                            deadline_monotonic=None if job_timeout is None else job_started_at + job_timeout,
                            check_started_at=answered_wall_at,
                        ),
                        timeout=timeout,
                    )
                    if isinstance(result, JobResult):
                        result.check_started_at = check_started_at
                    return result

                try:
                    tasks = [asyncio.create_task(run(executor_info)) for executor_info in executors]
                    raw_results = await asyncio.gather(*tasks, return_exceptions=True)
                    # the wave holds its claim (the express lane cannot run these nodes meanwhile); an express
                    # run (a provider's recheck) waits in place too, so its one result is the moved pod's
                    await self._rerun_pods_left_on_old_gpus(
                        payload,
                        executors,
                        raw_results,
                        run,
                        job_started_at,
                        default_extra,
                        publish_early=executor_id is None,
                        job_timeout=job_timeout,
                    )
                finally:
                    self._release_cycle_claims(executors)
                results = self.results.filter_task_results(executors, raw_results, default_extra)
                self.results.append_miner_answer_rows(results, payload, rented_data, msg, executor_id, answered_at)

                # DAH-2667: while the miner's key is still installed and its idle hosts are free,
                # measure every RoCE pair. Best effort — an unmeasured pair is simply not sold as a
                # cluster.
                decrypted_key = self.ssh_service.decrypt_payload(
                    my_key.ss58_address, private_key.decode("utf-8")
                )
                await measure_and_attach(results, decrypted_key, default_extra, job_started_at)
                # DAH-5932: EFA pairs the same way, in whatever budget the RoCE sweep left.
                await measure_and_attach_efa(results, decrypted_key, default_extra, job_started_at)

                logger.info(
                    _m(
                        "Finished running tasks for executors",
                        extra=get_extra_info({**default_extra, "executors": len(results)}),
                    ),
                )

                # Remove SSH key only if it was successfully accepted
                if ssh_key_accepted:
                    # a passed rental probe tears its container down after the verdict, over this key
                    await wait_for_teardowns_after_verdict(
                        payload.miner_hotkey,
                        settings.JOB_TIME_OUT - CYCLE_JOB_WAIT_SECONDS - PROBE_TAIL_MARGIN_SECONDS
                        - (time.monotonic() - job_started_at),
                    )
                    await self.rest.remove_ssh_key(
                        base_url=base_url,
                        my_key=my_key,
                        public_key=public_key,
                        miner_hotkey=payload.miner_hotkey,
                        executor_id=executor_id,
                        log_extra=default_extra,
                    )

                return {
                    "miner_hotkey": payload.miner_hotkey,
                    "miner_coldkey": payload.miner_coldkey,
                    "results": results,
                }
            elif isinstance(msg, FailedRequest):
                logger.warning(
                    _m(
                        "Requesting job failed for miner via REST API",
                        extra=get_extra_info({**default_extra, "msg": str(msg)}),
                    ),
                )
                return self.results.build_failed_job_result(
                    payload,
                    f"Miner returned FailedRequest: {msg.details or 'unknown reason'}",
                )
            else:
                logger.error(
                    _m(
                        "Unexpected response from miner via REST API",
                        extra=get_extra_info({**default_extra, "msg": str(msg)}),
                    ),
                )
                return self.results.build_failed_job_result(
                    payload,
                    f"Unexpected response from miner: {msg}",
                )
        except asyncio.CancelledError:
            logger.error(
                _m("Requesting job to miner via REST API was cancelled", extra=get_extra_info(default_extra)),
            )
            return self.results.build_failed_job_result(
                payload,
                "Requesting job to miner via REST API was cancelled",
            )
        except asyncio.TimeoutError as e:
            self._log_miner_unreachable(payload, rented_data, default_extra, e)
            return self.results.build_failed_job_result(
                payload,
                "Requesting job to miner via REST API was timed out",
            )
        except Exception as e:
            if is_miner_unreachable_error(e):
                self._log_miner_unreachable(payload, rented_data, default_extra, e)
            else:
                logger.error(
                    _m(
                        "Requesting job to miner via REST API resulted in an exception",
                        extra=get_extra_info({
                            **default_extra,
                            "error": get_error_details(e),
                        }),
                    ),
                )
            return self.results.build_failed_job_result(
                payload,
                "Requesting job to miner via REST API resulted in an exception",
            )

    @staticmethod
    def _log_miner_unreachable(
        payload: MinerJobRequestPayload,
        rented_data: RentedExecutorsResponse | None,
        default_extra: dict,
        error: Exception,
    ) -> None:
        """One WARNING per miner per cycle for a miner that does not answer (DAH-3593).

        The miner being offline is the provider's state, not a validator fault: it was one ERROR
        per call here plus one in `MinerRestClient.request`, 31,700 lines in two days for one miner.
        The line carries the miner and how many of its rented executors this cycle could not
        reach; the validator learns the miner's full executor list only from the miner itself.
        """
        rented_executors_skipped = sum(
            1
            for executor in (rented_data.executors.values() if rented_data else ())
            if executor.miner_hotkey == payload.miner_hotkey
        )
        logger.warning(
            _m(
                "Miner did not answer the REST job request; its executors are skipped this cycle",
                extra=get_extra_info({
                    **default_extra,
                    "reason": "miner_unreachable",
                    "error": get_error_details(error),
                    "rented_executors_skipped": rented_executors_skipped,
                }),
            ),
        )


MinerServiceDep = Annotated[MinerService, Depends(MinerService)]
