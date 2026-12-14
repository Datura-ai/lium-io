import asyncio
import logging
import time
from collections.abc import Awaitable

import aiohttp
import asyncssh
import bittensor
from datura.requests.miner_requests import (
    AcceptSSHKeyRequest,
    ExecutorSSHInfo,
    FailedRequest,
    PodLogsResponse,
)
from datura.requests.validator_requests import (
    GetPodLogsRequest,
    SSHPubKeySubmitRequest,
)
from payload_models.payloads import (
    AddDebugSshKeyRequest,
    AddSshPublicKeyRequest,
    BackupContainerRequest,
    CancelStorageOperationRequest,
    ContainerBaseRequest,
    ContainerCreateRequest,
    ContainerDeleteOnNodeLeftRequest,
    ContainerDeleteRequest,
    ContainerStartRequest,
    ContainerStopRequest,
    DebugSshKeyAdded,
    FailedAddDebugSshKey,
    FailedContainerErrorCodes,
    FailedContainerErrorTypes,
    FailedContainerRequest,
    FailedGetPodLogs,
    GetPodLogsRequestFromServer,
    GpuResetErrorCode,
    InstallJupyterServerRequest,
    JupyterInstallationFailed,
    LockPodGpuClocksRequest,
    PodGpuClocksResult,
    PodGpuResetResult,
    PodLogsResponseToServer,
    RemoveSshPublicKeysRequest,
    ResetPodGpuRequest,
    RestoreContainerRequest,
    WorkloadKind,
    now_ms,
)

from clients.backend_client import BackendClient
from clients.miner_rest import (
    REST_SSH_SUBMIT_TIMEOUT,
    MinerRestClient,
    get_error_details,
    miner_base_url,
    parse_miner_response,
)
from clients.validator_portal_api import first_owner_hotkeys_read
from core.config import settings
from core.utils import _m, _StructuredMessage, get_extra_info
from services.attestation_service import AttestationService
from services.docker_service import (
    DockerService,
    _cleanup_to_completion,
    create_steps_after_reply,
    customer_creates,
    executor_key,
    half_started_stop_retry,
    inflight_creates,
)
from services.node_host import (
    NonPublicAddressError,
    for_payload_miner,
)
from services.redis_service import RedisService
from services.ssh_service import SSHService
from services.storage_dispatch import StorageDispatch
from services.upload_nonce import upload_nonce_for_miner

logger = logging.getLogger("services.miner_service")

REST_CONTAINER_OP_TIMEOUT = 30  # Timeout for container operations
REST_POD_LOGS_TIMEOUT = 30  # Timeout for pod logs requests
MINER_RESTART_WAIT_S = 90  # how long a create waits for a miner that refuses connections
MINER_RESTART_RETRY_S = 5

# key removals waiting for a pod's background stop retry, kept referenced until they finish
_KEY_REMOVALS_AFTER_STOP_RETRY: set[asyncio.Task] = set()


async def _remove_ssh_key_after_stop_retry(stop_retry: asyncio.Task, remove_ssh_key: Awaitable[bool]) -> bool:
    """A failed start's background stop retry reconnects with the request's key: the key goes once that retry is done,
    and at once if this wait is cancelled, so it never outlives the request's steps."""
    try:
        await asyncio.wait({stop_retry})
    except asyncio.CancelledError:
        await _cleanup_to_completion(remove_ssh_key)
        raise
    return await remove_ssh_key


def _missing_executor_failure(
    msg: AcceptSSHKeyRequest, executor_id: str, default_extra: dict
) -> tuple[_StructuredMessage, FailedContainerErrorCodes]:
    """Log text and code for an AcceptSSHKeyRequest that does not carry the requested executor.

    DAH-3338: the miner now says which executors it KNOWS (known_executor_ids) apart from which
    ACCEPTED the key (executors). An id the miner lists but did not return is a node it could not
    reach, ExecutorUnreachable; an id the miner does not list is InvalidExecutorId, worded "the
    miner no longer lists this executor" (DAH-4481). A miner that predates known_executor_ids sends
    None: it is still InvalidExecutorId, worded by `_ssh_key_not_accepted_text` (DAH-3508).
    """
    if msg.known_executor_ids is not None and executor_id in msg.known_executor_ids:
        return (
            _m(
                "Error: Executor unreachable",
                extra=get_extra_info({**default_extra, "executors_returned": len(msg.executors)}),
            ),
            FailedContainerErrorCodes.ExecutorUnreachable,
        )
    if msg.known_executor_ids is not None:
        # DAH-4481: the miner lists its executors and this id is not among them (e.g. the machine was
        # re-registered under a new id). Saying "no executor accepted the SSH key" sent readers after a
        # host SSH fault. The code stays InvalidExecutorId, the backend's existing name for this case.
        return (
            _m(
                "Error: the miner no longer lists this executor",
                extra=get_extra_info(
                    {
                        **default_extra,
                        "reason_code": "EXECUTOR_NOT_LISTED_BY_MINER",
                        "known_executors": len(msg.known_executor_ids),
                    }
                ),
            ),
            FailedContainerErrorCodes.InvalidExecutorId,
        )
    return _ssh_key_not_accepted_text(msg.executors, default_extra), FailedContainerErrorCodes.InvalidExecutorId


def _bypasses_renting_in_progress(payload: ContainerBaseRequest) -> bool:
    if not isinstance(payload, ContainerDeleteRequest):
        return False
    if payload.workload_kind == WorkloadKind.FILLER:
        return True
    if isinstance(payload, ContainerDeleteOnNodeLeftRequest):
        # DAH-6531: it checks the pod's creates itself; the source create's pending flag outlives its run while its
        # receipt is processed, and declining here would drop the delete
        return True
    # DAH-2728: the pending-pod flag this guard reads is set by the very create this delete is
    # about to cancel, so declining here would leave that create to finish and orphan its
    # container — the exact failure the delete was sent to prevent.
    return inflight_creates.is_running(payload.pod_id, executor_key(payload))


def _ssh_key_not_accepted_text(executors: list[ExecutorSSHInfo], default_extra: dict) -> _StructuredMessage:
    """Why the miner's answer carried no executor this validator can use (DAH-3508).

    An empty list is the usual case and says nothing about the id: the miner lists only the
    executors that answered its SSH key upload, so a node that did not answer is left out. The old
    text for both cases read "Invalid executor id", which sent every reader after a wrong uuid.
    """
    if not executors:
        return _m(
            "Error: no executor accepted the SSH key",
            extra=get_extra_info({**default_extra, "executors_returned": 0}),
        )
    return _m(
        "Error: the miner returned a different executor id",
        extra=get_extra_info(
            {
                **default_extra,
                "executors_returned": len(executors),
                "returned_executor_id": str(executors[0].uuid),
            }
        ),
    )


class ContainerService:
    def __init__(
        self, ssh_service: SSHService, redis_service: RedisService,
        attestation_service: AttestationService, backend_client: BackendClient,
    ):
        self.ssh_service = ssh_service
        self.redis_service = redis_service
        self.attestation_service = attestation_service
        self.backend_client = backend_client
        self.rest = MinerRestClient()
        self.storage = StorageDispatch(redis_service)

    @staticmethod
    def container_error_reply(
        payload: ContainerBaseRequest,
        msg: str | _StructuredMessage,
        error_code: FailedContainerErrorCodes,
    ):
        # DAH-2475: two texts with two audiences. `msg` is the HEADLINE — it feeds renter-visible
        # events on the backend, so it must never carry host details. `detail` is the full structured
        # text (headline + the `extra` dict with the actual exception, executor host, failure step);
        # it exists because a bare "Resulted in an exception" cost a manual investigation per failure —
        # the backend stores it in filler_run.failure_reason and logs, never in customer events.
        # Logging keeps the structured object so `extra` still lands in Loki as fields.
        logger.error(msg)
        headline: str = str(msg)
        detail: str | None = msg.to_full_string() if isinstance(msg, _StructuredMessage) else None

        if isinstance(payload, ContainerCreateRequest):
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=headline,
                detail=detail,
                error_type=FailedContainerErrorTypes.ContainerCreationFailed,
                error_code=error_code,
            )

        elif isinstance(payload, ContainerDeleteRequest):
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=headline,
                detail=detail,
                error_type=FailedContainerErrorTypes.ContainerDeletionFailed,
                error_code=error_code,
            )
        elif isinstance(payload, ContainerStopRequest):
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=headline,
                detail=detail,
                error_type=FailedContainerErrorTypes.ContainerStopFailed,
                error_code=error_code,
            )
        elif isinstance(payload, ContainerStartRequest):
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=headline,
                detail=detail,
                error_type=FailedContainerErrorTypes.ContainerStartFailed,
                error_code=error_code,
            )
        elif isinstance(payload, AddSshPublicKeyRequest):
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=headline,
                detail=detail,
                error_type=FailedContainerErrorTypes.AddSSkeyFailed,
                error_code=error_code,
            )
        elif isinstance(payload, InstallJupyterServerRequest):
            return JupyterInstallationFailed(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=detail or headline,
            )
        elif isinstance(payload, ResetPodGpuRequest):
            # nothing on the host changed: the reset never reached the executor
            return PodGpuResetResult(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                request_id=payload.request_id,
                ok=False,
                error_code=GpuResetErrorCode.OperationInProgress
                if error_code == FailedContainerErrorCodes.RentingInProgress
                else GpuResetErrorCode.ExecutorUnreachable,
                detail=headline,
                pod_stopped=None,  # its state was never read: an earlier reset may have left it stopped
            )
        elif isinstance(payload, LockPodGpuClocksRequest):
            # nothing on the host changed: the request never reached the executor
            return PodGpuClocksResult(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                request_id=payload.request_id,
                ok=False,
                error_code=GpuResetErrorCode.OperationInProgress
                if error_code == FailedContainerErrorCodes.RentingInProgress
                else GpuResetErrorCode.ExecutorUnreachable,
            )
        else:
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=headline,
                detail=detail,
                error_type=FailedContainerErrorTypes.UnknownRequest,
                error_code=error_code,
            )

    @for_payload_miner
    async def handle_container(self, payload: ContainerBaseRequest):
        """Handle container request, tracking the create so its own delete can cancel it."""
        # DAH-2728: register the create BEFORE the miner handshake — a delete whose handshake is
        # quicker would otherwise reach the executor first and see a pod that does not exist yet.
        if not isinstance(payload, ContainerCreateRequest):
            result = await self._route_container(payload)
            await self.storage.report_dispatch_failure(payload, result)
            return result
        with inflight_creates.track(payload.pod_id, executor_key(payload)), customer_creates.track(payload):
            return await self._route_container(payload)

    async def _route_container(self, payload: ContainerBaseRequest):
        """Route a container request over the miner's REST API."""
        logger.info(
            _m(
                "Routing handle_container to REST API",
                extra=get_extra_info({
                    "miner_hotkey": payload.miner_hotkey,
                    "executor_id": payload.executor_id,
                    "request_type": str(payload.message_type),
                }),
            ),
        )
        return await self._handle_container(payload)

    @for_payload_miner
    async def get_pod_logs(self, payload: GetPodLogsRequestFromServer) -> PodLogsResponseToServer:
        """Get pod logs over the miner's REST API."""
        logger.info(
            _m(
                "Routing get_pod_logs to REST API",
                extra=get_extra_info({
                    "miner_hotkey": payload.miner_hotkey,
                    "executor_id": payload.executor_id,
                }),
            ),
        )
        return await self._get_pod_logs(payload)

    @for_payload_miner
    async def add_debug_ssh_key(self, payload: AddDebugSshKeyRequest) -> DebugSshKeyAdded:
        """Add debug SSH key over the miner's REST API."""
        logger.info(
            _m(
                "Routing add_debug_ssh_key to REST API",
                extra=get_extra_info({
                    "miner_hotkey": payload.miner_hotkey,
                    "executor_id": payload.executor_id,
                }),
            ),
        )
        return await self._add_debug_ssh_key(payload)

    async def _log_ssh_key_removal_after_reply(self, remove_ssh_key: Awaitable[bool], log_extra: dict) -> None:
        # the removal logs its own failure; this line puts it after the reply in the log
        started_ms = now_ms()
        try:
            ssh_key_removed = await remove_ssh_key
        except asyncio.CancelledError:
            # a delete's wait for the steps after the reply timed out, or the connector stops
            logger.warning(
                _m(
                    "Validator SSH key removal after reply cancelled; the key may stay at the miner",
                    extra=get_extra_info({**log_extra, "duration_ms": now_ms() - started_ms}),
                )
            )
            raise
        logger.info(
            _m(
                "Validator SSH key removal after reply finished",
                extra=get_extra_info({**log_extra, "removed": ssh_key_removed, "duration_ms": now_ms() - started_ms}),
            )
        )

    async def _handle_container(self, payload: ContainerBaseRequest):
        """REST API version of handle_container."""
        my_key: bittensor.Keypair = settings.get_bittensor_wallet().get_hotkey()
        default_extra = {
            "miner_hotkey": payload.miner_hotkey,
            "executor_id": payload.executor_id,
            "pod_id": payload.pod_id,
            "workload_kind": payload.workload_kind.value,
            "executor_ip": payload.miner_address,
            "executor_port": payload.miner_port,
            "container_request_type": str(payload.message_type),
        }

        docker_service = DockerService(
            ssh_service=self.ssh_service,
            redis_service=self.redis_service,
            attestation_service=self.attestation_service,
            backend_client=self.backend_client,
        )

        asking_miner = False
        try:
            base_url = miner_base_url(payload.miner_address, payload.miner_port)
            # Generate SSH key and send it to miner
            private_key, public_key = self.ssh_service.generate_ssh_key(my_key.ss58_address)

            upload_nonce = upload_nonce_for_miner(payload.miner_hotkey)
            await first_owner_hotkeys_read()  # DAH-6740: never sign against the empty map of a restart
            ssh_request = SSHPubKeySubmitRequest(
                public_key=public_key,
                validator_signature=self.rest.sign_validator_pubkey(my_key, public_key, nonce=upload_nonce),
                validator_miner_signature=self.rest.sign_validator_pubkey(
                    my_key, public_key, nonce=upload_nonce, miner_hotkey=payload.miner_hotkey
                ),
                owner_hotkey_signatures=self.rest.owner_hotkey_signatures(
                    my_key, public_key, upload_nonce, payload.miner_hotkey
                ),
                executor_id=payload.executor_id,
                is_rental_request=isinstance(payload, ContainerCreateRequest),
                miner_hotkey=payload.miner_hotkey,
                nonce=upload_nonce,
            )

            logger.info(
                _m("Sent SSH key to miner via REST API.", extra=get_extra_info(default_extra)),
            )

            # A restarting miner refuses connections for about a minute. Every request waits that out instead of
            # failing (a create the renter's pod, a backup its hourly slot); a resubmitted key is harmless, the
            # removal drops every copy.
            deadline = time.monotonic() + MINER_RESTART_WAIT_S
            asking_miner = True
            while True:
                # The miner accepts a signed timestamp for 10 s only, so each attempt signs anew.
                headers = self.rest.auth_headers(my_key, payload.miner_hotkey)
                headers["Content-Type"] = "application/json"
                try:
                    status, response_data = await self.rest.request(
                        method="POST",
                        url=f"{base_url}/api/validator/ssh-pubkey-submit",
                        json_data=self.rest.serialize_request(ssh_request),
                        headers=headers,
                        timeout=REST_CONTAINER_OP_TIMEOUT,
                        log_extra=default_extra,
                        operation_name="SSH key submit",
                    )
                    # A request held up (a restarting miner, or a busy one at the top of the hour when the hourly
                    # backups start) reaches it after the signature aged out. The miner refused it before acting,
                    # so any request, not only a create, is signed anew and resent.
                    stale = status == 401 and "too old" in str(response_data)
                    if not stale or time.monotonic() >= deadline:
                        break
                except (aiohttp.ClientConnectorError, aiohttp.ConnectionTimeoutError) as exc:
                    # refused, or a connect nobody answered: it never reached the miner, so its rental hook did not
                    # run and a resubmit must run it. A read timeout may have run it, and the hook is not idempotent:
                    # that create fails. A non-public miner address stays non-public, so that one fails at once.
                    if isinstance(getattr(exc, "os_error", None), NonPublicAddressError) or time.monotonic() >= deadline:
                        raise
                await asyncio.sleep(MINER_RESTART_RETRY_S)
            asking_miner = False

            if status != 200 or response_data is None:
                error_msg = "Failed to submit SSH key"
                if response_data:
                    error_msg = f"{error_msg}: {response_data}"
                return self.container_error_reply(
                    payload=payload,
                    msg=error_msg,
                    error_code=FailedContainerErrorCodes.FailedMsgFromMiner,
                )

            msg = parse_miner_response(response_data)

            # Track whether SSH key was successfully accepted
            ssh_key_accepted = False

            if isinstance(msg, AcceptSSHKeyRequest):
                ssh_key_accepted = True
                logger.info(
                    _m(
                        "Received AcceptSSHKeyRequest via REST API",
                        extra=get_extra_info({**default_extra, "msg": str(msg)}),
                    ),
                )

                try:
                    executor = msg.executors[0]
                except Exception:
                    executor = None

                if executor is None or executor.uuid != payload.executor_id:
                    log_text, error_code = _missing_executor_failure(msg, payload.executor_id, default_extra)

                    # Remove SSH key only if it was accepted
                    if ssh_key_accepted:
                        await self.rest.remove_ssh_key(
                            base_url=base_url,
                            my_key=my_key,
                            public_key=public_key,
                            miner_hotkey=payload.miner_hotkey,
                            executor_id=payload.executor_id,
                            log_extra=default_extra,
                        )

                    # the node-left delete's endpoint may be the replacement's by now: the entry keyed by it is
                    # not the left node's (DAH-6531)
                    if executor and not isinstance(payload, ContainerDeleteOnNodeLeftRequest):
                        logger.info(
                            _m(
                                "Remove rented machine from redis",
                                extra=get_extra_info(default_extra),
                            ),
                        )
                        await self.redis_service.remove_rented_machine(executor)

                    return self.container_error_reply(
                        payload=payload,
                        msg=log_text,
                        error_code=error_code,
                    )

                renting_in_progress = await self.redis_service.renting_in_progress(payload.miner_hotkey, payload.executor_id, payload.pod_id)
                if renting_in_progress and not _bypasses_renting_in_progress(payload):
                    log_text = _m(
                        "Decline renting pod request. Renting is still in progress",
                        extra=get_extra_info(default_extra),
                    )

                    # Remove SSH key only if it was accepted
                    if ssh_key_accepted:
                        await self.rest.remove_ssh_key(
                            base_url=base_url,
                            my_key=my_key,
                            public_key=public_key,
                            miner_hotkey=payload.miner_hotkey,
                            executor_id=payload.executor_id,
                            log_extra=default_extra,
                        )

                    return self.container_error_reply(
                        payload=payload,
                        msg=log_text,
                        error_code=FailedContainerErrorCodes.RentingInProgress,
                    )

                # Get private key for ssh connection - asyncssh
                ssh_pkey = asyncssh.import_private_key(
                    self.ssh_service.decrypt_payload(
                        my_key.ss58_address, private_key.decode("utf-8")
                    )
                )

                # Handle different container request types
                result = None
                if isinstance(payload, ContainerCreateRequest):
                    # DAH-2272: no pre-flag port-check removal here. The probe
                    # force-remove lives inside create_container (right before
                    # `docker run`, AFTER add_pending_pod sets the pending-pod
                    # flag), so a probe killed by the rental is covered by
                    # PortConnectivityCheck's renting_in_progress tolerate.
                    # Removing a probe here would run while renting_in_progress
                    # is still False and wrongly ding the miner's sysbox score.
                    logger.info(
                        _m(
                            "Creating container",
                            extra=get_extra_info(
                                {**default_extra, "payload": str(payload)}
                            ),
                        ),
                    )
                    # DAH-3436 (review): shared with the rental probe's create, see executor_create_exclusion
                    async with self.redis_service.executor_create_exclusion(payload.executor_id, payload.pod_id):
                        customer_creates.reached_create_container(payload)
                        result = await docker_service.create_container(
                            payload,
                            executor,
                            my_key,
                            private_key.decode("utf-8"),
                        )
                elif isinstance(payload, ContainerDeleteRequest):
                    logger.info(
                        _m(
                            "Deleting container",
                            extra=get_extra_info(
                                {**default_extra, "payload": str(payload)}
                            ),
                        ),
                    )
                    result = await docker_service.delete_container(
                        payload,
                        executor,
                        my_key,
                        private_key.decode("utf-8"),
                    )
                elif isinstance(payload, ContainerStopRequest):
                    # DAH-5510: the platform stops a moved pod's old container on the node it left
                    result = await docker_service.stop_container(payload, executor, my_key, private_key.decode("utf-8"))
                elif isinstance(payload, ContainerStartRequest):
                    result = await docker_service.start_container(payload, executor, my_key, private_key.decode("utf-8"))
                elif isinstance(payload, AddSshPublicKeyRequest):
                    logger.info(
                        _m(
                            "adding ssh key to container",
                            extra=get_extra_info(
                                {**default_extra, "payload": str(payload)}
                            ),
                        ),
                    )
                    result = await docker_service.add_ssh_key(
                        payload,
                        executor,
                        my_key,
                        private_key.decode("utf-8"),
                    )
                elif isinstance(payload, RemoveSshPublicKeysRequest):
                    result = await docker_service.remove_ssh_keys(payload, executor, my_key, private_key.decode("utf-8"))
                elif isinstance(payload, InstallJupyterServerRequest):
                    result = await docker_service.install_jupyter_server(payload, executor, my_key, private_key.decode("utf-8"))
                elif isinstance(payload, ResetPodGpuRequest):
                    result = await docker_service.reset_pod_gpus(payload, executor, my_key, private_key.decode("utf-8"))
                elif isinstance(payload, LockPodGpuClocksRequest):
                    result = await docker_service.lock_pod_gpu_clocks(payload, executor, my_key, private_key.decode("utf-8"))
                elif isinstance(payload, BackupContainerRequest):
                    result = await self.storage.handle_backup_container_req(executor, payload, ssh_pkey, docker_service)
                elif isinstance(payload, RestoreContainerRequest):
                    result = await self.storage.handle_restore_container_req(executor, payload, ssh_pkey, docker_service)
                elif isinstance(payload, CancelStorageOperationRequest):
                    result = await self.storage.handle_cancel_storage_operation_req(executor, payload, ssh_pkey, docker_service)
                else:
                    log_text = _m(
                        "Unexpected request",
                        extra=get_extra_info(
                            {**default_extra, "payload": str(payload)}
                        ),
                    )
                    result = self.container_error_reply(
                        payload=payload,
                        msg=log_text,
                        error_code=FailedContainerErrorCodes.UnknownError,
                    )

                # Remove SSH key after operation only if it was accepted
                if ssh_key_accepted:
                    remove_ssh_key = self.rest.remove_ssh_key(
                        base_url=base_url,
                        my_key=my_key,
                        public_key=public_key,
                        miner_hotkey=payload.miner_hotkey,
                        executor_id=payload.executor_id,
                        log_extra=default_extra,
                    )
                    # a failed start's (or edit undo's) background stop retry reconnects with this key
                    stop_retry = half_started_stop_retry(executor.uuid, payload.pod_id)
                    if stop_retry is not None:
                        remove_ssh_key = _remove_ssh_key_after_stop_retry(stop_retry, remove_ssh_key)
                    if isinstance(payload, ContainerCreateRequest):
                        # DAH-3980: a create's reply does not wait for the miner
                        create_steps_after_reply.start(
                            payload.pod_id,
                            executor_key(payload),
                            self._log_ssh_key_removal_after_reply(remove_ssh_key, default_extra),
                        )
                    elif stop_retry is not None:
                        # the reply does not wait out the retry's backoff
                        removal = asyncio.create_task(self._log_ssh_key_removal_after_reply(remove_ssh_key, default_extra))
                        _KEY_REMOVALS_AFTER_STOP_RETRY.add(removal)
                        removal.add_done_callback(_KEY_REMOVALS_AFTER_STOP_RETRY.discard)
                    else:
                        await remove_ssh_key

                return result

            elif isinstance(msg, FailedRequest):
                log_text = _m(
                    "Error: Miner failed job",
                    extra=get_extra_info({**default_extra, "msg": str(msg)}),
                )

                return self.container_error_reply(
                    payload=payload,
                    msg=log_text,
                    error_code=FailedContainerErrorCodes.FailedMsgFromMiner,
                )
            else:
                log_text = _m(
                    "Error: Unexpected msg",
                    extra=get_extra_info({**default_extra, "msg": str(msg)}),
                )

                return self.container_error_reply(
                    payload=payload,
                    msg=log_text,
                    error_code=FailedContainerErrorCodes.UnknownError,
                )
        except Exception as e:
            log_text = _m(
                "Resulted in an exception",
                extra=get_extra_info({**default_extra, "error": get_error_details(e)}),
            )
            # DAH-7816: a delete whose miner request failed (a timeout, an HTML 502) never reached the node, like one the
            # miner refused. Creates keep ExceptionError.
            error_code = FailedContainerErrorCodes.ExceptionError
            if asking_miner and isinstance(payload, ContainerDeleteRequest):
                error_code = FailedContainerErrorCodes.FailedMsgFromMiner
            return self.container_error_reply(payload=payload, msg=log_text, error_code=error_code)

    async def _get_pod_logs(self, payload: GetPodLogsRequestFromServer) -> PodLogsResponseToServer:
        """REST API version of get_pod_logs."""
        my_key: bittensor.Keypair = settings.get_bittensor_wallet().get_hotkey()
        default_extra = {
            "miner_hotkey": payload.miner_hotkey,
            "pod_id": payload.pod_id,
            "executor_id": payload.executor_id,
            "executor_ip": payload.miner_address,
            "executor_port": payload.miner_port,
            "container_name": payload.container_name,
        }

        try:
            base_url = miner_base_url(payload.miner_address, payload.miner_port)
            headers = self.rest.auth_headers(my_key, payload.miner_hotkey)
            headers["Content-Type"] = "application/json"

            logs_request = GetPodLogsRequest(
                container_name=payload.container_name,
                pod_id=payload.pod_id,
                executor_id=payload.executor_id,
                miner_hotkey=payload.miner_hotkey,
            )

            logger.info(
                _m("Getting logs from executor via REST API", extra=get_extra_info(default_extra)),
            )

            status, response_data = await self.rest.request(
                method="POST",
                url=f"{base_url}/api/validator/pod-logs",
                json_data=self.rest.serialize_request(logs_request),
                headers=headers,
                timeout=REST_POD_LOGS_TIMEOUT,
                log_extra=default_extra,
                operation_name="pod logs",
            )

            if status != 200 or response_data is None:
                error_msg = "Failed to get pod logs"
                if response_data:
                    error_msg = f"{error_msg}: {response_data}"
                log_text = _m(
                    "Error: FailedRequest",
                    extra=get_extra_info({**default_extra, "error": error_msg}),
                )
                logger.error(log_text)
                return FailedGetPodLogs(
                    miner_hotkey=payload.miner_hotkey,
                    pod_id=payload.pod_id,
                    executor_id=payload.executor_id,
                    container_name=payload.container_name,
                    msg=str(log_text),
                )

            msg = parse_miner_response(response_data)

            if isinstance(msg, PodLogsResponse):
                logger.info(
                    _m(
                        "Pod Log result via REST API",
                        extra=get_extra_info({**default_extra, "logs": len(msg.logs)}),
                    )
                )
                return PodLogsResponseToServer(
                    miner_hotkey=payload.miner_hotkey,
                    pod_id=payload.pod_id,
                    executor_id=payload.executor_id,
                    container_name=payload.container_name,
                    logs=msg.logs
                )

            elif isinstance(msg, FailedRequest):
                log_text = _m(
                    "Error: FailedRequest",
                    extra=get_extra_info({**default_extra, "msg": str(msg)}),
                )
                logger.error(log_text)

                return FailedGetPodLogs(
                    miner_hotkey=payload.miner_hotkey,
                    pod_id=payload.pod_id,
                    executor_id=payload.executor_id,
                    container_name=payload.container_name,
                    msg=str(log_text),
                )

            else:
                log_text = _m(
                    "Error: Unexpected msg",
                    extra=get_extra_info({**default_extra, "msg": str(msg)}),
                )
                logger.error(log_text)

                return FailedGetPodLogs(
                    miner_hotkey=payload.miner_hotkey,
                    pod_id=payload.pod_id,
                    executor_id=payload.executor_id,
                    container_name=payload.container_name,
                    msg=str(log_text),
                )

        except Exception as e:
            log_text = _m(
                "Resulted in an exception",
                extra=get_extra_info({**default_extra, "error": get_error_details(e)}),
            )
            logger.error(log_text)

            return FailedGetPodLogs(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                container_name=payload.container_name,
                msg=str(log_text),
            )

    async def _add_debug_ssh_key(self, payload: AddDebugSshKeyRequest) -> DebugSshKeyAdded:
        """REST API version of add_debug_ssh_key."""
        my_key: bittensor.Keypair = settings.get_bittensor_wallet().get_hotkey()
        default_extra = {
            "miner_hotkey": payload.miner_hotkey,
            "executor_id": payload.executor_id,
            "executor_ip": payload.miner_address,
            "executor_port": payload.miner_port,
        }

        try:
            # DAH-6740: never sign against the empty map of a restart; wait before the 10 s auth headers are made
            await first_owner_hotkeys_read()
            base_url = miner_base_url(payload.miner_address, payload.miner_port)
            headers = self.rest.auth_headers(my_key, payload.miner_hotkey)
            headers["Content-Type"] = "application/json"

            upload_nonce = upload_nonce_for_miner(payload.miner_hotkey)
            ssh_request = SSHPubKeySubmitRequest(
                public_key=payload.public_key,
                validator_signature=self.rest.sign_validator_pubkey(my_key, payload.public_key, nonce=upload_nonce),
                validator_miner_signature=self.rest.sign_validator_pubkey(
                    my_key, payload.public_key, nonce=upload_nonce, miner_hotkey=payload.miner_hotkey
                ),
                owner_hotkey_signatures=self.rest.owner_hotkey_signatures(
                    my_key, payload.public_key, upload_nonce, payload.miner_hotkey
                ),
                executor_id=payload.executor_id,
                is_rental_request=False,
                miner_hotkey=payload.miner_hotkey,
                nonce=upload_nonce,
            )

            logger.info(
                _m("Sent SSH key to miner via REST API.", extra=get_extra_info(default_extra)),
            )

            status, response_data = await self.rest.request(
                method="POST",
                url=f"{base_url}/api/validator/ssh-pubkey-submit",
                json_data=self.rest.serialize_request(ssh_request),
                headers=headers,
                timeout=REST_SSH_SUBMIT_TIMEOUT,
                log_extra=default_extra,
                operation_name="SSH key submit (debug)",
            )

            if status != 200 or response_data is None:
                error_msg = "Failed to add debug public key"
                if response_data:
                    error_msg = f"{error_msg}: {response_data}"
                log_text = _m(
                    "Error: Failed to add debug public key",
                    extra=get_extra_info({**default_extra, "error": error_msg}),
                )
                logger.error(log_text)
                return FailedAddDebugSshKey(
                    miner_hotkey=payload.miner_hotkey,
                    executor_id=payload.executor_id,
                    msg=str(log_text),
                )

            msg = parse_miner_response(response_data)

            # Track whether SSH key was successfully accepted
            ssh_key_accepted = False

            if isinstance(msg, AcceptSSHKeyRequest):
                ssh_key_accepted = True
                logger.info(
                    _m(
                        "Received AcceptSSHKeyRequest via REST API",
                        extra=get_extra_info({**default_extra, "msg": str(msg)}),
                    ),
                )

                try:
                    executor = msg.executors[0]
                except Exception:
                    executor = None

                if executor is None or executor.uuid != payload.executor_id:
                    log_text = _ssh_key_not_accepted_text(msg.executors, default_extra)
                    logger.error(log_text)

                    # Remove SSH key only if it was accepted
                    if ssh_key_accepted:
                        await self.rest.remove_ssh_key(
                            base_url=base_url,
                            my_key=my_key,
                            public_key=payload.public_key,
                            miner_hotkey=payload.miner_hotkey,
                            executor_id=payload.executor_id,
                            log_extra=default_extra,
                        )

                    return FailedAddDebugSshKey(
                        miner_hotkey=payload.miner_hotkey,
                        executor_id=payload.executor_id,
                        msg=str(log_text),
                    )

                logger.info(
                    _m(
                        "Added debug public key",
                        extra=get_extra_info(default_extra),
                    ),
                )

                return DebugSshKeyAdded(
                    miner_hotkey=payload.miner_hotkey,
                    executor_id=payload.executor_id,
                    address=executor.address,
                    port=executor.port,
                    ssh_username=executor.ssh_username,
                    ssh_port=executor.ssh_port,
                )

            else:
                log_text = _m(
                    "Error: Failed to add debug public key",
                    extra=get_extra_info({**default_extra, "msg": str(msg)}),
                )
                logger.error(log_text)

                return FailedAddDebugSshKey(
                    miner_hotkey=payload.miner_hotkey,
                    executor_id=payload.executor_id,
                    msg=str(log_text),
                )

        except Exception as e:
            log_text = _m(
                "Resulted in an exception",
                extra=get_extra_info({**default_extra, "error": get_error_details(e)}),
            )
            logger.error(log_text, exc_info=True)

            return FailedAddDebugSshKey(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                msg=str(log_text),
            )
