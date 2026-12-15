import asyncio
import json
import logging
import secrets
import time
from collections.abc import Callable, Coroutine
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from functools import partial
from typing import Annotated, Optional, Union
from uuid import UUID

import aiohttp
import bittensor
import pydantic
from datura.requests.miner_requests import ExecutorSSHInfo, PodLog
from fastapi import Depends

from clients.miner_portal_api import MinerPortalAPI
from core.config import settings
from core.utils import _m, get_extra_info
from daos.executor import ExecutorDao
from dependencies.signer import get_central_signer
from models.executor import Executor
from services.node_address import executor_session
from services.ssh_service import MinerSSHService
from services.validator_trust_service import validator_trust

from protocol.miner_portal_request import (
    ExecutorAdded,
    AddExecutorFailed,
    SyncExecutorMinerPortalRequest,
    SyncExecutorMinerPortalSuccess,
    SyncExecutorMinerPortalFailed,
    SyncExecutorCentralMinerSuccess,
    SyncExecutorCentralMinerFailed,
    UpdateExecutorRequest,
    ExecutorUpdated,
    ExecutorUpdateFailed,
    DeleteExecutorRequest,
    ExecutorDeleted,
    ExecutorDeleteFailed,
)

logger = logging.getLogger(__name__)

# DAH-3593: an executor that does not answer its SSH-key call is logged once per this window,
# at WARNING, with how many calls were folded into that line; the calls in between are DEBUG.
# 27,900 ERROR lines in two days came from this path, one per executor per validator request,
# and every one had an empty error text (aiohttp's TimeoutError has no message).
UNREACHABLE_EXECUTOR_LOG_WINDOW_SECONDS = 300.0
# what "did not answer" means: a timeout, a refused or dropped socket. A 200 with a body the miner
# cannot parse is the executor misbehaving and keeps its ERROR.
_UNREACHABLE_ERRORS: tuple[type[BaseException], ...] = (
    asyncio.TimeoutError,
    aiohttp.ClientConnectionError,
    OSError,
)
# an upload whose 200 body was cut off mid-transfer was interrupted, not answered: ask again
_UPLOAD_RETRY_ERRORS = (*_UNREACHABLE_ERRORS, aiohttp.ClientPayloadError)


def _describe_error(error: BaseException) -> str:
    """`str(e)`, or the class name when the exception carries no text (aiohttp timeouts)."""
    text = str(error)
    return f"{type(error).__name__}: {text}" if text else type(error).__name__


class _UnreachableExecutorLog:
    """Folds repeated request failures per executor into one WARNING per window."""

    def __init__(self, window_seconds: float = UNREACHABLE_EXECUTOR_LOG_WINDOW_SECONDS):
        self.window_seconds = window_seconds
        self._last_warned_at: dict[str, float] = {}
        self._folded: dict[str, int] = {}

    def warn(self, executor_id: str, message: str, extra: dict, error: BaseException) -> None:
        now = time.monotonic()
        last = self._last_warned_at.get(executor_id)
        fields = {**extra, "reason": "executor_unreachable", "error": _describe_error(error)}
        if last is not None and now - last < self.window_seconds:
            self._folded[executor_id] = self._folded.get(executor_id, 0) + 1
            logger.debug(_m(message, extra=get_extra_info(fields)))
            return
        folded = self._folded.pop(executor_id, 0)
        self._last_warned_at[executor_id] = now
        # executors that went quiet for a whole window drop out, so the map is bounded by the
        # executors that failed recently, not by every executor ever seen
        for stale in [k for k, t in self._last_warned_at.items() if now - t >= self.window_seconds]:
            self._last_warned_at.pop(stale, None)
            self._folded.pop(stale, None)
        logger.warning(
            _m(
                message,
                extra=get_extra_info({
                    **fields,
                    "folded_since_last_line": folded,
                    "window_seconds": self.window_seconds,
                }),
            )
        )


_unreachable_executor_log = _UnreachableExecutorLog()

# One upload that timed out or had its socket reset left a rented node out of the miner's answer
# for the whole cycle: the validator wrote RENTED_EXECUTOR_NOT_LISTED and the backend hid the node.
# An executor that did not answer is asked again, inside a budget counted from the validator's
# request: the validator waits 30 s (REST_SSH_SUBMIT_TIMEOUT) for the whole answer, which on a
# rental with a RENTAL_REQUEST_HOOK also includes the hook call, so only then the uploads leave it its time.
VALIDATOR_SSH_SUBMIT_TIMEOUT_SECONDS = 30.0
RENTAL_REQUEST_HOOK_TIMEOUT_SECONDS = 5.0
# the validator's 30 s also covers its connect, auth and request upload before registration starts, and the reply
UPLOAD_SSH_KEY_RESPONSE_MARGIN_SECONDS = 5.0
UPLOAD_SSH_KEY_ATTEMPTS = 3
UPLOAD_SSH_KEY_ATTEMPT_TIMEOUT_SECONDS = 10.0
UPLOAD_SSH_KEY_BUDGET_SECONDS = VALIDATOR_SSH_SUBMIT_TIMEOUT_SECONDS - UPLOAD_SSH_KEY_RESPONSE_MARGIN_SECONDS
UPLOAD_SSH_KEY_RETRY_DELAY_SECONDS = 1.0
MINER_IDENTITY_TIMEOUT_SECONDS = 3.0
REMOVE_SSH_KEY_BUDGET_SECONDS = 8.0
BULK_CONNECTION_LIMIT = 6000
TARGETED_CONNECTION_LIMIT = 64
# Keep a lane open for rentals and cleanup. Retries and discovery cannot fill the first-attempt pool.
_bulk_slots = asyncio.Semaphore(BULK_CONNECTION_LIMIT)
_targeted_slots = asyncio.Semaphore(TARGETED_CONNECTION_LIMIT)
_retry_slots = asyncio.Semaphore(1536)
_identity_slots = asyncio.Semaphore(512)

# a retry with less time than this left cannot get the executor's answer (it collects attestation)
UPLOAD_SSH_KEY_MIN_ATTEMPT_SECONDS = 3.0
# the validator's clock starts when it signs the request; a request queued longer than this is read as clock skew
MAX_REQUEST_PICKUP_LAG_SECONDS = 10.0
# an executor's SSH-key answer is ~2 KB (more with attestation evidence); the miner serves every
# provider from one process, so it reads no more than this from any executor
MAX_EXECUTOR_ANSWER_BYTES = 4 * 1024 * 1024
# /pod_logs returns one container's events from the executor's log file, which it keeps under 50 MiB
MAX_POD_LOGS_ANSWER_BYTES = 64 * 1024 * 1024


# a refusal is relayed to the validator and shown to the provider; an executor answers {"detail": "..."}
MAX_REFUSAL_CHARS = 200


def _refusal_text(status: int, body: str) -> str:
    """`HTTP <status>: <the executor's detail>`, or the start of its body when that is no FastAPI error."""
    try:
        detail = json.loads(body).get("detail")
    except (ValueError, AttributeError):
        detail = None
    text = detail if isinstance(detail, str) else body
    return f"HTTP {status}: {' '.join(text.split())}"[:MAX_REFUSAL_CHARS]


class ExecutorAnswerTooLarge(Exception):
    pass


async def _read_capped(response: aiohttp.ClientResponse, limit: int = MAX_EXECUTOR_ANSWER_BYTES) -> bytes:
    """The response body, or ExecutorAnswerTooLarge once it passes `limit` (counted after decompression)."""
    if (response.content_length or 0) > limit:
        raise ExecutorAnswerTooLarge(f"answer of {response.content_length} bytes, limit {limit}")
    body = bytearray()
    async for chunk in response.content.iter_chunked(64 * 1024):
        body += chunk
        if len(body) > limit:
            raise ExecutorAnswerTooLarge(f"answer over {limit} bytes")
    return bytes(body)


class PortalExecutor(pydantic.BaseModel):
    """Read-only roster entry. Portal lookups never need SQLAlchemy session tracking."""

    uuid: UUID
    address: str
    port: int
    validator: str
    price_per_gpu: float | None = None


async def _executor_own_hotkey(session, executor: Executor | PortalExecutor, deadline: float) -> str | None:
    async with _identity_slots:
        if time.monotonic() >= deadline:
            return None
        return await _read_identity(session, executor, deadline)


async def _read_identity(session: aiohttp.ClientSession, executor: Executor | PortalExecutor, deadline: float) -> str | None:  # type only  # noqa: TID251
    """The miner hotkey the executor says it is set up for (its public /miner-identity), None when it does not answer.

    Not trusted for anything but picking which owner signature to relay: the executor checks that signature against its
    own setting. Every executor that reads owner_hotkey_signatures also serves /miner-identity (DAH-5729 came first).
    """
    nonce = secrets.token_hex(16)
    timeout = aiohttp.ClientTimeout(total=max(0.5, min(MINER_IDENTITY_TIMEOUT_SECONDS, deadline - time.monotonic())))
    try:
        async with session.get(
            f"http://{executor.address}:{executor.port}/miner-identity", params={"nonce": nonce}, timeout=timeout,
            allow_redirects=False,
        ) as response:
            if response.status != 200:
                return None
            answer = json.loads(await _read_capped(response))
    except (*_UPLOAD_RETRY_ERRORS, ExecutorAnswerTooLarge, ValueError):
        return None
    if not isinstance(answer, dict) or answer.get("nonce") != nonce or not isinstance(answer.get("miner_hotkey"), str):
        return None
    return answer["miner_hotkey"]


# executor uuid -> the hotkey its /miner-identity last named; read off the upload path so it never spends an upload's deadline
_executor_own_hotkeys: dict[str, str] = {}
_identity_reads: set[asyncio.Task] = set()


async def _learn_own_hotkey(executor: Executor | PortalExecutor, deadline: float) -> None:
    # Discovery may outlive a fast upload. Open its session only once a slot is available.
    try:
        async with asyncio.timeout_at(deadline), _identity_slots:
            if time.monotonic() >= deadline:
                return
            async with executor_session() as session:
                own = await _read_identity(session, executor, deadline)
            if own:
                _executor_own_hotkeys.setdefault(str(executor.uuid), own)
    except TimeoutError:
        return


def _learn_own_hotkey_later(executor: Executor | PortalExecutor, operation: "_KeyOperation | None", deadline: float) -> None:
    task = asyncio.create_task(_learn_own_hotkey(executor, deadline))
    _identity_reads.add(task)
    task.add_done_callback(_identity_reads.discard)
    if operation:
        operation.identity_reads.add(task)
        task.add_done_callback(operation.identity_reads.discard)


@dataclass
class _KeyOperation:
    session: aiohttp.ClientSession  # noqa: TID251
    signature: str
    slots: asyncio.Semaphore
    identity_reads: set[asyncio.Task] = field(default_factory=set)
    first_attempt_at: float | None = None
    last_attempt_at: float = 0
    timeouts: int = 0
    skipped_retries: int = 0

    def record_start(self, now: float) -> None:
        if self.first_attempt_at is None:
            self.first_attempt_at = now
        self.last_attempt_at = now


def _deadline(budget: float, requested_at: float | None, received_at: float | None) -> float:
    # Signing and local queue time overlap. Clock skew cannot give the request extra time.
    now = time.monotonic()
    age = max(0.0, time.time() - requested_at) if requested_at is not None else 0.0
    if not settings.CENTRAL_MODE:
        age = min(age, MAX_REQUEST_PICKUP_LAG_SECONDS)
    deadline = min(now - age, received_at if received_at is not None else now) + budget
    if settings.CENTRAL_MODE and deadline <= now:
        raise TimeoutError("Key operation deadline expired before executor lookup")
    return deadline


@asynccontextmanager
async def _lookup_budget(deadline: float | None):
    try:
        async with asyncio.timeout_at(deadline):
            yield
    except TimeoutError as error:
        raise TimeoutError("Executor lookup timed out") from error


class PubkeyRegistration(pydantic.BaseModel):
    """DAH-3338: the outcome of register_pubkey, known executors apart from accepting ones.

    The validator used to read "no executor accepted" as "invalid executor id", which is wrong
    for a node the miner lists but cannot reach — the case behind most of the 7-day count of
    "Invalid executor id" rent and delete failures.
    """

    # Every executor the miner lists for the validator (and the executor_id filter, when given).
    known_executor_ids: list[str]
    # The subset that accepted the key, with the SSH info the validator connects with.
    accepted: list[ExecutorSSHInfo]
    # The ones that answered the upload with a refusal: id -> the node's answer.
    refused: dict[str, str] = pydantic.Field(default_factory=dict)


class ExecutorService:
    def __init__(
        self,
        executor_dao: Annotated[ExecutorDao | None, Depends(ExecutorDao)],
        ssh_service: Annotated[MinerSSHService | None, Depends(MinerSSHService)],
        signer: Annotated[bittensor.Keypair | None, Depends(get_central_signer)] = None,
    ):
        self.signer = signer
        self.executor_dao = executor_dao
        self.ssh_service = ssh_service

    async def test_executor_connectivity(self, executor: Executor) -> tuple[bool, str]:
        """
        Test executor connectivity by checking the executor HTTP API health.

        :param executor: Executor to test
        :return: True if connectivity test passed, False otherwise
        """
        try:
            timeout = aiohttp.ClientTimeout(total=10)
            url = f"http://{executor.address}:{executor.port}/version"
            async with executor_session(timeout=timeout) as session:
                async with session.get(url, allow_redirects=False) as response:
                    if response.status != 200:
                        return False, f"Executor health check failed with status {response.status}"
            return True, "Connectivity test passed - proceeding to save executor"

        except Exception as e:
            return False, f"Connectivity test failed: {str(e)}"

    async def create(self, executor: Executor) -> Union[ExecutorAdded, AddExecutorFailed]:
        try:
            # no try/except around the lookup: a swallowed database fault leaves the session in an
            # aborted transaction, and the insert below then fails with InFailedSqlTransaction
            if self.executor_dao.find_one(executor.address, executor.port):
                return AddExecutorFailed(
                    executor_id=executor.uuid,
                    error=f"Executor with address {executor.address}:{executor.port} already exists",
                )

            # Test executor connectivity before saving to database
            logger.info("Testing executor connectivity at %s:%d...", executor.address, executor.port)

            connectivity_ok, log_text = await self.test_executor_connectivity(executor)

            if not connectivity_ok:
                return AddExecutorFailed(
                    executor_id=executor.uuid,
                    error=str(log_text),
                )

            logger.info("✅ Connectivity test passed - proceeding to save executor")

            self.executor_dao.save(executor)
            logger.info("Added executor (id=%s)", str(executor.uuid))
            return ExecutorAdded(
                executor_id=executor.uuid,
            )
        except Exception as e:
            # Rollback the session if there was an error
            self.executor_dao.session.rollback()

            log_text = _m(
                "❌ Failed to add executor",
                extra={
                    "executor_id": str(executor.uuid),
                    "address": executor.address,
                    "port": executor.port,
                    "validator": executor.validator,
                    "error": str(e),
                }
            )
            logger.error(log_text)
            return AddExecutorFailed(
                executor_id=executor.uuid,
                error=str(log_text),
            )

    def update(self, payload: UpdateExecutorRequest) -> Union[ExecutorUpdated, ExecutorUpdateFailed]:
        sent = payload.executor
        try:
            # only the fields the portal sent: an address edit (DAH-2865) carries no price or validator, and must keep
            # the ones this miner has, which may be newer than the portal's
            executor = self.executor_dao.find_by_uuid(sent.uuid)
            if executor is None:
                logger.warning("update for executor (id=%s): not on this miner, nothing updated", str(sent.uuid))
                return ExecutorUpdateFailed(
                    executor_id=sent.uuid,
                    error="executor is not on this miner",
                    not_on_miner=True,
                    edit_id=payload.edit_id,
                )
            for name in ("validator", "address", "port", "price_per_gpu"):
                if name in sent.model_fields_set:
                    setattr(executor, name, getattr(sent, name))
            self.executor_dao.session.commit()

            logger.info("Updated for executor (id=%s)", str(sent.uuid))
            return ExecutorUpdated(
                executor_id=sent.uuid,
            )
        except Exception as e:
            self.executor_dao.session.rollback()
            return ExecutorUpdateFailed(
                executor_id=sent.uuid,
                error=str(e),
            )

    def delete(self, payload: DeleteExecutorRequest) -> Union[ExecutorDeleted, ExecutorDeleteFailed]:
        executor_uuid = payload.executor.uuid
        try:
            # by uuid, never by address: a stale portal row at the same address:port deleted the live node there
            # (ticket-0591); a uuid this miner does not hold has nothing to delete
            if not self.executor_dao.delete_by_uuid(executor_uuid):
                logger.warning("delete for executor (id=%s): not on this miner, nothing deleted", str(executor_uuid))
                return ExecutorDeleted(executor_id=executor_uuid)

            logger.info("delete for executor (id=%s)", str(executor_uuid))
            return ExecutorDeleted(
                executor_id=executor_uuid,
            )
        except Exception as e:
            # the session is shared by every later request: left in a failed flush, each of them fails too
            self.executor_dao.session.rollback()
            return ExecutorDeleteFailed(
                executor_id=executor_uuid,
                error=str(e),
            )

    def sync_executor_miner_portal(self, request: SyncExecutorMinerPortalRequest) -> Union[SyncExecutorMinerPortalSuccess, SyncExecutorMinerPortalFailed]:
        try:
            for executor_payload in request.payload:
                executor = self.executor_dao.find_by_uuid(executor_payload.uuid)
                if executor:
                    executor.validator = executor_payload.validator
                    executor.address = executor_payload.address
                    executor.port = executor_payload.port
                    executor.price_per_gpu = executor_payload.price_per_gpu or executor.price_per_gpu
                    self.executor_dao.update_by_uuid(executor.uuid, executor)
                    logger.info("Updated executor (id=%s)", str(executor.uuid))
                else:
                    logger.warning("Executor not found: %s:%s, adding new executor", executor_payload.address, executor_payload.port)
                    self.executor_dao.save(
                        Executor(
                            uuid=executor_payload.uuid,
                            validator=executor_payload.validator,
                            address=executor_payload.address,
                            port=executor_payload.port,
                            price_per_gpu=executor_payload.price_per_gpu,
                        )
                    )

            return SyncExecutorMinerPortalSuccess()
        except Exception as e:
            self.executor_dao.session.rollback()
            log_text = _m(
                "Failed to sync executor miner portal",
                extra={
                    "error": str(e),
                }
            )
            logger.error(log_text)
            return SyncExecutorMinerPortalFailed(
                error=str(log_text),
            )

    def sync_executor_central_miner(self) -> Union[SyncExecutorCentralMinerSuccess, SyncExecutorCentralMinerFailed]:
        try:
            executors = self.executor_dao.get_all_executors()
            return SyncExecutorCentralMinerSuccess(
                payload=executors,
            )
        except Exception as e:
            log_text = _m("Failed to sync executor central miner", extra={"error": str(e)})
            logger.error(log_text)
            return SyncExecutorCentralMinerFailed(
                error=str(log_text),
            )

    async def get_executors_for_validator(
        self, validator_hotkey: str, miner_hotkey: str, executor_id: Optional[str] = None,
        host_keys: dict[str, str] | None = None,
        node_accounts: dict[str, dict] | None = None,
    ) -> list[Executor | PortalExecutor]:
        """`host_keys`, when given, is filled (central mode) with each node's SSH host key as the portal recorded it
        at registration, by executor id, from the same portal read as the list (DAH-5729). `node_accounts` likewise
        gets the hotkeys and account claim the portal checked the node against (`node_hotkeys`, `account_claim`,
        DAH-6539)."""
        # the trusted validator also gets the rows keyed to a validator this miner trusted before
        served_keys = validator_trust.served_keys(validator_hotkey)
        if not settings.CENTRAL_MODE:
            return self.executor_dao.get_executors_for_validator(served_keys, executor_id)

        portal_rows = await MinerPortalAPI.fetch_executors(miner_hotkey, executor_id, signer=self.signer)
        logger.info(
            _m(
                "Fetched executors from portal",
                extra=get_extra_info({"miner_hotkey": miner_hotkey, "executor_id": executor_id, "executors": len(portal_rows)}),
            ),
        )

        # Expected fields per executor from portal: uuid, validator, address, port, price_per_gpu
        roster: list[Executor | PortalExecutor] = []
        for item in portal_rows:
            try:
                if item.get("validator_hotkey") not in served_keys:
                    continue

                uuid = UUID(item.get("id"))
                if host_keys is not None and item.get("ssh_host_key"):
                    host_keys[str(uuid)] = item["ssh_host_key"]
                if node_accounts is not None and item.get("node_hotkeys"):
                    node_accounts[str(uuid)] = {
                        "hotkeys": [str(h) for h in item["node_hotkeys"]],
                        "claim": item.get("account_claim") or None,
                    }
                roster.append(
                    PortalExecutor(
                        uuid=uuid,
                        validator=item.get("validator_hotkey"),
                        address=item.get("executor_ip_address"),
                        port=int(item.get("executor_ip_port")),
                        price_per_gpu=item.get("price_per_gpu"),
                    )
                )
            except Exception as e:
                logger.error(
                    _m(
                        "Failed to parse executor from portal",
                        extra=get_extra_info({"error": str(e), "miner_hotkey": miner_hotkey}),
                    )
                )

        return roster

    async def send_pubkey_to_executor(
        self, executor: Executor | PortalExecutor, pubkey: str, validator_signature: str,
        nonce: str | None = None,
        miner_hotkey: str | None = None,
        validator_miner_signature: str | None = None,
        owner_hotkey_signatures: dict[str, str] | None = None,
        deadline: float | None = None,
        refusals: dict[str, str] | None = None,
        operation: _KeyOperation | None = None,
    ) -> ExecutorSSHInfo | None:
        """Send the public key to one executor.

        Args:
            executor (Executor): Executor instance that register validator hotkey
            pubkey (str): SSH public key from validator
            nonce (Optional[str]): Validator attestation challenge, relayed
                verbatim (it is covered by validator_signature)
            deadline (Optional[float]): time.monotonic() by which the last attempt must end;
                default UPLOAD_SSH_KEY_BUDGET_SECONDS from now
            refusals (Optional[dict]): gets the executor's answer when it refuses the key (a non-200), by id

        Return:
            response (ExecutorSSHInfo | None): Executor SSH connection info.
        """
        if deadline is None:
            deadline = time.monotonic() + UPLOAD_SSH_KEY_BUDGET_SECONDS
        url = f"http://{executor.address}:{executor.port}/upload_ssh_key"
        payload = {
            "public_key": pubkey,
            "validator_signature": validator_signature,
            "data_to_sign": pubkey,
            "signature": operation.signature if operation else self._sign_pubkey(pubkey)
        }
        if nonce is not None:
            payload["nonce"] = nonce
        if validator_miner_signature is not None:
            # relayed verbatim: the executor checks the validator signed this key for its own miner
            payload["miner_hotkey"] = miner_hotkey
            payload["validator_miner_signature"] = validator_miner_signature

        base_log_extra = {
            "executor_id": str(executor.uuid),
            "executor_address": executor.address,
            "executor_port": executor.port,
            "url": url,
        }
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(_m("Sending pubkey to executor", extra=get_extra_info(base_log_extra)))
        async with (nullcontext(operation.session) if operation else executor_session()) as session:
            # DAH-6740: relay only the entry the executor checks (an owner's whole map can pass its 256 KiB body limit),
            # known from an earlier identity read; the upload itself never waits on that read
            looked_up = False
            if owner_hotkey_signatures:
                own = _executor_own_hotkeys.get(str(executor.uuid))
                if own in owner_hotkey_signatures:
                    payload["owner_hotkey_signatures"] = {own: owner_hotkey_signatures[own]}
                elif own is None:
                    _learn_own_hotkey_later(executor, operation, deadline)
            attempt, attempts = 0, UPLOAD_SSH_KEY_ATTEMPTS
            while attempt < attempts:
                attempt += 1
                # the first attempt keeps main's full timeout, so a slow portal lookup never fails an upload main
                # accepted; only the retries are clipped to the deadline
                total = UPLOAD_SSH_KEY_ATTEMPT_TIMEOUT_SECONDS
                if attempt > 1:
                    # floored: aiohttp reads a total <= 0 (a retry delay that overran the deadline) as no timeout
                    total = max(UPLOAD_SSH_KEY_MIN_ATTEMPT_SECONDS, min(total, deadline - time.monotonic()))
                timeout = aiohttp.ClientTimeout(total=total)
                try:
                    slots = operation.slots if operation else nullcontext()
                    if operation and attempt > 1 and slots is _bulk_slots:
                        slots = _retry_slots
                    async with slots:
                        now = time.monotonic()
                        if now >= deadline or (attempt > 1 and deadline - now < UPLOAD_SSH_KEY_MIN_ATTEMPT_SECONDS):
                            if operation and attempt > 1:
                                operation.skipped_retries += 1
                            if now >= deadline:
                                raise asyncio.CancelledError
                            return None
                        if operation and attempt == 1:
                            operation.record_start(now)
                        async with session.post(url, json=payload, timeout=timeout, allow_redirects=False) as response:
                            body = await _read_capped(response)
                            status = response.status
                    if status == 403 and owner_hotkey_signatures and not looked_up:
                        # Keep the refusal if lookup or the signed retry runs out of time.
                        if refusals is not None:
                            refusals[str(executor.uuid)] = _refusal_text(status, body.decode(errors="replace"))
                        looked_up = True
                        own = await _executor_own_hotkey(session, executor, deadline)
                        # a transient identity failure is read again while a read plus the retry still fit
                        while own is None and deadline - time.monotonic() - UPLOAD_SSH_KEY_RETRY_DELAY_SECONDS \
                                >= MINER_IDENTITY_TIMEOUT_SECONDS + UPLOAD_SSH_KEY_MIN_ATTEMPT_SECONDS:
                            await asyncio.sleep(UPLOAD_SSH_KEY_RETRY_DELAY_SECONDS)
                            own = await _executor_own_hotkey(session, executor, deadline)
                        if own:
                            _executor_own_hotkeys[str(executor.uuid)] = own
                        entry = {own: owner_hotkey_signatures[own]} if own in owner_hotkey_signatures else None
                        if entry and entry != payload.get("owner_hotkey_signatures") \
                                and deadline - time.monotonic() >= UPLOAD_SSH_KEY_MIN_ATTEMPT_SECONDS:
                            payload["owner_hotkey_signatures"] = entry
                            # the signed retry is its own step: a refusal on the last attempt still sends it
                            attempts = max(attempts, attempt + 1)
                            continue
                    if status != 200:
                        text = body.decode(errors="replace")
                        if refusals is not None:
                            refusals[str(executor.uuid)] = _refusal_text(status, text)
                        logger.error(
                            _m(
                                "API request failed to register SSH key - HTTP error",
                                extra=get_extra_info({**base_log_extra, "status": status, "error": text[:MAX_REFUSAL_CHARS]}),
                            ),
                        )
                        return None
                    response_obj: dict = json.loads(body)
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(_m("Received response from executor", extra=get_extra_info({
                            **base_log_extra, "response_bytes": len(body),
                        })))
                    response_obj = {
                        **response_obj,
                        **executor.model_dump(mode="json"),
                    }
                    accepted = ExecutorSSHInfo.model_validate(response_obj)
                    if looked_up and refusals is not None:
                        refusals.pop(str(executor.uuid), None)
                    return accepted
                except _UPLOAD_RETRY_ERRORS as e:
                    if operation and isinstance(e, TimeoutError):
                        operation.timeouts += 1
                    time_left = deadline - time.monotonic() - UPLOAD_SSH_KEY_RETRY_DELAY_SECONDS
                    if attempt < attempts and time_left >= UPLOAD_SSH_KEY_MIN_ATTEMPT_SECONDS:
                        await asyncio.sleep(UPLOAD_SSH_KEY_RETRY_DELAY_SECONDS)
                        # a delay that overran (busy event loop) must not start a retry past the deadline
                        if deadline - time.monotonic() >= UPLOAD_SSH_KEY_MIN_ATTEMPT_SECONDS:
                            continue
                    if operation and attempt < attempts:
                        operation.skipped_retries += 1
                    _unreachable_executor_log.warn(
                        str(executor.uuid),
                        "API request failed to register SSH key - executor did not answer",
                        {**base_log_extra, "attempts": attempt},
                        e,
                    )
                    return None
                except Exception as e:
                    logger.error(
                        _m(
                            "API request failed to register SSH key - request exception",
                            extra=get_extra_info({**base_log_extra, "error": _describe_error(e)}),
                        ),
                    )
                    return None
        return None

    async def remove_pubkey_from_executor(
        self, executor: Executor | PortalExecutor, pubkey: str, validator_signature: str,
        operation: _KeyOperation | None = None, deadline: float | None = None,
    ) -> bool:
        """Ask the executor to remove the pubkey.

        Args:
            executor (Executor): Executor instance that needs to remove pubkey

        Return:
            True only when the executor answered 200, i.e. it confirmed the removal.
        """
        timeout = aiohttp.ClientTimeout(total=10)
        url = f"http://{executor.address}:{executor.port}/remove_ssh_key"
        payload = {
            "public_key": pubkey,
            "validator_signature": validator_signature,
            "data_to_sign": pubkey,
            "signature": operation.signature if operation else self._sign_pubkey(pubkey)
        }
        base_log_extra = {
            "executor_id": str(executor.uuid),
            "executor_address": executor.address,
            "executor_port": executor.port,
            "url": url,
        }
        
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(_m("Removing pubkey from executor", extra=get_extra_info(base_log_extra)))
        async with (
            nullcontext(operation.session) if operation else executor_session(timeout=timeout)
        ) as session, (operation.slots if operation else nullcontext()):
            if operation:
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    raise asyncio.CancelledError
                operation.record_start(now)
            try:
                async with session.post(url, json=payload, timeout=timeout, allow_redirects=False) as response:
                    if response.status != 200:
                        logger.error(
                            _m(
                                "API request failed to remove SSH key - HTTP error",
                                extra=get_extra_info({**base_log_extra, "status": response.status}),
                            ),
                        )
                        return False
                    return True
            except _UNREACHABLE_ERRORS as e:
                if operation and isinstance(e, TimeoutError):
                    operation.timeouts += 1
                _unreachable_executor_log.warn(
                    str(executor.uuid),
                    "API request failed to remove SSH key - executor did not answer",
                    base_log_extra,
                    e,
                )
            except Exception as e:
                logger.error(
                    _m(
                        "API request failed to remove SSH key - request exception",
                        extra=get_extra_info({**base_log_extra, "error": _describe_error(e)}),
                    ),
                )
        return False

    def _sign_pubkey(self, pubkey: str) -> str:
        signer = self.signer if self.signer is not None else settings.get_bittensor_wallet().get_hotkey()
        return f"0x{signer.sign(pubkey).hex()}"

    async def _run_key_requests(
        self,
        executors: list[Executor | PortalExecutor],
        pubkey: bytes,
        validator_signature: str,
        request: Callable[..., Coroutine],
        deadline: float | None,
        targeted: bool,
    ) -> list[asyncio.Task]:
        # Keep the session alive until every request has exited, even if the validator disconnects.
        if not executors:
            return []
        key = pubkey.decode("utf-8")
        central = settings.CENTRAL_MODE
        tasks = []
        started = time.monotonic()
        if deadline is not None and started >= deadline:
            return []
        async with (
            executor_session(limit=BULK_CONNECTION_LIMIT, cookie_jar=aiohttp.DummyCookieJar())
            if central else nullcontext()
        ) as session:
            operation = None
            if central:
                operation = _KeyOperation(
                    session, self._sign_pubkey(key), _targeted_slots if targeted else _bulk_slots
                )
            signed = time.monotonic()
            completed = False
            try:
                for index, executor in enumerate(executors):
                    if central and index and index % 1536 == 0:
                        await asyncio.sleep(0)
                    if deadline is not None and time.monotonic() >= deadline:
                        break
                    tasks.append(asyncio.create_task(request(
                        executor, key, validator_signature, deadline=deadline, operation=operation,
                    )))
                if tasks:
                    timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
                    await asyncio.wait(tasks, timeout=timeout)
                completed = len(tasks) == len(executors) and all(task.done() for task in tasks)
            finally:
                pending = [task for task in tasks if not task.done()]
                if operation and not completed:
                    pending.extend(operation.identity_reads)
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                for task in tasks:
                    if not task.cancelled() and (error := task.exception()):
                        logger.error("Executor request failed", exc_info=error)
            if operation:
                finished = time.monotonic()
                logger.info(_m("Executor key operation", extra=get_extra_info({
                    "operation": "remove" if request == self.remove_pubkey_from_executor else "submit",
                    "targeted": targeted,
                    "sign_and_setup_ms": round((signed - started) * 1000, 2),
                    "dispatch_ms": round((operation.last_attempt_at - (operation.first_attempt_at or 0)) * 1000, 2),
                    "elapsed_ms": round((finished - started) * 1000),
                    "remaining_ms": round((deadline - finished) * 1000),
                    "timeouts": operation.timeouts,
                    "retry_skipped_budget": operation.skipped_retries,
                    "cutoffs": len(executors) - len(tasks) + sum(task.cancelled() for task in tasks),
                })))
        return tasks

    async def register_pubkey(
        self,
        validator_hotkey: str,
        miner_hotkey: str,
        pubkey: bytes,
        validator_signature: str,
        executor_id: Optional[str] = None,
        nonce: str | None = None,
        validator_miner_signature: str | None = None,
        owner_hotkey_signatures: dict[str, str] | None = None,
        is_rental_request: bool = False,
        requested_at: float | None = None,
        received_at: float | None = None,
    ) -> PubkeyRegistration:
        """Register pubkeys to executors for given validator.

        Args:
            validator_hotkey (str): Validator hotkey
            pubkey (bytes): SSH pubkey from validator.
            nonce (Optional[str]): Validator attestation challenge, relayed to
                each executor untouched (covered by validator_signature).
            requested_at (Optional[float]): Unix time the validator signed the request (X-Timestamp);
                the budget then counts from it, not from when this miner picked the request up

        Return:
            PubkeyRegistration: the executors the miner lists for the validator, and the SSH
            connection infos of the ones that accepted the pubkey.
        """
        # the budget counts the portal lookup too: the validator's wait covers the whole answer
        budget = UPLOAD_SSH_KEY_BUDGET_SECONDS
        if is_rental_request and settings.RENTAL_REQUEST_HOOK:
            budget -= RENTAL_REQUEST_HOOK_TIMEOUT_SECONDS
        deadline = _deadline(budget, requested_at, received_at)
        host_keys: dict[str, str] = {}
        node_accounts: dict[str, dict] = {}
        refusals: dict[str, str] = {}
        started = time.monotonic()
        async with _lookup_budget(deadline if settings.CENTRAL_MODE else None):
            executors = await self.get_executors_for_validator(
                validator_hotkey, miner_hotkey, executor_id, host_keys=host_keys, node_accounts=node_accounts
            )
        lookup_ms = round((time.monotonic() - started) * 1000)
        upload = partial(
            self.send_pubkey_to_executor, nonce=nonce, miner_hotkey=miner_hotkey,
            validator_miner_signature=validator_miner_signature,
            owner_hotkey_signatures=owner_hotkey_signatures, refusals=refusals,
        )
        tasks = await self._run_key_requests(
            executors, pubkey, validator_signature, upload, deadline, bool(executor_id)
        )
        results = [
            task.result() for task in tasks
            if not task.cancelled() and not task.exception() and task.result()
        ]
        for info in results:
            # no portal read here: the uploads can outlast the snapshot cache, and the reply must meet its deadline
            if isinstance(info, ExecutorSSHInfo):
                info.expected_ssh_host_key = host_keys.get(str(info.uuid))
                account = node_accounts.get(str(info.uuid)) or {}
                info.expected_node_hotkeys = account.get("hotkeys")
                info.expected_account_claim = account.get("claim")
        # a cut-off upload logs nothing itself, so name its executors here or the validator's miss looks unexplained
        cut_off_ids = [
            str(executor.uuid) for index, executor in enumerate(executors)
            if index >= len(tasks) or tasks[index].cancelled()
        ]
        (logger.warning if cut_off_ids else logger.info)(
            _m(
                "Sent pubkey register to executors",
                extra=get_extra_info({
                    "miner_hotkey": miner_hotkey,
                    "executor_id": executor_id,
                    "lookup_ms": lookup_ms,
                    "refused": len(refusals),
                    "unanswered": len(executors) - len(results) - len(refusals),
                    "executors": len(executors),
                    "accepted_executors": len(results),
                    "cut_off_at_deadline": len(cut_off_ids),
                    "cut_off_executor_ids": cut_off_ids[:20],
                    "budget_seconds": round(deadline - started, 1),
                }),
            ),
        )
        return PubkeyRegistration(
            known_executor_ids=[str(executor.uuid) for executor in executors],
            accepted=results,
            refused=refusals,
        )

    async def deregister_pubkey(
        self,
        validator_hotkey: str,
        miner_hotkey: str,
        pubkey: bytes,
        validator_signature: str,
        executor_id: Optional[str] = None,
        requested_at: float | None = None,
        received_at: float | None = None,
    ) -> list[str]:
        """Deregister pubkey from executors.

        Args:
            validator_hotkey (str): Validator hotkey
            pubkey (bytes): validator pubkey

        Return:
            The ids of the executors that did not confirm the removal (refused, errored or did not answer).

        Raises:
            LookupError: no executor matched, so nothing could confirm a removal.
        """
        # The entire removal budget fits inside the allowed clock skew. Authentication checks
        # signed age, but the local clock alone can measure how long cleanup has already waited.
        deadline = _deadline(REMOVE_SSH_KEY_BUDGET_SECONDS, None, received_at) if settings.CENTRAL_MODE else None
        started = time.monotonic()
        async with _lookup_budget(deadline):
            executors = await self.get_executors_for_validator(validator_hotkey, miner_hotkey, executor_id)
        lookup_ms = round((time.monotonic() - started) * 1000)
        if not executors:
            raise LookupError(f"no executor found to remove the key from (executor_id={executor_id})")
        tasks = await self._run_key_requests(
            executors, pubkey, validator_signature, self.remove_pubkey_from_executor, deadline, bool(executor_id)
        )
        unconfirmed = [
            str(executor.uuid) for index, executor in enumerate(executors)
            if index >= len(tasks) or tasks[index].cancelled() or tasks[index].exception()
            or tasks[index].result() is not True
        ]

        if settings.CENTRAL_MODE:
            logger.info(_m("Executor cleanup", extra=get_extra_info({
                "lookup_ms": lookup_ms,
                "signed_age_ms": round((time.time() - requested_at) * 1000) if requested_at is not None else None,
                "executors": len(executors),
                "unconfirmed": len(unconfirmed),
            })))
        return unconfirmed

    async def get_pod_logs(
        self, validator_hotkey: str, miner_hotkey: str, executor_id: str, container_name: str
    ) -> list[PodLog]:
        executors = await self.get_executors_for_validator(validator_hotkey, miner_hotkey, executor_id)
        if len(executors) == 0:
            raise Exception('[get_pod_logs] Error: not found executor')

        executor = executors[0]

        timeout = aiohttp.ClientTimeout(total=20)  # 5 seconds timeout
        url = f"http://{executor.address}:{executor.port}/pod_logs"
        keypair: bittensor.Keypair = settings.get_bittensor_wallet().get_hotkey()
        payload = {
            "container_name": container_name,
            "data_to_sign": container_name,
            "signature": f"0x{keypair.sign(container_name).hex()}"
        }
        async with executor_session(timeout=timeout) as session:
            async with session.post(url, json=payload, allow_redirects=False) as response:
                if response.status != 200:
                    raise Exception('[get_pod_logs] Error: API request failed')

                response_obj: list[dict] = json.loads(await _read_capped(response, MAX_POD_LOGS_ANSWER_BYTES))
                pod_logs = [PodLog.parse_obj(item) for item in response_obj]
                return pod_logs
