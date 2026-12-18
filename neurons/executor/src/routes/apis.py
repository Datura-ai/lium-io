import asyncio
import base64
import functools
import ipaddress
import json
import logging
import os
import threading
import time
import tomllib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from pathlib import Path
from typing import Annotated, Any, Optional

import docker
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, rsa
from datura.requests.validator_requests import (
    ssh_pubkey_removal_blob,
    ssh_pubkey_signing_blob,
    upload_nonce_issued_at,
)
from fastapi import APIRouter, Depends, Query, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import ValidationError
from services.miner_service import MinerService
from services.ssh_service import check_authorized_key
from services.pod_log_service import PodLogService
from services.hardware_service import get_docker_client, get_system_metrics, get_container_metrics
from services.update_status_service import ExpectedDigestCache, collect_update_status
from core.config import settings
from core.logger import _m

from payloads.miner import UploadSShKeyPayload, GetPodLogsPaylod, MinerIdentityResponse
from payloads.backend import ContainerUtilizationPayload, RentalEgressApplyPayload, SignaturePayload
from datura.rental_egress import RENTAL_EGRESS_APPLY_PATH, RENTAL_EGRESS_CAPABILITY, RENTAL_EGRESS_CAPABILITY_V1
from payloads.verify import CAPABILITY as LOCAL_VERIFY_CAPABILITY, VerifyIntent
from dependencies.auth import (
    match_validator_hotkey,
    verify_allowed_hotkey_signature,
    verify_ping_signature,
    spend_rental_egress_apply_signature,
    verify_rental_egress_apply_signature,
    verify_container_signature,
    verify_container_logs_signature,
    verify_signature,
)
from services import rental_egress_service
from services.validator_trust_service import validator_trust
from services.local_verify_service import (
    BusyError,
    LocalVerifyService,
    NonceCache,
    accepted_miner_hotkeys,
    canonical_intent_message,
    check_intent_target,
    check_intent_window,
)

logger = logging.getLogger(__name__)

apis_router = APIRouter()

MAX_CONTAINER_LOG_TAIL_LINES = int(os.getenv("EXECUTOR_CONTAINER_LOGS_MAX_TAIL", "500"))
MAX_FOLLOW_LOG_STREAMS = int(os.getenv("EXECUTOR_CONTAINER_LOGS_MAX_FOLLOW_STREAMS", "10"))
FOLLOW_LOG_STREAM_MAX_SECONDS = float(os.getenv("EXECUTOR_CONTAINER_LOGS_FOLLOW_MAX_SECONDS", "300"))
FOLLOW_LOG_STREAM_QUEUE_MAX_SIZE = max(1, int(os.getenv("EXECUTOR_CONTAINER_LOGS_QUEUE_MAX_SIZE", "100")))
FOLLOW_LOG_STREAM_QUEUE_PUT_TIMEOUT_SECONDS = 0.1

_CONTAINER_LOG_STREAM_END = object()
_container_log_stream_executor = ThreadPoolExecutor(
    max_workers=max(1, MAX_FOLLOW_LOG_STREAMS),
    thread_name_prefix="container-log-stream",
)
_active_follow_log_streams = 0
_active_follow_log_streams_lock = asyncio.Lock()

# Upper bound on a peer-supplied authorized_keys line (the purge re-reads the file every minute):
# 8192 less the 32 bytes the expiry marker takes (services/ssh_service.py). A real key is far
# smaller — an ed25519 line is ~100 bytes, an rsa-4096 one ~750.
MAX_PUBLIC_KEY_BYTES = 8192 - 32
METRICS_MAX_CONCURRENT = 3
METRICS_TIMEOUT_SECONDS = 8.0
CONTAINER_LOOKUP_TIMEOUT_SECONDS = 5.0

# Dedicated pool for blocking metrics/docker work: psutil, pynvml and docker-py
# calls must never run on the event loop (a single hung call there blocks /ping
# and /upload_ssh_key for its whole duration). A separate pool also isolates
# leaked threads: wait_for cancels the coroutine but cannot kill a stuck thread,
# so a wedged docker daemon degrades metrics only, never the whole agent.
_metrics_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="metrics")
_metrics_semaphore = asyncio.Semaphore(METRICS_MAX_CONCURRENT)


async def _run_in_metrics_pool(label: str, func: Callable[[], Any], timeout: float | None = None) -> Any:
    # run one blocking call in the dedicated pool, bounded by a timeout read at call time
    if timeout is None:
        timeout = METRICS_TIMEOUT_SECONDS
    loop = asyncio.get_running_loop()
    try:
        return await asyncio.wait_for(loop.run_in_executor(_metrics_executor, func), timeout=timeout)
    except TimeoutError:
        logger.warning(
            "%s timed out after %.1fs in the metrics pool, returning 503 "
            "(worker thread may be leaked)",
            label,
            timeout,
        )
        raise HTTPException(status_code=503, detail="Executor busy, metrics collection timed out")


async def _run_metrics_call(label: str, func: Callable[[], Any]) -> Any:
    # reject immediately when all metrics slots are busy instead of queueing on the event loop
    if _metrics_semaphore.locked():
        logger.warning(
            "%s rejected: %d concurrent metrics calls already running",
            label,
            METRICS_MAX_CONCURRENT,
        )
        raise HTTPException(
            status_code=503, detail="Executor busy, too many concurrent metrics requests"
        )
    async with _metrics_semaphore:
        return await _run_in_metrics_pool(label, func)


def _normalize_log_tail(tail: Optional[int]) -> int:
    if tail is None:
        return MAX_CONTAINER_LOG_TAIL_LINES
    return max(1, min(tail, MAX_CONTAINER_LOG_TAIL_LINES))


def _queue_log_stream_item(loop, queue: asyncio.Queue, item, stop_event: threading.Event) -> bool:
    if stop_event.is_set():
        return False

    future = asyncio.run_coroutine_threadsafe(queue.put(item), loop)
    while True:
        try:
            future.result(timeout=FOLLOW_LOG_STREAM_QUEUE_PUT_TIMEOUT_SECONDS)
            return True
        except FutureTimeoutError:
            if stop_event.is_set():
                future.cancel()
                return False


def _release_follow_log_stream_on_loop(loop) -> None:
    loop.call_soon_threadsafe(lambda: asyncio.create_task(_release_follow_log_stream()))


def _produce_follow_container_logs(
    *,
    container,
    tail: int,
    since: Optional[int],
    stdout: bool,
    stderr: bool,
    loop,
    queue: asyncio.Queue,
    stop_event: threading.Event,
    stream_ref: dict,
) -> None:
    log_iterator = None
    try:
        log_iterator = iter(
            container.logs(
                stream=True,
                follow=True,
                tail=tail,
                since=since,
                stdout=stdout,
                stderr=stderr,
            )
        )
        stream_ref["iterator"] = log_iterator

        for log in log_iterator:
            if stop_event.is_set():
                break
            if not _queue_log_stream_item(loop, queue, log, stop_event):
                break
    except Exception as exc:
        _queue_log_stream_item(loop, queue, exc, stop_event)
    finally:
        close = getattr(log_iterator, "close", None)
        if close:
            try:
                close()
            except Exception:
                logger.debug("Failed to close container logs iterator", exc_info=True)
        _queue_log_stream_item(loop, queue, _CONTAINER_LOG_STREAM_END, stop_event)
        _release_follow_log_stream_on_loop(loop)


async def _reserve_follow_log_stream() -> bool:
    global _active_follow_log_streams
    async with _active_follow_log_streams_lock:
        if _active_follow_log_streams >= MAX_FOLLOW_LOG_STREAMS:
            return False
        _active_follow_log_streams += 1
        return True


async def _release_follow_log_stream() -> None:
    global _active_follow_log_streams
    async with _active_follow_log_streams_lock:
        _active_follow_log_streams = max(0, _active_follow_log_streams - 1)


def _get_version() -> str:
    """Read version from pyproject.toml."""
    try:
        pyproject_path = Path(__file__).parent.parent.parent / "pyproject.toml"
        with open(pyproject_path, "rb") as f:
            pyproject_data = tomllib.load(f)
            return pyproject_data.get("project", {}).get("version", "unknown")
    except Exception as e:
        logger.error(f"Failed to read version from pyproject.toml: {e}")
        return "unknown"


def _validate_ssh_key_consistency(payload: UploadSShKeyPayload) -> None:
    """
    Validate that public_key matches data_to_sign to prevent SSH key substitution attacks.
    
    Security: Issue #744 - Without this check, an attacker could intercept a request
    and substitute a different public_key while keeping the valid signature for data_to_sign.
    
    Raises:
        HTTPException: 400 if keys don't match after normalization
    """
    pk_normalized = payload.public_key.strip()
    dts_normalized = payload.data_to_sign.strip()
    
    if pk_normalized != dts_normalized:
        logger.warning(
            "SSH key substitution attack detected or key mismatch: "
            f"public_key length={len(pk_normalized)}, data_to_sign length={len(dts_normalized)}"
        )
        raise HTTPException(status_code=400, detail="Public key mismatch")
    # DAH-3394: the key is appended as one authorized_keys line with an expiry marker; a second
    # line inside it would be a second key without the marker, and so without the expiry
    if "\n" in pk_normalized or "\r" in pk_normalized:
        logger.warning("Rejecting a public_key that spans more than one line")
        raise HTTPException(status_code=400, detail="Public key must be a single line")
    # bounded input: the line goes into a file the purge re-reads every minute
    if len(pk_normalized.encode()) > MAX_PUBLIC_KEY_BYTES:
        logger.warning("Rejecting a public_key of %d bytes", len(pk_normalized.encode()))
        raise HTTPException(status_code=400, detail=f"Public key longer than {MAX_PUBLIC_KEY_BYTES} bytes")
    try:
        check_authorized_key(pk_normalized)
    except ValueError as exc:
        logger.warning("Rejecting a public_key that is not a plain public key line: %s", exc)
        raise HTTPException(status_code=400, detail="Public key is not a plain public key line")


def _validate_validator_signature(payload: UploadSShKeyPayload, require_nonce: bool = False) -> None:
    """Require a valid validator signature over the SSH public key.

    When the request carries an attestation nonce the signature must cover
    public_key AND nonce (datura.ssh_pubkey_signing_blob) — stripping or swapping
    the nonce invalidates the signature. Legacy requests without a nonce keep
    the bare-public-key format. `require_nonce` is the G3 enforcement phase:
    attestation-relevant requests without a nonce are rejected outright.
    """
    issued_at = upload_nonce_issued_at(payload.nonce)
    # I-78: enforcement wants the dated nonce, so an old captured signature (none, or a bare one) is refused
    if require_nonce and issued_at is None:
        logger.warning("Rejecting SSH-key upload without a dated validator nonce (enforcement on)")
        raise HTTPException(status_code=401, detail="Attestation nonce required")
    if issued_at is not None and abs(time.time() - issued_at) > settings.UPLOAD_NONCE_MAX_AGE_SECONDS:
        logger.warning("Rejecting SSH-key upload with a nonce minted %ds away", int(time.time() - issued_at))
        raise HTTPException(status_code=401, detail="Stale upload nonce")
    try:
        signed_blob = ssh_pubkey_signing_blob(payload.public_key, payload.nonce)
        if match_validator_hotkey(signed_blob, payload.validator_signature) is None:
            raise HTTPException(status_code=401, detail="Invalid validator signature")
        logger.info("Validator signature verification successful")
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Validator signature verification failed: %s", exc)
        raise HTTPException(status_code=401, detail="Invalid validator signature")


def _validate_validator_removal_signature(payload: UploadSShKeyPayload) -> None:
    """Require the validator's signature over the removal message (datura.ssh_pubkey_removal_blob).

    A removal signature never verifies on /upload_ssh_key, so a captured removal cannot re-add the key it
    removed. For now the bare-key signature is also accepted here, so removals keep working while signers on
    older versions still send it; that form is dropped in a follow-up once every signer sends the removal message.
    """
    try:
        if match_validator_hotkey(ssh_pubkey_removal_blob(payload.public_key), payload.validator_signature) is None:
            if match_validator_hotkey(payload.public_key, payload.validator_signature) is None:
                raise HTTPException(status_code=401, detail="Invalid validator signature")
            logger.info("Removal accepted with the bare-key signature (older signer)")
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Validator removal signature verification failed: %s", exc)
        raise HTTPException(status_code=401, detail="Invalid validator signature")


def _accepted_miner_hotkeys() -> set[str]:
    return accepted_miner_hotkeys(
        own=settings.MINER_HOTKEY_SS58_ADDRESS,
        pool=settings.LIUM_POOL_HOTKEY,
        shared_portal_hotkey=settings.DEFAULT_MINER_HOTKEY,
    )


def _owner_set_signed(payload: UploadSShKeyPayload, own_hotkey: str) -> bool:
    """DAH-6740: the validator also signed this key for this node's own hotkey as one of the listing owner's.

    Only the own hotkey counts here: the pool hotkey is accepted by every pool node, so signing it for an own-key
    listing would bind the key to nothing. The validator (and the backend's health check, on the validator's word) signs
    only the hotkeys the portal itself names for the listing's owner, never what a miner reports, and an upload needs
    this node's own or the central miner's auth (MinerMiddleware).
    """
    signature = (payload.owner_hotkey_signatures or {}).get(own_hotkey)
    if not own_hotkey or not signature:
        return False
    try:
        blob = ssh_pubkey_signing_blob(payload.public_key, payload.nonce, own_hotkey)
        return match_validator_hotkey(blob, signature) is not None
    except Exception:
        return False


def _check_miner_binding(payload: UploadSShKeyPayload) -> str:
    """Check the validator issued this key for this executor's own miner hotkey or the pool's.

    Returns the result: bound, owner_set, or legacy (no miner-bound signature), bad_signature or mismatch. Logs
    `ssh_key_miner_binding` for the last three, and refuses the upload only with REQUIRE_MINER_BOUND_SSH_KEY.
    """
    own_hotkey = settings.MINER_HOTKEY_SS58_ADDRESS
    if not payload.miner_hotkey or not payload.validator_miner_signature:
        miner_binding = "legacy"
    else:
        blob = ssh_pubkey_signing_blob(payload.public_key, payload.nonce, payload.miner_hotkey)
        try:
            signed = match_validator_hotkey(blob, payload.validator_miner_signature) is not None
        except Exception:
            signed = False
        if not signed:
            miner_binding = "bad_signature"
        elif payload.miner_hotkey not in _accepted_miner_hotkeys():
            miner_binding = "mismatch"
        else:
            return "bound"
    if _owner_set_signed(payload, own_hotkey):
        return "owner_set"
    enforced = settings.REQUIRE_MINER_BOUND_SSH_KEY
    logger.warning(
        _m(
            "ssh_key_miner_binding",
            extra={
                "miner_binding": miner_binding,
                "signed_miner_hotkey": payload.miner_hotkey,
                "executor_miner_hotkey": own_hotkey,
                "enforced": enforced,
            },
        )
    )
    if enforced:
        raise HTTPException(status_code=403, detail="SSH key was not issued for this miner")
    return miner_binding


@apis_router.post("/upload_ssh_key")
async def upload_ssh_key(
    payload: UploadSShKeyPayload, miner_service: Annotated[MinerService, Depends(MinerService)]
):
    logger.info("upload_ssh_key route entered")
    _validate_ssh_key_consistency(payload)
    logger.info("upload_ssh_key SSH key consistency validated")
    # The nonce requirement applies only to uploads (the attestation-bearing
    # request); removals never carry a nonce.
    _validate_validator_signature(payload, require_nonce=settings.REQUIRE_ATTESTATION_NONCE)
    logger.info("upload_ssh_key validator signature validated")
    miner_binding = _check_miner_binding(payload)
    logger.info("upload_ssh_key service call started")
    response = await miner_service.upload_ssh_key(payload)
    logger.info("upload_ssh_key service call completed")
    # DAH-6740: the validator counts these before the check is enforced
    return {**response, "ssh_key_miner_binding": miner_binding}


@apis_router.post("/remove_ssh_key")
async def remove_ssh_key(
    payload: UploadSShKeyPayload, miner_service: Annotated[MinerService, Depends(MinerService)]
):
    logger.info("remove_ssh_key route entered")
    _validate_ssh_key_consistency(payload)
    logger.info("remove_ssh_key SSH key consistency validated")
    _validate_validator_removal_signature(payload)
    logger.info("remove_ssh_key validator signature validated")
    logger.info("remove_ssh_key service call started")
    response = await miner_service.remove_ssh_key(payload)
    logger.info("remove_ssh_key service call completed")
    return response


def _validate_pod_logs_consistency(payload: GetPodLogsPaylod) -> None:
    """Require the signed string to be the container name the request reads.

    MinerMiddleware verifies the miner's signature over `data_to_sign` and nothing
    else, so without this check any string the miner ever signed (an SSH public key
    sent to /upload_ssh_key, another container's name) authenticates a read of any
    container's events. The miner signs the container name itself
    (ExecutorService.get_pod_logs), same shape as `_validate_ssh_key_consistency`.

    Raises:
        HTTPException: 400 when data_to_sign is not the requested container name
    """
    if payload.container_name.strip() != payload.data_to_sign.strip():
        logger.warning(
            "pod_logs request signed over a different string: "
            f"container_name length={len(payload.container_name.strip())}, "
            f"data_to_sign length={len(payload.data_to_sign.strip())}"
        )
        raise HTTPException(status_code=400, detail="Container name mismatch")


@apis_router.post("/pod_logs")
async def get_pod_logs(
    payload: GetPodLogsPaylod, pod_log_service: Annotated[PodLogService, Depends(PodLogService)]
):
    _validate_pod_logs_consistency(payload)
    return await pod_log_service.find_by_continer_name(payload.container_name)


@apis_router.post("/hardware_utilization")
async def hardware_utilization(
    _: None = Depends(verify_allowed_hotkey_signature)
):
    """
    Endpoint for hardware utilization that requires signature from allowed Bittensor hotkey.
    This endpoint bypasses the MinerMiddleware authentication.

    Returns:
        dict: Hardware utilization metrics including CPU, memory, storage, and GPU
    """
    return await _run_metrics_call("hardware_utilization", get_system_metrics)


@apis_router.post(RENTAL_EGRESS_APPLY_PATH)
async def rental_egress_apply(payload: RentalEgressApplyPayload = Depends(verify_rental_egress_apply_signature)):
    """DAH-6855: write the rental egress rules now and answer when done, so a validator's create has them in place
    on the network it just made before its container exists. The same reconcile as the executor's own worker; a call
    that arrives while one runs waits for the next, which starts after it."""
    spend_rental_egress_apply_signature(payload)
    return {"applied": await rental_egress_service.requested_apply()}


@apis_router.post("/containers/{container_name}")
async def container_hardware_utilization(
    container_name: str,
    payload: ContainerUtilizationPayload,
    _: None = Depends(verify_container_signature)
):
    """
    Endpoint for container-specific hardware utilization.
    Returns CPU, memory, and GPU metrics for the specified container only.

    Args:
        container_name: Name of the Docker container
        payload: Contains gpu_uuids list and signature for verification

    Returns:
        dict: Container-specific hardware utilization metrics
    """
    return await _run_metrics_call(
        f"container_utilization:{container_name}",
        functools.partial(get_container_metrics, container_name, payload.gpu_uuids),
    )


@apis_router.post("/ping")
async def ping(_: None = Depends(verify_ping_signature)):
    """
    Simple ping-pong endpoint for checking executor availability with signature verification.
    Requires signature from allowed Bittensor hotkey.

    Returns:
        dict: {"status": "pong"}
    """
    return {"status": "pong"}


@apis_router.get("/version")
async def get_version():
    """
    Get the executor version information.

    Returns:
        dict: {"version": "x.y.z", "capabilities": [...], "local_verify_port": ...}:
        `local_verify_port` is the loopback port the validator's SSH tunnel targets for
        `POST /verify` (this process's own INTERNAL_PORT; the miner's EXTERNAL_PORT may differ).
        Read over plain HTTP, so a proxy can change it: a wrong port only fails the tunnel's
        connect, and the validator then runs its SSH checks as before.
    """
    return {
        "version": _get_version(),
        # RENTAL_EGRESS_CAPABILITY: this executor applies the rental egress rules itself (services/rental_egress_service.py)
        "capabilities": [LOCAL_VERIFY_CAPABILITY, RENTAL_EGRESS_CAPABILITY, RENTAL_EGRESS_CAPABILITY_V1],
        "local_verify_port": settings.INTERNAL_PORT,
        # DAH-6590: the validator address and revision this node trusts, so a switch is measured per node
        "validator_trust": validator_trust.report(),
    }


# A hex nonce of 16 to 64 bytes: long enough that an answer cannot be prepared before the request,
# short enough that the echo stays small.
MINER_IDENTITY_NONCE_PATTERN = r"^[0-9a-fA-F]{32,128}$"


@apis_router.get("/miner-identity", response_model_exclude_none=True)
async def get_miner_identity(
    nonce: Annotated[str, Query(pattern=MINER_IDENTITY_NONCE_PATTERN)],
    # only on request: a long mapping list would overrun the answer size a caller that does not read it allows
    declared_ports: Annotated[bool, Query()] = False,
) -> MinerIdentityResponse:
    """
    The miner hotkey this executor is configured for (`MINER_HOTKEY_SS58_ADDRESS`), with the
    caller's nonce echoed back so the answer belongs to this request. Lets a service that is about
    to list this executor under an account confirm that the machine at this address is set up for
    that account's hotkey. Public: the hotkey is public on chain.

    With `MINER_ACCOUNT_CLAIM` set (`lium mine --register` writes it), the answer also carries it as
    `account_claim`: every node of an e-mail or Google portal account reports the same pool hotkey, so
    the claim is what ties the node to the account that installed it. It is not a secret.
    """
    claim = settings.MINER_ACCOUNT_CLAIM or None
    port = _ssh_host_key_port()
    return MinerIdentityResponse(
        miner_hotkey=settings.MINER_HOTKEY_SS58_ADDRESS,
        nonce=nonce,
        account_claim=claim,
        ssh_host_key_port=port,
        declared_ports=(
            {
                "port_range": settings.RENTING_PORT_RANGE,
                "port_mappings": settings.RENTING_PORT_MAPPINGS,
                # the SSH port this executor reports to validators (miner_service), which they exclude from rental ports
                "ssh_port": settings.SSH_PUBLIC_PORT or settings.SSH_PORT,
                # the port sshd listens on here; a mapping from it forwards to sshd, so no pod can be reached on it
                "ssh_internal_port": settings.SSH_PORT,
            }
            if declared_ports
            else None
        ),
        # off the event loop: an RSA signature still costs ~ms, and this endpoint is public
        host_key_proofs=(
            await asyncio.to_thread(_host_key_proofs, nonce, settings.MINER_HOTKEY_SS58_ADDRESS, claim) if port else None
        ),
    )


def identity_proof_message(nonce: str, miner_hotkey: str, account_claim: str | None) -> bytes:
    """What each `host_key_proofs` signature signs; the portal (lium-platform node_control.py) builds the same bytes."""
    return b"\n".join([b"lium-miner-identity-v1", nonce.encode(), miner_hotkey.encode(), (account_claim or "").encode()])


# ECDSA signs with the hash its curve size calls for (RFC 5656), RSA with SHA-256 (rsa-sha2-256)
_ECDSA_HASH = {256: hashes.SHA256, 384: hashes.SHA384, 521: hashes.SHA512}


def _sign_with_host_key(key, message: bytes) -> bytes | None:
    if isinstance(key, ed25519.Ed25519PrivateKey):
        return key.sign(message)
    if isinstance(key, ec.EllipticCurvePrivateKey) and key.curve.key_size in _ECDSA_HASH:
        return key.sign(message, ec.ECDSA(_ECDSA_HASH[key.curve.key_size]()))
    if isinstance(key, rsa.RSAPrivateKey):
        return key.sign(message, padding.PKCS1v15(), hashes.SHA256())
    return None


@functools.lru_cache(maxsize=16)
def _load_host_key(path: str, mtime_ns: int, size: int):
    """Parsed once per key file version: loading (and checking) an RSA private key costs ~100 ms, signing does not."""
    return serialization.load_ssh_private_key(Path(path).read_bytes(), password=None)


def _host_key_proofs(nonce: str, miner_hotkey: str, account_claim: str | None) -> dict[str, str] | None:
    """A signature by each of sshd's persisted host keys over this answer, keyed by its `<type> <base64>` public line
    (DAH-5729). The portal binds a hostname node only when every key its SSH scan returned signed the check, so an SSH
    port, or one key type of it, forwarded to another machine is refused. None when no key can be read."""
    message = identity_proof_message(nonce, miner_hotkey, account_claim)
    proofs: dict[str, str] = {}
    for path in sorted(Path(settings.SSH_HOST_KEYS_DIR).glob("ssh_host_*_key")):
        try:
            stat = path.stat()
            key = _load_host_key(str(path), stat.st_mtime_ns, stat.st_size)
        except Exception:  # any odd file in the keys dir (e.g. an sk-* FIDO key) is skipped, never a 500
            continue
        signature = _sign_with_host_key(key, message)
        if signature is None:
            continue
        public = key.public_key().public_bytes(serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH)
        proofs[public.decode()] = base64.b64encode(signature).decode()
    return proofs or None


def _ssh_host_key_port() -> int | None:
    """The SSH port validators dial, only when sshd's host keys survive a recreated container: the keys dir is a
    mounted volume holding keys. ssh_host_keys.sh fills the dir even without a volume (CVM), hence the mount test."""
    keys_dir = Path(settings.SSH_HOST_KEYS_DIR)
    if not (os.path.ismount(keys_dir) and any(keys_dir.glob("ssh_host_*"))):
        return None
    return settings.SSH_PUBLIC_PORT or settings.SSH_PORT


def _is_loopback_client(request: Request) -> bool:
    """True when the TCP peer is this host's loopback: the validator's SSH tunnel (a direct-tcpip
    channel sshd opens to 127.0.0.1) lands here; a request from the network does not. executor.py
    starts uvicorn with `proxy_headers=False`, so no `X-Forwarded-For` can stand in for the peer."""
    client = request.client
    if client is None or not client.host:
        return False
    try:
        return ipaddress.ip_address(client.host).is_loopback
    except ValueError:
        return False


_local_verify_nonces = NonceCache()
_local_verify_service: LocalVerifyService | None = None


def _get_local_verify_service() -> LocalVerifyService:
    global _local_verify_service
    if _local_verify_service is None:
        _local_verify_service = LocalVerifyService(
            executor_version=_get_version(),
            max_deadline_s=settings.LOCAL_VERIFY_MAX_DEADLINE_SECONDS,
            port_range=settings.RENTING_PORT_RANGE,
            port_mappings=settings.RENTING_PORT_MAPPINGS,
            ssh_port=settings.SSH_PORT,
        )
    return _local_verify_service


async def _admit_verify_intent(request: Request) -> VerifyIntent:
    """The guards a `/verify` intent passes before anything runs: the loopback peer, the body,
    the validator signature, the time window and the miner it names. Returns the admitted intent;
    raises the HTTP refusal otherwise. Claims no nonce, so a refusal here leaves the signed intent
    usable."""
    if not _is_loopback_client(request):
        # Logged so a provider can see why a validator that still posts over the network gets the
        # SSH checks instead: the peer is the docker gateway or the CVM's slirp address, not loopback.
        logger.warning(
            "local verify refused: not a loopback peer host=%s",
            request.client.host if request.client else None,
        )
        raise HTTPException(
            status_code=403, detail="/verify is served on the loopback only (the validator's SSH tunnel)"
        )

    try:
        raw = await request.json()
    except ValueError:
        raise HTTPException(status_code=422, detail="Body is not JSON")
    if not isinstance(raw, dict):
        raise HTTPException(status_code=422, detail="Body is not an object")
    try:
        intent = VerifyIntent.model_validate(raw)
    except ValidationError as exc:
        # `exc.errors()` carries the raising ValueError object in `ctx` for a model_validator
        # refusal (a shared card challenge): serialised here, or the 422 would be a 500.
        raise HTTPException(status_code=422, detail=json.loads(exc.json()))
    # Signed as sent: the validator signs the document it puts on the wire, so a field it left at
    # its default is not re-serialised here and a field it did send cannot be altered in flight.
    await verify_signature(SignaturePayload(signature=intent.signature), canonical_intent_message(raw))

    refused = check_intent_window(
        intent, time.time(), settings.LOCAL_VERIFY_INTENT_WINDOW_SECONDS
    ) or check_intent_target(intent, _accepted_miner_hotkeys())
    if refused:
        logger.warning("local verify refused: %s nonce=%s", refused, intent.nonce)
        raise HTTPException(status_code=401, detail=f"Intent refused: {refused}")
    return intent


@apis_router.post("/verify")
async def local_verify(request: Request):
    """Run the verification suite locally from one validator-signed intent (liumd phase 1).

    Reached through the validator's SSH connection only: the validator opens a direct-tcpip
    channel on the session it already holds (host key pinned to the TDX quote on a CVM) to this
    process's loopback port and posts the intent through it. The answer is not signed (no
    executor key exists, `payloads/verify.py`), so it must travel inside that channel: a request
    whose TCP peer is not loopback is refused 403 before the body is read, and the miner's
    port-forward from the network can neither read nor rewrite a result.

    Auth is the validator hotkey signature every validator-facing route here uses
    (`dependencies.auth.verify_signature`), over the canonical JSON of the request body as sent
    (minus `signature`), plus a nonce that is refused when seen before and an issued_at/expires_at
    window. (An image without the route answers 422 from MinerMiddleware;
    the validator treats every non-200 as "use SSH".)
    """
    intent = await _admit_verify_intent(request)
    service = _get_local_verify_service()
    # Busy is answered before the nonce is claimed, so a refused-because-busy intent is not burnt:
    # the validator may re-send the same signed intent once the executor is free.
    if service.busy:
        raise HTTPException(status_code=409, detail="a verification is already running")
    if not _local_verify_nonces.claim(intent.nonce, float(intent.expires_at)):
        raise HTTPException(status_code=409, detail="Intent refused: nonce already used")

    try:
        result = await service.run(intent)
    except BusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    logger.info(
        "local verify done nonce=%s elapsed_ms=%d deadline_hit=%s steps=%s",
        intent.nonce,
        result.elapsed_ms,
        result.deadline_hit,
        {name: step.status for name, step in result.steps.items()},
    )
    return {**result.model_dump(by_alias=True), "validator_trust": validator_trust.report()}


_expected_digest_cache = ExpectedDigestCache()


@apis_router.get("/update-status")
async def get_update_status():
    """
    Self-check of the stack's update state (DAH-3419): the digest of the runner image
    this node runs against the digest the validator signed, and the executor's own
    image digest. `update_pending` is null when either digest is unknown.

    Kept off `/version`, which the container healthcheck polls with a 5 s budget.

    Returns:
        dict: {"version": "x.y.z", "runner": {"container", "running_digest",
        "expected_digest", "update_pending", "error"}, "executor": {"running_digest"}}
    """
    status = await _run_metrics_call(
        "update_status",
        functools.partial(collect_update_status, get_docker_client, _expected_digest_cache),
    )
    return {"version": _get_version(), **status}


@apis_router.get("/containers/{container_name}/logs")
async def stream_container_logs(
    container_name: str,
    x_signature: str = Header(..., description="Signature for authentication"),
    x_timestamp: int = Header(..., description="Unix timestamp used in signature"),
    follow: bool = Query(False, description="Follow log output"),
    tail: Optional[int] = Query(None, description="Number of lines to show from the end"),
    since: Optional[int] = Query(None, description="Unix timestamp to show logs since"),
    stdout: bool = Query(True, description="Include stdout"),
    stderr: bool = Query(True, description="Include stderr"),
):
    """
    Stream logs from a Docker container.

    Args:
        container_name: Name of the Docker container
        x_signature: Signature header for authentication
        x_timestamp: Timestamp header used in signature
        follow: Keep streaming new logs (like docker logs -f)
        tail: Number of lines from end (like docker logs --tail)
        since: Unix timestamp to filter logs
        stdout: Include stdout logs
        stderr: Include stderr logs

    Returns:
        StreamingResponse: Plain text stream of container logs
    """
    await verify_container_logs_signature(container_name, x_timestamp, x_signature)

    reserved_follow_stream = False
    if follow:
        reserved_follow_stream = await _reserve_follow_log_stream()
        if not reserved_follow_stream:
            raise HTTPException(status_code=429, detail="Too many active live log streams")

    def _lookup_container():
        client = docker.from_env()
        return client.containers.get(container_name)

    try:
        container = await _run_in_metrics_pool(
            f"container_logs_lookup:{container_name}",
            _lookup_container,
            timeout=CONTAINER_LOOKUP_TIMEOUT_SECONDS,
        )
    except Exception:
        if reserved_follow_stream:
            await _release_follow_log_stream()
        raise

    if not follow:
        def generate():
            for log in container.logs(
                stream=True,
                follow=False,
                tail=tail if tail else "all",
                since=since,
                stdout=stdout,
                stderr=stderr,
            ):
                yield log

        return StreamingResponse(generate(), media_type="text/plain")

    tail = _normalize_log_tail(tail)

    async def generate():
        loop = asyncio.get_running_loop()
        started = time.monotonic()
        queue = asyncio.Queue(maxsize=FOLLOW_LOG_STREAM_QUEUE_MAX_SIZE)
        stop_event = threading.Event()
        stream_ref = {}

        try:
            _container_log_stream_executor.submit(
                _produce_follow_container_logs,
                container=container,
                tail=tail,
                since=since,
                stdout=stdout,
                stderr=stderr,
                loop=loop,
                queue=queue,
                stop_event=stop_event,
                stream_ref=stream_ref,
            )
        except Exception:
            await _release_follow_log_stream()
            raise

        try:
            while True:
                remaining_seconds = FOLLOW_LOG_STREAM_MAX_SECONDS - (time.monotonic() - started)
                if remaining_seconds <= 0:
                    logger.info(
                        "Stopping live container log stream after %.1f seconds for %s",
                        FOLLOW_LOG_STREAM_MAX_SECONDS,
                        container_name,
                    )
                    break

                try:
                    log = await asyncio.wait_for(queue.get(), timeout=remaining_seconds)
                except asyncio.TimeoutError:
                    logger.info(
                        "Stopping live container log stream after %.1f seconds for %s",
                        FOLLOW_LOG_STREAM_MAX_SECONDS,
                        container_name,
                    )
                    break

                if log is _CONTAINER_LOG_STREAM_END:
                    break
                if isinstance(log, Exception):
                    raise log
                yield log
        finally:
            stop_event.set()
            close = getattr(stream_ref.get("iterator"), "close", None)
            if close:
                try:
                    close()
                except Exception:
                    logger.debug("Failed to close container logs iterator", exc_info=True)

    return StreamingResponse(generate(), media_type="text/plain")
