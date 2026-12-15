import logging
import time
from typing import Annotated

import bittensor
from datura.requests.validator_requests import (
    SimpleValidatorRequest,
    ExecutorInfo,
    ExecutorListResponse,
    SSHPubKeySubmitRequest,
    SSHPubKeyRemoveRequest,
    GetPodLogsRequest,
)
from datura.requests.miner_requests import (
    AcceptSSHKeyRequest,
    FailedRequest,
    SSHKeyRemoved,
    PodLogsResponse,
)
from fastapi import APIRouter, Depends, Header, HTTPException, Request, status
from fastapi.routing import APIRoute

from core.config import settings
from core.utils import _m
from dependencies.auth import (
    authenticated_miner_hotkey,
    require_request_names_authenticated_miner,
    verify_simple_validator_signature,
    verify_validator_auth_from_headers,
)
from dependencies.signer import get_central_signer
from services.executor_service import RENTAL_REQUEST_HOOK_TIMEOUT_SECONDS, ExecutorService
from services.node_address import trusted_session

logger = logging.getLogger(__name__)


class ValidatorRoute(APIRoute):
    def get_route_handler(self):
        # Include body parsing and dependencies even if the validator clock runs ahead.
        handle = super().get_route_handler()

        async def timed(request: Request):
            request.state.received_at = time.monotonic()
            response = await handle(request)
            if settings.CENTRAL_MODE:
                logger.info(_m("validator_response_ready", {
                    "route": self.name,
                    "elapsed_ms": round((time.monotonic() - request.state.received_at) * 1000, 2),
                }))
            return response

        return timed


validator_router = APIRouter(route_class=ValidatorRoute)


async def _central_key_service(
    signer: Annotated[bittensor.Keypair | None, Depends(get_central_signer)],
) -> ExecutorService:
    # Only these two routes use this factory. Their central roster comes exclusively from the portal.
    return ExecutorService(executor_dao=None, ssh_service=None, signer=signer)


key_service_dependency = _central_key_service if settings.CENTRAL_MODE else ExecutorService


def _requested_at(x_timestamp: int) -> float:
    # Match verify_validator_auth_from_headers after it has checked the window.
    return x_timestamp / 1000 if x_timestamp > 1e12 else x_timestamp


@validator_router.post("/executors", response_model=ExecutorListResponse)
async def get_executors_for_validator(
    request: SimpleValidatorRequest,
    signer: Annotated[bittensor.Keypair | None, Depends(get_central_signer)],
    authenticated_validator: Annotated[str, Depends(verify_simple_validator_signature)],
    executor_service: Annotated[ExecutorService, Depends(ExecutorService)],
) -> ExecutorListResponse:
    """Get list of executors available for authenticated validator.
    Requires simple signature authentication: validator signs their own hotkey.
    Returns 200 with empty list if no executors found (not 404).

    Args:
        request: Request with signature and validator_hotkey
        authenticated_validator: Validated hotkey (after signature verification)
        executor_service: Service to retrieve executor information

    Returns:
        ExecutorListResponse: List of executors available for the validator

    Raises:
        HTTPException: 500 if database error or data serialization fails
    """
    try:
        keypair = signer if signer is not None else settings.get_bittensor_wallet().get_hotkey()
        miner_hotkey = keypair.ss58_address
        executors = await executor_service.get_executors_for_validator(authenticated_validator, miner_hotkey)
    except Exception as e:
        logger.error(
            "Failed to retrieve executors for validator %s: %s",
            authenticated_validator,
            str(e),
            exc_info=True
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve executor list. Please try again later.",
        )

    return ExecutorListResponse(
        validator_hotkey=authenticated_validator,
        executors=[
            ExecutorInfo(
                uuid=str(executor.uuid),
                address=executor.address,
                port=executor.port
            )
            for executor in executors
        ],
    )


@validator_router.post("/api/validator/ssh-pubkey-submit", response_model=AcceptSSHKeyRequest | FailedRequest)
async def submit_ssh_pubkey(
    request: SSHPubKeySubmitRequest,
    http_request: Request,
    authenticated_validator: Annotated[str, Depends(verify_validator_auth_from_headers)],
    authenticated_miner: Annotated[str, Depends(authenticated_miner_hotkey)],
    executor_service: Annotated[ExecutorService, Depends(key_service_dependency)],
    x_timestamp: Annotated[int, Header(alias="X-Timestamp")],
) -> AcceptSSHKeyRequest | FailedRequest:
    """Submit SSH public key to miner (REST API version).
    
    Requires authentication via headers: X-Validator-Hotkey, X-Miner-Hotkey, X-Timestamp, X-Signature.
    
    Args:
        request: SSHPubKeySubmitRequest containing public_key and other info
        authenticated_validator: Validated validator hotkey (from headers)
        executor_service: Service to register pubkey
        
    Returns:
        AcceptSSHKeyRequest with executors or FailedRequest on error
    """
    require_request_names_authenticated_miner(request.miner_hotkey, authenticated_miner)
    try:
        logger.info("Validator %s sent SSH Pubkey via REST API.", authenticated_validator)
        
        registration = await executor_service.register_pubkey(
            authenticated_validator,
            request.miner_hotkey,
            request.public_key,
            request.validator_signature,
            request.executor_id,
            nonce=request.nonce,
            validator_miner_signature=request.validator_miner_signature,
            owner_hotkey_signatures=request.owner_hotkey_signatures,
            is_rental_request=request.is_rental_request,
            requested_at=_requested_at(x_timestamp),
            received_at=http_request.state.received_at if settings.CENTRAL_MODE else None,
        )
        executors = registration.accepted

        if request.is_rental_request and len(executors) == 1:
            # Invoke rental request hook if configured
            if settings.RENTAL_REQUEST_HOOK:
                import aiohttp
                try:
                    async with trusted_session() as session:
                        async with session.post(
                            settings.RENTAL_REQUEST_HOOK,
                            json={
                                "executor_address": executors[0].address,
                                "executor_port": executors[0].port,
                                "uuid": str(executors[0].uuid),
                            },
                            timeout=aiohttp.ClientTimeout(total=RENTAL_REQUEST_HOOK_TIMEOUT_SECONDS)
                        ) as resp:
                            if resp.status != 200:
                                logger.error(f"RENTAL_REQUEST_HOOK returned status {resp.status}: {await resp.text()}")
                except Exception as e:
                    logger.error(f"Exception in RENTAL_REQUEST_HOOK: {e}", exc_info=True)
        
        logger.info(
            "Sent AcceptSSHKeyRequest to validator %s via REST API. Returned executors: %d", 
            authenticated_validator,
            len(executors),
        )
        return AcceptSSHKeyRequest(
            executors=executors, known_executor_ids=registration.known_executor_ids,
            refused_executors=registration.refused,
        )
    except Exception as e:
        logger.error("Storing SSH key or Sending AcceptSSHKeyRequest failed: %s", str(e), exc_info=True)
        return FailedRequest(details=str(e))


@validator_router.post("/api/validator/ssh-pubkey-remove", response_model=SSHKeyRemoved | FailedRequest)
async def remove_ssh_pubkey(
    request: SSHPubKeyRemoveRequest,
    http_request: Request,
    x_timestamp: Annotated[int, Header(alias="X-Timestamp")],
    authenticated_validator: Annotated[str, Depends(verify_validator_auth_from_headers)],
    authenticated_miner: Annotated[str, Depends(authenticated_miner_hotkey)],
    executor_service: Annotated[ExecutorService, Depends(key_service_dependency)],
) -> SSHKeyRemoved | FailedRequest:
    """Remove SSH public key from miner (REST API version).
    
    Requires authentication via headers: X-Validator-Hotkey, X-Miner-Hotkey, X-Timestamp, X-Signature.
    
    Args:
        request: SSHPubKeyRemoveRequest containing public_key to remove
        authenticated_validator: Validated validator hotkey (from headers)
        executor_service: Service to deregister pubkey
        
    Returns:
        SSHKeyRemoved on success or FailedRequest on error
    """
    require_request_names_authenticated_miner(request.miner_hotkey, authenticated_miner)
    try:
        logger.info("Validator %s sent remove SSH Pubkey via REST API.", authenticated_validator)
        
        not_removed = await executor_service.deregister_pubkey(
            authenticated_validator,
            request.miner_hotkey,
            request.public_key,
            request.validator_signature,
            request.executor_id,
            requested_at=_requested_at(x_timestamp) if settings.CENTRAL_MODE else None,
            received_at=http_request.state.received_at if settings.CENTRAL_MODE else None,
        )
        if not_removed:
            logger.warning(
                "Executors did not confirm SSH key removal for validator %s: count=%d sample=%s",
                authenticated_validator, len(not_removed), not_removed[:20],
            )
            return FailedRequest(details=f"executors did not confirm the key removal: {', '.join(not_removed)}")
        logger.info("Sent SSHKeyRemoved to validator %s via REST API", authenticated_validator)
        return SSHKeyRemoved()
    except Exception as e:
        logger.error("Failed SSHKeyRemoved request: %s", str(e), exc_info=True)
        return FailedRequest(details=str(e))


@validator_router.post("/api/validator/pod-logs", response_model=PodLogsResponse | FailedRequest)
async def get_pod_logs(
    request: GetPodLogsRequest,
    authenticated_validator: Annotated[str, Depends(verify_validator_auth_from_headers)],
    authenticated_miner: Annotated[str, Depends(authenticated_miner_hotkey)],
    executor_service: Annotated[ExecutorService, Depends(ExecutorService)],
) -> PodLogsResponse | FailedRequest:
    """Get pod logs from miner (REST API version).
    
    Requires authentication via headers: X-Validator-Hotkey, X-Miner-Hotkey, X-Timestamp, X-Signature.
    
    Args:
        request: GetPodLogsRequest containing container_name and executor_id
        authenticated_validator: Validated validator hotkey (from headers)
        executor_service: Service to get pod logs
        
    Returns:
        PodLogsResponse with logs or FailedRequest on error
    """
    require_request_names_authenticated_miner(request.miner_hotkey, authenticated_miner)
    try:
        logger.info("Validator %s get pod logs for container %s via REST API.", authenticated_validator, request.container_name)
        
        logs = await executor_service.get_pod_logs(
            authenticated_validator, request.miner_hotkey, request.executor_id, request.container_name
        )
        logger.info("Sent GetPodLogs to validator %s via REST API. Returned logs: %d", authenticated_validator, len(logs))
        return PodLogsResponse(logs=logs)
    except Exception as e:
        logger.error("Failed GetPodLogs request: %s", str(e), exc_info=True)
        return FailedRequest(details=str(e))
