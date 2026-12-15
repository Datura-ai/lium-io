import asyncio
import json
import logging
import time

import aiohttp
import bittensor
import yarl
from datura.requests.miner_requests import (
    AcceptSSHKeyRequest,
    FailedRequest,
    PodLogsResponse,
    RequestType,
    SSHKeyRemoved,
)
from datura.requests.validator_requests import (
    AuthenticationPayload,
    SSHPubKeyRemoveRequest,
    ssh_pubkey_removal_blob,
    ssh_pubkey_signing_blob,
)

from clients.validator_portal_api import portal_owner_hotkeys
from core.config import settings
from core.utils import _m, get_extra_info
from services.node_host import (
    NodeHostError,
    is_ip_literal,
    node_session,
    resolve_node_host,
    trusted_session,
)

logger = logging.getLogger("services.miner_service")

REST_SSH_SUBMIT_TIMEOUT = 30  # Timeout for SSH key submission requests
REST_SSH_REMOVE_TIMEOUT = 10  # Timeout for SSH key removal requests
# a connect that gets no answer (a stopped miner's address during a redeploy) fails fast as ConnectionTimeoutError
MINER_CONNECT_TIMEOUT_S = 10


def get_error_details(error: Exception) -> str:
    """Extract exception details. For RetryError unwraps the underlying exception."""
    last_attempt = getattr(error, 'last_attempt', None)
    if last_attempt:
        last_exc = last_attempt.exception()
        if last_exc:
            return f"RetryError, {type(last_exc).__name__}: {str(last_exc)}"
    return f"{type(error).__name__}: {str(error)}"


def is_miner_unreachable_error(error: Exception) -> bool:
    """A timeout, a refused/dropped connection or an axon address we refuse to dial: the miner is not reachable,
    not misbehaving (DAH-3593). A refused name arrives wrapped in a ClientConnectionError, a refused literal bare."""
    last_attempt = getattr(error, "last_attempt", None)
    if last_attempt is not None and last_attempt.exception() is not None:
        error = last_attempt.exception()
    return isinstance(error, (asyncio.TimeoutError, aiohttp.ClientConnectionError, NodeHostError))


def parse_miner_response(response_data: dict) -> AcceptSSHKeyRequest | FailedRequest | PodLogsResponse:
    """Parse miner REST API response based on message_type field.

    Args:
        response_data: JSON response data from miner

    Returns:
        Parsed response model (AcceptSSHKeyRequest, PodLogsResponse, or FailedRequest)

    Raises:
        ValueError: If message_type is missing or unknown
    """
    message_type_str = response_data.get("message_type")
    if not message_type_str:
        logger.error(
            f"Response missing message_type field. Raw payload: {json.dumps(response_data)}"
        )
        # Treat missing message_type as unexpected response
        return FailedRequest(
            message_type=RequestType.FailedRequest,
            details="Missing message_type in response"
        )

    try:
        message_type = RequestType(message_type_str)
    except ValueError:
        logger.error(
            f"Unknown message_type: {message_type_str}. Raw payload: {json.dumps(response_data)}"
        )
        # Treat unknown message_type as unexpected response
        return FailedRequest(
            message_type=RequestType.FailedRequest,
            details=f"Unknown message_type: {message_type_str}"
        )

    # Dispatch to appropriate model based on message_type
    if message_type == RequestType.AcceptSSHKeyRequest:
        return AcceptSSHKeyRequest.model_validate(response_data)
    elif message_type == RequestType.PodLogsResponse:
        return PodLogsResponse.model_validate(response_data)
    elif message_type in [RequestType.FailedRequest, RequestType.UnAuthorizedRequest, RequestType.SSHKeyRemoved]:
        return FailedRequest.model_validate(response_data)
    elif message_type == RequestType.SSHKeyRemoved:
        return SSHKeyRemoved.model_validate(response_data)
    else:
        # Handle any other unknown message types
        logger.error(
            f"Unexpected message_type: {message_type}. Raw payload: {json.dumps(response_data)}"
        )
        return FailedRequest(
            message_type=RequestType.FailedRequest,
            details=f"Unexpected message_type: {message_type}"
        )


def miner_base_url(address: str | None, port: int | str | None) -> str:
    """http://host:port of a miner's axon, with an IPv6 address bracketed (a bare one makes an unparsable URL)."""
    host = f"[{address.strip('[]')}]" if address and ":" in address else address
    return f"http://{host}:{port}"


class MinerRestClient:
    @staticmethod
    def _normalize_public_key(public_key: bytes | str) -> str:
        return public_key.decode("utf-8") if isinstance(public_key, bytes) else public_key

    def sign_validator_pubkey(
        self,
        keypair: bittensor.Keypair,
        public_key: bytes | str,
        nonce: str | None = None,
        miner_hotkey: str | None = None,
    ) -> str:
        """Sign the canonical SSH-pubkey blob (see datura.ssh_pubkey_signing_blob).

        Without a nonce this is the legacy signature over the bare public key.
        When an attestation nonce rides the request it MUST be passed here so it
        is covered by the signature — otherwise the executor rejects the request.
        """
        pubkey = self._normalize_public_key(public_key)
        return f"0x{keypair.sign(ssh_pubkey_signing_blob(pubkey, nonce, miner_hotkey)).hex()}"

    def _sign_validator_removal(self, keypair: bittensor.Keypair, public_key: bytes | str) -> str:
        """Sign the removal message (datura.ssh_pubkey_removal_blob), which no upload accepts."""
        return f"0x{keypair.sign(ssh_pubkey_removal_blob(self._normalize_public_key(public_key))).hex()}"

    def owner_hotkey_signatures(
        self, keypair: bittensor.Keypair, public_key: bytes | str, nonce: str | None, miner_hotkey: str
    ) -> dict[str, str] | None:
        """DAH-6740: the miner-bound signature for each other hotkey of the listing owner, None when there is none."""
        hotkeys = portal_owner_hotkeys(miner_hotkey)
        if not hotkeys:
            return None
        return {h: self.sign_validator_pubkey(keypair, public_key, nonce=nonce, miner_hotkey=h) for h in sorted(hotkeys)}

    def auth_headers(self, my_key: bittensor.Keypair, miner_hotkey: str) -> dict:
        """Generate authentication headers for REST API requests.

        IMPORTANT: Uses AuthenticationPayload.blob_for_signing() for canonical serialization.
        This contract is defined in datura/datura/requests/validator_requests.py
        """
        payload = AuthenticationPayload(
            validator_hotkey=my_key.ss58_address,
            miner_hotkey=miner_hotkey,
            timestamp=int(time.time()),
        )
        signature = f"0x{my_key.sign(payload.blob_for_signing()).hex()}"

        return {
            "X-Validator-Hotkey": my_key.ss58_address,
            "X-Miner-Hotkey": miner_hotkey,
            "X-Timestamp": str(payload.timestamp),
            "X-Signature": signature,
        }

    def serialize_request(self, request) -> dict:
        """Serialize a Pydantic request model to dict for JSON serialization.

        Handles bytes fields by ensuring they're properly encoded.
        """
        # Use model_dump_json and parse back to ensure proper serialization
        # This handles bytes fields correctly (base64 encoding)
        return json.loads(request.model_dump_json())

    async def request(
        self,
        method: str,
        url: str,
        json_data: dict,
        headers: dict,
        timeout: int,
        log_extra: dict,
        operation_name: str,
    ) -> tuple[int, dict | None]:
        """Make a REST API request to miner with proper error handling and logging.

        Args:
            method: HTTP method (e.g., 'POST', 'GET')
            url: Full URL to request
            json_data: JSON payload to send
            headers: HTTP headers
            timeout: Request timeout in seconds
            log_extra: Additional logging context
            operation_name: Name of operation for logging (e.g., 'SSH key submit')

        Returns:
            Tuple of (status_code, response_json). response_json is None if request failed
            or response is not valid JSON.

        Raises:
            asyncio.TimeoutError: If request times out
            aiohttp.ClientError: For other HTTP client errors
        """
        try:
            # The URL is the miner's own axon address: only a public one is dialled (the connector checks a
            # name; aiohttp dials a literal without a lookup, so it is checked here), and a redirect is never
            # followed to another address.
            target = yarl.URL(url)
            # a miner the operator configured (a dev copy's in-cluster miner, a stand's local one) is not an address a
            # miner reported, so it is dialled as set
            configured = (target.host, target.port) in settings.configured_miner_origins()
            if not configured and target.host and is_ip_literal(target.host):
                await resolve_node_host(target.host, target.port)
            async with trusted_session() if configured else node_session() as session:
                async with session.request(
                    method=method,
                    url=url,
                    json=json_data,
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=timeout, sock_connect=MINER_CONNECT_TIMEOUT_S),
                    allow_redirects=False,
                ) as response:
                    response.raise_for_status
                    response_data = await response.json()
                    return response.status, response_data
        except asyncio.TimeoutError:
            # DAH-3593: DEBUG — the caller logs the outcome once; a timeout here is the miner
            # not answering, and this line doubled every one of them.
            logger.debug(
                _m(
                    f"REST API {operation_name} timed out after {timeout}s",
                    extra=get_extra_info({
                        **log_extra,
                        "timeout": timeout,
                        "url": url,
                    }),
                ),
            )
            raise
        # a refused literal address is the same outcome as the connector's refusal of a name (a ClientError)
        except (aiohttp.ClientError, NodeHostError) as e:
            logger.debug(
                _m(
                    f"REST API {operation_name} client error",
                    extra=get_extra_info({
                        **log_extra,
                        "error": str(e),
                        "error_type": type(e).__name__,
                        "url": url,
                    }),
                ),
            )
            raise
        except Exception as e:
            logger.error(
                _m(
                    f"REST API {operation_name} unexpected error",
                    extra=get_extra_info({
                        **log_extra,
                        "error": get_error_details(e),
                        "url": url,
                    }),
                ),
                exc_info=True,
            )
            raise

    async def remove_ssh_key(
        self,
        base_url: str,
        my_key: bittensor.Keypair,
        public_key: bytes,
        miner_hotkey: str,
        executor_id: str | None,
        log_extra: dict,
    ) -> bool:
        """Remove SSH key from miner via REST API.

        Args:
            base_url: Base URL of miner (e.g., 'http://192.168.1.1:8000')
            my_key: Validator's keypair for authentication
            public_key: SSH public key to remove
            miner_hotkey: Miner's hotkey
            executor_id: Optional executor ID
            log_extra: Additional logging context

        Returns:
            True if removal was successful (status 200), False otherwise.
            Logs warnings for failures but does not raise exceptions.
        """
        try:
            remove_request = SSHPubKeyRemoveRequest(
                public_key=public_key,
                validator_signature=self._sign_validator_removal(my_key, public_key),
                executor_id=executor_id,
                miner_hotkey=miner_hotkey,
            )

            status, data = await self.request(
                method="POST",
                url=f"{base_url}/api/validator/ssh-pubkey-remove",
                json_data=self.serialize_request(remove_request),
                headers=self.auth_headers(my_key, miner_hotkey),
                timeout=REST_SSH_REMOVE_TIMEOUT,
                log_extra=log_extra,
                operation_name="SSH key removal",
            )

            # the miner answers a refusal as 200 + FailedRequest: only SSHKeyRemoved means every executor removed it
            message_type = data.get("message_type") if isinstance(data, dict) else None
            if status != 200 or message_type != RequestType.SSHKeyRemoved.value:
                logger.warning(
                    _m(
                        "Failed to remove SSH key via REST API. Validator key may still be present on miner",
                        extra=get_extra_info({
                            **log_extra,
                            "status": status,
                            "message_type": message_type,
                            "details": data.get("details") if isinstance(data, dict) else None,
                            "miner_hotkey": miner_hotkey,
                            "executor_id": executor_id,
                        }),
                    ),
                )
                return False

            return True

        except Exception as e:
            # DAH-3593: a miner that does not answer is the offline-miner case the job request
            # already reported at WARNING; anything else keeps its WARNING.
            unreachable = is_miner_unreachable_error(e)
            log = logger.info if unreachable else logger.warning
            log(
                _m(
                    "Failed to remove SSH key via REST API. Validator key may still be present on miner",
                    extra=get_extra_info({
                        **log_extra,
                        "reason": "miner_unreachable" if unreachable else "remove_failed",
                        "error": get_error_details(e),
                        "miner_hotkey": miner_hotkey,
                        "executor_id": executor_id,
                    }),
                ),
            )
            return False
