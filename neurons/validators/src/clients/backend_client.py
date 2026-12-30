"""Standardized HTTP client for backend API requests with validator signature."""

import asyncio
import hashlib
import json
import logging
import re
import time
from datetime import datetime
from typing import Any, ClassVar, TypeVar
from urllib.parse import quote, urlencode

import aiohttp
import bittensor
from protocol.vc_protocol.compute_requests import (
    DefaultDockerImage,
    DefaultDockerImagesResponse,
    DefaultJobPauseResponse,
    ExecutorHealthCheckResponse,
    FillerRunActiveResponse,
    NvmlReportAckResponse,
    PodHostRebootRecoveredResponse,
    PodRentalActiveResponse,
    PodSshReachabilityResponse,
    RentedExecutor,
    StorageOperationActiveResponse,
    FabricPort,
    RentedExecutorsResponse,
    RentedFabricPortResponse,
    RentedGpuDropResponse,
    RentedPod,
    RentedPodTargets,
    VerificationStartedResponse,
)
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_result, stop_after_attempt, wait_fixed

from clients.validator_portal_api import portal_owner_hotkeys
from core.utils import _m, get_extra_info
from services.node_host import trusted_session

logger = logging.getLogger(__name__)

# /proc/sys/kernel/random/boot_id: a lowercase UUID, so it needs no escaping in the signed request target
_BOOT_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")

# The canonical 8-4-4-4-12 form only. Executor uuids are the miner's own strings; the backend parses
# the batch as a list of UUIDs and rejects the whole request on one bad value, so a value that is not
# a UUID is dropped here and the rest of the miner's batch still goes out.
UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
# Most uuids one verification-started request carries; the backend refuses a longer list with 422.
# Sized well above the largest miners seen on prod (two miners with 148 executors between them, 8 Sep 2026).
VERIFICATION_STARTED_BATCH_MAX = 512

T = TypeVar("T", bound=BaseModel)


class CycleScoresReport(BaseModel):
    """The backend's receipt for a cycle's vector (DAH-4001)."""

    cycle_id: str
    created: bool


class SettledWeights(BaseModel):
    """The vector the backend settled for one tempo (DAH-4001): the cycles scored a day earlier, the withhold
    rule applied, frozen on first read. Empty `hotkey_scores` means nothing was scored in that window."""

    tempo_index: int
    window_from_block: int
    window_to_block: int
    cycle_ids: list[str]
    hotkey_scores: dict[str, float]
    withheld_count: int
    withheld_total: float
    refunded_count: int = 0
    refunded_total: float = 0.0
    mass_inactive_skipped: bool
    inclusion_block: int | None = None


class SettledWeightsResult(BaseModel):
    tempo_index: int
    inclusion_block: int | None = None


class LiveWeightsReceipt(BaseModel):
    inclusion_block: int
    created: bool


# the 4xx answers that mean the request itself is wrong; a 401/403 (a clock past the signature window) or a 429
# is the moment, not the request, and the report is kept for the next replay
DEFINITIVE_REJECTIONS = (400, 404, 422)


class BackendRejected(Exception):
    """The backend answered that the request itself is wrong, so sending it again would be wrong again."""

    def __init__(self, status: int):
        super().__init__(f"backend answered {status}")
        self.status = status


class HealthCheckTimedOut(Exception):
    """The executor health check got no answer within its wait: no API error, the wait ran out."""

    def __init__(self, timeout: float):
        super().__init__(f"no answer within {timeout} s")
        self.timeout = timeout


class BackendClient:
    """HTTP client with session pooling and validator signature headers."""

    _session: ClassVar[aiohttp.ClientSession | None] = None  # type only  # noqa: TID251
    _session_lock: ClassVar[asyncio.Lock] = asyncio.Lock()

    # DAH-2360: writing to a stale pooled keep-alive connection fails with
    # EPIPE before the request reaches the backend, so these errors are safe
    # to retry even for non-idempotent POSTs. Timeouts and 5xx are NOT retried:
    # by then the request may have reached the backend and run server-side.
    CONNECTION_ERRORS: ClassVar[tuple[type[Exception], ...]] = (
        aiohttp.ServerDisconnectedError,
        aiohttp.ClientConnectorError,
        aiohttp.ClientOSError,
    )
    # Short first pause (a stale connection heals instantly), longer second one
    # so a restarting backend pod has time to become ready.
    CONNECTION_RETRY_BACKOFF_SECONDS: ClassVar[tuple[float, ...]] = (1.0, 5.0)
    CONNECTION_RETRY_ATTEMPTS: ClassVar[int] = len(CONNECTION_RETRY_BACKOFF_SECONDS)
    # Drop idle pooled connections well before the server/ingress closes them.
    KEEPALIVE_TIMEOUT_SECONDS: ClassVar[int] = 30
    # A health check holds its connection for up to 5 minutes: the checks share half of the session's
    # connections, so a 10 s read never spends its time waiting for a free one.
    _health_check_slots: ClassVar[asyncio.Semaphore] = asyncio.Semaphore(10)

    def __init__(self, base_url: str, keypair: bittensor.Keypair):
        self.base_url = base_url.rstrip("/")
        self.keypair = keypair

    @classmethod
    async def get_session(cls) -> aiohttp.ClientSession:  # type only  # noqa: TID251
        if cls._session is None or cls._session.closed:
            async with cls._session_lock:
                if cls._session is None or cls._session.closed:
                    cls._session = trusted_session(
                        connector_kwargs=dict(
                            limit=100,
                            limit_per_host=20,
                            keepalive_timeout=cls.KEEPALIVE_TIMEOUT_SECONDS,
                        ),
                        timeout=aiohttp.ClientTimeout(total=None),
                    )
        return cls._session

    @classmethod
    async def close_session(cls) -> None:
        if cls._session is not None and not cls._session.closed:
            await cls._session.close()
            cls._session = None

    @staticmethod
    def signed_request_message(method: str, path_with_query: str, body: bytes, timestamp: str) -> str:
        """What the settlement routes verify (backend utils/auth.py validator_signed_message): the method, the path
        with its query, the body's hash and the timestamp, so a captured signature fits no other request."""
        return "\n".join(
            ["lium-validator-v1", method.upper(), path_with_query, hashlib.sha256(body).hexdigest(), timestamp]
        )

    def _get_signed_request_headers(self, method: str, path_with_query: str, body: bytes) -> dict[str, str]:
        timestamp = str(int(time.time()))
        message = self.signed_request_message(method, path_with_query, body, timestamp)
        return {
            "hotkey": self.keypair.ss58_address,
            "timestamp": timestamp,
            "signature": f"0x{self.keypair.sign(message).hex()}",
            "content-type": "application/json",
        }

    async def _signed_request(
        self,
        method: str,
        path_with_query: str,
        response_model: type[T],
        *,
        json_data: dict[str, Any] | None = None,
        timeout: int = 30,
        non_200_log_level: int = logging.ERROR,
        raise_on_4xx: bool = False,
    ) -> T | None:
        """A settlement call: the body is serialized once, and the signature covers these exact bytes."""
        body = b"" if json_data is None else json.dumps(json_data, separators=(",", ":"), sort_keys=True).encode()
        path = "/" + path_with_query.lstrip("/")
        return await self._request(
            method,
            path,
            response_model,
            add_signature=False,
            extra_headers=self._get_signed_request_headers(method, path, body),
            raw_body=body if json_data is not None else None,
            timeout=timeout,
            non_200_log_level=non_200_log_level,
            raise_on_4xx=raise_on_4xx,
        )

    async def get(
        self,
        path: str,
        response_model: type[T],
        *,
        add_signature: bool = True,
        timeout: int = 30,
        extra_headers: dict[str, str] | None = None,
    ) -> T | None:
        return await self._request(
            "GET",
            path,
            response_model,
            add_signature=add_signature,
            timeout=timeout,
            extra_headers=extra_headers,
        )

    async def post(
        self,
        path: str,
        response_model: type[T],
        *,
        json_data: dict[str, Any] | None = None,
        add_signature: bool = True,
        timeout: int = 30,
        extra_headers: dict[str, str] | None = None,
        non_200_log_level: int = logging.ERROR,
        raise_on_4xx: bool = False,
    ) -> T | None:
        return await self._request(
            "POST",
            path,
            response_model,
            json_data=json_data,
            add_signature=add_signature,
            timeout=timeout,
            extra_headers=extra_headers,
            non_200_log_level=non_200_log_level,
            raise_on_4xx=raise_on_4xx,
        )

    async def _request(
        self,
        method: str,
        path: str,
        response_model: type[T],
        *,
        json_data: dict[str, Any] | None = None,
        add_signature: bool = True,
        timeout: int = 30,
        extra_headers: dict[str, str] | None = None,
        non_200_log_level: int = logging.ERROR,
        raw_body: bytes | None = None,
        raise_on_4xx: bool = False,
    ) -> T | None:
        # single signed round-trip, retrying connection-level errors per backoff schedule.
        # `non_200_log_level`: an optional call whose route may not exist on the backend yet logs
        # a non-200 as a warning instead of an error (report_verification_started).
        url = f"{self.base_url}/{path.lstrip('/')}"
        context = {"url": url, "method": method}

        try:
            headers = {}
            if add_signature:
                # DAH-6169: every signed call signs method, path?query, body hash and timestamp; the bytes signed are sent
                if raw_body is None and json_data is not None:
                    raw_body = json.dumps(json_data, separators=(",", ":"), sort_keys=True).encode()
                headers = self._get_signed_request_headers(method, "/" + path.lstrip("/"), raw_body or b"")
            if extra_headers:
                headers.update(extra_headers)

            session = await self.get_session()
            for attempt in range(1 + self.CONNECTION_RETRY_ATTEMPTS):
                try:
                    start_time = time.perf_counter()
                    async with session.request(
                        method,
                        url,
                        headers=headers,
                        json=json_data if raw_body is None else None,
                        data=raw_body,
                        timeout=aiohttp.ClientTimeout(total=timeout),
                    ) as resp:
                        elapsed_ms = (time.perf_counter() - start_time) * 1000
                        logger.info(
                            _m(
                                f"HTTP {method} completed",
                                extra=get_extra_info({**context, "status": resp.status, "elapsed_ms": round(elapsed_ms, 1)}),
                            )
                        )
                        if resp.status != 200:
                            logger.log(
                                non_200_log_level,
                                _m(
                                    f"HTTP {method} failed",
                                    extra=get_extra_info({**context, "status": resp.status}),
                                ),
                            )
                            if raise_on_4xx and resp.status in DEFINITIVE_REJECTIONS:
                                raise BackendRejected(resp.status)
                            return None

                        try:
                            data = await resp.json()
                        except (aiohttp.ContentTypeError, json.JSONDecodeError) as e:
                            logger.error(
                                _m("Invalid JSON", extra=get_extra_info({**context, "error": str(e)}))
                            )
                            return None

                        try:
                            return response_model.model_validate(data)
                        except ValidationError as e:
                            logger.error(
                                _m("Validation failed", extra=get_extra_info({**context, "error": str(e)}))
                            )
                            return None
                except self.CONNECTION_ERRORS as e:
                    if attempt >= self.CONNECTION_RETRY_ATTEMPTS:
                        raise
                    logger.warning(
                        _m(
                            f"{method} connection error, retrying",
                            extra=get_extra_info(
                                {**context, "error": str(e), "attempt": attempt + 1}
                            ),
                        )
                    )
                    await asyncio.sleep(self.CONNECTION_RETRY_BACKOFF_SECONDS[attempt])

        except TimeoutError:
            logger.error(_m(f"{method} timeout", extra=get_extra_info(context)))
            return None
        except aiohttp.ClientError as e:
            logger.error(
                _m(f"{method} client error", extra=get_extra_info({**context, "error": str(e)}))
            )
            return None
        except BackendRejected:
            raise
        except Exception as e:
            logger.error(
                _m(f"{method} error", extra=get_extra_info({**context, "error": str(e)})), exc_info=True
            )
            return None

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_fixed(30),
        retry=retry_if_result(lambda x: x is None),
        # without this, tenacity raises RetryError after the last None
        retry_error_callback=lambda retry_state: None,
    )
    async def get_all_rented_executors(
        self, cycle_snapshot_block: int | None = None
    ) -> RentedExecutorsResponse | None:
        """Fetch all rented executors with their ports from the backend.

        Retried three times, 30 s apart: this is the cycle's snapshot, and a cycle without it
        cannot start. None when all three fail. A check that asks mid-cycle uses
        `get_rented_executors_now` instead. `cycle_snapshot_block`, the cycle's job block, marks the
        one read per cycle (DAH-6400): only that read counts as a resumed node's list read for its
        idle-pay hold, and a retry of it (same block) still holds the node.
        """
        return await self.get_rented_executors_now(cycle_snapshot_block=cycle_snapshot_block)

    async def get_rented_executors_now(
        self, cycle_snapshot_block: int | None = None
    ) -> RentedExecutorsResponse | None:
        """One un-retried read of the rented executors and fillers as the backend sees them now.

        For a check that re-asks after the cycle snapshot (DAH-3480): a backend that does not
        answer within the 30 s timeout returns None, and the caller decides what that means;
        nothing waits 60 s for two more attempts inside a running pipeline.
        """
        read_at = time.time()
        rented = await self._signed_request(
            "GET",
            "/internal/executors/rented"
            if cycle_snapshot_block is None
            else f"/internal/executors/rented?snapshot_cycle={cycle_snapshot_block}",
            RentedExecutorsResponse,
            timeout=30,
        )
        if rented is not None:
            rented.read_at = read_at
        return rented

    async def get_default_docker_image(
        self, gpu_model: str, driver_version: str
    ) -> list[DefaultDockerImage] | None:
        """Fetch the recommended/default template image(s) for a GPU + driver combo.

        Hits the same public `/executors/default-docker-image` endpoint the executor
        cache pre-pull consumes (DAH-2265 Plan 2). Advisory caller: no retry (must not
        block the validation pipeline), unsigned (mirrors the executor), and `get()`
        already returns None on any error / non-200 / bad JSON, so this fails open.
        """
        query = urlencode({"gpu_model": gpu_model, "driver_version": driver_version})
        response = await self.get(
            f"/executors/default-docker-image?{query}",
            DefaultDockerImagesResponse,
            add_signature=False,
            timeout=15,
        )
        return response.root if response is not None else None

    async def pause_default_job(self, *, miner_hotkey: str, executor_uuid: str) -> DefaultJobPauseResponse | None:
        """Ask the backend to stop Lium's Default Job on an idle node for a while; the backend decides."""
        return await self._signed_request(
            "POST",
            f"/internal/executors/{executor_uuid}/default-job/pause?miner_hotkey={miner_hotkey}",
            DefaultJobPauseResponse,
            timeout=10,
        )

    async def get_pod_rental_active(self, pod_id: str) -> PodRentalActiveResponse | None:
        """Fetch whether the backend still considers a pod rental active."""
        return await self._signed_request(
            "GET",
            f"/internal/pods/{pod_id}/rental-active",
            PodRentalActiveResponse,
            timeout=10,
        )

    async def report_pod_host_reboot_recovered(
        self, pod_id: str, container_finished_at: str
    ) -> PodHostRebootRecoveredResponse | None:
        """Tell the backend a pod was revived after its host rebooted, so the renter can be told.

        container_finished_at is the container's exit time, which the backend uses to recognise
        the same downtime reported by a later cycle while keeping a genuine second reboot of the
        same pod a separate event. Older backends 404 and the caller treats that as nothing to do.
        """
        return await self._signed_request(
            "POST",
            f"/internal/pods/{pod_id}/host-reboot-recovered",
            PodHostRebootRecoveredResponse,
            json_data={"container_finished_at": container_finished_at},
            timeout=10,
        )

    async def report_rented_gpu_drop(
        self,
        pod_id: str,
        *,
        state: str,
        executor_id: str,
        first_seen_at: str,
        consecutive_cycles: int,
        expected_gpu_count: int,
        visible_gpu_count: int,
        missing_uuids: list[str],
        nvml_error_code: int | None,
        faults: list[str],
        pod_gpu_count: int | None,
        rented_gpu_count: int | None,
        nvml_gpu_count: int,
        gpu_details: list[dict] | None = None,
        observed_at: str | None = None,
        cpu_count: int | None = None,
        ram_total: int | None = None,
    ) -> RentedGpuDropResponse | None:
        """Tell the backend a rented pod's node lost a GPU (``state="fault"``) or has all of them back
        (``state="recovered"``).

        The backend keeps one incident per pod until the recovery and tells the provider, support and
        the renter once per incident. Older backends 404, which is no answer: the caller reports again
        next cycle. ``expected_gpu_count``, ``visible_gpu_count``, ``rented_gpu_count`` (every pod's
        ``gpu_count`` summed, None when one is unknown) and ``nvml_gpu_count`` are executor-wide;
        ``pod_gpu_count`` is this pod's own share, so a split node's renters can be told apart.
        ``gpu_details``: the scrape's card list, sent when the anchored cards are gone. ``cpu_count`` and
        ``ram_total`` (KiB): the same scrape's counts, sent with it: the swap can be a move to another host, and the
        backend recreates the pod with that host's share (DAH-7143).
        ``observed_at``: when the check saw the fault or the clean result (a retried recovery keeps it).
        """
        return await self._signed_request(
            "POST",
            f"/internal/pods/{quote(str(pod_id), safe='')}/gpu-drop",
            RentedGpuDropResponse,
            json_data={
                "state": state,
                "executor_id": executor_id,
                "first_seen_at": first_seen_at,
                "consecutive_cycles": consecutive_cycles,
                "expected_gpu_count": expected_gpu_count,
                "visible_gpu_count": visible_gpu_count,
                "missing_uuids": missing_uuids,
                "nvml_error_code": nvml_error_code,
                "faults": faults,
                "pod_gpu_count": pod_gpu_count,
                "rented_gpu_count": rented_gpu_count,
                "nvml_gpu_count": nvml_gpu_count,
                **({"gpu_details": gpu_details} if gpu_details else {}),
                **({"cpu_count": cpu_count} if gpu_details and cpu_count else {}),
                **({"ram_total": ram_total} if gpu_details and ram_total else {}),
                **({"observed_at": observed_at} if observed_at else {}),
            },
            timeout=10,
            non_200_log_level=logging.WARNING,
        )

    async def report_rented_fabric_port(
        self,
        pod_id: str,
        *,
        state: str,
        executor_id: str,
        down_ports: list[FabricPort],
        active_port_count: int,
        since: str,
        observed_at: str,
    ) -> RentedFabricPortResponse | None:
        """Tell the backend a rented pod's node lost a fabric port it had ACTIVE (``state="down"``) or has every one
        back (``state="recovered"``); the backend tells a cluster member's renter and Lium. Older backends 404,
        which is no answer: the caller reports again next cycle."""
        return await self._signed_request(
            "POST",
            f"/internal/pods/{quote(str(pod_id), safe='')}/fabric-port",
            RentedFabricPortResponse,
            json_data={
                "state": state,
                "executor_id": executor_id,
                "down_ports": [port.model_dump(exclude_none=True) for port in down_ports],
                "active_port_count": active_port_count,
                "since": since,
                "observed_at": observed_at,
            },
            timeout=10,
            non_200_log_level=logging.WARNING,
        )

    async def get_rented_pod_targets(self) -> RentedExecutorsResponse | None:
        """The watch's per-minute read: only pod_id, ip, miner_hotkey, port and status
        (`?light=true`), shaped as the rented list the probe takes. A 4xx (a backend without the
        parameter) falls back to the full list."""
        try:
            answer = await self._signed_request(
                "GET", "/internal/executors/rented?light=true", RentedPodTargets, timeout=30, raise_on_4xx=True
            )
        except BackendRejected:
            return await self.get_rented_executors_now()
        if answer is None or isinstance(answer.root, RentedExecutorsResponse):
            return answer and answer.root  # None, or the full list from a backend that ignores the parameter
        return RentedExecutorsResponse(
            executors={
                row.pod_id: RentedExecutor(
                    miner_hotkey=row.miner_hotkey,
                    executor_ip_address=row.ip,
                    executor_ip_port="",
                    pods=[
                        RentedPod(
                            pod_id=row.pod_id,
                            container_name="",
                            ssh_port=row.port,
                            status=row.status,
                            ssh_unreachable_since=row.ssh_unreachable_since,
                        )
                    ],
                )
                for row in answer.root
            }
        )

    async def report_pod_ssh_reachability(
        self,
        pod_id: str,
        *,
        state: str,
        since: str,
        result: str | None,
        errno: int | None,
        observed_at: str,
        answered_before: bool | None = None,
    ) -> PodSshReachabilityResponse | None:
        """Tell the backend a rented pod's SSH stopped answering (``state="unreachable"``, ``since`` =
        the first missed probe) or answers again (``state="reachable"``, ``since`` = when it came back).

        Raises ``BackendRejected`` on 404 (an older backend without the route); None on any other
        failure, which the caller reports again next tick.
        """
        return await self.post(
            f"/internal/pods/{quote(str(pod_id), safe='')}/ssh-reachability",
            PodSshReachabilityResponse,
            json_data={
                "state": state,
                "since": since,
                "result": result,
                "errno": errno,
                # DAH-5215 review: the backend stores these to order and judge observations
                "probe_result": result,
                "answered_before": answered_before,
                "observed_at": observed_at,
                "source": "watch",
            },
            timeout=10,
            # once a minute per down pod: the watch logs the counts, not every failed post
            non_200_log_level=logging.DEBUG,
            raise_on_4xx=True,
        )

    async def get_filler_run_active(
        self,
        filler_run_id: str,
        *,
        container_missing: bool = False,
        boot_id: str | None = None,
        gpu_set_moved: bool = False,
        check_started_at: datetime | None = None,
    ) -> FillerRunActiveResponse | None:
        """Fetch whether the backend still considers a Lium filler run active.

        container_missing=True tells the backend this re-check was triggered by the filler
        container being ABSENT on the host: the backend accumulates those reports and closes a
        run the validator keeps seeing containerless (DAH-2471 zombie reconciliation). Older
        backends simply ignore the query param. boot_id is the host's kernel boot id
        this cycle read; it rides along only on such a report and only in the form a boot id has.
        gpu_set_moved=True: this cycle's GPU check found no card of the node's anchored GPU set.
        check_started_at: when this node's check started; sent only together with gpu_set_moved,
        so a re-check without the flag is the same call as before.
        """
        params: dict[str, str] = {}
        if container_missing:
            params["container_missing"] = "true"
            if boot_id and _BOOT_ID.fullmatch(boot_id):
                params["boot_id"] = boot_id
        if gpu_set_moved:
            params["gpu_set_moved"] = "true"
            if check_started_at is not None:
                params["check_started_at"] = check_started_at.isoformat()
        path = f"/internal/filler-runs/{filler_run_id}/active"
        if params:
            # ":" stays literal: aiohttp sends %3A as ":", and the signature must cover the target as sent
            path += f"?{urlencode(params, safe=':')}"
        return await self._signed_request("GET", path, FillerRunActiveResponse, timeout=10)

    async def get_storage_operation_active(
        self, operation_id: str
    ) -> StorageOperationActiveResponse | None:
        """Whether the backend still has this storage operation open; None when it did not say."""
        return await self.get(
            f"/internal/storage-operations/{operation_id}/active",
            StorageOperationActiveResponse,
            timeout=10,
        )

    async def check_executor_health(
        self,
        miner_address: str,
        miner_port: int,
        miner_hotkey: str,
        container_port: int,
        host_port: int | None = None,
        executor_id: str | None = None,
        rental_in_progress: bool = False,
        gpu_uuids: list[str] | None = None,
        cpu_count: int | None = None,
        loopback_plugin: str | None = None,
        upload_nonce: str | None = None,
        timeout: int = 300,
    ) -> ExecutorHealthCheckResponse | None:
        """Check executor health via backend API.

        Args:
            miner_address: Miner IP address
            miner_port: Miner SSH port
            miner_hotkey: Miner hotkey (SS58 address)
            container_port: The outside port the backend connects to over SSH
            host_port: The host port the router forwards container_port to (the mapping's internal side,
                DAH-6946); the backend publishes the test container there. None omits it (same number).
            executor_id: Executor ID (optional)
            rental_in_progress: True if this validator already sees an active customer rental for the
                executor. Lets the backend skip the container-creating check immediately; the backend
                still re-checks the DB itself when this is False.
            gpu_uuids: GPU UUIDs from the scrape this cycle. The backend's probe asks the container
                runtime to resolve exactly these instead of `--gpus all`, which never names a card
                and so let a host advertising GPUs it cannot hand over pass the check (DAH-2614).
            cpu_count: Advertised CPU-core count from the scrape this cycle. The backend creates the
                probe with `--cpus=<cpu_count>`, so a host claiming more cores than it physically has
                is rejected by its own Docker daemon (CPU_QUOTA_EXCEEDS_HOST) rather than only in a
                paying customer's rent (DAH-2671). None omits the flag.
            loopback_plugin: The plugin alias this validator creates rental volumes on. The backend
                probes that plugin; without it (or on an older backend, which ignores it) only the
                legacy plugin is probed. None omits the field.
            upload_nonce: The dated nonce (datura fresh_upload_nonce) the backend signs into its SSH-key upload
                with the miner binding, as this validator's own uploads do (DAH-6606), so a captured upload
                signature goes stale. None for a miner that does not relay the field (upload_nonce_for_miner).
            timeout: Seconds to wait; the backend needs time to SSH and verify the container.

        Returns:
            ExecutorHealthCheckResponse if successful, None otherwise

        Raises:
            HealthCheckTimedOut: no answer within `timeout`, so the caller can tell its own wait from an API error.
        """
        validator_hotkey = self.keypair.ss58_address
        path = f"/validator/{validator_hotkey}/executor-health-check"

        json_data = {
            "miner_address": miner_address,
            "miner_port": miner_port,
            "miner_hotkey": miner_hotkey,
            "container_port": container_port,
            "rental_in_progress": rental_in_progress,
            # Sent from this cycle's scrape rather than read from the backend's stored specs: those
            # are a cycle behind and absent entirely on an executor's first pass — the very check
            # where a fabricated GPU matters most.
            "gpu_uuids": gpu_uuids or [],
        }

        # Same rationale as gpu_uuids: send the count this cycle's scrape produced, not the backend's
        # stored specs. Omitted when unset so an unchanged backend keeps the pre-DAH-2671 behaviour.
        if cpu_count is not None:
            json_data["cpu_count"] = cpu_count

        if loopback_plugin is not None:
            json_data["loopback_plugin"] = loopback_plugin

        if host_port is not None:
            json_data["host_port"] = host_port

        if executor_id:
            json_data["executor_id"] = executor_id

        # DAH-6740: the backend signs its own SSH key for these too, so the executor of a node the listing's owner set
        # up under another of their accounts takes it (an older backend ignores the field). It signs them only with
        # the dated upload_nonce (an undated signature would never expire).
        owner_hotkeys = portal_owner_hotkeys(miner_hotkey)
        if owner_hotkeys:
            json_data["owner_hotkeys"] = sorted(owner_hotkeys)
        if upload_nonce is not None:
            json_data["upload_nonce"] = upload_nonce

        try:
            # the whole call, the wait for a slot and the retries included: a connection retry must not restart the wait
            async with asyncio.timeout(timeout), self._health_check_slots:
                return await self._signed_request(
                    "POST",
                    path,
                    ExecutorHealthCheckResponse,
                    json_data=json_data,
                    # past the wait above, so a timeout is always this wait's own and never read as a failed request
                    timeout=timeout + 5,
                )
        except TimeoutError:
            logger.error(
                _m("Executor health check timeout", extra=get_extra_info({"path": path, "timeout": timeout}))
            )
            raise HealthCheckTimedOut(timeout) from None

    async def report_verification_started(
        self, *, job_batch_id: str, miner_hotkey: str, executor_uuids: list[str], started_at: datetime
    ) -> None:
        """Tell the backend a miner's executors have just started their validation pipelines (DAH-3019).

        One signed POST per miner per cycle, `{job_batch_id, miner_hotkey, started_at, executor_uuids}`.
        Per miner, not per executor: a miner's executors are launched in one `gather` and start within
        a fraction of a second, and the whole cycle fires at once — per executor that was 483 requests
        in 17 s (222 in one second) on prod, per miner it is 104 with a peak second of 39. The provider
        portal turns the start, with the per-step durations of earlier runs, into "verifying · step
        3/6 · ~70 s left".
        Fire-and-forget: never raises, a 10-s timeout, no retry of its own (only `_request`'s two
        connection-error retries that every call gets) — a missed report costs the provider a progress
        bar, not a verdict. Until the backend has the route (lium-platform#120) the 404 is a warning,
        not an error. Uuids that are not UUIDs are dropped; more than 512 are split.
        """
        uuids = [u for u in executor_uuids if UUID_RE.match(u or "")]
        if len(uuids) < len(executor_uuids):
            logger.warning(
                _m(
                    "Verification start not reported for executors whose uuid is not a UUID",
                    extra={
                        "miner_hotkey": miner_hotkey,
                        "skipped": [str(u)[:80] for u in executor_uuids if not UUID_RE.match(u or "")],
                    },
                )
            )
        if not uuids:
            return
        path = f"/validator/{self.keypair.ss58_address}/verification-started"
        for start in range(0, len(uuids), VERIFICATION_STARTED_BATCH_MAX):
            chunk = uuids[start : start + VERIFICATION_STARTED_BATCH_MAX]
            try:
                await self._signed_request(
                    "POST",
                    path,
                    VerificationStartedResponse,
                    json_data={
                        "job_batch_id": job_batch_id,
                        "miner_hotkey": miner_hotkey,
                        "started_at": started_at.isoformat(),
                        "executor_uuids": chunk,
                    },
                    timeout=10,
                    non_200_log_level=logging.WARNING,
                )
            except Exception as exc:
                logger.warning(
                    _m(
                        "Failed to report verification start",
                        extra={
                            "miner_hotkey": miner_hotkey,
                            "job_batch_id": job_batch_id,
                            "executors": len(chunk),
                            "error": str(exc),
                        },
                    )
                )

    async def report_unknown_driver(self, driver_version: str, arch: str = "x86_64") -> None:
        """Ask the backend to verify an unknown NVIDIA driver (DAH-2451) for the node's machine_arch (DAH-7574).

        Fire-and-forget: the backend enqueues + resolves the driver against NVIDIA's
        official installer, and the verdict reaches this validator later via shared
        config. Never raises — a reporting failure must not disturb the pipeline.
        """
        try:
            await self._signed_request(
                "POST",
                "/v1/nvml-driver/report-unknown",
                NvmlReportAckResponse,
                json_data={"driver_version": driver_version, "arch": arch},
                timeout=10,
            )
        except Exception as exc:
            logger.warning(_m("Failed to report unknown driver", extra={"driver": driver_version, "error": str(exc)}))

    # DAH-4001 — rolling idle settlement

    async def report_cycle_scores(self, payload: dict[str, Any]) -> CycleScoresReport | None:
        """Hand a cycle's vector and per-node rows to the backend, which settles it a day later. `payload` is the
        request body (see core/settlement.py); the caller keeps it for replay when this returns None."""
        return await self._signed_request(
            "POST",
            f"/validator/{self.keypair.ss58_address}/cycles",
            CycleScoresReport,
            json_data=payload,
            raise_on_4xx=True,
        )

    async def get_settled_weights(self, tempo_index: int, tempo_blocks: int) -> SettledWeights | None:
        """The vector to submit this tempo; None when the backend is unreachable."""
        path = f"/validator/{self.keypair.ss58_address}/settled-weights?tempo_index={tempo_index}&tempo_blocks={tempo_blocks}"
        return await self._signed_request("GET", path, SettledWeights)

    async def report_live_weights(self, inclusion_block: int, cycle_ids: list[str]) -> LiveWeightsReceipt | None:
        """Live weights this validator put on chain (settlement shadow or off) and the cycles summed into them, so the
        backend credits the epochs they pay to those cycles, not to the last settled window."""
        return await self._signed_request(
            "POST",
            f"/validator/{self.keypair.ss58_address}/live-weights",
            LiveWeightsReceipt,
            json_data={"inclusion_block": inclusion_block, "cycle_ids": cycle_ids},
            raise_on_4xx=True,
        )

    async def report_settled_weights_result(self, tempo_index: int, inclusion_block: int) -> SettledWeightsResult | None:
        path = f"/validator/{self.keypair.ss58_address}/settled-weights/{tempo_index}/result"
        return await self._signed_request(
            "POST", path, SettledWeightsResult, json_data={"inclusion_block": inclusion_block}
        )
