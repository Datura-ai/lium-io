"""A backend request whose miner cannot be looked up is answered with its own failure reply, never dropped."""

import asyncio
import functools
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from payload_models.payloads import (
    AddDebugSshKeyRequest,
    AddSshPublicKeyRequest,
    BackupContainerRequest,
    CancelStorageOperationRequest,
    ContainerCreateRequest,
    ContainerDeleteRequest,
    ContainerStartRequest,
    ContainerStopRequest,
    ExecutorRentFinishedRequest,
    FailedAddDebugSshKey,
    FailedContainerErrorCodes,
    FailedContainerRequest,
    FailedGetPodLogs,
    GetPodLogsRequestFromServer,
    InstallJupyterServerRequest,
    JupyterInstallationFailed,
    LockPodGpuClocksRequest,
    PodGpuClocksResult,
    PodGpuResetResult,
    RemoveSshPublicKeysRequest,
    ResetPodGpuRequest,
    RestoreContainerRequest,
)
from clients.compute_client import ComputeClient
from clients.subtensor_client import OptedInMinerSnapshot, SubtensorClient
from clients.validator_portal_api import OptedInMiner, ValidatorPortalAPI
from core.config import settings
from services.container_service import ContainerService

from tests.test_compute_client_command_dedup import client  # noqa: F401  (pytest fixture)

BASE = {"command_id": "cmd", "miner_hotkey": "miner", "executor_id": "executor"}
POD = {**BASE, "pod_id": "pod"}

REQUESTS = [
    (ResetPodGpuRequest(**POD, container_name="c", gpu_uuids=["GPU-1"], request_id="req"), PodGpuResetResult),
    (LockPodGpuClocksRequest(**POD, container_name="c", gpu_uuids=["GPU-1"], request_id="req"), PodGpuClocksResult),
    (ContainerCreateRequest(**POD, docker_image="image", gpu_uuids=[]), FailedContainerRequest),
    (ContainerDeleteRequest(**POD, container_name="c"), FailedContainerRequest),
    (ContainerStopRequest(**POD, container_name="c"), FailedContainerRequest),
    (ContainerStartRequest(**POD, container_name="c", local_volume_path="/root"), FailedContainerRequest),
    (AddSshPublicKeyRequest(**POD, container_name="c"), FailedContainerRequest),
    (RemoveSshPublicKeysRequest(**POD, container_name="c"), FailedContainerRequest),
    (InstallJupyterServerRequest(**POD, container_name="c", jupyter_port_map=(1, 2)), JupyterInstallationFailed),
    (GetPodLogsRequestFromServer(**POD, container_name="c"), FailedGetPodLogs),
    (AddDebugSshKeyRequest(**BASE, public_key="key"), FailedAddDebugSshKey),
]


@pytest.fixture
def lookup_fails(client):  # noqa: F811
    client.get_miner_axon_info = AsyncMock(side_effect=RuntimeError("hotkey not registered"))
    client.container_service.container_error_reply = ContainerService.container_error_reply
    return client


@pytest.mark.asyncio
@pytest.mark.parametrize(("job_request", "reply_type"), REQUESTS, ids=[type(r).__name__ for r, _ in REQUESTS])
async def test_failed_lookup_answers_once_with_its_own_failure(lookup_fails, job_request, reply_type):
    await lookup_fails._drive_miner_job(job_request.model_copy())

    replies = list(lookup_fails.message_queue)
    assert [type(reply) for reply in replies] == [reply_type]
    reply = replies[0]
    assert reply.miner_hotkey == "miner" and reply.executor_id == "executor"
    assert "hotkey not registered" not in json.dumps(reply.model_dump(mode="json"))  # renter-safe text only
    if isinstance(reply, (PodGpuResetResult, PodGpuClocksResult)):
        assert reply.ok is False and reply.request_id == "req"
    if isinstance(reply, FailedContainerRequest):
        # not a host fault, so never kept as a billing exemption
        assert reply.error_code == FailedContainerErrorCodes.ExceptionError
        expects_id = isinstance(
            job_request, (ContainerCreateRequest, ContainerDeleteRequest, AddSshPublicKeyRequest, RemoveSshPublicKeysRequest)
        )
        assert reply.command_id == ("cmd" if expects_id else "")
    lookup_fails.container_service.handle_container.assert_not_called()


@pytest.mark.asyncio
async def test_reset_failure_is_the_commands_cached_answer(lookup_fails):
    """Through the deduping driver: the failure is the command's answer, so a resend replays it."""
    job_request = REQUESTS[0][0].model_copy()
    await lookup_fails.miner_driver(job_request)
    await lookup_fails.miner_driver(job_request.model_copy())

    replies = list(lookup_fails.message_queue)
    assert [type(reply) for reply in replies] == [PodGpuResetResult, PodGpuResetResult]
    assert all(reply.request_id == "req" and reply.ok is False for reply in replies)
    assert lookup_fails.get_miner_axon_info.await_count == 1


def _cold_subtensor() -> SubtensorClient:
    subtensor = SubtensorClient.__new__(SubtensorClient)
    subtensor.miners = []
    subtensor.debug_miner = None
    subtensor.default_extra = {}
    subtensor._has_alerted_for_stale_portal_snapshot = False
    subtensor._chain_reads_in_thread = True
    subtensor._chain_read_lock = asyncio.Lock()
    subtensor._miners_fetch_lock = asyncio.Lock()
    return subtensor


@pytest_asyncio.fixture
async def stuck_chain(client, monkeypatch):  # noqa: F811
    """Keep the cold-cache read blocked through the assertions, then release it before loop shutdown."""
    release_read = threading.Event()

    def get_metagraph() -> None:
        release_read.wait(timeout=3)

    monkeypatch.setattr(settings, "MINER_LOOKUP_CHAIN_READ_TIMEOUT_SECONDS", 0.2)
    subtensor = _cold_subtensor()
    subtensor._resolve_opted_in_miners = AsyncMock(return_value=[])
    subtensor.get_metagraph = get_metagraph
    client.subtensor_client = subtensor
    client.get_miner_axon_info = functools.partial(ComputeClient.get_miner_axon_info, client)
    client.container_service.container_error_reply = ContainerService.container_error_reply

    yield client
    release_read.set()


@pytest.mark.asyncio
async def test_a_stuck_cold_cache_lookup_still_answers_the_reset(stuck_chain):
    await asyncio.wait_for(stuck_chain._drive_miner_job(REQUESTS[0][0].model_copy()), 1.5)

    replies = list(stuck_chain.message_queue)
    assert [type(reply) for reply in replies] == [PodGpuResetResult]
    assert replies[0].ok is False and replies[0].request_id == "req"


@pytest.mark.asyncio
async def test_a_reset_waiting_behind_a_stuck_chain_read_still_answers(stuck_chain):
    first = asyncio.create_task(stuck_chain._drive_miner_job(REQUESTS[0][0].model_copy()))
    await asyncio.sleep(0.05)  # the first lookup now holds the chain read
    second = REQUESTS[0][0].model_copy(update={"request_id": "req-2"})

    await asyncio.wait_for(asyncio.gather(first, stuck_chain._drive_miner_job(second)), 1.5)

    replies = list(stuck_chain.message_queue)
    assert sorted(reply.request_id for reply in replies) == ["req", "req-2"]
    assert all(isinstance(reply, PodGpuResetResult) and reply.ok is False for reply in replies)


@pytest.mark.asyncio
async def test_a_reset_behind_a_stuck_unbounded_warm_up_still_answers(stuck_chain):
    """The connector's warm-up loads the miners with no bound and holds the first load while its chain read hangs."""
    warm_up = asyncio.create_task(stuck_chain.subtensor_client.get_miners())
    await asyncio.sleep(0.05)  # the warm-up now holds the first load

    await asyncio.wait_for(stuck_chain._drive_miner_job(REQUESTS[0][0].model_copy()), 1.5)

    replies = list(stuck_chain.message_queue)
    assert [type(reply) for reply in replies] == [PodGpuResetResult]
    assert replies[0].ok is False and replies[0].request_id == "req"
    warm_up.cancel()


@pytest.mark.asyncio
async def test_a_portal_slower_than_the_bound_still_falls_back_to_the_cached_snapshot(client, monkeypatch):  # noqa: F811
    """A cold cache asks the portal first; when it runs into its own timeout, the cached snapshot still answers."""
    monkeypatch.setattr(settings, "MINER_LOOKUP_CHAIN_READ_TIMEOUT_SECONDS", 0.2)
    hotkey = SimpleNamespace(ss58_address="validator", sign=lambda _: b"sig")
    monkeypatch.setattr(type(settings), "get_bittensor_wallet", lambda _: SimpleNamespace(get_hotkey=lambda: hotkey))

    async def portal_runs_into_its_timeout(url, headers):
        await asyncio.sleep(0.4)
        raise asyncio.TimeoutError

    monkeypatch.setattr(ValidatorPortalAPI, "_request_opted_in_miners", staticmethod(portal_runs_into_its_timeout))
    snapshot = OptedInMinerSnapshot(
        cached_at=time.time(),
        miners=[OptedInMiner(miner_hotkey="miner", central_miner_ip="203.0.113.7", central_miner_port=8091)],
    )
    subtensor = _cold_subtensor()
    subtensor.redis_service = SimpleNamespace(get=AsyncMock(return_value=snapshot.model_dump_json()))
    neuron = SimpleNamespace(hotkey="miner", uid=7, axon_info=SimpleNamespace(ip="198.51.100.1", port=1, is_serving=True))
    subtensor.get_metagraph = lambda: SimpleNamespace(neurons=[neuron])
    client.subtensor_client = subtensor

    axon = await asyncio.wait_for(ComputeClient.get_miner_axon_info(client, "miner"), 1.5)

    assert (axon.ip, axon.port) == ("203.0.113.7", 8091)


@pytest.mark.asyncio
async def test_rent_finished_never_calls_the_miner_so_skips_its_lookup(lookup_fails):
    redis_service = lookup_fails.container_service.redis_service
    redis_service.remove_pending_pod = AsyncMock()

    await lookup_fails._drive_miner_job(ExecutorRentFinishedRequest(**POD, create_command_id="create"))

    redis_service.remove_pending_pod.assert_awaited_once_with("miner", "executor", "pod", command_id="create", created=True)
    lookup_fails.get_miner_axon_info.assert_not_called()
    assert list(lookup_fails.message_queue) == []


STORAGE = [
    (BackupContainerRequest, "handle_backup_container_req"),
    (RestoreContainerRequest, "handle_restore_container_req"),
    (CancelStorageOperationRequest, "handle_cancel_storage_operation_req"),
]
STORAGE_IDS = [cls.__name__ for cls, _ in STORAGE]


@pytest.mark.asyncio
@pytest.mark.parametrize(("request_cls", "handler"), STORAGE, ids=STORAGE_IDS)
async def test_storage_requests_reach_the_miner_at_its_looked_up_address(client, request_cls, handler):  # noqa: F811
    """The backend sends storage requests without a miner address; the handler posts to the miner with it."""
    client.get_miner_axon_info = AsyncMock(return_value=SimpleNamespace(ip="203.0.113.1", port=8000))
    client.backup_handler = AsyncMock()
    request = request_cls.model_construct(**POD)

    await client._drive_miner_job(request)

    client.get_miner_axon_info.assert_awaited_once_with("miner")
    assert (request.miner_address, request.miner_port) == ("203.0.113.1", 8000)
    getattr(client.backup_handler, handler).assert_awaited_once_with(request)


@pytest.mark.asyncio
@pytest.mark.parametrize(("request_cls", "handler"), STORAGE, ids=STORAGE_IDS)
async def test_storage_lookup_failure_goes_to_the_storage_report(lookup_fails, request_cls, handler):
    """As a miner-side storage failure does: reported through the storage report, not the reply queue."""
    lookup_fails.backup_handler = AsyncMock()
    lookup_fails.container_service.storage.report_dispatch_failure = AsyncMock()
    request = request_cls.model_construct(**POD)

    await lookup_fails._drive_miner_job(request)

    report = lookup_fails.container_service.storage.report_dispatch_failure
    report.assert_awaited_once()
    assert report.await_args.args[0] is request
    assert isinstance(report.await_args.args[1], FailedContainerRequest)
    getattr(lookup_fails.backup_handler, handler).assert_not_called()
    assert list(lookup_fails.message_queue) == []
