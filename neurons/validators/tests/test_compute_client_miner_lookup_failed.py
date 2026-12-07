"""A backend request whose miner cannot be looked up is answered with its own failure reply, never dropped."""

import asyncio
import functools
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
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
from clients.subtensor_client import SubtensorClient
from core.config import settings
from services.miner_service import MinerService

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
    client.miner_service._handle_container_error = functools.partial(MinerService._handle_container_error, None)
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
    lookup_fails.miner_service.handle_container.assert_not_called()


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


@pytest.fixture
def stuck_chain(client, monkeypatch):  # noqa: F811
    """The real lookup on a cold miner cache, whose chain read outlasts the answer the test waits for.
    The read ends by itself: the loop's shutdown joins its thread."""
    monkeypatch.setattr(settings, "MINER_LOOKUP_TIMEOUT_SECONDS", 0.2)
    subtensor = SubtensorClient.__new__(SubtensorClient)
    subtensor.miners = []
    subtensor._chain_reads_in_thread = True
    subtensor._chain_read_lock = asyncio.Lock()
    subtensor._miners_fetch_lock = asyncio.Lock()

    async def fetch_miners():
        subtensor.miners = await subtensor._run_chain_read(time.sleep, 3)

    subtensor.fetch_miners = fetch_miners
    client.subtensor_client = subtensor
    client.get_miner_axon_info = functools.partial(ComputeClient.get_miner_axon_info, client)
    client.miner_service._handle_container_error = functools.partial(MinerService._handle_container_error, None)
    return client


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
async def test_rent_finished_never_calls_the_miner_so_skips_its_lookup(lookup_fails):
    redis_service = lookup_fails.miner_service.redis_service
    redis_service.remove_pending_pod = AsyncMock()

    await lookup_fails._drive_miner_job(ExecutorRentFinishedRequest(**POD, create_command_id="create"))

    redis_service.remove_pending_pod.assert_awaited_once_with("miner", "executor", "pod", command_id="create")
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
    lookup_fails.miner_service._report_storage_dispatch_failure = AsyncMock()
    request = request_cls.model_construct(**POD)

    await lookup_fails._drive_miner_job(request)

    report = lookup_fails.miner_service._report_storage_dispatch_failure
    report.assert_awaited_once()
    assert report.await_args.args[0] is request
    assert isinstance(report.await_args.args[1], FailedContainerRequest)
    getattr(lookup_fails.backup_handler, handler).assert_not_called()
    assert list(lookup_fails.message_queue) == []
