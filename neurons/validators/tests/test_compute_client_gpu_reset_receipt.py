"""A GPU reset whose backend acknowledges results keeps its finished answer until the receipt or the pod's delete."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from clients.compute_client import ComputeClient, OutgoingMessages
from core.config import settings
from payload_models.payloads import (
    ContainerDeleteOnNodeLeftRequest,
    ContainerDeleteRequest,
    GpuResetResultReceipt,
    PodGpuResetResult,
    ResetPodGpuRequest,
)
from services.redis_service import BACKEND_COMMAND_PREFIX, RedisService
from test_compute_client_command_dedup import FakeRedis

POD = dict(miner_hotkey="miner", executor_id="executor", pod_id="pod")


class KeepingRedis(FakeRedis):
    """FakeRedis plus sets, and a Lua SET with ttl 0 that keeps the value until deleted."""

    async def set(self, key, value, *, nx=False, ex):
        return await super().set(key, value, nx=nx, ex=float("inf") if ex == 0 else ex)

    async def sadd(self, key, member):
        self.values.setdefault(key, (set(), float("inf")))[0].add(member)

    async def srem(self, key, member):
        self.values.get(key, (set(), 0))[0].discard(member)

    async def smembers(self, key):
        return set(self.values.get(key, (set(), 0))[0])


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "BACKEND_COMMAND_CLAIM_TTL_SECONDS", 3)
    monkeypatch.setattr(settings, "BACKEND_COMMAND_HEARTBEAT_SECONDS", 0.001)
    service = RedisService.__new__(RedisService)
    service.redis = KeepingRedis()
    service.lock = asyncio.Lock()
    client = ComputeClient.__new__(ComputeClient)
    client.message_queue = OutgoingMessages()
    client.lock = asyncio.Lock()
    client.logging_extra = {}
    client.miner_service = MagicMock(redis_service=service)
    client.deleted_pod_ids = set()
    client.unrecorded_create_acceptances = {}
    client.resume_by_pod_id = {}
    client.get_miner_axon_info = AsyncMock(return_value=MagicMock(ip="127.0.0.1", port=8000))
    client.miner_service.handle_container = AsyncMock(
        return_value=PodGpuResetResult(**POD, request_id="reset", ok=True)
    )
    return client


def reset(answer_until_receipt=True):
    return ResetPodGpuRequest(
        **POD,
        command_id="reset",
        container_name="container",
        gpu_uuids=["GPU-1"],
        request_id="reset",
        answer_until_receipt=answer_until_receipt,
    )


async def kept_answer(client):
    return await client.miner_service.redis_service.redis.get(BACKEND_COMMAND_PREFIX + "reset")


@pytest.mark.asyncio
async def test_a_resend_after_the_old_answer_window_replays_without_resetting_again(client):
    await client.miner_driver(reset())
    client.miner_service.redis_service.redis.now += 10 * 900

    await client.miner_driver(reset())

    assert client.miner_service.handle_container.await_count == 1
    response = client.miner_service.handle_container.return_value
    assert client.message_queue == [response, response]


@pytest.mark.asyncio
async def test_the_receipt_drops_the_kept_answer(client):
    await client.miner_driver(reset())
    client.get_miner_axon_info.reset_mock()

    await client.miner_driver(GpuResetResultReceipt(**POD, reset_command_id="reset"))

    assert await kept_answer(client) is None
    assert await client.miner_service.redis_service.redis.smembers("kept_reset_answers:pod") == set()
    client.get_miner_axon_info.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "delete",
    [
        ContainerDeleteRequest(**POD, container_name="container"),
        ContainerDeleteOnNodeLeftRequest(**POD, container_name="container", create_command_id="create"),
    ],
)
async def test_the_pods_delete_drops_the_kept_answer(client, delete):
    await client.miner_driver(reset())
    client._drive_miner_job = AsyncMock()
    client._retire_backend_create_records_of_pod = AsyncMock()

    await client.miner_driver(delete)

    assert await kept_answer(client) is None


@pytest.mark.asyncio
async def test_a_delete_during_the_reset_leaves_no_answer_kept(client):
    started, finish = asyncio.Event(), asyncio.Event()

    async def handle_container(job):
        started.set()
        await finish.wait()
        return PodGpuResetResult(**POD, request_id="reset", ok=True)

    client.miner_service.handle_container.side_effect = handle_container
    task = asyncio.create_task(client.miner_driver(reset()))
    await asyncio.wait_for(started.wait(), 1)
    await client.miner_service.redis_service.drop_kept_reset_answers_of_pod("pod")
    finish.set()
    await task

    assert await kept_answer(client) is None


@pytest.mark.asyncio
async def test_a_backend_without_receipts_keeps_the_answer_900_seconds_as_before(client):
    redis = client.miner_service.redis_service.redis
    await client.miner_driver(reset(answer_until_receipt=False))
    assert redis.values[BACKEND_COMMAND_PREFIX + "reset"][1] == redis.now + 900
    redis.now += 901

    await client.miner_driver(reset(answer_until_receipt=False))

    assert client.miner_service.handle_container.await_count == 2
    assert await redis.smembers("kept_reset_answers:pod") == set()
