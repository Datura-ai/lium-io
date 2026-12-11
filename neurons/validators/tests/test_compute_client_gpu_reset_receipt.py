"""A GPU reset whose backend acknowledges results keeps its finished answer until the receipt or the pod's delete."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from clients.compute_client import ComputeClient, OutgoingMessages
from payload_models.payloads import (
    AwaitedGpuResets,
    ContainerDeleteOnNodeLeftRequest,
    ContainerDeleteRequest,
    GpuResetErrorCode,
    GpuResetResultReceipt,
    PodGpuResetResult,
    ResetPodGpuRequest,
)
from services.docker_service import cut_off_reset_check
from services.redis_service import BACKEND_COMMAND_PREFIX, BackendCommand, RedisService
from test_compute_client_command_dedup import LEAD_KEY, LEAD_TOKEN, FakeRedis

POD = dict(miner_hotkey="miner", executor_id="executor", pod_id="pod")


class KeepingRedis(FakeRedis):
    """FakeRedis plus sets, and a Lua SET with ttl 0 that keeps the value until deleted."""

    async def set(self, key, value, *, nx=False, ex=None):
        return await super().set(key, value, nx=nx, ex=None if ex == 0 else ex)

    async def sadd(self, key, member):
        self.values.setdefault(key, (set(), float("inf")))[0].add(member)

    async def srem(self, key, member):
        self.values.get(key, (set(), 0))[0].discard(member)

    async def smembers(self, key):
        return set(self.values.get(key, (set(), 0))[0])


@pytest.fixture
def client():
    service = RedisService.__new__(RedisService)
    service.redis = KeepingRedis()
    service.redis.values[LEAD_KEY] = (LEAD_TOKEN, float("inf"))  # this connector leads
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


@pytest.mark.asyncio
async def test_a_reset_whose_answer_cannot_be_kept_is_never_run(client):
    service = client.miner_service.redis_service
    service.index_kept_reset_answer = AsyncMock(side_effect=ConnectionError("redis down"))

    await client.miner_driver(reset())

    client.miner_service.handle_container.assert_not_awaited()
    assert client.message_queue == [client.miner_service._handle_container_error.return_value]
    assert await kept_answer(client) is None  # the claim is released: a resend may start it


@pytest.mark.asyncio
async def test_the_answer_is_stored_before_it_is_published(client):
    service = client.miner_service.redis_service
    store = service.update_backend_command
    published_when_stored = []

    async def update_backend_command(command_id, claim, value, ttl):
        if value and BackendCommand.model_validate_json(value).state == "finished":
            published_when_stored.append(list(client.message_queue))
        return await store(command_id, claim, value, ttl)

    service.update_backend_command = update_backend_command

    await client.miner_driver(reset())

    assert published_when_stored == [[]]
    assert client.message_queue == [client.miner_service.handle_container.return_value]


@pytest.mark.asyncio
async def test_a_receipt_never_removes_a_running_claim(client):
    started, finish = asyncio.Event(), asyncio.Event()

    async def handle_container(job):
        started.set()
        await finish.wait()
        return PodGpuResetResult(**POD, request_id="reset", ok=True)

    client.miner_service.handle_container.side_effect = handle_container
    task = asyncio.create_task(client.miner_driver(reset()))
    await asyncio.wait_for(started.wait(), 1)
    await client.miner_driver(GpuResetResultReceipt(**POD, reset_command_id="reset"))
    resend = asyncio.create_task(client.miner_driver(reset()))
    await asyncio.sleep(0.01)
    finish.set()
    await asyncio.gather(task, resend)

    assert client.miner_service.handle_container.await_count == 1


def test_a_receipt_enabled_reset_requires_its_command_id():
    with pytest.raises(ValueError, match="requires a command_id"):
        ResetPodGpuRequest(
            **POD, container_name="container", gpu_uuids=["GPU-1"], request_id="reset", answer_until_receipt=True
        )


def awaited(*ids):
    return AwaitedGpuResets(message_type="AwaitedGpuResets", reset_command_ids=list(ids)).model_dump_json()


@pytest.mark.asyncio
async def test_a_node_moved_while_the_validator_was_offline_loses_its_answer_on_the_reconnect_list(client):
    await client.miner_driver(reset())

    await client.handle_message(awaited())

    assert await kept_answer(client) is None
    assert await client.miner_service.redis_service.redis.smembers("kept_reset_answers:pod") == set()


@pytest.mark.asyncio
async def test_a_listed_reset_survives_the_reconnect_and_still_replays(client):
    await client.miner_driver(reset())

    await client.handle_message(awaited("reset"))
    await client.miner_driver(reset())

    assert client.miner_service.handle_container.await_count == 1
    response = client.miner_service.handle_container.return_value
    assert client.message_queue == [response, response]


@pytest.mark.asyncio
async def test_an_empty_list_drops_only_answers_kept_for_a_receipt(client):
    redis = client.miner_service.redis_service.redis
    await client.miner_driver(reset())
    plain = reset(answer_until_receipt=False).model_copy(update={"command_id": "plain"})
    await client.miner_driver(plain)

    await client.handle_message(awaited())

    assert await kept_answer(client) is None
    assert await redis.get(BACKEND_COMMAND_PREFIX + "plain") is not None


@pytest.mark.asyncio
async def test_a_reset_still_running_keeps_its_claim_through_the_list(client):
    started, finish = asyncio.Event(), asyncio.Event()

    async def handle_container(job):
        started.set()
        await finish.wait()
        return PodGpuResetResult(**POD, request_id="reset", ok=True)

    client.miner_service.handle_container.side_effect = handle_container
    task = asyncio.create_task(client.miner_driver(reset()))
    await asyncio.wait_for(started.wait(), 1)
    await client.handle_message(awaited())
    await client.miner_driver(reset())  # a resend while it runs: ignored, never a second run
    finish.set()
    await task

    assert client.miner_service.handle_container.await_count == 1


@pytest.mark.asyncio
async def test_a_validator_frozen_past_any_claim_window_runs_the_reset_once_and_replays_that_run(client):
    # DAH-7508 stand: `docker pause` froze the run and its claim refresh, the claim expired, and the backend's resend
    # on the reconnect started a second reset whose answer was then dropped
    started, finish = asyncio.Event(), asyncio.Event()
    first = PodGpuResetResult(**POD, request_id="reset", ok=False, error_code="ExecutorUnreachable")

    async def handle_container(job):
        started.set()
        await finish.wait()
        return first

    client.miner_service.handle_container.side_effect = handle_container
    redis = client.miner_service.redis_service.redis
    task = asyncio.create_task(client.miner_driver(reset()))
    await asyncio.wait_for(started.wait(), 1)
    redis.now += 10 * 3600  # frozen: no refresh ran in all that time
    resend = asyncio.create_task(client.miner_driver(reset()))
    await asyncio.sleep(0.01)
    finish.set()
    await asyncio.gather(task, resend)
    await client.miner_driver(reset())  # the next resend replays the one run's answer

    assert client.miner_service.handle_container.await_count == 1
    assert client.message_queue == [first, first]


@pytest.mark.asyncio
async def test_a_connector_taking_the_lead_from_a_frozen_one_never_runs_its_reset_again(client):
    # DAH-7508: a standby took the lead while the leader was frozen mid-reset; its start-up clear let the backend's
    # resend start a second reset of the same command
    started, finish = asyncio.Event(), asyncio.Event()
    runs = []

    async def handle_container(job):
        if cut_off_reset_check.get():
            return PodGpuResetResult(**POD, request_id="reset", ok=True)  # the host shows no reset unit left
        runs.append(job)
        started.set()
        await finish.wait()
        return PodGpuResetResult(**POD, request_id="reset", ok=True, container_restarted=True)

    client.miner_service.handle_container.side_effect = handle_container
    task = asyncio.create_task(client.miner_driver(reset()))
    await asyncio.wait_for(started.wait(), 1)
    # the new leader's start
    await client.miner_service.redis_service.clear_running_backend_commands(LEAD_KEY, LEAD_TOKEN)
    resend = asyncio.create_task(client.miner_driver(reset()))  # the backend's resend to the new leader
    await asyncio.sleep(0.01)
    finish.set()  # the frozen leader's run ends; its answer has no claim left to store into
    await asyncio.gather(task, resend)
    # the frozen run's own result is never published beside the new leader's kept answer
    assert [(m.ok, m.error_code) for m in client.message_queue] == [(False, GpuResetErrorCode.ExecutorUnreachable)]
    client.message_queue.clear()
    await client.miner_driver(reset())  # a later resend replays the one answer

    assert len(runs) == 1
    [unknown] = client.message_queue
    assert (unknown.ok, unknown.error_code, unknown.pod_stopped) == (False, GpuResetErrorCode.ExecutorUnreachable, None)
    assert "result is unknown" in unknown.detail


@pytest.mark.asyncio
async def test_a_cut_off_reset_is_answered_only_once_the_host_shows_its_reset_unit_gone(client):
    service = client.miner_service.redis_service
    service.redis.values[BACKEND_COMMAND_PREFIX + "reset"] = (
        BackendCommand(state="running", owner="run-cut-off-by-the-start", kept=True).model_dump_json(),
        float("inf"),
    )
    await service.clear_running_backend_commands(LEAD_KEY, LEAD_TOKEN)
    unit_gone, checks = [False], []

    async def handle_container(job):
        assert cut_off_reset_check.get()  # only the host read, never a second reset
        checks.append(job)
        if unit_gone[0]:
            return PodGpuResetResult(**POD, request_id="reset", ok=True)
        return PodGpuResetResult(**POD, request_id="reset", ok=False, error_code=GpuResetErrorCode.OperationInProgress)

    client.miner_service.handle_container.side_effect = handle_container
    await client.miner_driver(reset())  # the unit may still run: no answer, so the backend keeps the pod
    assert client.message_queue == []
    assert BackendCommand.model_validate_json(await kept_answer(client)).cut_off

    unit_gone[0] = True
    await client.miner_driver(reset())
    [unknown] = client.message_queue
    assert (unknown.ok, unknown.error_code) == (False, GpuResetErrorCode.ExecutorUnreachable)
    assert BackendCommand.model_validate_json(await kept_answer(client)).state == "finished"
    assert len(checks) == 2


@pytest.mark.asyncio
async def test_a_backend_that_sends_no_list_leaves_the_kept_answer(client):
    await client.miner_driver(reset())
    client.miner_service.redis_service.redis.now += 10 * 900

    assert await kept_answer(client) is not None
