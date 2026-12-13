"""A GPU reset whose backend acknowledges results keeps its finished answer until the receipt or the pod's delete."""

import asyncio
import json
import time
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
from services.redis_service import BACKEND_COMMAND_PREFIX, CUT_OFF_OWNER, BackendCommand, RedisService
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
    client._lead_lock = MagicMock(local=MagicMock(token=LEAD_TOKEN))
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
async def test_a_failed_index_write_is_retried_and_the_reset_runs_once_with_its_answer_kept(client, monkeypatch):
    # answered "not started" with the claim released, a resend meanwhile could start it: the claim is held instead
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0)
    service = client.miner_service.redis_service
    index, failures = service.index_kept_reset_answer, [ConnectionError("redis down")]

    async def index_failing_once(*args):
        if failures:
            await client.miner_driver(reset())  # the backend's resend while the index is retried
            raise failures.pop()
        return await index(*args)

    service.index_kept_reset_answer = index_failing_once
    await client.miner_driver(reset())

    assert client.miner_service.handle_container.await_count == 1
    assert client.message_queue == [client.miner_service.handle_container.return_value]
    assert await service.redis.smembers("kept_reset_answers:pod") == {"reset"}


@pytest.mark.asyncio
async def test_a_reset_whose_claim_reply_was_lost_runs_once_and_a_resend_meanwhile_starts_nothing(
    client, monkeypatch
):
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0)
    service = client.miner_service.redis_service
    claim, lost = service.claim_backend_command, []

    async def claimed_then_reply_lost(*args):
        held = await claim(*args)
        if not lost:
            lost.append(held)
            await client.miner_driver(reset())  # the backend's resend before the claim is retried
            raise ConnectionError("reply lost")
        return held

    service.claim_backend_command = claimed_then_reply_lost
    await client.miner_driver(reset())

    assert client.miner_service.handle_container.await_count == 1
    assert client.message_queue == [client.miner_service.handle_container.return_value]


@pytest.mark.asyncio
async def test_an_end_write_whose_reply_was_lost_still_publishes_the_answer(client, monkeypatch):
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0)
    redis = client.miner_service.redis_service.redis
    run, lost = redis.eval, []

    async def eval_losing_the_end_writes_reply(script, numkeys, *args):
        written = await run(script, numkeys, *args)
        if numkeys == 1 and '"finished"' in args[2] and not lost:
            lost.append(written)
            raise ConnectionError("reply lost")
        return written

    redis.eval = eval_losing_the_end_writes_reply

    await client.miner_driver(reset())

    assert lost and client.message_queue == [client.miner_service.handle_container.return_value]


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
    await client.miner_driver(reset())  # a later resend

    assert len(runs) == 1
    # its result is unknown: nothing is published, not even the frozen run's own result, while it may still run
    assert client.message_queue == []
    marker = BackendCommand.model_validate_json(await kept_answer(client))
    assert (marker.state, marker.owner, marker.responses) == ("finished", CUT_OFF_OWNER, [])


A_DAY = 24 * 3600  # far past any reset run's bound


async def cut_off(client, started_at):
    marker = BackendCommand(state="finished", owner=CUT_OFF_OWNER, kept=True, started_at=started_at)
    await client.miner_service.redis_service.redis.set(BACKEND_COMMAND_PREFIX + "reset", marker.model_dump_json())


@pytest.mark.asyncio
async def test_the_cut_off_keeps_the_runs_start_time(client):
    service = client.miner_service.redis_service
    claim = BackendCommand(state="running", owner="run", kept=True, started_at=123.0).model_dump_json()
    await service.claim_backend_command("reset", claim, LEAD_KEY, LEAD_TOKEN)

    await service.clear_running_backend_commands(LEAD_KEY, LEAD_TOKEN)

    marker = BackendCommand.model_validate_json(await kept_answer(client))
    assert (marker.owner, marker.started_at) == (CUT_OFF_OWNER, 123.0)


@pytest.mark.asyncio
async def test_a_resend_of_a_cut_off_reset_that_may_still_run_gets_no_answer(client):
    await cut_off(client, time.time())

    await client.miner_driver(reset())

    assert client.message_queue == []
    client.miner_service.handle_container.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_resend_of_a_cut_off_reset_past_its_bound_gets_one_outcome_unknown_and_no_run(client):
    await cut_off(client, time.time() - A_DAY)

    await client.miner_driver(reset())

    [answer] = client.message_queue
    assert (answer.ok, answer.error_code, answer.pod_stopped) == (False, GpuResetErrorCode.OutcomeUnknown, None)
    client.miner_service.handle_container.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_later_resend_of_a_cut_off_reset_replays_the_stored_outcome_unknown(client):
    await cut_off(client, time.time() - A_DAY)
    await client.miner_driver(reset())

    await client.miner_driver(reset())

    first, second = client.message_queue
    assert first == second and first.error_code == GpuResetErrorCode.OutcomeUnknown
    assert len(BackendCommand.model_validate_json(await kept_answer(client)).responses) == 1


@pytest.mark.asyncio
async def test_a_cut_off_reset_stored_without_a_start_time_is_answered_at_once(client):
    # written by a validator from before the start time existed
    old = json.dumps({"state": "finished", "owner": CUT_OFF_OWNER, "responses": [], "kept": True})
    await client.miner_service.redis_service.redis.set(BACKEND_COMMAND_PREFIX + "reset", old)

    await client.miner_driver(reset())

    [answer] = client.message_queue
    assert answer.error_code == GpuResetErrorCode.OutcomeUnknown


@pytest.mark.asyncio
async def test_a_reset_whose_claim_a_new_leaders_start_cut_off_before_its_run_runs_nothing(client):
    service = client.miner_service.redis_service
    claim = service.claim_backend_command

    async def cut_off_after_the_claim(*args):
        held = await claim(*args)
        await service.clear_running_backend_commands(LEAD_KEY, LEAD_TOKEN)
        return held

    service.claim_backend_command = cut_off_after_the_claim
    await client.miner_driver(reset())

    client.miner_service.handle_container.assert_not_awaited()
    assert client.message_queue == []


def an_earlier_validators_start_up_clear(redis):
    """A rolled-back validator's start: it deletes every running claim and keeps every finished command."""
    for key, (value, _) in list(redis.values.items()):
        if key.startswith(BACKEND_COMMAND_PREFIX) and json.loads(value)["state"] == "running":
            del redis.values[key]


@pytest.mark.asyncio
async def test_a_rollback_after_a_takeover_never_runs_the_cut_off_reset_again(client):
    # the takeover marker must survive an older connector's start, which runs before its socket takes the resend
    started, finish = asyncio.Event(), asyncio.Event()
    runs = []

    async def handle_container(job):
        runs.append(job)
        started.set()
        await finish.wait()
        return PodGpuResetResult(**POD, request_id="reset", ok=True, container_restarted=True)

    client.miner_service.handle_container.side_effect = handle_container
    task = asyncio.create_task(client.miner_driver(reset()))
    await asyncio.wait_for(started.wait(), 1)
    await client.miner_service.redis_service.clear_running_backend_commands(LEAD_KEY, LEAD_TOKEN)
    an_earlier_validators_start_up_clear(client.miner_service.redis_service.redis)  # the rollback's start
    resend = asyncio.create_task(client.miner_driver(reset()))
    await asyncio.sleep(0.01)
    finish.set()
    await asyncio.gather(task, resend)

    assert len(runs) == 1
    assert client.message_queue == []


@pytest.mark.asyncio
async def test_a_backend_that_sends_no_list_leaves_the_kept_answer(client):
    await client.miner_driver(reset())
    client.miner_service.redis_service.redis.now += 10 * 900

    assert await kept_answer(client) is not None
