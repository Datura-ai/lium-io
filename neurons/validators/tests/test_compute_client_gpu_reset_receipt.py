"""A GPU reset whose backend acknowledges results keeps its finished answer until the receipt or the pod's delete."""

import asyncio
import json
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
from services.gpu_reset import ResetRunCheck
from services.container_service import InterruptedResetCheck
from services.redis_service import (
    BACKEND_COMMAND_PREFIX,
    CUT_OFF_OWNER,
    RETIRED_RESET_ANSWER_TTL_SECONDS,
    BackendCommand,
    RedisService,
)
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
    service.retired_resets = set()
    service.redis.values[LEAD_KEY] = (LEAD_TOKEN, float("inf"))  # this connector leads
    service.lock = asyncio.Lock()
    client = ComputeClient.__new__(ComputeClient)
    client.message_queue = OutgoingMessages()
    client.lock = asyncio.Lock()
    client.logging_extra = {}
    client.accepted_command_ids = {}
    client.container_service = MagicMock(redis_service=service)
    client._lead_lock = MagicMock(local=MagicMock(token=LEAD_TOKEN))
    client.deleted_pod_ids = set()
    client.unrecorded_create_acceptances = {}
    client.resume_by_pod_id = {}
    client.interrupted_reset_checks = {}
    client.get_miner_axon_info = AsyncMock(return_value=MagicMock(ip="127.0.0.1", port=8000))
    client.container_service.handle_container = AsyncMock(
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
    return await client.container_service.redis_service.redis.get(BACKEND_COMMAND_PREFIX + "reset")


@pytest.mark.asyncio
async def test_a_resend_after_the_old_answer_window_replays_without_resetting_again(client):
    await client.miner_driver(reset())
    client.container_service.redis_service.redis.now += 10 * 900

    await client.miner_driver(reset())

    assert client.container_service.handle_container.await_count == 1
    response = client.container_service.handle_container.return_value
    assert client.message_queue == [response, response]


@pytest.mark.asyncio
async def test_the_receipt_drops_the_kept_answer_after_the_answer_window(client):
    redis = client.container_service.redis_service.redis
    await client.miner_driver(reset())
    client.get_miner_axon_info.reset_mock()

    await client.miner_driver(GpuResetResultReceipt(**POD, reset_command_id="reset"))

    assert await redis.smembers("kept_reset_answers:pod") == set()
    client.get_miner_axon_info.assert_not_awaited()
    await client.miner_driver(reset())

    assert client.container_service.handle_container.await_count == 1
    response = client.container_service.handle_container.return_value
    assert client.message_queue == [response, response]
    redis.now += RETIRED_RESET_ANSWER_TTL_SECONDS + 1
    assert await kept_answer(client) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("waits", [3600, RETIRED_RESET_ANSWER_TTL_SECONDS + 1])
async def test_a_copy_that_waited_for_its_claim_never_repeats_an_acknowledged_reset(client, monkeypatch, waits):
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0)
    service = client.container_service.redis_service
    claim, waited = service.claim_backend_command, []

    async def acknowledged_while_the_copy_waits(*args):
        if len(waited) == 1:  # the copy's first try: Redis is away, and its loop then stalls
            waited.append(1)
            await client.miner_driver(GpuResetResultReceipt(**POD, reset_command_id="reset"))
            service.redis.now += waits
            raise ConnectionError("redis down")
        waited.append(1)
        return await claim(*args)

    service.claim_backend_command = acknowledged_while_the_copy_waits
    await client.miner_driver(reset())
    await client.miner_driver(reset())

    assert len(waited) == 3
    client.container_service.handle_container.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", ["after the copy", "during the copy's read"])
async def test_a_copy_during_the_drain_is_never_refused_while_the_accepted_reset_retries_its_claim(
    client, monkeypatch, ends
):
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0)
    service = client.container_service.redis_service
    claim, read, redis_back = service.claim_backend_command, service.get_backend_command, asyncio.Event()

    async def claim_once_redis_is_back(*args):
        if not redis_back.is_set():
            raise ConnectionError("redis down")
        return await claim(*args)

    async def accepted_run():
        await client.miner_driver(reset())
        client._end_accepted_command("reset")

    async def read_while_the_run_ends(command_id):
        found = await read(command_id)
        redis_back.set()
        await original
        return found

    service.claim_backend_command = claim_once_redis_is_back
    client._note_accepted_command("reset")  # as handle_message does when it accepts the original
    original = asyncio.create_task(accepted_run())
    await asyncio.sleep(0.01)
    client.draining = True
    if ends == "during the copy's read":
        service.get_backend_command = read_while_the_run_ends

    await client._handle_during_drain(reset())
    if ends == "after the copy":
        assert client.message_queue == []
        redis_back.set()
        await original

    assert client.container_service.handle_container.await_count == 1
    client.container_service.container_error_reply.assert_not_called()
    assert client.message_queue == [client.container_service.handle_container.return_value]


@pytest.mark.asyncio
@pytest.mark.parametrize("kept", [True, False])
@pytest.mark.parametrize("claim", [{"side_effect": ConnectionError("redis down")}, {"return_value": None}])
async def test_a_kept_reset_not_accepted_here_is_left_to_the_next_leader_during_the_drain(client, kept, claim):
    # the backend sends it again to the next leader: a refusal from here could arrive during that run
    client.container_service.redis_service.get_backend_command = AsyncMock(**claim)
    client.draining = True

    await client._handle_during_drain(reset(kept))

    assert len(client.message_queue) == client.container_service.container_error_reply.call_count == int(not kept)


@pytest.mark.asyncio
async def test_node_left_cleanup_preserves_the_current_reset_answer(client):
    await client.miner_driver(reset())
    client._drive_miner_job = AsyncMock()
    cleanup = ContainerDeleteOnNodeLeftRequest(
        **{**POD, "executor_id": "former"}, container_name="container", create_command_id="create"
    )

    await client.miner_driver(cleanup)
    client._drive_miner_job.assert_awaited_once_with(cleanup)
    client.container_service.redis_service.redis.now += 901
    await client.miner_driver(reset())

    client.container_service.handle_container.assert_awaited_once()
    response = client.container_service.handle_container.return_value
    assert client.message_queue == [response, response]


@pytest.mark.asyncio
async def test_the_pods_delete_drops_the_kept_answer(client):
    delete = ContainerDeleteRequest(**POD, container_name="container")
    await client.miner_driver(reset())
    client._drive_miner_job = AsyncMock()
    client._retire_backend_create_records_of_pod = AsyncMock()

    await client.miner_driver(delete)

    await client.miner_driver(reset())
    client.container_service.handle_container.assert_awaited_once()
    assert not (await client.container_service.redis_service.get_backend_command("reset")).responses
    client.container_service.redis_service.redis.now += RETIRED_RESET_ANSWER_TTL_SECONDS + 1
    assert await kept_answer(client) is None


@pytest.mark.asyncio
async def test_a_delete_during_the_reset_leaves_no_answer_kept(client):
    started, finish = asyncio.Event(), asyncio.Event()

    async def handle_container(job):
        started.set()
        await finish.wait()
        return PodGpuResetResult(**POD, request_id="reset", ok=True)

    client.container_service.handle_container.side_effect = handle_container
    task = asyncio.create_task(client.miner_driver(reset()))
    await asyncio.wait_for(started.wait(), 1)
    await client.container_service.redis_service.drop_kept_reset_answers_of_pod("pod")
    finish.set()
    await task
    await client.miner_driver(reset())
    client.container_service.handle_container.assert_awaited_once()
    assert not (await client.container_service.redis_service.get_backend_command("reset")).responses


@pytest.mark.asyncio
async def test_a_backend_without_receipts_keeps_the_answer_900_seconds_as_before(client):
    redis = client.container_service.redis_service.redis
    await client.miner_driver(reset(answer_until_receipt=False))
    assert redis.values[BACKEND_COMMAND_PREFIX + "reset"][1] == redis.now + 900
    redis.now += 901

    await client.miner_driver(reset(answer_until_receipt=False))

    assert client.container_service.handle_container.await_count == 2
    assert await redis.smembers("kept_reset_answers:pod") == set()


@pytest.mark.asyncio
async def test_a_failed_index_write_is_retried_and_the_reset_runs_once_with_its_answer_kept(client, monkeypatch):
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0)
    service = client.container_service.redis_service
    index, failures = service.redis.sadd, [ConnectionError("redis down")]

    async def index_failing_once(*args):
        if failures:
            raise failures.pop()
        return await index(*args)

    service.redis.sadd = index_failing_once
    await client.miner_driver(reset())
    assert not failures

    assert client.container_service.handle_container.await_count == 1
    assert client.message_queue == [client.container_service.handle_container.return_value]
    assert await service.redis.smembers("kept_reset_answers:pod") == {"reset"}


@pytest.mark.asyncio
async def test_a_reset_whose_claim_reply_was_lost_runs_once_and_a_resend_meanwhile_starts_nothing(
    client, monkeypatch
):
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0)
    service = client.container_service.redis_service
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

    assert client.container_service.handle_container.await_count == 1
    assert client.message_queue == [client.container_service.handle_container.return_value]


@pytest.mark.asyncio
async def test_an_end_write_whose_reply_was_lost_still_publishes_the_answer(client, monkeypatch):
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0)
    redis = client.container_service.redis_service.redis
    run, lost = redis.eval, []

    async def eval_losing_the_end_writes_reply(script, numkeys, *args):
        written = await run(script, numkeys, *args)
        if numkeys == 1 and '"finished"' in args[2] and not lost:
            lost.append(written)
            raise ConnectionError("reply lost")
        return written

    redis.eval = eval_losing_the_end_writes_reply

    await client.miner_driver(reset())

    assert lost and client.message_queue == [client.container_service.handle_container.return_value]


@pytest.mark.asyncio
async def test_the_answer_is_stored_before_it_is_published(client):
    service = client.container_service.redis_service
    store = service.update_backend_command
    published_when_stored = []

    async def update_backend_command(command_id, claim, value, ttl):
        if value and BackendCommand.model_validate_json(value).state == "finished":
            published_when_stored.append(list(client.message_queue))
        return await store(command_id, claim, value, ttl)

    service.update_backend_command = update_backend_command

    await client.miner_driver(reset())

    assert published_when_stored == [[]]
    assert client.message_queue == [client.container_service.handle_container.return_value]


@pytest.mark.asyncio
async def test_a_receipt_never_removes_a_running_claim(client):
    started, finish = asyncio.Event(), asyncio.Event()

    async def handle_container(job):
        started.set()
        await finish.wait()
        return PodGpuResetResult(**POD, request_id="reset", ok=True)

    client.container_service.handle_container.side_effect = handle_container
    task = asyncio.create_task(client.miner_driver(reset()))
    await asyncio.wait_for(started.wait(), 1)
    await client.miner_driver(GpuResetResultReceipt(**POD, reset_command_id="reset"))
    resend = asyncio.create_task(client.miner_driver(reset()))
    await asyncio.sleep(0.01)
    finish.set()
    await asyncio.gather(task, resend)

    assert client.container_service.handle_container.await_count == 1


def test_a_receipt_enabled_reset_requires_its_command_id():
    with pytest.raises(ValueError, match="requires a command_id"):
        ResetPodGpuRequest(
            **POD, container_name="container", gpu_uuids=["GPU-1"], request_id="reset", answer_until_receipt=True
        )


def awaited(*ids):
    return AwaitedGpuResets(message_type="AwaitedGpuResets", reset_command_ids=list(ids)).model_dump_json()


@pytest.mark.asyncio
@pytest.mark.parametrize("lead", ["another connector", None])
async def test_a_superseded_connectors_list_leaves_its_successors_reset_alone(client, lead):
    await cut_off(client, reset().model_dump_json())
    redis = client.container_service.redis_service.redis
    await redis.sadd("kept_reset_answers:pod", "reset")
    before = await kept_answer(client)
    redis.values[LEAD_KEY] = (lead, float("inf"))

    await client.handle_message(awaited())

    assert await kept_answer(client) == before
    assert await redis.smembers("kept_reset_answers:pod") == {"reset"}


@pytest.mark.asyncio
async def test_a_node_moved_while_the_validator_was_offline_loses_its_answer_on_the_reconnect_list(client):
    await client.miner_driver(reset())

    await client.handle_message(awaited())

    assert await client.container_service.redis_service.redis.smembers("kept_reset_answers:pod") == set()
    client.container_service.redis_service.redis.now += RETIRED_RESET_ANSWER_TTL_SECONDS + 1
    assert await kept_answer(client) is None


@pytest.mark.asyncio
async def test_a_listed_reset_survives_the_reconnect_and_still_replays(client):
    await client.miner_driver(reset())

    await client.handle_message(awaited("reset"))
    await client.miner_driver(reset())

    assert client.container_service.handle_container.await_count == 1
    response = client.container_service.handle_container.return_value
    assert client.message_queue == [response, response]


@pytest.mark.asyncio
async def test_an_empty_list_drops_only_answers_kept_for_a_receipt(client):
    redis = client.container_service.redis_service.redis
    await client.miner_driver(reset())
    plain = reset(answer_until_receipt=False).model_copy(update={"command_id": "plain"})
    await client.miner_driver(plain)

    await client.handle_message(awaited())

    assert await redis.smembers("kept_reset_answers:pod") == set()
    assert redis.values[BACKEND_COMMAND_PREFIX + "reset"][1] == redis.now + RETIRED_RESET_ANSWER_TTL_SECONDS
    assert await redis.get(BACKEND_COMMAND_PREFIX + "plain") is not None


@pytest.mark.asyncio
async def test_a_reset_still_running_keeps_its_claim_through_the_list(client):
    started, finish = asyncio.Event(), asyncio.Event()

    async def handle_container(job):
        started.set()
        await finish.wait()
        return PodGpuResetResult(**POD, request_id="reset", ok=True)

    client.container_service.handle_container.side_effect = handle_container
    task = asyncio.create_task(client.miner_driver(reset()))
    await asyncio.wait_for(started.wait(), 1)
    await client.handle_message(awaited())
    await client.miner_driver(reset())  # a resend while it runs: ignored, never a second run
    finish.set()
    await task

    assert client.container_service.handle_container.await_count == 1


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

    client.container_service.handle_container.side_effect = handle_container
    redis = client.container_service.redis_service.redis
    task = asyncio.create_task(client.miner_driver(reset()))
    await asyncio.wait_for(started.wait(), 1)
    redis.now += 10 * 3600  # frozen: no refresh ran in all that time
    resend = asyncio.create_task(client.miner_driver(reset()))
    await asyncio.sleep(0.01)
    finish.set()
    await asyncio.gather(task, resend)
    await client.miner_driver(reset())  # the next resend replays the one run's answer

    assert client.container_service.handle_container.await_count == 1
    assert client.message_queue == [first, first]


@pytest.mark.asyncio
async def test_a_connector_taking_the_lead_from_a_frozen_one_never_runs_its_reset_again(client):
    # DAH-7508: a standby took the lead while the leader was frozen mid-reset; its start-up clear let the backend's
    # resend start a second reset of the same command
    started, finish = asyncio.Event(), asyncio.Event()
    runs = []

    async def handle_container(job):
        if isinstance(job, InterruptedResetCheck):
            return None  # the host still shows a step of the frozen run active
        runs.append(job)
        started.set()
        await finish.wait()
        return PodGpuResetResult(**POD, request_id="reset", ok=True, container_restarted=True)

    client.container_service.handle_container.side_effect = handle_container
    task = asyncio.create_task(client.miner_driver(reset()))
    await asyncio.wait_for(started.wait(), 1)
    # the new leader's start
    await client.container_service.redis_service.clear_running_backend_commands(LEAD_KEY, LEAD_TOKEN)
    resend = asyncio.create_task(client.miner_driver(reset()))  # the backend's resend to the new leader
    await asyncio.sleep(0.01)
    finish.set()  # the frozen leader's run ends; its answer has no claim left to store into
    await asyncio.gather(task, resend)
    await client.miner_driver(reset())  # a later resend
    stop_checks(client)

    assert len(runs) == 1
    # nothing is published, not even the frozen run's own result, while the host may still run a step of it
    assert client.message_queue == []
    marker = BackendCommand.model_validate_json(await kept_answer(client))
    assert (marker.state, marker.owner, marker.responses) == ("finished", CUT_OFF_OWNER, [])


def stop_checks(client):
    for task in client.interrupted_reset_checks.values():
        task.cancel()


async def cut_off(client, request: str | None):
    marker = BackendCommand(state="finished", owner=CUT_OFF_OWNER, kept=True, request=request)
    await client.container_service.redis_service.redis.set(BACKEND_COMMAND_PREFIX + "reset", marker.model_dump_json())


async def checks_done(client):
    await asyncio.gather(*list(client.interrupted_reset_checks.values()))


def host_shows(*states):
    """handle_container for the host check: each call's ResetRunCheck, or None while a step may still be active."""
    answers = iter(states)

    async def handle_container(job):
        assert isinstance(job, InterruptedResetCheck), f"a reset ran: {job}"
        state = next(answers)
        return None if state is None else ResetRunCheck(container_running=state)

    return handle_container


@pytest.mark.asyncio
@pytest.mark.parametrize("already_cut_off", [False, True])
async def test_a_connector_start_answers_an_interrupted_reset_once_its_host_shows_no_step_active(client, already_cut_off):
    service = client.container_service.redis_service
    claim = BackendCommand(state="running", owner="run", kept=True, request=reset().model_dump_json())
    await service.claim_backend_command("reset", claim.model_dump_json(), LEAD_KEY, LEAD_TOKEN)
    if already_cut_off:
        await service.clear_running_backend_commands(LEAD_KEY, LEAD_TOKEN)

    client.container_service.handle_container.side_effect = host_shows(True)

    await client.check_interrupted_resets()
    await checks_done(client)

    [answer] = client.message_queue
    # a running container proves no restart: the run may have ended before its stop
    assert (answer.ok, answer.error_code, answer.pod_stopped, answer.container_restarted, answer.gpus) == (
        False, GpuResetErrorCode.ExecutorUnreachable, None, False, []
    )
    assert answer.detail.endswith("the container is now running")
    [check] = [call.args[0] for call in client.container_service.handle_container.await_args_list]
    assert (check.pod_id, check.container_name, check.miner_address) == ("pod", "container", "127.0.0.1")
    assert BackendCommand.model_validate_json(await kept_answer(client)).responses == [answer.model_dump_json()]


@pytest.mark.asyncio
async def test_an_interrupted_reset_is_not_answered_while_a_step_may_be_active_and_is_checked_again(
    client, monkeypatch
):
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0)
    await cut_off(client, reset().model_dump_json())
    client.container_service.handle_container.side_effect = host_shows(None, None, False)

    await client.check_interrupted_resets()
    await checks_done(client)

    assert client.container_service.handle_container.await_count == 3
    [answer] = client.message_queue
    assert (answer.error_code, answer.container_restarted) == (GpuResetErrorCode.ExecutorUnreachable, False)


@pytest.mark.asyncio
async def test_a_resend_before_the_host_check_answers_replays_nothing_and_after_it_replays_the_stored_answer(client):
    await cut_off(client, reset().model_dump_json())
    confirmed = asyncio.Event()

    async def handle_container(job):
        assert isinstance(job, InterruptedResetCheck), f"a reset ran: {job}"
        await confirmed.wait()
        return ResetRunCheck(container_running=True)

    client.container_service.handle_container.side_effect = handle_container
    await client.check_interrupted_resets()
    await client.miner_driver(reset())  # resent while the host check waits on the host
    assert client.message_queue == []
    confirmed.set()
    await checks_done(client)

    await client.miner_driver(reset())

    first, second = client.message_queue
    assert first == second and first.error_code == GpuResetErrorCode.ExecutorUnreachable
    assert client.container_service.handle_container.await_count == 1


@pytest.mark.asyncio
async def test_an_interrupted_reset_stored_without_its_request_is_checked_with_the_resends(client):
    # written before the cut-off kept the run's request
    old = json.dumps({"state": "finished", "owner": CUT_OFF_OWNER, "responses": [], "kept": True, "started_at": 1.0})
    await client.container_service.redis_service.redis.set(BACKEND_COMMAND_PREFIX + "reset", old)
    client.container_service.handle_container.side_effect = host_shows(False)
    await client.check_interrupted_resets()
    assert client.interrupted_reset_checks == {}

    await client.miner_driver(reset())
    await checks_done(client)

    [answer] = client.message_queue
    assert (answer.error_code, answer.container_restarted) == (GpuResetErrorCode.ExecutorUnreachable, False)


@pytest.mark.asyncio
async def test_a_reset_whose_claim_a_new_leaders_start_cut_off_before_its_run_runs_nothing(client):
    service = client.container_service.redis_service
    claim = service.claim_backend_command

    async def cut_off_after_the_claim(*args):
        held = await claim(*args)
        assert await service.redis.smembers("kept_reset_answers:pod") == {"reset"}
        await service.clear_running_backend_commands(LEAD_KEY, LEAD_TOKEN)
        return held

    service.claim_backend_command = cut_off_after_the_claim
    await client.miner_driver(reset())

    client.container_service.handle_container.assert_not_awaited()
    assert client.message_queue == []


def an_earlier_validators_start_up_clear(redis):
    """A rolled-back validator's start: it deletes every running claim and keeps every finished command."""
    for key, (value, _) in list(redis.values.items()):
        if key.startswith(BACKEND_COMMAND_PREFIX) and json.loads(value)["state"] == "running":
            del redis.values[key]


@pytest.mark.asyncio
@pytest.mark.parametrize("rollback_first", [True, False])
async def test_a_rollback_after_a_takeover_never_runs_the_cut_off_reset_again(client, rollback_first):
    # the takeover marker must survive an older connector's start, which runs before its socket takes the resend
    started, finish = asyncio.Event(), asyncio.Event()
    runs = []

    async def handle_container(job):
        if isinstance(job, InterruptedResetCheck):
            return None  # the host still shows a step of the frozen run active
        runs.append(job)
        started.set()
        await finish.wait()
        return PodGpuResetResult(**POD, request_id="reset", ok=True, container_restarted=True)

    client.container_service.handle_container.side_effect = handle_container
    task = asyncio.create_task(client.miner_driver(reset()))
    await asyncio.wait_for(started.wait(), 1)
    if rollback_first:
        an_earlier_validators_start_up_clear(client.container_service.redis_service.redis)
    await client.container_service.redis_service.clear_running_backend_commands(LEAD_KEY, LEAD_TOKEN)
    an_earlier_validators_start_up_clear(client.container_service.redis_service.redis)  # the rollback's start
    resend = asyncio.create_task(client.miner_driver(reset()))
    await asyncio.sleep(0.01)
    finish.set()
    await asyncio.gather(task, resend)
    stop_checks(client)

    assert len(runs) == 1
    assert client.message_queue == []


@pytest.mark.asyncio
async def test_a_backend_that_sends_no_list_leaves_the_kept_answer(client):
    await client.miner_driver(reset())
    client.container_service.redis_service.redis.now += 10 * 900

    assert await kept_answer(client) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["failed", "reset"])
async def test_interrupted_stopped_pod_replays_recorded_outcome(client, outcome):
    await cut_off(client, reset().model_dump_json())
    service = client.container_service.redis_service
    await service.set("reset_progress:reset", json.dumps(dict(gpus=[dict(index=0, uuid="GPU-1", result=outcome)], restarted=False)))
    client.container_service.handle_container.side_effect = host_shows(False)
    await client.check_interrupted_resets()
    await checks_done(client)
    [answer] = client.message_queue
    assert answer.pod_stopped and answer.stopped_by_reset and not answer.container_restarted
    assert [gpu.uuid for gpu in answer.gpus] == ["GPU-1"]
    assert answer.gpus[0].result == outcome
    await client.miner_driver(GpuResetResultReceipt(**POD, reset_command_id="reset"))
    assert await service.get("reset_progress:reset") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("restarted, running", [(True, True), (True, False), (False, True)])
async def test_an_interrupted_reset_is_answered_as_finished_only_once_its_start_was_saved(client, restarted, running):
    await cut_off(client, reset().model_dump_json())
    service = client.container_service.redis_service
    gpus = [dict(index=0, uuid="GPU-0", result="reset")]
    await service.set("reset_progress:reset", json.dumps(dict(gpus=gpus, restarted=restarted)))
    client.container_service.handle_container.return_value = ResetRunCheck(container_running=running)
    await client.check_interrupted_resets()
    await checks_done(client)
    [answer] = client.message_queue
    finished = restarted and running
    assert answer.ok is finished and (answer.error_code is None) is finished
    # (True, False): the pod stopped after the restart, so the reset did not leave it down
    assert answer.container_restarted and [gpu.result for gpu in answer.gpus] == ["reset"]


@pytest.mark.asyncio
@pytest.mark.parametrize("running", [False, True])
async def test_host_receipt_before_redis_progress_answers_without_inventing_gpu_outcomes(client, running):
    await cut_off(client, reset().model_dump_json())
    client.container_service.handle_container.return_value = ResetRunCheck(
        container_running=running, stopped_by_reset=True
    )
    await client.check_interrupted_resets()
    await checks_done(client)
    [answer] = client.message_queue
    assert answer.pod_stopped and answer.stopped_by_reset
    assert answer.container_restarted is running
    assert not answer.gpus


@pytest.mark.asyncio
async def test_unreachable_reset_times_out_and_replays_unknown_without_rerunning(client, monkeypatch):
    from clients.compute_client import settings

    await cut_off(client, reset().model_dump_json())
    monkeypatch.setattr(settings, "INTERRUPTED_RESET_CHECK_TIMEOUT_SECONDS", 0.05)

    async def unreachable(_check):
        await asyncio.Event().wait()

    client.container_service.handle_container.side_effect = unreachable
    await client.check_interrupted_resets()
    await asyncio.wait_for(checks_done(client), 2)
    await client.miner_driver(reset())
    first, replay = client.message_queue
    assert first == replay and not first.ok and "unknown" in first.detail
    assert first.pod_stopped is None and not first.container_restarted
    assert not first.stopped_by_reset
    client.container_service.handle_container.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("progress", [False, True])
@pytest.mark.parametrize("running", [False, True])
async def test_recovery_rechecks_after_timeout_when_stop_possible(client, monkeypatch, progress, running):
    from clients.compute_client import settings

    await cut_off(client, reset().model_dump_json())
    service = client.container_service.redis_service
    await service.set("reset_stop_pending:reset", "1")
    if progress:
        await service.set("reset_progress:reset", '{"gpus": [], "restarted": false}')
    monkeypatch.setattr(settings, "INTERRUPTED_RESET_CHECK_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0)

    async def check(job):
        assert isinstance(job, InterruptedResetCheck)
        if client.container_service.handle_container.await_count == 1:
            await asyncio.Event().wait()
        assert not client.message_queue
        assert not (await service.get_backend_command("reset")).responses
        return ResetRunCheck(container_running=running, stopped_by_reset=not progress)

    client.container_service.handle_container.side_effect = check
    await client.check_interrupted_resets()
    await asyncio.wait_for(checks_done(client), 2)
    await client.miner_driver(reset())
    answer, replay = client.message_queue
    assert answer == replay and answer.pod_stopped and answer.stopped_by_reset
    assert answer.container_restarted is running
    assert client.container_service.handle_container.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("delete", [True, False])
async def test_retirement_after_takeover_fences_queued_resend(client, delete):
    service = client.container_service.redis_service
    await cut_off(client, reset().model_dump_json())
    await service.redis.sadd("kept_reset_answers:pod", "reset")
    if delete:
        await service.drop_kept_reset_answers_of_pod("pod")
    else:
        await service.keep_only_awaited_reset_answers(frozenset(), LEAD_KEY, LEAD_TOKEN)
    await client.miner_driver(reset())
    await checks_done(client)
    client.container_service.handle_container.assert_not_awaited()
    assert not client.message_queue
    assert await kept_answer(client)
    service.redis.now += RETIRED_RESET_ANSWER_TTL_SECONDS + 1
    assert await kept_answer(client) is None


@pytest.mark.asyncio
async def test_recovery_can_outlast_the_answer_cache(client, monkeypatch):
    await cut_off(client, reset().model_dump_json())
    await client.container_service.redis_service.set("reset_stop_pending:reset", "1")
    monkeypatch.setattr("clients.compute_client.settings.BACKEND_COMMAND_ANSWER_TTL_SECONDS", 0.01)

    async def reachable(_check):
        await asyncio.sleep(0.03)
        return ResetRunCheck(container_running=False, stopped_by_reset=True)

    client.container_service.handle_container.side_effect = reachable
    await client.check_interrupted_resets()
    await asyncio.wait_for(checks_done(client), 1)
    [answer] = client.message_queue
    assert answer.stopped_by_reset and not answer.container_restarted


@pytest.mark.asyncio
@pytest.mark.parametrize("pod_stopped", [None, True])
async def test_unconfirmed_stop_uses_fresh_checks_before_publishing(client, monkeypatch, pod_stopped):
    service = client.container_service.redis_service
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0)
    calls = []

    async def handle(job):
        calls.append(job)
        if len(calls) == 1:
            await service.set("reset_stop_pending:reset", "1")
            return PodGpuResetResult(**POD, request_id="reset", ok=False, pod_stopped=pod_stopped)
        assert isinstance(job, InterruptedResetCheck)
        assert not client.message_queue
        assert not (await service.get_backend_command("reset")).responses
        if len(calls) == 2:
            return None
        return ResetRunCheck(container_running=False, stopped_by_reset=True)

    client.container_service.handle_container.side_effect = handle
    await client.miner_driver(reset())
    await asyncio.wait_for(checks_done(client), 2)
    [answer] = client.message_queue
    assert answer.stopped_by_reset and answer.pod_stopped and not answer.container_restarted
    await client.miner_driver(reset())
    assert client.message_queue == [answer, answer]
    assert len(calls) == 3


@pytest.mark.asyncio
async def test_confirmed_restart_publishes_failure_without_another_check(client):
    service = client.container_service.redis_service
    await service.set("reset_stop_pending:reset", "1")
    answer = PodGpuResetResult(**POD, request_id="reset", ok=False, pod_stopped=None, container_restarted=True)
    client.container_service.handle_container.return_value = answer
    try:
        await client.miner_driver(reset())
        await client.miner_driver(reset())
        assert client.message_queue == [answer, answer]
        assert not client.interrupted_reset_checks
        client.container_service.handle_container.assert_awaited_once()
    finally:
        stop_checks(client)


@pytest.mark.asyncio
@pytest.mark.parametrize("late_progress", [False, True])
async def test_missing_mount_never_proves_a_restart(client, monkeypatch, late_progress):
    await cut_off(client, reset().model_dump_json())
    service = client.container_service.redis_service
    await service.set("reset_stop_pending:reset", "1")
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0)

    async def check(job):
        if client.container_service.handle_container.await_count == 1:
            if late_progress:
                await service.set("reset_progress:reset", '{"gpus": [], "restarted": false}')
            return ResetRunCheck(container_running=True, mount_missing=True)
        return ResetRunCheck(container_running=False, stopped_by_reset=True)

    client.container_service.handle_container.side_effect = check
    await client.check_interrupted_resets()
    await asyncio.wait_for(checks_done(client), 2)
    [answer] = client.message_queue
    assert not answer.ok and not answer.container_restarted
    assert answer.stopped_by_reset is late_progress
    assert client.container_service.handle_container.await_count == 1 + int(late_progress)


@pytest.mark.asyncio
async def test_preparation_refusal_keeps_its_error_despite_pending_marker(client):
    await client.container_service.redis_service.set("reset_stop_pending:reset", "1")
    answer = PodGpuResetResult(
        **POD, request_id="reset", ok=False, pod_stopped=False, error_code=GpuResetErrorCode.ResetNotSupported
    )
    client.container_service.handle_container.return_value = answer
    await client.miner_driver(reset())
    assert client.message_queue == [answer]
    assert not client.interrupted_reset_checks


@pytest.mark.asyncio
@pytest.mark.parametrize("already_lost", [True, False])
async def test_recovery_cannot_answer_under_another_leader(client, already_lost):
    service = client.container_service.redis_service
    await cut_off(client, reset().model_dump_json())
    if already_lost:
        await service.redis.set(LEAD_KEY, "next")

    async def handoff(check):
        await service.redis.set(LEAD_KEY, "next")
        return ResetRunCheck(container_running=False)

    client.container_service.handle_container.side_effect = handoff
    await client._answer_interrupted_reset("reset", reset())
    assert client.container_service.handle_container.await_count == int(not already_lost)
    assert not client.message_queue
    assert not (await service.get_backend_command("reset")).responses


@pytest.mark.asyncio
async def test_recovery_answers_after_a_lapsed_lead_is_retaken(client, monkeypatch):
    service = client.container_service.redis_service
    await cut_off(client, reset().model_dump_json())
    sleep = asyncio.sleep

    async def lapses(check):
        await service.redis.delete(LEAD_KEY)
        return ResetRunCheck(container_running=False)

    async def retaken(_delay):
        await service.redis.set(LEAD_KEY, LEAD_TOKEN)
        await sleep(0)

    client.container_service.handle_container.side_effect = lapses
    monkeypatch.setattr("clients.compute_client.asyncio.sleep", retaken)
    await asyncio.wait_for(client._answer_interrupted_reset("reset", reset()), 30)  # hang guard only
    client.container_service.handle_container.assert_awaited_once()
    assert len(client.message_queue) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("still_leads", [True, False])
async def test_delayed_publication_check_rechecks_without_repeating_recovery(client, still_leads):
    await cut_off(client, reset().model_dump_json())
    service = client.container_service.redis_service
    client.container_service.handle_container.return_value = ResetRunCheck(container_running=False, stopped_by_reset=True)
    service.holds_backend_command = AsyncMock(side_effect=[float("inf"), 0, float("inf") if still_leads else None])
    await client._answer_interrupted_reset("reset", reset())
    client.container_service.handle_container.assert_awaited_once()
    assert service.holds_backend_command.await_count == 3
    assert len(client.message_queue) == int(still_leads)
    if still_leads:
        assert client.message_queue[0].stopped_by_reset and client.message_queue.appended.is_set()
