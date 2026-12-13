import asyncio
import json
from fnmatch import fnmatch
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from clients.compute_client import ComputeClient, OutgoingMessages
from core.config import settings
from payload_models.payloads import (
    AddSshPublicKeyRequest,
    ContainerCreateRequest,
    ContainerDeleteRequest,
    ContainerCreated,
    ContainerDeleted,
    FailedContainerErrorCodes,
    FailedContainerErrorTypes,
    FailedContainerRequest,
    RemoveSshPublicKeysRequest,
    SshPubKeyAdded,
    SshPubKeyRemoved,
)
from services.redis_service import (
    BACKEND_COMMAND_PREFIX,
    CLAIM_BACKEND_COMMAND,
    HOLDS_BACKEND_COMMAND,
    TAKE_RESET_FENCE_EPOCH,
    ConnectorLeadLost,
    RedisService,
)

LEAD_KEY, LEAD_TOKEN = "lock:connector-lead", "this-connector"


class FakeRedis:
    def __init__(self):
        self.now = 0
        self.values = {}

    async def get(self, key):
        value, expires = self.values.get(key, (None, 0))
        return value if expires > self.now else None

    async def set(self, key, value, *, nx=False, ex=None):
        if nx and await self.get(key) is not None:
            return False
        self.values[key] = (value, float("inf") if ex is None else self.now + ex)
        return True

    async def delete(self, key):
        self.values.pop(key, None)

    async def eval(self, script, numkeys, *args):
        """The claim, under the lead; else the compare-and-write, with 2 keys only while the lead key (KEYS[2]) holds
        ARGV[3], no expiry."""
        if script == CLAIM_BACKEND_COMMAND:
            key, lead_key, claim, lead_token = args
            if await self.get(lead_key) != lead_token:
                return -1
            held = await self.get(key)
            if held is None:
                await self.set(key, claim)
                return 0
            return held
        if script == TAKE_RESET_FENCE_EPOCH:
            key, lead_key, fence_key, claim, lead_token = args
            if await self.get(lead_key) != lead_token or (claim and await self.get(key) != claim):
                return 0
            epoch = int(await self.get(fence_key) or 0) + 1
            await self.set(fence_key, epoch)
            return epoch
        if numkeys == 2 and len(args) == 4:  # the check right before a run: lead and claim both still held
            key, lead_key, claim, lead_token = args
            return int(await self.get(lead_key) == lead_token and await self.get(key) == claim)
        if numkeys == 2:
            key, lead_key, claim, value, lead_token = args
            ttl = 0
            if await self.get(lead_key) != lead_token:
                return -1
        else:
            key, claim, value, ttl = args
        if await self.get(key) == claim:
            if value:
                await self.set(key, value, ex=ttl)
                return "OK"
            await self.delete(key)
            return 1
        if value and await self.get(key) == value:
            return 1

    async def hset(self, key, field, value):
        self.values.setdefault(key, ({}, float("inf")))[0][field] = value

    async def hgetall(self, key):
        return dict(self.values.get(key, ({}, 0))[0])

    async def hdel(self, key, *fields):
        for field in fields:
            self.values.get(key, ({}, 0))[0].pop(field, None)

    async def scan_iter(self, *, match, count):
        for key in list(self.values):
            if fnmatch(key, match):
                yield key


@pytest.fixture
def client():
    service = RedisService.__new__(RedisService)
    service.redis = FakeRedis()
    service.redis.values[LEAD_KEY] = (LEAD_TOKEN, float("inf"))  # this connector leads
    service.lock = asyncio.Lock()
    client = ComputeClient.__new__(ComputeClient)
    client.message_queue = OutgoingMessages()
    client.lock = asyncio.Lock()
    client.logging_extra = {}
    client.miner_service = MagicMock(redis_service=service)
    client._lead_lock = MagicMock(local=MagicMock(token=LEAD_TOKEN))
    client._write_backend_create_record = AsyncMock(return_value=True)
    client.deleted_pod_ids = set()
    client.unrecorded_create_acceptances = {}
    client.resume_by_pod_id = {}
    client.get_miner_axon_info = AsyncMock(return_value=MagicMock(ip="127.0.0.1", port=8000))
    client.miner_service.handle_container = AsyncMock(
        return_value=ContainerCreated(
            miner_hotkey="miner",
            executor_id="executor",
            pod_id="pod",
            container_name="container",
            volume_name="volume",
            port_maps=[],
        )
    )
    return client


def request(command_id="command"):
    return ContainerCreateRequest(
        command_id=command_id,
        miner_hotkey="miner",
        executor_id="executor",
        pod_id="pod",
        docker_image="image",
        gpu_uuids=[],
    )


@pytest.mark.asyncio
async def test_create_duplicates_during_and_after_long_job(client, caplog):
    started, finish = asyncio.Event(), asyncio.Event()
    response = client.miner_service.handle_container.return_value

    async def handle_container(job):
        started.set()
        await finish.wait()
        return response

    client.miner_service.handle_container.side_effect = handle_container
    redis = client.miner_service.redis_service.redis
    task = asyncio.create_task(client.miner_driver(request()))
    try:
        await asyncio.wait_for(started.wait(), 1)
        with caplog.at_level("INFO", logger="clients.compute_client"):
            await client.miner_driver(request())
        assert "Ignoring running backend command duplicate" in caplog.text
        assert client.message_queue == []
        redis.now += 10 * 3600  # a job running for hours still holds its claim
        await client.miner_driver(request())
        assert client.message_queue == []
    finally:
        finish.set()
        await task
    await client.miner_driver(request())
    assert client.miner_service.handle_container.await_count == 1
    assert client.message_queue == [response, response]
    assert redis.values[BACKEND_COMMAND_PREFIX + "command"][1] == redis.now + 900
    redis.now += 901
    await client.miner_driver(request())
    assert client.miner_service.handle_container.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("ids", [("one", "two"), ("", "")])
async def test_same_pod_with_independent_commands(client, ids):
    if not ids[0]:
        client.miner_service.redis_service = MagicMock()
    for command_id in ids:
        await client.miner_driver(request(command_id))
    assert client.miner_service.handle_container.await_count == 2
    if not ids[0]:
        # no command id, no dedup claim (the created-report keep is DAH-5380's, not dedup's)
        assert not [c for c in client.miner_service.redis_service.mock_calls if "backend_command" in c[0]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error,answers",
    [(None, 0), (None, 2), (RuntimeError, 0), (RuntimeError, 2), (asyncio.CancelledError, 0)],
)
async def test_finished_replies_and_failure_without_answer_retry(client, error, answers):
    response = client.miner_service.handle_container.return_value

    async def drive(job):
        for _ in range(answers):
            client.message_queue.append(response)
        if error:
            raise error("job failed")

    client._drive_miner_job = AsyncMock(side_effect=drive)
    for _ in range(2):
        try:
            await client.miner_driver(request())
        except (RuntimeError, asyncio.CancelledError):
            assert error
    assert client._drive_miner_job.await_count == (2 if error and not answers else 1)
    assert client.message_queue == [response] * (answers * 2)


@pytest.mark.asyncio
async def test_restart_clears_only_running_claims_and_retry_answers(client):
    service = client.miner_service.redis_service
    await service.claim_backend_command("interrupted", json.dumps({"state": "running"}), LEAD_KEY, LEAD_TOKEN)
    await service.redis.set("unrelated", "keep", ex=900)
    await client.miner_driver(request("finished"))
    await service.clear_running_backend_commands(LEAD_KEY, LEAD_TOKEN)
    assert await service.redis.get(BACKEND_COMMAND_PREFIX + "interrupted") is None
    assert await service.redis.get("unrelated") == "keep"
    await client.miner_driver(request("finished"))
    await client.miner_driver(request("interrupted"))
    assert client.miner_service.handle_container.await_count == 2
    assert len(client.message_queue) == 3


@pytest.mark.asyncio
async def test_a_start_clear_that_lost_the_lead_leaves_the_new_leaders_running_claims(client):
    service = client.miner_service.redis_service
    await service.claim_backend_command("taken-by-new-leader", json.dumps({"state": "running"}), LEAD_KEY, LEAD_TOKEN)
    await service.redis.set(LEAD_KEY, "new-leader")  # the lead passed on while this start stalled
    with pytest.raises(ConnectorLeadLost):
        await service.clear_running_backend_commands(LEAD_KEY, LEAD_TOKEN)
    assert json.loads(await service.redis.get(BACKEND_COMMAND_PREFIX + "taken-by-new-leader"))["state"] == "running"


@pytest.mark.asyncio
async def test_a_start_clear_refused_by_an_expired_lead_is_retried_under_the_lead_taken_again(client, monkeypatch):
    service = client.miner_service.redis_service
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0)
    await service.claim_backend_command("interrupted", json.dumps({"state": "running"}), LEAD_KEY, LEAD_TOKEN)
    await service.redis.delete(LEAD_KEY)  # the lead expired in a stall; nobody else took it
    lead = {"token": LEAD_TOKEN, "refused": 0}

    async def clear():
        try:
            await service.clear_running_backend_commands(LEAD_KEY, lead["token"])
        except ConnectorLeadLost:
            lead["refused"] += 1
            lead["token"] = "re-taken"  # the lead keeper takes the free lead again under a new token
            client._lead_lock.local.token = lead["token"]
            await service.redis.set(LEAD_KEY, lead["token"])
            raise

    await client._until_stored("clear", clear)
    await client.miner_driver(request("interrupted"))
    assert lead["refused"] == 1
    assert client.miner_service.handle_container.await_count == 1


@pytest.mark.asyncio
async def test_a_failed_write_ending_a_command_is_retried_so_its_resend_replays_and_never_hangs(client, monkeypatch):
    service = client.miner_service.redis_service
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0)
    original = service.update_backend_command
    failures = [ConnectionError("redis down")] * 2

    async def update(*args):
        if failures:
            raise failures.pop()
        await original(*args)

    monkeypatch.setattr(service, "update_backend_command", update)
    await client.miner_driver(request())
    assert json.loads(await service.redis.get(BACKEND_COMMAND_PREFIX + "command"))["state"] == "finished"
    await client.miner_driver(request())
    assert client.miner_service.handle_container.await_count == 1
    assert len(client.message_queue) == 2


@pytest.mark.asyncio
async def test_a_connector_that_lost_the_lead_to_another_claims_and_runs_nothing(client, monkeypatch):
    # the lead keeper exits this process once it sees the other leader; until then the command only waits
    service = client.miner_service.redis_service
    await service.redis.set(LEAD_KEY, "new-leader")  # the new leader's start sweep has run
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0.001)
    monkeypatch.setattr("clients.compute_client.os._exit", MagicMock(side_effect=RuntimeError("exited")))

    driver = asyncio.create_task(client.miner_driver(request()))
    await asyncio.sleep(0.05)

    assert not driver.done()
    driver.cancel()
    assert await service.redis.get(BACKEND_COMMAND_PREFIX + "command") is None
    client.miner_service.handle_container.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_redis_error_after_the_lead_was_refused_never_runs_the_command(client, monkeypatch):
    # a claim is retried, never skipped: a connector refused the lead may already be superseded
    service = client.miner_service.redis_service
    await service.redis.set(LEAD_KEY, "new-leader")
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0.001)
    monkeypatch.setattr("clients.compute_client.os._exit", MagicMock(side_effect=RuntimeError("exited")))
    claim, calls = service.claim_backend_command, []

    async def redis_fails_after_the_refusal(*args):
        calls.append(args)
        if len(calls) == 2:
            raise ConnectionError("redis down")
        return await claim(*args)

    service.claim_backend_command = redis_fails_after_the_refusal
    driver = asyncio.create_task(client.miner_driver(request()))
    await asyncio.sleep(0.05)

    assert len(calls) > 2 and not driver.done()
    driver.cancel()
    client.miner_service.handle_container.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_command_arriving_after_the_lead_expired_runs_under_the_lead_taken_again(client, monkeypatch):
    # an expired lead nobody else took must not end the only connector: the keeper re-takes it under a new token
    service = client.miner_service.redis_service
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0)
    monkeypatch.setattr("clients.compute_client.os._exit", MagicMock(side_effect=RuntimeError("exited")))
    await service.redis.delete(LEAD_KEY)  # expired in a stall
    claim, refused = service.claim_backend_command, []

    async def keeper_retakes_after_a_refusal(*args):
        try:
            return await claim(*args)
        except ConnectorLeadLost:
            refused.append(args[-1])
            client._lead_lock.local.token = "re-taken"  # the keeper's acquire stores its new token on the lock
            await service.redis.set(LEAD_KEY, "re-taken")
            raise

    service.claim_backend_command = keeper_retakes_after_a_refusal
    await client.miner_driver(request())

    assert refused == [LEAD_TOKEN]
    client.miner_service.handle_container.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_failed_start_sweep_is_retried_before_any_command_is_taken(client, monkeypatch):
    service = client.miner_service.redis_service
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0)
    await service.claim_backend_command("interrupted", json.dumps({"state": "running"}), LEAD_KEY, LEAD_TOKEN)
    original = service.clear_running_backend_commands
    failures = [ConnectionError("redis down")]

    async def clear():
        if failures:
            raise failures.pop()
        await original(LEAD_KEY, LEAD_TOKEN)

    monkeypatch.setattr(service, "clear_running_backend_commands", clear)
    await client._until_stored("clear", service.clear_running_backend_commands)
    await client.miner_driver(request("interrupted"))
    assert client.miner_service.handle_container.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["invalid_reply", "retried_claim"])
async def test_an_unreadable_stored_reply_or_a_repeated_claim_runs_the_command_once(client, monkeypatch, operation):
    service = client.miner_service.redis_service
    if operation == "invalid_reply":
        await service.redis.set(
            BACKEND_COMMAND_PREFIX + "command",
            json.dumps({"state": "finished", "responses": ["{}"]}),
            ex=900,
        )
    else:
        original_eval = service.redis.eval

        async def retried_claim(script, *args):
            if script == CLAIM_BACKEND_COMMAND:
                await original_eval(script, *args)  # stored, then its reply lost: the client sends it again
            return await original_eval(script, *args)

        monkeypatch.setattr(service.redis, "eval", retried_claim)
    await client.miner_driver(request())
    assert client.miner_service.handle_container.await_count == 1
    assert len(client.message_queue) == 1


@pytest.mark.asyncio
async def test_a_lost_claim_reply_runs_the_command_once_and_its_resend_replays_the_answer(client, monkeypatch):
    service = client.miner_service.redis_service
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0)
    claim, lost = service.claim_backend_command, [ConnectionError("reply lost")]

    async def claim_whose_first_reply_is_lost(*args):
        held = await claim(*args)
        if lost:
            raise lost.pop()
        return held

    service.claim_backend_command = claim_whose_first_reply_is_lost
    await client.miner_driver(request())
    await client.miner_driver(request())  # the backend's resend

    assert client.miner_service.handle_container.await_count == 1
    response = client.miner_service.handle_container.return_value
    assert client.message_queue == [response, response]


@pytest.mark.asyncio
async def test_a_connector_whose_lead_was_taken_after_its_claim_runs_nothing(client):
    service = client.miner_service.redis_service
    claim = service.claim_backend_command

    async def lead_taken_after_the_claim(*args):
        held = await claim(*args)
        await service.redis.set(LEAD_KEY, "new-leader")
        return held

    service.claim_backend_command = lead_taken_after_the_claim
    await client.miner_driver(request())

    client.miner_service.handle_container.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_command_not_run_after_its_lead_was_taken_leaves_no_running_claim_behind(client):
    # the new leader's resend must find nothing holding the command, or it is ignored as running for good
    service = client.miner_service.redis_service
    claim = service.claim_backend_command

    async def lead_taken_after_the_claim(*args):
        held = await claim(*args)
        await service.redis.set(LEAD_KEY, "new-leader")
        return held

    service.claim_backend_command = lead_taken_after_the_claim
    await client.miner_driver(request())

    assert await service.redis.get(BACKEND_COMMAND_PREFIX + "command") is None


def first_ownership_reply_stale(service, then_held: bool):
    """The first ownership reply arrives after the lead it read could lapse (1 ms left); later ones are fresh: the lead
    renewed, or (then_held False) the command no longer this run's."""
    original_eval, replies = service.redis.eval, []

    async def eval(script, *args):
        reply = await original_eval(script, *args)
        if script != HOLDS_BACKEND_COMMAND:
            return reply
        replies.append(script)
        if len(replies) == 1:
            await asyncio.sleep(0.02)
            return 1
        return 60_000 if then_held else 0

    service.redis.eval = eval
    return replies


@pytest.mark.asyncio
async def test_a_stale_ownership_reply_is_asked_again_and_runs_once_a_fresh_one_holds(client):
    replies = first_ownership_reply_stale(client.miner_service.redis_service, then_held=True)

    await client.miner_driver(request())

    assert len(replies) == 2
    client.miner_service.handle_container.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_stale_ownership_reply_is_asked_again_and_releases_the_claim_once_a_fresh_one_does_not_hold(client):
    service = client.miner_service.redis_service
    replies = first_ownership_reply_stale(service, then_held=False)

    await client.miner_driver(request())

    assert len(replies) == 2
    client.miner_service.handle_container.assert_not_awaited()
    assert await service.redis.get(BACKEND_COMMAND_PREFIX + "command") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        SshPubKeyAdded(miner_hotkey="miner", executor_id="executor", pod_id="pod", user_public_keys=["k"]),
        FailedContainerRequest(
            miner_hotkey="miner",
            executor_id="executor",
            pod_id="pod",
            error_type=FailedContainerErrorTypes.AddSSkeyFailed,
            msg="failed",
        ),
    ],
)
async def test_ssh_key_add_answer_echoes_the_request_command_id(client, answer):
    client.miner_service.handle_container.return_value = answer
    add = AddSshPublicKeyRequest(
        command_id="restore:1",
        miner_hotkey="miner",
        executor_id="executor",
        pod_id="pod",
        container_name="container",
        user_public_keys=["k"],
    )

    await client.miner_driver(add)

    assert [json.loads(m.model_dump_json())["command_id"] for m in client.message_queue] == ["restore:1"]


@pytest.mark.asyncio
async def test_a_delete_failure_names_the_send_it_answers(client):
    """DAH-7216: the backend refuses to cancel a delete while a send is unanswered; it matches a failure to its send by
    this id, so a duplicated or late failure of an earlier send cannot answer a later one."""
    client.miner_service.handle_container.return_value = FailedContainerRequest(
        miner_hotkey="miner",
        executor_id="executor",
        pod_id="pod",
        error_type=FailedContainerErrorTypes.ContainerDeletionFailed,
        msg="Error: Executor unreachable",
    )
    delete = ContainerDeleteRequest(
        command_id="delete:2", miner_hotkey="miner", executor_id="executor", pod_id="pod", container_name="container"
    )

    await client.miner_driver(delete)

    assert [json.loads(m.model_dump_json())["command_id"] for m in client.message_queue] == ["delete:2"]


@pytest.mark.asyncio
async def test_a_delete_failure_cached_before_the_echo_is_replayed_with_its_send(client):
    """DAH-7216 (review 6074450903): a validator before the echo cached delete A's failure without an id; after the
    upgrade a retry of A replayed it id-less, and the backend counted it as the answer to a later send B."""
    service = client.miner_service.redis_service
    cached = FailedContainerRequest(
        miner_hotkey="miner",
        executor_id="executor",
        pod_id="pod",
        error_type=FailedContainerErrorTypes.ContainerDeletionFailed,
        msg="Error: Executor unreachable",
    ).model_dump_json(exclude={"command_id"})
    await service.redis.set(
        BACKEND_COMMAND_PREFIX + "delete:A", json.dumps({"state": "finished", "responses": [cached]}), ex=900
    )
    retry = ContainerDeleteRequest(
        command_id="delete:A", miner_hotkey="miner", executor_id="executor", pod_id="pod", container_name="container"
    )

    await client.miner_driver(retry)

    client.miner_service.handle_container.assert_not_awaited()
    assert [json.loads(m.model_dump_json())["command_id"] for m in client.message_queue] == ["delete:A"]


@pytest.mark.asyncio
async def test_a_delete_success_names_the_send_it_answers(client):
    """DAH-7723: the backend confirms a delete only on the answer to its send, so a repeated or late success of an
    earlier send cannot confirm a later one."""
    client.miner_service.handle_container.return_value = ContainerDeleted(
        miner_hotkey="miner", executor_id="executor", pod_id="pod"
    )
    delete = ContainerDeleteRequest(
        command_id="delete:3", miner_hotkey="miner", executor_id="executor", pod_id="pod", container_name="container"
    )

    await client.miner_driver(delete)

    assert [json.loads(m.model_dump_json())["command_id"] for m in client.message_queue] == ["delete:3"]


@pytest.mark.asyncio
async def test_a_delete_success_cached_before_the_echo_is_replayed_with_its_send(client):
    """DAH-7723: a success cached by a validator before the echo has no id; a retry of the same send replays it with
    that send's id."""
    service = client.miner_service.redis_service
    cached = ContainerDeleted(miner_hotkey="miner", executor_id="executor", pod_id="pod").model_dump_json(
        exclude={"command_id"}
    )
    await service.redis.set(
        BACKEND_COMMAND_PREFIX + "delete:B", json.dumps({"state": "finished", "responses": [cached]}), ex=900
    )
    retry = ContainerDeleteRequest(
        command_id="delete:B", miner_hotkey="miner", executor_id="executor", pod_id="pod", container_name="container"
    )

    await client.miner_driver(retry)

    client.miner_service.handle_container.assert_not_awaited()
    assert [json.loads(m.model_dump_json())["command_id"] for m in client.message_queue] == ["delete:B"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        SshPubKeyRemoved(miner_hotkey="miner", executor_id="executor", pod_id="pod", user_public_keys=["k"]),
        FailedContainerRequest(
            miner_hotkey="miner",
            executor_id="executor",
            pod_id="pod",
            error_type=FailedContainerErrorTypes.AddSSkeyFailed,
            msg="failed",
        ),
    ],
)
async def test_ssh_key_remove_answer_echoes_the_request_command_id(client, answer):
    client.miner_service.handle_container.return_value = answer
    remove = RemoveSshPublicKeysRequest(
        command_id="remove:1",
        miner_hotkey="miner",
        executor_id="executor",
        pod_id="pod",
        container_name="container",
        user_public_keys=["k"],
    )

    await client.miner_driver(remove)

    assert [json.loads(m.model_dump_json())["command_id"] for m in client.message_queue] == ["remove:1"]


@pytest.mark.asyncio
async def test_a_create_failure_echoes_the_create_command_id(client):
    """DAH-5592: the backend fences a creation failure on the create it answers (a late failure of a reboot the
    backend already gave up on must not fail or exempt the reboot that replaced it)."""
    client.miner_service.handle_container.return_value = FailedContainerRequest(
        miner_hotkey="miner",
        executor_id="executor",
        pod_id="pod",
        error_type=FailedContainerErrorTypes.ContainerCreationFailed,
        msg="failed",
    )

    await client.miner_driver(request("create-a"))

    assert [json.loads(m.model_dump_json())["command_id"] for m in client.message_queue] == ["create-a"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "kept"),
    [(FailedContainerErrorCodes.ExecutorUnreachable, True), (FailedContainerErrorCodes.InvalidExecutorId, True),
     # DAH-6737 F-31: a pod our own step left down is not billed either; a lost reply would leave it billed
     (FailedContainerErrorCodes.PodDownNotHostFault, True),
     (FailedContainerErrorCodes.UnknownError, False)],
)
@pytest.mark.parametrize("reconnect_during_cleanup", [False, True])
async def test_a_host_fault_create_failure_is_sent_again_on_each_new_socket_for_two_hours(
    client, monkeypatch, code, kept, reconnect_during_cleanup
):
    """DAH-5592 review 5765544241: the backend may lose this failure (its database and broker down, then a restart),
    and only it stops the renter's billing; the validator sends it again on every new socket until it is too old."""
    import services.redis_service as redis_module

    client.miner_service.handle_container.return_value = FailedContainerRequest(
        miner_hotkey="miner",
        executor_id="executor",
        pod_id="pod",
        error_type=FailedContainerErrorTypes.ContainerCreationFailed,
        error_code=code,
        msg="Error: Executor unreachable",
    )
    clock = [1000.0]
    monkeypatch.setattr(redis_module.time, "time", lambda: clock[0])
    if reconnect_during_cleanup:  # review 5766355530: a socket that replaces this one before the command finishes

        async def reconnect_before_finish(_pod_id, _create_id):
            client.message_queue.clear()  # the first socket took the frame
            await client._resend_host_fault_failures()
            assert len(client.message_queue) == int(kept)

        # the create's cleanup step: it retires the in-flight create record after the failure was kept
        client._retire_backend_create_record = AsyncMock(side_effect=reconnect_before_finish)
    await client.miner_driver(request("reboot-a"))
    if reconnect_during_cleanup:
        client._retire_backend_create_record.assert_awaited_once()
    client.message_queue.clear()

    await client._resend_host_fault_failures()  # the next socket authenticated

    sent = [json.loads(m.model_dump_json()) for m in client.message_queue]
    assert [(m["command_id"], m["error_code"]) for m in sent] == ([("reboot-a", code.value)] if kept else [])
    client.message_queue.clear()
    clock[0] += settings.HOST_FAULT_FAILURE_RESEND_SECONDS + 1
    await client._resend_host_fault_failures()
    assert client.message_queue == []
    assert await client.miner_service.redis_service.hgetall(redis_module.HOST_FAULT_FAILURES_KEY) == {}


@pytest.mark.asyncio
async def test_a_failed_read_of_the_kept_failures_raises_so_the_next_socket_reads_them_again(client):
    """DAH-5592 review (29b7155): a Redis read error must not end the resend for this socket's lifetime; it raises,
    run_forever reconnects, and the failure goes out once Redis is back."""
    import services.redis_service as redis_module

    client.miner_service.handle_container.return_value = FailedContainerRequest(
        miner_hotkey="miner",
        executor_id="executor",
        pod_id="pod",
        error_type=FailedContainerErrorTypes.ContainerCreationFailed,
        error_code=FailedContainerErrorCodes.ExecutorUnreachable,
        msg="Error: Executor unreachable",
    )
    await client.miner_driver(request("reboot-a"))
    client.message_queue.clear()
    redis = client.miner_service.redis_service
    real_hgetall = redis.hgetall

    async def down(key):
        raise ConnectionError("redis down")

    redis.hgetall = down
    with pytest.raises(ConnectionError):
        await client._resend_host_fault_failures()
    assert client.message_queue == []

    redis.hgetall = real_hgetall  # Redis back; the reconnect authenticates a new socket
    await client._resend_host_fault_failures()
    assert [json.loads(m.model_dump_json())["command_id"] for m in client.message_queue] == ["reboot-a"]
    assert await redis.hgetall(redis_module.HOST_FAULT_FAILURES_KEY)  # still kept for later sockets


class _BackendSocket:
    """One backend process: it accepts the auth, takes every frame sent to it, then closes."""

    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send(self, raw: str) -> None:
        self.sent.append(raw)

    async def recv(self) -> str:
        return json.dumps({"status": "success"})

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        raise StopAsyncIteration


async def _deliver(client, socket) -> list[dict]:
    """What handle_send_messages does while `socket` is open: send everything queued on it."""
    client.ws = socket
    while len(client.message_queue):
        await client.send_model(client.message_queue.pop(0))
    return [json.loads(raw) for raw in socket.sent if raw.startswith("{")]


@pytest.mark.asyncio
async def test_a_reboot_failure_the_backend_lost_in_a_restart_is_sent_again_on_the_new_socket(client):
    """DAH-5592 (lium-platform#2460 review): with its database and broker down the backend keeps the billing-stop for a
    failed reboot only in memory, and a restart loses it. The validator sent the failure on the old socket; the
    restarted backend's first socket gets it again, with the same command_id, so the backend records it then."""
    client.keypair = None
    client.resumed_creates_report = None
    client.miner_service.handle_container.return_value = FailedContainerRequest(
        miner_hotkey="miner",
        executor_id="executor",
        pod_id="pod",
        error_type=FailedContainerErrorTypes.ContainerCreationFailed,
        error_code=FailedContainerErrorCodes.ExecutorUnreachable,
        msg="Error: Executor unreachable",
    )
    before, after = _BackendSocket(), _BackendSocket()  # the backend process before and after its restart
    auth = MagicMock(model_dump_json=lambda: "auth")

    with patch("clients.compute_client.AuthenticateRequest.from_keypair", return_value=auth):
        await client.handle_connection(before)
        await client.miner_driver(request("reboot-a"))
        first = await _deliver(client, before)  # the backend took it but kept it only in memory, then restarted
        await client.handle_connection(after)
        again = await _deliver(client, after)

    def failures(frames):
        return [(m["command_id"], m["error_code"]) for m in frames if m.get("error_code")]

    code = FailedContainerErrorCodes.ExecutorUnreachable.value
    assert failures(first) == [("reboot-a", code)]
    assert failures(again) == [("reboot-a", code)]
