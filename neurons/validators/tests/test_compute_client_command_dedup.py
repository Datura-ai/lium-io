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
from protocol.vc_protocol.validator_requests import CreateDriverHeartbeat
from services.container_service import ContainerService
from services.redis_service import BACKEND_COMMAND_PREFIX, RedisService


class FakeRedis:
    def __init__(self):
        self.now = 0
        self.values = {}
        self.refreshed = asyncio.Event()
        self.updates = 0
        self.fail_refresh = False

    async def get(self, key):
        value, expires = self.values.get(key, (None, 0))
        return value if expires > self.now else None

    async def set(self, key, value, *, nx=False, ex):
        if nx and await self.get(key) is not None:
            return False
        self.values[key] = (value, self.now + ex)
        return True

    async def delete(self, key):
        self.values.pop(key, None)

    async def eval(self, script, numkeys, key, claim, value, ttl):
        self.updates += 1
        if value == claim and self.fail_refresh:
            self.fail_refresh = False
            raise ConnectionError("heartbeat unavailable")
        if await self.get(key) == claim:
            if value:
                await self.set(key, value, ex=ttl)
            else:
                await self.delete(key)
            if value == claim:
                self.refreshed.set()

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
def client(monkeypatch):
    # a 1 s tick: a create's heartbeat never lands in the queue of a test that does not wait for it
    monkeypatch.setattr(settings, "BACKEND_COMMAND_CLAIM_TTL_SECONDS", 3)
    service = RedisService.__new__(RedisService)
    service.redis = FakeRedis()
    service.lock = asyncio.Lock()
    client = ComputeClient.__new__(ComputeClient)
    client.message_queue = OutgoingMessages()
    client.lock = asyncio.Lock()
    client.logging_extra = {}
    client.accepted_command_ids = {}
    client.container_service = MagicMock(redis_service=service)
    client._write_backend_create_record = AsyncMock(return_value=True)
    client.deleted_pod_ids = set()
    client.unrecorded_create_acceptances = {}
    client.resume_by_pod_id = {}
    client.get_miner_axon_info = AsyncMock(return_value=MagicMock(ip="127.0.0.1", port=8000))
    client.container_service.handle_container = AsyncMock(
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


def _replies(client) -> list:
    return [m for m in client.message_queue if not isinstance(m, CreateDriverHeartbeat)]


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
@pytest.mark.parametrize("heartbeat_error", [False, True])
async def test_create_duplicates_during_and_after_long_job(client, caplog, monkeypatch, heartbeat_error):
    monkeypatch.setattr(settings, "BACKEND_COMMAND_HEARTBEAT_SECONDS", 0.001)
    client.container_service.redis_service.redis.fail_refresh = heartbeat_error
    started, finish = asyncio.Event(), asyncio.Event()
    response = client.container_service.handle_container.return_value

    async def handle_container(job):
        started.set()
        await finish.wait()
        return response

    client.container_service.handle_container.side_effect = handle_container
    redis = client.container_service.redis_service.redis
    task = asyncio.create_task(client.miner_driver(request()))
    try:
        await asyncio.wait_for(started.wait(), 1)
        with caplog.at_level("INFO", logger="clients.compute_client"):
            await client.miner_driver(request())
        assert "Ignoring running backend command duplicate" in caplog.text
        assert _replies(client) == []
        for _ in range(5):
            redis.now += 1
            await asyncio.wait_for(redis.refreshed.wait(), 1)
            redis.refreshed.clear()
        await client.miner_driver(request())
        assert _replies(client) == []
    finally:
        finish.set()
        await task
    updates = redis.updates
    await asyncio.sleep(0.01)
    assert redis.updates == updates
    await client.miner_driver(request())
    assert client.container_service.handle_container.await_count == 1
    assert _replies(client) == [response, response]
    assert redis.values[BACKEND_COMMAND_PREFIX + "command"][1] == redis.now + 900
    redis.now += 901
    await client.miner_driver(request())
    assert client.container_service.handle_container.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("ids", [("one", "two"), ("", "")])
async def test_same_pod_with_independent_commands(client, ids):
    if not ids[0]:
        client.container_service.redis_service = MagicMock()
    for command_id in ids:
        await client.miner_driver(request(command_id))
    assert client.container_service.handle_container.await_count == 2
    if not ids[0]:
        # no command id, no dedup claim (the created-report keep is DAH-5380's, not dedup's)
        assert not [c for c in client.container_service.redis_service.mock_calls if "backend_command" in c[0]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error,answers",
    [(None, 0), (None, 2), (RuntimeError, 0), (RuntimeError, 2), (asyncio.CancelledError, 0)],
)
async def test_finished_replies_and_failure_without_answer_retry(client, error, answers):
    response = client.container_service.handle_container.return_value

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
    service = client.container_service.redis_service
    await service.claim_backend_command("interrupted", json.dumps({"state": "running"}))
    await service.redis.set("unrelated", "keep", ex=900)
    await client.miner_driver(request("finished"))
    await service.clear_running_backend_commands()
    assert await service.redis.get(BACKEND_COMMAND_PREFIX + "interrupted") is None
    assert await service.redis.get("unrelated") == "keep"
    await client.miner_driver(request("finished"))
    await client.miner_driver(request("interrupted"))
    assert client.container_service.handle_container.await_count == 2
    assert len(client.message_queue) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation", ["claim_backend_command", "update_backend_command", "retried_set"]
)
async def test_redis_failure_fails_open(client, monkeypatch, operation):
    service = client.container_service.redis_service
    if operation == "retried_set":
        original_set = service.redis.set

        async def retried_set(*args, **kwargs):
            await original_set(*args, **kwargs)
            return False

        monkeypatch.setattr(service.redis, "set", retried_set)
    else:
        monkeypatch.setattr(service, operation, AsyncMock(side_effect=ConnectionError))
    await client.miner_driver(request())
    assert client.container_service.handle_container.await_count == 1
    assert len(client.message_queue) == 1


def _beats(client) -> list[tuple[str, str]]:
    return [(m.pod_id, m.command_id) for m in client.message_queue if isinstance(m, CreateDriverHeartbeat)]


def _long_create(client) -> tuple[asyncio.Event, asyncio.Event]:
    started, finish = asyncio.Event(), asyncio.Event()
    response = client.container_service.handle_container.return_value

    async def handle_container(job):
        started.set()
        await finish.wait()
        return response

    client.container_service.handle_container.side_effect = handle_container
    return started, finish


async def _until_beat(client) -> None:
    async def beat() -> None:
        while not _beats(client):
            await asyncio.sleep(0.001)

    await asyncio.wait_for(beat(), 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("dedup_down", [False, True])
async def test_a_driven_create_beats_to_the_backend_and_the_beat_is_never_kept_as_its_answer(
    client, monkeypatch, dedup_down
):
    """The backend holds a restart sweep's resend of a create while its driver beats; with the dedup claim failed open
    there is no claim to refresh, and the create still beats."""
    monkeypatch.setattr(settings, "BACKEND_COMMAND_HEARTBEAT_SECONDS", 0.001)
    service = client.container_service.redis_service
    if dedup_down:
        monkeypatch.setattr(service, "claim_backend_command", AsyncMock(side_effect=ConnectionError))
    started, finish = _long_create(client)
    task = asyncio.create_task(client.miner_driver(request()))
    try:
        await asyncio.wait_for(started.wait(), 1)
        await _until_beat(client)
        assert set(_beats(client)) == {("pod", "command")}
    finally:
        finish.set()
        await task
    client.message_queue.clear()
    await asyncio.sleep(0.01)
    assert _beats(client) == []  # the beat stops with the driver
    if not dedup_down:
        await client.miner_driver(request())  # a resend replays the kept answer: the reply alone, no beat
        assert client.message_queue == [client.container_service.handle_container.return_value]


@pytest.mark.asyncio
async def test_a_create_still_driven_in_the_drain_keeps_beating_until_it_ends(client, monkeypatch):
    """The drain after the lead is handed back lets a running create finish; the new leader's restart sweep lists it as
    cut off meanwhile, so the backend must keep hearing that this connector still drives it."""
    monkeypatch.setattr(settings, "BACKEND_COMMAND_HEARTBEAT_SECONDS", 0.001)
    client.in_flight_drivers = set()
    client.is_reply_being_sent = False
    started, finish = _long_create(client)
    client.track_in_flight_driver(asyncio.create_task(client.miner_driver(request())))
    await asyncio.wait_for(started.wait(), 1)
    client.draining = True
    draining = asyncio.create_task(client._finish_in_flight_work(asyncio.get_running_loop().time() + 3))
    await asyncio.sleep(0.01)
    client.message_queue.clear()  # beats sent before the drain began
    await _until_beat(client)
    assert not draining.done() and set(_beats(client)) == {("pod", "command")}
    finish.set()
    client.message_queue.clear()
    while client.message_queue or client.in_flight_drivers:  # the send loop takes the reply
        client.message_queue.clear()
        await asyncio.sleep(0.001)
    await asyncio.wait_for(draining, 1)


@pytest.mark.asyncio
async def test_a_hung_claim_refresh_never_holds_the_next_beat(client, monkeypatch):
    """The claim refresh runs inside the beat loop; one that never returns must not stop the beats the backend's
    lease waits on."""
    monkeypatch.setattr(settings, "BACKEND_COMMAND_HEARTBEAT_SECONDS", 0.001)
    service = client.container_service.redis_service
    update = service.update_backend_command

    async def hang_refresh(command_id, claim, value, ttl):
        if value == claim:
            await asyncio.Event().wait()
        return await update(command_id, claim, value, ttl)

    monkeypatch.setattr(service, "update_backend_command", hang_refresh)
    started, finish = _long_create(client)
    task = asyncio.create_task(client.miner_driver(request()))
    try:
        await asyncio.wait_for(started.wait(), 1)
        await _until_beat(client)
        client.message_queue.clear()
        await _until_beat(client)  # a second beat after the first refresh hung
    finally:
        finish.set()
        await task


@pytest.mark.asyncio
async def test_only_a_create_beats(client, monkeypatch):
    monkeypatch.setattr(settings, "BACKEND_COMMAND_HEARTBEAT_SECONDS", 0.001)
    started, finish = asyncio.Event(), asyncio.Event()

    answer = SshPubKeyAdded(miner_hotkey="miner", executor_id="executor", pod_id="pod", user_public_keys=["k"])

    async def handle_container(job):
        started.set()
        await finish.wait()
        return answer

    client.container_service.handle_container.side_effect = handle_container
    add = AddSshPublicKeyRequest(
        command_id="add",
        miner_hotkey="miner",
        executor_id="executor",
        pod_id="pod",
        container_name="container",
        user_public_keys=["k"],
    )
    task = asyncio.create_task(client.miner_driver(add))
    await asyncio.wait_for(started.wait(), 1)
    redis = client.container_service.redis_service.redis
    await asyncio.wait_for(redis.refreshed.wait(), 1)  # ticks ran
    assert _beats(client) == []
    finish.set()
    await task


@pytest.mark.asyncio
async def test_a_finished_command_whose_cached_answer_cannot_be_read_is_answered_failed_not_run_again(client):
    """The command ran: running it again on a resend repeats it on the host. It gets one definite failure with its
    command_id, and the failure never says nothing was changed."""
    client.container_service.container_error_reply = ContainerService.container_error_reply
    await client.container_service.redis_service.redis.set(
        BACKEND_COMMAND_PREFIX + "command", json.dumps({"state": "finished", "responses": ["{}"]}), ex=900
    )

    await client.miner_driver(request())

    client.container_service.handle_container.assert_not_awaited()
    [reply] = client.message_queue
    assert isinstance(reply, FailedContainerRequest) and reply.command_id == "command"
    assert reply.error_code == FailedContainerErrorCodes.ExceptionError
    assert "not run again" in reply.msg and "nothing was changed" not in reply.msg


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
    client.container_service.handle_container.return_value = answer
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
    client.container_service.handle_container.return_value = FailedContainerRequest(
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
    service = client.container_service.redis_service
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

    client.container_service.handle_container.assert_not_awaited()
    assert [json.loads(m.model_dump_json())["command_id"] for m in client.message_queue] == ["delete:A"]


@pytest.mark.asyncio
async def test_a_delete_success_names_the_send_it_answers(client):
    """DAH-7723: the backend confirms a delete only on the answer to its send, so a repeated or late success of an
    earlier send cannot confirm a later one."""
    client.container_service.handle_container.return_value = ContainerDeleted(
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
    service = client.container_service.redis_service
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

    client.container_service.handle_container.assert_not_awaited()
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
    client.container_service.handle_container.return_value = answer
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
    client.container_service.handle_container.return_value = FailedContainerRequest(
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

    client.container_service.handle_container.return_value = FailedContainerRequest(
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
    assert await client.container_service.redis_service.hgetall(redis_module.HOST_FAULT_FAILURES_KEY) == {}


@pytest.mark.asyncio
async def test_a_failed_read_of_the_kept_failures_raises_so_the_next_socket_reads_them_again(client):
    """DAH-5592 review (29b7155): a Redis read error must not end the resend for this socket's lifetime; it raises,
    run_forever reconnects, and the failure goes out once Redis is back."""
    import services.redis_service as redis_module

    client.container_service.handle_container.return_value = FailedContainerRequest(
        miner_hotkey="miner",
        executor_id="executor",
        pod_id="pod",
        error_type=FailedContainerErrorTypes.ContainerCreationFailed,
        error_code=FailedContainerErrorCodes.ExecutorUnreachable,
        msg="Error: Executor unreachable",
    )
    await client.miner_driver(request("reboot-a"))
    client.message_queue.clear()
    redis = client.container_service.redis_service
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
    client.container_service.handle_container.return_value = FailedContainerRequest(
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
