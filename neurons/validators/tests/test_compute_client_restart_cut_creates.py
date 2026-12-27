import asyncio
import json
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fakeredis import FakeRedis as SyncFakeRedis, FakeServer
from fakeredis.aioredis import FakeRedis
import redis

from clients.compute_client import (
    CONNECTOR_LEAD_LOCK_KEY,
    CREATE_CUT_OFF_BY_RESTART_STEP,
    INFLIGHT_CREATE_MAX_AGE_SECONDS,
    ComputeClient,
    OutgoingMessages,
)
from payload_models.payloads import (
    ContainerCreated,
    ContainerDeleted,
    ContainerCreateRequest,
    ContainerDeleteOnNodeLeftRequest,
    ContainerDeleteRequest,
    ExecutorRentFinishedRequest,
    FailedContainerRequest,
    FailedContainerErrorCodes,
    ResetPodGpuRequest,
    WorkloadKind,
)
from protocol.vc_protocol.compute_requests import Response
import services.redis_service as redis_service_module
from services.container_service import ContainerService
from services.redis_service import (
    GPU_CLOCKS_PENDING_KIND,
    GPU_RESET_PENDING_KIND,
    PENDING_PODS_PREFIX,
    InflightBackendCreate,
    RedisService,
    command_accepted_ns,
    create_started_at_key,
    renter_create_id,
    resumed_create,
)
from services.task.checks.rented_machine import _no_create_in_flight


class _FakeRedis(FakeRedis):
    """fakeredis (WATCH/MULTI included; RedisService's Lua scripts run through fakeredis[lua])"""

    def __init__(self, server: FakeServer | None = None) -> None:
        super().__init__(server=server or FakeServer(), decode_responses=True)


LEAD_TOKEN = "this-connector"


def _redis_service(server: FakeServer | None = None) -> RedisService:
    server = server or FakeServer()
    # the connector under test leads, as a command is claimed only under the lead (a lead always has a TTL)
    SyncFakeRedis(server=server).set(CONNECTOR_LEAD_LOCK_KEY, LEAD_TOKEN, ex=3600)
    service = RedisService.__new__(RedisService)
    service.redis = _FakeRedis(server)
    service.retired_resets = set()
    service.lock = asyncio.Lock()
    return service


def _client(redis_service: RedisService) -> ComputeClient:
    client = ComputeClient.__new__(ComputeClient)
    client.message_queue = []
    client.logging_extra = {"validator_hotkey": "validator-hotkey"}
    client.container_service = MagicMock()
    client.container_service.redis_service = redis_service
    client.resume_by_pod_id = {}
    client._restart_reported_create_ids = {}
    client.deleted_pod_ids = set()
    client.unrecorded_create_acceptances = {}
    client.miner_drivers = asyncio.Queue()
    client.in_flight_drivers = set()
    client.accepted_command_ids = {}
    client.resumed_creates_report = None
    client.report_awaiting = {}
    client.create_accepted_while_report_pending = False
    client.draining = False
    client._lead_lock = MagicMock(local=MagicMock(token=LEAD_TOKEN))
    return client


@pytest.mark.asyncio
async def test_a_create_cut_off_by_a_restart_is_reported_failed_and_its_pending_flag_cleared() -> None:
    redis_service = _redis_service()
    await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-1")
    # already resumed once (DAH-5437): past MAX_CREATE_RESUMES it is reported failed
    await redis_service.add_inflight_backend_create("pod-1", "miner-hk", "exec-1", WorkloadKind.FILLER, resumes=1)
    client = _client(redis_service)

    await client.fail_creates_cut_off_by_restart()

    assert len(client.message_queue) == 1
    failed = client.message_queue[0]
    assert isinstance(failed, FailedContainerRequest)
    assert (failed.miner_hotkey, failed.executor_id, failed.pod_id) == ("miner-hk", "exec-1", "pod-1")
    assert failed.workload_kind == WorkloadKind.FILLER
    assert failed.failure_step == CREATE_CUT_OFF_BY_RESTART_STEP
    assert not await redis_service.renting_in_progress("miner-hk", "exec-1", "pod-1")
    # kept until the report is sent: a second restart before the WebSocket connects reports it again
    assert list(await redis_service.inflight_backend_creates()) == ["pod-1"]


@pytest.mark.asyncio
async def test_delivered_failure_cleanup_does_not_block_the_next_reply():
    service = _redis_service()
    client = _client(service)
    client.message_queue = OutgoingMessages()
    client.lock = asyncio.Lock()
    client.ws = object()
    client.send_model = AsyncMock()
    client._retire_create_in_background = MagicMock()
    service.remove_inflight_backend_create = AsyncMock()
    for command in ("first", "second"):
        client.message_queue.append(FailedContainerRequest(
            pod_id="pod-1", miner_hotkey="miner-hk", executor_id="exec-1", command_id=command, msg="failed",
        ))
    with patch.object(client.message_queue.appended, "wait", side_effect=asyncio.CancelledError):
        with pytest.raises(asyncio.CancelledError):
            await client.handle_send_messages()
    assert client.send_model.await_count == 2
    service.remove_inflight_backend_create.assert_not_awaited()
    assert client._retire_create_in_background.call_count == 4


@pytest.mark.asyncio
async def test_progress_reboot_expires_with_renewed_dispatch_order_only(monkeypatch):
    # Reject any attempt to use Redis 7.4 hash field expiry, including inside MULTI.
    def unsupported(*args, **kwargs):
        raise AssertionError("HEXPIRE not available on Redis 6")

    service = _redis_service(FakeServer(version=(6, 2, 0)))
    monkeypatch.setattr(service.redis, "hexpire", unsupported)
    monkeypatch.setattr(type(service.redis.pipeline()), "hexpire", unsupported)
    client = _client(service)
    reboot = _create_request().model_copy(update={"local_volume": "volume_pod-1"})
    assert await client._accept_create_dispatch(reboot, 1)
    client._retire_create_in_background = MagicMock()
    client.message_queue = OutgoingMessages()
    client.lock = asyncio.Lock()
    client.ws = object()
    client.send_model = AsyncMock()
    client.message_queue.append(FailedContainerRequest(
        pod_id="pod-1", miner_hotkey="miner-hk", executor_id="exec-1", command_id=reboot.command_id,
        msg="in progress", error_code=FailedContainerErrorCodes.RentingInProgress,
    ))
    with patch.object(client.message_queue.appended, "wait", side_effect=asyncio.CancelledError):
        with pytest.raises(asyncio.CancelledError):
            await client.handle_send_messages()
    client.send_model.assert_awaited_once()

    now = time.time()
    ttl = redis_service_module.CREATE_DISPATCH_ORDER_TTL_SECONDS
    clock = now

    async def advance(seconds):
        nonlocal clock
        assert await service.accepted_reboot("pod-1", reboot.command_id)
        wake_at = clock + seconds
        if clock == now:
            assert not await service.backend_create_inflight("pod-1")
            clock += ttl - 10
            await service.redis.set(CONNECTOR_LEAD_LOCK_KEY, LEAD_TOKEN, ex=3600)
            assert await client._accept_create_dispatch(reboot, 2)
            assert await client._accept_create_dispatch(reboot.model_copy(update={"command_id": "other"}), 3)
        assert await service.backend_create_inflight("pod-1")
        clock = wake_at

    client._retire_create_in_background.assert_called_once()
    pod_id, expire = client._retire_create_in_background.call_args.args
    assert pod_id == "pod-1"
    with patch("time.time", side_effect=lambda: clock), patch.object(redis_service_module, "asyncio", sleep=advance):
        await expire()
        assert clock >= now + 2 * ttl - 10
        assert not await service.current_create_dispatch("pod-1")
        assert not await service.accepted_reboot("pod-1", reboot.command_id)
        assert await service.accepted_reboot("pod-1", "other")


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["create", "accepted", "claimed", "before_send", "answered", "progress", "saved_success", "superseded"])
async def test_the_restart_report_untracks_the_create_once_it_is_sent(phase):
    redis_service = _redis_service()
    if phase == "create":
        await redis_service.add_inflight_backend_create("pod-1", "miner-hk", "exec-1", WorkloadKind.FILLER, resumes=1)
    else:
        reboot = _create_request().model_copy(update={"local_volume": "volume_pod-1"})
        old = _client(redis_service)
        assert await old._accept_create_dispatch(reboot, 1)
        await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-1", command_id=reboot.command_id)
        if phase in ("answered", "progress"):
            old.lock = asyncio.Lock()
            old.get_miner_axon_info = AsyncMock(return_value=MagicMock(ip="1.2.3.4", port=8000))
            old.container_service.handle_container = AsyncMock(return_value=FailedContainerRequest(
                pod_id="pod-1", miner_hotkey="miner-hk", executor_id="exec-1", msg="original failure",
                error_code=FailedContainerErrorCodes.RentingInProgress if phase == "progress" else None,
            ))
            await old.miner_driver(reboot)
            if phase == "progress":
                old.ws = object()
                old.send_model = AsyncMock()
                [progress] = old.message_queue
                old.message_queue = OutgoingMessages()
                old.message_queue.append(progress)
                sender = asyncio.create_task(old.handle_send_messages())
                await asyncio.sleep(0.01)
                sender.cancel()
                old.send_model.assert_awaited_once()
                assert await redis_service.inflight_backend_creates()
        if phase == "superseded":
            await redis_service.accept_create_dispatch("pod-1", "newer", 2)
        if phase in ("claimed", "before_send", "saved_success"):
            if phase == "claimed":
                redis_service.holds_backend_command = AsyncMock(side_effect=asyncio.CancelledError)
            else:
                async def interrupted(request):
                    [record] = (await redis_service.inflight_backend_creates())["pod-1"]
                    assert record.reboot_command == request.command_id
                    if phase == "saved_success":
                        await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-1", command_id=request.command_id)
                        await redis_service.add_unacked_container_created("pod-1", _success(request.command_id).model_dump_json())
                    raise asyncio.CancelledError
                old._drive_miner_job = interrupted
            with pytest.raises(asyncio.CancelledError):
                await old.miner_driver(reboot)
            await redis_service.clear_running_backend_commands(CONNECTOR_LEAD_LOCK_KEY, LEAD_TOKEN)
        redis_service.rented_pod_ids = AsyncMock(return_value={"pod-1"})

    client = _client(redis_service)
    client.message_queue = OutgoingMessages()
    client.lock = asyncio.Lock()
    client.ws = object()
    client.send_model = AsyncMock()
    await client.fail_creates_cut_off_by_restart()

    assert client.resumed_creates_report.pod_ids == []
    if phase in ("accepted", "claimed", "before_send", "progress"):
        assert not client.message_queue
        assert await redis_service.accepted_reboot("pod-1", reboot.command_id)
        return
    if phase in ("saved_success", "superseded"):
        assert not client.message_queue
        assert bool(await redis_service.inflight_backend_creates()) == (phase == "saved_success")
        return
    if phase != "create":
        assert not await redis_service.get_pending_pods("miner-hk", "exec-1")
        [reply] = client.message_queue
        assert reply.command_id == reboot.command_id
        if phase == "answered":
            assert reply.msg == "original failure"
        assert await redis_service.inflight_backend_creates()

    sender = asyncio.create_task(client.handle_send_messages())
    for _ in range(50):
        if not await redis_service.inflight_backend_creates():
            break
        await asyncio.sleep(0.01)
    sender.cancel()

    assert client.send_model.await_count == 1
    assert await redis_service.inflight_backend_creates() == {}


@pytest.mark.asyncio
async def test_a_finished_customer_rental_keeps_its_pending_flag_and_is_not_reported() -> None:
    # a customer create that succeeded leaves its pending-pod flag on purpose (the rental probe clears it later)
    redis_service = _redis_service()
    await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-running")
    client = _client(redis_service)

    await client.fail_creates_cut_off_by_restart()

    assert client.message_queue == []
    assert await redis_service.renting_in_progress("miner-hk", "exec-1", "pod-running")


@pytest.mark.asyncio
async def test_a_create_is_tracked_while_it_runs_and_untracked_when_it_ends() -> None:
    redis_service = _redis_service()
    client = _client(redis_service)
    seen_while_running: list[dict[str, list[InflightBackendCreate]]] = []

    async def fake_drive_miner_job(job_request: ContainerCreateRequest) -> None:
        seen_while_running.append(await redis_service.inflight_backend_creates())
        raise RuntimeError("the create failed")

    client._drive_miner_job = fake_drive_miner_job
    request = ContainerCreateRequest.model_construct(
        pod_id="pod-2", miner_hotkey="miner-hk", executor_id="exec-2", workload_kind=WorkloadKind.CUSTOMER_RENTAL
    )

    with pytest.raises(RuntimeError):
        await client.miner_driver(request)

    assert [create.executor_id for create in seen_while_running[0]["pod-2"]] == ["exec-2"]
    assert await redis_service.inflight_backend_creates() == {}


class _BrokenRedis(_FakeRedis):
    async def hset(self, key: str, field: str, value: str) -> None:
        raise ConnectionError("redis is down")

    async def hdel(self, key: str, *fields: str) -> None:
        raise ConnectionError("redis is down")


@pytest.mark.asyncio
async def test_a_create_still_runs_and_returns_when_redis_cannot_track_it() -> None:
    # a lost tracking entry costs only the restart report; a lost create would leave the pod pending
    redis_service = _redis_service()
    redis_service.redis = _BrokenRedis()
    client = _client(redis_service)

    async def fake_drive_miner_job(job_request: ContainerCreateRequest) -> str:
        return "created"

    client._drive_miner_job = fake_drive_miner_job
    request = ContainerCreateRequest.model_construct(
        pod_id="pod-3", miner_hotkey="miner-hk", executor_id="exec-3", workload_kind=WorkloadKind.FILLER
    )

    assert await client.miner_driver(request) == "created"


async def _settle(condition) -> bool:
    for _ in range(50):
        if await condition():
            return True
        await asyncio.sleep(0)
    return await condition()


@pytest.mark.parametrize(
    "failing_write, newer_create",
    [
        pytest.param("insert", False, id="failed_insert_is_retried_while_the_create_runs"),
        pytest.param("remove", False, id="failed_removal_is_retried_after_the_create_ends"),
        pytest.param("remove", True, id="late_removal_never_erases_a_newer_creates_record"),
    ],
)
@pytest.mark.asyncio
async def test_a_failed_create_record_write_is_retried_until_it_lands(monkeypatch, failing_write, newer_create) -> None:
    # the rented-pod recovery stays off a pod while this record exists: a lost insert would let it
    # race a create still running past its pending mark and lock; a lost removal would veto it forever
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0)
    redis_service = _redis_service()
    failures = [ConnectionError("redis blip")]
    if failing_write == "insert":
        real_hset = redis_service.redis.hset

        async def flaky_hset(key: str, field: str, value: str) -> None:
            if failures:
                raise failures.pop()
            await real_hset(key, field, value)

        redis_service.redis.hset = flaky_hset
    else:
        real_remove = redis_service.remove_inflight_backend_create

        async def remove_once_broken(pod_id: str, create_id: str = "", lead=None) -> None:
            if failures:
                raise failures.pop()
            await real_remove(pod_id, create_id, lead)

        redis_service.remove_inflight_backend_create = remove_once_broken
    client = _client(redis_service)
    seen_while_running: list[bool] = []

    async def fake_drive_miner_job(job_request: ContainerCreateRequest) -> str:
        seen_while_running.append(await _settle(lambda: redis_service.backend_create_inflight("pod-4")))
        return "created"

    client._drive_miner_job = fake_drive_miner_job
    request = ContainerCreateRequest.model_construct(
        pod_id="pod-4", miner_hotkey="miner-hk", executor_id="exec-4", workload_kind=WorkloadKind.CUSTOMER_RENTAL
    )

    assert await client.miner_driver(request) == "created"
    assert seen_while_running == [True]
    if newer_create:
        # a newer create of the pod writes its record before the old one's removal is retried
        await redis_service.add_inflight_backend_create(
            "pod-4", "miner-hk", "exec-4", WorkloadKind.CUSTOMER_RENTAL, "newer"
        )
        assert await _settle(_no_retirements)
        assert _create_ids(await redis_service.inflight_backend_creates(), "pod-4") == ["newer"]
    else:
        assert await _settle(lambda: _no_record(redis_service, "pod-4"))


@pytest.mark.asyncio
@pytest.mark.parametrize("draining", [False, True])
async def test_a_record_retried_in_a_lapsed_lead_goes_once_the_lead_is_retaken(monkeypatch, draining):
    service = _redis_service()
    client = _client(service)
    client.draining = draining  # the lead keeper gave the lead up: the record is the next leader's
    await service.add_inflight_backend_create("pod-4", "miner-hk", "exec-4", WorkloadKind.FILLER, "create:cmd")
    await service.redis.delete(CONNECTOR_LEAD_LOCK_KEY)

    async def retaken(_delay):
        await service.redis.set(CONNECTOR_LEAD_LOCK_KEY, LEAD_TOKEN)

    monkeypatch.setattr("clients.compute_client.asyncio.sleep", retaken)
    await client._retry_backend_create_record(
        "pod-4", lambda: service.remove_inflight_backend_create(
            "pod-4", "create:cmd", lead=(CONNECTOR_LEAD_LOCK_KEY, LEAD_TOKEN)
        ),
    )

    assert await service.backend_create_inflight("pod-4") is draining


async def _no_record(redis_service: RedisService, pod_id: str) -> bool:
    return not await redis_service.backend_create_inflight(pod_id)


async def _no_retirements() -> bool:
    from clients.compute_client import _retiring_backend_create_records

    return not _retiring_backend_create_records


@pytest.mark.parametrize(
    "removal_fails, newer_create",
    [
        pytest.param(True, False, id="failed_removal_after_the_report_is_retried"),
        pytest.param(False, True, id="report_never_erases_a_newer_creates_record"),
    ],
)
@pytest.mark.asyncio
async def test_a_restart_report_retires_only_its_own_create_record(monkeypatch, removal_fails, newer_create) -> None:
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0)
    redis_service = _redis_service()
    await redis_service.add_inflight_backend_create(
        "pod-4", "miner-hk", "exec-4", WorkloadKind.CUSTOMER_RENTAL, "old", resumes=1
    )
    real_remove = redis_service.remove_inflight_backend_create
    failures = [ConnectionError("redis blip")] if removal_fails else []

    async def remove_once_broken(pod_id: str, create_id: str = "", lead=None) -> None:
        if failures:
            raise failures.pop()
        await real_remove(pod_id, create_id, lead)

    redis_service.remove_inflight_backend_create = remove_once_broken
    client = _client(redis_service)
    client.message_queue = OutgoingMessages()
    client.lock = asyncio.Lock()
    client.ws = object()

    async def send(_msg) -> None:
        if newer_create:  # the backend retried the pod and its create wrote a record meanwhile
            await redis_service.add_inflight_backend_create(
                "pod-4", "miner-hk", "exec-4", WorkloadKind.CUSTOMER_RENTAL, "newer"
            )

    client.send_model = AsyncMock(side_effect=send)
    await client.fail_creates_cut_off_by_restart()

    async def settled() -> bool:
        # stopped only once the old record's removal landed: a cancel during that Redis write would race it
        return await _sent_and_settled(client) and (
            _create_ids(await redis_service.inflight_backend_creates(), "pod-4") == ["newer"]
            if newer_create
            else await _no_record(redis_service, "pod-4")
        )

    sender = asyncio.create_task(client.handle_send_messages())
    try:
        assert await _settle(settled)
    finally:
        sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)

    if newer_create:
        assert _create_ids(await redis_service.inflight_backend_creates(), "pod-4") == ["newer"]
    else:
        assert await _no_record(redis_service, "pod-4")


async def _sent_and_settled(client: ComputeClient) -> bool:
    return client.send_model.await_count > 0 and await _no_retirements()


def _create_ids(creates: dict[str, list[InflightBackendCreate]], pod_id: str) -> list[str]:
    return sorted(create.create_id for create in creates.get(pod_id, []))


@pytest.mark.parametrize(
    "a_ends_first, b_rejected",
    [
        pytest.param(True, False, id="first_create_ends_first"),
        pytest.param(False, False, id="second_create_ends_first"),
        pytest.param(False, True, id="overlapping_create_rejected"),
    ],
)
@pytest.mark.asyncio
async def test_overlapping_creates_of_a_pod_keep_it_excluded_until_every_one_ends(a_ends_first, b_rejected) -> None:
    redis_service = _redis_service()
    client = _client(redis_service)
    gates = {"a": asyncio.Event(), "b": asyncio.Event()}

    async def fake_drive_miner_job(job_request: ContainerCreateRequest) -> str:
        if job_request.executor_id == "b" and b_rejected:
            raise RuntimeError("renting in progress")
        await gates[job_request.executor_id].wait()
        return "created"

    client._drive_miner_job = fake_drive_miner_job

    def run(name: str) -> asyncio.Task:
        request = ContainerCreateRequest.model_construct(
            pod_id="pod-5", miner_hotkey="miner-hk", executor_id=name, workload_kind=WorkloadKind.CUSTOMER_RENTAL
        )
        return asyncio.create_task(client.miner_driver(request))

    a = run("a")
    await asyncio.sleep(0)
    b = run("b")
    if b_rejected:
        with pytest.raises(RuntimeError):
            await b
        assert await redis_service.backend_create_inflight("pod-5")  # A still runs
        gates["a"].set()
        await a
    else:
        first, second = ("a", "b") if a_ends_first else ("b", "a")
        gates[first].set()
        await asyncio.sleep(0.01)
        assert await redis_service.backend_create_inflight("pod-5")  # the other one still runs
        gates[second].set()
        await asyncio.gather(a, b)
    assert not await redis_service.backend_create_inflight("pod-5")


class _RedisFailingOnce(_FakeRedis):
    def __init__(self, failing: str) -> None:
        super().__init__()
        self.failing = failing
        self.pending_pod_removals = 0

    async def hgetall(self, key: str) -> dict[bytes, bytes]:
        if self.failing == "enumeration":
            self.failing = ""
            raise ConnectionError("redis blip")
        return await super().hgetall(key)

    def _pending_pod_write(self, key: str) -> None:
        # each remove_pending_pod rewrites the executor's pending list: fail the second, after one landed
        if self.failing == "second_cleanup" and key == PENDING_PODS_PREFIX:
            self.pending_pod_removals += 1
            if self.pending_pod_removals == 2:
                self.failing = ""
                raise ConnectionError("redis blip")

    async def hset(self, key: str, field: str, value: str) -> None:
        self._pending_pod_write(key)
        await super().hset(key, field, value)

    async def hdel(self, key: str, *fields: str) -> None:
        self._pending_pod_write(key)
        await super().hdel(key, *fields)


@pytest.mark.parametrize("resumes", [0, 1], ids=["resumed", "reported_failed"])
@pytest.mark.parametrize("failing", ["enumeration", "second_cleanup"])
@pytest.mark.asyncio
async def test_a_failed_startup_sweep_is_retried_and_reports_each_create_once(monkeypatch, failing, resumes) -> None:
    # a dead create's record left by a failed sweep would keep the rented-pod recovery off its pod for good
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0)
    redis_service = _redis_service()
    for pod_id in ("pod-6", "pod-7"):
        await redis_service.add_pending_pod("miner-hk", "exec-6", pod_id)
        await redis_service.add_inflight_backend_create(
            pod_id, "miner-hk", "exec-6", WorkloadKind.FILLER, pod_id, resumes=resumes
        )
    redis_service.redis.__class__ = _RedisFailingOnce
    redis_service.redis.failing, redis_service.redis.pending_pod_removals = failing, 0
    real_remove_pending_pod = redis_service.remove_pending_pod

    async def remove_pending_pod(*args, **kwargs) -> None:
        # the pending list is rewritten in a WATCH/MULTI pipeline, which the hset/hdel hooks never see
        redis_service.redis._pending_pod_write(PENDING_PODS_PREFIX)
        await real_remove_pending_pod(*args, **kwargs)

    redis_service.remove_pending_pod = remove_pending_pod
    client = _client(redis_service)

    await client.fail_creates_cut_off_by_restart_until_done()

    assert redis_service.redis.failing == ""  # the failure did happen
    if resumes:
        assert sorted(report.pod_id for report in client.message_queue) == ["pod-6", "pod-7"]
        assert client._restart_reported_create_ids == {"pod-6": ["pod-6"], "pod-7": ["pod-7"]}
    else:
        # a pod resumed by the failed attempt is not counted a second time by the retry
        assert client.message_queue == []
        assert sorted(client.resumed_creates_report.pod_ids) == ["pod-6", "pod-7"]
        creates = await redis_service.inflight_backend_creates()
        assert {pod_id: [c.resumes for c in creates[pod_id]] for pod_id in creates} == {"pod-6": [1], "pod-7": [1]}
    for pod_id in ("pod-6", "pod-7"):
        assert not await redis_service.renting_in_progress("miner-hk", "exec-6", pod_id)


def _create_request() -> ContainerCreateRequest:
    return ContainerCreateRequest(
        miner_hotkey="miner-hk",
        executor_id="exec-1",
        pod_id="pod-1",
        workload_kind=WorkloadKind.FILLER,
        docker_image="img:tag",
        gpu_uuids=["g0"],
        command_id="cmd-1",
    )


@pytest.mark.asyncio
async def test_a_create_cut_off_by_a_restart_is_listed_for_the_backend_to_send_again() -> None:
    redis_service = _redis_service()
    await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-1")
    await redis_service.add_inflight_backend_create("pod-1", "miner-hk", "exec-1", WorkloadKind.FILLER)
    client = _client(redis_service)

    await client.fail_creates_cut_off_by_restart()

    # nothing runs here and nothing fails: the backend re-sends the create from its own records
    assert client.miner_drivers.empty()
    assert client.message_queue == []
    assert client.resumed_creates_report.pod_ids == ["pod-1"]
    assert not await redis_service.renting_in_progress("miner-hk", "exec-1", "pod-1")
    # the resume is counted in Redis, so a second restart before the re-send reports it failed
    assert [c.resumes for c in (await redis_service.inflight_backend_creates())["pod-1"]] == [1]


@pytest.mark.asyncio
async def test_the_backends_resend_is_tracked_with_its_resume_counted() -> None:
    redis_service = _redis_service()
    await redis_service.add_inflight_backend_create("pod-1", "miner-hk", "exec-1", WorkloadKind.FILLER)
    client = _client(redis_service)
    await client.fail_creates_cut_off_by_restart()
    seen: list[list[InflightBackendCreate]] = []

    async def fake_drive_miner_job(job_request: ContainerCreateRequest) -> None:
        seen.append((await redis_service.inflight_backend_creates())["pod-1"])

    client._drive_miner_job = fake_drive_miner_job
    await client._run_miner_job(_create_request())

    # the re-sent create takes over the resumed record: one record, its resume counted
    assert [c.resumes for c in seen[0]] == [1]
    assert await redis_service.inflight_backend_creates() == {}


@pytest.mark.asyncio
async def test_only_the_backends_resend_runs_as_a_resumed_create() -> None:
    # DAH-6992: the docker create replaces the cut-off attempt's container only on the re-send
    redis_service = _redis_service()
    await redis_service.add_inflight_backend_create("pod-1", "miner-hk", "exec-1", WorkloadKind.FILLER)
    client = _client(redis_service)
    await client.fail_creates_cut_off_by_restart()
    resumed_flag_per_create: list[bool] = []

    async def fake_drive_miner_job(job_request: ContainerCreateRequest) -> None:
        resumed_flag_per_create.append(resumed_create.get())

    client._drive_miner_job = fake_drive_miner_job
    await client._run_miner_job(_create_request())  # the re-send
    await client._run_miner_job(_create_request())  # a later fresh create of the pod

    assert resumed_flag_per_create == [True, False]
    assert resumed_create.get() is False


@pytest.mark.asyncio
async def test_a_create_already_resumed_once_is_reported_failed() -> None:
    redis_service = _redis_service()
    await redis_service.add_inflight_backend_create("pod-1", "miner-hk", "exec-1", WorkloadKind.FILLER, resumes=1)
    client = _client(redis_service)

    await client.fail_creates_cut_off_by_restart()

    assert [m.failure_step for m in client.message_queue] == [CREATE_CUT_OFF_BY_RESTART_STEP]
    # not listed: the backend sends it no more and fails it at once even if this failure report is lost
    assert client.resumed_creates_report.pod_ids == []


SECRETS = {
    "docker_username": "renter",
    "docker_password": "registry-pw",
    "custom_options": {"environment": {"HF_TOKEN": "env-secret"}},
    "external_volume_info": {"name": "b", "plugin": "p", "iam_user_access_key": "ak", "iam_user_secret_key": "sk-1"},
}


@pytest.mark.asyncio
async def test_the_redis_record_of_a_create_holds_only_tracking_metadata() -> None:
    # Rustam 3 Nov: no logins, passwords or tokens in Redis; the record never carries the request
    redis_service = _redis_service()
    client = _client(redis_service)
    request = ContainerCreateRequest(**{**_create_request().model_dump(), **SECRETS})
    stored_raw: list[str] = []

    async def fake_drive_miner_job(job_request: ContainerCreateRequest) -> None:
        stored_raw.extend(await redis_service.redis.hvals("inflight_backend_creates"))

    client._drive_miner_job = fake_drive_miner_job
    await client._run_miner_job(request)

    record = json.loads(stored_raw[0])
    assert set(record) == {
        "miner_hotkey",
        "executor_id",
        "workload_kind",
        "started_at_unix_seconds",
        "create_id",
        "resumes",
        "resume_on_restart",
        "declined",
        "completed",
    }
    for secret in ("registry-pw", "env-secret", "sk-1", "HF_TOKEN", "environment", "docker_password"):
        assert secret not in stored_raw[0]


@pytest.mark.asyncio
async def test_an_old_record_with_the_whole_request_is_rewritten_without_it_on_start() -> None:
    redis_service = _redis_service()
    request = ContainerCreateRequest(**{**_create_request().model_dump(), **SECRETS})
    old = InflightBackendCreate(
        miner_hotkey="miner-hk", executor_id="exec-1", workload_kind=WorkloadKind.FILLER, started_at_unix_seconds=1
    ).model_dump(mode="json")
    await redis_service.redis.hset(
        "inflight_backend_creates",
        "pod-1",
        json.dumps({**old, "started_at_unix_seconds": int(time.time()), "request": request.model_dump_json()}),
    )
    client = _client(redis_service)

    await client.fail_creates_cut_off_by_restart()

    raw = await redis_service.redis.hget("inflight_backend_creates", "pod-1")
    assert "request" not in json.loads(raw) and "registry-pw" not in raw and "env-secret" not in raw
    assert client.resumed_creates_report.pod_ids == ["pod-1"]


class _FakeSocket:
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


@pytest.mark.asyncio
async def test_the_resumed_creates_report_goes_first_on_the_first_socket_only() -> None:
    # Redis lost every in-flight record: the sweep still reports, with an empty list, so the backend fails the cut creates
    client = _client(_redis_service())
    client.keypair = None
    await client.fail_creates_cut_off_by_restart()
    first, second = _FakeSocket(), _FakeSocket()

    auth = MagicMock(model_dump_json=lambda: "auth")
    with patch("clients.compute_client.AuthenticateRequest.from_keypair", return_value=auth):
        await client.handle_connection(first)
        await client.handle_connection(second)

    assert first.sent[0] == "auth"
    report = json.loads(first.sent[1])
    assert (report["message_type"], report["pod_ids"], len(first.sent)) == ("ResumedCreatesReport", [], 2)
    # never again: on a later socket the backend would fail the creates it sent on the first one
    assert second.sent == ["auth"]


@pytest.mark.asyncio
async def test_a_pod_deleted_during_its_create_is_not_resumed_after_a_restart() -> None:
    redis_service = _redis_service()
    await redis_service.add_inflight_backend_create("pod-1", "miner-hk", "exec-1", WorkloadKind.FILLER)
    client = _client(redis_service)
    client._drive_miner_job = AsyncMock()

    await client._run_miner_job(
        ContainerDeleteRequest.model_construct(pod_id="pod-1", miner_hotkey="miner-hk", executor_id="exec-1")
    )
    await client.fail_creates_cut_off_by_restart()

    assert client.miner_drivers.empty()
    assert client.resumed_creates_report.pod_ids == []


@pytest.mark.asyncio
async def test_a_delete_before_the_creates_record_write_is_not_undone_by_it() -> None:
    from services.docker_service import inflight_creates

    redis_service = _redis_service()
    client = _client(redis_service)
    client._drive_miner_job = AsyncMock()

    seen: list[dict[str, list[InflightBackendCreate]]] = []

    async def fake_drive_miner_job(job_request: ContainerCreateRequest) -> None:
        seen.append(await redis_service.inflight_backend_creates())

    with inflight_creates.track("pod-1", ("miner-hk", "exec-1")):  # the create is picked up, its record write still to come
        await client._run_miner_job(
            ContainerDeleteRequest.model_construct(pod_id="pod-1", miner_hotkey="miner-hk", executor_id="exec-1")
        )
        client._drive_miner_job = fake_drive_miner_job
        await client._run_miner_job(_create_request())

    assert seen == [{}]
    assert await redis_service.inflight_backend_creates() == {}


@pytest.mark.asyncio
async def test_a_delete_on_the_node_a_moved_pod_left_keeps_its_create_on_the_new_node() -> None:
    """DAH-6540: a moved rent keeps its pod id; the old node's delete retires and blocks only that node's records."""
    from services.docker_service import inflight_creates

    redis_service = _redis_service()
    await redis_service.add_inflight_backend_create("pod-1", "miner-hk", "exec-old", WorkloadKind.FILLER, "c-old")
    client = _client(redis_service)
    seen: list[dict[str, list[InflightBackendCreate]]] = []

    async def fake_drive_miner_job(job_request) -> None:
        if isinstance(job_request, ContainerCreateRequest):
            seen.append(await redis_service.inflight_backend_creates())

    client._drive_miner_job = fake_drive_miner_job
    with inflight_creates.track("pod-1", ("miner-hk", "exec-old")):  # the old node's create still runs
        await client._run_miner_job(
            ContainerDeleteRequest.model_construct(pod_id="pod-1", miner_hotkey="miner-hk", executor_id="exec-old")
        )
        await client._run_miner_job(_create_request())  # the move's create, on exec-1

    assert [create.executor_id for create in seen[0]["pod-1"]] == ["exec-1"]


@pytest.mark.asyncio
async def test_a_node_left_delete_keeps_the_source_creates_record_for_a_restart() -> None:
    """DAH-6531: the node-left delete may be refused as another host; it waits for the create instead of retiring it."""
    from services.docker_service import inflight_creates

    redis_service = _redis_service()
    await redis_service.add_inflight_backend_create("pod-1", "miner-hk", "exec-1", WorkloadKind.FILLER, "c-1")
    client = _client(redis_service)
    client._drive_miner_job = AsyncMock()

    with inflight_creates.track("pod-1", ("miner-hk", "exec-1")):
        await client._run_miner_job(
            ContainerDeleteOnNodeLeftRequest.model_construct(
                pod_id="pod-1", miner_hotkey="miner-hk", executor_id="exec-1"
            )
        )

    assert client.deleted_pod_ids == set()
    assert list(await redis_service.inflight_backend_creates()) == ["pod-1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("deleted", [True, False])
@pytest.mark.parametrize("node_left", [True, False])
async def test_every_delete_answer_echoes_its_own_command_id(deleted: bool, node_left: bool) -> None:
    """DAH-6531 with DAH-7216/DAH-7723: any answer to a delete, node-left or plain, carries that send's own
    command_id, so a plain delete's answer can never match the node-left delete the backend waits on."""
    client = _client(_redis_service())
    client.lock = asyncio.Lock()
    client.get_miner_axon_info = AsyncMock(return_value=MagicMock(ip="1.2.3.4", port=8000))
    ids = {"pod_id": "pod-1", "miner_hotkey": "miner-hk", "executor_id": "exec-1"}
    client.container_service.handle_container = AsyncMock(
        return_value=ContainerDeleted(**ids) if deleted else FailedContainerRequest(**ids, msg="not the node left")
    )
    fields = {**ids, "container_name": "", "command_id": "cmd-1"}
    request = (
        ContainerDeleteOnNodeLeftRequest(**fields, create_command_id="c")
        if node_left
        else ContainerDeleteRequest(**fields)
    )

    await client._drive_miner_job(request)

    assert [m.command_id for m in client.message_queue] == ["cmd-1"]


@pytest.mark.asyncio
async def test_a_creates_result_is_queued_only_once_it_left_the_in_flight_registry() -> None:
    """The backend answers a late create from the node a pod left with a delete there, which a create of the pod still
    registered on that node refuses: its record retirement alone left it registered past its result."""
    from services.docker_service import inflight_creates

    client = _client(_redis_service())
    client.lock = asyncio.Lock()
    client.get_miner_axon_info = AsyncMock(return_value=MagicMock(ip="1.2.3.4", port=8000))
    ids = {"pod_id": "pod-1", "miner_hotkey": "miner-hk", "executor_id": "exec-1"}
    client.container_service.handle_container = AsyncMock(return_value=FailedContainerRequest(**ids, msg="late"))
    at_retirement: list[tuple[int, bool]] = []
    retire = client._retire_backend_create_record

    async def retiring(pod_id: str, create_id: str) -> None:
        at_retirement.append((len(client.message_queue), inflight_creates.is_running("pod-1", ("miner-hk", "exec-1"))))
        await retire(pod_id, create_id)

    client._retire_backend_create_record = retiring

    await client._run_miner_job(_create_request())

    assert at_retirement == [(0, True)]
    assert [m.msg for m in client.message_queue] == ["late"]
    assert not inflight_creates.is_running("pod-1", ("miner-hk", "exec-1"))


@pytest.mark.asyncio
async def test_a_command_is_stored_finished_after_its_create_left_the_registry_and_before_its_result_is_queued(
    monkeypatch,
) -> None:
    """A duplicate of the create replays the finished state, so it is stored only once the create left the registry;
    and before the result can be sent, so a restart after the send never runs the create again."""
    from services.docker_service import inflight_creates

    redis_service = _redis_service()
    client = _client(redis_service)
    client.lock = asyncio.Lock()
    client.get_miner_axon_info = AsyncMock(return_value=MagicMock(ip="1.2.3.4", port=8000))
    ids = {"pod_id": "pod-1", "miner_hotkey": "miner-hk", "executor_id": "exec-1"}
    client.container_service.handle_container = AsyncMock(return_value=FailedContainerRequest(**ids, msg="late"))
    at_finish: list[tuple[int, bool]] = []

    async def finishing(command_id: str, claim: str, value: str, ttl: int) -> None:
        at_finish.append((len(client.message_queue), inflight_creates.is_running("pod-1", ("miner-hk", "exec-1"))))

    monkeypatch.setattr(redis_service, "update_backend_command", finishing)
    monkeypatch.setattr(redis_service, "accept_create_dispatch", AsyncMock())
    monkeypatch.setattr("clients.compute_client.CREATE_DISPATCH_RECORD_RETRY_DELAYS", (0,))
    request = _create_request()

    await client._accept_then_drive(request, 1, client.miner_driver(request))

    assert at_finish == [(0, False)]
    assert [m.msg for m in client.message_queue] == ["late"]


@pytest.mark.asyncio
async def test_a_create_whose_container_runs_is_not_resumed_after_a_restart() -> None:
    # it ended, but its record removal failed; a re-run would replace the running container by name
    redis_service = _redis_service()
    await redis_service.add_inflight_backend_create("pod-1", "miner-hk", "exec-1", WorkloadKind.FILLER)
    await redis_service.hset(
        "rented_machines_prefix", "1.2.3.4:22", json.dumps({"containers": [{"name": "pod_pod-1", "pod_id": "pod-1"}]})
    )
    client = _client(redis_service)

    await client.fail_creates_cut_off_by_restart()

    assert client.miner_drivers.empty()
    assert client.message_queue == []
    assert client.resumed_creates_report.pod_ids == []
    assert await redis_service.inflight_backend_creates() == {}


@pytest.mark.asyncio
async def test_a_record_older_than_the_longest_create_is_dropped_not_resumed() -> None:
    # its removal failed long ago; the pod may be running now, and a re-run would replace its container by name
    redis_service = _redis_service()
    # Even explicit resume intent expires.
    await redis_service.add_inflight_backend_create("pod-1", "miner-hk", "exec-1", WorkloadKind.CUSTOMER_RENTAL)
    stale = (await redis_service.inflight_backend_creates())["pod-1"][0]
    stale.resume_on_restart = True
    stale.started_at_unix_seconds -= INFLIGHT_CREATE_MAX_AGE_SECONDS + 1
    await redis_service.redis.hset("inflight_backend_creates", "pod-1", stale.model_dump_json())
    client = _client(redis_service)

    await client.fail_creates_cut_off_by_restart()

    assert client.miner_drivers.empty()
    assert client.message_queue == []
    assert client.resumed_creates_report.pod_ids == []
    assert await redis_service.inflight_backend_creates() == {}


class _SocketFailingAfterAuth(_FakeSocket):
    async def send(self, raw: str) -> None:
        if self.sent:
            raise ConnectionError("socket closed")
        self.sent.append(raw)


@pytest.mark.asyncio
async def test_a_report_whose_send_fails_is_kept_for_the_next_socket() -> None:
    client = _client(_redis_service())
    client.keypair = None
    await client.fail_creates_cut_off_by_restart()

    auth = MagicMock(model_dump_json=lambda: "auth")
    with patch("clients.compute_client.AuthenticateRequest.from_keypair", return_value=auth):
        with pytest.raises(ConnectionError):
            await client.handle_connection(_SocketFailingAfterAuth())

    assert client.resumed_creates_report is not None


class _ReconnectedSocket:
    """a backend socket that accepts the auth and then closes"""

    def __init__(self) -> None:
        self.send = AsyncMock()

    async def recv(self) -> str:
        return Response(status="success").model_dump_json()

    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration


async def _create_and_send_container_created(redis_service: RedisService, command_id: str = "") -> ComputeClient:
    client = _client(redis_service)
    client.message_queue = OutgoingMessages()
    client.lock = asyncio.Lock()
    client.keypair = MagicMock()
    client.get_miner_axon_info = AsyncMock(return_value=MagicMock(ip="1.2.3.4", port=8000))

    async def handle_container(job_request: ContainerCreateRequest) -> ContainerCreated:
        await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-1", command_id=command_id)  # what the create does
        return ContainerCreated(
            miner_hotkey="miner-hk", executor_id="exec-1", pod_id="pod-1",
            container_name="c-1", volume_name="v-1", port_maps=[(22, 40022)], command_id=command_id,
        )

    client.container_service.handle_container = handle_container
    request = ContainerCreateRequest.model_construct(
        pod_id="pod-1", miner_hotkey="miner-hk", executor_id="exec-1", workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        command_id=command_id,
    )
    await client._drive_miner_job(request)
    # the send loop takes it off the queue and the socket accepts it; the backend then restarts (1012)
    client.message_queue.pop(0)
    return client


@pytest.mark.asyncio
async def test_a_container_created_lost_to_a_backend_reconnect_is_resent_once(monkeypatch) -> None:
    monkeypatch.setattr("clients.compute_client.AuthenticateRequest.from_keypair", lambda _: Response(status="success"))
    redis_service = _redis_service()
    client = await _create_and_send_container_created(redis_service)

    await client.handle_connection(_ReconnectedSocket())

    assert len(client.message_queue) == 1
    resent = client.message_queue[0]
    assert isinstance(resent, ContainerCreated)
    assert (resent.pod_id, resent.container_name, resent.port_maps) == ("pod-1", "c-1", [(22, 40022)])

    await client.handle_connection(_ReconnectedSocket())  # still queued: not doubled
    assert len(client.message_queue) == 1


@pytest.mark.asyncio
async def test_a_reconnect_while_a_create_holds_its_result_does_not_double_it() -> None:
    """A reconnect replay during the create's registry exit finds the held ContainerCreated and leaves it to the flush."""
    redis_service = _redis_service()
    client = await _create_and_send_container_created(redis_service)  # saves an unacked report for pod-1
    request = ContainerCreateRequest.model_construct(
        pod_id="pod-1", miner_hotkey="miner-hk", executor_id="exec-1", workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        command_id="",
    )

    async with client._create_result_after_registry():
        await client._drive_miner_job(request)  # held, not queued yet
        assert client.message_queue == []
        await client.resend_unacked_container_created()
        assert client.message_queue == []

    assert [type(m) for m in client.message_queue] == [ContainerCreated]


@pytest.mark.asyncio
async def test_the_rent_finished_receipt_stops_the_resend() -> None:
    redis_service = _redis_service()
    client = await _create_and_send_container_created(redis_service)

    await client._drive_miner_job(
        ExecutorRentFinishedRequest.model_construct(miner_hotkey="miner-hk", executor_id="exec-1", pod_id="pod-1")
    )
    await client.resend_unacked_container_created()

    assert client.message_queue == []
    assert await redis_service.unacked_container_created() == {}


@pytest.mark.asyncio
async def test_an_unanswered_container_created_is_dropped_once_its_pending_flag_is_gone() -> None:
    redis_service = _redis_service()
    client = await _create_and_send_container_created(redis_service)
    await redis_service.hdel("pending_pods_prefix", "miner-hk:exec-1")  # aged out / wiped on a validator start

    await client.resend_unacked_container_created()

    assert client.message_queue == []
    assert await redis_service.unacked_container_created() == {}


@pytest.mark.parametrize(
    ("saved_success", "pending", "replayed"),
    [
        # created, report unanswered: the startup sweep leaves it to the replay and does not list it
        (True, True, True),
        # no saved success: the create was cut off, listed for the backend to send again (DAH-5437)
        (False, True, False),
        # a saved success whose pending flag is gone is never replayed, so the create is listed
        (True, False, False),
    ],
)
@pytest.mark.asyncio
async def test_the_startup_sweep_leaves_a_saved_success_to_the_replay(saved_success, pending, replayed) -> None:
    redis_service = _redis_service()
    if saved_success:
        client = await _create_and_send_container_created(redis_service)
    else:
        client = _client(redis_service)
        client.message_queue = OutgoingMessages()
        client.lock = asyncio.Lock()
        await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-1")
    if not pending:
        await redis_service.hdel("pending_pods_prefix", "miner-hk:exec-1")
    await redis_service.add_inflight_backend_create(
        "pod-1", "miner-hk", "exec-1", WorkloadKind.CUSTOMER_RENTAL, resume_on_restart=True
    )

    await client.fail_creates_cut_off_by_restart()
    await client.resend_unacked_container_created()

    assert client.resumed_creates_report.pod_ids == ([] if replayed else ["pod-1"])
    assert [type(m) for m in client.message_queue] == ([ContainerCreated] if replayed else [])
    assert await redis_service.renting_in_progress("miner-hk", "exec-1", "pod-1") == replayed
    assert (await redis_service.unacked_container_created() != {}) == replayed
    if replayed:
        assert await redis_service.inflight_backend_creates() == {}


class _BackendSocket(_FakeSocket):
    """accepts the auth, then yields `frames` and closes"""

    def __init__(self, frames: list[str]) -> None:
        super().__init__()
        self.frames = list(frames)

    async def __anext__(self) -> str:
        if not self.frames:
            raise StopAsyncIteration
        return self.frames.pop(0)


def _receipt(create_command_id: str) -> str:
    return ExecutorRentFinishedRequest(
        miner_hotkey="miner-hk", executor_id="exec-1", pod_id="pod-1", create_command_id=create_command_id
    ).model_dump_json()


async def _client_with_a_replayed_success(command_id: str = "cmd-a") -> ComputeClient:
    redis_service = _redis_service()
    client = await _create_and_send_container_created(redis_service, command_id)
    await redis_service.add_inflight_backend_create("pod-1", "miner-hk", "exec-1", WorkloadKind.CUSTOMER_RENTAL)
    await client.fail_creates_cut_off_by_restart()
    client.handle_message = AsyncMock()
    client.ws = None
    return client


OTHER_FRAME = json.dumps({"message_type": "SomethingElse"})


@pytest.mark.parametrize(
    ("frames", "applied"),
    [
        # the backend applied the success and answered it: the report follows
        ([_receipt("cmd-a")], True),
        # a backend that sends receipts without ids
        ([_receipt("")], True),
        # other traffic is handled while the report waits; the report goes right after the receipt
        ([OTHER_FRAME, _receipt("cmd-a")], True),
        # its handler raised (the backend logs it and reads on): no receipt, so no report to fail the pod
        ([OTHER_FRAME], False),
        # a receipt for another dispatch of the pod does not answer this success
        ([_receipt("cmd-b")], False),
    ],
)
@pytest.mark.asyncio
async def test_the_resumed_creates_report_waits_for_the_receipt_of_each_replayed_success(frames, applied) -> None:
    client = await _client_with_a_replayed_success()
    socket = _BackendSocket(frames)

    auth = MagicMock(model_dump_json=lambda: "auth")
    with patch("clients.compute_client.AuthenticateRequest.from_keypair", return_value=auth):
        await client.handle_connection(socket)

    # the success went first, on the socket, not queued a second time
    assert socket.sent[0] == "auth"
    assert json.loads(socket.sent[1])["command_id"] == "cmd-a"
    assert client.message_queue == []
    # no wait holds other traffic back
    assert [c.args[0] for c in client.handle_message.await_args_list] == frames
    if applied:
        assert json.loads(socket.sent[2])["message_type"] == "ResumedCreatesReport"
        assert len(socket.sent) == 3
        assert client.resumed_creates_report is None
    else:
        # never sent without the receipt, however long it takes; the next socket replays and waits again
        assert len(socket.sent) == 2
        assert client.resumed_creates_report is not None


@pytest.mark.parametrize("took_a_create", [False, True])
@pytest.mark.asyncio
async def test_a_report_still_waiting_when_its_socket_closes(took_a_create) -> None:
    client = await _client_with_a_replayed_success()

    auth = MagicMock(model_dump_json=lambda: "auth")
    with patch("clients.compute_client.AuthenticateRequest.from_keypair", return_value=auth):
        await client.handle_connection(_BackendSocket([]))
        client.create_accepted_while_report_pending = took_a_create
        socket = _BackendSocket([_receipt("cmd-a")])
        await client.handle_connection(socket)

    if took_a_create:
        # the backend would fail that create as lost (sent before this socket authenticated): the report is dropped
        # and the success is replayed like any other unanswered one
        assert socket.sent == ["auth"]
        assert [type(m) for m in client.message_queue] == [ContainerCreated]
    else:
        assert [json.loads(m).get("message_type") for m in socket.sent[1:]] == ["ContainerCreated", "ResumedCreatesReport"]
    assert client.resumed_creates_report is None


@pytest.mark.parametrize(
    ("pending", "saved", "receipt", "pending_left", "saved_left"),
    [
        # the receipt answers the dispatch that is pending and saved
        (["cmd-a"], "cmd-a", "cmd-a", [], None),
        # a backend that sends no id: as before, everything for the pod goes
        (["cmd-a"], "cmd-a", "", [], None),
        # flags and a saved success written before ids: cleared by any receipt
        ([""], "", "cmd-a", [], None),
        # a late receipt for the first create while the reboot (cmd-b) is still running: the reboot keeps its flag
        (["cmd-a", "cmd-b"], "cmd-a", "cmd-a", ["cmd-b"], None),
        # ... and, once the reboot saved its success, that success too
        (["cmd-b"], "cmd-b", "cmd-a", ["cmd-b"], "cmd-b"),
    ],
)
@pytest.mark.asyncio
async def test_a_receipt_clears_only_the_pending_state_of_the_dispatch_it_names(
    pending, saved, receipt, pending_left, saved_left
) -> None:
    redis_service = _redis_service()
    for command_id in pending:
        await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-1", command_id=command_id)
    created = ContainerCreated(
        miner_hotkey="miner-hk", executor_id="exec-1", pod_id="pod-1",
        container_name="c-1", volume_name="v-1", port_maps=[(22, 40022)], command_id=saved,
    )
    await redis_service.add_unacked_container_created("pod-1", created.model_dump_json())
    client = _client(redis_service)
    client.get_miner_axon_info = AsyncMock(return_value=MagicMock(ip="1.2.3.4", port=8000))

    await client._drive_miner_job(
        ExecutorRentFinishedRequest(
            miner_hotkey="miner-hk", executor_id="exec-1", pod_id="pod-1", create_command_id=receipt
        )
    )

    left = await redis_service.get_pending_pods("miner-hk", "exec-1", max_age_seconds=None)
    assert [item.get("command_id", "") for item in left] == pending_left
    unacked = await redis_service.unacked_container_created()
    assert (json.loads(unacked["pod-1"])["command_id"] if unacked else None) == saved_left


@pytest.mark.parametrize(
    ("receipt", "pods_left"),
    [
        # bound: the create it names and a legacy kindless create go; a GPU op's mark (no command_id) stays
        ("cmd-a", ["pod-1:" + GPU_RESET_PENDING_KIND, "pod-1:" + GPU_CLOCKS_PENDING_KIND]),
        # a backend that sends no id: as before, everything for the pod goes
        ("", []),
    ],
)
@pytest.mark.asyncio
async def test_a_bound_receipt_keeps_the_gpu_op_marks_of_the_pod(receipt, pods_left) -> None:
    redis_service = _redis_service()
    await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-1", command_id="cmd-a")  # create
    await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-1")  # legacy create
    await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-1", kind=GPU_RESET_PENDING_KIND)
    await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-1", kind=GPU_CLOCKS_PENDING_KIND)

    await redis_service.remove_pending_pod("miner-hk", "exec-1", "pod-1", command_id=receipt)

    left = await redis_service.get_pending_pods("miner-hk", "exec-1", max_age_seconds=None)
    assert [f"{item['pod_id']}:{item.get('kind', '')}" for item in left] == pods_left


@pytest.mark.parametrize("write", ["add", "remove"])
@pytest.mark.asyncio
async def test_a_pending_write_never_loses_one_another_validator_made_after_its_read(write) -> None:
    server = FakeServer()
    redis_service, other = _redis_service(server), _redis_service(server)
    await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-a", command_id="cmd-a")
    pipeline = redis_service.redis.pipeline
    landed: list[bool] = []

    def pipeline_where_b_lands_after_the_read(*args, **kwargs):
        pipe = pipeline(*args, **kwargs)
        hget = pipe.hget

        async def read_then_b_adds(*hget_args):
            raw = await hget(*hget_args)
            if not landed:
                landed.append(True)
                await other.add_pending_pod("miner-hk", "exec-1", "pod-b", command_id="cmd-b")
            return raw

        pipe.hget = read_then_b_adds
        return pipe

    redis_service.redis.pipeline = pipeline_where_b_lands_after_the_read
    if write == "add":
        await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-c", command_id="cmd-c")
    else:
        await redis_service.remove_pending_pod("miner-hk", "exec-1", "pod-a", command_id="cmd-a")

    left = await redis_service.get_pending_pods("miner-hk", "exec-1", max_age_seconds=None)
    assert landed and [item["pod_id"] for item in left] == (["pod-a", "pod-b", "pod-c"] if write == "add" else ["pod-b"])


@pytest.mark.asyncio
async def test_a_retried_pending_write_never_puts_an_older_create_stamp_over_a_newer_one(monkeypatch) -> None:
    server = FakeServer()
    redis_service, other = _redis_service(server), _redis_service(server)
    clock = iter(range(100, 200))
    monkeypatch.setattr(redis_service_module.time, "time", lambda: next(clock))
    pipeline = redis_service.redis.pipeline
    landed: list = []

    def pipeline_where_b_lands_after_the_read(*args, **kwargs):
        pipe = pipeline(*args, **kwargs)
        hget = pipe.hget

        async def read_then_b_adds(*hget_args):
            raw = await hget(*hget_args)
            if not landed:
                landed.append(True)
                await other.add_pending_pod("miner-hk", "exec-1", "pod-b", command_id="cmd-b")
                landed.append(float(await other.redis.get(create_started_at_key("miner-hk", "exec-1"))))
            return raw

        pipe.hget = read_then_b_adds
        return pipe

    redis_service.redis.pipeline = pipeline_where_b_lands_after_the_read
    await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-a", command_id="cmd-a")

    # A started before B's create; its retry runs after B's EXEC, so it must not put an older stamp over B's
    stamp = float(await redis_service.redis.get(create_started_at_key("miner-hk", "exec-1")))
    assert len(landed) == 2 and stamp > landed[1]


@pytest.mark.parametrize("failing_read", ["unacked_container_created", "renting_in_progress"])
@pytest.mark.asyncio
async def test_a_redis_error_in_the_replay_keeps_the_report_for_the_next_socket(failing_read) -> None:
    # sent without the replay, the report would make the backend fail a create whose container exists
    redis_service = _redis_service()
    client = await _create_and_send_container_created(redis_service)
    await redis_service.add_inflight_backend_create("pod-1", "miner-hk", "exec-1", WorkloadKind.CUSTOMER_RENTAL)
    await client.fail_creates_cut_off_by_restart()
    setattr(redis_service, failing_read, AsyncMock(side_effect=ConnectionError("redis down")))
    socket = _FakeSocket()

    auth = MagicMock(model_dump_json=lambda: "auth")
    with patch("clients.compute_client.AuthenticateRequest.from_keypair", return_value=auth):
        with pytest.raises(ConnectionError):
            await client.handle_connection(socket)

    assert socket.sent == ["auth"]
    assert client.resumed_creates_report is not None


@pytest.mark.parametrize(("saved", "new_dispatch", "saved_left"), [("cmd-a", "cmd-b", None), ("cmd-b", "cmd-b", "cmd-b")])
@pytest.mark.asyncio
async def test_a_new_dispatch_of_the_pod_drops_the_success_saved_for_an_older_one(saved, new_dispatch, saved_left) -> None:
    # replayed while the reboot runs, the old success would complete the reboot with the old container's ports
    redis_service = _redis_service()
    created = ContainerCreated(
        miner_hotkey="miner-hk", executor_id="exec-1", pod_id="pod-1",
        container_name="c-1", volume_name="v-1", port_maps=[(22, 40022)], command_id=saved,
    )
    await redis_service.add_unacked_container_created("pod-1", created.model_dump_json())

    await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-1", command_id=new_dispatch)

    unacked = await redis_service.unacked_container_created()
    assert (json.loads(unacked["pod-1"])["command_id"] if unacked else None) == saved_left


@pytest.mark.asyncio
async def test_a_late_receipt_never_deletes_a_success_saved_after_its_check() -> None:
    redis_service = _redis_service()
    old, new = (
        ContainerCreated(
            miner_hotkey="miner-hk", executor_id="exec-1", pod_id="pod-1",
            container_name="c-1", volume_name="v-1", port_maps=[(22, port)], command_id=command_id,
        ).model_dump_json()
        for port, command_id in [(40022, "cmd-a"), (40023, "cmd-b")]
    )
    await redis_service.add_unacked_container_created("pod-1", old)
    read = redis_service.hget

    async def read_then_reboot_saves(key: str, field: str):
        saved = await read(key, field)
        await redis_service.add_unacked_container_created("pod-1", new)  # the reboot's success lands here
        return saved

    redis_service.hget = read_then_reboot_saves
    await redis_service.remove_pending_pod("miner-hk", "exec-1", "pod-1", command_id="cmd-a")

    assert (await redis_service.unacked_container_created())["pod-1"] == new


@pytest.mark.asyncio
async def test_the_replays_expiry_never_deletes_a_success_a_new_dispatch_saved_after_the_read() -> None:
    # A is read with no pending flag; reboot B writes its flag and success before the flag check returns
    redis_service = _redis_service()
    client = await _create_and_send_container_created(redis_service, "cmd-a")
    await redis_service.hdel("pending_pods_prefix", "miner-hk:exec-1")
    reboot = ContainerCreated(
        miner_hotkey="miner-hk", executor_id="exec-1", pod_id="pod-1",
        container_name="c-1", volume_name="v-1", port_maps=[(22, 40023)], command_id="cmd-b",
    ).model_dump_json()
    flag_check = redis_service.renting_in_progress

    async def flag_check_while_the_reboot_saves(*args) -> bool:
        pending = await flag_check(*args)
        await redis_service.add_unacked_container_created("pod-1", reboot)
        return pending

    redis_service.renting_in_progress = flag_check_while_the_reboot_saves
    await client.resend_unacked_container_created()

    assert (await redis_service.unacked_container_created())["pod-1"] == reboot


def _success(command_id: str, port: int = 40022) -> ContainerCreated:
    return ContainerCreated(
        miner_hotkey="miner-hk", executor_id="exec-1", pod_id="pod-1",
        container_name="c-1", volume_name="v-1", port_maps=[(22, port)], command_id=command_id,
    )


@pytest.mark.parametrize("b_executor", ["exec-1", "exec-2"])
@pytest.mark.parametrize("a_fails", ["before_b_saves", "after_b_saves"])
@pytest.mark.asyncio
async def test_an_older_dispatchs_create_failure_never_deletes_a_newer_dispatchs_success(b_executor, a_fails) -> None:
    """lium-io#1952: create_container's failure cleanups name their dispatch, so A's late failure leaves B alone"""
    redis_service = _redis_service()
    await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-1", command_id="cmd-a")
    await redis_service.add_pending_pod("miner-hk", b_executor, "pod-1", command_id="cmd-b")
    b_report = _success("cmd-b", 40023).model_copy(update={"executor_id": b_executor}).model_dump_json()

    async def b_saves() -> None:
        assert await redis_service.save_container_created_of_current_dispatch(
            "miner-hk", b_executor, "pod-1", "cmd-b", b_report
        )

    if a_fails == "after_b_saves":
        await b_saves()
    # what DockerService.create_container's failure cleanup does for A
    await redis_service.remove_pending_pod("miner-hk", "exec-1", "pod-1", command_id="cmd-a")
    if a_fails == "before_b_saves":
        await b_saves()

    assert (await redis_service.unacked_container_created())["pod-1"] == b_report
    left = await redis_service.get_pending_pods("miner-hk", b_executor, max_age_seconds=None)
    assert [item.get("command_id") for item in left if item["pod_id"] == "pod-1"] == ["cmd-b"]


@pytest.mark.asyncio
async def test_a_success_saved_after_an_older_dispatchs_mark_survives_its_supersession_cleanup() -> None:
    redis_service = _redis_service()
    update = redis_service._update_pending_pods
    b_report = _success("cmd-b", 40023).model_dump_json()
    landed: list[bool] = []

    async def mark_then_b_adds_and_saves(*args, **kwargs):
        await update(*args, **kwargs)
        if not landed:  # A's mark is published; B's create runs to its success before A's cleanup
            landed.append(True)
            await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-1", command_id="cmd-b")
            assert await redis_service.save_container_created_of_current_dispatch(
                "miner-hk", "exec-1", "pod-1", "cmd-b", b_report
            )

    redis_service._update_pending_pods = mark_then_b_adds_and_saves
    await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-1", command_id="cmd-a")

    assert landed and (await redis_service.unacked_container_created())["pod-1"] == b_report


@pytest.mark.asyncio
async def test_an_older_dispatch_delayed_before_its_mark_keeps_a_newer_ones_success_on_another_node() -> None:
    """lium-io#1952: the backend sent A then B; A pauses before its mark while B, on another node, saves its success.
    A's mark then neither drops B's report, nor does A's own late success replace it."""
    redis_service = _redis_service()
    await redis_service.accept_create_dispatch("pod-1", "cmd-a", 1)
    await redis_service.accept_create_dispatch("pod-1", "cmd-b", 2)
    await redis_service.accept_create_dispatch("pod-1", "cmd-a", 3)  # a redelivery of A does not make it current
    b_report = _success("cmd-b", 40023).model_copy(update={"executor_id": "exec-2"}).model_dump_json()
    await redis_service.add_pending_pod("miner-hk", "exec-2", "pod-1", command_id="cmd-b")
    assert await redis_service.save_container_created_of_current_dispatch(
        "miner-hk", "exec-2", "pod-1", "cmd-b", b_report
    )

    await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-1", command_id="cmd-a")
    assert not await redis_service.save_container_created_of_current_dispatch(
        "miner-hk", "exec-1", "pod-1", "cmd-a", _success("cmd-a").model_dump_json()
    )

    assert (await redis_service.unacked_container_created())["pod-1"] == b_report



@pytest.mark.parametrize("b_executor", ["exec-1", "exec-2"])
@pytest.mark.parametrize("marks", [("cmd-a", "cmd-b"), ("cmd-b", "cmd-a")])
@pytest.mark.asyncio
async def test_the_acceptance_order_not_the_last_mark_decides_whose_success_is_saved(b_executor, marks) -> None:
    """lium-io#1952: accepted A then B; whichever pending mark lands last (an overlapping create once the executor
    exclusion fails open), B's success is saved and A's is refused."""
    redis_service = _redis_service()
    await redis_service.accept_create_dispatch("pod-1", "cmd-a", 1)
    await redis_service.accept_create_dispatch("pod-1", "cmd-b", 2)
    executor = {"cmd-a": "exec-1", "cmd-b": b_executor}
    for command_id in marks:
        await redis_service.add_pending_pod("miner-hk", executor[command_id], "pod-1", command_id=command_id)
    b_report = _success("cmd-b", 40023).model_copy(update={"executor_id": b_executor}).model_dump_json()

    assert await redis_service.save_container_created_of_current_dispatch(
        "miner-hk", b_executor, "pod-1", "cmd-b", b_report
    )
    assert not await redis_service.save_container_created_of_current_dispatch(
        "miner-hk", "exec-1", "pod-1", "cmd-a", _success("cmd-a").model_dump_json()
    )
    assert (await redis_service.unacked_container_created())["pod-1"] == b_report


@pytest.mark.parametrize("redelivery_records", [True, False])
@pytest.mark.parametrize("retry_before_redelivery", [True, False])
@pytest.mark.asyncio
async def test_a_redelivered_create_keeps_its_first_acceptance_time(
    monkeypatch, redelivery_records, retry_before_redelivery
) -> None:
    """lium-io#1952: A's record fails, B is recorded, then A is redelivered. Whether the redelivery's record or A's own
    retry lands first, A is placed by its first arrival, so B stays the pod's current dispatch."""
    redis_service = _redis_service()
    client = _client(redis_service)
    real_accept = redis_service.accept_create_dispatch
    fail = {"cmd-a": 1 if redelivery_records else 2}

    async def flaky_accept(pod_id, command_id, accepted_ns, create, lead):
        if fail.get(command_id):
            fail[command_id] -= 1
            raise redis.exceptions.ConnectionError("down")
        await real_accept(pod_id, command_id, accepted_ns, create, lead)

    monkeypatch.setattr(redis_service, "accept_create_dispatch", flaky_accept)
    monkeypatch.setattr("clients.compute_client.CREATE_DISPATCH_RECORD_RETRY_DELAYS", (0,) * 6)
    client.miner_driver = AsyncMock()
    a = _create_request().model_copy(update={"command_id": "cmd-a"}).model_dump_json()
    await client.handle_message(a)
    first_a = await client.miner_drivers.get()
    await client.handle_message(_create_request().model_copy(update={"command_id": "cmd-b"}).model_dump_json())
    await client.miner_drivers.get()
    if retry_before_redelivery:
        await first_a
    await client.handle_message(a)
    redelivered = await client.miner_drivers.get()
    await asyncio.gather(first_a, redelivered)

    assert await redis_service.current_create_dispatch("pod-1") == "cmd-b"
    assert client.unrecorded_create_acceptances == {}

@pytest.mark.parametrize("reset_first", [True, False])
@pytest.mark.asyncio
async def test_a_waiting_reset_sees_only_a_reboot_the_backend_sent_after_it(reset_first) -> None:
    redis_service = _redis_service()
    client = _client(redis_service)
    all_accepted, superseded = asyncio.Event(), []

    async def drive(request):
        if isinstance(request, ResetPodGpuRequest):
            await all_accepted.wait()
            superseded.append(await redis_service.create_accepted_since("pod-1", command_accepted_ns.get()))

    client.miner_driver = drive
    reset = ResetPodGpuRequest(
        miner_hotkey="miner-hk", executor_id="exec-1", pod_id="pod-1", container_name="c", gpu_uuids=["GPU-1"],
        request_id="reset", command_id="reset", answer_until_receipt=True,
    )
    reboot = _create_request().model_copy(update={"command_id": "reboot"})
    for message in (reset, reboot) if reset_first else (reboot, reset):
        await client.handle_message(message.model_dump_json())
    all_accepted.set()
    await asyncio.gather(*[client.miner_drivers.get_nowait() for _ in range(2)])

    assert superseded == [reset_first]


@pytest.mark.asyncio
async def test_create_accepted_before_losing_lead_is_reported_for_resume():
    redis_service = _redis_service()
    old = _client(redis_service)
    request = _create_request()
    await redis_service.redis.set(CONNECTOR_LEAD_LOCK_KEY, "new-leader")
    new = _client(redis_service)
    new._lead_lock.local.token = "new-leader"
    new.keypair = None
    new.startup_create_scan_pending = True

    class HandoffSocket(_FakeSocket):
        async def recv(self):
            # Acceptance commits while the replacement is waiting for authentication.
            await old.handle_message(request.model_dump_json())
            await (await old.miner_drivers.get())
            return await super().recv()

    first, second = HandoffSocket(), _FakeSocket()
    auth = MagicMock(model_dump_json=lambda: "auth")
    with patch("clients.compute_client.AuthenticateRequest.from_keypair", return_value=auth):
        await new.handle_connection(first)
        await new.handle_connection(second)
    assert json.loads(first.sent[1])["pod_ids"] == [request.pod_id]
    assert second.sent == ["auth"]
    assert not new.message_queue


@pytest.mark.asyncio
async def test_the_receive_loop_records_each_create_as_the_pods_current_dispatch() -> None:
    redis_service = _redis_service()
    client = _client(redis_service)
    client.miner_driver = AsyncMock()
    for command_id in ("cmd-a", "cmd-b"):
        await client.handle_message(_create_request().model_copy(update={"command_id": command_id}).model_dump_json())

    assert await redis_service.current_create_dispatch(_create_request().pod_id) == "cmd-b"


@pytest.mark.asyncio
async def test_a_dispatch_whose_record_failed_runs_once_recorded_and_its_success_is_saved(monkeypatch) -> None:
    """lium-io#1952: B's acceptance record fails in the receive loop; its create waits, records with B's acceptance
    time once Redis is back, and only then runs, so B is current and its success is saved. A's record landing late
    (older acceptance) stays below B."""
    redis_service = _redis_service()
    client = _client(redis_service)
    await redis_service.accept_create_dispatch("pod-1", "cmd-a", 1)
    real_accept = redis_service.accept_create_dispatch
    failures = [redis.exceptions.ConnectionError("down")]

    async def flaky_accept(*args):
        if failures:
            raise failures.pop()
        await real_accept(*args)

    monkeypatch.setattr(redis_service, "accept_create_dispatch", flaky_accept)
    monkeypatch.setattr("clients.compute_client.CREATE_DISPATCH_RECORD_RETRY_DELAYS", (0,) * 6)
    ran: list[str] = []

    async def drive(job_request):
        ran.append(await redis_service.current_create_dispatch("pod-1"))

    client.miner_driver = drive
    await client.handle_message(_create_request().model_copy(update={"command_id": "cmd-b"}).model_dump_json())
    await (await client.miner_drivers.get())
    await real_accept("pod-1", "cmd-a", 1)  # a late redelivery of A's record

    assert ran == ["cmd-b"]
    assert await redis_service.save_container_created_of_current_dispatch(
        "miner-hk", "exec-1", "pod-1", "cmd-b", _success("cmd-b").model_dump_json()
    )


@pytest.mark.asyncio
async def test_a_create_whose_dispatch_never_records_does_not_run(monkeypatch) -> None:
    redis_service = _redis_service()
    client = _client(redis_service)
    monkeypatch.setattr(redis_service, "accept_create_dispatch", AsyncMock(side_effect=redis.exceptions.ConnectionError()))
    monkeypatch.setattr("clients.compute_client.CREATE_DISPATCH_RECORD_RETRY_DELAYS", (0,) * 6)
    client.miner_driver = AsyncMock()
    await client.handle_message(_create_request().model_dump_json())

    with pytest.raises(RuntimeError):
        await (await client.miner_drivers.get())
    client.miner_driver.assert_called_once()  # the coroutine is made, then closed unawaited
    client.miner_driver.assert_not_awaited()



@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["lookup", "ownership"])
async def test_delete_during_create_lookup_prevents_dispatch_and_replay(monkeypatch, phase):
    from services.docker_service import inflight_creates

    service = _redis_service()
    client = _client(service)
    client.lock = asyncio.Lock()
    client.message_queue = OutgoingMessages()
    client.container_service.container_error_reply.return_value = FailedContainerRequest(
        miner_hotkey="miner-hk", executor_id="exec-1", pod_id="pod-1", msg="deleted"
    )
    client._drive_miner_job = AsyncMock()
    request = _create_request()
    executor = ("miner-hk", "exec-1")
    monkeypatch.setattr("clients.compute_client.BACKEND_CREATE_TRACKING_RETRY_SECONDS", 0)
    check = service.holds_backend_command

    async def lookup(*args):
        if phase == "lookup":
            inflight_creates.cancel(request.pod_id, executor)
            raise TimeoutError
        return True

    async def ownership(*args):
        if phase == "ownership":
            inflight_creates.cancel(request.pod_id, executor)
        return await check(*args)

    service.accepted_reboot = AsyncMock(side_effect=lookup)
    service.holds_backend_command = ownership
    await asyncio.wait_for(client.miner_driver(request), 2)
    assert not inflight_creates.is_running(request.pod_id)
    await asyncio.wait_for(client.miner_driver(request), 2)
    assert [reply.command_id for reply in client.message_queue] == [request.command_id] * 2
    client.container_service.container_error_reply.assert_called_once()
    service.accepted_reboot.assert_awaited_once()
    client._drive_miner_job.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_delete_while_the_dispatch_is_being_recorded_cancels_the_create(monkeypatch) -> None:
    """lium-io#1952: a renter's delete that lands during the acceptance retries finds the create in flight and cancels
    it, so the create never runs after the pod was answered deleted."""
    from services.docker_service import inflight_creates

    redis_service = _redis_service()
    client = _client(redis_service)
    monkeypatch.setattr(redis_service, "accept_create_dispatch", AsyncMock(side_effect=redis.exceptions.ConnectionError()))
    monkeypatch.setattr("clients.compute_client.CREATE_DISPATCH_RECORD_RETRY_DELAYS", (5,) * 6)
    client.miner_driver = AsyncMock()
    await client.handle_message(_create_request().model_dump_json())
    task = await client.miner_drivers.get()
    await asyncio.sleep(0)

    assert inflight_creates.cancel("pod-1", ("miner-hk", "exec-1"))  # what the delete's teardown does first
    assert await asyncio.wait_for(task, 1) is None
    client.miner_driver.assert_not_awaited()
    assert not inflight_creates.is_running("pod-1")

@pytest.mark.parametrize(("queued", "after"), [(None, ["cmd-b"]), ("cmd-b", ["cmd-b"]), ("cmd-a", ["cmd-a", "cmd-b"])])
@pytest.mark.asyncio
async def test_only_the_same_dispatchs_queued_report_stands_in_for_the_replay(queued, after) -> None:
    redis_service = _redis_service()
    await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-1", command_id="cmd-b")
    await redis_service.add_unacked_container_created("pod-1", _success("cmd-b", 40023).model_dump_json())
    client = _client(redis_service)
    client.lock = asyncio.Lock()
    client.message_queue = [_success(queued)] if queued else []

    await client.resend_unacked_container_created()

    assert [m.command_id for m in client.message_queue] == after


def _fakeredis_service() -> RedisService:
    from fakeredis.aioredis import FakeRedis

    service = RedisService.__new__(RedisService)
    server = FakeServer()
    SyncFakeRedis(server=server).set(CONNECTOR_LEAD_LOCK_KEY, LEAD_TOKEN, ex=3600)
    service.redis = FakeRedis(server=server)
    service.lock = asyncio.Lock()
    return service


@pytest.mark.asyncio
async def test_a_restart_releases_the_lock_of_the_cut_off_create_by_its_create_id() -> None:
    redis_service = _fakeredis_service()
    token = renter_create_id.set("cut-off-create")
    try:
        assert await redis_service.executor_create_exclusion("exec-1", "pod-1").__aenter__()
    finally:
        renter_create_id.reset(token)
    await redis_service.add_inflight_backend_create(
        "pod-1", "miner-hk", "exec-1", WorkloadKind.FILLER, create_id="cut-off-create"
    )

    await _client(redis_service).fail_creates_cut_off_by_restart()

    assert await redis_service.executor_create_lock("exec-1").acquire(blocking=False)


@pytest.mark.asyncio
async def test_a_late_release_by_a_create_whose_lock_lapsed_keeps_the_retrys_lock() -> None:
    # create A outlives the TTL, the backend's retry B of the same pod takes the lock; A's release must not free it
    redis_service = _fakeredis_service()
    token = renter_create_id.set("create-a")
    create_a = redis_service.executor_create_exclusion("exec-1", "pod-1")
    assert await create_a.__aenter__()
    renter_create_id.reset(token)
    await redis_service.redis.delete("lock:executor-create:exec-1")  # A's TTL ran out
    token = renter_create_id.set("create-b")
    try:
        assert await redis_service.executor_create_exclusion("exec-1", "pod-1").__aenter__()
    finally:
        renter_create_id.reset(token)

    await create_a.__aexit__(None, None, None)

    assert not await redis_service.executor_create_lock("exec-1").acquire(blocking=False)


@pytest.mark.asyncio
async def test_a_restart_releases_the_create_lock_its_cut_off_create_held() -> None:
    redis_service = _fakeredis_service()
    # the dead connector's create took the executor's lock and never released it
    assert await redis_service.executor_create_exclusion("exec-1", "pod-1").__aenter__()
    await redis_service.add_inflight_backend_create("pod-1", "miner-hk", "exec-1", WorkloadKind.FILLER)

    await _client(redis_service).fail_creates_cut_off_by_restart()

    # the backend's re-send takes the lock at once instead of waiting out its TTL
    assert await redis_service.executor_create_lock("exec-1").acquire(blocking=False)


@pytest.mark.asyncio
@pytest.mark.parametrize("holder", ["probe", "other-pod", "same-pod-other-create"])
async def test_a_restart_keeps_a_create_lock_held_by_another_create(holder: str) -> None:
    redis_service = _fakeredis_service()
    lock = redis_service.executor_create_lock("exec-1")
    held_cm = None  # keep the exclusion referenced: once collected, its finally releases the lock
    if holder == "probe":
        assert await lock.acquire(blocking=False)
    elif holder == "other-pod":
        held_cm = redis_service.executor_create_exclusion("exec-1", "pod-2")
        assert await held_cm.__aenter__()
    else:
        token = renter_create_id.set("live-create")
        try:
            held_cm = redis_service.executor_create_exclusion("exec-1", "pod-1")
            assert await held_cm.__aenter__()
        finally:
            renter_create_id.reset(token)
    await redis_service.add_inflight_backend_create(
        "pod-1", "miner-hk", "exec-1", WorkloadKind.FILLER, create_id="cut-off-create"
    )

    await _client(redis_service).fail_creates_cut_off_by_restart()

    assert not await redis_service.executor_create_lock("exec-1").acquire(blocking=False)


@pytest.mark.asyncio
async def test_a_create_outliving_its_lock_ttl_cannot_release_the_re_sends_lock() -> None:
    redis_service = _fakeredis_service()
    key = "lock:executor-create:exec-1"
    slow = renter_create_id.set("slow-create")
    assert await redis_service.executor_create_exclusion("exec-1", "pod-1").__aenter__()
    renter_create_id.reset(slow)
    slow_token = await redis_service.redis.get(key)
    await redis_service.redis.delete(key)  # the TTL lapsed mid-create

    re_send = renter_create_id.set("re-send")  # every create execution has its own id
    assert await redis_service.executor_create_exclusion("exec-1", "pod-1").__aenter__()
    renter_create_id.reset(re_send)

    # Lock.release deletes only its own token, so the slow create's late release leaves the re-send's lock
    assert await redis_service.redis.get(key) != slow_token


@pytest.mark.asyncio
async def test_clearing_a_gpu_reset_mark_keeps_the_pods_create_and_its_saved_report() -> None:
    redis_service = _fakeredis_service()
    await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-1", command_id="cmd-1")
    await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-1", kind="gpu_reset")
    await redis_service.add_unacked_container_created("pod-1", '{"command_id": "cmd-1"}')

    await redis_service.remove_pending_pod("miner-hk", "exec-1", "pod-1", kind="gpu_reset")

    pending = await redis_service.get_pending_pods("miner-hk", "exec-1", max_age_seconds=None)
    assert [(item["pod_id"], item.get("kind")) for item in pending] == [("pod-1", None)]
    assert "pod-1" in await redis_service.unacked_container_created()


@pytest.mark.parametrize("first_done", ["a", "b"])
@pytest.mark.asyncio
async def test_a_late_success_of_an_older_dispatch_keeps_the_newer_ones_saved_report(first_done: str) -> None:
    # dispatches A then B overlap on one pod; B's frame is lost, so its saved report is the only way back
    redis_service = _redis_service()
    client = _client(redis_service)
    await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-1", command_id="cmd-a")
    await redis_service.add_pending_pod("miner-hk", "exec-1", "pod-1", command_id="cmd-b")
    created = {
        name: ContainerCreated(
            miner_hotkey="miner-hk", executor_id="exec-1", pod_id="pod-1",
            container_name="c-1", volume_name="v-1", port_maps=[(22, port)], command_id=f"cmd-{name}",
        )
        for name, port in [("a", 40022), ("b", 40023)]
    }

    for name in ([first_done, "b" if first_done == "a" else "a"]):
        await client._keep_until_rent_finished(created[name])

    assert json.loads((await redis_service.unacked_container_created())["pod-1"])["command_id"] == "cmd-b"


@pytest.mark.parametrize(
    ("holder", "create_id", "released"),
    [
        ("create:pod-1", "", True),  # a record with no create id: the bare token an older connector wrote
        ("create:pod-1:abc", "abc", True),
        ("create:pod-1:abc", "other", False),  # another create of the pod holds it
        ("create:pod-10", "", False),
        ("probe-token", "", False),
    ],
)
@pytest.mark.asyncio
async def test_a_restart_releases_only_the_cut_off_creates_own_lock(holder: str, create_id: str, released: bool) -> None:
    redis_service = _fakeredis_service()
    await redis_service.redis.set("lock:executor-create:exec-1", holder)

    await redis_service.release_cut_off_create_lock("exec-1", "pod-1", create_id, CONNECTOR_LEAD_LOCK_KEY, LEAD_TOKEN)

    assert (await redis_service.redis.get("lock:executor-create:exec-1") is None) == released


class _PipelineOnADownRedis:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def watch(self, *keys):
        raise redis.exceptions.ConnectionError("Redis is down")


@pytest.mark.asyncio
async def test_a_cut_off_create_lock_release_that_redis_fails_is_logged_not_raised() -> None:
    # the restart sweep goes on to the next create; the lock lapses at its TTL
    redis_service = _fakeredis_service()
    redis_service.redis.pipeline = lambda **_: _PipelineOnADownRedis()

    await redis_service.release_cut_off_create_lock("exec-1", "pod-1", "", CONNECTOR_LEAD_LOCK_KEY, LEAD_TOKEN)


def _draining_client(redis_service: RedisService) -> ComputeClient:
    client = _client(redis_service)
    client.lock = asyncio.Lock()
    client.draining = True  # past the rollout's SIGTERM
    client.miner_driver = MagicMock()
    client.container_service.container_error_reply = ContainerService.container_error_reply
    return client


async def _drain_message(client: ComputeClient, raw: str) -> None:
    """received during the drain, and the drain's tracked work for it run to its end"""
    await client.handle_message(raw)
    await asyncio.gather(*client.in_flight_drivers)


@pytest.mark.asyncio
async def test_a_create_received_during_the_drain_is_not_run_and_the_new_leader_resumes_it() -> None:
    """Started mid-drain, a create may outlast the drain and be cut. It goes to the in-flight create record instead,
    with no backend command claim, so the new leader's restart sweep asks the backend to send it again and that runs."""
    redis_service = _redis_service()
    client = _draining_client(redis_service)

    await _drain_message(client, _create_request().model_dump_json())

    client.miner_driver.assert_not_called()
    assert client.miner_drivers.empty() and client.message_queue == []
    assert not await redis_service.redis.keys("*cmd-1*")  # no backend command claim: the resend runs
    new_leader = _client(redis_service)
    await new_leader.fail_creates_cut_off_by_restart()
    assert new_leader.resumed_creates_report.pod_ids == ["pod-1"]


def _drain_delete() -> ContainerDeleteRequest:
    return ContainerDeleteRequest(
        miner_hotkey="miner-hk", executor_id="exec-1", pod_id="pod-1", container_name="c-1", command_id="cmd-d"
    )


@pytest.mark.asyncio
async def test_a_delete_received_during_the_drain_is_left_unanswered_so_no_retry_is_spent() -> None:
    """Any delete failure reply counts toward the backend's delete retries, so on its last attempt a delete that
    never ran would fail the pod. Left unanswered, the backend re-sends it to the new leader without counting it."""
    redis_service = _redis_service()
    client = _draining_client(redis_service)

    await _drain_message(client, _drain_delete().model_dump_json())

    client.miner_driver.assert_not_called()
    assert client.message_queue == []
    assert not await redis_service.redis.keys("*cmd-d*")  # no backend command claim: the resend runs


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["finished", "running"])
async def test_a_resent_delete_that_already_ran_replays_its_answer_during_the_drain(state: str) -> None:
    """A duplicate of a delete that finished replays its cached success; one still running is left to its run."""
    from services.redis_service import BACKEND_COMMAND_PREFIX, BackendCommand

    redis_service = _redis_service()
    deleted = ContainerDeleted(miner_hotkey="miner-hk", executor_id="exec-1", pod_id="pod-1")
    command = BackendCommand(state=state, owner="run-1", responses=[deleted.model_dump_json()] if state == "finished" else [])
    await redis_service.redis.set(f"{BACKEND_COMMAND_PREFIX}cmd-d", command.model_dump_json())
    client = _draining_client(redis_service)

    await _drain_message(client, _drain_delete().model_dump_json())

    client.miner_driver.assert_not_called()
    if state == "finished":
        [reply] = client.message_queue
        assert isinstance(reply, ContainerDeleted) and reply.command_id == "cmd-d"
    else:
        assert client.message_queue == []
    assert BackendCommand.model_validate_json(await redis_service.redis.get(f"{BACKEND_COMMAND_PREFIX}cmd-d")) == command


@pytest.mark.asyncio
async def test_a_reboot_of_a_running_pod_during_the_drain_is_answered_not_dropped_by_the_new_leader() -> None:
    """The new leader's restart sweep retires a running pod's create record with no reply, so a reboot recorded there
    would never be answered. It is refused as not started instead, and the backend's reboot can be retried."""
    from payload_models.payloads import FailedContainerErrorCodes, FailedContainerErrorTypes

    redis_service = _redis_service()
    await redis_service.hset(
        "rented_machines_prefix", "1.2.3.4:22", json.dumps({"containers": [{"name": "pod_pod-1", "pod_id": "pod-1"}]})
    )
    old_leader = _draining_client(redis_service)

    await _drain_message(old_leader, _create_request().model_dump_json())
    new_leader = _client(redis_service)
    await new_leader.fail_creates_cut_off_by_restart()

    old_leader.miner_driver.assert_not_called()
    [reply] = old_leader.message_queue + new_leader.message_queue
    assert isinstance(reply, FailedContainerRequest) and reply.pod_id == "pod-1" and reply.command_id == "cmd-1"
    assert reply.error_type == FailedContainerErrorTypes.ContainerCreationFailed
    assert reply.error_code == FailedContainerErrorCodes.ExceptionError
    assert await redis_service.inflight_backend_creates() == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("lead_lost", [False, True])
async def test_a_key_add_refused_unstarted_allows_a_later_removal(lead_lost) -> None:
    """NoSshKeys is the refusal the backend settles for that add only (nothing was run); any other failure holds the
    pod's key removals. The removal that follows runs on the new leader."""
    from payload_models.payloads import (
        AddSshPublicKeyRequest,
        FailedContainerErrorCodes,
        FailedContainerErrorTypes,
        RemoveSshPublicKeysRequest,
    )

    redis_service = _redis_service()
    client = _draining_client(redis_service)
    add = AddSshPublicKeyRequest(
        miner_hotkey="miner-hk", executor_id="exec-1", pod_id="pod-1", container_name="c-1",
        user_public_keys=["k"], command_id="cmd-add",
    )

    if lead_lost:
        await redis_service.redis.set(CONNECTOR_LEAD_LOCK_KEY, "other")
        await ComputeClient.miner_driver(client, add)
    else:
        await _drain_message(client, add.model_dump_json())

    client.miner_driver.assert_not_called()
    [reply] = client.message_queue
    assert reply.error_type == FailedContainerErrorTypes.AddSSkeyFailed
    assert reply.error_code == FailedContainerErrorCodes.NoSshKeys
    assert reply.command_id == "cmd-add"
    assert not await redis_service.redis.keys("*cmd-add*")
    remove = RemoveSshPublicKeysRequest(
        miner_hotkey="miner-hk", executor_id="exec-1", pod_id="pod-1", container_name="c-1",
        user_public_keys=["k"], command_id="cmd-rm",
    )
    new_leader = _draining_client(redis_service)
    new_leader.draining = False
    new_leader.miner_driver = AsyncMock()

    await new_leader.handle_message(remove.model_dump_json())

    new_leader.miner_driver.assert_called_once()
    assert new_leader.miner_driver.call_args.args[0].command_id == "cmd-rm"


@pytest.mark.asyncio
async def test_another_command_received_during_the_drain_is_answered_not_started() -> None:
    from payload_models.payloads import ContainerStopRequest, FailedContainerErrorCodes

    client = _draining_client(_redis_service())
    stop = ContainerStopRequest(miner_hotkey="miner-hk", executor_id="exec-1", pod_id="pod-1", container_name="c-1")

    await _drain_message(client, stop.model_dump_json())

    client.miner_driver.assert_not_called()
    [reply] = client.message_queue
    assert reply.error_code == FailedContainerErrorCodes.ExceptionError
    assert "nothing was changed" in reply.msg


@pytest.mark.asyncio
async def test_a_reboot_during_the_drain_with_a_stale_rental_cache_is_answered_not_resumed() -> None:
    """The backend resends only a PENDING create from the sweep's report and skips a rebooting pod, so a reboot the
    cache does not list yet would be recorded, resumed and never answered. Its request names the pod's kept volume:
    it is answered as not started, across the drain and the new leader's sweep."""
    from payload_models.payloads import FailedContainerErrorCodes

    redis_service = _redis_service()  # empty rental cache
    reboot = _create_request().model_copy(update={"local_volume": "volume_pod-1"})
    old_leader = _draining_client(redis_service)

    await _drain_message(old_leader, reboot.model_dump_json())
    new_leader = _client(redis_service)
    await new_leader.fail_creates_cut_off_by_restart()

    old_leader.miner_driver.assert_not_called()
    [reply] = old_leader.message_queue + new_leader.message_queue
    assert isinstance(reply, FailedContainerRequest) and reply.command_id == "cmd-1"
    assert reply.error_code == FailedContainerErrorCodes.ExceptionError
    assert new_leader.resumed_creates_report.pod_ids == []
    assert await redis_service.inflight_backend_creates() == {}


@pytest.mark.asyncio
async def test_an_unreadable_cached_answer_during_the_drain_is_not_run_again() -> None:
    from payload_models.payloads import FailedContainerErrorCodes
    from services.redis_service import BACKEND_COMMAND_PREFIX, BackendCommand

    redis_service = _redis_service()
    command = BackendCommand(state="finished", owner="run-1", responses=["not a reply"])
    await redis_service.redis.set(f"{BACKEND_COMMAND_PREFIX}cmd-d", command.model_dump_json())
    client = _draining_client(redis_service)
    client._run_miner_job = AsyncMock()

    await _drain_message(client, _drain_delete().model_dump_json())

    client._run_miner_job.assert_not_awaited()
    client.miner_driver.assert_not_called()
    [reply] = client.message_queue  # one definite answer; unanswered, the new leader would meet the same record
    assert reply.command_id == "cmd-d" and reply.error_code == FailedContainerErrorCodes.ExceptionError


def _same_id_retry(kind: str):
    from payload_models.payloads import AddSshPublicKeyRequest, ContainerStopRequest

    if kind == "create":
        return _create_request()
    if kind == "reboot":
        return _create_request().model_copy(update={"local_volume": "volume_pod-1"})
    if kind == "key add":
        return AddSshPublicKeyRequest(
            miner_hotkey="miner-hk", executor_id="exec-1", pod_id="pod-1", container_name="c-1",
            user_public_keys=["k"], command_id="cmd-1",
        )
    return ContainerStopRequest(
        miner_hotkey="miner-hk", executor_id="exec-1", pod_id="pod-1", container_name="c-1", command_id="cmd-1"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["create", "reboot", "key add", "stop"])
async def test_a_same_id_retry_whose_state_read_times_out_during_the_drain_leaves_the_answer_to_the_running_command(
    kind: str,
) -> None:
    """The original, same command id, started before the SIGTERM and still runs; the copy's state read times out.
    Only the running command answers: one reply in all, its own (a failure queued for the copy would reach the
    backend before its success), and the copy is never recorded for a resume."""
    redis_service = _redis_service()
    client = _draining_client(redis_service)
    release = asyncio.Event()
    success = MagicMock(name="the original's answer")

    async def original_run(job_request, *, reboot=False) -> None:
        await release.wait()
        async with client.lock:
            client.message_queue.append(success)

    client._run_miner_job = original_run
    client._note_accepted_command("cmd-1")  # as handle_message does when it accepts the original
    original = asyncio.create_task(ComputeClient.miner_driver(client, _same_id_retry(kind)))
    await asyncio.sleep(0)  # running, its claim taken
    redis_service.get_backend_command = AsyncMock(side_effect=redis.exceptions.TimeoutError("read timed out"))

    await _drain_message(client, _same_id_retry(kind).model_dump_json())
    release.set()
    await original

    client.miner_driver.assert_not_called()
    assert client.message_queue == [success]
    assert await redis_service.inflight_backend_creates() == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind, original, rental_lookup",
    [
        ("create", "still being accepted", "answers"),
        ("create", "still being accepted", "times out"),
        ("create", "answered before the read", "answers"),
        ("reboot", "still being accepted", "answers"),
        ("reboot", "answered before the read", "answers"),
        ("reboot", "answered during the read", "answers"),
    ],
)
async def test_a_same_id_copy_whose_state_read_times_out_during_the_drain_never_adds_to_the_original_answer(
    kind: str, original: str, rental_lookup: str
) -> None:
    """Accepted here before the SIGTERM, the original is answered by its own run only: whether no driver of it runs
    yet (its acceptance record still being written), or it answered before or while the copy's read was pending and
    its driver is gone. The copy gets no failure and is never listed for the backend to send again."""
    redis_service = _redis_service()
    client = _draining_client(redis_service)
    success = MagicMock(name="the original's answer")

    async def original_run(job_request, *, reboot=False) -> None:
        async with client.lock:
            client.message_queue.append(success)

    async def read_while_the_original_answers(command_id):
        await ComputeClient.miner_driver(client, _same_id_retry(kind))
        raise redis.exceptions.TimeoutError("read timed out")

    client._run_miner_job = original_run
    client._note_accepted_command("cmd-1")  # as handle_message does when it accepts the original
    if original == "answered before the read":
        await ComputeClient.miner_driver(client, _same_id_retry(kind))
    redis_service.get_backend_command = (
        read_while_the_original_answers
        if original == "answered during the read"
        else AsyncMock(side_effect=redis.exceptions.TimeoutError("read timed out"))
    )
    if rental_lookup == "times out":
        redis_service.rented_pod_ids = AsyncMock(side_effect=redis.exceptions.TimeoutError("read timed out"))

    await _drain_message(client, _same_id_retry(kind).model_dump_json())
    if original == "still being accepted":
        await ComputeClient.miner_driver(client, _same_id_retry(kind))

    client.miner_driver.assert_not_called()
    assert client.message_queue == [success]
    assert await redis_service.inflight_backend_creates() == {}


@pytest.mark.asyncio
async def test_a_command_is_recorded_as_accepted_before_its_acceptance_record_is_written() -> None:
    """The acceptance write may retry for a while before the driver starts; a copy arriving then must already
    find the command accepted here."""
    client = _client(_redis_service())
    client.lock = asyncio.Lock()
    client.draining = False
    client.miner_driver = AsyncMock()
    seen: list[bool] = []

    async def accept(job_request, accepted_ns) -> bool:
        seen.append("cmd-1" in client.accepted_command_ids)
        return True

    client._accept_create_dispatch = accept

    await client.handle_message(_create_request().model_dump_json())
    await asyncio.gather(*client.in_flight_drivers)

    assert seen == [True]


def test_accepted_command_ids_are_kept_only_as_long_as_their_answer(monkeypatch) -> None:
    from clients import compute_client

    client = _client(_redis_service())
    now = [1000.0]
    monkeypatch.setattr(compute_client.time, "monotonic", lambda: now[0])
    ttl = compute_client.settings.BACKEND_COMMAND_ANSWER_TTL_SECONDS
    client._note_accepted_command("old")
    client._note_accepted_command("long build")
    client._end_accepted_command("old")
    now[0] += ttl + 1
    client._note_accepted_command("new")

    assert list(client.accepted_command_ids) == ["long build", "new"]  # still running past the TTL: kept

    client._end_accepted_command("long build")
    now[0] += ttl - 1
    client._note_accepted_command("newer")
    assert "long build" in client.accepted_command_ids  # its answer still lives
    now[0] += 2
    client._note_accepted_command("newest")
    assert "long build" not in client.accepted_command_ids


def test_a_copy_that_ends_first_does_not_end_the_record_of_a_run_still_going(monkeypatch) -> None:
    from clients import compute_client

    client = _client(_redis_service())
    now = [1000.0]
    monkeypatch.setattr(compute_client.time, "monotonic", lambda: now[0])
    client._note_accepted_command("cmd-1")
    client._note_accepted_command("cmd-1")  # a resend while the original runs
    client._end_accepted_command("cmd-1")
    now[0] += compute_client.settings.BACKEND_COMMAND_ANSWER_TTL_SECONDS + 1
    client._note_accepted_command("other")

    assert "cmd-1" in client.accepted_command_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("dispatch_record", ["written", "never written"])
async def test_a_command_run_is_stamped_ended_when_its_driver_ends(monkeypatch, dispatch_record) -> None:
    """The end is stamped however the run ends, including the create given up because its dispatch was never recorded."""
    from clients import compute_client

    monkeypatch.setattr(compute_client, "CREATE_DISPATCH_RECORD_RETRY_DELAYS", ())
    client = _client(_redis_service())
    client.lock = asyncio.Lock()
    client.draining = False
    client.miner_driver = AsyncMock()
    client._accept_create_dispatch = AsyncMock(return_value=dispatch_record == "written")

    await client.handle_message(_create_request().model_dump_json())
    await asyncio.gather(*client.in_flight_drivers, return_exceptions=True)
    await asyncio.sleep(0)

    assert client.accepted_command_ids["cmd-1"][0] == 0


@pytest.mark.asyncio
async def test_a_message_cancelled_before_its_run_starts_leaves_a_record_that_prunes(monkeypatch) -> None:
    """A teardown during the acceptance write ends the command before any driver task exists."""
    from clients import compute_client

    now = [1000.0]
    monkeypatch.setattr(compute_client.time, "monotonic", lambda: now[0])
    client = _client(_redis_service())
    client.lock = asyncio.Lock()
    client.draining = False
    client.miner_driver = AsyncMock()
    entered = asyncio.Event()

    async def accept_never_answers(job_request, accepted_ns) -> bool:
        entered.set()
        await asyncio.Event().wait()

    client._accept_create_dispatch = accept_never_answers
    handling = asyncio.create_task(client.handle_message(_create_request().model_dump_json()))
    await entered.wait()
    handling.cancel()
    with pytest.raises(asyncio.CancelledError):
        await handling

    now[0] += compute_client.settings.BACKEND_COMMAND_ANSWER_TTL_SECONDS + 1
    client._note_accepted_command("other")
    assert "cmd-1" not in client.accepted_command_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["create", "reboot", "key add", "stop"])
async def test_a_first_delivery_whose_state_read_times_out_during_the_drain_is_carried_out_once_across_the_handoff(
    kind: str,
) -> None:
    """No driver of the command runs here (this leader keeps the lead through the drain, so none runs anywhere): the
    copy is a first delivery, and a dropped one is lost, since the backend never resends a reboot. It is handed back
    exactly once, across the drain and the new leader's sweep: a create is listed for the backend to send again, any
    other command gets one not-started reply."""
    from payload_models.payloads import FailedContainerErrorCodes

    redis_service = _redis_service()  # empty rental cache
    redis_service.get_backend_command = AsyncMock(side_effect=redis.exceptions.TimeoutError("read timed out"))
    old_leader = _draining_client(redis_service)

    await _drain_message(old_leader, _same_id_retry(kind).model_dump_json())
    new_leader = _client(redis_service)
    await new_leader.fail_creates_cut_off_by_restart()

    old_leader.miner_driver.assert_not_called()
    replies = old_leader.message_queue + new_leader.message_queue
    if kind == "create":
        assert replies == [] and new_leader.resumed_creates_report.pod_ids == ["pod-1"]
        return
    [reply] = replies
    assert "nothing was changed" in reply.msg
    assert kind == "stop" or reply.command_id == "cmd-1"  # a stop's failure carries no command_id, as before
    expected = FailedContainerErrorCodes.NoSshKeys if kind == "key add" else FailedContainerErrorCodes.ExceptionError
    assert reply.error_code == expected
    assert new_leader.resumed_creates_report.pod_ids == []
    assert await redis_service.inflight_backend_creates() == {}


@pytest.mark.asyncio
async def test_the_drain_waits_for_a_delayed_hand_back_write() -> None:
    """The drain ends when no tracked work is left; a hand-back write still in progress then must be part of it."""
    redis_service = _redis_service()
    write = redis_service.add_inflight_backend_create

    async def slow_write(*args, **kwargs):
        await asyncio.sleep(0.3)
        return await write(*args, **kwargs)

    redis_service.add_inflight_backend_create = slow_write
    client = _draining_client(redis_service)
    client.is_reply_being_sent = False
    loop = asyncio.get_running_loop()

    receiving = asyncio.create_task(client.handle_message(_create_request().model_dump_json()))
    await asyncio.sleep(0.05)  # the hand-back write is in progress
    await client._finish_in_flight_work(loop.time() + 3)

    assert "pod-1" in await redis_service.inflight_backend_creates()  # written before the exit
    await receiving


@pytest.mark.asyncio
async def test_duplicate_preclaim_is_cancellable_but_not_a_distinct_create():
    from services.docker_service import inflight_creates

    client = _client(_redis_service())
    request = _create_request()
    executor = ("miner-hk", "exec-1")
    release = asyncio.Event()
    entered = asyncio.Queue()

    async def waiting(req):
        entered.put_nowait(req.command_id)
        await release.wait()

    client._run_backend_command = waiting
    tasks = []
    try:
        for command, only in [("one", True), ("one", True), ("two", False)]:
            tasks.append(asyncio.create_task(client.miner_driver(request.model_copy(update={"command_id": command}))))
            assert await asyncio.wait_for(entered.get(), 2) == command
            assert inflight_creates.is_only_create(request.pod_id) is only
        assert inflight_creates.cancel(request.pod_id, executor)
    finally:
        release.set()
        await asyncio.gather(*tasks)
    assert not inflight_creates.is_running(request.pod_id)


@pytest.mark.asyncio
async def test_terminal_failure_retires_only_matching_accepted_create():
    service = _redis_service()
    client = _client(service)
    client.lock = asyncio.Lock()
    client.message_queue = OutgoingMessages()
    client.ws = object()
    client.send_model = AsyncMock()
    for create_id in ("create:cmd-1", "create:other"):
        await service.add_inflight_backend_create("pod-1", "miner-hk", "exec-1", WorkloadKind.FILLER, create_id)
    client.message_queue.append(FailedContainerRequest(
        miner_hotkey="miner-hk", executor_id="exec-1", pod_id="pod-1", command_id="cmd-1", msg="claim failed"
    ))
    sender = asyncio.create_task(client.handle_send_messages())
    try:
        assert await _settle(lambda: _sent_and_settled(client))
        assert _create_ids(await service.inflight_backend_creates(), "pod-1") == ["create:other"]
    finally:
        sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("pending", [True, False])
@pytest.mark.parametrize("cached, resume", [
    (None, True),
    ({}, False),
    ({"executor_id": "exec-1"}, False),
    ({"executor_id": "old-executor"}, True),
    ({"miner_hotkey": "other", "executor_id": "exec-1"}, True),
    ({"miner_hotkey": "miner-hk", "executor_id": "exec-1"}, False),
])
async def test_dispatch_intent_controls_restart_even_when_volume_suggests_otherwise(pending, cached, resume):
    service = _redis_service()
    if cached is not None:
        await service.hset(
            "rented_machines_prefix", "1.2.3.4:22",
            json.dumps({**cached, "containers": [{"name": "pod_pod-1", "pod_id": "pod-1"}]}),
        )
    request = _create_request().model_copy(update={
        "resume_on_restart": pending, "local_volume": "moved" if pending else None,
    })
    assert await _client(service)._accept_create_dispatch(request, time.time_ns())
    restarted = _client(service)
    await restarted.fail_creates_cut_off_by_restart()
    assert restarted.resumed_creates_report.pod_ids == (["pod-1"] if pending and resume else [])
    assert not restarted.message_queue
    if not pending:
        assert await service.accepted_reboot(request.pod_id, request.command_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("step", ["hget", "execute"])
async def test_restart_settlement_stops_if_lead_changes_before_exec(step):
    service = _redis_service()
    client = _client(service)
    reboot = _create_request().model_copy(update={"local_volume": "volume_pod-1"})
    assert await client._accept_create_dispatch(reboot, 1)
    await service.add_pending_pod("miner-hk", "exec-1", "pod-1", command_id=reboot.command_id)
    await service.add_inflight_backend_create("other", "miner-hk", "exec-2", WorkloadKind.FILLER)
    client._lead_lock.local.token = LEAD_TOKEN.encode()
    client._hand_back_lead = MagicMock()
    key = "lock:executor-create:exec-1"
    token = f"create:pod-1:reboot:{reboot.command_id}"
    if step == "execute":
        await service.redis.set(key, token)
    pipe = service.redis.pipeline()
    original = getattr(pipe, step)

    async def change_lead(*args, **kwargs):
        await service.redis.set(CONNECTOR_LEAD_LOCK_KEY, "next-connector")
        return await original(*args, **kwargs)

    with patch.object(service.redis, "pipeline", return_value=pipe), patch.object(pipe, step, change_lead):
        with pytest.raises(redis_service_module.ConnectorLeadLost):
            await client.fail_creates_cut_off_by_restart_until_done()

    client._hand_back_lead.assert_called_once()
    if step == "execute":
        assert await service.redis.get(key) == token
    assert await service.get_pending_pods("miner-hk", "exec-1")
    assert not client.message_queue
    assert client.resumed_creates_report is None
    [other] = (await service.inflight_backend_creates())["other"]
    assert other.resumes == 0
    assert "other" not in client.resume_by_pod_id


@pytest.mark.asyncio
@pytest.mark.parametrize("new_lead", ["successor", None])
@pytest.mark.parametrize("lost_after_check", [0, 1, 2, 3])
async def test_a_sweep_that_lost_the_lead_removes_nothing_of_the_new_leader(new_lead, lost_after_check):
    """0: lost before the sweep; else right after the check of the mark's, the saved report's or the ports' removal."""
    service = _redis_service()
    client = _client(service)
    client.draining = new_lead is None  # nobody leads: the lead keeper gave the lead up
    client._hand_back_lead = MagicMock()
    await service.add_inflight_backend_create("other", "miner-hk", "exec-1", WorkloadKind.FILLER, "create:cmd")

    async def hand_over():
        await service.redis.delete(CONNECTOR_LEAD_LOCK_KEY)
        if new_lead:
            await service.redis.set(CONNECTOR_LEAD_LOCK_KEY, new_lead)
        await service.add_pending_pod("miner-hk", "exec-1", "other")
        await service.record_pending_pod_ports("exec-1", [20003], 900, pod_id="other")
        await service.add_unacked_container_created("other", "fresh")

    check, checks = service._watch_connector_lead, 0

    async def check_then_hand_over(*args):
        nonlocal checks
        await check(*args)
        checks += 1
        if checks == lost_after_check:
            await hand_over()

    service._watch_connector_lead = check_then_hand_over
    if not lost_after_check:
        await hand_over()
    with pytest.raises(redis_service_module.ConnectorLeadLost):
        await client.fail_creates_cut_off_by_restart_until_done()

    client._hand_back_lead.assert_called_once()
    assert await service.renting_in_progress("miner-hk", "exec-1", "other")
    assert await service.pending_pod_ports("exec-1") == {20003}
    assert await service.unacked_container_created() == {"other": "fresh"}
    [record] = (await service.inflight_backend_creates())["other"]
    assert record.resumes == 0 and client.resumed_creates_report is None


@pytest.mark.asyncio
async def test_a_sweep_in_a_lapsed_lead_runs_again_once_it_is_retaken(monkeypatch):
    service = _redis_service()
    client = _client(service)
    client._hand_back_lead = MagicMock()
    await service.add_inflight_backend_create("other", "miner-hk", "exec-1", WorkloadKind.FILLER, "create:cmd")
    await service.redis.delete(CONNECTOR_LEAD_LOCK_KEY)
    waits = []

    async def retaken(delay):
        waits.append(delay)
        await service.redis.set(CONNECTOR_LEAD_LOCK_KEY, LEAD_TOKEN)

    monkeypatch.setattr("clients.compute_client.asyncio.sleep", retaken)
    await client.fail_creates_cut_off_by_restart_until_done()

    assert len(waits) == 1
    client._hand_back_lead.assert_not_called()
    assert client.resumed_creates_report.pod_ids == ["other"]


@pytest.mark.asyncio
@pytest.mark.parametrize("leads", [True, False])
async def test_a_sweep_retires_an_ended_creates_record_only_while_it_leads(leads):
    service = _redis_service()
    await service.add_inflight_backend_create("pod-1", "miner-hk", "exec-1", WorkloadKind.FILLER, "create:cmd")
    await service.hset("rented_machines_prefix", "1.2.3.4:22", json.dumps({
        "miner_hotkey": "miner-hk", "executor_id": "exec-1", "containers": [{"name": "pod_pod-1", "pod_id": "pod-1"}],
    }))
    sweep = _client(service).fail_creates_cut_off_by_restart()
    if leads:
        await sweep
    else:
        await service.redis.set(CONNECTOR_LEAD_LOCK_KEY, "successor")
        with pytest.raises(redis_service_module.ConnectorLeadLost):
            await sweep
    assert bool(await service.inflight_backend_creates()) is not leads


@pytest.mark.asyncio
@pytest.mark.parametrize("handoff", [False, True])
async def test_resume_cannot_restore_a_completed_create_or_write_after_handoff(handoff):
    service = _redis_service()
    client = _client(service)
    await service.add_inflight_backend_create("pod-1", "miner-hk", "exec-1", WorkloadKind.FILLER)

    async def after_read(*args):
        if handoff:
            await service.redis.set(CONNECTOR_LEAD_LOCK_KEY, "successor")
        else:
            await service.remove_inflight_backend_create("pod-1")

    service.release_cut_off_create_lock = after_read
    if handoff:
        with pytest.raises(redis_service_module.ConnectorLeadLost):
            await client.fail_creates_cut_off_by_restart()
        [record] = (await service.inflight_backend_creates())["pod-1"]
        assert record.resumes == 0
    else:
        await client.fail_creates_cut_off_by_restart()
        assert not await service.inflight_backend_creates()
        assert not client.resumed_creates_report.pod_ids
    assert not client.resume_by_pod_id


@pytest.mark.asyncio
@pytest.mark.parametrize("handoff", [False, True])
async def test_resume_recognizes_committed_exec_after_reply_loss(handoff):
    service = _redis_service()
    client = _client(service)
    await service.add_inflight_backend_create("pod-1", "miner-hk", "exec-1", WorkloadKind.FILLER)
    client.container_service.redis_service.remove_pending_pod = AsyncMock()
    service.release_cut_off_create_lock = AsyncMock()
    pipe = service.redis.pipeline()
    execute = pipe.execute

    calls = 0

    async def lose_reply():
        nonlocal calls
        calls += 1
        if calls == 2 and handoff:
            await service.redis.set(CONNECTOR_LEAD_LOCK_KEY, "successor")
        result = await execute()
        if calls == 1:
            raise redis.exceptions.WatchError("lost EXEC reply")
        return result

    with patch.object(service.redis, "pipeline", return_value=pipe), patch.object(pipe, "execute", lose_reply):
        if handoff:
            with pytest.raises(redis_service_module.ConnectorLeadLost):
                await client.fail_creates_cut_off_by_restart()
            assert client.resumed_creates_report is None
        else:
            await client.fail_creates_cut_off_by_restart()
            assert client.resumed_creates_report.pod_ids == ["pod-1"]
    [record] = (await service.inflight_backend_creates())["pod-1"]
    assert record.resumes == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("retry", [False, True])
async def test_dispatch_handoff_before_exec_leaves_no_record(monkeypatch, retry):
    service = _redis_service()
    client = _client(service)
    reboot = _create_request().model_copy(update={"local_volume": "volume_pod-1"})
    client._reply_drain_failure = AsyncMock()
    pipe = service.redis.pipeline()
    execute = pipe.execute

    monkeypatch.setattr("clients.compute_client.CREATE_DISPATCH_RECORD_RETRY_DELAYS", (0,))
    attempts = 0

    async def change_lead():
        nonlocal attempts
        attempts += 1
        if retry and attempts == 1:
            raise redis.exceptions.ConnectionError("down")
        await service.redis.set(CONNECTOR_LEAD_LOCK_KEY, "next-connector")
        return await execute()

    with patch.object(service.redis, "pipeline", return_value=pipe), patch.object(pipe, "execute", change_lead):
        await client.handle_message(reboot.model_dump_json())
        await (await client.miner_drivers.get())
    client._reply_drain_failure.assert_awaited_once()
    assert not await service.current_create_dispatch(reboot.pod_id)
    assert not await service.inflight_backend_creates()


@pytest.mark.asyncio
async def test_lost_lead_preserves_reboot_lock():
    service = _fakeredis_service()
    key = "lock:executor-create:exec-1"
    await service.redis.set(key, "create:pod-1:reboot:cmd")
    await service.redis.set(CONNECTOR_LEAD_LOCK_KEY, "successor")
    with pytest.raises(redis_service_module.ConnectorLeadLost):
        await service.release_cut_off_create_lock("exec-1", "pod-1", "reboot:cmd", CONNECTOR_LEAD_LOCK_KEY, LEAD_TOKEN)
    assert await service.redis.get(key) == b"create:pod-1:reboot:cmd"


@pytest.mark.asyncio
async def test_renewal_during_release_rechecks_the_lock():
    service = _fakeredis_service()
    key = "lock:executor-create:exec-1"
    await service.redis.set(key, "create:pod-1:cmd")
    pipe = service.redis.pipeline()
    execute = pipe.execute
    calls = 0

    async def renew_once():
        nonlocal calls
        calls += 1
        if calls == 1:
            await service.redis.set(CONNECTOR_LEAD_LOCK_KEY, LEAD_TOKEN, ex=6)
        return await execute()

    with patch.object(service.redis, "pipeline", return_value=pipe), patch.object(pipe, "execute", renew_once):
        await service.release_cut_off_create_lock("exec-1", "pod-1", "cmd", CONNECTOR_LEAD_LOCK_KEY, LEAD_TOKEN)
    assert calls == 2 and await service.redis.get(key) is None


@pytest.mark.asyncio
async def test_removing_a_sibling_keeps_the_rented_executor_key():
    service = _redis_service()
    executor = MagicMock(address="1.2.3.4", port=22, uuid="exec-1")
    await service.add_rented_pod(executor, "one", "pod_one", "miner-hk")
    await service.add_rented_pod(executor, "two", "pod_two", "miner-hk")
    await service.remove_rented_machine(executor, "pod_one")
    assert await service.rented_pod_executors() == {"two": {("miner-hk", "exec-1")}}


@pytest.mark.asyncio
@pytest.mark.parametrize(("sibling_hotkey", "sibling_executor"), [("other-hk", "exec-1"), ("miner-hk", "exec-2"), ("other-hk", "exec-2")])
async def test_a_sibling_rental_never_re_attributes_a_finished_create(sibling_hotkey, sibling_executor):
    service = _redis_service()
    await service.add_rented_pod(MagicMock(address="1.2.3.4", port=22, uuid="exec-1"), "pod-1", "pod_pod-1", "miner-hk")
    await service.add_rented_pod(
        MagicMock(address="1.2.3.4", port=22, uuid=sibling_executor), "pod-2", "pod_pod-2", sibling_hotkey
    )
    await service.add_inflight_backend_create(
        "pod-1", "miner-hk", "exec-1", WorkloadKind.CUSTOMER_RENTAL, resume_on_restart=True
    )
    client = _client(service)

    await client.fail_creates_cut_off_by_restart()

    assert (await service.rented_pod_executors())["pod-1"] == {("miner-hk", "exec-1")}
    assert client.resumed_creates_report.pod_ids == []
    assert "pod-1" not in client.resume_by_pod_id
    assert await service.inflight_backend_creates() == {}


@pytest.mark.asyncio
async def test_a_receipt_without_a_command_id_retires_only_the_finished_reboots_of_the_pod():
    service = _redis_service()
    for pod_id, command_id, completed in [
        ("pod-1", "cmd-1", True), ("pod-1", "cmd-2", True), ("pod-1", "cmd-3", False), ("pod-10", "cmd-4", True),
    ]:
        await _record_reboot(service, pod_id, command_id, completed=completed)

    await service.remove_pending_pod("miner-hk", "exec-1", "pod-1", created=True)

    assert not await service.accepted_reboot("pod-1", "cmd-1")
    assert not await service.accepted_reboot("pod-1", "cmd-2")
    assert await service.accepted_reboot("pod-1", "cmd-3")  # accepted, still running
    assert await service.accepted_reboot("pod-10", "cmd-4")
    client = _client(service)
    await client.fail_creates_cut_off_by_restart()
    assert client.resume_by_pod_id == {} and client.resumed_creates_report.pod_ids == []
    assert not client.message_queue


async def _record_reboot(service, pod_id, command_id, *, completed):
    record = InflightBackendCreate(
        miner_hotkey="miner-hk", executor_id="exec-1", workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        started_at_unix_seconds=int(time.time()), create_id=f"reboot:{command_id}", completed=completed,
    )
    await service.hset(
        redis_service_module.INFLIGHT_BACKEND_CREATES_KEY, f"{pod_id}|{record.create_id}", record.model_dump_json()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("other_completed", "saved", "cleared"),
    [
        (True, "cmd-2", True),  # cmd-1's success was replaced by the later reboot's: no receipt of its own comes
        (False, "cmd-2", False),  # cmd-1 still runs
        (True, "cmd-1", False),  # cmd-1's success is the saved one, still to be answered
    ],
)
async def test_a_receipt_clears_the_mark_of_a_finished_reboot_a_later_one_replaced(other_completed, saved, cleared):
    service = _redis_service()
    await _record_reboot(service, "pod-1", "cmd-1", completed=other_completed)
    await _record_reboot(service, "pod-1", "cmd-2", completed=True)
    for command_id in ("cmd-1", "cmd-2"):
        await service.add_pending_pod("miner-hk", "exec-1", "pod-1", command_id=command_id)
    await service.add_pending_pod("miner-hk", "exec-1", "pod-2", command_id="cmd-1")
    await service.add_unacked_container_created("pod-1", _success(saved).model_dump_json())

    await service.remove_pending_pod("miner-hk", "exec-1", "pod-1", command_id="cmd-2", created=True)

    left = [(m["pod_id"], m["command_id"]) for m in await service.get_pending_pods("miner-hk", "exec-1")]
    assert left == ([] if cleared else [("pod-1", "cmd-1")]) + [("pod-2", "cmd-1")]
    ctx = MagicMock(miner_hotkey="miner-hk", executor=MagicMock(uuid="exec-1"))
    ctx.services.redis = service
    async with _no_create_in_flight(ctx, "pod-1", "RUNNING") as clear:
        assert clear is cleared


@pytest.mark.asyncio
async def test_a_failure_kept_for_less_than_a_re_read_round_still_goes_out(monkeypatch):
    monkeypatch.setattr("clients.compute_client.settings.HOST_FAULT_FAILURE_RESEND_SECONDS", 1)
    service = _redis_service()
    client = _client(service)
    client.lock = asyncio.Lock()
    failure = FailedContainerRequest(
        pod_id="pod-1", miner_hotkey="miner-hk", executor_id="exec-1", command_id="cmd-w1",
        msg="kept", error_code=FailedContainerErrorCodes.ExecutorUnreachable,
    )
    reconcile = asyncio.create_task(client._reconcile_host_fault_failures(set()))
    try:
        await asyncio.sleep(0)
        await service.keep_host_fault_failure(failure.command_id, [failure.model_dump_json()])
        async with asyncio.timeout(3):
            while not client.message_queue:
                await asyncio.sleep(0.05)
    finally:
        reconcile.cancel()
    assert client.message_queue == [failure]


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["not json", json.dumps({"responses": ["x"]}), json.dumps({"at": 1, "responses": "x"})])
async def test_an_unreadable_kept_failure_never_holds_back_a_valid_one(bad):
    service = _redis_service()
    client = _client(service)
    client.lock = asyncio.Lock()
    failure = FailedContainerRequest(
        pod_id="pod-1", miner_hotkey="miner-hk", executor_id="exec-1", command_id="cmd-g1",
        msg="kept", error_code=FailedContainerErrorCodes.ExecutorUnreachable,
    )
    await service.hset(redis_service_module.HOST_FAULT_FAILURES_KEY, "cmd-bad", bad)
    await service.keep_host_fault_failure(failure.command_id, [failure.model_dump_json()])

    await client._resend_host_fault_failures(set())

    assert client.message_queue == [failure]
    assert await service.saved_command_failures("cmd-bad", 3600) == []
    assert list(await service.hgetall(redis_service_module.HOST_FAULT_FAILURES_KEY)) == ["cmd-g1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stale", ["not json", json.dumps({"at": 1, "responses": ["old"]})])
async def test_a_failure_kept_while_the_old_entry_is_dropped_stays_for_the_next_read(stale):
    service = _redis_service()
    await service.hset(redis_service_module.HOST_FAULT_FAILURES_KEY, "cmd-1", stale)
    read = service.hgetall

    async def saved_right_after_the_read(key):
        entries = await read(key)
        await service.keep_host_fault_failure("cmd-1", ["new"])
        return entries

    service.hgetall = saved_right_after_the_read
    assert await service.recent_host_fault_failures(3600) == []
    service.hgetall = read
    assert await service.recent_host_fault_failures(3600) == ["new"]


@pytest.mark.asyncio
@pytest.mark.parametrize("receipt", ["cmd-1", ""])
@pytest.mark.parametrize("saved_id", [["cmd-1"], {"id": "cmd-1"}, None])
async def test_a_receipt_clears_the_reboot_when_the_saved_success_has_no_usable_command_id(saved_id, receipt):
    service = _redis_service()
    await _record_reboot(service, "pod-1", "cmd-1", completed=True)
    await service.add_pending_pod("miner-hk", "exec-1", "pod-1", command_id="cmd-1")
    saved = {**_success("cmd-1").model_dump(mode="json"), "command_id": saved_id}
    await service.add_unacked_container_created("pod-1", json.dumps(saved))

    await service.remove_pending_pod("miner-hk", "exec-1", "pod-1", command_id=receipt, created=True)

    assert await service.get_pending_pods("miner-hk", "exec-1") == []
    assert not await service.accepted_reboot("pod-1", "cmd-1")
    assert await service.unacked_container_created() == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("saved_command", ["cmd-1", "older"])
async def test_reboot_success_after_startup_wipes_pending_mark(saved_command):
    service = _redis_service()
    client = _client(service)
    reboot = _create_request().model_copy(update={"local_volume": "volume_pod-1"})
    assert await client._accept_create_dispatch(reboot, 1)
    saved = _success(saved_command)
    await service.add_unacked_container_created("pod-1", saved.model_dump_json())
    await client.fail_creates_cut_off_by_restart()
    ws = AsyncMock()
    sent = await client.resend_unacked_container_created(ws)
    if saved_command == reboot.command_id:
        assert not client.message_queue
        assert sent == {"pod-1": saved_command}
        await service.hdel("pending_pods_prefix", "miner-hk:exec-1")
        client = _client(service)
        await client.fail_creates_cut_off_by_restart()
        assert not client.message_queue
        assert await client.resend_unacked_container_created(ws) == sent
        assert ws.send.await_count == 2
        await service.remove_pending_pod("miner-hk", "exec-1", "pod-1", command_id="old", created=True)
        assert await service.accepted_reboot("pod-1", saved_command)
        assert ContainerCreated.model_validate_json(ws.send.await_args.args[0]) == saved
        await service.remove_pending_pod("miner-hk", "exec-1", "pod-1", command_id=saved_command, created=True)
        assert not await service.accepted_reboot("pod-1", saved_command)
        assert not await client.resend_unacked_container_created(ws)
    else:
        assert not sent and not client.message_queue


@pytest.mark.asyncio
@pytest.mark.parametrize("late", [False, True])
async def test_reboot_recovers_saved_failure_before_claim_completion(late):
    service = _redis_service()
    client = _client(service)
    client.lock = asyncio.Lock()
    reboot = _create_request().model_copy(update={"local_volume": "volume_pod-1"})
    assert await client._accept_create_dispatch(reboot, 1)
    failure = FailedContainerRequest(
        pod_id="pod-1", miner_hotkey="miner-hk", executor_id="exec-1", command_id=reboot.command_id,
        msg="original", error_code=FailedContainerErrorCodes.ExecutorUnreachable,
    )
    if late:
        await client.fail_creates_cut_off_by_restart()
        assert not client.message_queue
    await service.keep_host_fault_failure(reboot.command_id, [failure.model_dump_json()])
    if not late:
        await client.fail_creates_cut_off_by_restart()
        assert client.message_queue == [failure]
    await client._resend_host_fault_failures()
    assert client.message_queue == [failure]


@pytest.mark.asyncio
async def test_a_failure_kept_after_the_socket_connected_goes_out_on_it_without_a_reconnect(monkeypatch):
    """F-287/F-291: a draining connector keeps a host-fault failure after the active socket's connect-time resend. The
    socket's next re-read of the kept record sends it once, with no reconnect or notification."""
    service = _redis_service()
    client = _client(service)
    client.lock = asyncio.Lock()
    early = FailedContainerRequest(
        pod_id="pod-0", miner_hotkey="miner-hk", executor_id="exec-0", command_id="reboot-0",
        msg="early", error_code=FailedContainerErrorCodes.ExecutorUnreachable,
    )
    late = early.model_copy(update={"pod_id": "pod-1", "executor_id": "exec-1", "command_id": "reboot-1", "msg": "late"})
    await service.keep_host_fault_failure(early.command_id, [early.model_dump_json()])
    sent: set[str] = set()
    await client._resend_host_fault_failures(sent)  # connect time
    assert client.message_queue == [early]
    client.message_queue.clear()  # sent on the socket

    await service.keep_host_fault_failure(late.command_id, [late.model_dump_json()])
    await client._resend_host_fault_failures(sent)  # reconcile round
    assert client.message_queue == [late]  # the early one is not sent again
    client.message_queue.clear()
    await client._resend_host_fault_failures(sent)  # next round
    assert client.message_queue == []

    async def only_late(max_age_seconds):  # the early record aged out of the kept window
        return [late.model_dump_json()]

    service.recent_host_fault_failures = only_late
    await client._resend_host_fault_failures(sent)
    assert sent == {late.model_dump_json()} and client.message_queue == []


@pytest.mark.asyncio
async def test_host_fault_reconcile_retries_after_a_failed_read(monkeypatch):
    """F-291: a failed re-read does not stop the loop; the next round reads again."""
    monkeypatch.setattr("clients.compute_client.HOST_FAULT_RECONCILE_SECONDS", 0)
    client = _client(_redis_service())
    rounds = []

    async def resend(sent):
        rounds.append(sent)
        if len(rounds) == 1:
            raise ConnectionError("redis down")
        if len(rounds) == 3:
            raise asyncio.CancelledError

    client._resend_host_fault_failures = resend
    sent: set[str] = set()
    with pytest.raises(asyncio.CancelledError):
        await client._reconcile_host_fault_failures(sent)
    assert len(rounds) == 3 and all(r is sent for r in rounds)

@pytest.mark.asyncio
@pytest.mark.parametrize("kept", [True, False])
async def test_reboot_send_retains_only_unacknowledged_success(kept):
    service = _redis_service()
    client = _client(service)
    reboot = _create_request().model_copy(update={"local_volume": "volume_pod-1"})
    assert await client._accept_create_dispatch(reboot, 1)
    saved = _success(reboot.command_id)
    if kept:
        await service.add_unacked_container_created("pod-1", saved.model_dump_json())
    client.message_queue = OutgoingMessages()
    client.message_queue.append(saved)
    client.lock = asyncio.Lock()
    client.ws = object()
    client.send_model = AsyncMock()
    with patch.object(client.message_queue.appended, "wait", side_effect=asyncio.CancelledError):
        with pytest.raises(asyncio.CancelledError):
            await client.handle_send_messages()
    client.send_model.assert_awaited_once()
    assert await _settle(_no_retirements)
    assert await service.accepted_reboot("pod-1", reboot.command_id) is kept


@pytest.mark.asyncio
async def test_completed_reboot_replays_after_marker_expiry_without_blocking_repair():
    service = _redis_service()
    client = _client(service)
    reboot = _create_request().model_copy(update={"local_volume": "volume_pod-1"})
    assert await client._accept_create_dispatch(reboot, 1)
    assert await service.backend_create_inflight("pod-1")
    saved = _success(reboot.command_id).model_dump_json()
    assert await service.save_container_created_of_current_dispatch(
        "miner-hk", "exec-1", "pod-1", reboot.command_id, saved
    )
    assert not await service.backend_create_inflight("pod-1")
    live = {"pod_id": "pod-1", "command_id": reboot.command_id, "time": int(time.time()) - 1700}
    await service.hset("pending_pods_prefix", "miner-hk:exec-1", json.dumps([live]))
    await client.fail_creates_cut_off_by_restart()
    assert await service.get_pending_pods("miner-hk", "exec-1") == [live]
    expired = {"pod_id": "pod-1", "command_id": reboot.command_id, "time": int(time.time()) - 1800}
    await service.hset("pending_pods_prefix", "miner-hk:exec-1", json.dumps([expired]))
    await client.fail_creates_cut_off_by_restart()
    assert not client.message_queue
    assert await client.resend_unacked_container_created(AsyncMock()) == {"pod-1": reboot.command_id}
    assert len(await service.get_pending_pods("miner-hk", "exec-1", None)) == 1
    assert await service.accepted_reboot("pod-1", reboot.command_id)
    await service.add_unacked_container_created("pod-1", _success("later").model_dump_json())
    assert not await service.backend_create_inflight("pod-1")


@pytest.mark.asyncio
@pytest.mark.parametrize("handoff", [False, True])
async def test_reboot_restore_checks_lead_at_commit_without_retrying_renewal(handoff):
    service = _redis_service()
    client = _client(service)
    reboot = _create_request().model_copy(update={"local_volume": "volume_pod-1"})
    assert await client._accept_create_dispatch(reboot, 1)
    saved = _success(reboot.command_id).model_dump_json()
    await service.add_unacked_container_created("pod-1", saved)
    pipe = service.redis.pipeline()
    execute = pipe.execute

    async def renew():
        if handoff:
            await service.redis.set(CONNECTOR_LEAD_LOCK_KEY, "next")
        else:
            await service.redis.pexpire(CONNECTOR_LEAD_LOCK_KEY, 30000)
        return await execute()

    with patch.object(service.redis, "pipeline", return_value=pipe), patch.object(pipe, "execute", side_effect=renew) as commit:
        if handoff:
            with pytest.raises(redis_service_module.ConnectorLeadLost):
                await client.fail_creates_cut_off_by_restart()
            assert not await service.get_pending_pods("miner-hk", "exec-1")
            assert await service.backend_create_inflight("pod-1")
        else:
            await client.fail_creates_cut_off_by_restart()
            assert await service.get_pending_pods("miner-hk", "exec-1")
        commit.assert_awaited_once()
