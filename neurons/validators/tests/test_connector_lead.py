import asyncio
import os
import signal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import redis.asyncio as aioredis
import redis.exceptions
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis

import clients.compute_client as compute_client
from clients.compute_client import ComputeClient
from services.docker_service import CONTAINER_STOP_GRACE_SECONDS


def _client(server: FakeServer) -> ComputeClient:
    client = ComputeClient.__new__(ComputeClient)
    client.logging_extra = {}
    client.miner_service = MagicMock()
    client.miner_service.redis_service.redis = FakeRedis(server=server)
    client.in_flight_drivers = set()
    client.is_reply_being_sent = False
    client.draining = False
    client._lead_lock = None
    client._lead_task = None
    client.message_queue = compute_client.OutgoingMessages()
    return client


@pytest.mark.asyncio
async def test_a_new_connector_waits_until_the_old_one_stops_leading(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(compute_client, "CONNECTOR_READY_FILE", str(tmp_path / "ready"))
    monkeypatch.setattr(compute_client, "CONNECTOR_LEAD_LOCK_TTL_SECONDS", 1)
    monkeypatch.setattr(compute_client, "LEAD_RENEWAL_INTERVAL_SECONDS", 1 / 3)
    # shortcut: fakeredis runs no Lua without lupa (not a dependency); renew with a plain PEXPIRE here
    monkeypatch.setattr(
        aioredis.lock.Lock,
        "reacquire",
        lambda self: self.redis.pexpire(self.name, int(self.timeout * 1000)),
    )
    server = FakeServer()
    old, new = _client(server), _client(server)

    await old.take_connector_lead()
    taking = asyncio.create_task(new.take_connector_lead())
    await asyncio.sleep(1.5)  # past the TTL: the old one's renewal keeps the lead
    assert not taking.done()
    assert (tmp_path / "ready").exists()  # the new pod is ready while it waits

    old._lead_task.cancel()  # the old pod is gone; its lead expires
    await asyncio.wait_for(taking, 3)
    new._lead_task.cancel()


@pytest.mark.asyncio
async def test_a_redis_error_while_taking_the_lead_unreadies_the_pod_and_retries(
    tmp_path, monkeypatch
) -> None:
    ready = tmp_path / "ready"
    monkeypatch.setattr(compute_client, "CONNECTOR_READY_FILE", str(ready))
    ready_while_failed = []
    real_unready = compute_client.mark_connector_unready

    def unready() -> None:
        real_unready()
        ready_while_failed.append(ready.exists())

    monkeypatch.setattr(compute_client, "mark_connector_unready", unready)
    attempts = []

    async def acquire(self, *args, **kwargs):
        attempts.append(ready.exists())
        if len(attempts) == 1:
            raise redis.exceptions.ConnectionError("failover")
        return True

    monkeypatch.setattr(aioredis.lock.Lock, "acquire", acquire)
    client = _client(FakeServer())

    await asyncio.wait_for(client.take_connector_lead(), 5)
    client._lead_task.cancel()

    assert attempts == [True, True]  # ready only while actually waiting on the lock
    assert ready_while_failed == [False]  # and not while the error is retried
    assert ready.exists()


@pytest.mark.asyncio
async def test_a_redis_error_while_taking_a_lost_lead_back_keeps_the_lead_task_running(monkeypatch) -> None:
    monkeypatch.setattr(compute_client, "LEAD_RENEWAL_INTERVAL_SECONDS", 0.01)
    retaken = asyncio.Event()
    acquires = []

    class Lock:
        async def reacquire(self):
            if not retaken.is_set():
                raise redis.exceptions.LockNotOwnedError("expired")

        async def acquire(self, blocking=True):
            acquires.append(blocking)
            if len(acquires) == 1:
                raise redis.exceptions.ConnectionError("failover")
            retaken.set()
            return True

    task = asyncio.create_task(_client(FakeServer())._keep_connector_lead(Lock()))
    await asyncio.wait_for(retaken.wait(), 2)
    await asyncio.sleep(0.05)
    assert not task.done()  # the error was retried, not the end of the renewal
    assert acquires == [False, False]
    task.cancel()


def test_an_unready_connector_has_no_ready_file(tmp_path, monkeypatch) -> None:
    ready = tmp_path / "ready"
    monkeypatch.setattr(compute_client, "CONNECTOR_READY_FILE", str(ready))
    ready.touch()
    compute_client.mark_connector_unready()
    assert not ready.exists()
    compute_client.mark_connector_unready()  # already gone: no error


def _no_lua_release(monkeypatch) -> None:
    # shortcut: fakeredis runs no Lua without lupa; release with a plain compare-and-delete here
    async def do_release(self, expected_token):
        if await self.redis.get(self.name) == expected_token:
            await self.redis.delete(self.name)

    monkeypatch.setattr(aioredis.lock.Lock, "do_release", do_release)


def _fake_exit(monkeypatch) -> tuple[asyncio.Event, list[int]]:
    exited = asyncio.Event()
    codes: list[int] = []

    def fake_exit(code):
        codes.append(code)
        exited.set()

    monkeypatch.setattr(compute_client.os, "_exit", fake_exit)
    return exited, codes


async def _sigterm(client: ComputeClient, exited: asyncio.Event, timeout: float) -> None:
    loop = asyncio.get_running_loop()
    client.exit_on_sigterm(loop)
    try:
        os.kill(os.getpid(), signal.SIGTERM)
        await asyncio.wait_for(exited.wait(), timeout)
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


@pytest.mark.asyncio
async def test_sigterm_releases_the_lead_and_exits_0(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(compute_client, "CONNECTOR_READY_FILE", str(tmp_path / "ready"))
    _no_lua_release(monkeypatch)
    exited, codes = _fake_exit(monkeypatch)
    server = FakeServer()
    client = _client(server)
    await client.take_connector_lead()

    await _sigterm(client, exited, 3)

    assert codes == [0]
    assert not await FakeRedis(server=server).exists(compute_client.CONNECTOR_LEAD_LOCK_KEY)  # the new pod leads now
    assert client._lead_task.cancelled() or client._lead_task.done()
    assert not (tmp_path / "ready").exists()


@pytest.mark.asyncio
async def test_sigterm_before_the_lead_is_taken_exits_0(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(compute_client, "CONNECTOR_READY_FILE", str(tmp_path / "ready"))
    exited, codes = _fake_exit(monkeypatch)
    client = _client(FakeServer())
    assert client._lead_lock is None and client._lead_task is None

    await _sigterm(client, exited, 3)

    assert codes == [0]


@pytest.mark.asyncio
async def test_sigterm_lets_in_flight_work_finish_while_still_leading(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(compute_client, "CONNECTOR_READY_FILE", str(tmp_path / "ready"))
    _no_lua_release(monkeypatch)
    exited, codes = _fake_exit(monkeypatch)
    server = FakeServer()
    client = _client(server)
    await client.take_connector_lead()
    lead_held_while_working = []
    release_work = asyncio.Event()

    async def create() -> None:
        await release_work.wait()
        lead_held_while_working.append(await FakeRedis(server=server).exists(compute_client.CONNECTOR_LEAD_LOCK_KEY))
        client.message_queue.append(MagicMock())  # its reply
        await asyncio.sleep(0.2)
        client.message_queue.pop()  # the send loop sent it

    client.track_in_flight_driver(asyncio.create_task(create()))
    asyncio.get_running_loop().call_later(0.5, release_work.set)

    await _sigterm(client, exited, 5)

    assert codes == [0]
    assert lead_held_while_working == [1]  # the new pod's restart sweep cannot resume this create while it runs
    assert not client.in_flight_drivers and not client.message_queue  # the create and its reply both done
    assert not await FakeRedis(server=server).exists(compute_client.CONNECTOR_LEAD_LOCK_KEY)  # released after


@pytest.mark.asyncio
async def test_sigterm_exits_at_the_drain_bound_when_work_hangs(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(compute_client, "CONNECTOR_READY_FILE", str(tmp_path / "ready"))
    monkeypatch.setattr(compute_client, "SIGTERM_DRAIN_SECONDS", 0.5)
    _no_lua_release(monkeypatch)
    exited, codes = _fake_exit(monkeypatch)
    client = _client(FakeServer())
    await client.take_connector_lead()
    hung = asyncio.create_task(asyncio.Event().wait())
    client.track_in_flight_driver(hung)

    await _sigterm(client, exited, 3)

    assert codes == [0]
    assert not hung.done()  # left for the exit, as the SIGKILL would
    hung.cancel()


@pytest.mark.asyncio
async def test_the_new_pod_leads_only_once_the_old_pods_drain_ends(tmp_path, monkeypatch) -> None:
    """The new leader's restart sweep resumes every recorded create; one the old pod still drives would then run
    twice, so the old pod keeps the lead until its drain ends."""
    monkeypatch.setattr(compute_client, "CONNECTOR_READY_FILE", str(tmp_path / "ready"))
    _no_lua_release(monkeypatch)
    exited, codes = _fake_exit(monkeypatch)
    server = FakeServer()
    old, new = _client(server), _client(server)
    await old.take_connector_lead()
    release_work = asyncio.Event()
    old.track_in_flight_driver(asyncio.create_task(release_work.wait()))
    old.exit_on_sigterm(asyncio.get_running_loop())
    try:
        os.kill(os.getpid(), signal.SIGTERM)
        await asyncio.sleep(0.3)  # the old pod drains, still leading
        taking = asyncio.create_task(new.take_connector_lead())
        await asyncio.sleep(1)
        assert not taking.done()  # leads only once the old pod's create is done
        release_work.set()
        await asyncio.wait_for(exited.wait(), 3)
        await asyncio.wait_for(taking, 3)
    finally:
        asyncio.get_running_loop().remove_signal_handler(signal.SIGTERM)
    new._lead_task.cancel()
    assert codes == [0]


@pytest.mark.asyncio
async def test_a_command_received_during_the_drain_is_run_and_waited_for() -> None:
    """The backend's only socket is this pod's until the new leader connects after the drain, so a command dropped
    here would stay unanswered (a create's rent PENDING for 30 min). It runs, and the drain waits for it."""
    client = _client(FakeServer())
    client.miner_drivers = asyncio.Queue()
    client.resumed_creates_report = None
    client.accepted_request_type = lambda: SimpleNamespace(parse=lambda raw: SimpleNamespace())
    ran = []

    async def driver() -> None:
        await asyncio.sleep(0.3)
        ran.append(1)

    client.miner_driver = lambda job_request: driver()
    first = asyncio.create_task(asyncio.sleep(0.1))
    client.track_in_flight_driver(first)  # seen at SIGTERM
    draining = asyncio.create_task(client._finish_in_flight_work(asyncio.get_running_loop().time() + 3))
    await asyncio.sleep(0.05)
    await client.handle_message('{"command": 1}')  # arrives mid-drain
    await draining
    assert client.miner_drivers.qsize() == 1
    assert ran == [1]  # the drain did not end before the later command finished


@pytest.mark.asyncio
async def test_the_drain_waits_for_a_reply_being_sent(tmp_path, monkeypatch) -> None:
    """The send loop pops a reply before its send ends: an empty queue is not a sent reply."""
    client = _client(FakeServer())
    client.lock = asyncio.Lock()
    client.ws = MagicMock()
    sent = []

    async def slow_send(model) -> None:
        await asyncio.sleep(0.5)
        sent.append(model)

    client.send_model = slow_send
    client.message_queue.append(MagicMock(failure_step=None))
    sender = asyncio.create_task(client.handle_send_messages())
    await asyncio.sleep(0.1)  # popped, in send
    assert not client.message_queue
    await client._finish_in_flight_work(asyncio.get_running_loop().time() + 3)
    sender.cancel()
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_a_driver_started_while_a_reply_is_sent_is_waited_for() -> None:
    """The drain checks the drivers again after the replies: one a command starts during a reply's send runs too."""
    client = _client(FakeServer())
    client.is_reply_being_sent = True
    ran = []

    async def driver() -> None:
        await asyncio.sleep(0.3)
        ran.append(1)

    def reply_sent_and_command_arrived() -> None:
        client.track_in_flight_driver(asyncio.create_task(driver()))
        client.is_reply_being_sent = False

    asyncio.get_running_loop().call_later(0.2, reply_sent_and_command_arrived)

    await client._finish_in_flight_work(asyncio.get_running_loop().time() + 3)

    assert ran == [1]


@pytest.mark.asyncio
async def test_the_drain_waits_for_a_key_removal_after_a_stop_retry(monkeypatch) -> None:
    """A stop retry's SSH key removal runs after its reply: an exit before it ends leaves the key on the node."""
    client = _client(FakeServer())
    removals: set[asyncio.Task] = set()
    monkeypatch.setattr(compute_client, "_KEY_REMOVALS_AFTER_STOP_RETRY", removals)
    removed = []

    async def remove_key() -> None:
        await asyncio.sleep(0.2)
        removed.append(1)

    removals.add(asyncio.create_task(remove_key()))

    await client._finish_in_flight_work(asyncio.get_running_loop().time() + 3)

    assert removed == [1]


def test_run_sh_execs_the_connector() -> None:
    """Without exec the shell is PID 1 and swallows the rollout's SIGTERM, so the kubelet SIGKILLs the pod."""
    run_sh = (Path(__file__).parents[1] / "run.sh").read_text()
    assert "exec pdm run src/connector.py" in run_sh
    assert "exec pdm run src/validator.py" in run_sh


def test_the_sigterm_drain_outlasts_a_delete_s_container_stop() -> None:
    # a normal pod delete is the 30 s stop grace plus the volume wipe; a shorter drain cuts it and the node stays DELETING
    assert compute_client.SIGTERM_DRAIN_SECONDS >= CONTAINER_STOP_GRACE_SECONDS + 15


@pytest.mark.asyncio
@pytest.mark.parametrize("request_type", [compute_client.BackupContainerRequest, compute_client.RestoreContainerRequest])
async def test_a_storage_operation_received_during_the_drain_is_left_for_the_new_leader(request_type) -> None:
    """DAH-7696: storage operations sent in the last seconds of a drain were cut mid-dispatch and sat until the stale
    sweep. The backend sends them again to the new leader, so the draining pod must not start them."""
    client = _client(FakeServer())
    client.miner_drivers = asyncio.Queue()
    client.resumed_creates_report = None
    client.accepted_request_type = lambda: SimpleNamespace(parse=lambda raw: request_type.model_construct())
    client.miner_driver = MagicMock()
    client.draining = True

    await client.handle_message('{"command": 1}')

    client.miner_driver.assert_not_called()
    assert not client.in_flight_drivers


@pytest.mark.asyncio
async def test_sigterm_marks_the_connector_draining(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(compute_client, "CONNECTOR_READY_FILE", str(tmp_path / "ready"))
    exited, _ = _fake_exit(monkeypatch)
    client = _client(FakeServer())

    await _sigterm(client, exited, 3)

    assert client.draining
