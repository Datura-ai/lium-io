import asyncio
import os
import signal
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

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
    client.accepted_command_ids = {}
    client.container_service = MagicMock()
    client.container_service.redis_service.redis = FakeRedis(server=server)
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
@pytest.mark.parametrize("successor_still_leads", [True, False])
async def test_a_stall_after_acquire_cannot_overwrite_the_last_leader(
    tmp_path, monkeypatch, successor_still_leads
) -> None:
    monkeypatch.setattr(compute_client, "CONNECTOR_READY_FILE", str(tmp_path / "ready"))
    client = _client(FakeServer())
    real_acquire = aioredis.lock.Lock.acquire
    tokens = []

    async def stall_once(lock):
        if tokens:
            assert await lock.redis.get(compute_client.CONNECTOR_LAST_LEAD_KEY) == b"successor"
            await lock.redis.delete(lock.name)  # the successor has gone, so the retry can lead
        await real_acquire(lock)
        tokens.append(lock.local.token)
        if len(tokens) == 1:
            # The lease lapsed and another connector led before the first acquire returned.
            await lock.redis.set(lock.name, "successor")
            await lock.redis.set(compute_client.CONNECTOR_LAST_LEAD_KEY, "successor")
            if not successor_still_leads:
                await lock.redis.delete(lock.name)
        return True

    monkeypatch.setattr(aioredis.lock.Lock, "acquire", stall_once)
    await asyncio.wait_for(client.take_connector_lead(), 3)
    client._lead_task.cancel()

    assert len(tokens) == 2
    assert await client._lead_lock.redis.get(compute_client.CONNECTOR_LAST_LEAD_KEY) == tokens[1]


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
    real_acquire = aioredis.lock.Lock.acquire

    async def acquire(self, *args, **kwargs):
        attempts.append(ready.exists())
        if len(attempts) == 1:
            raise redis.exceptions.ConnectionError("failover")
        return await real_acquire(self, *args, **kwargs)

    monkeypatch.setattr(aioredis.lock.Lock, "acquire", acquire)
    client = _client(FakeServer())

    await asyncio.wait_for(client.take_connector_lead(), 5)
    client._lead_task.cancel()

    assert attempts == [True, True]  # ready only while actually waiting on the lock
    assert ready_while_failed == [False]  # and not while the error is retried
    assert ready.exists()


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
async def test_a_running_driver_finishes_and_a_command_received_during_the_drain_is_not_started() -> None:
    """Started mid-drain, a command may outlast the drain and be cut with no reply (a delete's pod left DELETING); it
    is handed to the new leader instead (answered, never dropped), while the drivers already running finish."""
    client = _client(FakeServer())
    client.miner_drivers = asyncio.Queue()
    client.resumed_creates_report = None
    client.accepted_request_type = lambda: SimpleNamespace(parse=lambda raw: SimpleNamespace(command_id=""))
    client.miner_driver = MagicMock()
    client._hand_back_during_drain = AsyncMock()
    ran = []

    async def running() -> None:
        await asyncio.sleep(0.3)
        ran.append(1)

    client.track_in_flight_driver(asyncio.create_task(running()))  # seen at SIGTERM
    client.draining = True
    draining = asyncio.create_task(client._finish_in_flight_work(asyncio.get_running_loop().time() + 3))
    await asyncio.sleep(0.05)
    await client.handle_message('{"command": 1}')  # arrives mid-drain
    await draining
    assert ran == [1]  # the drain waited for the driver running at SIGTERM
    client.miner_driver.assert_not_called()
    client._hand_back_during_drain.assert_awaited_once()
    assert client.miner_drivers.empty()


async def _renewal_fails(how: str):
    if how == "hangs":
        await asyncio.Event().wait()
    if how == "lost":
        raise redis.exceptions.LockNotOwnedError("expired")
    raise redis.exceptions.ConnectionError("Redis down")


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["down", "lost", "hangs"])
async def test_a_lead_it_cannot_renew_takes_no_new_command_and_lets_the_running_one_finish_and_report(
    tmp_path, monkeypatch, how
) -> None:
    """A Redis outage longer than the lock's TTL lets another connector lead; a command reaching this one then must
    not run here too (it would run on two runners), while the one already running finishes and reports."""
    monkeypatch.setattr(compute_client, "CONNECTOR_READY_FILE", str(tmp_path / "ready"))
    monkeypatch.setattr(compute_client, "CONNECTOR_LEAD_LOCK_TTL_SECONDS", 1)
    monkeypatch.setattr(compute_client, "LEAD_RENEWAL_INTERVAL_SECONDS", 1 / 3)
    outage = asyncio.Event()

    async def reacquire(self):
        if outage.is_set():
            return await _renewal_fails(how)
        # shortcut: fakeredis runs no Lua without lupa (not a dependency); renew with a plain PEXPIRE here
        await self.redis.pexpire(self.name, int(self.timeout * 1000))

    async def do_release(self, expected_token):
        raise redis.exceptions.ConnectionError("Redis down")

    monkeypatch.setattr(aioredis.lock.Lock, "reacquire", reacquire)
    monkeypatch.setattr(aioredis.lock.Lock, "do_release", do_release)
    exited, codes = _fake_exit(monkeypatch)
    client = _client(FakeServer())
    client.container_service.redis_service.get_backend_command = AsyncMock(
        side_effect=redis.exceptions.ConnectionError("Redis down")
    )
    client.miner_drivers = asyncio.Queue()
    client.resumed_creates_report = None
    client.accepted_request_type = lambda: SimpleNamespace(parse=lambda raw: SimpleNamespace(command_id="cmd-new"))
    client._hand_back_during_drain = AsyncMock()
    client.miner_driver = MagicMock(side_effect=lambda job_request: asyncio.sleep(0))  # a run here
    await client.take_connector_lead()
    finish = asyncio.Event()
    reported = []

    async def running() -> None:
        await finish.wait()
        client.message_queue.append(MagicMock())  # its reply
        await asyncio.sleep(0.1)
        reported.append(client.message_queue.pop())  # the send loop sent it

    client.track_in_flight_driver(asyncio.create_task(running()))
    outage.set()
    await asyncio.sleep(1.5)  # longer than the lock's TTL: another connector may lead by now
    await client.handle_message('{"command": 1}')  # a new command reaches the old process

    client.miner_driver.assert_not_called()  # no run here
    assert client.miner_drivers.empty()
    assert not exited.is_set()  # the running command is not cut
    finish.set()
    await asyncio.wait_for(exited.wait(), 3)
    assert len(reported) == 1 and not client.message_queue  # it finished and reported
    client._hand_back_during_drain.assert_awaited_once_with(SimpleNamespace(command_id="cmd-new"))
    # a fault, not a clean stop: an on-failure restart brings the connector back once Redis is back
    assert codes == [compute_client.LEAD_LOST_EXIT_CODE] and codes[0] != 0


@pytest.mark.asyncio
@pytest.mark.parametrize("another_led", [False, True])
async def test_a_lead_that_lapsed_during_a_slow_loop_is_kept_only_if_nobody_led_meanwhile(
    tmp_path, monkeypatch, another_led
) -> None:
    """A chain redial slows the loop past the lease; the restart that followed stopped rents for up to two minutes.
    A connector that led and died during the stall leaves commands only a restart's sweep settles."""
    monkeypatch.setattr(compute_client, "CONNECTOR_READY_FILE", str(tmp_path / "ready"))
    monkeypatch.setattr(compute_client, "CONNECTOR_LEAD_LOCK_TTL_SECONDS", 1)
    monkeypatch.setattr(compute_client, "LEAD_RENEWAL_INTERVAL_SECONDS", 1 / 3)

    async def reacquire(self):
        # shortcut: fakeredis runs no Lua without lupa (not a dependency); compare the token, then a plain PEXPIRE
        if await self.redis.get(self.name) != self.local.token:
            raise redis.exceptions.LockNotOwnedError("expired")
        await self.redis.pexpire(self.name, int(self.timeout * 1000))

    monkeypatch.setattr(aioredis.lock.Lock, "reacquire", reacquire)
    server = FakeServer()
    client = _client(server)
    await client.take_connector_lead()
    token = client._lead_lock.local.token
    await asyncio.sleep(0.1)

    if another_led:
        monkeypatch.setattr(client, "_hand_back_lead", MagicMock())
        await FakeRedis(server=server).set(compute_client.CONNECTOR_LAST_LEAD_KEY, "another connector")
    time.sleep(1.5)  # noqa: ASYNC251 - the loop stalls past the lease
    if another_led:
        await asyncio.wait_for(client._lead_task, 3)
        client._hand_back_lead.assert_called_once()
        assert await FakeRedis(server=server).get(compute_client.CONNECTOR_LEAD_LOCK_KEY) is None
        return
    await asyncio.sleep(0.5)

    assert not client.draining and not client._lead_task.done()
    assert await FakeRedis(server=server).get(compute_client.CONNECTOR_LEAD_LOCK_KEY) == token
    client._lead_task.cancel()


@pytest.mark.asyncio
async def test_a_loop_stall_during_the_renewal_keeps_the_lead(tmp_path, monkeypatch) -> None:
    """Redis renewed the lock, but the loop stalled past the renewal's timeout before it read the answer."""
    monkeypatch.setattr(compute_client, "CONNECTOR_READY_FILE", str(tmp_path / "ready"))
    monkeypatch.setattr(compute_client, "CONNECTOR_LEAD_LOCK_TTL_SECONDS", 1)
    monkeypatch.setattr(compute_client, "LEAD_RENEWAL_INTERVAL_SECONDS", 1 / 3)
    renewals = []

    async def reacquire(self):
        renewals.append(1)
        await self.redis.pexpire(self.name, int(self.timeout * 1000))
        if len(renewals) == 1:
            time.sleep(0.8)  # noqa: ASYNC251 - the loop stalls past the timeout, within the lease
            await asyncio.sleep(0.01)

    monkeypatch.setattr(aioredis.lock.Lock, "reacquire", reacquire)
    client = _client(FakeServer())
    await client.take_connector_lead()

    await asyncio.sleep(1.5)

    assert len(renewals) > 2
    assert not client.draining and not client._lead_task.done()
    client._lead_task.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize("taken", [True, False])
async def test_a_command_after_a_lapsed_lease_waits_until_the_lead_is_settled(tmp_path, monkeypatch, taken) -> None:
    """Redis answers the late renewal slowly: the command runs here only if no other connector took the lead."""
    monkeypatch.setattr(compute_client, "CONNECTOR_READY_FILE", str(tmp_path / "ready"))
    monkeypatch.setattr(compute_client, "CONNECTOR_LEAD_LOCK_TTL_SECONDS", 1)
    monkeypatch.setattr(compute_client, "LEAD_RENEWAL_INTERVAL_SECONDS", 1 / 3)

    async def reacquire(self):
        await asyncio.sleep(0.2)
        raise redis.exceptions.LockNotOwnedError("expired")

    monkeypatch.setattr(aioredis.lock.Lock, "reacquire", reacquire)
    _no_lua_release(monkeypatch)
    exited, codes = _fake_exit(monkeypatch)
    server = FakeServer()
    client = _client(server)
    client.container_service.redis_service.get_backend_command = AsyncMock(return_value=None)
    client.miner_drivers = asyncio.Queue()
    client.resumed_creates_report = None
    client.accepted_request_type = lambda: SimpleNamespace(parse=lambda raw: SimpleNamespace(command_id="cmd-new"))
    client._hand_back_during_drain = AsyncMock(side_effect=lambda job_request: codes.append("handed back"))
    client.miner_driver = MagicMock(side_effect=lambda job_request: asyncio.sleep(0))  # a run here
    await client.take_connector_lead()
    await asyncio.sleep(0.1)

    time.sleep(1.5)  # noqa: ASYNC251 - the loop stalls past the lease
    if taken:
        await FakeRedis(server=server).set(compute_client.CONNECTOR_LEAD_LOCK_KEY, "another connector")
    await client.handle_message('{"command": 1}')

    if taken:
        client.miner_driver.assert_not_called()
        await asyncio.wait_for(exited.wait(), 3)
        client._hand_back_during_drain.assert_awaited_once_with(SimpleNamespace(command_id="cmd-new"))
        assert codes == ["handed back", compute_client.LEAD_LOST_EXIT_CODE]  # never lost to the exit
    else:
        client.miner_driver.assert_called_once()
        assert not client.draining and not codes
    client._lead_task.cancel()


@pytest.mark.asyncio
async def test_sigterm_after_a_lost_lead_starts_no_second_drain(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(compute_client, "CONNECTOR_READY_FILE", str(tmp_path / "ready"))
    exited, codes = _fake_exit(monkeypatch)
    client = _client(FakeServer())
    hold = asyncio.Event()
    client.track_in_flight_driver(asyncio.create_task(hold.wait()))
    client._hand_back_lead("test")
    loop = asyncio.get_running_loop()
    client.exit_on_sigterm(loop)
    try:
        os.kill(os.getpid(), signal.SIGTERM)
        await asyncio.sleep(0.1)
        hold.set()
        await asyncio.wait_for(exited.wait(), 3)
        await asyncio.sleep(0.1)
    finally:
        loop.remove_signal_handler(signal.SIGTERM)
    assert codes == [compute_client.LEAD_LOST_EXIT_CODE] and codes[0] != 0  # one drain, one exit, still a fault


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

    removal = asyncio.create_task(remove_key())
    removals.add(removal)
    removal.add_done_callback(removals.discard)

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
