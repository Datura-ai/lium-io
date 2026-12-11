"""DAH-7041: validation lists only a node whose host kernel.pid_max the rental create accepts."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, Mock, patch

import pytest
from services.docker_service import DockerService
from services.host_pid_max import pid_max_refused
from services.task.availability import AvailabilityErrorCode
from services.task.checks import host_pid_max
from services.task.checks.host_pid_max import HostPidMaxCheck
from services.task.messages import HostPidMaxMessages, render_message
from services.task.pipeline import CheckResult, Pipeline, _a_finding, _RanCheck
from services.task.pipeline_factory import PipelineFactory
from services.task.runner import SSHCommandRunner
from ssh_channel_double import create_process_answering_through

from tests.helpers import build_services, build_state, make_context
from tests.test_sysbox_required_check import _rented_data


@pytest.fixture(autouse=True)
def _fresh_process(monkeypatch):
    monkeypatch.setattr(host_pid_max, "_LAST_READ_UNUSABLE", {}, raising=False)
    monkeypatch.setattr(host_pid_max, "_LAST_READ_STARTED", {}, raising=False)
    monkeypatch.setattr(host_pid_max, "_RECORD_LOCKS", {}, raising=False)

# what a host answered to `cat /proc/sys/kernel/pid_max`: (exit status, stdout)
UNUSABLE_ANSWERS = [
    (0, ""),  # answered with no number (24 Nov 2026 node 0e25f768: "unparsable output")
    (0, "Welcome to the node\n4194304\n"),  # a profile banner on a non-interactive command
    (0, "0\n"),
    (0, "4096\n"),  # below the host PID margin
    (1, "cat: /proc/sys/kernel/pid_max: Permission denied\n"),
]
USABLE_ANSWERS = [(0, "4194304\n"), (0, "32768\n")]


def _answer(exit_status: int, stdout: str):
    return Mock(exit_status=exit_status, stdout=stdout, stderr="")


def _ctx(ssh, rented: bool = False, services=None, miner_hotkey=None):
    state = build_state(rented_data=_rented_data() if rented else None)
    extra = {"miner_hotkey": miner_hotkey} if miner_hotkey else {}
    return make_context(ssh=ssh, runner=SSHCommandRunner(ssh), state=state, services=services, **extra)


def _unread():
    """A read that got no answer from the host."""
    ssh = AsyncMock()
    ssh.run = AsyncMock(side_effect=asyncio.TimeoutError)
    ssh.create_process = create_process_answering_through(lambda command: ssh.run(command))
    return ssh


def _ssh(exit_status: int, stdout: str):
    ssh = AsyncMock()
    ssh.run = AsyncMock(return_value=_answer(exit_status, stdout))
    ssh.create_process = create_process_answering_through(lambda command: ssh.run(command))
    return ssh


def _hanging_ssh(close_confirmed: bool):
    """A host whose read never answers, with one SSH session (MaxSessions=1) held until the channel is closed."""
    async def never() -> None:
        await asyncio.Event().wait()

    process = Mock(wait=AsyncMock(side_effect=never), close=Mock())
    process.wait_closed = AsyncMock(side_effect=None if close_confirmed else never)
    ssh = AsyncMock()
    ssh.create_process = AsyncMock(return_value=process)
    return ssh, process


@pytest.mark.asyncio
@pytest.mark.parametrize(("exit_status", "stdout"), UNUSABLE_ANSWERS)
async def test_an_unrented_node_with_an_unusable_pid_max_is_hidden(exit_status, stdout):
    result = await HostPidMaxCheck().run(_ctx(_ssh(exit_status, stdout)))

    assert result.passed is False
    assert result.fatal is True
    assert result.event.reason_code == AvailabilityErrorCode.HOST_PID_MAX_UNUSABLE
    assert result.event.is_availability_error


@pytest.mark.asyncio
@pytest.mark.parametrize(("exit_status", "stdout"), UNUSABLE_ANSWERS[:1])
async def test_a_rented_node_is_hidden_and_its_rental_runs_on(exit_status, stdout):
    result = await HostPidMaxCheck().run(_ctx(_ssh(exit_status, stdout), rented=True))

    assert result.passed is False
    assert result.fatal is False
    assert result.event.is_availability_error


@pytest.mark.asyncio
@pytest.mark.parametrize(("exit_status", "stdout"), USABLE_ANSWERS)
async def test_a_usable_pid_max_passes(exit_status, stdout):
    result = await HostPidMaxCheck().run(_ctx(_ssh(exit_status, stdout)))

    assert result.passed is True
    assert result.event.reason_code == "HOST_PID_MAX_OK"


@pytest.mark.asyncio
async def test_a_read_with_no_answer_says_nothing_about_the_host():
    result = await HostPidMaxCheck().run(_ctx(_unread()))

    assert result.passed is True
    assert result.event.reason_code == "HOST_PID_MAX_NOT_READ"


_hold_services = build_services  # its FakeRedis keeps one cycle's record for the next


@pytest.mark.asyncio
async def test_an_unusable_pid_max_stays_hidden_until_a_read_clears_it():
    """An unreadable cycle published no error and listed a node the last read had refused, until a later read
    refused it again: the node flapped listed and hidden while its host kept the unusable setting."""
    services = _hold_services()
    steps = [
        (_ssh(0, "4096\n"), False),
        (_unread(), False),
        (_ssh(0, "4194304\n"), True),
        (_unread(), True),
        (_ssh(0, ""), False),
        (_unread(), False),
    ]

    seen = [(await HostPidMaxCheck().run(_ctx(ssh, services=services))).passed for ssh, _ in steps]

    assert seen == [listed for _, listed in steps]


@pytest.mark.asyncio
async def test_a_held_cycle_is_the_same_refusal_as_the_read_that_set_it():
    services = _hold_services()
    await HostPidMaxCheck().run(_ctx(_ssh(0, "4096\n"), services=services))

    held = await HostPidMaxCheck().run(_ctx(_unread(), services=services))
    held_rented = await HostPidMaxCheck().run(_ctx(_unread(), rented=True, services=services))

    assert held.event.reason_code == AvailabilityErrorCode.HOST_PID_MAX_UNUSABLE
    assert held.event.what_we_saw["held_from_last_read"] is True
    assert held.fatal is True
    assert held_rented.passed is False and held_rented.fatal is False  # a rental already on it runs on


@pytest.mark.asyncio
async def test_a_clean_read_ends_the_hold_even_when_its_record_was_not_deleted():
    services = _hold_services()
    ctx = _ctx(_ssh(0, "4096\n"), services=services)
    assert (await HostPidMaxCheck().run(ctx)).passed is False
    services.redis.fail_delete_of.add(host_pid_max.unusable_key(ctx.miner_hotkey, ctx.executor.uuid))
    assert (await HostPidMaxCheck().run(_ctx(_ssh(0, "4194304\n"), services=services))).passed is True

    result = await HostPidMaxCheck().run(_ctx(_unread(), services=services))

    assert result.passed is True
    assert result.event.reason_code == "HOST_PID_MAX_NOT_READ"


@pytest.mark.asyncio
async def test_an_answered_read_records_its_value_for_the_create_and_a_refusal_drops_it():
    """DAH-7721: the create takes this record when its own read gets no answer, so only an answered, usable read
    writes it, a read with no answer leaves it, and a refusal removes it."""
    from services.host_pid_max import ANSWERED_TTL_SECONDS, answered_key

    services = _hold_services()
    ctx = _ctx(_ssh(0, "4194304\n"), services=services)
    key = answered_key(ctx.miner_hotkey, ctx.executor.uuid)

    assert (await HostPidMaxCheck().run(ctx)).passed is True
    assert services.redis.store[key] == "4194304"
    assert services.redis.ttl[key] == ANSWERED_TTL_SECONDS
    assert (await HostPidMaxCheck().run(_ctx(_unread(), services=services))).passed is True
    assert services.redis.store[key] == "4194304"
    assert (await HostPidMaxCheck().run(_ctx(_ssh(0, "4096\n"), services=services))).passed is False
    assert key not in services.redis.store


@pytest.mark.asyncio
@pytest.mark.parametrize(("first", "then"), [("4194304\n", "4096\n"), ("4096\n", "4194304\n")])
async def test_the_refusal_and_the_answered_value_change_together_or_not_at_all(first, then):
    """DAH-7721 review: the two records changed in two writes, so a reader between them, or a write lost between
    them, saw a state no read produced. A failed write now leaves both as the last read recorded them."""
    from services.host_pid_max import answered_key, unusable_key

    services = _hold_services()
    ctx = _ctx(_ssh(0, first), services=services)
    await HostPidMaxCheck().run(ctx)
    keys = (unusable_key(ctx.miner_hotkey, ctx.executor.uuid), answered_key(ctx.miner_hotkey, ctx.executor.uuid))
    before = {k: services.redis.store.get(k) for k in keys}
    services.redis.fail_delete_of.update(keys)

    await HostPidMaxCheck().run(_ctx(_ssh(0, then), services=services))

    assert {k: services.redis.store.get(k) for k in keys} == before


def _gated_ssh(exit_status: int, stdout: str):
    """A host that answers only once `release` is set, so a later cycle's read can finish first."""
    release = asyncio.Event()

    async def answer(command):
        await release.wait()
        return _answer(exit_status, stdout)

    ssh = AsyncMock()
    ssh.run = AsyncMock(side_effect=answer)
    ssh.create_process = create_process_answering_through(lambda command: ssh.run(command))
    return ssh, release


@pytest.mark.asyncio
@pytest.mark.parametrize(("older", "newer", "listed"), [("4194304\n", "4096\n", False), ("4096\n", "4194304\n", True)])
async def test_the_newest_read_wins_over_an_older_answer(older, newer, listed):
    services = _hold_services()
    older_ssh, older_release = _gated_ssh(0, older)
    older_ctx = _ctx(older_ssh, services=services)
    older_run = asyncio.create_task(HostPidMaxCheck().run(older_ctx))
    await asyncio.sleep(0)  # the older read starts first
    assert (await HostPidMaxCheck().run(_ctx(_ssh(0, newer), services=services))).passed is listed
    older_release.set()
    late = await older_run

    assert late.passed is listed  # the newer answer decides, not the older one
    assert late.event.what_we_saw["superseded_by_newer_read"] is True
    # a superseded refusal is the newer read's answer, not a held result a dropped session reads again
    assert _a_finding(_RanCheck(HostPidMaxCheck(), late, older_ctx.state, 0.0, 0.0)) is not listed
    assert (await HostPidMaxCheck().run(_ctx(_unread(), services=services))).passed is listed


@pytest.mark.asyncio
async def test_a_dry_run_cycle_leaves_no_refusal_record():
    services = _hold_services()
    with patch.object(host_pid_max.settings, "DRY_RUN", True):
        dry = await HostPidMaxCheck().run(_ctx(_ssh(0, "4096\n"), services=services))
    assert dry.passed is False  # the dry run still reports what it read
    assert host_pid_max._LAST_READ_UNUSABLE == {}

    with patch.object(host_pid_max.settings, "DRY_RUN", False):
        result = await HostPidMaxCheck().run(_ctx(_unread(), services=services))

    assert result.passed is True


@pytest.mark.asyncio
async def test_a_refusal_holds_only_the_node_of_its_own_miner():
    """executor uuids are unique only within a miner"""
    services = _hold_services()

    async def run(ssh, miner_hotkey):
        return (await HostPidMaxCheck().run(_ctx(ssh, services=services, miner_hotkey=miner_hotkey))).passed

    assert await run(_ssh(0, "4096\n"), "miner-a") is False
    assert await run(_unread(), "miner-b") is True
    assert await run(_ssh(0, "4194304\n"), "miner-b") is True
    assert await run(_unread(), "miner-a") is False


@pytest.mark.asyncio
@pytest.mark.parametrize("resent", [str, str.upper])
@pytest.mark.parametrize("restarted", [False, True])
async def test_a_refusal_holds_for_the_same_uuid_in_any_case_and_across_a_restart(resent, restarted):
    services = _hold_services()
    lower = "0e25f768-1a2b-4c3d-8e9f-0123456789ab"
    refused = _ctx(_ssh(0, "4096\n"), services=services)
    refused.executor.uuid = lower
    assert (await HostPidMaxCheck().run(refused)).passed is False
    if restarted:
        host_pid_max._LAST_READ_UNUSABLE.clear()  # a validator restart: the Redis record alone decides

    unread = _ctx(_unread(), services=services)
    unread.executor.uuid = resent(lower)

    assert (await HostPidMaxCheck().run(unread)).passed is False


@pytest.mark.asyncio
async def test_with_the_record_unreadable_an_unread_cycle_proceeds():
    services = build_services()
    services.redis.get = AsyncMock(side_effect=ConnectionError("redis down"))

    result = await HostPidMaxCheck().run(_ctx(_unread(), services=services))

    assert result.passed is True
    assert result.event.reason_code == "HOST_PID_MAX_NOT_READ"


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError("boom"), ValueError("bad")])
async def test_an_unexpected_read_error_says_nothing_about_the_host(error):
    ssh = AsyncMock()
    ssh.create_process = AsyncMock(side_effect=error)

    result = await HostPidMaxCheck().run(_ctx(ssh))

    assert result.passed is True
    assert result.event.reason_code == "HOST_PID_MAX_NOT_READ"
    assert ssh.create_process.await_count == 1


@pytest.mark.asyncio
async def test_a_hanging_read_frees_the_only_session_before_the_next_check(monkeypatch):
    monkeypatch.setattr("services.task.checks.host_pid_max.READ_TIMEOUT_SECONDS", 0.05)
    ssh, process = _hanging_ssh(close_confirmed=True)

    result = await asyncio.wait_for(HostPidMaxCheck().run(_ctx(ssh)), timeout=5)

    assert result.passed is True
    assert result.event.reason_code == "HOST_PID_MAX_NOT_READ"
    assert process.close.call_count == 2  # the read and its one retry each free the channel


@pytest.mark.asyncio
async def test_a_first_answer_with_no_exit_status_is_read_again():
    ssh = _ssh(0, "")
    ssh.run = AsyncMock(side_effect=[_answer(None, ""), _answer(0, "4096\n")])

    result = await HostPidMaxCheck().run(_ctx(ssh))

    assert result.passed is False
    assert result.event.reason_code == AvailabilityErrorCode.HOST_PID_MAX_UNUSABLE
    assert ssh.run.await_count == 2


@pytest.mark.asyncio
async def test_a_hanging_read_whose_close_is_not_confirmed_ends_the_run(monkeypatch):
    """The only session may still be taken: every later check's command would fail, so the run stops here."""
    monkeypatch.setattr("services.task.checks.host_pid_max.READ_TIMEOUT_SECONDS", 0.05)
    ssh, process = _hanging_ssh(close_confirmed=False)

    result = await asyncio.wait_for(HostPidMaxCheck().run(_ctx(ssh)), timeout=5)

    assert result.passed is False
    assert result.fatal is True
    assert result.event.reason_code == "EXECUTOR_TRANSPORT_UNREACHABLE"
    process.close.assert_called_once()


@pytest.mark.asyncio
async def test_nothing_is_read_while_the_pids_limit_is_off(monkeypatch):
    monkeypatch.setattr("core.config.settings.RENTAL_PIDS_LIMIT_PER_CPU", 0)
    ssh = _ssh(0, "")

    result = await HostPidMaxCheck().run(_ctx(ssh))

    assert result.passed is True
    ssh.run.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(("exit_status", "stdout"), UNUSABLE_ANSWERS + USABLE_ANSWERS)
async def test_validation_and_the_create_agree_on_every_answer(exit_status, stdout):
    """The create's own read: a node validation lists is one whose rental the create does not refuse."""
    svc = DockerService(ssh_service=Mock(), redis_service=Mock(), attestation_service=Mock())
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_answer(exit_status, stdout))
    ssh_client.create_process = create_process_answering_through(lambda command: ssh_client.run(command))
    create_refuses = pid_max_refused(await svc._read_host_pid_max(ssh_client))

    listed = (await HostPidMaxCheck().run(_ctx(_ssh(exit_status, stdout)))).passed

    assert listed is not create_refuses


def _names(checks):
    return [type(c).__name__ for c in checks]


@pytest.mark.parametrize(
    "build",
    [PipelineFactory.build_checks, PipelineFactory.build_fast_path_checks, PipelineFactory.build_dry_run_checks],
)
def test_every_pipeline_reads_it_after_the_non_fatal_checks(build):
    """It halts an idle node's cycle: the non-fatal checks before the fatal GPU checks (the GPU dropout record among
    them) must still run on that cycle, or a dropout seen with it is never recorded."""
    names = _names(build())
    at = names.index("HostPidMaxCheck")
    assert at > names.index("RentedGpuDropCheck") and at > names.index("GpuLossHoldCheck")
    if "TenantEnforcementCheck" in names:  # the rented halt: a rental already on the node is judged before it
        assert at < names.index("TenantEnforcementCheck")


@pytest.mark.parametrize("build", [PipelineFactory.build_checks, PipelineFactory.build_fast_path_checks])
def test_the_stale_container_cleanup_runs_before_it(build):
    """A halt here on an idle node must not skip the cleanup: a container whose rental ended would stay running on
    the host, GPU processes and all, for every cycle the host keeps the unusable setting."""
    names = _names(build())
    at = names.index("HostPidMaxCheck")
    assert at > names.index("StaleContainerCleanupCheck")
    assert at > names.index("ProviderSideLoadCheck")


class _NullSink:
    async def emit(self, event) -> None:
        pass


def _session(ssh, closed: bool):
    ssh.is_closed = Mock(return_value=closed)
    return ssh


class _Later:
    """A check after it in the run, to show whether the run went on."""

    check_id = "host.observe.later"
    fatal = False

    def __init__(self):
        self.ran = False

    async def run(self, ctx):
        self.ran = True
        return CheckResult(passed=True, event=render_message(HostPidMaxMessages.OK, ctx=ctx, check_id=self.check_id))


@pytest.mark.asyncio
async def test_a_held_refusal_on_a_dropped_session_is_read_again_on_a_new_one():
    """A held result is not an answer from the host: a session that dropped under it is reconnected and the read
    run again, where a refusal the host just answered stands as the run's verdict."""
    services = _hold_services()
    await HostPidMaxCheck().run(_ctx(_ssh(0, "4096\n"), services=services))
    reconnect = AsyncMock(return_value=_session(_ssh(0, "4194304\n"), closed=False))

    ok, events, _ = await Pipeline([HostPidMaxCheck()], _NullSink(), reconnect=reconnect).run(
        _ctx(_session(_unread(), closed=True), services=services)
    )

    assert reconnect.await_count == 1
    assert ok and events[-1].reason_code == "HOST_PID_MAX_OK"


@pytest.mark.asyncio
async def test_a_held_refusal_on_a_dropped_session_does_not_stop_a_rented_nodes_run():
    """A rental on the node runs on through a held refusal; a dropped session under it must not make it fatal."""
    services = _hold_services()
    await HostPidMaxCheck().run(_ctx(_ssh(0, "4096\n"), services=services))
    reconnect = AsyncMock(return_value=_session(_unread(), closed=False))
    later = _Later()

    _, events, _ = await Pipeline([HostPidMaxCheck(), later], _NullSink(), reconnect=reconnect).run(
        _ctx(_session(_unread(), closed=True), rented=True, services=services)
    )

    assert later.ran
    assert AvailabilityErrorCode.HOST_PID_MAX_UNUSABLE in [e.reason_code for e in events]

