"""Validation lists only a node whose lium-rentals network the rental create accepts."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, Mock, patch

import pytest
from services.rental_docker_sdk import RentalDockerOperationError, _require_icc_off
from services.task.availability import AvailabilityErrorCode, run_availability_errors
from services.task.checks import rental_network
from services.task.checks.rental_network import RentalNetworkCheck
from services.task.checks.score import ScoreCheck
from services.task.pipeline import LoggerSink, Pipeline
from services.task.pipeline_factory import PipelineFactory
from services.task.runner import SSHCommandRunner
from ssh_channel_double import create_process_answering_through

from tests.helpers import build_services, build_state, make_context
from tests.test_sysbox_required_check import _rented_data

ICC = "com.docker.network.bridge.enable_icc"
REFUSED = [
    {"Driver": "bridge", "Options": {}},  # created by hand without the option: ICC on
    {"Driver": "bridge", "Options": {ICC: "true"}},
    {"Driver": "overlay", "Options": {ICC: "false"}},
]
ACCEPTED = [
    {"Driver": "bridge", "Options": {ICC: "false"}},
    {"Driver": "bridge", "Options": {ICC: "false", "com.docker.network.driver.mtu": "1450"}},
]


NOT_FOUND = "Error response from daemon: network lium-rentals not found"


@pytest.fixture(autouse=True)
def _fresh_process():
    rental_network._LAST_READ_UNUSABLE.clear()
    rental_network._LAST_READ_STARTED.clear()
    rental_network._RECORD_LOCKS.clear()


def _ctx(ssh, rented: bool = False, services=None):
    state = build_state(rented_data=_rented_data() if rented else None)
    return make_context(ssh=ssh, runner=SSHCommandRunner(ssh), state=state, services=services)


def _answering(ssh):
    ssh.create_process = create_process_answering_through(lambda command: ssh.run(command))
    return ssh


def _ssh(exit_status: int, stdout: str, stderr: str = ""):
    ssh = AsyncMock()
    ssh.run = AsyncMock(return_value=Mock(exit_status=exit_status, stdout=stdout, stderr=stderr))
    return _answering(ssh)


def _hanging_ssh(close_confirmed: bool):
    """A host whose inspect never answers, with one SSH session (MaxSessions=1) held until the channel is closed."""

    async def never() -> None:
        await asyncio.Event().wait()

    process = Mock(wait=AsyncMock(side_effect=never), close=Mock())
    process.wait_closed = AsyncMock(side_effect=None if close_confirmed else never)
    ssh = AsyncMock()
    ssh.create_process = AsyncMock(return_value=process)
    return ssh, process


def _inspect(network: dict):
    return _ssh(0, json.dumps([{"Name": "lium-rentals", **network}]))


@pytest.mark.asyncio
@pytest.mark.parametrize("network", REFUSED)
async def test_an_unrented_node_with_a_refused_network_is_hidden(network):
    result = await RentalNetworkCheck().run(_ctx(_inspect(network)))

    assert result.passed is False
    assert result.fatal is None and RentalNetworkCheck.fatal is False
    assert result.event.reason_code == AvailabilityErrorCode.RENTAL_NETWORK_UNUSABLE
    assert result.event.is_availability_error
    assert result.updates["state"].rental_network_usable is False


@pytest.mark.asyncio
async def test_a_rented_node_is_hidden_and_its_rental_runs_on():
    result = await RentalNetworkCheck().run(_ctx(_inspect(REFUSED[0]), rented=True))

    assert result.passed is False
    assert result.fatal is None and RentalNetworkCheck.fatal is False


class _Log:
    def info(self, *a, **k): ...
    warning = error = debug = info


@pytest.mark.asyncio
@pytest.mark.parametrize("rented", [False, True])
async def test_a_refused_network_hides_the_node_and_keeps_its_score(rented):
    """Review (lio#2529 at 02a1530): a fatal stop before ScoreCheck left an idle node at score 0 as well as hidden."""

    async def run(network):
        ssh = _inspect(network)
        state = build_state(rented_data=_rented_data() if rented else None)
        services = build_services(score_calculator=lambda ctx, is_rented: (0.7, 0.4, ""))
        ctx = make_context(ssh=ssh, runner=SSHCommandRunner(ssh), state=state, services=services, rented=rented)
        ok, events, end = await Pipeline([RentalNetworkCheck(), ScoreCheck()], sink=LoggerSink(_Log())).run(ctx)
        return ok, run_availability_errors(ok, events), (end.score, end.job_score)

    accepted, refused = await run(ACCEPTED[0]), await run(REFUSED[0])

    assert accepted[2] == refused[2] == (0.7, 0.4)
    assert accepted[1] == []
    assert [e["reason_code"] for e in refused[1]] == [AvailabilityErrorCode.RENTAL_NETWORK_UNUSABLE]


@pytest.mark.asyncio
@pytest.mark.parametrize("network", ACCEPTED)
async def test_an_isolated_bridge_passes(network):
    result = await RentalNetworkCheck().run(_ctx(_inspect(network)))

    assert result.passed is True
    assert result.event.reason_code == "RENTAL_NETWORK_OK"


@pytest.mark.asyncio
@pytest.mark.parametrize("stderr", [NOT_FOUND, "Error: No such network: lium-rentals"])
async def test_a_host_without_the_network_passes_the_create_makes_it(stderr):
    result = await RentalNetworkCheck().run(_ctx(_ssh(1, "[]\n", stderr)))

    assert result.passed is True
    assert result.event.reason_code == "RENTAL_NETWORK_OK"


UNREAD = [
    (1, "", ""),
    (127, "sh: docker: not found\n", ""),
    (0, "garbage", ""),
    # a daemon failure prints [] and exits 1 too; only the not-found answer proves absence
    (1, "[]\n", "Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("exit_status", "stdout", "stderr"), UNREAD)
async def test_an_answer_that_says_nothing_passes(exit_status, stdout, stderr):
    result = await RentalNetworkCheck().run(_ctx(_ssh(exit_status, stdout, stderr)))

    assert result.passed is True
    assert result.event.reason_code == "RENTAL_NETWORK_NOT_READ"


@pytest.mark.asyncio
@pytest.mark.parametrize(("exit_status", "stdout", "stderr"), UNREAD)
async def test_a_refused_network_stays_hidden_until_a_read_clears_it(exit_status, stdout, stderr):
    """Review (lio#2529 at 02a1530): an unreadable cycle published no error and listed a refused node again."""
    services = build_services()
    timeout = AsyncMock()
    timeout.run = AsyncMock(side_effect=asyncio.TimeoutError)
    _answering(timeout)
    steps = [
        (_inspect(REFUSED[0]), False),
        (_ssh(exit_status, stdout, stderr), False),
        (timeout, False),
        (_inspect(ACCEPTED[0]), True),
        (_ssh(exit_status, stdout, stderr), True),
        (_inspect(REFUSED[0]), False),
        (_ssh(1, "[]\n", NOT_FOUND), True),
    ]

    seen = [(await RentalNetworkCheck().run(_ctx(ssh, services=services))).passed for ssh, _ in steps]

    assert seen == [listed for _, listed in steps]


@pytest.mark.asyncio
@pytest.mark.parametrize("clean", [_inspect(ACCEPTED[0]), _ssh(1, "[]\n", NOT_FOUND)])
async def test_a_clean_read_ends_the_hold_even_when_its_record_was_not_deleted(clean):
    """Stand 2529-06 (lio#2529 at ee5c29e): the record survived a failed delete and held the next unreadable cycle."""
    services = build_services()
    assert (await RentalNetworkCheck().run(_ctx(_inspect(REFUSED[0]), services=services))).passed is False
    services.redis.delete = AsyncMock(side_effect=ConnectionError("redis down"))
    assert (await RentalNetworkCheck().run(_ctx(clean, services=services))).passed is True

    result = await RentalNetworkCheck().run(_ctx(_ssh(1, "", ""), services=services))

    assert result.passed is True
    assert result.event.reason_code == "RENTAL_NETWORK_NOT_READ"
    assert "held_from_last_read" not in result.event.what_we_saw


@pytest.mark.asyncio
@pytest.mark.parametrize("dry_network", [REFUSED[0], ACCEPTED[0]])
async def test_a_dry_run_cycle_leaves_no_refusal_record(dry_network):
    """Stand 1201u (lio#2529 at 4f93190): a dry-run REFUSED read recorded the refusal and held the live node."""
    services = build_services()
    services.redis.set = AsyncMock()
    services.redis.delete = AsyncMock()
    with patch.object(rental_network.settings, "DRY_RUN", True):
        dry = await RentalNetworkCheck().run(_ctx(_inspect(dry_network), services=services))
    assert dry.passed is (dry_network is ACCEPTED[0])  # the dry run still reports what it read
    assert rental_network._LAST_READ_UNUSABLE == {}
    services.redis.set.assert_not_called()
    services.redis.delete.assert_not_called()

    with patch.object(rental_network.settings, "DRY_RUN", False):
        result = await RentalNetworkCheck().run(_ctx(_ssh(1, "", ""), services=services))

    assert result.passed is True
    assert result.event.reason_code == "RENTAL_NETWORK_NOT_READ"
    assert "held_from_last_read" not in result.event.what_we_saw


@pytest.mark.asyncio
async def test_a_refusal_holds_only_the_node_of_its_own_miner():
    """Review (lio#2529 at a18c08e): executor uuids are unique only within a miner."""
    services = build_services()

    async def run(ssh, miner_hotkey):
        state = build_state()
        ctx = make_context(
            ssh=ssh, runner=SSHCommandRunner(ssh), state=state, services=services, miner_hotkey=miner_hotkey
        )
        return (await RentalNetworkCheck().run(ctx)).passed

    unread = _ssh(1, "", "")
    assert await run(_inspect(REFUSED[0]), "miner-a") is False
    assert await run(unread, "miner-b") is True  # B's unreadable cycle is not held by A's record
    assert await run(_inspect(ACCEPTED[0]), "miner-b") is True
    assert await run(unread, "miner-a") is False  # B's clean read did not clear A's record


@pytest.mark.asyncio
async def test_a_read_with_no_answer_passes():
    ssh = AsyncMock()
    ssh.run = AsyncMock(side_effect=asyncio.TimeoutError)

    result = await RentalNetworkCheck().run(_ctx(_answering(ssh)))

    assert result.passed is True
    assert result.event.reason_code == "RENTAL_NETWORK_NOT_READ"


@pytest.mark.asyncio
async def test_a_hanging_inspect_frees_the_only_session_before_the_next_check(monkeypatch):
    """Follow-up of lio#2529: the runner's timeout left a hung inspect's channel open on a MaxSessions=1 host."""
    monkeypatch.setattr(rental_network, "READ_TIMEOUT_SECONDS", 0.05)
    ssh, process = _hanging_ssh(close_confirmed=True)

    result = await asyncio.wait_for(RentalNetworkCheck().run(_ctx(ssh)), timeout=5)

    assert result.passed is True
    assert result.event.reason_code == "RENTAL_NETWORK_NOT_READ"
    assert process.close.call_count == 2  # the read and its one retry each free the channel


@pytest.mark.asyncio
async def test_a_hanging_inspect_whose_close_is_not_confirmed_ends_the_run(monkeypatch):
    monkeypatch.setattr(rental_network, "READ_TIMEOUT_SECONDS", 0.05)
    ssh, process = _hanging_ssh(close_confirmed=False)

    result = await asyncio.wait_for(RentalNetworkCheck().run(_ctx(ssh)), timeout=5)

    assert result.passed is False
    assert result.fatal is True
    assert result.event.reason_code == "EXECUTOR_TRANSPORT_UNREACHABLE"
    process.close.assert_called_once()


@pytest.mark.parametrize("rented", [False, True])
@pytest.mark.asyncio
async def test_a_held_refusal_on_a_dropped_session_is_read_again_on_a_new_one(rented):
    services = build_services()
    await RentalNetworkCheck().run(_ctx(_inspect(REFUSED[0]), services=services))
    dropped, fresh = _ssh(1, "", ""), _inspect(ACCEPTED[0])
    dropped.is_closed, fresh.is_closed = Mock(return_value=True), Mock(return_value=False)
    reconnect = AsyncMock(return_value=fresh)

    ok, events, _ = await Pipeline([RentalNetworkCheck()], LoggerSink(_Log()), reconnect=reconnect).run(
        _ctx(dropped, rented=rented, services=services)
    )

    assert reconnect.await_count == 1
    assert ok and events[-1].reason_code == "RENTAL_NETWORK_OK"


@pytest.mark.asyncio
async def test_an_older_clean_read_does_not_delete_a_newer_refusal():
    """Follow-up of lio#2529: cycle A read an isolated bridge and paused; the network was replaced with an ICC-on
    bridge, cycle B read it and recorded the refusal, then A's delete removed B's record and the next unreadable cycle
    listed the node."""
    services = build_services()
    a_read = asyncio.Event()
    a_may_record = asyncio.Event()
    clean = _inspect(ACCEPTED[0])
    answer = clean.run.return_value

    async def a_run(command, **kwargs):
        a_read.set()
        await a_may_record.wait()
        return answer

    clean.run = AsyncMock(side_effect=a_run)
    cycle_a = asyncio.create_task(RentalNetworkCheck().run(_ctx(clean, services=services)))
    await a_read.wait()
    assert (await RentalNetworkCheck().run(_ctx(_inspect(REFUSED[0]), services=services))).passed is False
    a_may_record.set()
    assert (await cycle_a).passed is True  # A still reports what it read

    rental_network._LAST_READ_UNUSABLE.clear()  # a restarted process: the Redis record alone decides
    result = await RentalNetworkCheck().run(_ctx(_ssh(1, "", ""), services=services))

    assert result.passed is False
    assert result.event.what_we_saw["held_from_last_read"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("network", REFUSED + ACCEPTED)
async def test_validation_and_the_create_agree_on_every_network(network):
    try:
        _require_icc_off("lium-rentals", network)
        create_refuses = False
    except RentalDockerOperationError:
        create_refuses = True

    listed = (await RentalNetworkCheck().run(_ctx(_inspect(network)))).passed

    assert listed is not create_refuses


@pytest.mark.parametrize(
    "build",
    [PipelineFactory.build_checks, PipelineFactory.build_fast_path_checks, PipelineFactory.build_dry_run_checks],
)
def test_every_pipeline_reads_it_beside_the_pid_max_read(build):
    names = [type(c).__name__ for c in build()]
    assert names.index("RentalNetworkCheck") == names.index("HostPidMaxCheck") + 1
