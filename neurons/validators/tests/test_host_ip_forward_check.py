"""Validation lists only a node whose host forwards IPv4, so a rental pod on it has a network."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from services.task.availability import AvailabilityErrorCode, run_availability_errors
from services.task.checks.host_ip_forward import HostIpForwardCheck
from services.task.checks.score import ScoreCheck
from services.task.pipeline import LoggerSink, Pipeline
from services.task.pipeline_factory import PipelineFactory
from services.task.runner import SSHCommandRunner
from ssh_channel_double import create_process_answering_through

from tests.helpers import build_services, build_state, make_context
from tests.test_sysbox_required_check import _rented_data


def _ssh(exit_status: int, stdout: str, stderr: str = ""):
    ssh = AsyncMock()
    ssh.run = AsyncMock(return_value=Mock(exit_status=exit_status, stdout=stdout, stderr=stderr))
    ssh.create_process = create_process_answering_through(lambda command: ssh.run(command))
    return ssh


def _ctx(ssh, rented: bool = False, services=None, pid_mode: str | None = "host"):
    specs = {"executor_pid_mode": pid_mode} if pid_mode is not None else {}
    state = build_state(rented_data=_rented_data() if rented else None, specs=specs)
    return make_context(ssh=ssh, runner=SSHCommandRunner(ssh), state=state, services=services, rented=rented)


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
@pytest.mark.parametrize("rented", [False, True])
async def test_a_host_with_forwarding_off_is_hidden_and_a_rental_on_it_runs_on(rented):
    result = await HostIpForwardCheck().run(_ctx(_ssh(0, "0\n"), rented=rented))

    assert result.passed is False
    assert result.fatal is None and HostIpForwardCheck.fatal is False
    assert result.event.reason_code == AvailabilityErrorCode.HOST_IP_FORWARD_DISABLED
    assert result.event.is_availability_error
    assert "net.ipv4.ip_forward=1" in result.event.remediation
    assert result.updates["state"].rental_network_usable is False


@pytest.mark.asyncio
async def test_it_reads_the_hosts_network_namespace_not_the_containers():
    ssh = _ssh(0, "1\n")

    await HostIpForwardCheck().run(_ctx(ssh))

    commands = [str(call.args[0]) for call in ssh.run.await_args_list]
    assert commands and all("nsenter -t 1 -n cat /proc/sys/net/ipv4/ip_forward" in c for c in commands)


@pytest.mark.asyncio
async def test_a_failed_host_namespace_read_is_not_answered_from_the_container():
    ssh = AsyncMock()
    ssh.run = AsyncMock(side_effect=[Mock(exit_status=1, stdout="", stderr="nsenter: Operation not permitted")])
    ssh.create_process = create_process_answering_through(lambda command: ssh.run(command))

    result = await HostIpForwardCheck().run(_ctx(ssh))

    assert ssh.run.await_count == 1
    assert result.event.reason_code == "HOST_IP_FORWARD_NOT_READ"
    assert "ip_forward" not in result.event.what_we_saw


@pytest.mark.asyncio
async def test_a_host_with_forwarding_on_passes():
    result = await HostIpForwardCheck().run(_ctx(_ssh(0, "1\n")))

    assert result.passed is True
    assert result.event.reason_code == "HOST_IP_FORWARD_OK"


@pytest.mark.asyncio
@pytest.mark.parametrize(("exit_status", "stdout"), [(1, ""), (0, ""), (0, "Welcome to the host\n1\n"), (0, "2\n")])
async def test_an_answer_that_says_nothing_passes(exit_status, stdout):
    result = await HostIpForwardCheck().run(_ctx(_ssh(exit_status, stdout)))

    assert result.passed is True
    assert result.event.reason_code == "HOST_IP_FORWARD_NOT_READ"


@pytest.mark.asyncio
async def test_a_read_with_no_answer_passes():
    ssh = AsyncMock()
    ssh.run = AsyncMock(side_effect=asyncio.TimeoutError)
    ssh.create_process = create_process_answering_through(lambda command: ssh.run(command))

    result = await HostIpForwardCheck().run(_ctx(ssh))

    assert result.passed is True
    assert result.event.reason_code == "HOST_IP_FORWARD_NOT_READ"


@pytest.mark.asyncio
@pytest.mark.parametrize("pid_mode", ["", "container:abc", None], ids=["private", "shared-with-a-container", "unknown"])
async def test_an_executor_outside_the_host_pid_namespace_reads_nothing(pid_mode):
    """PID 1 is then the executor container itself, so nsenter -t 1 would read the container's own copy."""
    ssh = _ssh(0, "0\n")

    result = await HostIpForwardCheck().run(_ctx(ssh, rented=True, pid_mode=pid_mode))

    assert result.passed is True
    assert result.event.reason_code == "HOST_IP_FORWARD_NOT_READ"
    assert "ip_forward" not in result.event.what_we_saw
    assert ssh.run.await_count == 0


@pytest.mark.asyncio
async def test_a_hanging_read_frees_the_only_session_before_the_next_check(monkeypatch):
    monkeypatch.setattr("services.task.checks.host_ip_forward.READ_TIMEOUT_SECONDS", 0.05)
    ssh, process = _hanging_ssh(close_confirmed=True)

    result = await asyncio.wait_for(HostIpForwardCheck().run(_ctx(ssh)), timeout=5)

    assert result.passed is True
    assert result.event.reason_code == "HOST_IP_FORWARD_NOT_READ"
    assert process.close.call_count == 2  # the read and its one retry each free the channel


@pytest.mark.asyncio
async def test_a_hanging_read_whose_close_is_not_confirmed_ends_the_run(monkeypatch):
    """The only session may still be taken: every later check's command would fail, so the run stops here."""
    monkeypatch.setattr("services.task.checks.host_ip_forward.READ_TIMEOUT_SECONDS", 0.05)
    ssh, process = _hanging_ssh(close_confirmed=False)

    result = await asyncio.wait_for(HostIpForwardCheck().run(_ctx(ssh)), timeout=5)

    assert result.passed is False
    assert result.fatal is True
    assert result.event.reason_code == "EXECUTOR_TRANSPORT_UNREACHABLE"
    process.close.assert_called_once()


class _Log:
    def info(self, *a, **k): ...
    warning = error = debug = info


@pytest.mark.asyncio
async def test_forwarding_off_hides_the_node_and_keeps_its_score():
    async def run(answer):
        ssh = _ssh(0, answer)
        services = build_services(score_calculator=lambda ctx, is_rented: (0.7, 0.4, ""))
        state = build_state(specs={"executor_pid_mode": "host"})
        ctx = make_context(ssh=ssh, runner=SSHCommandRunner(ssh), state=state, services=services)
        ok, events, end = await Pipeline([HostIpForwardCheck(), ScoreCheck()], sink=LoggerSink(_Log())).run(ctx)
        return run_availability_errors(ok, events), (end.score, end.job_score)

    on, off = await run("1\n"), await run("0\n")

    assert on[1] == off[1] == (0.7, 0.4)
    assert on[0] == []
    assert [e["reason_code"] for e in off[0]] == [AvailabilityErrorCode.HOST_IP_FORWARD_DISABLED]


@pytest.mark.parametrize(
    "build",
    [PipelineFactory.build_checks, PipelineFactory.build_fast_path_checks, PipelineFactory.build_dry_run_checks],
)
def test_every_pipeline_reads_it_beside_the_rental_network_read(build):
    names = [type(c).__name__ for c in build()]
    assert names.index("HostIpForwardCheck") == names.index("RentalNetworkCheck") + 1
