"""DAH-7358: a rented node's check failures in a cycle reach the backend as ExecutorSpecRequest.rental_held_failures,
so the provider is notified about them."""

from unittest.mock import AsyncMock

import pytest
from neurons.validators.src.services.task.checks.gpu_memory_health import GpuMemoryHealthCheck
from neurons.validators.src.services.task.messages import GpuMemoryHealthMessages as Msg
from neurons.validators.src.services.task.pipeline import CheckResult, Pipeline
from protocol.vc_protocol.validator_requests import ExecutorSpecRequest

from tests.test_gpu_fault_probe_check import FakeRunner, make_ctx
from tests.test_gpu_memory_health_check import FLAGS, _live_rental, _report
from tests.test_session_dropped_mid_check import _event, _session


class _NonFatalFailure:
    """A warning-only check."""

    check_id = "test.non_fatal"
    fatal = False

    def __init__(self, event):
        self.event = event

    async def run(self, ctx):
        return CheckResult(passed=False, event=self.event, fatal=False)


def _broken(context_factory, rented: bool):
    rented_data = _live_rental() if rented else None
    return make_ctx(context_factory, FakeRunner(_report("flagged", flags=FLAGS)), rented_data=rented_data)


@pytest.mark.asyncio
async def test_a_rented_nodes_check_failure_is_reported(context_factory):
    _, events, end = await Pipeline(checks=[GpuMemoryHealthCheck()], sink=AsyncMock()).run(
        _broken(context_factory, rented=True).model_copy(update={"wave_checks": []})
    )

    assert [e.reason_code for e in end.state.rental_held_failures] == [Msg.FAILED.reason]
    assert end.state.rental_held_failures[0] is events[0]
    assert end.wave_checks[0]["applied_fields"]["state.rental_held_failures"] == [events[0].model_dump(mode="json")]


@pytest.mark.asyncio
async def test_an_idle_node_reports_nothing_extra(context_factory):
    ok, events, end = await Pipeline(checks=[GpuMemoryHealthCheck()], sink=AsyncMock()).run(
        _broken(context_factory, rented=False)
    )

    assert ok is False and events[-1].reason_code == Msg.FAILED.reason
    assert end.state.rental_held_failures == []


@pytest.mark.asyncio
async def test_passing_checks_are_not_reported(context_factory):
    ctx = make_ctx(context_factory, FakeRunner(_report("ok")), rented_data=_live_rental())
    healthy = await GpuMemoryHealthCheck().run(ctx)
    checks = [GpuMemoryHealthCheck(), _NonFatalFailure(healthy.event)]

    _, _, end = await Pipeline(checks=checks, sink=AsyncMock()).run(ctx)

    assert end.state.rental_held_failures == []


class _FailsOnADroppedSession:
    """A fatal-by-default check whose failure comes back on a session that died under it."""

    check_id = "test.dropped_session"
    fatal = True

    async def run(self, ctx):
        ctx.ssh.is_closed.return_value = True
        return CheckResult(passed=False, event=_event("PORTS_FAILED"))


@pytest.mark.asyncio
async def test_a_failure_relabelled_by_a_lost_session_is_not_reported(context_factory):
    ctx = make_ctx(context_factory, FakeRunner(_report("ok")), rented_data=_live_rental())
    ctx = ctx.model_copy(update={"ssh": _session()})

    ok, events, end = await Pipeline(
        checks=[_FailsOnADroppedSession()], sink=AsyncMock(), reconnect=AsyncMock()
    ).run(ctx)

    assert not ok and events[-1].reason_code == "EXECUTOR_TRANSPORT_UNREACHABLE"
    assert end.state.rental_held_failures == []


@pytest.mark.asyncio
async def test_the_reported_failures_validate_in_the_spec_request(context_factory):
    _, _, end = await Pipeline(checks=[GpuMemoryHealthCheck()], sink=AsyncMock()).run(
        _broken(context_factory, rented=True)
    )
    wire = [e.model_dump(mode="json") for e in end.state.rental_held_failures]

    spec = ExecutorSpecRequest(
        miner_hotkey="m",
        miner_coldkey="c",
        validator_hotkey="v",
        executor_uuid="e",
        executor_ip="1.2.3.4",
        executor_port=1,
        specs=None,
        score=0,
        synthetic_job_score=0,
        log_text=None,
        log_status="completed",
        job_batch_id="b",
        collateral_deposited=False,
        rental_held_failures=wire,
    )

    assert [e.reason_code for e in spec.rental_held_failures] == [Msg.FAILED.reason]
    assert spec.rental_held_failures[0].what_we_saw["flags"] == FLAGS
