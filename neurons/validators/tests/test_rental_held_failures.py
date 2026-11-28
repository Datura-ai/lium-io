"""DAH-7358: a check that fails a node but does not end the cycle only because a renter's pod is live is kept in
ContextState.rental_held_failures and reaches the backend as ExecutorSpecRequest.rental_held_failures. The cycle's
last event is its verdict, so before this the backend never saw such a failure (F-2007: a rented 8x B200 failed GPU
memory health every cycle for 7 hours and no provider notice went out)."""

from unittest.mock import AsyncMock

import pytest
from neurons.validators.src.services.task.checks.gpu_memory_health import GpuMemoryHealthCheck
from neurons.validators.src.services.task.messages import GpuMemoryHealthMessages as Msg
from neurons.validators.src.services.task.pipeline import CheckResult, Pipeline
from protocol.vc_protocol.validator_requests import ExecutorSpecRequest

from tests.test_gpu_fault_probe_check import FakeRunner, make_ctx
from tests.test_gpu_memory_health_check import FLAGS, _live_rental, _report


class _NonFatalFailure:
    """A check that is never fatal (a warning-only failure): not held, rented or not."""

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
async def test_a_failure_a_live_rental_keeps_from_ending_the_cycle_is_held(context_factory):
    _, events, end = await Pipeline(checks=[GpuMemoryHealthCheck()], sink=AsyncMock()).run(
        _broken(context_factory, rented=True)
    )

    assert [e.reason_code for e in end.state.rental_held_failures] == [Msg.FAILED.reason]
    assert end.state.rental_held_failures[0] is events[0]


@pytest.mark.asyncio
async def test_an_idle_node_ends_on_the_failure_and_holds_nothing(context_factory):
    ok, events, end = await Pipeline(checks=[GpuMemoryHealthCheck()], sink=AsyncMock()).run(
        _broken(context_factory, rented=False)
    )

    assert ok is False and events[-1].reason_code == Msg.FAILED.reason
    assert end.state.rental_held_failures == []


@pytest.mark.asyncio
async def test_a_passing_check_and_a_never_fatal_failure_are_not_held(context_factory):
    ctx = make_ctx(context_factory, FakeRunner(_report("ok")), rented_data=_live_rental())
    healthy = await GpuMemoryHealthCheck().run(ctx)
    checks = [GpuMemoryHealthCheck(), _NonFatalFailure(healthy.event)]

    _, _, end = await Pipeline(checks=checks, sink=AsyncMock()).run(ctx)

    assert end.state.rental_held_failures == []


@pytest.mark.asyncio
async def test_the_held_failures_reach_the_spec_request(context_factory):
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
