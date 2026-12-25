"""ReclaimableSecureCheck: a machine its cloud can take back at any time is not listed as Secure (DAH-8895)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from neurons.validators.src.services.task.checks import reclaimable_secure
from neurons.validators.src.services.task.checks.reclaimable_secure import ReclaimableSecureCheck
from neurons.validators.src.services.task.messages import ReclaimableSecureMessages as Msg
from neurons.validators.src.services.task.pipeline_factory import PipelineFactory
from protocol.vc_protocol.compute_requests import ExecutorConfig, RentedExecutorsResponse

from tests.helpers import build_services, build_state, default_executor
from tests.test_gpu_fingerprint_check import _live_rental


def _enforce_from(monkeypatch, at):
    monkeypatch.setattr(reclaimable_secure.settings, "RECLAIMABLE_SECURE_ENFORCE_FROM", at)


@pytest.fixture
def run(context_factory, monkeypatch):
    _enforce_from(monkeypatch, datetime.now(UTC))
    created = AsyncMock(return_value=None)
    monkeypatch.setattr(reclaimable_secure, "renter_pod_created_since_cycle_start", created)
    services = build_services()

    async def go(purchase_type, tier="secure", rented=False, rented_since=None):
        created.return_value = rented_since
        rented_data = _live_rental() if rented else RentedExecutorsResponse(executors={})
        if tier:
            rented_data.executor_configs = {default_executor().uuid: ExecutorConfig(tier=tier)}
        specs = {"cloud_purchase": {"provider": "aws", "purchase_type": purchase_type}} if purchase_type else {}
        ctx = context_factory(services=services, state=build_state(specs=specs, rented_data=rented_data))
        return await ReclaimableSecureCheck().run(ctx)

    go.redis = services.redis
    return go


@pytest.mark.parametrize("purchase_type", ["spot", "preemptible"])
@pytest.mark.asyncio
async def test_a_free_secure_node_fails_and_the_provider_reads_what_to_do(run, purchase_type):
    result = await run(purchase_type)

    assert (result.passed, result.fatal, result.updates) == (False, None, {})  # it keeps its verification
    assert ReclaimableSecureCheck.fatal is True
    assert result.event.reason_code == Msg.REJECTED.reason
    assert "can't be Secure" in result.event.remediation and "Change Tier and pick Spot or FLEX" in result.event.remediation


@pytest.mark.parametrize(
    "node",
    [
        {"rented": True},
        {"rented_since": "pod-1"},
        {"tier": "flex"},
        {"tier": "spot"},
        {"tier": None},  # a backend that sends no tier
    ],
)
@pytest.mark.asyncio
async def test_a_rented_a_flex_and_a_spot_node_pass(run, node):
    assert (await run("spot", **node)).passed is True


@pytest.mark.parametrize("purchase_type", ["on-demand", "standard", "not-set", "unknown", None])
@pytest.mark.asyncio
async def test_no_other_answer_fails_a_node(run, purchase_type):
    assert (await run(purchase_type)).passed is True


@pytest.mark.parametrize("no_answer", ["unknown", None])
@pytest.mark.asyncio
async def test_no_answer_does_not_clear_an_earlier_one_and_a_real_answer_does(run, no_answer):
    assert (await run("spot", rented=True)).passed is True

    run.redis.ttl.clear()
    assert (await run(no_answer)).passed is False  # the rental ended
    assert run.redis.ttl == {}  # read, not renewed

    assert (await run("on-demand")).passed is True
    assert (await run(no_answer)).passed is True


@pytest.mark.asyncio
async def test_before_the_announced_time_it_fails_nobody(run, monkeypatch):
    _enforce_from(monkeypatch, datetime.now(UTC) + timedelta(minutes=1))

    result = await run("spot")

    assert (result.passed, result.event.reason_code) == (True, Msg.OK.reason)


@pytest.mark.asyncio
async def test_a_dry_run_reads_the_stored_answer_and_changes_nothing(run, monkeypatch):
    await run("spot")
    run.redis.ttl.clear()
    monkeypatch.setattr(reclaimable_secure.settings, "DRY_RUN", True)

    await run("on-demand")
    await run("preemptible")

    assert run.redis.ttl == {}
    result = await run("unknown")
    assert (result.passed, result.event.what_we_saw["purchase_type"]) == (False, "spot")


@pytest.mark.parametrize("build", ["build_checks", "build_fast_path_checks"])
def test_it_stops_a_run_only_after_the_stale_container_cleanup(build):
    names = [type(check).__name__ for check in getattr(PipelineFactory, build)()]

    at = names.index("ReclaimableSecureCheck")
    assert names.index("StaleContainerCleanupCheck") < at < names.index("TenantEnforcementCheck")
