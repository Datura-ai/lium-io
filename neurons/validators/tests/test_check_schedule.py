import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import orjson
import pytest
from fakeredis.aioredis import FakeRedis
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.matrix_validation_service import ProofTiming
from services.redis_service import RedisService, create_started_at_key
from services.task.check_schedule import CheckName, Outcome, Reason, ScheduleObserver
from services.task.checks.capability import CapabilityCheck
from services.task.checks.port_connectivity import PortConnectivityCheck
from services.task.checks.port_count import PortCountCheck
from services.task.checks.verifyx import VerifyXCheck
from services.task.messages import (
    CapabilityMessages,
    LiumdVerifyMessages,
    PortConnectivityMessages,
    PortCountMessages,
    VerifyXMessages,
    render_message,
)
from services.task.pipeline import Pipeline

from tests.helpers import build_services, build_state, make_context
from tests.test_port_connectivity_check import (
    DummyBackendService,
    DummyConnectivityService,
    DummyRedis,
)
from tests.test_verifyx_check import _run_ema_cycle


@pytest.fixture
def node():
    redis = DummyRedis()
    redis.schedule_redis = FakeRedis()
    services = build_services(
        redis=redis, backend=DummyBackendService(),
        connectivity=DummyConnectivityService(success=True, verified_port_count=3),
    )
    gpu = {"count": 2, "details": [{"name": "A", "uuid": "one"}, {"name": "A", "uuid": "two"}]}
    return make_context(services=services, state=build_state(
        specs={"gpu": gpu}, rented_data=RentedExecutorsResponse(executors={}),
    ))


def event(ctx, check, message):
    return render_message(message, ctx=ctx, check_id=check.check_id, extra={"execution_time_ms": 5000})


@pytest.mark.asyncio
async def test_port_verdict_and_duration_come_from_distinct_steps(node):
    observer = ScheduleObserver()
    probe = node.services.connectivity
    for now, count, expected in [(1, 2, Reason.FIRST), (2, 3, Reason.RETRY), (3, 2, Reason.REUSE)]:
        probe.verified_port_count = count
        pipeline = Pipeline([PortConnectivityCheck(), PortCountCheck()], sink=AsyncMock())
        passed, events, final = await pipeline.run(node)
        original = [e.model_dump() for e in events]

        report = await observer.compare(final, events, ProofTiming(), now)

        ports = report["checks"][CheckName.PORTS]
        assert ports["reason"] == expected
        assert ports["elapsed_ms"] == events[0].context["execution_time_ms"]
        assert ports["actual"] == (Outcome.PASS if passed else Outcome.FAIL)
        assert ports["would_miss_failure"] == (now == 3)
        assert original == [e.model_dump() for e in events]
    assert not passed


@pytest.mark.asyncio
async def test_shadow_pass_does_not_slide_the_interval(node):
    events = [event(node, VerifyXCheck, VerifyXMessages.VERIFY_SUCCESS)]
    observer = ScheduleObserver()

    reports = [await observer.compare(node, events, ProofTiming(), now) for now in (1, 3600001, 7200001)]

    assert [r["checks"][CheckName.VERIFYX]["reason"] for r in reports] == [
        Reason.FIRST, Reason.REUSE, Reason.EXPIRED
    ]


@pytest.mark.asyncio
async def test_missing_or_deferred_measurement_cannot_seed_a_pass(node):
    events = [event(node, PortConnectivityCheck, PortConnectivityMessages.VERIFY_DEFERRED),
              event(node, PortCountCheck, PortCountMessages.PORT_COUNT_RECORDED),
              event(node, VerifyXCheck, VerifyXMessages.FILLER_SKIPPED),
              event(node, CapabilityCheck, CapabilityMessages.VERIFY_OK)]

    report = await ScheduleObserver().compare(node, events, ProofTiming(), 1)

    assert report == {}
    assert await node.services.redis.schedule_redis.dbsize() == 0


@pytest.mark.asyncio
async def test_pending_verifyx_is_unknown(node):
    reading = event(node, VerifyXCheck, VerifyXMessages.VERIFY_SUCCESS)
    reading.what_we_saw["cold_sample_retry"] = "pending"

    report = await ScheduleObserver().compare(node, [reading], ProofTiming(), 1)

    assert report["checks"][CheckName.VERIFYX]["actual"] == Outcome.UNKNOWN


@pytest.mark.asyncio
async def test_full_proof_is_independent_of_the_outer_success(node):
    observer = ScheduleObserver()
    events = [event(node, CapabilityCheck, CapabilityMessages.VERIFY_OK)]
    await observer.compare(node, events, ProofTiming(True, 1234), 1)

    report = await observer.compare(node, events, ProofTiming(False, 2356), 2)
    following = await observer.compare(node, events, ProofTiming(True, 89), 3)

    proof = report["checks"][CheckName.ALL_CARDS]
    assert proof["would_miss_failure"]
    assert proof["elapsed_ms"] == 2356
    assert following["checks"][CheckName.ALL_CARDS]["reason"] == Reason.RETRY


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["count", "name", "uuid"])
async def test_hardware_change_requires_a_new_proof(node, change):
    observer = ScheduleObserver()
    events = [event(node, CapabilityCheck, CapabilityMessages.VERIFY_OK)]
    await observer.compare(node, events, ProofTiming(True, 1), 1)
    gpu = node.state.specs["gpu"]
    if change == "count":
        gpu["count"] = 3
    else:
        gpu["details"][1][change] = "new"

    report = await observer.compare(node, events, ProofTiming(True, 2), 2)

    assert report["checks"][CheckName.ALL_CARDS]["reason"] == Reason.CHANGED


@pytest.mark.asyncio
async def test_busy_cycle_without_events_invalidates_an_idle_sample(node):
    observer = ScheduleObserver()
    events = [event(node, CapabilityCheck, CapabilityMessages.VERIFY_OK)]
    await observer.compare(node, events, ProofTiming(True, 1), 1)
    fillers = node.state.rented_data.filler_containers_by_executor
    fillers[node.executor.uuid] = "busy"
    await observer.compare(node, [], ProofTiming(), 2)
    fillers.clear()

    report = await observer.compare(node, events, ProofTiming(True, 1), 3)

    assert report["checks"][CheckName.ALL_CARDS]["reason"] == Reason.RENTAL


@pytest.mark.asyncio
async def test_stale_cycle_keeps_the_newer_snapshot(node):
    events = [event(node, VerifyXCheck, VerifyXMessages.VERIFY_SUCCESS)]
    observer = ScheduleObserver()
    redis = node.services.redis.schedule_redis
    await observer.compare(node, events, ProofTiming(), 5)

    report = await observer.compare(node, events, ProofTiming(), 2)

    assert report["stale"]
    key, = await redis.keys()
    assert orjson.loads(await redis.get(key))["started_ms"] == 5
    assert await redis.ttl(key) > 0


@pytest.mark.asyncio
async def test_observer_handles_unavailable_redis_outside_the_pipeline(node, caplog):
    events = [event(node, VerifyXCheck, VerifyXMessages.VERIFY_SUCCESS)]
    observer = ScheduleObserver()
    node.services.redis.schedule_redis.mget = AsyncMock(side_effect=TimeoutError)

    observer.submit(node, events, ProofTiming(), 1)
    await asyncio.gather(*observer.pending)

    assert "Check schedule observation failed" in caplog.text
    assert not observer.pending


@pytest.mark.asyncio
@pytest.mark.parametrize("full_pass", [True, None])
async def test_primary_failure_requires_another_full_proof(node, full_pass):
    observer = ScheduleObserver()
    passed = [event(node, CapabilityCheck, CapabilityMessages.VERIFY_OK)]
    failed = [event(node, CapabilityCheck, CapabilityMessages.VERIFY_FAILED)]
    await observer.compare(node, passed, ProofTiming(True, 1), 1)

    report = await observer.compare(node, failed, ProofTiming(full_pass, 2), 2)
    following = await observer.compare(node, passed, ProofTiming(True, 3), 3)

    if full_pass:
        assert report["checks"][CheckName.ALL_CARDS]["actual"] == Outcome.PASS
        assert not report["checks"][CheckName.ALL_CARDS]["would_miss_failure"]
    assert following["checks"][CheckName.ALL_CARDS]["reason"] == Reason.RETRY


@pytest.mark.asyncio
async def test_background_observation_logs_redis_costs(node, caplog):
    observer = ScheduleObserver()
    events = [event(node, CapabilityCheck, CapabilityMessages.VERIFY_OK)]

    with caplog.at_level("INFO"):
        observer.submit(node, events, ProofTiming(True, 135), 1)
        await asyncio.gather(*observer.pending)

    log = next(r.msg.extra for r in caplog.records if r.message == "Validation schedule observation")
    assert log["saved"]
    assert log["schedule_ms"] >= max(log["read_ms"], log["write_ms"])
    assert log["checks"][CheckName.ALL_CARDS]["elapsed_ms"] == 135


@pytest.mark.asyncio
async def test_unscored_express_run_cannot_seed_the_schedule(node):
    express = node.model_copy(update={"deadline_monotonic": 123.0, "config": replace(node.config, first_pass=True)})
    events = [event(node, CapabilityCheck, CapabilityMessages.VERIFY_OK)]

    report = await ScheduleObserver().compare(express, events, ProofTiming(True, 2), 2)

    assert report == {}
    assert await node.services.redis.schedule_redis.dbsize() == 0


@pytest.mark.asyncio
async def test_an_overlapping_writer_cannot_overwrite_the_newer_snapshot(node):
    observer = ScheduleObserver()
    events = [event(node, CapabilityCheck, CapabilityMessages.VERIFY_OK)]
    redis = node.services.redis.schedule_redis
    save = redis.eval

    async def finish_newer_cycle_first(*args):
        redis.eval = save
        await observer.compare(node, events, ProofTiming(False, 5), 3)
        return await save(*args)

    redis.eval = finish_newer_cycle_first
    report = await observer.compare(node, events, ProofTiming(True, 1), 2)
    following = await observer.compare(node, events, ProofTiming(True, 1), 4)

    assert report["stale"]
    assert following["checks"][CheckName.ALL_CARDS]["reason"] == Reason.RETRY


@pytest.mark.asyncio
async def test_missing_verifyx_reading_cannot_seed_reuse(node, context_factory):
    incomplete = await _run_ema_cycle(context_factory, download="fast")
    assert incomplete.passed
    observer = ScheduleObserver()

    first = await observer.compare(node, [incomplete.event], ProofTiming(), 1)
    complete = event(node, VerifyXCheck, VerifyXMessages.VERIFY_SUCCESS)
    following = await observer.compare(node, [complete], ProofTiming(), 2)

    assert first["checks"][CheckName.VERIFYX]["actual"] == Outcome.UNKNOWN
    assert following["checks"][CheckName.VERIFYX]["reason"] == Reason.RETRY


def test_observer_does_not_borrow_a_scoring_connection():
    service = RedisService()
    assert service.schedule_redis.connection_pool is not service.redis.connection_pool
    assert service.schedule_redis.connection_pool.max_connections == 4


@pytest.mark.asyncio
async def test_short_rental_between_two_idle_observations_invalidates_the_proof(node):
    observer = ScheduleObserver()
    events = [event(node, CapabilityCheck, CapabilityMessages.VERIFY_OK)]
    await observer.compare(node, events, ProofTiming(True, 1), 1000)
    stamp = create_started_at_key(node.miner_hotkey, node.executor.uuid)
    await node.services.redis.schedule_redis.set(stamp, "1.5")

    after = await observer.compare(node, events, ProofTiming(True, 1), 2000)
    following = await observer.compare(node, events, ProofTiming(True, 1), 3000)

    assert after["checks"][CheckName.ALL_CARDS]["reason"] == Reason.RENTAL
    assert following["checks"][CheckName.ALL_CARDS]["reason"] == Reason.REUSE


@pytest.mark.asyncio
async def test_first_miss_does_not_hide_a_definitive_port_count_failure(node):
    node.state.specs["port_verify_first_miss"] = True
    events = [
        event(node, PortConnectivityCheck, PortConnectivityMessages.VERIFY_OK),
        event(node, PortCountCheck, PortCountMessages.INSUFFICIENT_PORTS),
    ]

    report = await ScheduleObserver().compare(node, events, ProofTiming(), 1)

    assert report["checks"][CheckName.PORTS]["actual"] == Outcome.FAIL


@pytest.mark.asyncio
async def test_liumd_error_before_capability_invalidates_previous_proof(node):
    observer = ScheduleObserver()
    events = [event(node, CapabilityCheck, CapabilityMessages.VERIFY_OK)]
    await observer.compare(node, events, ProofTiming(True, 1), 1)
    failure = render_message(LiumdVerifyMessages.ENFORCE_FAILED, ctx=node, check_id="executor.liumd_enforce")

    await observer.compare(node, [failure], ProofTiming(), 2)
    following = await observer.compare(node, events, ProofTiming(True, 1), 3)

    assert following["checks"][CheckName.ALL_CARDS]["reason"] == Reason.RETRY


@pytest.mark.asyncio
async def test_newer_writer_rechecks_an_older_write_that_won_the_race(node):
    observer = ScheduleObserver()
    events = [event(node, CapabilityCheck, CapabilityMessages.VERIFY_OK)]
    redis = node.services.redis.schedule_redis
    save = redis.eval

    async def finish_older_cycle_first(*args):
        redis.eval = save
        await observer.compare(node, events, ProofTiming(True, 5), 1)
        return await save(*args)

    redis.eval = finish_older_cycle_first
    failed = [event(node, CapabilityCheck, CapabilityMessages.VERIFY_FAILED)]
    report = await observer.compare(node, failed, ProofTiming(True, 1), 2)
    following = await observer.compare(node, events, ProofTiming(True, 1), 3)

    assert report["saved"]
    assert following["checks"][CheckName.ALL_CARDS]["reason"] == Reason.RETRY


@pytest.mark.asyncio
async def test_combined_liumd_verifyx_keeps_the_outcome_without_a_fake_duration(node):
    local = node.model_copy(update={"state": replace(node.state, liumd_verifyx=object())})
    events = [event(local, VerifyXCheck, VerifyXMessages.VERIFY_SUCCESS)]

    report = await ScheduleObserver().compare(local, events, ProofTiming(), 1)

    verifyx = report["checks"][CheckName.VERIFYX]
    assert verifyx["actual"] == Outcome.PASS
    assert verifyx["elapsed_ms"] is None


@pytest.mark.asyncio
async def test_retry_emitted_as_an_extra_event_does_not_report_partial_time(node):
    first = event(node, VerifyXCheck, VerifyXMessages.VERIFY_SUCCESS)
    first.what_we_saw["cold_sample_retry"] = "pending"
    retry = event(node, VerifyXCheck, VerifyXMessages.VERIFY_FAILED)
    retry.context.pop("execution_time_ms")

    report = await ScheduleObserver().compare(node, [first, retry], ProofTiming(), 1)

    verifyx = report["checks"][CheckName.VERIFYX]
    assert verifyx["actual"] == Outcome.FAIL
    assert verifyx["elapsed_ms"] is None


@pytest.mark.asyncio
async def test_busy_cycle_does_not_rewrite_an_existing_busy_snapshot(node):
    observer = ScheduleObserver()
    busy = node.model_copy(update={"rented": True})
    await observer.compare(busy, [], ProofTiming(), 1)
    redis = node.services.redis.schedule_redis
    redis.eval = AsyncMock()

    await observer.compare(busy, [], ProofTiming(), 2)

    redis.eval.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_probe_precedes_first_miss_when_count_is_available(node):
    node.state.specs["port_verify_first_miss"] = True
    events = [
        event(node, PortConnectivityCheck, PortConnectivityMessages.VERIFY_FAILED),
        event(node, PortCountCheck, PortCountMessages.PORT_COUNT_RECORDED),
    ]

    report = await ScheduleObserver().compare(node, events, ProofTiming(), 1)

    assert report["checks"][CheckName.PORTS]["actual"] == Outcome.FAIL
