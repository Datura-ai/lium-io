import asyncio
import logging
import time
from dataclasses import replace
from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
from neurons.validators.src.services.task.check_runner import CheckRunner
from neurons.validators.src.services.task.check_schedule import (
    Action,
    DecisionInput,
    Measurement,
    Reason,
    Snapshot,
    SnapshotStore,
)
from neurons.validators.src.services.task.checks.capability import (
    CapabilityCheck,
    CapabilityMeasurement,
)
from neurons.validators.src.services.task.checks.port_connectivity import (
    PortConnectivityCheck,
    PortsMeasurement,
)
from neurons.validators.src.services.task.checks.port_count import PortCountCheck
from neurons.validators.src.services.task.checks.verifyx import VerifyXCheck
from neurons.validators.src.services.task.messages import CheckScheduleMessages
from neurons.validators.src.services.task.pipeline import ParallelStage, Pipeline
from neurons.validators.src.services.task.pipeline_factory import PipelineFactory

from core.config import settings
from protocol.vc_protocol.compute_requests import NetworkEMA, RentedExecutorsResponse
from services.const import MIN_PORT_COUNT
from services.matrix_validation_service import ValidationResult
from tests.helpers import build_services, make_context
from tests.test_port_connectivity_check import (
    DummyBackendService,
    DummyConnectivityService,
    DummyRedis,
)
from tests.test_verifyx_check import DummyVerifyXService


def idle_context(services):
    ctx = make_context(services=services)
    state = replace(ctx.state, rented_data=RentedExecutorsResponse(executors={}))
    return ctx.model_copy(update={"state": state})


def port_context(count=MIN_PORT_COUNT):
    return idle_context(services=build_services(
        redis=DummyRedis(), backend=DummyBackendService(),
        connectivity=DummyConnectivityService(success=True, verified_port_count=count),
    ))


def ports(store):
    return Pipeline([PortConnectivityCheck(), PortCountCheck()], AsyncMock(), check_runner=CheckRunner(store))


async def run_pipeline(pipeline, ctx):
    return await pipeline.run(ctx)


def decisions(caplog):
    return [record.msg.extra for record in caplog.records if record.getMessage() == "Check schedule"]


def saved_pass(measured_at):
    return Snapshot(measured_at, Measurement())


def stored_snapshot(store):
    (snapshot,) = store.snapshots.values()
    return snapshot


@pytest.mark.asyncio
async def test_observation_preserves_the_scheduled_window_and_returns_the_live_failure(caplog):
    caplog.set_level(logging.INFO)
    store = SnapshotStore()
    ctx = port_context()
    assert (await run_pipeline(ports(store), ctx))[0]
    first = stored_snapshot(store)

    ctx.services.connectivity.verified_port_count = 1
    passed, events, final = await run_pipeline(ports(store), ctx)

    assert not passed
    assert final.port_count == 1
    assert [event.check_id for event in events] == [PortConnectivityCheck.check_id, PortCountCheck.check_id]
    assert stored_snapshot(store) == first
    initial, repeated = decisions(caplog)
    assert initial["reason"] == Reason.NOTHING_TO_REUSE
    assert repeated["action"] == Action.SKIP
    assert repeated["skipped"] is False
    assert repeated["would_miss_failure"] is False
    assert "verified_port_count" in repeated["changed"]
    assert repeated["pipeline_id"] == ctx.pipeline_id


@pytest.mark.asyncio
async def test_failed_ports_are_measured_again_every_cycle(caplog):
    caplog.set_level(logging.INFO)
    store = SnapshotStore()
    ctx = port_context()
    ctx.services.connectivity.success = False

    await run_pipeline(ports(store), ctx)
    await run_pipeline(ports(store), ctx)
    saved_after_failures = dict(store.snapshots)
    ctx.services.connectivity.success = True
    await run_pipeline(ports(store), ctx)

    assert [line["passed"] for line in decisions(caplog)] == [False, False, True]
    assert {line["reason"] for line in decisions(caplog)} == {Reason.NOTHING_TO_REUSE}
    assert not saved_after_failures


@pytest.mark.asyncio
async def test_cancelled_probe_releases_ownership():
    store = SnapshotStore()
    pipeline = ports(store)
    pipeline.checks[0].run = AsyncMock(side_effect=asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        await run_pipeline(pipeline, port_context())

    assert not store.snapshots and not store.held


def test_a_pass_stands_until_its_interval_ends_or_a_rental_starts():
    previous = saved_pass(100)
    fresh = DecisionInput(previous, 100 + 60, 0, reusable=True)
    expired = DecisionInput(previous, 100 + 7200, 0, reusable=True)

    for check in (PortConnectivityCheck, VerifyXCheck, CapabilityCheck):
        assert check.schedule.decide(fresh).action == Action.SKIP
        assert check.schedule.decide(expired).reason == Reason.INTERVAL_EXPIRED
        assert check.schedule.decide(replace(fresh, invalidated_at=101)).reason == Reason.INVALIDATED
        assert check.schedule.decide(replace(fresh, reusable=False)).reason == Reason.NOT_REUSABLE_THIS_CYCLE


def verifyx_context(network_ema):
    verifyx = DummyVerifyXService(success=True, updated_specs={
        "network": {"download_speed": 1000, "upload_speed": 60},
    })
    ctx = idle_context(services=build_services(verifyx=verifyx))
    rentals = RentedExecutorsResponse(executors={}, network_ema=network_ema(ctx.executor.uuid))
    return ctx.model_copy(update={"state": replace(ctx.state, specs={"gpu": {"count": 2}}, rented_data=rentals)})


@pytest.mark.asyncio
async def test_verifyx_skip_would_publish_the_ema_the_backend_holds(caplog):
    caplog.set_level(logging.INFO)
    runner = CheckRunner(SnapshotStore())
    ctx = verifyx_context(lambda uuid: {uuid: NetworkEMA(ema_verifyx_download_speed=900, ema_verifyx_upload_speed=50)})
    await runner.run(VerifyXCheck(), ctx)

    reused_updates = VerifyXCheck().updates_from_measurement(ctx, None)
    await runner.run(VerifyXCheck(), ctx)

    assert reused_updates["state"].specs["network"]["ema_verifyx_download_speed"] == 900
    assert reused_updates["state"].specs["gpu"] == {"count": 2}
    assert decisions(caplog)[-1]["action"] == Action.SKIP
    assert decisions(caplog)[-1]["would_miss_failure"] is False


@pytest.mark.asyncio
async def test_verifyx_runs_live_while_the_backend_holds_no_ema(caplog):
    caplog.set_level(logging.INFO)
    runner = CheckRunner(SnapshotStore())
    ctx = verifyx_context(lambda uuid: {})
    await runner.run(VerifyXCheck(), ctx)

    await runner.run(VerifyXCheck(), ctx)

    assert decisions(caplog)[-1]["action"] == Action.RUN
    assert decisions(caplog)[-1]["reason"] == Reason.NOT_REUSABLE_THIS_CYCLE


def capability_context(gpu_count):
    validation = AsyncMock()
    validation.validate_gpu_model_and_process_job.return_value = ValidationResult(success=True)
    ctx = idle_context(services=build_services(validation=validation))
    cards = [{"name": "GPU", "uuid": str(index)} for index in range(gpu_count)]
    state = replace(ctx.state, specs={"gpu": {"count": gpu_count, "details": cards}}, gpu_count=gpu_count)
    return ctx.model_copy(update={"state": state})


@pytest.mark.asyncio
async def test_capability_pass_on_a_single_card_is_saved():
    store = SnapshotStore()

    await CheckRunner(store).run(CapabilityCheck(), capability_context(gpu_count=1))

    assert stored_snapshot(store).measurement == CapabilityMeasurement(gpu_metrics=None)


@pytest.mark.asyncio
async def test_capability_pass_without_the_proof_of_all_cards_is_not_saved(caplog):
    caplog.set_level(logging.INFO)
    store = SnapshotStore()

    passed = await CheckRunner(store).run(CapabilityCheck(), capability_context(gpu_count=2))

    assert passed.passed
    assert decisions(caplog)[-1]["measured"] is False
    assert not store.snapshots


def test_capability_measurement_publishes_its_metrics_onto_the_current_state():
    ctx = capability_context(gpu_count=1)

    updates = CapabilityCheck().updates_from_measurement(ctx, CapabilityMeasurement({"tflops": 10}))

    assert updates["state"] == replace(ctx.state, gpu_metrics={"tflops": 10})
    assert CapabilityCheck().updates_from_measurement(ctx, CapabilityMeasurement(None)) == {}


@pytest.mark.asyncio
async def test_port_pass_that_left_a_fault_is_not_saved():
    store = SnapshotStore()
    ctx = port_context()
    ctx.services.connectivity.host_runtime_fault = True

    await CheckRunner(store).run(PortConnectivityCheck(), ctx)

    assert not store.snapshots


@pytest.mark.asyncio
async def test_port_measurement_publishes_what_the_live_pass_did_onto_a_later_context():
    store = SnapshotStore()
    ctx = port_context()
    live = await CheckRunner(store).run(PortConnectivityCheck(), ctx)
    later = ctx.model_copy(update={
        "default_extra": {**ctx.default_extra, "job_batch_id": "later-batch"},
        "state": replace(ctx.state, specs={**ctx.state.specs, "port_verify_first_miss": True, "ram": {"total": 1}}),
    })

    updates = PortConnectivityCheck().updates_from_measurement(later, stored_snapshot(store).measurement)

    reused, measured = updates["state"], live.updates["state"]
    for name in ("verified_port_pairs", "verified_port_count", "probed_port_count", "declared_port_count", "sysbox_runtime"):
        assert getattr(reused, name) == getattr(measured, name)
    assert reused.specs["verified_ports"] == measured.specs["verified_ports"]
    assert reused.specs["ram"] == {"total": 1}
    assert "port_verify_first_miss" not in reused.specs
    assert updates["default_extra"]["job_batch_id"] == "later-batch"
    assert updates["default_extra"]["verified_port_count"] == MIN_PORT_COUNT


@pytest.mark.asyncio
async def test_enabled_skip_publishes_the_saved_ports_without_probing(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    store = SnapshotStore()
    ctx = port_context()
    await run_pipeline(ports(store), ctx)
    saved = stored_snapshot(store)
    monkeypatch.setattr(settings, "CHECK_SCHEDULE_SKIP_ENABLED", True)
    ctx.services.connectivity.called_with = None
    later = ctx.model_copy(update={"pipeline_id": "later-cycle"})

    passed, events, final = await run_pipeline(ports(store), later)

    assert passed
    assert ctx.services.connectivity.called_with is None
    assert final.port_count == MIN_PORT_COUNT
    assert events[0].reason_code == CheckScheduleMessages.MEASUREMENT_REUSED.reason
    assert events[0].pipeline_id == "later-cycle"
    assert stored_snapshot(store) == saved
    assert decisions(caplog)[-1]["skipped"] is True


@pytest.mark.asyncio
async def test_rental_invalidates_a_previous_idle_measurement(caplog):
    caplog.set_level(logging.INFO)
    store = SnapshotStore()
    ctx = port_context()

    await run_pipeline(ports(store), ctx)
    await run_pipeline(ports(store), ctx.model_copy(update={"rented": True}))
    await run_pipeline(ports(store), ctx)

    assert [line["reason"] for line in decisions(caplog)] == [
        Reason.NOTHING_TO_REUSE, Reason.BUSY, Reason.INVALIDATED,
    ]


def schedule_factory(monkeypatch, ctx):
    monkeypatch.setattr(settings, "DRY_RUN", False)
    monkeypatch.setattr("neurons.validators.src.services.task.pipeline_factory.InspectorValidationService", AsyncMock)
    services = ctx.services
    return PipelineFactory(
        ssh_service=services.ssh, redis_service=services.redis,
        validation_service=services.validation, verifyx_validation_service=services.verifyx,
        executor_connectivity_service=services.connectivity,
        backend_client=services.backend, pod_recovery=services.pod_recovery,
    )


@pytest.mark.asyncio
async def test_pipeline_factory_runs_a_real_port_pair_and_records_one_decision(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    ctx = port_context()
    factory = schedule_factory(monkeypatch, ctx)
    checks = factory.build_checks()
    start = next(i for i, check in enumerate(checks) if isinstance(check, PortConnectivityCheck))
    pipeline = factory.build_pipeline(checks[start:start + 2])

    passed, events, final = await run_pipeline(pipeline, ctx)

    assert passed
    assert final.port_count == MIN_PORT_COUNT
    assert len(events) == 2
    decision, = decisions(caplog)
    assert decision["passed"] is True


@pytest.mark.asyncio
async def test_fatal_probe_does_not_ask_the_probe_to_judge_its_own_cached_ports(caplog):
    caplog.set_level(logging.INFO)
    store = SnapshotStore()
    ctx = port_context()
    await run_pipeline(ports(store), ctx)
    closed = MagicMock()
    closed.is_closed.return_value = True

    passed, events, _ = await run_pipeline(ports(store), ctx.model_copy(update={"ssh": closed}))

    assert not passed
    assert len(events) == 1
    interrupted = decisions(caplog)[-1]
    assert interrupted["action"] == Action.SKIP
    assert interrupted["would_miss_failure"] is True
    assert "error" not in interrupted


@pytest.mark.asyncio
async def test_parallel_lanes_keep_their_own_observations(caplog):
    caplog.set_level(logging.INFO)
    store = SnapshotStore()
    ctx = port_context()
    network = DummyVerifyXService(success=True, updated_specs={
        "network": {"download_speed": 1000, "upload_speed": 60},
    })
    ctx = ctx.model_copy(update={
        "services": replace(ctx.services, verifyx=network),
        "state": replace(ctx.state, specs={"gpu": {"count": 2}}),
    })
    stage = ParallelStage([[PortConnectivityCheck(), PortCountCheck()], [VerifyXCheck()]])
    pipeline = Pipeline([stage], AsyncMock(), check_runner=CheckRunner(store))

    passed, _, final = await run_pipeline(pipeline, ctx)

    assert passed
    assert final.port_count == MIN_PORT_COUNT
    assert final.state.specs["network"]["verifyx_download_speed"] == 1000
    assert {line["check_id"] for line in decisions(caplog)} == {
        PortConnectivityCheck.check_id, VerifyXCheck.check_id,
    }


@pytest.mark.asyncio
async def test_failed_probe_releases_the_snapshot_before_retry():
    store = SnapshotStore()
    runner = CheckRunner(store)
    probe = PortConnectivityCheck()
    probe.run = AsyncMock(side_effect=ConnectionError("connection lost"))
    ctx = port_context()

    with pytest.raises(ConnectionError):
        await runner.run(probe, ctx)

    assert not store.snapshots and not store.held
    await runner.run(PortConnectivityCheck(), ctx)
    assert isinstance(stored_snapshot(store).measurement, PortsMeasurement)


def test_store_drops_snapshots_measured_before_the_ttl(monkeypatch):
    store = SnapshotStore(ttl=timedelta(hours=1))
    monkeypatch.setattr("neurons.validators.src.services.task.check_schedule.time.time", lambda: 3700)

    with store.reserve("old"):
        store.save("old", saved_pass(0))
    with store.reserve("recent"):
        store.save("recent", saved_pass(3600))

    assert list(store.snapshots) == ["recent"]


def test_reserved_key_reads_as_measuring_until_released():
    store = SnapshotStore()

    with store.reserve("key"):
        assert store.is_measuring("key")

    assert not store.is_measuring("key")


@pytest.mark.asyncio
async def test_pod_created_after_the_measurement_invalidates_it(caplog):
    caplog.set_level(logging.INFO)
    store = SnapshotStore()
    ctx = port_context()
    await run_pipeline(ports(store), ctx)

    ctx.services.redis.get = AsyncMock(return_value=str(time.time() + 1).encode())
    await run_pipeline(ports(store), ctx)

    assert decisions(caplog)[-1]["reason"] == Reason.INVALIDATED


@pytest.mark.asyncio
async def test_unreadable_pod_create_mark_counts_as_none(caplog):
    caplog.set_level(logging.INFO)
    ctx = port_context()
    ctx.services.redis.get = AsyncMock(return_value=b"not-a-number")

    assert (await run_pipeline(ports(SnapshotStore()), ctx))[0]
    assert decisions(caplog)[-1]["reason"] == Reason.NOTHING_TO_REUSE


@pytest.mark.asyncio
async def test_run_context_carrying_a_decision_field_still_runs_and_logs(caplog):
    caplog.set_level(logging.INFO)
    ctx = port_context()
    ctx = ctx.model_copy(update={"default_extra": {**ctx.default_extra, "gpu_count": 8, "pipeline_id": "outer"}})

    assert (await run_pipeline(ports(SnapshotStore()), ctx))[0]
    assert decisions(caplog)[-1]["pipeline_id"] == ctx.pipeline_id


def test_snapshot_past_the_ttl_reads_as_never_measured(monkeypatch):
    store = SnapshotStore(ttl=timedelta(hours=1))
    clock = iter([0, 3700])
    monkeypatch.setattr("neurons.validators.src.services.task.check_schedule.time.time", lambda: next(clock))
    with store.reserve("key"):
        store.save("key", saved_pass(0))

    with store.reserve("key") as expired:
        assert expired is None
