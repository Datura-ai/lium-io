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
    Reason,
    Snapshot,
    SnapshotStore,
    Status,
)
from neurons.validators.src.services.task.checks.capability import CapabilityCheck
from neurons.validators.src.services.task.checks.port_connectivity import PortConnectivityCheck
from neurons.validators.src.services.task.checks.port_count import PortCountCheck
from neurons.validators.src.services.task.checks.verifyx import VerifyXCheck
from neurons.validators.src.services.task.pipeline import ParallelStage, Pipeline
from neurons.validators.src.services.task.pipeline_factory import PipelineFactory

from core.config import settings
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.const import MIN_PORT_COUNT
from services.matrix_validation_service import AllCardsProbe, ValidationResult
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
    assert initial["reason"] == Reason.NEVER_CHECKED
    assert repeated["action"] == Action.SKIP
    assert repeated["match"] is False
    assert repeated["changed"] == {"verified_port_count": [MIN_PORT_COUNT, 1]}
    assert repeated["pipeline_id"] == ctx.pipeline_id


@pytest.mark.asyncio
async def test_forgiven_first_miss_has_no_verdict_and_a_repeated_miss_fails(caplog):
    caplog.set_level(logging.INFO)
    store = SnapshotStore()
    ctx = port_context()
    ctx.services.connectivity.success = False

    await run_pipeline(ports(store), ctx)
    await run_pipeline(ports(store), ctx)
    failure = stored_snapshot(store)
    ctx.services.connectivity.success = True
    await run_pipeline(ports(store), ctx)

    assert [line["actual_status"] for line in decisions(caplog)] == [Status.UNKNOWN, Status.FAIL, Status.PASS]
    assert [line["reason"] for line in decisions(caplog)][1:] == [Reason.NO_VERDICT, Reason.PREVIOUSLY_FAILED]
    assert failure.compared_values == {}


@pytest.mark.asyncio
async def test_cancelled_probe_releases_ownership():
    store = SnapshotStore()
    pipeline = ports(store)
    pipeline.checks[0].run = AsyncMock(side_effect=asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        await run_pipeline(pipeline, port_context())

    assert not store.snapshots and not store.held


def test_expiry_and_rental_are_independent_of_the_last_shadow_run():
    previous = Snapshot(100, ("same",), Status.PASS, {})
    inputs = DecisionInput(previous, 100 + 7200, ("same",), 0)

    assert PortConnectivityCheck.schedule.decide(inputs).reason == Reason.INTERVAL_EXPIRED
    assert VerifyXCheck.schedule.decide(inputs).reason == Reason.INTERVAL_EXPIRED
    assert CapabilityCheck.schedule.decide(inputs).action == Action.SKIP
    assert CapabilityCheck.schedule.decide(replace(inputs, invalidated_at=101)).reason == Reason.INVALIDATED
    assert CapabilityCheck.schedule.decide(replace(inputs, node_setup=("new",))).reason == Reason.NODE_CHANGED


@pytest.mark.asyncio
async def test_verifyx_skip_is_judged_by_the_live_pass(caplog):
    caplog.set_level(logging.INFO)
    store = SnapshotStore()
    runner = CheckRunner(store)
    verifyx = DummyVerifyXService(success=True, updated_specs={
        "network": {"download_speed": 1000, "upload_speed": 60},
    })
    ctx = idle_context(services=build_services(verifyx=verifyx))
    ctx = ctx.model_copy(update={"state": replace(ctx.state, specs={"gpu": {"count": 2}})})
    check = VerifyXCheck()
    await runner.run(check, ctx)

    previous = stored_snapshot(store)
    verifyx.updated_specs["network"]["download_speed"] = 2000
    current = await runner.run(check, ctx)

    assert previous.status == Status.PASS
    assert current.updates["state"].specs["network"]["verifyx_download_speed"] == 2000
    assert stored_snapshot(store) == previous
    assert decisions(caplog)[-1]["action"] == Action.SKIP
    assert decisions(caplog)[-1]["match"] is True


@pytest.mark.asyncio
async def test_all_cards_reuse_still_runs_primary_and_detects_a_failed_proof(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    store = SnapshotStore()
    runner = CheckRunner(store)
    validation = AsyncMock()
    ctx = idle_context(services=build_services(validation=validation))
    cards = [{"name": "GPU", "uuid": str(index)} for index in range(2)]
    specs = {"gpu": {"count": 2, "details": cards}}
    ctx = ctx.model_copy(update={"state": replace(ctx.state, specs=specs, gpu_count=2)})
    proof = AllCardsProbe(True, "", 31, False, [{"ok": True, "card_index": index} for index in range(2)])
    validate = validation.validate_gpu_model_and_process_job
    validate.return_value = ValidationResult(success=True, all_cards=proof)
    await runner.run(CapabilityCheck(), ctx)

    previous = stored_snapshot(store)
    validate.return_value = ValidationResult(success=True, all_cards=replace(proof, passed=False))
    actual = await runner.run(CapabilityCheck(), ctx)

    assert actual.passed
    assert validate.await_count == 2
    assert previous.status == Status.PASS
    assert decisions(caplog)[-1]["action"] == Action.SKIP
    assert decisions(caplog)[-1]["would_miss_failure"]


@pytest.mark.asyncio
async def test_all_cards_proof_is_scheduled_only_where_one_can_exist(caplog):
    caplog.set_level(logging.INFO)
    validation = AsyncMock()
    validation.validate_gpu_model_and_process_job.return_value = ValidationResult(success=True)
    ctx = idle_context(services=build_services(validation=validation))
    store = SnapshotStore()
    runner = CheckRunner(store)

    await runner.run(CapabilityCheck(), ctx.model_copy(update={"state": replace(ctx.state, gpu_count=1)}))
    assert decisions(caplog) == []
    await runner.run(CapabilityCheck(), ctx.model_copy(update={"state": replace(ctx.state, gpu_count=2)}))

    assert decisions(caplog)[-1]["actual_status"] == Status.UNKNOWN
    assert stored_snapshot(store).status == Status.UNKNOWN


@pytest.mark.asyncio
async def test_rental_invalidates_a_previous_idle_measurement(caplog):
    caplog.set_level(logging.INFO)
    store = SnapshotStore()
    ctx = port_context()

    await run_pipeline(ports(store), ctx)
    await run_pipeline(ports(store), ctx.model_copy(update={"rented": True}))
    await run_pipeline(ports(store), ctx)

    assert [line["reason"] for line in decisions(caplog)] == [
        Reason.NEVER_CHECKED, Reason.BUSY, Reason.INVALIDATED,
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
    assert decision["actual_status"] == Status.PASS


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
    assert interrupted["actual_status"] == Status.UNKNOWN
    assert "error" not in interrupted
    assert "would_miss_failure" not in interrupted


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
    assert (stored_snapshot(store)).status == Status.PASS


def test_store_drops_snapshots_measured_before_the_ttl(monkeypatch):
    store = SnapshotStore(ttl=timedelta(hours=1))
    monkeypatch.setattr("neurons.validators.src.services.task.check_schedule.time.time", lambda: 3700)

    with store.reserve("old"):
        store.save("old", Snapshot(0, ("same",), Status.PASS, {}))
    with store.reserve("recent"):
        store.save("recent", Snapshot(3600, ("same",), Status.PASS, {}))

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
    assert decisions(caplog)[-1]["reason"] == Reason.NEVER_CHECKED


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
        store.save("key", Snapshot(0, ("same",), Status.PASS, {}))

    with store.reserve("key") as expired:
        assert expired is None


@pytest.mark.asyncio
async def test_host_runtime_fault_leaves_the_port_probe_without_a_verdict(caplog):
    caplog.set_level(logging.INFO)
    store = SnapshotStore()
    ctx = port_context()
    ctx.services.connectivity.host_runtime_fault = True

    await run_pipeline(ports(store), ctx)

    assert decisions(caplog)[-1]["actual_status"] == Status.UNKNOWN
    assert stored_snapshot(store).status == Status.UNKNOWN


@pytest.mark.asyncio
async def test_port_probe_error_has_no_verdict(caplog):
    caplog.set_level(logging.INFO)
    store = SnapshotStore()
    ctx = port_context()
    ctx.services.connectivity.status = "error"

    await run_pipeline(ports(store), ctx)
    await run_pipeline(ports(store), ctx)

    assert [line["actual_status"] for line in decisions(caplog)] == [Status.UNKNOWN, Status.UNKNOWN]
