import asyncio
import json
import logging
from dataclasses import replace
from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
from neurons.validators.src.services.task.check_runner import CheckRunner
from neurons.validators.src.services.task.check_schedule import (
    Action,
    Measurement,
    Reason,
    Snapshot,
    SnapshotStore,
)
from neurons.validators.src.services.task.checks.capability import (
    CapabilityCheck,
    CapabilityMeasurement,
)
from neurons.validators.src.services.task.checks.machine_spec_scrape import MachineSpecScrapeCheck
from neurons.validators.src.services.task.checks.port_connectivity import (
    PortConnectivityCheck,
    PortsMeasurement,
)
from neurons.validators.src.services.task.checks.port_count import PortCountCheck
from neurons.validators.src.services.task.checks.verifyx import VerifyXCheck
from neurons.validators.src.services.task.invalidation import InvalidationReason
from neurons.validators.src.services.task.messages import CheckScheduleMessages
from neurons.validators.src.services.task.pipeline import Context, ParallelStage, Pipeline
from neurons.validators.src.services.task.pipeline_factory import PipelineFactory

from core.config import settings
from protocol.vc_protocol.compute_requests import (
    NetworkEMA,
    RentedExecutor,
    RentedExecutorsResponse,
    RentedPod,
)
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
    state = replace(ctx.state, specs={"boot_id": "boot-1"}, rented_data=RentedExecutorsResponse(executors={}))
    return ctx.model_copy(update={"state": state})


def port_context(count: int = MIN_PORT_COUNT) -> Context:
    ctx = idle_context(services=build_services(
        redis=DummyRedis(), backend=DummyBackendService(),
        connectivity=DummyConnectivityService(success=True, verified_port_count=count, sysbox_runtime=True),
    ))
    # declares the ports the dummy probe answers on (8000 up) and the pod and filler ports below
    return ctx.model_copy(update={"executor": ctx.executor.model_copy(update={"port_range": "8000-40099"})})


def ports(store):
    return Pipeline([PortConnectivityCheck(), PortCountCheck()], AsyncMock(), check_runner=CheckRunner(store))


def scrape_node(runner, ctx):
    # what a passed scrape of a new cycle leaves behind for the scheduled checks
    services = replace(ctx.services, node_states=runner.store.node_states)
    MachineSpecScrapeCheck._remember_node(ctx.model_copy(update={"services": services}), ctx.state)


async def run_check_in_new_cycle(runner, check, ctx):
    scrape_node(runner, ctx)
    return await runner.run(check, ctx)


async def run_pipeline(pipeline, ctx):
    scrape_node(pipeline.check_runner, ctx)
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
async def test_cancelled_probe_leaves_no_snapshot():
    store = SnapshotStore()
    pipeline = ports(store)
    pipeline.checks[0].run = AsyncMock(side_effect=asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        await run_pipeline(pipeline, port_context())

    assert not store.snapshots


def test_a_pass_stands_until_its_interval_ends_or_the_check_cannot_publish_it():
    previous = saved_pass(100)

    for check in (PortConnectivityCheck, VerifyXCheck, CapabilityCheck):
        assert check.schedule.decide(previous, 100 + 60, None, reusable=True).action == Action.SKIP
        assert check.schedule.decide(previous, 100 + 7200, None, reusable=True).reason == Reason.INTERVAL_EXPIRED
        assert check.schedule.decide(previous, 100 + 60, None, reusable=False).reason == Reason.NOT_REUSABLE_THIS_CYCLE
        invalidated = check.schedule.decide(previous, 100 + 60, InvalidationReason.GPUS_CHANGED, reusable=True)
        assert (invalidated.action, invalidated.reason) == (Action.RUN, InvalidationReason.GPUS_CHANGED)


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
    await run_check_in_new_cycle(runner, VerifyXCheck(), ctx)

    reused_updates = VerifyXCheck().updates_from_measurement(ctx, None)
    await run_check_in_new_cycle(runner, VerifyXCheck(), ctx)

    assert reused_updates["state"].specs["network"]["ema_verifyx_download_speed"] == 900
    assert reused_updates["state"].specs["gpu"] == {"count": 2}
    assert decisions(caplog)[-1]["action"] == Action.SKIP
    assert decisions(caplog)[-1]["would_miss_failure"] is False


@pytest.mark.asyncio
async def test_verifyx_runs_live_while_the_backend_holds_no_ema(caplog):
    caplog.set_level(logging.INFO)
    runner = CheckRunner(SnapshotStore())
    ctx = verifyx_context(lambda uuid: {})
    await run_check_in_new_cycle(runner, VerifyXCheck(), ctx)

    await run_check_in_new_cycle(runner, VerifyXCheck(), ctx)

    assert decisions(caplog)[-1]["action"] == Action.RUN
    assert decisions(caplog)[-1]["reason"] == InvalidationReason.NO_SAVED_DOWNLOAD_SPEED


def with_gpus(ctx, gpu_uuids):
    return ctx.model_copy(update={"state": replace(ctx.state, gpu_uuids=gpu_uuids)})


def verifyx_context_with_saved_speed():
    return verifyx_context(lambda uuid: {uuid: NetworkEMA(ema_verifyx_download_speed=900, ema_verifyx_upload_speed=50)})


@pytest.mark.asyncio
async def test_verifyx_runs_live_once_the_node_reports_other_gpus_and_then_skips_again(caplog):
    caplog.set_level(logging.INFO)
    runner = CheckRunner(SnapshotStore())
    ctx = verifyx_context_with_saved_speed()
    await run_check_in_new_cycle(runner, VerifyXCheck(), with_gpus(ctx, "GPU-a"))

    await run_check_in_new_cycle(runner, VerifyXCheck(), with_gpus(ctx, "GPU-b"))
    await run_check_in_new_cycle(runner, VerifyXCheck(), with_gpus(ctx, "GPU-b"))

    assert [line["reason"] for line in decisions(caplog)] == [
        Reason.NOTHING_TO_REUSE, InvalidationReason.GPUS_CHANGED, Reason.FRESH_SUCCESS,
    ]


@pytest.mark.asyncio
async def test_a_card_read_twice_or_in_another_order_is_no_change_of_gpus(caplog):
    caplog.set_level(logging.INFO)
    runner = CheckRunner(SnapshotStore())
    ctx = verifyx_context_with_saved_speed()
    await run_check_in_new_cycle(runner, VerifyXCheck(), with_gpus(ctx, "GPU-a,GPU-b"))

    await run_check_in_new_cycle(runner, VerifyXCheck(), with_gpus(ctx, "GPU-b,GPU-a,GPU-a"))

    assert decisions(caplog)[-1]["reason"] == Reason.FRESH_SUCCESS


@pytest.mark.asyncio
async def test_a_change_seen_by_a_cycle_that_stopped_after_the_scrape_voids_the_measurement(caplog):
    caplog.set_level(logging.INFO)
    runner = CheckRunner(SnapshotStore())
    ctx = verifyx_context_with_saved_speed()
    await run_check_in_new_cycle(runner, VerifyXCheck(), with_gpus(ctx, "GPU-a"))
    scrape_node(runner, with_gpus(ctx, "GPU-b"))

    await run_check_in_new_cycle(runner, VerifyXCheck(), with_gpus(ctx, "GPU-a"))

    assert decisions(caplog)[-1]["reason"] == InvalidationReason.GPUS_CHANGED


@pytest.mark.parametrize("broken_step", ["check_runner.invalidation_reason", "check_schedule.updated_node_state"])
@pytest.mark.asyncio
async def test_invalidation_that_fails_runs_the_check_live(monkeypatch, caplog, broken_step):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(settings, "CHECK_SCHEDULE_SKIP_ENABLED", True)
    store = SnapshotStore()
    ctx = port_context()
    await run_pipeline(ports(store), ctx)
    ctx.services.connectivity.called_with = None
    monkeypatch.setattr(
        f"neurons.validators.src.services.task.{broken_step}", MagicMock(side_effect=TypeError("broken")),
    )

    passed = (await run_pipeline(ports(store), ctx))[0]

    assert passed
    assert ctx.services.connectivity.called_with is not None
    assert decisions(caplog)[-1]["reason"] == InvalidationReason.RULE_FAILED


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


@pytest.mark.parametrize("changed_setup", [{"address": "203.0.113.7"}, {"port_range": "8000-40050"}])
@pytest.mark.asyncio
async def test_enabled_skip_probes_the_ports_again_once_their_setup_changes(monkeypatch, caplog, changed_setup):
    caplog.set_level(logging.INFO)
    store = SnapshotStore()
    ctx = port_context()
    await run_pipeline(ports(store), ctx)
    monkeypatch.setattr(settings, "CHECK_SCHEDULE_SKIP_ENABLED", True)
    ctx.services.connectivity.called_with = None
    changed = ctx.model_copy(update={"executor": ctx.executor.model_copy(update=changed_setup)})

    await run_pipeline(ports(store), changed)

    assert ctx.services.connectivity.called_with is not None
    assert decisions(caplog)[-1]["reason"] == InvalidationReason.PORTS_CHANGED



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
async def test_failed_probe_drops_the_snapshot_before_retry():
    store = SnapshotStore()
    runner = CheckRunner(store)
    probe = PortConnectivityCheck()
    probe.run = AsyncMock(side_effect=ConnectionError("connection lost"))
    ctx = port_context()

    with pytest.raises(ConnectionError):
        await runner.run(probe, ctx)

    assert not store.snapshots
    await runner.run(PortConnectivityCheck(), ctx)
    assert isinstance(stored_snapshot(store).measurement, PortsMeasurement)


def test_store_drops_snapshots_measured_before_the_ttl(monkeypatch):
    store = SnapshotStore(ttl=timedelta(hours=1))
    monkeypatch.setattr("neurons.validators.src.services.task.check_schedule.time.time", lambda: 3700)

    store.save("old", saved_pass(0))
    store.save("recent", saved_pass(3600))

    assert list(store.snapshots) == ["recent"]


@pytest.mark.asyncio
async def test_run_context_carrying_a_decision_field_still_runs_and_logs(caplog):
    caplog.set_level(logging.INFO)
    ctx = port_context()
    ctx = ctx.model_copy(update={"default_extra": {**ctx.default_extra, "gpu_count": 8, "pipeline_id": "outer"}})

    assert (await run_pipeline(ports(SnapshotStore()), ctx))[0]
    assert decisions(caplog)[-1]["pipeline_id"] == ctx.pipeline_id



@pytest.mark.asyncio
async def test_measurement_that_fails_to_publish_runs_the_check_live(caplog):
    caplog.set_level(logging.INFO)
    store = SnapshotStore()
    ctx = port_context()
    await run_pipeline(ports(store), ctx)
    pipeline = ports(store)
    pipeline.checks[0].updates_from_measurement = MagicMock(side_effect=KeyError("broken"))

    passed = (await run_pipeline(pipeline, ctx))[0]

    assert passed
    assert decisions(caplog)[-1]["reason"] == Reason.NOT_REUSABLE_THIS_CYCLE
    assert any(record.getMessage() == "Check schedule failed" for record in caplog.records)


@pytest.mark.asyncio
async def test_comparison_that_fails_still_returns_the_live_result(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    store = SnapshotStore()
    ctx = port_context()
    await run_pipeline(ports(store), ctx)
    monkeypatch.setattr(
        "neurons.validators.src.services.task.check_runner._compare_reused_with_live",
        MagicMock(side_effect=TypeError("broken")),
    )

    passed = (await run_pipeline(ports(store), ctx))[0]

    assert passed
    assert decisions(caplog)[-1]["reason"] == Reason.FRESH_SUCCESS
    assert any(record.getMessage() == "Check schedule failed" for record in caplog.records)


def rented_port_context(pod_ports=(40010, 40011)):
    ctx = port_context()
    rental = RentedExecutor(
        miner_hotkey="miner-hotkey",
        executor_ip_address="127.0.0.1",
        executor_ip_port="22",
        pods=[RentedPod(pod_id="pod-1", container_name="container_pod-1", rented_ports=list(pod_ports))],
    )
    state = replace(ctx.state, rented_data=RentedExecutorsResponse(executors={"executor-123": rental}))
    return ctx.model_copy(update={"state": state})


@pytest.mark.asyncio
async def test_rented_pass_lists_and_saves_the_pod_ports_but_counts_only_the_free_ones():
    store = SnapshotStore()

    live = await CheckRunner(store).run(PortConnectivityCheck(), rented_port_context())

    state = live.updates["state"]
    assert state.specs["verified_ports"][-2:] == [40010, 40011]
    assert state.verified_port_count == MIN_PORT_COUNT
    assert (40010, 40010) not in state.verified_port_pairs
    assert (40010, 40010) in stored_snapshot(store).measurement.verified_port_pairs


@pytest.mark.asyncio
async def test_measurement_saved_during_a_rental_publishes_the_pod_ports_as_free_once_it_ends():
    store = SnapshotStore()
    await CheckRunner(store).run(PortConnectivityCheck(), rented_port_context())

    updates = PortConnectivityCheck().updates_from_measurement(port_context(), stored_snapshot(store).measurement)

    assert updates["state"].verified_port_count == MIN_PORT_COUNT + 2
    assert (40011, 40011) in updates["state"].verified_port_pairs
    assert updates["state"].specs["verified_ports"][-2:] == [40010, 40011]


def test_measurement_publishes_its_list_as_is_and_keeps_a_later_pods_ports_out_of_the_free_ones():
    measurement = PortsMeasurement(((8000, 8000), (40010, 40010)), 2, 2, False)

    updates = PortConnectivityCheck().updates_from_measurement(rented_port_context(), measurement)

    assert updates["state"].verified_port_pairs == [(8000, 8000)]
    assert updates["state"].verified_port_count == 1
    assert updates["state"].specs["verified_ports"] == [8000, 40010]


@pytest.mark.asyncio
async def test_idle_pass_short_of_the_port_floor_is_not_saved():
    store = SnapshotStore()

    live = await CheckRunner(store).run(PortConnectivityCheck(), port_context(count=MIN_PORT_COUNT - 1))

    assert live.passed
    assert not store.snapshots


@pytest.mark.asyncio
async def test_measurement_saved_beside_a_filler_publishes_its_ports_as_free_once_it_ends():
    store = SnapshotStore()
    ctx = port_context()
    with_filler = replace(ctx.state, rented_data=RentedExecutorsResponse(
        executors={}, filler_ports_by_executor={"executor-123": [40020, 40021]},
    ))
    live = await CheckRunner(store).run(PortConnectivityCheck(), ctx.model_copy(update={"state": with_filler}))

    updates = PortConnectivityCheck().updates_from_measurement(ctx, stored_snapshot(store).measurement)

    assert 40020 not in live.updates["state"].specs["verified_ports"]
    assert updates["state"].verified_port_count == MIN_PORT_COUNT + 2
    assert updates["state"].specs["verified_ports"][-2:] == [40020, 40021]


@pytest.mark.asyncio
async def test_rented_pass_on_a_nat_node_saves_the_pod_ports_with_their_mapped_internal_ports():
    store = SnapshotStore()
    ctx = rented_port_context()
    nat = ctx.executor.model_copy(update={"port_mappings": json.dumps([[9010, 40010], [9011, 40011]])})

    await CheckRunner(store).run(PortConnectivityCheck(), ctx.model_copy(update={"executor": nat}))

    saved = stored_snapshot(store).measurement.verified_port_pairs
    assert (9010, 40010) in saved and (9011, 40011) in saved


@pytest.mark.asyncio
async def test_rented_pass_short_of_free_ports_is_saved_when_the_pod_ports_make_up_the_floor():
    store = SnapshotStore()
    ctx = rented_port_context()
    ctx.services.connectivity.verified_port_count = MIN_PORT_COUNT - 2

    await CheckRunner(store).run(PortConnectivityCheck(), ctx)

    assert len(stored_snapshot(store).measurement.verified_port_pairs) == MIN_PORT_COUNT


@pytest.mark.asyncio
async def test_a_filler_listed_under_another_miner_neither_joins_the_measurement_nor_lifts_it_over_the_floor():
    store = SnapshotStore()
    ctx = port_context(count=MIN_PORT_COUNT - 1)
    foreign = replace(ctx.state, rented_data=RentedExecutorsResponse(
        executors={},
        filler_ports_by_executor={"executor-123": [40020, 40021]},
        executor_owner_hotkeys={"executor-123": "another-miner"},
    ))

    await CheckRunner(store).run(PortConnectivityCheck(), ctx.model_copy(update={"state": foreign}))

    assert not store.snapshots


def test_measurement_counts_a_filler_held_port_as_free_but_keeps_it_from_the_rental_probe():
    ctx = port_context()
    with_filler = replace(ctx.state, rented_data=RentedExecutorsResponse(
        executors={}, filler_ports_by_executor={"executor-123": [8001]},
    ))
    measurement = PortsMeasurement(((8000, 8000), (8001, 8001)), 2, 2, False)

    updates = PortConnectivityCheck().updates_from_measurement(
        ctx.model_copy(update={"state": with_filler}), measurement
    )

    assert updates["state"].specs["verified_ports"] == [8000, 8001]
    assert updates["state"].verified_port_count == 2
    assert updates["state"].verified_port_pairs == [(8000, 8000)]


@pytest.mark.parametrize("context", [port_context, rented_port_context])
@pytest.mark.asyncio
async def test_ports_run_live_while_the_scrape_sees_sysbox_down(context, caplog):
    caplog.set_level(logging.INFO)
    runner = CheckRunner(SnapshotStore())
    ctx = context()
    await run_check_in_new_cycle(runner, PortConnectivityCheck(), ctx)
    specs = {**ctx.state.specs, "sysbox_runtime_scrape_error": "sysbox-fs is not running"}
    sysbox_down = ctx.model_copy(update={"state": replace(ctx.state, specs=specs)})

    await run_check_in_new_cycle(runner, PortConnectivityCheck(), sysbox_down)

    assert decisions(caplog)[-1]["reason"] == InvalidationReason.SYSBOX_DOWN
    assert not runner.store.snapshots


def first_pass_of(ctx: Context) -> Context:
    return ctx.model_copy(update={"config": replace(ctx.config, first_pass=True)})


@pytest.mark.asyncio
async def test_express_publishes_the_measurement_an_earlier_cycle_saved(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "CHECK_SCHEDULE_SKIP_ENABLED", True)
    store = SnapshotStore()
    ctx = port_context()
    await run_pipeline(ports(store), ctx)
    saved_by_the_wave = stored_snapshot(store)
    ctx.services.connectivity.called_with = None

    passed, _, final = await run_pipeline(ports(store), first_pass_of(ctx))

    assert passed
    assert ctx.services.connectivity.called_with is None
    assert final.port_count == MIN_PORT_COUNT
    assert stored_snapshot(store) == saved_by_the_wave


@pytest.mark.asyncio
async def test_the_wave_publishes_the_measurement_express_saved(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "CHECK_SCHEDULE_SKIP_ENABLED", True)
    store = SnapshotStore()
    ctx = port_context()
    await run_pipeline(ports(store), first_pass_of(ctx))
    ctx.services.connectivity.called_with = None

    passed, _, _ = await run_pipeline(ports(store), ctx)

    assert passed
    assert ctx.services.connectivity.called_with is None


@pytest.mark.asyncio
async def test_first_pass_gpu_measurement_is_not_saved() -> None:
    store = SnapshotStore()
    ctx = first_pass_of(capability_context(gpu_count=1))

    gpu_check = await CheckRunner(store).run(CapabilityCheck(), ctx)

    assert gpu_check.passed
    assert not store.snapshots


@pytest.mark.asyncio
async def test_first_pass_verifyx_measurement_is_not_saved() -> None:
    store = SnapshotStore()
    ctx = first_pass_of(verifyx_context_with_saved_speed())

    network_check = await CheckRunner(store).run(VerifyXCheck(), ctx)

    assert network_check.passed
    assert not store.snapshots


@pytest.mark.asyncio
async def test_verified_ports_are_not_saved_when_sysbox_is_unavailable() -> None:
    store = SnapshotStore()
    ctx = port_context()
    ctx.services.connectivity.sysbox_runtime = False

    port_check = await CheckRunner(store).run(PortConnectivityCheck(), ctx)

    assert port_check.passed
    assert not store.snapshots


@pytest.mark.asyncio
async def test_verified_ports_are_not_saved_when_the_probe_measured_sysbox_broken() -> None:
    # the connectivity service keeps a rented node's known sysbox_runtime over the probe's own measurement
    store = SnapshotStore()
    ctx = port_context()
    ctx.services.connectivity.sysbox_measured = False

    port_check = await CheckRunner(store).run(PortConnectivityCheck(), ctx)

    assert port_check.passed
    assert port_check.updates["state"].sysbox_runtime
    assert not store.snapshots
