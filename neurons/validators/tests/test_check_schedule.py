import asyncio
import logging
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock

import orjson
import pytest
from fakeredis.aioredis import FakeRedis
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
from neurons.validators.src.services.task.checks.liumd_verify import LiumdVerifyCheck
from neurons.validators.src.services.task.checks.port_connectivity import PortConnectivityCheck
from neurons.validators.src.services.task.checks.port_count import PortCountCheck
from neurons.validators.src.services.task.checks.verifyx import VerifyXCheck
from neurons.validators.src.services.task.pipeline import ParallelStage, Pipeline
from neurons.validators.src.services.task.pipeline_factory import PipelineFactory
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.const import MIN_PORT_COUNT
from services.matrix_validation_service import AllCardsProbe, ValidationResult

from core.config import settings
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
    try:
        return await pipeline.run(ctx)
    finally:
        await pipeline.check_runner.drain()


def decisions(caplog):
    return [record.msg.extra for record in caplog.records if record.getMessage() == "Check schedule"]


async def stored_snapshot(redis):
    key, = await redis.keys("schedule:*")
    return Snapshot(**orjson.loads(await redis.get(key)))


@pytest.mark.asyncio
async def test_observation_preserves_the_scheduled_window_and_returns_the_live_failure(caplog):
    caplog.set_level(logging.INFO)
    redis = FakeRedis()
    store = SnapshotStore(redis)
    ctx = port_context()
    assert (await run_pipeline(ports(store), ctx))[0]
    first = await stored_snapshot(redis)

    ctx.services.connectivity.verified_port_count = 1
    passed, events, final = await run_pipeline(ports(store), ctx)

    assert not passed
    assert final.port_count == 1
    assert [event.check_id for event in events] == [PortConnectivityCheck.check_id, PortCountCheck.check_id]
    assert await stored_snapshot(redis) == first
    initial, repeated = decisions(caplog)
    assert initial["reason"] == Reason.NEVER_CHECKED
    assert repeated["action"] == Action.SKIP
    assert repeated["would_miss_failure"]
    assert repeated["match"] is False
    assert repeated["pipeline_id"] == ctx.pipeline_id
    assert repeated["overhead_ms"] >= repeated["read_ms"]


@pytest.mark.asyncio
async def test_port_shortfall_never_seeds_a_pass(caplog):
    caplog.set_level(logging.INFO)
    redis = FakeRedis()
    store = SnapshotStore(redis)
    ctx = port_context(1)

    assert not (await run_pipeline(ports(store), ctx))[0]
    failure = await stored_snapshot(redis)
    ctx.services.connectivity.verified_port_count = MIN_PORT_COUNT
    assert (await run_pipeline(ports(store), ctx))[0]

    assert failure.status == Status.FAIL
    assert failure.updates == {}
    assert decisions(caplog)[-1]["reason"] == Reason.PREVIOUSLY_FAILED
    success = await stored_snapshot(redis)
    assert success.last_failure_at == failure.measured_at
    assert success.last_success_at == success.measured_at


@pytest.mark.asyncio
async def test_restore_keeps_fresh_fields_and_replays_an_unchanged_false(context_factory):
    redis = FakeRedis()
    ctx = port_context()
    await run_pipeline(ports(SnapshotStore(redis)), ctx)
    snapshot = await stored_snapshot(redis)
    current = context_factory(
        pipeline_id="next", state=replace(ctx.state, sysbox_runtime=True, specs={"gpu": {"count": 4}}),
    )

    restored = snapshot.restore(current, PortConnectivityCheck.check_id)

    assert restored.event.pipeline_id == "next"
    assert set(restored.updates) == {"state"}
    state = restored.updates["state"]
    assert state.specs["gpu"] == {"count": 4}
    assert state.sysbox_runtime is False
    assert state.verified_port_pairs[0] == (8000, 8000)
    assert current.state.sysbox_runtime is True
    assert (await PortCountCheck().run(current.model_copy(update=restored.updates))).passed


@pytest.mark.asyncio
async def test_reservation_cannot_be_overwritten_by_expired_owner():
    redis = FakeRedis()
    store = SnapshotStore(redis)
    async with store.reserve("sample", "rental", "created") as first:
        async with store.reserve("sample", "rental", "created") as competing:
            assert competing is None

        await redis.delete("sample:owner")
        async with store.reserve("sample", "rental", "created") as second:
            assert not await store.commit(first, None)
            assert await store.commit(second, None)


@pytest.mark.asyncio
async def test_failure_of_observation_never_retries_or_suppresses_the_probe(caplog):
    caplog.set_level(logging.INFO)
    redis = AsyncMock()
    redis.eval.side_effect = TimeoutError()
    ctx = port_context()
    probe = ctx.services.connectivity
    probe.verify_ports = AsyncMock(wraps=probe.verify_ports)

    passed, _, _ = await run_pipeline(ports(SnapshotStore(redis)), ctx)

    assert passed
    probe.verify_ports.assert_awaited_once()
    assert decisions(caplog)[0]["reason"] == Reason.UNAVAILABLE


@pytest.mark.asyncio
async def test_cancellation_between_probe_and_verdict_releases_ownership():
    redis = FakeRedis()
    pipeline = ports(SnapshotStore(redis))
    pipeline.checks[1].run = AsyncMock(side_effect=asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        await run_pipeline(pipeline, port_context())

    assert not await redis.keys("*")


def test_expiry_and_rental_are_independent_of_the_last_shadow_run():
    previous = Snapshot(100, "same", Status.PASS, 100, None, {})
    inputs = DecisionInput(previous, 100 + 7200, "same", 0)

    assert PortConnectivityCheck.schedule.decide(inputs).reason == Reason.INTERVAL_EXPIRED
    assert VerifyXCheck.schedule.decide(inputs).reason == Reason.INTERVAL_EXPIRED
    assert CapabilityCheck.schedule.decide(inputs).action == Action.SKIP
    assert CapabilityCheck.schedule.decide(replace(inputs, invalidated_at=101)).reason == Reason.INVALIDATED
    assert CapabilityCheck.schedule.decide(replace(inputs, configuration="new")).reason == Reason.CONFIGURATION_CHANGED


@pytest.mark.asyncio
async def test_verifyx_restores_network_fields_without_advancing_ema(caplog):
    caplog.set_level(logging.INFO)
    redis = FakeRedis()
    runner = CheckRunner(SnapshotStore(redis))
    verifyx = DummyVerifyXService(success=True, updated_specs={
        "network": {"download_speed": 1000, "upload_speed": 60},
    })
    ctx = idle_context(services=build_services(verifyx=verifyx))
    ctx = ctx.model_copy(update={"state": replace(ctx.state, specs={"gpu": {"count": 2}})})
    check = VerifyXCheck()
    await runner.run(check, ctx)
    await runner.drain()

    previous = await stored_snapshot(redis)
    verifyx.updated_specs["network"]["download_speed"] = 2000
    current = await runner.run(check, ctx)
    await runner.drain()

    assert previous.status == Status.PASS
    assert current.updates["state"].specs["network"]["verifyx_download_speed"] == 2000
    assert previous.updates["specs"]["network"]["verifyx_download_speed"] == 1000
    assert "updates_match" not in decisions(caplog)[-1]
    assert await stored_snapshot(redis) == previous


@pytest.mark.asyncio
async def test_all_cards_reuse_still_runs_primary_and_detects_a_failed_proof(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(settings, "MATMUL_ALLCARDS_CHECK_ENABLED", True)
    redis = FakeRedis()
    runner = CheckRunner(SnapshotStore(redis))
    validation = AsyncMock()
    ctx = idle_context(services=build_services(validation=validation))
    cards = [{"name": "GPU", "uuid": str(index)} for index in range(2)]
    specs = {"gpu": {"count": 2, "details": cards}}
    ctx = ctx.model_copy(update={"state": replace(ctx.state, specs=specs)})
    proof = AllCardsProbe(True, "", 31, False, [{"ok": True, "card_index": index} for index in range(2)])
    validate = validation.validate_gpu_model_and_process_job
    validate.return_value = ValidationResult(success=True, all_cards=proof)
    await runner.run(CapabilityCheck(), ctx)
    await runner.drain()

    previous = await stored_snapshot(redis)
    validate.return_value = ValidationResult(success=True, all_cards=replace(proof, passed=False))
    actual = await runner.run(CapabilityCheck(), ctx)
    await runner.drain()

    assert actual.passed
    assert validate.await_count == 2
    assert previous.status == Status.PASS
    assert decisions(caplog)[-1]["action"] == Action.SKIP
    assert decisions(caplog)[-1]["would_miss_failure"]
    assert decisions(caplog)[-1]["check_duration_ms"] == 31000
    assert "gpu_metrics" not in previous.updates


@pytest.mark.asyncio
async def test_no_redis_for_an_ordinary_check_or_first_pass():
    redis = AsyncMock()
    runner = CheckRunner(SnapshotStore(redis))
    ctx = port_context()
    first = ctx.model_copy(update={"config": replace(ctx.config, first_pass=True)})

    await runner.run(PortConnectivityCheck(), first)
    await runner.drain()
    await runner.run(PortCountCheck(), ctx)
    await runner.drain()

    redis.eval.assert_not_awaited()


@pytest.mark.asyncio
async def test_lost_reservation_reply_does_not_lock_the_next_cycle(monkeypatch):
    redis = FakeRedis()
    store = SnapshotStore(redis)
    evaluate = redis.eval

    async def lost_reply(*args):
        await evaluate(*args)
        raise TimeoutError

    with monkeypatch.context() as patch:
        patch.setattr(redis, "eval", lost_reply)
        with pytest.raises(TimeoutError):
            async with store.reserve("sample", "node", "created"):
                pytest.fail("The read reply was lost")

    assert not await redis.exists("sample:owner")
    async with store.reserve("sample", "node", "created") as next_run:
        assert next_run is not None
        await store.commit(next_run, None)


@pytest.mark.asyncio
async def test_single_card_failure_forces_retry_but_is_not_a_missed_proof(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(settings, "MATMUL_ALLCARDS_CHECK_ENABLED", True)
    redis = FakeRedis()
    validation = AsyncMock()
    validate = validation.validate_gpu_model_and_process_job
    proof = AllCardsProbe(True, "", 31, False, [{"ok": True, "card_index": index} for index in range(2)])
    validate.side_effect = [
        ValidationResult(success=True, all_cards=proof),
        ValidationResult(success=False, error_message="primary failed", all_cards=proof),
        ValidationResult(success=True, all_cards=proof),
    ]
    ctx = idle_context(services=build_services(validation=validation))
    cards = [{"name": "GPU", "uuid": str(index)} for index in range(2)]
    ctx = ctx.model_copy(update={"state": replace(ctx.state, specs={"gpu": {"count": 2, "details": cards}})})
    runner = CheckRunner(SnapshotStore(redis))

    for _ in range(3):
        await runner.run(CapabilityCheck(), ctx)
        await runner.drain()

    _, failed, retry = decisions(caplog)
    assert failed["check_id"] == "matmul.all_cards"
    assert failed["action"] == Action.SKIP
    assert not failed["would_miss_failure"]
    assert retry["reason"] == Reason.PREVIOUSLY_FAILED


@pytest.mark.asyncio
async def test_rental_invalidates_a_previous_idle_measurement(caplog):
    caplog.set_level(logging.INFO)
    store = SnapshotStore(FakeRedis())
    ctx = port_context()

    await run_pipeline(ports(store), ctx)
    await run_pipeline(ports(store), ctx.model_copy(update={"rented": True}))
    await run_pipeline(ports(store), ctx)

    assert [line["reason"] for line in decisions(caplog)] == [
        Reason.NEVER_CHECKED, Reason.BUSY, Reason.INVALIDATED,
    ]


@pytest.mark.asyncio
async def test_unparseable_snapshot_leaves_the_pipeline_and_next_reservation_intact(caplog):
    caplog.set_level(logging.INFO)
    redis = FakeRedis()
    store = SnapshotStore(redis)
    ctx = port_context()
    await run_pipeline(ports(store), ctx)
    key, = await redis.keys("*")
    await redis.set(key, b"not-json")

    assert (await run_pipeline(ports(store), ctx))[0]
    assert (await run_pipeline(ports(store), ctx))[0]

    assert [line["reason"] for line in decisions(caplog)] == [
        Reason.NEVER_CHECKED, Reason.UNAVAILABLE, Reason.NEVER_CHECKED,
    ]


@pytest.mark.asyncio
async def test_redis_write_failure_preserves_actual_verdict_and_releases_token(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    store = SnapshotStore(FakeRedis())
    commit = store.commit

    async def refuse_save(reservation, snapshot):
        if snapshot:
            raise TimeoutError
        return await commit(reservation, snapshot)

    monkeypatch.setattr(store, "commit", refuse_save)
    passed, _, current = await run_pipeline(ports(store), port_context())

    assert passed
    assert current.port_count == MIN_PORT_COUNT
    assert decisions(caplog)[0]["error"] == "TimeoutError"
    assert not await store.redis.keys("*")


def schedule_factory(monkeypatch, ctx):
    monkeypatch.setattr(settings, "DRY_RUN", False)
    monkeypatch.setattr("neurons.validators.src.services.task.pipeline_factory.InspectorValidationService", AsyncMock)
    services = ctx.services
    services.redis.schedule_redis = FakeRedis()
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
    assert decision["saved"]
    assert decision["actual_status"] == Status.PASS


@pytest.mark.asyncio
async def test_competing_cycle_cannot_publish_during_an_unfinished_port_count(caplog):
    caplog.set_level(logging.INFO)
    store = SnapshotStore(FakeRedis())
    ctx = port_context()
    owner = CheckRunner(store)
    probe = await owner.run(PortConnectivityCheck(), ctx)

    assert (await run_pipeline(ports(store), ctx))[0]
    await owner.run(PortCountCheck(), ctx.model_copy(update=probe.updates))

    await owner.drain()
    competing, finished = decisions(caplog)
    assert competing["reason"] == Reason.IN_PROGRESS
    assert not competing["saved"]
    assert finished["saved"]
    assert (await stored_snapshot(store.redis)).status == Status.PASS


@pytest.mark.asyncio
async def test_fatal_probe_does_not_ask_the_probe_to_judge_its_own_cached_ports(caplog):
    caplog.set_level(logging.INFO)
    store = SnapshotStore(FakeRedis())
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
    store = SnapshotStore(FakeRedis())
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
    assert {line["check_id"] for line in decisions(caplog) if line["saved"]} == {
        PortConnectivityCheck.check_id, VerifyXCheck.check_id,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["_read", "commit"])
async def test_pipeline_finishes_while_schedule_storage_is_blocked(monkeypatch, caplog, operation):
    caplog.set_level(logging.INFO)
    store = SnapshotStore(FakeRedis())
    pipeline = ports(store)
    entered = asyncio.Event()
    release = asyncio.Event()
    original = getattr(store, operation)

    async def blocked(*args):
        entered.set()
        await release.wait()
        return await original(*args)

    monkeypatch.setattr(store, operation, blocked)
    try:
        passed, _, final = await asyncio.wait_for(pipeline.run(port_context()), timeout=2)
        await asyncio.wait_for(entered.wait(), timeout=2)
    finally:
        release.set()
        await pipeline.check_runner.drain()

    assert passed and final.port_count == MIN_PORT_COUNT
    decision, = decisions(caplog)
    assert decision["saved"]
    assert decision["planned_before_start"] is False


@pytest.mark.asyncio
async def test_joint_transport_marks_both_plans_at_the_start_of_the_probe(monkeypatch):
    monkeypatch.setattr(settings, "MATMUL_ALLCARDS_CHECK_ENABLED", True)
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_MATMUL", "enforce")
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_VERIFYX", "enforce")
    ctx = port_context()
    cards = [{"name": "GPU", "uuid": str(index)} for index in range(2)]
    ctx = ctx.model_copy(update={"state": replace(ctx.state, specs={"gpu": {"count": 2, "details": cards}})})
    transport = LiumdVerifyCheck(mode="enforce")
    factory = schedule_factory(monkeypatch, ctx)
    runner = factory.build_pipeline([transport, VerifyXCheck(), CapabilityCheck()]).check_runner
    runner.prepare(transport, ctx)
    pending = list(runner.pending.values())
    assert all(not live.started for live in pending)

    async def probe(ctx):
        assert set(runner.pending) == {VerifyXCheck.check_id, CapabilityCheck.check_id}
        assert all(live.started for live in pending)
        return await PortConnectivityCheck().run(ctx)

    monkeypatch.setattr(transport, "run", probe)
    try:
        await runner.run(transport, ctx)
    finally:
        runner.close()
        await runner.drain()

    assert len(pending) == 2


@pytest.mark.asyncio
async def test_failed_probe_releases_the_snapshot_before_retry():
    store = SnapshotStore(FakeRedis())
    runner = CheckRunner(store)
    probe = PortConnectivityCheck()
    probe.run = AsyncMock(side_effect=ConnectionError("connection lost"))
    ctx = port_context()

    with pytest.raises(ConnectionError):
        await runner.run(probe, ctx)
    await runner.drain()

    assert not await store.redis.keys("*")
    measured = await runner.run(PortConnectivityCheck(), ctx)
    await runner.run(PortCountCheck(), ctx.model_copy(update=measured.updates))
    await runner.drain()
    assert (await stored_snapshot(store.redis)).status == Status.PASS


@pytest.mark.asyncio
async def test_unused_prefetch_returns_the_previous_snapshot_unchanged():
    store = SnapshotStore(FakeRedis())
    ctx = port_context()
    await run_pipeline(ports(store), ctx)
    previous = await stored_snapshot(store.redis)
    runner = CheckRunner(store)

    runner.prepare(PortConnectivityCheck(), ctx)
    runner.close()
    await runner.drain()

    assert await stored_snapshot(store.redis) == previous
