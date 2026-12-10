import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.config import settings
from core.validator import Validator
from scheduler.report_specs import build_specs_from_observations
from services import validation_observations
from services.task.models import JobResult
from services.task.checks.tdx_host import TdxHostCheck
from services.task.pipeline import CheckResult, Pipeline


@pytest.mark.asyncio
async def test_attempt_freezes_excluded_fields_and_empty_batches(monkeypatch, sample_executor_info):
    saved = []

    async def save(observation):
        saved.append(observation.payload)

    monkeypatch.setattr(validation_observations, "save_observation", save)
    result = JobResult(executor_info=sample_executor_info, score=1, job_score=1, log_status="ok",
                       log_text="", job_batch_id="batch", observed_at=12.3, incentive_logs=["original"])
    result._wave_checks = [{"check": "example", "outcome": "not_run"}]

    validation_observations.snapshot_wave_attempt(
        [SimpleNamespace(hotkey="first"), SimpleNamespace(hotkey="empty")], {}, 12, "batch",
        {"first": [result], "empty": []},
    )
    result.incentive_logs.append("later")
    await asyncio.gather(*validation_observations.pending_writes)

    assert saved[0]["batches"]["empty"] == []
    stored = saved[0]["batches"]["first"][0]
    assert stored["result"]["observed_at"] == 12.3
    assert stored["result"]["incentive_logs"] == ["original"]
    assert "_mixed_formula_inputs" in stored["result"]
    assert stored["checks"] == result._wave_checks


@pytest.mark.asyncio
async def test_unserializable_observation_does_not_escape_to_wave():
    validation_observations.queue_observation("wave_message", {"invalid": object()})
    assert not validation_observations.pending_writes


@pytest.mark.asyncio
async def test_pipeline_records_only_accepted_updates_and_marks_unreached_checks(context_factory):
    context = context_factory(wave_checks=[])
    check = TdxHostCheck()
    stopping = SimpleNamespace(check_id="stop", fatal=True)
    event = (await check.run(context)).event
    stopping.run = AsyncMock(return_value=CheckResult(passed=False, event=event))
    unreached = SimpleNamespace(check_id="later", fatal=False, run=AsyncMock())
    pipeline = Pipeline([check, stopping, unreached], AsyncMock())

    _, _, finished = await pipeline.run(context)

    accepted, failed, absent = finished.wave_checks
    assert accepted["applied_fields"] == {"state.specs.tdx_host_supported": False}
    assert accepted["outcome"] == "passed" and len(accepted["events"]) == 1
    assert failed["outcome"] == "failed" and failed["fatal"]
    assert absent == {"check": "later", "outcome": "not_run"}
    unreached.run.assert_not_awaited()


@pytest.mark.parametrize("raw,expected", [({}, {}), ({"data_cpu": {"model": "sample"}}, {"cpu": {"model": "sample"}})])
def test_pure_specs_builder_handles_first_and_partial_readings(raw, expected):
    pass_record = {"pass_id": "pass", "executor_uuid": "node", "miner_hotkey": "miner", "rental_unchanged": True,
                   "checks": [], "specs": expected}
    command = {"name": "read_machine_specs/1", "outcome": {"error": None, "reading": raw}}
    exchange = {**pass_record, "commands": [command]}

    assert build_specs_from_observations(pass_record, [exchange]) == expected
    with pytest.raises(ValueError, match="another scheduler pass"):
        build_specs_from_observations(pass_record, [{**exchange, "pass_id": "previous"}])
    with pytest.raises(ValueError, match="one raw document"):
        build_specs_from_observations(pass_record, [])


def test_silent_node_and_changed_rental_do_not_reuse_previous_specs():
    pass_record = {"executor_uuid": "node", "rental_unchanged": True, "checks": [], "specs": None}
    assert build_specs_from_observations(pass_record, []) is None
    assert build_specs_from_observations({**pass_record, "rental_unchanged": False, "specs": {"old": True}}, []) is None


def test_rebuild_uses_only_the_accepted_capability_document():
    record = {"pass_id": "pass", "executor_uuid": "node", "miner_hotkey": "miner", "rental_unchanged": True,
              "checks": [], "specs": None, "host_capabilities_read": True}
    raw = {"data_sysbox_runtime": True, "data_storage_limit_supported": False, "data_egress_ip": "192.0.2.1",
           "data_vloopback_check": {"ok": True}, "split_disk": {"listable_gpu_count": 7}}
    exchange = {**record, "commands": [{"name": "probe_host_capabilities/1", "outcome": {"error": None, "reading": raw}}]}

    assert build_specs_from_observations(record, [exchange]) == {
        "sysbox_runtime": True, "storage_limit_supported": False, "egress_ip": "192.0.2.1"
    }
    assert build_specs_from_observations({**record, "host_capabilities_read": False}, [exchange]) is None
    with pytest.raises(ValueError, match="one raw document"):
        build_specs_from_observations(record, [])


@pytest.mark.asyncio
@pytest.mark.parametrize("comparison", [False, True])
async def test_rental_report_without_a_job_is_published_and_captured_separately(comparison, monkeypatch, sample_executor_info):
    monkeypatch.setattr(settings, "VALIDATION_COMPARISON_ENABLED", comparison)
    save = AsyncMock()
    monkeypatch.setattr(validation_observations, "save_observation", save)
    publish = AsyncMock()
    validator = SimpleNamespace(miner_service=SimpleNamespace(publish_machine_specs=publish), default_extra={})
    result = JobResult(executor_info=sample_executor_info, score=0, job_score=0, log_status="warning",
                       log_text="", job_batch_id="batch", is_rented=True)
    token = validation_observations.wave_attempt_id.set("test-attempt")
    try:
        await Validator.publish_result_missing(validator, {"miner": [result]}, [], {"miner": "owner"}, "batch")
        await asyncio.gather(*validation_observations.pending_writes)
    finally:
        validation_observations.wave_attempt_id.reset(token)

    publish.assert_awaited_once_with([result], "miner", "owner", is_whole_miner_batch=False)
    if comparison:
        save.assert_awaited_once()
        observation = save.await_args.args[0]
        assert observation.source == "wave_missing_results"
        assert observation.payload["attempt_id"] == "test-attempt"
        node, = observation.payload["batches"]["miner"]
        assert node["checks"] is None
        assert node["result"]["is_rented"] and node["result"]["executor_info"]["uuid"] == sample_executor_info.uuid
    else:
        save.assert_not_awaited()


def test_rebuild_records_declared_ports_without_claiming_any_verified_ports():
    record = {"pass_id": "pass", "executor_uuid": "node", "miner_hotkey": "miner", "rental_unchanged": True,
              "checks": [], "specs": {}}
    registration = {"observed_at": 1, "tdx_attestation_passed": False, "gpu_attestation_passed": None,
                    "declared_ports": {"port_range": "40000-40099", "port_mappings": None}}
    exchange = {**record, "registration": registration, "commands": [
        {"name": "read_machine_specs/1", "outcome": {"error": None, "reading": {}}}]}

    assert build_specs_from_observations(record, [exchange]) == {
        "port_range": "40000-40099", "port_mappings": None, "tdx_attestation_passed": False,
    }


@pytest.mark.parametrize("seconds,verdict", [(0.143, "ok"), (None, "failed")])
def test_rebuild_keeps_measured_disk_pressure_fields_only(seconds, verdict):
    record = {"pass_id": "pass", "executor_uuid": "node", "miner_hotkey": "miner", "rental_unchanged": True,
              "checks": [{"check": "disk_pressure", "target": "node", "decision": {"verdict": verdict, "spec_values": None}}],
              "specs": None}
    raw = {"dirty_kb": 2049, "writeback_kb": 1023, "sync_seconds": seconds}
    exchange = {**record, "commands": [{"name": "read_disk_pressure/1", "outcome": {"error": None, "reading": raw}}]}

    pressure = build_specs_from_observations(record, [exchange])["disk_pressure"]

    expected = {"dirty_mb": 2, "writeback_mb": 0, "syncfs_timed_out": seconds is None,
                "pressure": seconds is None, "reason": "syncfs" if seconds is None else None}
    if seconds is not None:
        expected["syncfs_seconds"] = 0.14
    assert pressure == expected
    with pytest.raises(ValueError, match="one raw document"):
        build_specs_from_observations(record, [])


@pytest.mark.parametrize("disk,expected", [
    ({"hard_disk_data_root_used": 900, "hard_disk_data_root_docker_used": 250}, {"disk_kb": 650}),
    ({"hard_disk_data_root_used": 900}, None),
    ({"hard_disk_used": 500, "hard_disk_images": 30, "hard_disk_containers": 40, "hard_disk_volumes": 100}, {"disk_kb": 330}),
])
def test_provider_disk_measurement_uses_only_the_captured_disk_breakdown(disk, expected):
    record = {"pass_id": "pass", "executor_uuid": "node", "miner_hotkey": "miner", "rental_unchanged": True,
              "specs": {}, "checks": []}
    exchange = {**record, "commands": [{
        "name": "read_machine_specs/1", "outcome": {"error": None, "reading": {"data_hard_disk": disk}},
    }]}

    specs = build_specs_from_observations(record, [exchange])

    assert specs.get("provider_side_load") == expected


@pytest.mark.parametrize("marked", [False, True])
def test_rebuilt_ports_preserve_optional_marker_presence(marked):
    stored_fields = {"available_port_count": 2, "port_verify_first_miss": marked}
    check = {"check": "ports", "target": "node", "decision": {"verdict": "ok", "spec_values": stored_fields}}
    record = {"executor_uuid": "node", "rental_unchanged": True, "checks": [check], "specs": None}

    rebuilt = build_specs_from_observations(record, [])

    assert rebuilt == (stored_fields if marked else {"available_port_count": 2})
    assert stored_fields["port_verify_first_miss"] is marked
