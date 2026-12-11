from dataclasses import replace
from unittest.mock import AsyncMock
from uuid import UUID

import pytest

from helpers import build_context_config, make_context
from scheduler.checks.disk_health import DiskHealthCheck as SchedulerDiskHealthCheck
from scheduler.checks.gpu_count import GpuCountCheck
from scheduler.checks.gpu_vram import GpuVramCheck
from scheduler.checks.spec_floor import SpecFloorCheck as SchedulerSpecFloorCheck
from scheduler.checks.tdx_host import TdxHostCheck
from scheduler.commands.host_capabilities import HostCapabilitiesReading
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.report_machine_steps import RUN_FIELDS, hardware_event_context
from services.const import MAX_GPU_COUNT
from services.local_verify_client import LocalVerifyAnswer
from services.task.checks.disk_health import DiskHealthCheck
from services.task.checks.gpu_count import GpuCountCheck as WaveGpuCountCheck
from services.task.checks.gpu_vram_precheck import GpuVramPrecheck
from services.task.checks.machine_spec_scrape import MachineSpecScrapeCheck
from services.task.checks.rented_mid_cycle import RentedMidCycleCheck
from services.task.checks.spec_floor import SpecFloorCheck
from services.task.checks.tdx_host import TdxHostCheck as WaveTdxHostCheck
from services.task.pipeline import Pipeline
from test_executor_image_check import rented_data
from test_scheduler_core import IDLE_NODE, build_row, build_scheduler, run_one_pass
from test_scheduler_machine_specs import build_raw_machine_specs


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["normal", "absent", "partial", "missing_cpu", "silent", "first", "rented", "rental_change", "tdx_supported", "disk_unread", "disk_failed"])
async def test_due_hardware_checks_record_the_wave_verdict_events_and_writes(case, monkeypatch):
    context = make_context(wave_checks=[], config=build_context_config(max_gpu_count=MAX_GPU_COUNT))
    node = replace(IDLE_NODE, executor_id=context.executor.uuid, miner_hotkey=context.miner_hotkey,
                   public_address=context.executor.address, is_rented=case == "rented",
                   rental_pod_ids=frozenset({"pod-1"} if case == "rented" else ()))
    rentals = rented_data(context.miner_hotkey) if case == "rented" else None
    context = context.model_copy(update={"state": replace(context.state, rented_data=rentals)})
    raw = build_raw_machine_specs()
    if case == "missing_cpu":
        del raw["data_cpu"]
    elif case == "disk_unread":
        del raw["data_disk_health"]
    elif case == "disk_failed":
        raw["data_disk_health"]["dh_write_probe"] = "failed"
    elif case == "tdx_supported":
        raw["data_cpu"]["cpu_model"] = "Intel Xeon 6980P"
    elif case == "absent":
        raw = {}
    elif case == "partial":
        raw = {"data_cpu": {"cpu_count": 4}}
    answer = LocalVerifyAnswer("fixture", node.executor_id, "fixture", 0, False, {}, 0, specs=raw)
    read_wave = AsyncMock(side_effect=TimeoutError()) if case == "silent" else AsyncMock(return_value=answer)
    monkeypatch.setattr("services.task.liumd_facts.start_liumd_facts", lambda ctx: read_wave())
    monkeypatch.setattr("core.config.settings.VALIDATION_COMPARISON_ENABLED", True)
    monkeypatch.setattr("core.config.settings.VALIDATOR_LIUMD_EVIDENCE_MODE", "shadow")
    read_change = AsyncMock(return_value="new-renter" if case == "rental_change" else None)
    monkeypatch.setattr("services.task.checks.rented_mid_cycle.renter_pod_created_since_cycle_start", read_change)
    wave = Pipeline([MachineSpecScrapeCheck(), WaveTdxHostCheck(), WaveGpuCountCheck(), GpuVramPrecheck(), SpecFloorCheck(), DiskHealthCheck(),
                     RentedMidCycleCheck()], AsyncMock())
    checks = [TdxHostCheck(), GpuCountCheck(), GpuVramCheck(), SchedulerSpecFloorCheck(), SchedulerDiskHealthCheck()]
    rows = {} if case == "first" else {(node.target_id, check.name): build_row(next_due_at=0) for check in checks}
    fakes = build_scheduler(checks, [node], rows)
    if case == "rental_change":
        fakes.storage.current_node_by_executor_id[node.executor_id] = replace(node, is_rented=True, rental_pod_ids=frozenset({"new-renter"}))
    machine = {} if case == "silent" else {ReadMachineSpecs(): MachineSpecsReading.model_validate(raw)}
    fakes.command_runner.do_many = AsyncMock(return_value=machine)
    observations = []
    monkeypatch.setattr("scheduler.core.queue_observation", lambda source, payload: observations.append((source, payload)))

    wave_passed, _, completed = await wave.run(context)
    await run_one_pass(fakes.scheduler)

    (source, record), = observations
    assert source == "scheduler"
    assert record["rental_unchanged"] == (case != "rental_change")
    assert wave_passed == (case not in {"silent", "absent", "partial", "missing_cpu", "rental_change"})
    for entry in record["checks"]:
        receipt = entry["accepted_check"]
        step, = [step for step in completed.wave_checks if step["check"] == receipt["check"]]
        if step["outcome"] == "not_run":
            if case == "missing_cpu" and entry["check"] == "disk_health":
                assert entry["decision"] is not None and receipt["outcome"] == "passed"
            else:
                assert receipt == step and entry["decision"] is None
            continue
        assert (entry["decision"] is None) == (case == "rental_change")
        expected = {key: value for key, value in step.items() if key not in {"started_at", "finished_at"}}
        for key in expected.keys() - {"events"}:
            assert receipt[key] == expected[key]
        event, = receipt["events"]
        wave_event, = expected["events"]
        if case == "missing_cpu" and entry["check"] == "spec_floor":
            wave_details = dict(wave_event["what_we_saw"])
            assert wave_details.pop("steps_failed") == SpecFloorCheck.check_id
            timed_steps = wave_details.pop("steps")
            assert list(timed_steps) == [step["check"] for step in completed.wave_checks if step["outcome"] != "not_run"]
            assert all(duration >= 0 for duration in timed_steps.values()) and wave_details.pop("steps_total_s") >= 0
            assert "steps" not in event["what_we_saw"]
            wave_event = {**wave_event, "what_we_saw": wave_details}
        assert {k: v for k, v in event.items() if k not in RUN_FIELDS} == {k: v for k, v in wave_event.items() if k not in RUN_FIELDS}
        assert event["context"]["executor_uuid"] == node.executor_id
        assert event["context"]["miner_hotkey"] == node.miner_hotkey
        assert event["context"]["execution_time_ms"] >= 0 and event["context"]["elapsed_time_ms"] >= 0
        assert event["context"]["rented"] is False and event["context"]["renting_in_progress"] is False
        assert "sysbox_runtime" not in event["context"]
        assert event["pipeline_id"] == record["pass_id"]
        assert UUID(event["trace_id"]) and event["when"]
    assert len(record["checks"]) == 5


@pytest.mark.asyncio
async def test_hardware_check_never_records_a_completed_read_against_a_replaced_registration(monkeypatch):
    monkeypatch.setattr("core.config.settings.VALIDATION_COMPARISON_ENABLED", True)
    fakes = build_scheduler([TdxHostCheck()], [IDLE_NODE])
    fakes.command_runner.do_many = AsyncMock(return_value={ReadMachineSpecs(): MachineSpecsReading.model_validate(build_raw_machine_specs())})
    fakes.storage.current_node_by_executor_id[IDLE_NODE.executor_id] = replace(IDLE_NODE, miner_hotkey="new-miner")
    observations = []
    monkeypatch.setattr("scheduler.core.queue_observation", lambda source, payload: observations.append(payload))

    await run_one_pass(fakes.scheduler)

    record, = observations
    check, = record["checks"]
    assert check["decision"] is None and record["specs"] is None
    assert check["accepted_check"] == {"check": WaveTdxHostCheck.check_id, "outcome": "not_run"}


@pytest.mark.parametrize(("capabilities", "minimum", "expected"), [
    (None, None, {"supports_gpu_splitting": False}),
    (None, 2, {}),
    ({"sysbox_runtime": True, "storage_limit_supported": False}, 2, {"sysbox_runtime": True, "supports_gpu_splitting": False}),
    ({"sysbox_runtime": False, "storage_limit_supported": True}, 2, {"sysbox_runtime": False, "supports_gpu_splitting": True}),
])
def test_hardware_receipts_include_only_context_supported_by_the_session_and_same_pass(capabilities, minimum, expected):
    machine = MachineSpecsReading.model_validate(build_raw_machine_specs()).model_copy(
        update={"session_event_context": {"executor_ssh_port": 2200, "executor_ssh_username": "root"}})
    reading = None if capabilities is None else HostCapabilitiesReading.model_validate(capabilities)
    cycle = {"job_batch_id": "2026-12-10 22:00:00"}

    context = hardware_event_context(machine, reading, minimum, cycle)

    assert {key: context[key] for key in ("sysbox_runtime", "supports_gpu_splitting") if key in context} == expected
    assert context["job_batch_id"] == cycle["job_batch_id"]
    assert context["executor_ssh_port"] == 2200 and context["executor_ssh_username"] == "root"
    assert context["gpu_splitting_min_count"] == minimum
    assert "job_batch_id" not in hardware_event_context(machine, reading, minimum, None)
