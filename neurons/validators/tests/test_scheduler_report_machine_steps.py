from dataclasses import replace

import pytest

from helpers import make_context
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.report_machine_steps import RUN_FIELDS, machine_steps_from_observations
from services.task.checks.disk_health import DiskHealthCheck
from services.task.checks.disk_space import SplitDiskCheck
from services.task.checks.pid_host_required import PidHostRequiredCheck
from services.task.checks.tdx_host import TdxHostCheck
from services.task.pipeline import record_accepted_check
from test_executor_image_check import rented_data
from test_scheduler_machine_specs import build_raw_machine_specs


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["first", "empty", "partial", "disk_failed", "rented", "silent", "rental_changed"])
@pytest.mark.parametrize("wave_check", [TdxHostCheck, DiskHealthCheck, PidHostRequiredCheck, SplitDiskCheck])
async def test_machine_step_from_raw_observations_matches_the_accepted_wave_step(case, wave_check):
    raw = build_raw_machine_specs()
    if case == "empty":
        raw = {}
    elif case == "partial":
        raw = {"data_disk_health_scrape_error": "fixture timeout"}
    elif case == "disk_failed":
        raw["data_disk_health"]["dh_write_probe"] = "failed"
        raw["data_executor_pid_mode"] = ""
    elif case == "rented":
        raw["data_executor_pid_mode"] = ""
    if case == "rented":
        raw["data_gpu"]["gpu_count"] = 1
    machine = MachineSpecsReading.model_validate(raw)
    specs = machine.specs
    context = make_context(wave_checks=[])
    rentals = rented_data(miner_hotkey=context.miner_hotkey) if case == "rented" else None
    context = context.model_copy(update={"state": replace(context.state, specs=specs, gpu_count=machine.gpu_count, rented_data=rentals)})
    origin = {"pass_id": "fixture-pass", "executor_uuid": context.executor.uuid, "miner_hotkey": context.miner_hotkey}
    record = {**origin, "rental_unchanged": case != "rental_changed", "specs": None if case == "silent" else specs,
              "owned_rental_gpu_count": 1 if rentals else None, "is_rented": bool(rentals), "rental_pod_ids": ["pod-1"] if rentals else []}
    exchanges = [{**origin, "commands": [{"name": ReadMachineSpecs.name, "outcome": {"reading": raw, "error": None}}]}]

    steps = machine_steps_from_observations(record, exchanges)
    if case in {"silent", "rental_changed"}:
        assert not steps
        return
    check = wave_check()
    result = await check.run(context)
    completed = context.model_copy(update=result.updates)
    record_accepted_check(completed, check, result, context, 1.0, 2.0)

    accepted, = completed.wave_checks
    expected = {k: v for k, v in accepted.items() if k not in {"started_at", "finished_at", "check"}}
    expected["events"] = [{k: v for k, v in event.items() if k not in RUN_FIELDS} for event in accepted["events"]]
    assert steps[check.check_id] == expected


@pytest.mark.parametrize("case", ["different_pass", "different_node", "duplicate", "missing"])
def test_machine_step_does_not_accept_a_document_without_unique_provenance(case):
    origin = {"miner_hotkey": "miner", "executor_uuid": "node", "pass_id": "current"}
    record = {**origin, "rental_unchanged": True, "specs": {}, "is_rented": False, "rental_pod_ids": []}
    exchange = {**origin, "commands": [{"name": ReadMachineSpecs.name, "outcome": {"reading": {}, "error": None}}]}
    if case == "different_pass":
        exchange["pass_id"] = "previous"
    if case == "different_node":
        exchange["executor_uuid"] = "other"
    exchanges = [] if case == "missing" else [exchange, exchange] if case == "duplicate" else [exchange]

    with pytest.raises(ValueError):
        machine_steps_from_observations(record, exchanges)


def test_invalid_cpu_model_leaves_the_other_independent_machine_steps_available():
    origin = {"miner_hotkey": "miner", "executor_uuid": "node", "pass_id": "current"}
    raw = {"data_cpu": {"cpu_model": 1}}
    record = {**origin, "specs": MachineSpecsReading.model_validate(raw).specs, "rental_unchanged": True,
              "is_rented": False, "rental_pod_ids": []}
    exchange = {**origin, "commands": [{"name": ReadMachineSpecs.name, "outcome": {"reading": raw, "error": None}}]}

    steps = machine_steps_from_observations(record, [exchange])

    assert set(steps) == {DiskHealthCheck.check_id, PidHostRequiredCheck.check_id, SplitDiskCheck.check_id}


@pytest.mark.parametrize("rented_gpu_count", [None, 1])
def test_rental_without_proof_that_every_gpu_is_occupied_has_no_reconstructed_split_effect(rented_gpu_count):
    origin = {"miner_hotkey": "miner", "executor_uuid": "node", "pass_id": "current"}
    raw = build_raw_machine_specs()
    raw["data_gpu"]["gpu_count"] = 4
    record = {**origin, "specs": MachineSpecsReading.model_validate(raw).specs, "rental_unchanged": True,
              "is_rented": True, "rental_pod_ids": ["pod-1"], "owned_rental_gpu_count": rented_gpu_count}
    exchange = {**origin, "commands": [{"name": ReadMachineSpecs.name, "outcome": {"reading": raw, "error": None}}]}

    effects = machine_steps_from_observations(record, [exchange])

    assert SplitDiskCheck.check_id not in effects
