from math import isfinite
from typing import Any

from scheduler.checks.machine_load import sampled_machine_fields
from scheduler.commands.machine_load import MachineLoadReading, ReadMachineLoad
from scheduler.commands.disk_pressure import ReadDiskPressure
from scheduler.commands.host_capabilities import HostCapabilitiesReading, ProbeHostCapabilities
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from services.gpu_power_limit import GpuPowerRestoreReadResult
from services.task.checks.gpu_power_limit import gpu_details_with_host_limits
from services.task.messages import GpuPowerLimitMessages
from services.task.checks.disk_space import split_disk_sizing
from services.task.checks.provider_side_load import compute_provider_side_load
from services.task.result_handler import _canonicalize_published_gpu_names


def raw_readings_by_command(pass_record: dict, raw_exchanges: list[dict]) -> dict[str, list]:
    # Keep failed commands out and fail closed on a different registration or pass.
    raw_by_command = {}
    for exchange in raw_exchanges:
        if any(exchange[key] != pass_record[key] for key in ("pass_id", "executor_uuid", "miner_hotkey")):
            raise ValueError("Reading belongs to another scheduler pass or node registration")
        for command in exchange["commands"]:
            if command["outcome"]["error"] is None:
                raw_by_command.setdefault(command["name"], []).append(command["outcome"]["reading"])
    return raw_by_command


def observed_split_disk(record: dict, specs: dict, gpu_count: int) -> tuple[bool, dict | None]:
    # An idle or fully allocated node has no free split. Only a partial allocation needs the current storage capability.
    if record.get("rental_unchanged") is not True or type(record.get("is_rented")) is not bool:
        return False, None
    pods = record.get("rental_pod_ids")
    if not isinstance(pods, list) or (not record["is_rented"] and pods):
        return False, None
    if not pods:
        return True, None
    rented = record.get("owned_rental_gpu_count")
    free_gpus = gpu_count - rented if type(rented) is int and rented > 0 else None
    if free_gpus is not None and free_gpus <= 0:
        return True, None
    if "gpu_splitting_min_count" not in record:
        return False, None
    min_count = record["gpu_splitting_min_count"]
    if min_count is None:
        return True, None
    if type(min_count) is not int or min_count <= 0 or free_gpus is None:
        return False, None
    if free_gpus < min_count or specs.get("storage_limit_supported") is False:
        return True, None
    floor = record.get("min_free_disk_gb")
    if specs.get("storage_limit_supported") is not True or type(floor) is not int or floor < 0:
        return False, None
    try:
        free_kb = float(specs["hard_disk"]["free"])
    except (KeyError, TypeError, ValueError):
        return False, None
    if not isfinite(free_kb):
        return False, None
    return True, split_disk_sizing(free_gpus, min_count, free_kb, floor)


def build_specs_from_observations(pass_record: dict, raw_exchanges: list[dict]) -> dict[str, Any] | None:
    # Only this registration's accepted readings and node decisions from the selected pass contribute.
    if not pass_record["rental_unchanged"]:
        return None
    raw_by_command = raw_readings_by_command(pass_record, raw_exchanges)
    specs = None
    if pass_record["specs"] is not None:
        documents = raw_by_command.get(ReadMachineSpecs.name, [])
        if len(documents) != 1:
            raise ValueError("Expected one raw document for the accepted machine reading")
        machine = MachineSpecsReading.model_validate(documents[0])
        specs = _canonicalize_published_gpu_names(machine.specs)
        # Plain reads omit CPU sampling and workload attribution. Only the disk component can be measured here.
        measured_load = compute_provider_side_load(specs, core_count=None, lium_container_keys=None)
        if measured_load.is_measured:
            specs = {**specs, "provider_side_load": measured_load.to_specs_fields()}
    if pass_record.get("host_capabilities_read"):
        documents = raw_by_command.get(ProbeHostCapabilities.name, [])
        if len(documents) != 1:
            raise ValueError("Expected one raw document for the accepted capability reading")
        capabilities = HostCapabilitiesReading.model_validate(documents[0])
        specs = {**(specs or {}), **capabilities.specs}
    if specs is not None:
        # The wave keeps these readings in its event or context, or derives them in later checks.
        for field in ("port_verify_first_miss", "split_disk", "gpu_identity", "vloopback_check"):
            specs.pop(field, None)
    for check in pass_record["checks"]:
        decision = check["decision"]
        if check["target"] != pass_record["executor_uuid"] or not decision or decision["verdict"] == "unknown":
            continue
        if check["check"] == "machine_load":
            documents = raw_by_command.get(ReadMachineLoad.name, [])
            if len(documents) != 1 or specs is None:
                raise ValueError("Expected one raw sample for the accepted machine load")
            fields = sampled_machine_fields(specs, MachineLoadReading.model_validate(documents[0]))
            if fields is None:
                raise ValueError("Accepted load does not match the machine inventory")
            specs = {**specs, **fields}
        if check["check"] == "split_disk":
            # The live check can remember an old capability. Rebuild this publication only from the current reading.
            continue
        if decision["spec_values"]:
            specs = {**(specs or {}), **decision["spec_values"]}
            if check["check"] == "ports" and specs.get("port_verify_first_miss") is False:
                specs.pop("port_verify_first_miss")
        if (check["check"] == "gpu_power_limit" and decision.get("reason") == GpuPowerLimitMessages.SKIPPED_ACTIVE_LIUM_FILLER.reason
                and decision["verdict"] == "ok" and specs is not None and isinstance(specs.get("gpu"), dict)):
            restore = GpuPowerRestoreReadResult.model_validate(check["validator_readings"]["ReadGpuPowerRestoreRecords"])
            host_watts = {record.gpu_uuid: record.watts for record in restore.records if record.executor_id == pass_record["executor_uuid"]}
            if restore.read_failed or host_watts != decision["evidence"]["host_watts"]:
                raise ValueError("Power limit decision differs from the observed restore records")
            if host_watts and isinstance(specs["gpu"].get("details"), list):
                details = gpu_details_with_host_limits(specs["gpu"]["details"], host_watts, {})
                specs = {**specs, "gpu": {**specs["gpu"], "details": details}}
        if check["check"] == "disk_pressure":
            documents = raw_by_command.get(ReadDiskPressure.name, [])
            if len(documents) != 1:
                raise ValueError("Expected one raw document for the accepted disk pressure reading")
            pressure = documents[0]
            seconds = pressure["sync_seconds"]
            measured = {
                "dirty_mb": pressure["dirty_kb"] // 1024,
                "writeback_mb": pressure["writeback_kb"] // 1024,
                "syncfs_timed_out": seconds is None,
                "pressure": decision["verdict"] == "failed",
                "reason": "syncfs" if decision["verdict"] == "failed" else None,
            }
            if seconds is not None:
                measured["syncfs_seconds"] = round(seconds, 2)
            specs = {**(specs or {}), "disk_pressure": measured}
    if pass_record["specs"] is not None:
        _, sizing = observed_split_disk(pass_record, specs, machine.gpu_count)
        if sizing is not None:
            specs["split_disk"] = sizing
    if specs is not None and pass_record.get("is_spot") is not None:
        specs["is_spot"] = pass_record["is_spot"]
    registrations = [exchange["registration"] for exchange in raw_exchanges if exchange.get("registration")]
    if specs is not None and registrations:
        registration = max(registrations, key=lambda observed: observed["observed_at"])
        if "declared_ports" in registration:
            specs.update(registration["declared_ports"])
        specs["tdx_attestation_passed"] = registration["tdx_attestation_passed"]
        if registration["gpu_attestation_passed"] is not None:
            specs["gpu_attestation_passed"] = registration["gpu_attestation_passed"]
    return specs
