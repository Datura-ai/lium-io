"""Check effects that can be rebuilt from one accepted machine document, conditional on reaching the check."""
from dataclasses import asdict

from core.config import settings
from scheduler.commands.host_capabilities import HostCapabilitiesReading, ProbeHostCapabilities
from scheduler.checks.base import Decision, Verdict
from scheduler.checks.disk_health import DiskHealthCheck as SchedulerDiskHealthCheck
from scheduler.checks.gpu_count import GpuCountCheck as SchedulerGpuCountCheck
from scheduler.checks.gpu_model_valid import GpuModelValidCheck as SchedulerGpuModelValidCheck, GpuModelValidFailure
from scheduler.checks.gpu_vram import GpuVramCheck
from scheduler.checks.grace_host_arch import GraceHostArchCheck as SchedulerGraceHostArchCheck
from scheduler.checks.pid_host_required import PidHostRequiredCheck as SchedulerPidHostRequiredCheck
from scheduler.checks.spec_floor import SpecFloorCheck as SchedulerSpecFloorCheck
from scheduler.checks.tdx_host import TdxHostCheck as SchedulerTdxHostCheck
from scheduler.targets import Node
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.report_specs import observed_split_disk, raw_readings_by_command
from services.const import GPU_MODEL_RATES
from services.task.checks.disk_health import DiskHealthCheck, disk_health_message
from services.task.checks.disk_space import SplitDiskCheck
from services.task.checks.gpu_count import GpuCountCheck
from services.task.checks.gpu_fingerprint import split_uuids
from services.task.checks.gpu_model_valid import GpuModelValidCheck
from services.task.checks.gpu_vram_precheck import GpuVramPrecheck
from services.task.checks.grace_host_arch import GraceHostArchCheck, grace_host_arch_message
from services.task.checks.pid_host_required import PidHostRequiredCheck, pid_host_message
from services.task.checks.post_rental_gpu_recheck import gpu_drop_marker, marker_key
from services.task.checks.rented_gpu_drop import _listed_uuids
from services.task.checks.spec_floor import SpecFloorCheck
from services.task.checks.tdx_host import TdxHostCheck
from services.task.messages import DiskSpaceMessages, GpuCountMessages, GpuVramMessages, MessageTemplate, SpecFloorMessages, TdxHostMessages, render_message
from services.task.pipeline import CheckResult, updates_with_clear_verified_job_evidence

RUN_FIELDS = {"pipeline_id", "trace_id", "when", "context"}
MACHINE_CHECKS = {
    SchedulerDiskHealthCheck.name: DiskHealthCheck,
    SchedulerSpecFloorCheck.name: SpecFloorCheck,
    SchedulerTdxHostCheck.name: TdxHostCheck,
    SchedulerGpuCountCheck.name: GpuCountCheck,
    SchedulerGpuModelValidCheck.name: GpuModelValidCheck,
    GpuVramCheck.name: GpuVramPrecheck,
    SchedulerGraceHostArchCheck.name: GraceHostArchCheck,
    SchedulerPidHostRequiredCheck.name: PidHostRequiredCheck,
}


def check_effect(check_id: str, fatal: bool, passed: bool, template: MessageTemplate, what: dict,
                 applied_fields: dict) -> dict:
    event = render_message(template, ctx=None, check_id=check_id, what=what)
    return {"outcome": "passed" if passed else "failed", "events": [event.model_dump(mode="json", exclude=RUN_FIELDS)],
            "applied_fields": applied_fields, "removed_specs": [], "halt": False, "fatal": fatal, "held_from_last_read": False}


def machine_steps_from_observations(record: dict, exchanges: list[dict]) -> dict[str, dict]:
    # These checks have no external effects. A new rental or an unanswered command supplies no current-machine result.
    if record.get("rental_unchanged") is not True or record.get("specs") is None:
        return {}
    readings = raw_readings_by_command(record, exchanges)
    documents = readings.get(ReadMachineSpecs.name, [])
    if len(documents) != 1:
        raise ValueError("Expected one raw document for the accepted machine reading")
    machine = MachineSpecsReading.model_validate(documents[0])
    specs = machine.specs
    template, what = disk_health_message(specs)
    effects = {DiskHealthCheck.check_id: check_effect(DiskHealthCheck.check_id, DiskHealthCheck.fatal, True,
                                                       template, what, {})}
    cpu = specs.get("cpu") or {}
    if isinstance(cpu, dict) and isinstance(cpu.get("model") or "", str):
        template, what = TdxHostCheck.capability_message(specs)
        supported = what["tdx_host_supported"]
        applied = {"state.specs.tdx_host_supported": supported} if specs.get("tdx_host_supported") != supported else {}
        effects[TdxHostCheck.check_id] = check_effect(TdxHostCheck.check_id, TdxHostCheck.fatal, True, template, what, applied)
    pods = record.get("rental_pod_ids")
    if type(record.get("is_rented")) is bool and isinstance(pods, list) and (record["is_rented"] or not pods):
        is_rented = record["is_rented"] and bool(pods)
        split_specs = dict(specs)
        if record.get("host_capabilities_read"):
            capability, = readings[ProbeHostCapabilities.name]
            split_specs.update(HostCapabilitiesReading.model_validate(capability).specs)
        known, sizing = observed_split_disk(record, split_specs, machine.gpu_count)
        if known:
            applied = {"state.specs.split_disk": sizing} if sizing is not None and specs.get("split_disk") != sizing else {}
            effects[SplitDiskCheck.check_id] = check_effect(
                SplitDiskCheck.check_id, SplitDiskCheck.fatal, True, DiskSpaceMessages.SPLIT_DISK, {"split_disk": sizing}, applied,
            )
        pid_mode = specs.get("executor_pid_mode")
        template, passed = pid_host_message(pid_mode, is_rented)
        effects[PidHostRequiredCheck.check_id] = check_effect(
            PidHostRequiredCheck.check_id, PidHostRequiredCheck.fatal, passed, template,
            {"executor_pid_mode": pid_mode, "is_rented": is_rented}, {},
        )
    return effects


def model_recheck_from_observations(record: dict, exchanges: list[dict]) -> dict | None:
    # The earlier verified inventory identifies the missing cards. An independently observed empty anchor is valid.
    if record.get("rental_unchanged") is not True or record.get("specs") is None:
        return None
    checks = [entry for entry in record["checks"] if entry["target"] == record["executor_uuid"]]
    decisions = [entry["decision"] for entry in checks if entry["check"] == SchedulerGpuModelValidCheck.name]
    if len(decisions) != 1 or not decisions[0] or decisions[0].get("reason") != GpuModelValidFailure.DETAILS_MISMATCH or decisions[0]["verdict"] != "failed":
        return None
    inventories = [entry["validator_readings"]["ReadVerifiedGpuInventory"] for entry in checks
                   if "ReadVerifiedGpuInventory" in entry.get("validator_readings", {})]
    if any(not isinstance(inventory, dict) or "gpu_uuids" not in inventory
           or not isinstance(inventory["gpu_uuids"], (str, type(None))) for inventory in inventories):
        return None
    anchors = {inventory["gpu_uuids"] for inventory in inventories}
    documents = raw_readings_by_command(record, exchanges).get(ReadMachineSpecs.name, [])
    if len(anchors) != 1 or len(documents) != 1:
        return None
    machine = MachineSpecsReading.model_validate(documents[0])
    if machine.gpu_count == len(machine.gpu_details):
        return None
    missing = sorted(set(split_uuids(anchors.pop() or "")) - set(_listed_uuids(machine.gpu_details)))
    marker = asdict(gpu_drop_marker(missing))
    del marker["at"]
    return {"key": marker_key(record["miner_hotkey"], record["executor_uuid"]), "marker": marker}


def hardware_event_context(machine: MachineSpecsReading, capabilities: HostCapabilitiesReading | None,
                           splitting_min_count: int | None, cycle: dict | None) -> dict:
    # These hardware checks precede the wave's rented-machine stage; its two stage flags still have their initial values.
    context = {**(machine.session_event_context or {}), "version": settings.VERSION, "rented": False,
               "renting_in_progress": False, "gpu_splitting_min_count": splitting_min_count}
    if cycle and cycle.get("job_batch_id"):
        context["job_batch_id"] = cycle["job_batch_id"]
    measured = {**machine.specs, **(capabilities.specs if capabilities else {})}
    if type(measured.get("sysbox_runtime")) is bool:
        context["sysbox_runtime"] = measured["sysbox_runtime"]
    if splitting_min_count is None or type(measured.get("storage_limit_supported")) is bool:
        context["supports_gpu_splitting"] = splitting_min_count is not None and measured["storage_limit_supported"]
    return context


def accepted_machine_check(name: str, decision: Decision | None, machine: MachineSpecsReading | None,
                           node: Node, pass_id: str | None, event_context: dict | None = None) -> dict | None:
    # Only an actual due decision on this registration can supply an accepted check event.
    check = MACHINE_CHECKS.get(name)
    if check is None or not pass_id:
        return None
    if decision is None:
        return {"check": check.check_id, "outcome": "not_run"}
    if machine is None or (decision.verdict == Verdict.UNKNOWN and check not in (DiskHealthCheck, PidHostRequiredCheck)):
        return None
    applied = {}
    passed = decision.verdict == Verdict.OK
    fatal = check.fatal
    if check is GpuModelValidCheck:
        result = GpuModelValidCheck().judge_inventory(
            machine.gpu_count, machine.gpu_details, GPU_MODEL_RATES, node.is_rented and bool(node.rental_pod_ids), None,
        )
        if result.updates or result.passed != passed:
            # This inventory can require an independently recorded verification anchor and a Redis recheck marker.
            return None
        event = result.event
        if result.fatal is not None:
            fatal = result.fatal
    elif check is DiskHealthCheck:
        # The wave records an unhealthy or unread disk as a warning and still accepts this observation.
        template, what = disk_health_message(machine.specs)
        passed = True
    elif check is PidHostRequiredCheck:
        pid_mode = machine.specs.get("executor_pid_mode")
        is_rented = node.is_rented and bool(node.rental_pod_ids)
        template, passed = pid_host_message(pid_mode, is_rented)
        what = {"executor_pid_mode": pid_mode, "is_rented": is_rented}
    elif check is GraceHostArchCheck:
        what = asdict(decision.evidence)
        template = grace_host_arch_message(what["gpu_model"], what["machine_arch"], node.is_rented and bool(node.rental_pod_ids))
        if not passed:
            applied["clear_verified_job_info"] = True
    elif check is SpecFloorCheck:
        findings = list(decision.evidence.findings)
        template, what = (SpecFloorMessages.REJECTED, {"findings": findings}) if findings else (SpecFloorMessages.OK, {})
        if findings and node.is_rented and node.rental_pod_ids:
            fatal = False
            applied["spec_floor_passed"] = False
    elif check is TdxHostCheck:
        supported = decision.spec_values["tdx_host_supported"]
        what = {"cpu_model": decision.evidence.cpu_model, "tdx_host_supported": supported}
        template = TdxHostMessages.TDX_SUPPORTED if supported else TdxHostMessages.TDX_NOT_SUPPORTED
        if machine.specs.get("tdx_host_supported") != supported:
            applied["state.specs.tdx_host_supported"] = supported
    elif check is GpuCountCheck:
        what = {"count": decision.evidence.gpu_count, "max_allowed": decision.evidence.max_gpu_count}
        template = GpuCountMessages.COUNT_OK if decision.verdict == Verdict.OK else GpuCountMessages.COUNT_EXCEEDS
    else:
        what = {"gpu_model": decision.evidence.gpu_model, "gpu_capacity_mb": decision.evidence.gpu_capacity_mb}
        template = GpuVramMessages.VRAM_OK if decision.verdict == Verdict.OK else GpuVramMessages.VRAM_REJECTED
        if decision.evidence.error is not None:
            what["error"] = decision.evidence.error
    if check is not GpuModelValidCheck:
        event = render_message(template, ctx=None, check_id=check.check_id, what=what)
    if applied.get("clear_verified_job_info"):
        updates = updates_with_clear_verified_job_evidence(CheckResult(passed=passed, event=event, updates=applied), check.check_id)
        applied["clear_verified_job_evidence"] = updates["clear_verified_job_evidence"]
    event.pipeline_id = pass_id
    event.context.update(event_context or {}, miner_hotkey=node.miner_hotkey, executor_uuid=node.executor_id)
    return {"check": check.check_id, "outcome": "passed" if passed else "failed",
            "events": [event.model_dump(mode="json")], "applied_fields": applied, "removed_specs": [],
            "halt": False, "fatal": fatal, "held_from_last_read": False}
