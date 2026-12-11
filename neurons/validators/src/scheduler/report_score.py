from dataclasses import fields
from math import isfinite

from scheduler.checks.banned_provider import BannedProviderFailure
from scheduler.checks.gpu_kernel_count import KernelVerdict
from scheduler.commands.machine_specs import MachineSpecsReading
from services.gpu_spec_table import reference_gpu_model
from services.executor_image_policy import ExecutorImageReport, ImageVerdict
from services.const import MIN_PORT_COUNT
from services.task.checks.finalize import FinalizeInputs, finalized_message_fields
from services.task.score_calculator import ScoreInputs, executor_image_refused, gpu_price_limit, scores_from_inputs


def observed_formula_gpu_inputs(record: dict, machine: MachineSpecsReading) -> dict | None:
    # Both whole-node formula versions use the same two GPU inputs. A mixed node carries two different nested snapshots.
    if record.get("rental_unchanged") is not True or not machine.gpu_model or not machine.gpu_details:
        return None
    mode = (record.get("score_policy") or {}).get("machine_evidence_mode")
    # For older records without a policy, the document must be acceptable in both supported modes.
    if mode not in {None, "shadow", "enforce"} or not machine.has_accepted_gpu_document("shadow" if mode == "shadow" else "enforce"):
        return None
    count = machine.gpu_count
    if count <= 0 or len(machine.gpu_details) != count:
        return None
    rented = record.get("is_rented")
    if type(rented) is not bool or (rented and count > 1 and record.get("owned_rental_gpu_count") != count):
        return None
    capacity = machine.gpu_details[0].get("capacity")
    return {"gpu_model": reference_gpu_model(machine.gpu_model, capacity) or machine.gpu_model, "gpu_count": count}


def observed_score_inputs(record: dict, reading: MachineSpecsReading | None, registration: dict | None) -> dict:
    # Only this stable pass supplies score inputs. A registration snapshot does not establish a rented scoring halt.
    if not record["rental_unchanged"]:
        return {}
    observed = {}
    policy = record.get("score_policy") or {}
    named_pods = record.get("rental_containers") or {}
    pod_ids = record.get("rental_pod_ids") or []
    has_owned_workload = record.get("is_rented") is True and any(
        pod in pod_ids and isinstance(name, str) and name for pod, name in named_pods.items()
    )
    if policy.get("provider_load_enforced") is False or has_owned_workload:
        observed["provider_side_load_passed"] = True
    if reading is not None and policy.get("base_price") is not None and policy.get("max_price_rate") is not None:
        capacity = reading.gpu_details[0].get("capacity") if reading.gpu_details else None
        observed["price_limit"] = gpu_price_limit(reading.gpu_model or "", capacity, policy["base_price"], policy["max_price_rate"])
    if registration:
        if "price_per_gpu" in registration:
            observed["price_per_gpu"] = registration["price_per_gpu"]
        if (policy.get("tcb_enforced") is False or registration.get("tdx_quote_present") is False
                or registration.get("tdx_attestation_passed") is True or registration.get("gpu_attestation_passed") is False):
            observed["tdx_refused"] = False
        elif (policy.get("tcb_enforced") is True and registration.get("tdx_quote_present") is True
                and registration.get("tdx_attestation_passed") is False and "gpu_attestation_passed" in registration):
            observed["tdx_refused"] = True
        if registration.get("account_host_key_matches") is False:
            observed["node_account_passed"] = False
        elif ("account_host_key_matches" in registration and registration["account_host_key_matches"] in (True, None)
              and registration.get("account_binding_required") is False):
            observed["node_account_passed"] = True
    for check in record["checks"]:
        decision = check["decision"]
        if check["target"] != record["executor_uuid"] or not decision or decision["verdict"] not in {"ok", "failed"}:
            continue
        evidence = decision.get("evidence") or {}
        if check["check"] == "gpu_kernel_count":
            judged = evidence.get("kernel_verdict")
            if decision["verdict"] == "ok" and judged in {KernelVerdict.MATCH, KernelVerdict.MATCH_HOST_VIEW, KernelVerdict.UUID_MISMATCH}:
                observed.update(gpu_kernel_count_passed=True, gpu_kernel_unattachable=False)
            elif decision["verdict"] == "failed" and decision.get("reason") == judged and judged in {
                KernelVerdict.COUNT_LOWER, KernelVerdict.COUNT_LOWER_HOST_VIEW, KernelVerdict.UNATTACHABLE,
            }:
                observed.update(gpu_kernel_count_passed=False, gpu_kernel_unattachable=judged == KernelVerdict.UNATTACHABLE)
        if check["check"] == "banned_provider":
            mounts = evidence.get("kernel_gpu_foreign_mounts")
            if decision["verdict"] == "ok" and mounts == [] and (decision.get("spec_values") or {}).get("kernel_gpu_uuids"):
                observed["kernel_gpu_view_passed"] = True
            elif (decision["verdict"] == "failed" and decision.get("reason") == BannedProviderFailure.KERNEL_GPU_VIEW_OVERLAID
                  and isinstance(mounts, list) and mounts):
                observed["kernel_gpu_view_passed"] = False
        if check["check"] == "cpu_truth":
            observed["cpu_truth_passed"] = decision["verdict"] == "ok"
        if check["check"] == "spec_floor" and (decision["verdict"] == "ok" or record.get("is_rented") is True):
            observed["spec_floor_passed"] = decision["verdict"] == "ok"
        if check["check"] == "executor_image":
            image = (decision.get("spec_values") or {}).get("executor_image") or {}
            if (all(field.name in image for field in fields(ExecutorImageReport))
                    and image.get("status") in set(ImageVerdict) and type(image.get("rented_when_read")) is bool):
                observed["image_refused"] = executor_image_refused(ExecutorImageReport(
                    status=ImageVerdict(image["status"]), rented_when_read=image["rented_when_read"],
                    observed_digest=image["observed_digest"], expected_ref=image["expected_ref"], expected_digest=image["expected_digest"],
                ))
    return observed


def score_with_missing_inputs(observed: dict, *, reached_scoring: bool) -> tuple[tuple[float, float, str] | None, list[str]]:
    required = [field.name for field in fields(ScoreInputs)]
    missing = []
    for name in required:
        if name not in observed:
            missing.append(name)
            continue
        value = observed[name]
        if name in {"price_per_gpu", "price_limit"}:
            valid = value is None or type(value) in (float, int) and isfinite(value)
        elif name == "rented_throughput_slow_detail":
            valid = value is None or isinstance(value, str)
        else:
            valid = type(value) is bool
        if not valid:
            missing.append(name)
    if reached_scoring is not True:
        missing.append("ordered_run_reached_scoring")
    if missing:
        return None, missing
    return scores_from_inputs(ScoreInputs(**{name: observed[name] for name in required})), []


def observed_finalization_inputs(record: dict, reading: MachineSpecsReading | None, scores: tuple | None) -> dict:
    # A port count above the listing floor needs no remediation. Below it the exact probe counts are required.
    if not record["rental_unchanged"]:
        return {}
    observed = {}
    if scores is not None:
        observed.update(score=scores[0], job_score=scores[1], score_warning=scores[2] or None)
    if reading:
        observed.update(gpu_model=reading.gpu_model, gpu_count=reading.gpu_count)
    for check in record["checks"]:
        decision = check["decision"]
        if check["target"] != record["executor_uuid"] or not decision or decision["verdict"] not in {"ok", "failed"}:
            continue
        values = decision.get("spec_values") or {}
        if check["check"] == "collateral_status" and "contract_version" in (decision.get("evidence") or {}):
            observed["contract_version"] = decision["evidence"]["contract_version"]
        if check["check"] == "sysbox_runtime" and type(values.get("sysbox_runtime")) is bool:
            observed["sysbox_runtime"] = values["sysbox_runtime"]
        if check["check"] == "ports" and type(values.get("available_port_count")) is int and values["available_port_count"] >= MIN_PORT_COUNT:
            observed["port_floor"] = None
    return observed


def terminal_message_with_missing_inputs(observed: dict, *, reached_finalize: bool) -> tuple[dict | None, list[str]]:
    required = [field.name for field in fields(FinalizeInputs)]
    missing = [name for name in required if name not in observed]
    for name in ("score", "job_score"):
        if name in observed and (type(observed[name]) not in (int, float) or not isfinite(observed[name])):
            missing.append(name)
    for name in ("gpu_model", "score_warning", "contract_version"):
        if name in observed and observed[name] is not None and not isinstance(observed[name], str):
            missing.append(name)
    if "sysbox_runtime" in observed and type(observed["sysbox_runtime"]) is not bool:
        missing.append("sysbox_runtime")
    if "gpu_count" in observed and observed["gpu_count"] is not None and type(observed["gpu_count"]) is not int:
        missing.append("gpu_count")
    floor = observed.get("port_floor")
    if floor is not None and (not isinstance(floor, dict) or type(floor.get("available_port_count")) is not int
                              or not {"required", "listing_hidden", "listing_check", "port_range",
                                      "probed_port_count", "declared_port_count"} <= floor.keys()):
        missing.append("port_floor")
    if reached_finalize is not True:
        missing.append("ordered_run_reached_finalize")
    if missing:
        return None, missing
    return finalized_message_fields(FinalizeInputs(**{name: observed[name] for name in required})), []
