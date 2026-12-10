from dataclasses import fields

from scheduler.commands.machine_specs import MachineSpecsReading
from services.executor_image_policy import ExecutorImageReport, ImageVerdict
from services.const import MIN_PORT_COUNT
from services.task.checks.finalize import FinalizeInputs, finalized_message_fields
from services.task.score_calculator import ScoreInputs, executor_image_refused, gpu_price_limit, scores_from_inputs


def observed_score_inputs(record: dict, reading: MachineSpecsReading | None, registration: dict | None) -> dict:
    # Only this stable pass supplies score inputs. A registration snapshot does not establish a rented scoring halt.
    if not record["rental_unchanged"]:
        return {}
    observed = {}
    policy = record.get("score_policy") or {}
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
        if registration.get("account_host_key_matches") is True and registration.get("account_binding_required") is False:
            observed["node_account_passed"] = True
    for check in record["checks"]:
        decision = check["decision"]
        if check["target"] != record["executor_uuid"] or not decision or decision["verdict"] not in {"ok", "failed"}:
            continue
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
    missing = [name for name in required if name not in observed]
    if not reached_scoring:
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
    if not reached_finalize:
        missing.append("ordered_run_reached_finalize")
    if missing:
        return None, missing
    return finalized_message_fields(FinalizeInputs(**{name: observed[name] for name in required})), []
