from typing import Any

from scheduler.commands.machine_specs import MachineSpecsReading


def build_specs_from_observations(pass_record: dict, raw_exchanges: list[dict]) -> dict[str, Any] | None:
    # Only this registration's accepted readings and node decisions from the selected pass contribute.
    if not pass_record["rental_unchanged"]:
        return None
    raw_specs = []
    for exchange in raw_exchanges:
        if any(exchange[key] != pass_record[key] for key in ("pass_id", "executor_uuid", "miner_hotkey")):
            raise ValueError("Reading belongs to another scheduler pass or node registration")
        for command in exchange["commands"]:
            outcome = command["outcome"]
            if command["name"] == "read_machine_specs/1" and outcome["error"] is None:
                raw_specs.append(outcome["reading"])
    specs = None
    if pass_record["specs"] is not None:
        if len(raw_specs) != 1:
            raise ValueError("Expected one raw document for the accepted machine reading")
        specs = MachineSpecsReading.model_validate(raw_specs[0]).specs
    for check in pass_record["checks"]:
        decision = check["decision"]
        if check["target"] != pass_record["executor_uuid"] or not decision or decision["verdict"] == "unknown":
            continue
        if decision["spec_values"]:
            specs = {**(specs or {}), **decision["spec_values"]}
    if specs is not None and pass_record.get("is_spot") is not None:
        specs["is_spot"] = pass_record["is_spot"]
    return specs
