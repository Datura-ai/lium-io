"""Recover the rental resource score gate only for an identified set of running pods."""
from collections import defaultdict


def rental_resource_score_gate(record: dict, exchanges: list[dict]) -> bool | None:
    # Pod names can be reused across creations. Match the full current container IDs with actual reads.
    if record.get("rental_unchanged") is not True:
        return None
    if (record.get("is_rented") is False and record.get("rental_pod_ids") == [] and record.get("rental_containers") == {}
            and "new_renter_pod" in record and record["new_renter_pod"] is None):
        return True
    if not record.get("rental_pod_ids"):
        return None
    pods = set(record["rental_pod_ids"])
    names = record.get("rental_containers") or {}
    ids = record.get("rental_container_ids") or {}
    if pods != names.keys() or pods != ids.keys() or len(set(names.values())) != len(pods):
        return None
    readings = defaultdict(list)
    for exchange in exchanges:
        if any(exchange[key] != record[key] for key in ("pass_id", "executor_uuid", "miner_hotkey")):
            return None
        for command in exchange["commands"]:
            if command["name"] == "read_rented_pod/1" and command["outcome"]["error"] is None:
                readings[command["container_name"]].append(command["outcome"]["reading"])
    decisions = defaultdict(list)
    for check in record["checks"]:
        if check["check"] == "rented_pod_resources":
            decisions[check["target"]].append(check["decision"])
    if decisions.keys() != pods:
        return None
    passed = True
    for pod in pods:
        candidates = readings[names[pod]]
        if len(decisions[pod]) != 1 or len(candidates) != 1:
            return None
        reading = candidates[0] or {}
        container = reading.get("container") or {}
        if (not ids[pod] or reading.get("is_container_present") is not True or container.get("state") != "running"
                or container.get("name") != names[pod] or container.get("container_id") != ids[pod]):
            return None
        decision = decisions[pod][0] or {}
        if decision.get("verdict") == "failed" and decision.get("reason") == "resources_reduced":
            passed = False
        elif decision.get("verdict") != "ok":
            return None
    return passed
