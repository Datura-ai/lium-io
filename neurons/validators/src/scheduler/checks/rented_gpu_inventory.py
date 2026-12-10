from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.commands.verified_gpu_inventory import ReadVerifiedGpuInventory
from scheduler.targets import Node
from services.redis_service import RedisService
from services.task.checks.gpu_fingerprint import split_uuids
from services.task.checks.rented_gpu_drop import _listed_uuids, judge_rented_gpus


class RentedGpuInventoryCheck(Check):
    name = "rented_gpu_inventory"
    family = Family.READS
    target_kind = TargetKind.NODE

    def __init__(self, redis_service: RedisService) -> None:
        self.redis_service = redis_service

    def get_needed_commands(self, target: Node) -> list[Command]:
        if not target.is_rented:
            return []
        return [ReadMachineSpecs(), ReadVerifiedGpuInventory(
            target.miner_hotkey, target.executor_id, target.listed_owner_hotkey, self.redis_service,
        )]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # Only the host inventory part of the wave's rented GPU incident check.
        node = check_input.target
        if not node.is_rented:
            return Decision(Verdict.OK, reason="not_rented")
        if not node.rented_pods or node.owned_rental_gpu_count is None:
            return Decision(Verdict.UNKNOWN, reason="rental_inventory_unavailable")
        machine = check_input.readings[ReadMachineSpecs]
        gpu = machine.specs.get("gpu")
        if not isinstance(gpu, dict) or type(gpu.get("count")) is not int or not isinstance(gpu.get("details"), list):
            return Decision(Verdict.UNKNOWN, reason="incomplete_inventory")
        drop = judge_rented_gpus(
            rented_gpu_count=node.owned_rental_gpu_count,
            anchor_uuids=split_uuids(check_input.readings[ReadVerifiedGpuInventory].gpu_uuids or ""),
            nvml_count=gpu["count"], listed_uuids=_listed_uuids(machine.gpu_details),
            listed_count=len(machine.gpu_details), scrape_error=machine.specs.get("gpu_scrape_error"),
        )
        if drop:
            return Decision(Verdict.FAILED, reason="host_gpu_inventory_short", evidence=drop)
        return Decision(Verdict.OK, evidence={"visible": len(machine.gpu_details), "rented": node.owned_rental_gpu_count})
