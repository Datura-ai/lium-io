from dataclasses import dataclass

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.checks.gpu_usage import ReadGpuResetMarks
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.commands.verified_gpu_inventory import ReadVerifiedGpuInventory
from scheduler.targets import Node
from services.redis_service import RedisService
from services.task.checks.gpu_fingerprint import full_set_changed, split_uuids
from services.task.checks.gpu_loss_hold import GPU_LOSS_CONFIRM_SECONDS
from services.task.checks.rented_gpu_drop import _listed_uuids, judge_rented_gpus
from services.task.messages import GpuLossHoldMessages as Msg


@dataclass(frozen=True)
class ObservedGpuLoss:
    registration: tuple[str, str, int | None, str | None]
    last_seen: float
    confirmed: bool


class GpuLossHoldCheck(Check):
    name = "gpu_loss_hold"
    family = Family.READS
    target_kind = TargetKind.NODE
    memory_type = ObservedGpuLoss

    def __init__(self, redis_service: RedisService) -> None:
        self.redis_service = redis_service

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs(), ReadVerifiedGpuInventory(
            target.miner_hotkey, target.executor_id, target.listed_owner_hotkey, self.redis_service,
        ), ReadGpuResetMarks(target.miner_hotkey, target.executor_id, self.redis_service)]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # Track dropouts measured by this scheduler; a live rental cannot discharge a confirmed hold.
        node = check_input.target
        registration = (node.miner_hotkey, node.public_address, node.executor_port, node.listed_owner_hotkey)
        previous = check_input.memory
        if previous and (previous.registration != registration or (
            not previous.confirmed and check_input.checked_at - previous.last_seen >= GPU_LOSS_CONFIRM_SECONDS
        )):
            previous = None
        machine = check_input.readings[ReadMachineSpecs]
        gpu = machine.specs.get("gpu")
        if (not isinstance(gpu, dict) or type(gpu.get("count")) is not int or not isinstance(gpu.get("details"), list)
                or (node.is_rented and node.owned_rental_gpu_count is None) or check_input.readings[ReadGpuResetMarks]):
            return Decision(Verdict.UNKNOWN, reason="incomplete_gpu_inventory_or_reset", next_memory=previous)
        listed = _listed_uuids(machine.gpu_details)
        anchor = split_uuids(check_input.readings[ReadVerifiedGpuInventory].gpu_uuids or "")
        changed = full_set_changed(anchor, sorted(set(listed)))
        drop = judge_rented_gpus(rented_gpu_count=node.owned_rental_gpu_count, anchor_uuids=[] if changed else anchor,
                                 nvml_count=gpu["count"], listed_uuids=listed, listed_count=len(machine.gpu_details),
                                 scrape_error=machine.specs.get("gpu_scrape_error"))
        if drop:
            confirmed = previous is not None or not drop.confirm_first
            memory = ObservedGpuLoss(registration, check_input.checked_at, confirmed)
            return Decision(Verdict.FAILED if confirmed else Verdict.OK, reason=(Msg.LOST if confirmed else Msg.PENDING).reason,
                            next_memory=memory, evidence=drop)
        if changed and node.is_rented:
            return Decision(Verdict.UNKNOWN, reason="rented_container_gpu_inventory_required", next_memory=previous)
        if previous and previous.confirmed and not (changed and set(anchor).isdisjoint(listed)):
            if node.is_rented:
                return Decision(Verdict.FAILED, reason=Msg.LOST.reason, next_memory=previous)
            return Decision(Verdict.UNKNOWN, reason="every_card_proof_required", next_memory=previous)
        return Decision(Verdict.OK, reason=Msg.OK.reason)
