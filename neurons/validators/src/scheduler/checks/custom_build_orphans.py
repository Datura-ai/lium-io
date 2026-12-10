from dataclasses import dataclass, field

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command, ValidatorCommand
from scheduler.commands.node_telemetry import ReadNodeTelemetry
from scheduler.targets import Node
from services.redis_service import RedisService
from services.task.checks.custom_build_orphan_sweep import dind_container_pod_id


@dataclass(frozen=True)
class ReadPendingBuildPodIds(ValidatorCommand):
    miner_hotkey: str
    executor_id: str
    redis_service: RedisService = field(compare=False, repr=False)

    async def run_on_validator(self) -> list[str]:
        pending = await self.redis_service.get_pending_pods(self.miner_hotkey, self.executor_id, max_age_seconds=None)
        return sorted({entry["pod_id"] for entry in pending if entry.get("pod_id")})


class CustomBuildOrphanSweepCheck(Check):
    name = "custom_build_orphans"
    family = Family.READS
    target_kind = TargetKind.NODE

    def __init__(self, redis_service: RedisService) -> None:
        self.redis_service = redis_service

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadNodeTelemetry(), ReadPendingBuildPodIds(target.miner_hotkey, target.executor_id, self.redis_service)]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # A pending build has a container before its rental appears in the backend.
        node = check_input.target
        if node.rental_snapshot_at is None or node.rental_registration_conflict:
            return Decision(Verdict.UNKNOWN, reason="rental_ownership_unconfirmed")
        containers = check_input.readings[ReadNodeTelemetry].containers
        if containers is None:
            return Decision(Verdict.UNKNOWN, reason="container_list_unavailable")
        owned = node.rental_pod_ids.union(check_input.readings[ReadPendingBuildPodIds])
        orphan_names = sorted(container.name for container in containers
                              if (pod_id := dind_container_pod_id(container.name)) and pod_id not in owned)
        return Decision(Verdict.UNKNOWN, reason="requires_build_image_and_directory_inventory",
                        evidence={"unowned_build_containers": orphan_names})
