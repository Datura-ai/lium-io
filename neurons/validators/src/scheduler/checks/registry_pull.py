from dataclasses import dataclass

from core.config import settings
from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.checks.disk_pressure import DiskPressureCheck
from scheduler.checks.disk_space import DiskSpaceCheck
from scheduler.commands.base import Command
from scheduler.commands.docker_hub import DockerHubReading, ReadDockerHubReachability
from scheduler.commands.registry_pull import PullRegistryImage, RegistryPullReading
from scheduler.targets import Node
from services.task.checks.registry_pull import (
    FAILING_OUTCOMES,
    REGISTRY_PULL_FAILURES_BEFORE_VERDICT,
    REGISTRY_PULL_IMAGE,
    REGISTRY_PULL_TIMEOUT_SECONDS,
    Outcome,
    classify_pull_error,
)


@dataclass(frozen=True)
class RegistryPullMemory:
    failures_in_a_row: int = 0


@dataclass(frozen=True)
class RegistryPullEvidence:
    pull_outcome: Outcome
    is_docker_hub_reachable: bool


def classify_registry_pull_outcome(pull_reading: RegistryPullReading) -> Outcome:
    if pull_reading.is_image_still_present_after_removal:
        return "not_run"
    return classify_pull_error(pull_reading.pull_exit_code, pull_reading.pull_output_tail)


class RegistryPullCheck(Check[RegistryPullMemory]):
    name = "registry_pull"
    family = Family.NETWORK
    target_kind = TargetKind.IDLE_NODE
    memory_type = RegistryPullMemory
    blocked_by = (DiskSpaceCheck, DiskPressureCheck)

    def get_needed_commands(self, target: Node) -> list[Command]:
        # in this order: Docker Hub is read after the pull, so it cannot go down under the pull unseen
        return [
            PullRegistryImage(image=REGISTRY_PULL_IMAGE, pull_timeout_seconds=REGISTRY_PULL_TIMEOUT_SECONDS),
            ReadDockerHubReachability(),
        ]

    def decide_verdict(
        self, check_input: CheckInput[RegistryPullMemory]
    ) -> Decision[RegistryPullMemory, RegistryPullEvidence]:
        # an idle node's pull of a tiny pinned image through its own registry path
        pull_reading: RegistryPullReading = check_input.readings[PullRegistryImage]
        docker_hub_reading: DockerHubReading = check_input.readings[ReadDockerHubReachability]
        memory: RegistryPullMemory = check_input.memory or RegistryPullMemory()
        pull_outcome: Outcome = classify_registry_pull_outcome(pull_reading)
        evidence = RegistryPullEvidence(pull_outcome, docker_hub_reading.is_reachable)
        if pull_outcome == "ok":
            return Decision(Verdict.OK, next_memory=RegistryPullMemory(), evidence=evidence)

        # a rate limit, an unread pull or Docker Hub being down for us too neither counts nor resets the streak
        failures_in_a_row: int = memory.failures_in_a_row
        if docker_hub_reading.is_reachable and pull_outcome in FAILING_OUTCOMES:
            failures_in_a_row += 1
        is_failed: bool = failures_in_a_row >= REGISTRY_PULL_FAILURES_BEFORE_VERDICT
        return Decision(
            Verdict.FAILED if is_failed else Verdict.UNKNOWN,
            reason="registry_pull_failed" if is_failed else None,
            next_memory=RegistryPullMemory(failures_in_a_row),
            evidence=evidence,
            # while a failure streak is open, so a failure never stands on an old reading
            recheck_after_minutes=settings.REGISTRY_PULL_PROBE_RETRY_MINUTES if failures_in_a_row > 0 else None,
        )
