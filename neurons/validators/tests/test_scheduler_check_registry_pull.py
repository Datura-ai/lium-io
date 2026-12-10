from dataclasses import dataclass

from pydantic import TypeAdapter
from scheduler.checks.base import CheckInput
from scheduler.checks.registry_pull import RegistryPullCheck, RegistryPullMemory
from scheduler.commands.docker_hub import DockerHubReading, ReadDockerHubReachability
from scheduler.commands.registry_pull import PullRegistryImage, RegistryPullReading
from scheduler.targets import Node

from core.config import settings
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse

CHECKED_AT = 1_765_000_000.0
NODE = Node(executor_id="executor-1", miner_hotkey="miner-hotkey", is_rented=False, rented_pods=())
RETRY_MINUTES = settings.REGISTRY_PULL_PROBE_RETRY_MINUTES


@dataclass(frozen=True)
class PullStep:
    exit_code: int
    output: str = ""
    is_docker_hub_reachable: bool = True
    is_image_still_present: bool = False


OK_PULL = PullStep(0)
DNS_FAILURE = PullStep(1, "lookup mirror: no such host")
RATE_LIMITED = PullStep(1, "toomanyrequests")
# the only pull a node reports without running it: the image could not be removed first
UNREAD_PULL = PullStep(0, is_image_still_present=True)


def replay_pulls(pull_steps: list[PullStep]) -> list[tuple[str, float | None]]:
    # each pull through the rule, each decision's memory handed to the next
    check = RegistryPullCheck()
    memory: RegistryPullMemory | None = None
    verdicts: list[tuple[str, float | None]] = []
    for pull_step in pull_steps:
        pull_reading = RegistryPullReading(
            pull_exit_code=pull_step.exit_code,
            pull_seconds=3.0,
            pull_output_tail=pull_step.output,
            was_image_cached_before=False,
            is_image_still_present_after_removal=pull_step.is_image_still_present,
            registry_mirrors=[],
            storage_driver="overlayfs",
        )
        docker_hub_reading = DockerHubReading(is_reachable=pull_step.is_docker_hub_reachable)
        decision = check.decide_verdict(
            CheckInput(
                target=NODE,
                readings={PullRegistryImage: pull_reading, ReadDockerHubReachability: docker_hub_reading},
                backend_data=RentedExecutorsResponse(executors={}),
                memory=memory,
                checked_at=CHECKED_AT,
            )
        )
        memory = decision.next_memory
        verdicts.append((decision.verdict.value, decision.recheck_after_minutes))
    return verdicts


def test_pull_ok():
    # Act
    verdicts = replay_pulls([OK_PULL])

    # Assert
    assert verdicts == [("ok", None)]


def test_pull_fails_on_the_second_failure_in_a_row():
    # Act
    verdicts = replay_pulls([DNS_FAILURE, DNS_FAILURE])

    # Assert
    assert verdicts == [("unknown", RETRY_MINUTES), ("failed", RETRY_MINUTES)]


def test_pull_success_clears_the_streak():
    # Act
    verdicts = replay_pulls([DNS_FAILURE, OK_PULL, DNS_FAILURE])

    # Assert
    assert verdicts == [("unknown", RETRY_MINUTES), ("ok", None), ("unknown", RETRY_MINUTES)]


def test_pull_failure_with_docker_hub_down_does_not_count():
    # Act
    verdicts = replay_pulls([DNS_FAILURE, PullStep(124, is_docker_hub_reachable=False), DNS_FAILURE])

    # Assert
    assert verdicts == [("unknown", RETRY_MINUTES), ("unknown", RETRY_MINUTES), ("failed", RETRY_MINUTES)]


def test_pull_rate_limit_neither_counts_nor_resets():
    # Act
    verdicts = replay_pulls([DNS_FAILURE, RATE_LIMITED, DNS_FAILURE])

    # Assert
    assert verdicts == [("unknown", RETRY_MINUTES), ("unknown", RETRY_MINUTES), ("failed", RETRY_MINUTES)]


def test_pull_rate_limit_with_no_streak_asks_for_no_early_recheck():
    # Act
    verdicts = replay_pulls([RATE_LIMITED])

    # Assert
    assert verdicts == [("unknown", None)]


def test_pull_failed_stays_failed_on_an_unread_pull():
    # Act
    verdicts = replay_pulls([DNS_FAILURE, DNS_FAILURE, UNREAD_PULL])

    # Assert
    assert verdicts == [("unknown", RETRY_MINUTES), ("failed", RETRY_MINUTES), ("failed", RETRY_MINUTES)]


def test_pull_with_image_still_on_the_node_is_not_a_reading():
    # Act
    verdicts = replay_pulls([UNREAD_PULL])

    # Assert
    assert verdicts == [("unknown", None)]


def test_registry_pull_memory_round_trips_through_json():
    # Arrange
    memory = RegistryPullMemory(failures_in_a_row=2)
    adapter = TypeAdapter(RegistryPullCheck.memory_type)

    # Act
    restored = adapter.validate_json(adapter.dump_json(memory))

    # Assert
    assert restored == memory
