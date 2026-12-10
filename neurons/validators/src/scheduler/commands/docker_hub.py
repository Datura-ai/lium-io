from dataclasses import dataclass
from typing import Any

from scheduler.commands.base import Command, FollowUpCommand, NodeCommand
from scheduler.commands.registry_pull import PullRegistryImage
from services.task.checks.registry_pull import DockerHubAnswer, probe_docker_hub


@dataclass(frozen=True)
class DockerHubReading:
    is_reachable: bool


@dataclass(frozen=True)
class ReadDockerHubReachability(FollowUpCommand):
    pull: PullRegistryImage

    def get_needed_node_commands(self) -> list[NodeCommand]:
        return [self.pull]

    async def run_after_node_readings(self, readings_by_command: dict[Command, Any]) -> DockerHubReading:
        docker_hub_answer: DockerHubAnswer = await probe_docker_hub()
        return DockerHubReading(is_reachable=docker_hub_answer.reachable)
