from dataclasses import dataclass

from scheduler.commands.base import ValidatorCommand
from services.task.checks.registry_pull import DockerHubAnswer, probe_docker_hub


@dataclass(frozen=True)
class DockerHubReading:
    is_reachable: bool


@dataclass(frozen=True)
class ReadDockerHubReachability(ValidatorCommand):
    async def run_on_validator(self) -> DockerHubReading:
        docker_hub_answer: DockerHubAnswer = await probe_docker_hub()
        return DockerHubReading(is_reachable=docker_hub_answer.reachable)
