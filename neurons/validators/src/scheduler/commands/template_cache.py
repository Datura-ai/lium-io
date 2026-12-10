from dataclasses import dataclass, field
from typing import Any, ClassVar

from pydantic import BaseModel, Field

from clients.backend_client import BackendClient
from scheduler.commands.base import Command, FollowUpCommand, NodeCommand
from scheduler.commands.machine_specs import ReadMachineSpecs
from services.default_docker_image_digest_service import fetch_docker_hub_digest


class CachedTemplate(BaseModel):
    inspect_status: int | None
    repo_digests: list[str] | None
    confirmed_missing: bool = Field(strict=True)


class TemplateCacheReading(BaseModel):
    images: dict[str, CachedTemplate]


@dataclass(frozen=True)
class ReadTemplateCache(NodeCommand):
    active_worker_seconds = 0
    name: ClassVar[str] = "read_template_cache/1"
    reading_type: ClassVar[type] = TemplateCacheReading
    image_refs: tuple[str, ...]


@dataclass(frozen=True)
class RecommendedTemplate:
    image_ref: str
    repository: str
    digest: str | None


@dataclass(frozen=True)
class ReadRecommendedTemplate(FollowUpCommand):
    cache: ReadTemplateCache
    backend: BackendClient = field(compare=False, repr=False)

    def get_needed_node_commands(self) -> list[NodeCommand]:
        return [ReadMachineSpecs(), self.cache]

    async def run_after_node_readings(self, readings_by_command: dict[Command, Any]) -> RecommendedTemplate | None:
        machine = readings_by_command[ReadMachineSpecs()]
        driver = (machine.specs.get("gpu") or {}).get("driver")
        if not machine.gpu_model or not driver:
            return None
        images = await self.backend.get_default_docker_image(machine.gpu_model, str(driver))
        if not images or images[0].image_ref not in self.cache.image_refs:
            return None
        recommended = images[0]
        return RecommendedTemplate(recommended.image_ref, recommended.docker_image,
                                   await fetch_docker_hub_digest(recommended.image_ref))
