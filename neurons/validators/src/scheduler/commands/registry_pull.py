from dataclasses import dataclass
from typing import ClassVar

from scheduler.commands.base import NodeCommand


@dataclass(frozen=True)
class RegistryPullReading:
    pull_exit_code: int
    pull_seconds: float
    # dockerd's error text; the validator names the fault from it, so a new wording needs no new liumd
    pull_output_tail: str
    was_image_cached_before: bool
    # a pull with the image still on the node never reaches the registry
    is_image_still_present_after_removal: bool
    registry_mirrors: list[str]
    storage_driver: str


@dataclass(frozen=True)
class PullRegistryImage(NodeCommand):
    # runs on the node through liumd: removes the image, pulls it, removes it again, so nothing is left behind
    name: ClassVar[str] = "pull_registry_image/1"
    reading_type: ClassVar[type] = RegistryPullReading
    image: str
    pull_timeout_seconds: int
