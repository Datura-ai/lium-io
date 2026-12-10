from dataclasses import dataclass
from typing import Any, ClassVar


@dataclass(frozen=True)
class Command:
    """A whitelisted measurement on the validator or on the node through liumd.

    The fields are the input, so two equal commands are one measurement.
    """


@dataclass(frozen=True)
class ValidatorCommand(Command):
    async def run_on_validator(self) -> Any:
        raise NotImplementedError


@dataclass(frozen=True)
class NodeCommand(Command):
    name: ClassVar[str]            # the liumd command with its version, "read_disk_usage/1"
    reading_type: ClassVar[type]   # what the node's answer is parsed into


@dataclass(frozen=True)
class FollowUpCommand(Command):
    """A validator-side request built from the node's answers. It never contacts the node: a family asks the node once."""

    def get_needed_node_commands(self) -> list[NodeCommand]:
        raise NotImplementedError

    async def run_after_node_readings(self, readings_by_command: dict[Command, Any]) -> Any:
        raise NotImplementedError
