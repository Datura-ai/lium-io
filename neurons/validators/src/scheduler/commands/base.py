from dataclasses import dataclass
from typing import Any, ClassVar, Protocol

from scheduler.targets import Node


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


class NodeCommandClient(Protocol):
    async def do_many(self, node: Node, commands: list[NodeCommand]) -> dict[NodeCommand, Any]:
        # one signed liumd request for the whole list; a command without an answer is absent
        ...


@dataclass(frozen=True)
class ChainCommand(Command):
    """Several steps whose later ones are built from an earlier answer; the rule sees one reading of the whole."""

    async def run_chain(self, node: Node, node_command_client: NodeCommandClient) -> Any:
        raise NotImplementedError
