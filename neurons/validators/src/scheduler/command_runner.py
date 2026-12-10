import asyncio
import logging
from typing import Any, Protocol

from scheduler.commands.base import Command, NodeCommand, ValidatorCommand
from scheduler.targets import Node

logger = logging.getLogger(__name__)


class NodeCommandClient(Protocol):
    async def do_many(self, node: Node, commands: list[NodeCommand]) -> dict[NodeCommand, Any]:
        # one signed liumd request for the whole list; a command without an answer is absent
        ...


class CommandRunner:
    """The scheduler's `CommandRunner`: validator commands run here, node commands go to liumd on the node."""

    def __init__(self, *, node_command_client: NodeCommandClient) -> None:
        self.node_command_client = node_command_client

    async def do_many(self, node: Node, commands: list[Command], *, one_at_a_time: bool) -> dict[Command, Any]:
        # a command that raised is logged and left out; the others still answer
        if one_at_a_time:
            readings_by_command: dict[Command, Any] = {}
            for command in commands:
                if isinstance(command, NodeCommand):
                    readings_by_command |= await self.run_node_commands(node, [command])
                else:
                    readings_by_command |= await self.run_validator_command(node, command)
            return readings_by_command
        readings_by_command_groups = await asyncio.gather(
            self.run_node_commands(node, [command for command in commands if isinstance(command, NodeCommand)]),
            *(
                self.run_validator_command(node, command)
                for command in commands
                if isinstance(command, ValidatorCommand)
            ),
        )
        return {
            command: reading
            for readings_by_command in readings_by_command_groups
            for command, reading in readings_by_command.items()
        }

    async def run_validator_command(self, node: Node, command: ValidatorCommand) -> dict[Command, Any]:
        try:
            return {command: await command.run_on_validator()}
        except Exception:
            logger.exception("command failed: node=%s command=%s", node.executor_id, command)
            return {}

    async def run_node_commands(self, node: Node, commands: list[NodeCommand]) -> dict[Command, Any]:
        if not commands:
            return {}
        try:
            return await self.node_command_client.do_many(node, commands)
        except Exception:
            logger.exception("commands failed: node=%s commands=%s", node.executor_id, commands)
            return {}
