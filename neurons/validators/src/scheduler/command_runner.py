import asyncio
import logging
from typing import Any

from scheduler.commands.base import ChainCommand, Command, NodeCommand, NodeCommandClient, ValidatorCommand
from scheduler.targets import Node

logger = logging.getLogger(__name__)


class CommandRunner:
    """The scheduler's `CommandRunner`: validator commands run here, node commands go to liumd on the node."""

    def __init__(self, *, node_command_client: NodeCommandClient) -> None:
        self.node_command_client = node_command_client

    async def do_many(self, node: Node, commands: list[Command], *, one_at_a_time: bool) -> dict[Command, Any]:
        # a command that raised is logged and left out; the others still answer
        readings_by_command: dict[Command, Any] = {}
        if one_at_a_time:
            for command in commands:
                if isinstance(command, NodeCommand):
                    readings_by_command |= await self.run_node_commands(node, [command])
                elif isinstance(command, ChainCommand):
                    readings_by_command |= await self.run_chain_command(node, command)
                else:
                    readings_by_command |= await self.run_validator_command(node, command)
            return readings_by_command
        node_commands = [command for command in commands if isinstance(command, NodeCommand)]
        validator_commands = [command for command in commands if isinstance(command, ValidatorCommand)]
        readings_of_each_run = await asyncio.gather(
            self.run_node_commands(node, node_commands),
            *(self.run_validator_command(node, command) for command in validator_commands),
        )
        for readings_of_one_run in readings_of_each_run:
            readings_by_command |= readings_of_one_run
        # a chain sends its own requests to the node: after the family's request, one chain at a time
        for command in commands:
            if isinstance(command, ChainCommand):
                readings_by_command |= await self.run_chain_command(node, command)
        return readings_by_command

    async def run_chain_command(self, node: Node, command: ChainCommand) -> dict[Command, Any]:
        try:
            return {command: await command.run_chain(node, self.node_command_client)}
        except Exception:
            logger.exception("command failed: node=%s command=%s", node.executor_id, command)
            return {}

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
