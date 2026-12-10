import asyncio
import logging
from typing import Any, Protocol

from scheduler.commands.base import Command, FollowUpCommand, NodeCommand, ValidatorCommand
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
        node_commands = [command for command in commands if isinstance(command, NodeCommand)]
        validator_commands = [command for command in commands if isinstance(command, ValidatorCommand)]
        follow_up_commands = [command for command in commands if isinstance(command, FollowUpCommand)]
        readings_by_command: dict[Command, Any] = {}
        if one_at_a_time:
            for command in commands:
                if isinstance(command, NodeCommand):
                    readings_by_command |= await self.run_node_commands(node, [command])
                elif isinstance(command, ValidatorCommand):
                    readings_by_command |= await self.run_validator_command(node, command)
        else:
            readings_of_each_run = await asyncio.gather(
                self.run_node_commands(node, node_commands),
                *(self.run_validator_command(node, command) for command in validator_commands),
            )
            for readings_of_one_run in readings_of_each_run:
                readings_by_command |= readings_of_one_run
        # after the node answered: these ask the validator's side about what the node said
        readings_of_each_follow_up = await asyncio.gather(
            *(self.run_follow_up_command(node, command, readings_by_command) for command in follow_up_commands)
        )
        for readings_of_one_follow_up in readings_of_each_follow_up:
            readings_by_command |= readings_of_one_follow_up
        return readings_by_command

    async def run_validator_command(self, node: Node, command: ValidatorCommand) -> dict[Command, Any]:
        try:
            return {command: await command.run_on_validator()}
        except Exception:
            logger.exception("command failed: node=%s command=%s", node.executor_id, command)
            return {}

    async def run_follow_up_command(
        self, node: Node, command: FollowUpCommand, readings_by_command: dict[Command, Any]
    ) -> dict[Command, Any]:
        # left out when the node did not give one of the answers it is built from
        for needed_command in command.get_needed_node_commands():
            if needed_command not in readings_by_command:
                return {}
        try:
            return {command: await command.run_after_node_readings(readings_by_command)}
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
