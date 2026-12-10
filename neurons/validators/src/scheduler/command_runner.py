import asyncio
import logging
import time
from typing import Any, Protocol

from scheduler.commands.base import ChallengeCommand, Command, FollowUpCommand, NodeCommand, ValidatorCommand
from scheduler.targets import Node

logger = logging.getLogger(__name__)


class NodeCommandClient(Protocol):
    async def do_many(
        self, node: Node, commands: list[NodeCommand], *, one_at_a_time: bool
    ) -> dict[NodeCommand, Any]:
        # one signed liumd request for the whole list; a command without an answer is absent
        ...


class CommandRunner:
    """The scheduler's `CommandRunner`: validator commands run here, node commands go to liumd on the node."""

    def __init__(self, *, node_command_client: NodeCommandClient) -> None:
        self.node_command_client = node_command_client

    async def do_many(self, node: Node, commands: list[Command], *, one_at_a_time: bool) -> dict[Command, Any]:
        # the node gets its commands as one list and runs them in order when `one_at_a_time`;
        # a command that raised is logged and left out, the others still answer
        node_commands = [command for command in commands if isinstance(command, NodeCommand)]
        validator_commands = [command for command in commands if isinstance(command, ValidatorCommand)]
        challenge_commands = [command for command in commands if isinstance(command, ChallengeCommand)]
        follow_up_commands = [command for command in commands if isinstance(command, FollowUpCommand)]
        readings_by_command: dict[Command, Any] = {}
        readings_of_each_run = await asyncio.gather(
            self.run_node_commands(node, node_commands, one_at_a_time),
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
        # one after another: each challenge has the node to itself, so the wait measured here is its own
        for challenge_command in challenge_commands:
            readings_by_command |= await self.run_challenge_command(node, challenge_command, readings_by_command)
        return readings_by_command

    async def run_validator_command(self, node: Node, command: ValidatorCommand) -> dict[Command, Any]:
        try:
            return {command: await command.run_on_validator()}
        except Exception:
            logger.exception("command failed: node=%s command=%s", node.executor_id, command)
            return {}

    async def run_challenge_command(
        self, node: Node, command: ChallengeCommand, readings_by_command: dict[Command, Any]
    ) -> dict[Command, Any]:
        # left out when the node did not give an answer the challenge is built from, or gave none to the challenge
        for needed_command in command.get_needed_node_commands():
            if needed_command not in readings_by_command:
                return {}
        try:
            open_challenge = command.open_challenge(readings_by_command)
        except Exception:
            logger.exception("command failed: node=%s command=%s", node.executor_id, command)
            return {}
        try:
            if open_challenge.node_command is None:
                return {command: open_challenge.judge_answer(None, 0.0)}
            sent_at = time.monotonic()
            node_readings = await self.run_node_commands(node, [open_challenge.node_command], one_at_a_time=True)
            if open_challenge.node_command not in node_readings:
                return {}
            node_answer = node_readings[open_challenge.node_command]
            return {command: open_challenge.judge_answer(node_answer, time.monotonic() - sent_at)}
        except Exception:
            logger.exception("command failed: node=%s command=%s", node.executor_id, command)
            return {}
        finally:
            open_challenge.close()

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

    async def run_node_commands(
        self, node: Node, commands: list[NodeCommand], one_at_a_time: bool
    ) -> dict[Command, Any]:
        if not commands:
            return {}
        try:
            return await self.node_command_client.do_many(node, commands, one_at_a_time=one_at_a_time)
        except Exception:
            logger.exception("commands failed: node=%s commands=%s", node.executor_id, commands)
            return {}
