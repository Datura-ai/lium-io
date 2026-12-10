"""DAH-8032: the scheduler's command runner (src/scheduler/command_runner.py) with a fake liumd client."""

from dataclasses import dataclass, field
from typing import Any, ClassVar

import pytest
from scheduler.command_runner import CommandRunner
from scheduler.commands.base import Command, FollowUpCommand, NodeCommand, ValidatorCommand
from scheduler.targets import Node

NODE = Node(
    executor_id="executor-1",
    miner_hotkey="miner-hotkey",
    public_address="203.0.113.7",
    is_rented=False,
    rented_pods=(),
)


@dataclass(frozen=True)
class ReadOnNodeAlpha(NodeCommand):
    name: ClassVar[str] = "read_alpha/1"
    reading_type: ClassVar[type] = str


@dataclass(frozen=True)
class ReadOnNodeBeta(NodeCommand):
    name: ClassVar[str] = "read_beta/1"
    reading_type: ClassVar[type] = str


@dataclass(frozen=True)
class RecordedValidatorCommand(ValidatorCommand):
    label: str
    events: list[str] = field(compare=False)
    raises: bool = field(default=False, compare=False)

    async def run_on_validator(self) -> str:
        self.events.append(self.label)
        if self.raises:
            raise RuntimeError("validator command failed")
        return f"{self.label} reading"


class FakeNodeCommandClient:
    def __init__(self, events: list[str], raises: bool = False) -> None:
        self.events = events
        self.raises = raises
        self.asked_commands: list[list[NodeCommand]] = []
        self.one_at_a_time_flags: list[bool] = []

    async def do_many(
        self, node: Node, commands: list[NodeCommand], *, one_at_a_time: bool
    ) -> dict[NodeCommand, Any]:
        self.one_at_a_time_flags.append(one_at_a_time)
        self.events.append("+".join(command.name for command in commands))
        self.asked_commands.append(commands)
        if self.raises:
            raise RuntimeError("liumd request failed")
        return {command: f"{command.name} reading" for command in commands}


@pytest.mark.asyncio
async def test_one_at_a_time_sends_every_node_command_in_one_request_that_the_node_runs_in_order():
    # Arrange
    node_command_client = FakeNodeCommandClient([])
    runner = CommandRunner(node_command_client=node_command_client)

    # Act
    readings_by_command = await runner.do_many(NODE, [ReadOnNodeAlpha(), ReadOnNodeBeta()], one_at_a_time=True)

    # Assert
    assert node_command_client.asked_commands == [[ReadOnNodeAlpha(), ReadOnNodeBeta()]]
    assert node_command_client.one_at_a_time_flags == [True]
    assert list(readings_by_command.values()) == ["read_alpha/1 reading", "read_beta/1 reading"]


@pytest.mark.asyncio
async def test_together_sends_every_node_command_in_one_request_and_runs_the_validator_commands():
    events: list[str] = []
    node_command_client = FakeNodeCommandClient(events)
    runner = CommandRunner(node_command_client=node_command_client)
    first_validator_command = RecordedValidatorCommand("first", events)
    second_validator_command = RecordedValidatorCommand("second", events)
    commands = [ReadOnNodeAlpha(), first_validator_command, ReadOnNodeBeta(), second_validator_command]

    readings_by_command = await runner.do_many(NODE, commands, one_at_a_time=False)

    assert node_command_client.asked_commands == [[ReadOnNodeAlpha(), ReadOnNodeBeta()]]
    assert readings_by_command == {
        ReadOnNodeAlpha(): "read_alpha/1 reading",
        ReadOnNodeBeta(): "read_beta/1 reading",
        first_validator_command: "first reading",
        second_validator_command: "second reading",
    }


@pytest.mark.asyncio
async def test_a_raising_validator_command_is_absent_and_the_others_still_answer():
    events: list[str] = []
    runner = CommandRunner(node_command_client=FakeNodeCommandClient(events))
    failing_command = RecordedValidatorCommand("failing", events, raises=True)
    working_command = RecordedValidatorCommand("working", events)

    readings_by_command = await runner.do_many(
        NODE, [failing_command, working_command, ReadOnNodeAlpha()], one_at_a_time=False
    )

    assert readings_by_command == {working_command: "working reading", ReadOnNodeAlpha(): "read_alpha/1 reading"}


@pytest.mark.asyncio
async def test_a_failed_node_request_leaves_its_commands_absent_and_the_next_ones_still_run():
    events: list[str] = []
    runner = CommandRunner(node_command_client=FakeNodeCommandClient(events, raises=True))
    validator_command = RecordedValidatorCommand("validator", events)

    readings_by_command = await runner.do_many(NODE, [ReadOnNodeAlpha(), validator_command], one_at_a_time=True)

    assert readings_by_command == {validator_command: "validator reading"}


@pytest.mark.asyncio
async def test_no_node_request_is_sent_without_node_commands():
    events: list[str] = []
    node_command_client = FakeNodeCommandClient(events)
    runner = CommandRunner(node_command_client=node_command_client)

    await runner.do_many(NODE, [RecordedValidatorCommand("validator", events)], one_at_a_time=False)

    assert node_command_client.asked_commands == []


@dataclass(frozen=True)
class AskAboutAlpha(FollowUpCommand):
    raises: bool = field(default=False, compare=False)

    def get_needed_node_commands(self) -> list[NodeCommand]:
        return [ReadOnNodeAlpha()]

    async def run_after_node_readings(self, readings_by_command: dict[Command, Any]) -> str:
        if self.raises:
            raise RuntimeError("follow-up failed")
        return f"asked about {readings_by_command[ReadOnNodeAlpha()]}"


@pytest.mark.asyncio
async def test_a_follow_up_command_gets_the_answers_of_the_one_request_to_the_node():
    # Arrange
    node_command_client = FakeNodeCommandClient([])
    runner = CommandRunner(node_command_client=node_command_client)

    # Act
    readings_by_command = await runner.do_many(NODE, [AskAboutAlpha(), ReadOnNodeAlpha()], one_at_a_time=False)

    # Assert
    assert node_command_client.asked_commands == [[ReadOnNodeAlpha()]]
    assert readings_by_command[AskAboutAlpha()] == "asked about read_alpha/1 reading"


@pytest.mark.asyncio
async def test_a_follow_up_command_is_left_out_when_the_node_did_not_answer():
    # Arrange
    runner = CommandRunner(node_command_client=FakeNodeCommandClient([], raises=True))

    # Act
    readings_by_command = await runner.do_many(NODE, [AskAboutAlpha(), ReadOnNodeAlpha()], one_at_a_time=False)

    # Assert
    assert readings_by_command == {}


@pytest.mark.asyncio
async def test_a_follow_up_command_that_raises_is_left_out_and_the_node_answers_stay():
    # Arrange
    runner = CommandRunner(node_command_client=FakeNodeCommandClient([]))

    # Act
    readings_by_command = await runner.do_many(
        NODE, [AskAboutAlpha(raises=True), ReadOnNodeAlpha()], one_at_a_time=True
    )

    # Assert
    assert readings_by_command == {ReadOnNodeAlpha(): "read_alpha/1 reading"}
