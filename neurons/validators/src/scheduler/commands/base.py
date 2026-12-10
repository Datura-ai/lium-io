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
    # None means this command has no reviewed execution bound for the shadow wave window.
    @property
    def active_worker_seconds(self) -> int | None:
        return None

    name: ClassVar[str]            # the liumd command with its version, "read_disk_usage/1"
    reading_type: ClassVar[type]   # what the node's answer is parsed into


@dataclass(frozen=True)
class FollowUpCommand(Command):
    """A validator-side request built from the node's answers; it never contacts the node."""

    def get_needed_node_commands(self) -> list[NodeCommand]:
        raise NotImplementedError

    async def run_after_node_readings(self, readings_by_command: dict[Command, Any]) -> Any:
        raise NotImplementedError


class OpenChallenge:
    """One challenge sent to the node: it owns whatever must live until the answer is judged, a key for example."""

    node_command: NodeCommand | None    # None when the earlier answers already decide: nothing is sent

    def judge_answer(self, node_answer: Any, seconds_waited: float) -> Any:
        # the validator's own clock measured the wait; the node's word about time is not used.
        # With nothing sent the answer is None and the wait is zero.
        raise NotImplementedError

    def close(self) -> None:
        # called once, whether the node answered or not
        raise NotImplementedError


@dataclass(frozen=True)
class ChallengeCommand(Command):
    """A node request built from the node's earlier answers and judged on the validator when the answer is back."""

    def get_needed_node_commands(self) -> list[NodeCommand]:
        raise NotImplementedError

    def open_challenge(self, readings_by_command: dict[Command, Any]) -> OpenChallenge:
        raise NotImplementedError
