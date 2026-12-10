"""What the scheduler needs from the outside; `construct.py` wires the real ones."""

from typing import Any, Protocol

from protocol.vc_protocol.compute_requests import RentedExecutorsResponse

from scheduler.checks.base import Decision, StartBlocker
from scheduler.commands.base import Command
from scheduler.commands.node_telemetry import NodeTelemetryReading
from scheduler.due_checks import CheckRow, DueCheck
from scheduler.targets import Node


class NodeSource(Protocol):
    async def get_nodes(self) -> list[Node]: ...


class BackendDataSource(Protocol):
    async def get_backend_data(self) -> RentedExecutorsResponse: ...


class CommandRunner(Protocol):
    async def do_many(self, node: Node, commands: list[Command], *, one_at_a_time: bool) -> dict[Command, Any]:
        # a command that gave no reading is absent from the answer
        ...


class CheckTable(Protocol):
    async def load_rows(self) -> dict[tuple[str, str], CheckRow]:
        # rows of the registered checks, keyed by (target_id, check_name)
        ...

    async def save_finished(self, due_check: DueCheck, decision: Decision | None, next_due_at: float) -> None:
        # a finished check is no longer blocked
        ...

    async def save_blocked(self, due_check: DueCheck, start_blocker: StartBlocker, blocked_at: float) -> None:
        # keeps the verdict, the memory and the due time; the time of the first block in a row is kept too
        ...


class DecisionPublisher(Protocol):
    # True when the backend recorded the decision; never raises
    async def publish_decision(self, due_check: DueCheck, decision: Decision, decided_at: float) -> bool: ...

    # never raises
    async def publish_telemetry(self, node: Node, telemetry: NodeTelemetryReading, read_at: float) -> None: ...
