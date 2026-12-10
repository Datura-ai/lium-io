"""DAH-8032: the input of a scheduler rule, shared by the check tests."""

from typing import Any

from scheduler.checks.base import CheckInput
from scheduler.commands.base import Command
from scheduler.targets import Node, Target

from protocol.vc_protocol.compute_requests import RentedExecutorsResponse

CHECKED_AT = 1_765_000_000.0
NODE = Node(executor_id="executor-1", miner_hotkey="miner-hotkey", is_rented=False, rented_pods=())


def build_check_input(
    readings: dict[type[Command], Any],
    *,
    target: Target = NODE,
    memory: Any = None,
    backend_data: RentedExecutorsResponse | None = None,
    checked_at: float = CHECKED_AT,
) -> CheckInput:
    # the one input of a rule, with a free node and an empty backend answer unless the test says otherwise
    if backend_data is None:
        backend_data = RentedExecutorsResponse(executors={})
    return CheckInput(
        target=target,
        readings=readings,
        backend_data=backend_data,
        memory=memory,
        checked_at=checked_at,
    )
