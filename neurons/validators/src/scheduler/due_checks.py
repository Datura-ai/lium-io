"""A due check and the steps of one pass over it: its targets, its commands, its decision, whether that is news."""

import logging
from dataclasses import dataclass
from typing import Any

from protocol.vc_protocol.compute_requests import RentedExecutorsResponse

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.targets import Node, Target

logger = logging.getLogger(__name__)

# a failed verdict older than this many periods of its family no longer blocks other checks
BLOCKING_VERDICT_MAX_AGE_PERIODS: int = 3


@dataclass(frozen=True)
class CheckRow:
    # the past of one check on one target
    verdict: Verdict | None    # None until the first decision
    checked_at: float | None    # unix time of the last decision
    memory: Any | None
    next_due_at: float


@dataclass(frozen=True)
class DueCheck:
    check: Check
    target: Target
    commands: list[Command]
    memory: Any | None
    previous_verdict: Verdict | None = None


@dataclass(frozen=True)
class DueFamily:
    # the unit of work: the due checks of one family on one node, run by one task
    node: Node
    family: Family
    due_checks: list[DueCheck]


def get_check_targets(node: Node, check: Check) -> list[Target]:
    # "every node", "only idle nodes" and "every rented pod" are decided here, not in each check
    if check.target_kind is TargetKind.RENTED_POD:
        return list(node.rented_pods)
    if check.target_kind is TargetKind.NODE:
        return [node]
    return [] if node.is_rented else [node]


def is_check_blocked_on_node(
    check: Check,
    node: Node,
    rows: dict[tuple[str, str], CheckRow],
    now: float,
    period_seconds_by_family: dict[Family, float],
) -> bool:
    # blocked while a check it names stands failed on this node; a failure nobody re-decided lately blocks nothing
    for blocking_check in check.blocked_by:
        blocking_row = rows.get((node.executor_id, blocking_check.name))
        if blocking_row is None or blocking_row.verdict is not Verdict.FAILED or blocking_row.checked_at is None:
            continue
        max_age_seconds = BLOCKING_VERDICT_MAX_AGE_PERIODS * period_seconds_by_family[blocking_check.family]
        if now - blocking_row.checked_at <= max_age_seconds:
            return True
    return False


def build_due_check(check: Check, target: Target, row: CheckRow | None) -> DueCheck:
    # a check with no row yet starts with no memory and no previous verdict
    commands = check.get_needed_commands(target)
    if row is None:
        return DueCheck(check, target, commands, memory=None, previous_verdict=None)
    return DueCheck(check, target, commands, memory=row.memory, previous_verdict=row.verdict)


def get_commands_from_checks(due_checks: list[DueCheck]) -> list[Command]:
    # checks share commands: each command once, in the order the checks asked for
    commands: list[Command] = []
    for due_check in due_checks:
        for command in due_check.commands:
            if command not in commands:
                commands.append(command)
    return commands


def get_decision(
    due_check: DueCheck,
    readings_by_command: dict[Command, Any],
    backend_data: RentedExecutorsResponse,
    checked_at: float,
) -> Decision | None:
    # None when a reading is missing or the rule broke: the previous verdict stands
    has_every_reading = all(command in readings_by_command for command in due_check.commands)
    if not has_every_reading:
        return None
    check_input = CheckInput(
        target=due_check.target,
        readings={type(command): readings_by_command[command] for command in due_check.commands},
        backend_data=backend_data,
        memory=due_check.memory,
        checked_at=checked_at,
    )
    try:
        return due_check.check.decide_verdict(check_input)
    except Exception:
        logger.exception("rule failed: target=%s check=%s", due_check.target.target_id, due_check.check.name)
        return None


def should_publish_decision(due_check: DueCheck, decision: Decision | None) -> bool:
    # only a changed verdict is news, unless the check publishes every decision
    if decision is None:
        return False
    if due_check.check.is_every_decision_published:
        return True
    return decision.verdict not in (Verdict.UNKNOWN, due_check.previous_verdict)
