"""A due check and the steps of one pass over it: its targets, its commands, its decision, whether that is news."""

import logging
from dataclasses import dataclass, field
from typing import Any

from core.config import settings
from scheduler.checks.base import (
    Check,
    CheckInput,
    Decision,
    KnownVerdict,
    StartBlocker,
    TargetKind,
    Verdict,
)
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.commands.rented_pod import ReadRentedPod
from scheduler.storage import NodeBackendData
from scheduler.targets import Node, RentedPod, Target

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class CheckRow:
    # the past of one check on one target
    verdict: Verdict | None    # None until the first decision
    verdict_at: float | None    # unix time the verdict was last decided, ok or failed
    memory: Any | None
    next_due_at: float
    start_blocker: StartBlocker | None = None    # why the check, though due, was not started last time


@dataclass(frozen=True)
class DueCheck:
    check: Check
    target: Target
    commands: list[Command]
    memory: Any | None
    previous_verdict: Verdict | None = None
    previous_start_blocker: StartBlocker | None = None
    known_verdicts: dict[type[Check], KnownVerdict] = field(default_factory=dict)


def get_check_targets(node: Node, check: Check) -> list[Target]:
    # "every node", "only idle nodes" and "every rented pod" are decided here, not in each check
    if check.target_kind is TargetKind.RENTED_POD:
        return list(node.rented_pods)
    if check.target_kind is TargetKind.NODE:
        return [node]
    return [] if node.is_rented else [node]


def build_due_check(check: Check, target: Target, node: Node, rows: dict[tuple[str, str], CheckRow]) -> DueCheck:
    # a check with no row yet starts with no memory and no previous verdict
    commands = check.get_needed_commands(target)
    known_verdicts = get_known_verdicts(check, node, rows)
    row = rows.get((target.target_id, check.name))
    if row is None:
        return DueCheck(check, target, commands, memory=None, known_verdicts=known_verdicts)
    return DueCheck(check, target, commands, row.memory, row.verdict, row.start_blocker, known_verdicts)


def get_due_checks(
    checks: list[Check], node: Node, rows: dict[tuple[str, str], CheckRow], *, due_before: float
) -> list[DueCheck]:
    # the checks of this node whose time has come; a check with no row yet is due at once
    due_checks: list[DueCheck] = []
    for check in checks:
        for target in get_check_targets(node, check):
            row = rows.get((target.target_id, check.name))
            if row is None or row.next_due_at <= due_before:
                due_checks.append(build_due_check(check, target, node, rows))
    return due_checks


def get_known_verdicts(
    check: Check, node: Node, rows: dict[tuple[str, str], CheckRow]
) -> dict[type[Check], KnownVerdict]:
    # the last verdicts, on this node, of the checks the rule says it reads
    known_verdicts: dict[type[Check], KnownVerdict] = {}
    for needed_check in check.needed_checks:
        row = rows.get((node.executor_id, needed_check.name))
        if row is not None and row.verdict is not None and row.verdict_at is not None:
            known_verdicts[needed_check] = KnownVerdict(row.verdict, row.verdict_at)
    return known_verdicts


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
    backend_data: NodeBackendData,
    checked_at: float,
) -> Decision | None:
    # None when a reading is missing or the rule broke: the previous verdict stands
    has_every_reading = all(command in readings_by_command for command in due_check.commands)
    if not has_every_reading:
        return None
    if settings.VALIDATION_COMPARISON_ENABLED and due_check.check.uses_machine_and_initial_registration:
        machine = readings_by_command[ReadMachineSpecs()]
        if not machine.has_accepted_gpu_document(settings.VALIDATOR_LIUMD_EVIDENCE_MODE):
            return None
    if isinstance(due_check.target, RentedPod) and due_check.target.container_id:
        pod_command = ReadRentedPod(due_check.target.container_name)
        if pod_command in due_check.commands:
            container = readings_by_command[pod_command].container
            if container is not None and container.container_id != due_check.target.container_id:
                return None
    check_input = CheckInput(
        target=due_check.target,
        readings={type(command): readings_by_command[command] for command in due_check.commands},
        backend_data=backend_data,
        memory=due_check.memory,
        known_verdicts=due_check.known_verdicts,
        checked_at=checked_at,
    )
    try:
        return due_check.check.decide_verdict(check_input)
    except Exception:
        logger.exception("rule failed: target=%s check=%s", due_check.target.target_id, due_check.check.name)
        return None


def should_publish_decision(due_check: DueCheck, decision: Decision) -> bool:
    # only a changed verdict is news
    return decision.verdict not in (Verdict.UNKNOWN, due_check.previous_verdict)
