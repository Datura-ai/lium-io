"""One loop and a due-time table instead of the wave: find the checks that are due, run them, save what they decided."""

import asyncio
import functools
import logging
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from protocol.vc_protocol.compute_requests import RentedExecutorsResponse

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.targets import Node, Target

logger = logging.getLogger(__name__)

LOOP_PAUSE_SECONDS: float = 1.0
# a failed verdict older than this many periods of its family no longer blocks other checks
BLOCKING_VERDICT_MAX_AGE_PERIODS: int = 3
# a check due within this share of its family's period runs with the family now: one request per node, not two
JOINING_PERIOD_SHARE: float = 0.5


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


@dataclass(frozen=True)
class RunningFamily:
    # one task at a time per node per family
    executor_id: str
    family: Family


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

    async def save_finished(self, due_check: DueCheck, decision: Decision | None, next_due_at: float) -> None: ...


class DecisionPublisher(Protocol):
    # True when the backend recorded the decision; never raises
    async def publish_decision(self, due_check: DueCheck, decision: Decision, decided_at: float) -> bool: ...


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


def should_publish_decision(due_check: DueCheck, decision: Decision) -> bool:
    # only a changed verdict is news, unless the check publishes every decision
    if due_check.check.is_every_decision_published:
        return True
    return decision.verdict not in (Verdict.UNKNOWN, due_check.previous_verdict)


class Scheduler:
    def __init__(
        self,
        *,
        checks: list[Check],
        node_source: NodeSource,
        backend_data_source: BackendDataSource,
        check_table: CheckTable,
        command_runner: CommandRunner,
        decision_publisher: DecisionPublisher,
        period_seconds_by_family: dict[Family, float],
        task_timeout_seconds: float,
    ) -> None:
        self.node_source = node_source
        self.backend_data_source = backend_data_source
        self.check_table = check_table
        self.command_runner = command_runner
        self.decision_publisher = decision_publisher
        self.period_seconds_by_family = period_seconds_by_family
        self.task_timeout_seconds = task_timeout_seconds
        self.checks_by_family: dict[Family, list[Check]] = defaultdict(list)
        for check in checks:
            self.checks_by_family[check.family].append(check)
        # the task object is held because asyncio keeps only a weak reference
        self.task_by_running_family: dict[RunningFamily, asyncio.Task] = {}

    async def run_scheduler(self, should_exit: Callable[[], bool]) -> None:
        while not should_exit():
            try:
                await self.start_due_checks()
            except Exception:
                logger.exception("scheduler pass failed")
            await asyncio.sleep(LOOP_PAUSE_SECONDS)

    async def start_due_checks(self) -> None:
        # one task per node per family whose checks are due and whose previous task is over
        nodes, backend_data = await asyncio.gather(
            self.node_source.get_nodes(), self.backend_data_source.get_backend_data()
        )
        # taken before the rows are read: a task that ends while they load has saved a row this pass may not see
        families_running_before_load = set(self.task_by_running_family)
        rows = await self.check_table.load_rows()
        now = time.time()
        for node in nodes:
            for due_family in self.get_due_families(node, rows, now):
                running_family = RunningFamily(node.executor_id, due_family.family)
                if running_family not in families_running_before_load:
                    self.start_family_task(running_family, due_family, backend_data)

    def start_family_task(
        self, running_family: RunningFamily, due_family: DueFamily, backend_data: RentedExecutorsResponse
    ) -> None:
        task = asyncio.create_task(self.check_node(due_family, backend_data))
        self.task_by_running_family[running_family] = task
        task.add_done_callback(functools.partial(self.forget_task, running_family))

    def forget_task(self, running_family: RunningFamily, task: asyncio.Task) -> None:
        del self.task_by_running_family[running_family]
        if not task.cancelled() and task.exception() is not None:
            logger.error("check task failed: %s", running_family, exc_info=task.exception())

    def get_due_families(self, node: Node, rows: dict[tuple[str, str], CheckRow], now: float) -> list[DueFamily]:
        due_families: list[DueFamily] = []
        for family in self.checks_by_family:
            due_checks = self.get_due_checks_of_family(node, family, rows, now)
            if due_checks:
                due_families.append(DueFamily(node, family, due_checks))
        return due_families

    def get_due_checks_of_family(
        self, node: Node, family: Family, rows: dict[tuple[str, str], CheckRow], now: float
    ) -> list[DueCheck]:
        # empty unless one check of the family is due; then its checks due soon come along
        joins_when_due_before = now + JOINING_PERIOD_SHARE * self.period_seconds_by_family[family]
        is_family_due = False
        due_checks: list[DueCheck] = []
        for check in self.checks_by_family[family]:
            if is_check_blocked_on_node(check, node, rows, now, self.period_seconds_by_family):
                continue
            for target in get_check_targets(node, check):
                row = rows.get((target.target_id, check.name))
                # a check with no row yet is due at once
                next_due_at = row.next_due_at if row is not None else now
                if next_due_at > joins_when_due_before:
                    continue
                if next_due_at <= now:
                    is_family_due = True
                due_checks.append(build_due_check(check, target, row))
        return due_checks if is_family_due else []

    async def check_node(self, due_family: DueFamily, backend_data: RentedExecutorsResponse) -> None:
        # run the commands the family's due checks need, then each rule decides
        node, family = due_family.node, due_family.family
        commands = get_commands_from_checks(due_family.due_checks)
        readings_by_command: dict[Command, Any] = {}
        try:
            readings_by_command = await self.run_commands(node, family, commands)
        except Exception:
            logger.exception("commands failed: node=%s family=%s", node.executor_id, family)
        # one time for the whole family: its checks come due together again
        finished_at = time.time()
        for due_check in due_family.due_checks:
            try:
                await self.decide_and_save(due_check, readings_by_command, backend_data, finished_at)
            except Exception:
                # one failed save must not leave the family's other checks unsaved
                logger.exception("save failed: node=%s check=%s", node.executor_id, due_check.check.name)

    async def run_commands(self, node: Node, family: Family, commands: list[Command]) -> dict[Command, Any]:
        # raises when the commands ran past the task timeout
        return await asyncio.wait_for(
            self.command_runner.do_many(node, commands, one_at_a_time=family is not Family.READS),
            timeout=self.task_timeout_seconds,
        )

    async def decide_and_save(
        self,
        due_check: DueCheck,
        readings_by_command: dict[Command, Any],
        backend_data: RentedExecutorsResponse,
        finished_at: float,
    ) -> None:
        decision = get_decision(due_check, readings_by_command, backend_data, finished_at)
        next_due_at = finished_at + self.get_seconds_until_next_run(due_check, decision)
        if decision is not None and should_publish_decision(due_check, decision):
            is_recorded = await self.decision_publisher.publish_decision(due_check, decision, finished_at)
            if not is_recorded:
                # saved as no decision: the row keeps the previous verdict, so the next run publishes the change again
                decision = None
        await self.check_table.save_finished(due_check, decision, next_due_at)

    def get_seconds_until_next_run(self, due_check: DueCheck, decision: Decision | None) -> float:
        # a decision may ask to come back sooner than the family period
        if decision is not None and decision.recheck_after_minutes is not None:
            return decision.recheck_after_minutes * 60
        return self.period_seconds_by_family[due_check.check.family]
