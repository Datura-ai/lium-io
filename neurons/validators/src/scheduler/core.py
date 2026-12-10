"""One pass a minute over a due-time table instead of the wave: read each node's telemetry, start the checks that
are due and not blocked, save what they decided."""

import asyncio
import functools
import logging
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from scheduler.checks.base import Check, Decision, Family, StartBlocker
from scheduler.commands.base import Command
from scheduler.commands.node_telemetry import NodeTelemetryReading, ReadNodeTelemetry
from scheduler.due_checks import (
    CheckRow,
    DueCheck,
    DueFamily,
    build_due_check,
    get_check_targets,
    get_commands_from_checks,
    get_decision,
    is_node_rented,
    should_publish_decision,
)
from scheduler.interfaces import BackendDataSource, CheckTable, CommandRunner, DecisionPublisher, NodeSource
from scheduler.start_conditions import get_start_blocker
from scheduler.targets import Node

logger = logging.getLogger(__name__)

PASS_PERIOD_SECONDS: float = 60.0
# a check due before the middle of the gap to the next pass runs in this pass
DUE_SOON_SECONDS: float = PASS_PERIOD_SECONDS / 2
TELEMETRY_TIMEOUT_SECONDS: float = 10.0
# nodes read and started at the same time; the rest of the pass waits its turn
NODES_AT_ONCE: int = 50
# a check that decided nothing comes back after this long, or after its family period if that is sooner
RETRY_AFTER_NO_DECISION_SECONDS: float = 300.0


@dataclass(frozen=True)
class RunningFamily:
    # one task at a time per node per family
    executor_id: str
    family: Family


@dataclass
class SchedulerPass:
    # what one pass read once for every node, and what it counted for its log line
    started_at: float
    rows: dict[tuple[str, str], CheckRow]
    # taken before the rows were read: a task that ended while they loaded has saved a row this pass does not see
    families_running_before_load: set[RunningFamily]
    silent_node_count: int = 0
    started_family_count: int = 0
    blocked_count_by_start_blocker: dict[StartBlocker, int] = field(default_factory=lambda: defaultdict(int))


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
        self.node_slots = asyncio.Semaphore(NODES_AT_ONCE)

    async def run_scheduler(self, should_exit: Callable[[], bool]) -> None:
        while not should_exit():
            pass_started_at = time.monotonic()
            try:
                await self.run_pass()
            except Exception:
                logger.exception("scheduler pass failed")
            await asyncio.sleep(max(0.0, PASS_PERIOD_SECONDS - (time.monotonic() - pass_started_at)))

    async def run_pass(self) -> None:
        # every node: read its telemetry, then start what is due and not blocked
        nodes = await self.node_source.get_nodes()
        families_running_before_load = set(self.task_by_running_family)
        rows = await self.check_table.load_rows()
        scheduler_pass = SchedulerPass(time.time(), rows, families_running_before_load)
        await asyncio.gather(*[self.start_node_checks(node, scheduler_pass) for node in nodes])
        logger.info(
            "scheduler pass: nodes=%d silent=%d families_started=%d blocked=%s seconds=%.1f",
            len(nodes),
            scheduler_pass.silent_node_count,
            scheduler_pass.started_family_count,
            dict(scheduler_pass.blocked_count_by_start_blocker),
            time.time() - scheduler_pass.started_at,
        )

    async def start_node_checks(self, node: Node, scheduler_pass: SchedulerPass) -> None:
        # one failed node must not stop the pass for the others
        async with self.node_slots:
            try:
                telemetry = await self.read_telemetry(node)
                await self.start_due_families(node, telemetry, scheduler_pass)
                if telemetry is None:
                    scheduler_pass.silent_node_count += 1
                else:
                    await self.decision_publisher.publish_telemetry(node, telemetry, scheduler_pass.started_at)
            except Exception:
                logger.exception("node pass failed: node=%s", node.executor_id)

    async def read_telemetry(self, node: Node) -> NodeTelemetryReading | None:
        # None when the node did not answer in time
        read_telemetry = ReadNodeTelemetry()
        try:
            readings_by_command = await asyncio.wait_for(
                self.command_runner.do_many(node, [read_telemetry], one_at_a_time=False),
                timeout=TELEMETRY_TIMEOUT_SECONDS,
            )
        except Exception:
            logger.exception("telemetry failed: node=%s", node.executor_id)
            return None
        return readings_by_command.get(read_telemetry)

    async def start_due_families(
        self, node: Node, telemetry: NodeTelemetryReading | None, scheduler_pass: SchedulerPass
    ) -> None:
        # one task per family whose previous task is over and that has a due check nothing blocks
        for due_family in self.get_due_families(node, scheduler_pass):
            running_family = RunningFamily(node.executor_id, due_family.family)
            if running_family in scheduler_pass.families_running_before_load:
                continue
            startable_checks = await self.keep_startable_checks(due_family.due_checks, node, telemetry, scheduler_pass)
            if not startable_checks:
                continue
            startable_family = DueFamily(node, due_family.family, startable_checks)
            task = asyncio.create_task(self.check_node(startable_family, scheduler_pass.started_at))
            self.task_by_running_family[running_family] = task
            task.add_done_callback(functools.partial(self.forget_task, running_family))
            scheduler_pass.started_family_count += 1

    async def keep_startable_checks(
        self,
        due_checks: list[DueCheck],
        node: Node,
        telemetry: NodeTelemetryReading | None,
        scheduler_pass: SchedulerPass,
    ) -> list[DueCheck]:
        # a blocked check is not started and keeps its due time: the next pass asks again
        startable_checks: list[DueCheck] = []
        for due_check in due_checks:
            start_blocker = get_start_blocker(
                due_check.check, node, telemetry, scheduler_pass.rows, scheduler_pass.started_at
            )
            if start_blocker is None:
                startable_checks.append(due_check)
                continue
            scheduler_pass.blocked_count_by_start_blocker[start_blocker] += 1
            if start_blocker is not due_check.previous_start_blocker:
                # written only when the reason changes, so the table shows since when the check is held back
                await self.check_table.save_blocked(due_check, start_blocker, scheduler_pass.started_at)
        return startable_checks

    def forget_task(self, running_family: RunningFamily, task: asyncio.Task) -> None:
        del self.task_by_running_family[running_family]
        if not task.cancelled() and task.exception() is not None:
            logger.error("check task failed: %s", running_family, exc_info=task.exception())

    def get_due_families(self, node: Node, scheduler_pass: SchedulerPass) -> list[DueFamily]:
        # the checks whose time has come by this pass, grouped by family
        due_before = scheduler_pass.started_at + DUE_SOON_SECONDS
        due_families: list[DueFamily] = []
        for family, checks in self.checks_by_family.items():
            due_checks: list[DueCheck] = []
            for check in checks:
                for target in get_check_targets(node, check):
                    row = scheduler_pass.rows.get((target.target_id, check.name))
                    # a check with no row yet is due at once
                    if row is None or row.next_due_at <= due_before:
                        due_checks.append(build_due_check(check, target, node, scheduler_pass.rows))
            if due_checks:
                due_families.append(DueFamily(node, family, due_checks))
        return due_families

    async def check_node(self, due_family: DueFamily, pass_started_at: float) -> None:
        # run the commands the family's due checks need, then each rule decides
        node, family = due_family.node, due_family.family
        commands = get_commands_from_checks(due_family.due_checks)
        readings_by_command = await self.run_commands(node, family, commands)
        finished_at = time.time()
        # read again: a rental that began or ended during the check makes its readings worthless
        backend_data = await self.backend_data_source.get_backend_data()
        if is_node_rented(node, backend_data) != node.is_rented:
            logger.info("node changed hands during the check: node=%s family=%s", node.executor_id, family)
            readings_by_command = {}
        verdict_by_check_name: dict[str, str] = {}
        for due_check in due_family.due_checks:
            try:
                decision = get_decision(due_check, readings_by_command, backend_data, finished_at)
                if decision is not None and should_publish_decision(due_check, decision):
                    is_recorded = await self.decision_publisher.publish_decision(due_check, decision, finished_at)
                    if not is_recorded:
                        # saved as no decision: the row keeps the previous verdict, the next run publishes again
                        decision = None
                # counted from the pass, not from the end of the task: the check keeps its place in the passes
                next_due_at = pass_started_at + self.get_seconds_until_next_run(due_check, decision)
                await self.check_table.save_finished(due_check, decision, next_due_at)
                verdict_by_check_name[due_check.check.name] = "none" if decision is None else decision.verdict
            except Exception:
                # one failed save must not leave the family's other checks unsaved
                logger.exception("save failed: node=%s check=%s", node.executor_id, due_check.check.name)
        logger.info(
            "family done: node=%s family=%s seconds=%.1f verdicts=%s",
            node.executor_id,
            family,
            finished_at - pass_started_at,
            verdict_by_check_name,
        )

    async def run_commands(self, node: Node, family: Family, commands: list[Command]) -> dict[Command, Any]:
        # no readings when the commands failed or ran past the task timeout
        try:
            return await asyncio.wait_for(
                self.command_runner.do_many(node, commands, one_at_a_time=family is not Family.READS),
                timeout=self.task_timeout_seconds,
            )
        except Exception:
            logger.exception("commands failed: node=%s family=%s", node.executor_id, family)
            return {}

    def get_seconds_until_next_run(self, due_check: DueCheck, decision: Decision | None) -> float:
        # a decision may ask to come back sooner than the period; no decision comes back soon by itself
        period_seconds = due_check.check.period_seconds or self.period_seconds_by_family[due_check.check.family]
        if decision is None:
            return min(period_seconds, RETRY_AFTER_NO_DECISION_SECONDS)
        if decision.recheck_after_minutes is not None:
            return decision.recheck_after_minutes * 60
        return period_seconds
