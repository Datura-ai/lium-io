"""One pass a minute over a due-time table instead of the wave. Two levels: `run_pass` reads the telemetry of
every node, `process_node` takes one node from that telemetry to its saved decisions."""

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any

from scheduler.checks.base import Check, Decision, Family
from scheduler.commands.base import Command
from scheduler.commands.node_telemetry import NodeTelemetryReading, ReadNodeTelemetry
from scheduler.due_checks import (
    CheckRow,
    DueCheck,
    get_commands_from_checks,
    get_decision,
    get_due_checks,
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
        self.checks = checks
        self.node_source = node_source
        self.backend_data_source = backend_data_source
        self.check_table = check_table
        self.command_runner = command_runner
        self.decision_publisher = decision_publisher
        self.period_seconds_by_family = period_seconds_by_family
        self.task_timeout_seconds = task_timeout_seconds
        # one task at a time per node; the task object is held because asyncio keeps only a weak reference
        self.task_by_executor_id: dict[str, asyncio.Task] = {}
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
        # the telemetry of every free node first, then each of them gets its own task;
        # a node whose previous task still runs waits for the next pass
        pass_started_at = time.time()
        nodes = await self.node_source.get_nodes()
        # taken before the rows are read: a task that ends while they load has saved rows this pass does not see
        busy_executor_ids = set(self.task_by_executor_id)
        free_nodes = [node for node in nodes if node.executor_id not in busy_executor_ids]
        rows, telemetry_of_each_node = await asyncio.gather(
            self.check_table.load_rows(),
            asyncio.gather(*[self.read_telemetry(node) for node in free_nodes]),
        )
        for node, telemetry in zip(free_nodes, telemetry_of_each_node):
            task = asyncio.create_task(self.process_node(node, telemetry, rows, pass_started_at))
            self.task_by_executor_id[node.executor_id] = task
            task.add_done_callback(self.forget_task)
        logger.info(
            "scheduler pass: nodes=%d still_busy=%d silent=%d seconds=%.1f",
            len(nodes),
            len(busy_executor_ids),
            sum(telemetry is None for telemetry in telemetry_of_each_node),
            time.time() - pass_started_at,
        )

    async def process_node(
        self,
        node: Node,
        telemetry: NodeTelemetryReading | None,
        rows: dict[tuple[str, str], CheckRow],
        pass_started_at: float,
    ) -> None:
        # one node, top to bottom: the due checks its telemetry does not block, their commands, each rule's decision
        await self.publish_telemetry(node, telemetry, pass_started_at)

        due_checks = get_due_checks(self.checks, node, rows, due_before=pass_started_at + DUE_SOON_SECONDS)
        startable_checks = await self.keep_startable_checks(due_checks, node, telemetry, rows, pass_started_at)
        if not startable_checks:
            return

        readings_by_command = await self.run_commands(node, startable_checks)
        finished_at = time.time()
        # read again: a rental that began or ended during the check makes its readings worthless
        backend_data = await self.backend_data_source.get_backend_data()
        if is_node_rented(node, backend_data) != node.is_rented:
            logger.info("node changed hands during its checks: node=%s", node.executor_id)
            readings_by_command = {}

        verdict_by_check_name: dict[str, str] = {}
        for due_check in startable_checks:
            decision = await self.decide_and_save(
                due_check, readings_by_command, backend_data, pass_started_at, finished_at
            )
            verdict_by_check_name[due_check.check.name] = "none" if decision is None else decision.verdict
        logger.info(
            "node done: node=%s seconds=%.1f verdicts=%s",
            node.executor_id,
            finished_at - pass_started_at,
            verdict_by_check_name,
        )

    def forget_task(self, task: asyncio.Task) -> None:
        # one failed node must not stop the others: its failure is only logged
        executor_id = next(key for key, held_task in self.task_by_executor_id.items() if held_task is task)
        del self.task_by_executor_id[executor_id]
        if not task.cancelled() and task.exception() is not None:
            logger.error("node task failed: node=%s", executor_id, exc_info=task.exception())

    async def read_telemetry(self, node: Node) -> NodeTelemetryReading | None:
        # None when the node did not answer in time
        read_telemetry = ReadNodeTelemetry()
        try:
            # the wait for a slot is not the node's fault: the timeout starts after it
            async with self.node_slots:
                readings_by_command = await asyncio.wait_for(
                    self.command_runner.do_many(node, [read_telemetry], one_at_a_time=False),
                    timeout=TELEMETRY_TIMEOUT_SECONDS,
                )
        except Exception:
            logger.exception("telemetry failed: node=%s", node.executor_id)
            return None
        return readings_by_command.get(read_telemetry)

    async def publish_telemetry(
        self, node: Node, telemetry: NodeTelemetryReading | None, pass_started_at: float
    ) -> None:
        # a failed publish must not stop the node's checks
        if telemetry is None:
            return
        try:
            await self.decision_publisher.publish_telemetry(node, telemetry, pass_started_at)
        except Exception:
            logger.exception("telemetry publish failed: node=%s", node.executor_id)

    async def keep_startable_checks(
        self,
        due_checks: list[DueCheck],
        node: Node,
        telemetry: NodeTelemetryReading | None,
        rows: dict[tuple[str, str], CheckRow],
        pass_started_at: float,
    ) -> list[DueCheck]:
        # a blocked check is not started and keeps its due time: the next pass asks again
        startable_checks: list[DueCheck] = []
        for due_check in due_checks:
            start_blocker = get_start_blocker(due_check.check, node, telemetry, rows, pass_started_at)
            if start_blocker is None:
                startable_checks.append(due_check)
            elif start_blocker is not due_check.previous_start_blocker:
                # written only when the reason changes, so the table shows since when the check is held back
                await self.check_table.save_blocked(due_check, start_blocker, pass_started_at)
        return startable_checks

    async def run_commands(self, node: Node, due_checks: list[DueCheck]) -> dict[Command, Any]:
        # one request for everything the checks need; no readings when it failed or ran past the task timeout
        commands = get_commands_from_checks(due_checks)
        # reads alone may run side by side; anything heavier in the list makes the node run it in order
        one_at_a_time = any(due_check.check.family is not Family.READS for due_check in due_checks)
        try:
            return await asyncio.wait_for(
                self.command_runner.do_many(node, commands, one_at_a_time=one_at_a_time),
                timeout=self.task_timeout_seconds,
            )
        except Exception:
            logger.exception("commands failed: node=%s", node.executor_id)
            return {}

    async def decide_and_save(
        self,
        due_check: DueCheck,
        readings_by_command: dict[Command, Any],
        backend_data: Any,
        pass_started_at: float,
        finished_at: float,
    ) -> Decision | None:
        # None when the rule decided nothing, the backend did not record the decision, or the save failed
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
            return decision
        except Exception:
            # one failed save must not leave the node's other checks unsaved
            logger.exception("save failed: node=%s check=%s", due_check.target.target_id, due_check.check.name)
            return None

    def get_seconds_until_next_run(self, due_check: DueCheck, decision: Decision | None) -> float:
        # a decision may ask to come back sooner than the period; no decision comes back soon by itself
        period_seconds = due_check.check.period_seconds or self.period_seconds_by_family[due_check.check.family]
        if decision is None:
            return min(period_seconds, RETRY_AFTER_NO_DECISION_SECONDS)
        if decision.recheck_after_minutes is not None:
            return decision.recheck_after_minutes * 60
        return period_seconds
