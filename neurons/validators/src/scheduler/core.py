"""One pass a minute over a due-time table instead of the wave. Two levels: `run_pass` gives every node a task,
`process_node` takes one node from its telemetry to its saved decisions. Nodes, rentals and telemetry come from
the storage; the core reads nothing from the outside itself."""

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any
from uuid import uuid4

from core.config import settings, shared_client
from services.task.checks.rented_mid_cycle import RentalMarkersUnavailable
from services.validation_observations import queue_observation, scheduler_pass_id
from scheduler.commands.host_capabilities import ProbeHostCapabilities
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.checks.base import Check, Decision, Family, TargetKind
from scheduler.commands.base import Command, NodeCommand
from scheduler.commands.node_telemetry import NodeTelemetryReading
from scheduler.due_checks import (
    CheckRow,
    DueCheck,
    get_commands_from_checks,
    get_decision,
    get_due_checks,
    should_publish_decision,
)
from scheduler.interfaces import CheckTable, CommandRunner, DecisionPublisher
from scheduler.report_machine_steps import accepted_machine_check, hardware_event_context
from scheduler.start_conditions import get_start_blocker
from scheduler.storage import Storage
from scheduler.targets import Node

logger = logging.getLogger(__name__)

PASS_PERIOD_SECONDS: float = 60.0
# a check due before the middle of the gap to the next pass runs in this pass
DUE_SOON_SECONDS: float = PASS_PERIOD_SECONDS / 2
# a check that decided nothing comes back after this long, or after its family period if that is sooner
RETRY_AFTER_NO_DECISION_SECONDS: float = 300.0


class Scheduler:
    def __init__(
        self,
        *,
        checks: list[Check],
        storage: Storage,
        check_table: CheckTable,
        command_runner: CommandRunner,
        decision_publisher: DecisionPublisher,
        period_seconds_by_family: dict[Family, float],
        task_timeout_seconds: float,
        cycle_identity: Callable[[], dict | None] | None = None,
    ) -> None:
        self.checks = checks
        self.storage = storage
        self.check_table = check_table
        self.command_runner = command_runner
        self.decision_publisher = decision_publisher
        self.period_seconds_by_family = period_seconds_by_family
        self.task_timeout_seconds = task_timeout_seconds
        self.cycle_identity = cycle_identity
        # one task at a time per node; the task object is held because asyncio keeps only a weak reference
        self.task_by_executor_id: dict[str, asyncio.Task] = {}

    async def run_scheduler(self, should_exit: Callable[[], bool]) -> None:
        while not should_exit():
            pass_started_at = time.monotonic()
            try:
                await self.run_pass()
            except Exception:
                logger.exception("scheduler pass failed")
            await asyncio.sleep(max(0.0, PASS_PERIOD_SECONDS - (time.monotonic() - pass_started_at)))

    async def run_pass(self) -> None:
        # every node gets its own task; a node whose previous task still runs waits for the next pass
        pass_started_at = time.time()
        # taken before the rows are read: a task that ends while they load has saved rows this pass does not see
        busy_executor_ids = set(self.task_by_executor_id)
        nodes, rows = await asyncio.gather(self.storage.get_nodes(), self.check_table.load_rows())
        for node in nodes:
            if node.executor_id in busy_executor_ids:
                continue
            task = asyncio.create_task(self.process_node(node, rows, pass_started_at))
            self.task_by_executor_id[node.executor_id] = task
            task.add_done_callback(self.forget_task)
        logger.info("scheduler pass: nodes=%d still_busy=%d", len(nodes), len(busy_executor_ids))

    async def process_node(self, node: Node, rows: dict[tuple[str, str], CheckRow], pass_started_at: float) -> None:
        if not settings.VALIDATION_COMPARISON_ENABLED:
            await self.run_node_checks(node, rows, pass_started_at)
            return
        token = scheduler_pass_id.set(str(uuid4()))
        try:
            if node.rental_registration_conflict:
                queue_observation("scheduler_registration_conflict", {
                    "pass_id": scheduler_pass_id.get(), "executor_uuid": node.executor_id,
                    "miner_hotkey": node.miner_hotkey, "started_at": pass_started_at, "finished_at": time.time(),
                })
                return
            await self.run_node_checks(node, rows, pass_started_at)
        except RentalMarkersUnavailable:
            queue_observation("scheduler_rental_read_error", {
                "pass_id": scheduler_pass_id.get(), "executor_uuid": node.executor_id,
                "miner_hotkey": node.miner_hotkey, "started_at": pass_started_at, "finished_at": time.time(),
            })
            raise
        finally:
            scheduler_pass_id.reset(token)

    async def run_node_checks(self, node: Node, rows: dict[tuple[str, str], CheckRow], pass_started_at: float) -> None:
        # one node, top to bottom: its telemetry, the due checks nothing blocks, their commands, each rule's decision
        run_started = time.perf_counter()
        stored_telemetry = await self.storage.get_telemetry(node.executor_id)
        telemetry = None if stored_telemetry is None else stored_telemetry.reading

        due_checks = get_due_checks(self.checks, node, rows, due_before=pass_started_at + DUE_SOON_SECONDS)
        startable_checks = await self.keep_startable_checks(due_checks, node, telemetry, rows, pass_started_at)
        if settings.VALIDATION_COMPARISON_ENABLED and settings.SCHEDULER_GPU_CHECKS_ENABLED:
            if any(due.check.target_kind is TargetKind.IDLE_NODE for due in startable_checks):
                if await self.storage.get_new_renter_pod(node, pass_started_at) is not None:
                    startable_checks = [due for due in startable_checks if due.check.target_kind is not TargetKind.IDLE_NODE]
        if not startable_checks:
            if settings.VALIDATION_COMPARISON_ENABLED:
                queue_observation("scheduler_no_checks", {
                    "pass_id": scheduler_pass_id.get(), "executor_uuid": node.executor_id,
                    "miner_hotkey": node.miner_hotkey, "is_rented": node.is_rented,
                    "rental_pod_ids": sorted(node.rental_pod_ids),
                    "due_checks": [due.check.name for due in due_checks],
                    "started_at": pass_started_at, "finished_at": time.time(),
                })
            return

        cycle_at_start = self.cycle_identity() if self.cycle_identity else None
        commands_started_at = time.time()
        readings_by_command = await self.run_commands(node, startable_checks)
        returned_readings = readings_by_command
        finished_at = time.time()
        # a rental that began or ended during the checks, or a node that is gone, makes their readings worthless
        node_now = await self.storage.get_node(node.executor_id)
        rental_unchanged = node.has_same_registration_and_rental(node_now)
        new_renter_pod = None
        if settings.VALIDATION_COMPARISON_ENABLED and rental_unchanged:
            new_renter_pod = await self.storage.get_new_renter_pod(node, pass_started_at)
            rental_unchanged = new_renter_pod is None
        if not rental_unchanged:
            logger.info("node changed hands during its checks: node=%s", node.executor_id)
            readings_by_command = {}
        node_backend_data = await self.storage.get_node_backend_data(node.executor_id)

        cycle_at_finish = self.cycle_identity() if settings.VALIDATION_COMPARISON_ENABLED and self.cycle_identity else None
        comparison_checks = []
        verdict_by_check_name: dict[str, str] = {}
        for due_check in startable_checks:
            try:
                # These wave positions read the initial snapshot before the rental-change guard. A registration change invalidates it.
                can_use_initial_registration = (
                    settings.VALIDATION_COMPARISON_ENABLED and due_check.check.uses_machine_and_initial_registration
                    and node.has_same_registration(node_now)
                )
                decision_started = time.perf_counter()
                measured = get_decision(due_check, returned_readings, node_backend_data, finished_at) if rental_unchanged or can_use_initial_registration else None
                decision = measured if rental_unchanged else None
                if settings.VALIDATION_COMPARISON_ENABLED:
                    check_observation = {
                        "check": due_check.check.name, "target": due_check.target.target_id, "decision": decision,
                        "validator_readings": {
                            type(command).__name__: returned_readings[command]
                            for command in due_check.commands
                            if not isinstance(command, NodeCommand) and command in returned_readings
                        },
                    }
                    machine = returned_readings.get(ReadMachineSpecs())
                    event_context = None
                    if measured and machine is not None and due_check.check.uses_machine_and_initial_registration:
                        elapsed_ms = int((time.perf_counter() - decision_started) * 1000)
                        event_context = hardware_event_context(
                            machine, returned_readings.get(ProbeHostCapabilities()), node_backend_data.gpu_splitting_min_count,
                            cycle_at_finish if cycle_at_finish == cycle_at_start else None,
                        )
                        event_context.update(execution_time_ms=elapsed_ms, elapsed_time_ms=int((time.perf_counter() - run_started) * 1000))
                    accepted = accepted_machine_check(
                        due_check.check.name, measured, machine, node, scheduler_pass_id.get(), event_context,
                    )
                    if accepted is not None:
                        check_observation["accepted_check"] = accepted
                    comparison_checks.append(check_observation)
                # 2. news goes to the backend
                if not settings.VALIDATION_COMPARISON_ENABLED and decision is not None and should_publish_decision(due_check, decision):
                    is_recorded = await self.decision_publisher.publish_decision(due_check, decision, finished_at)
                    if not is_recorded:
                        # saved as no decision: the row keeps the previous verdict, the next run publishes again
                        decision = None
                # 3. the row is saved with the next due time, counted from the pass, not from the end of the
                # task: the check keeps its place in the passes
                next_due_at = pass_started_at + self.get_seconds_until_next_run(due_check, decision)
                await self.check_table.save_finished(due_check, decision, next_due_at)
                verdict_by_check_name[due_check.check.name] = "none" if decision is None else decision.verdict
            except Exception:
                # one failed check must not leave the node's other checks unsaved
                logger.exception("save failed: node=%s check=%s", node.executor_id, due_check.check.name)
        if settings.VALIDATION_COMPARISON_ENABLED:
            reading = readings_by_command.get(ReadMachineSpecs())
            queue_observation("scheduler", {
                "pass_id": scheduler_pass_id.get(), "rental_unchanged": rental_unchanged,
                "executor_uuid": node.executor_id, "miner_hotkey": node.miner_hotkey,
                "miner_coldkey": node.miner_coldkey, "executor_ip": node.public_address,
                "netuid": settings.BITTENSOR_NETUID, "is_rented": node.is_rented,
                "rental_pod_ids": sorted(node.rental_pod_ids), "new_renter_pod": new_renter_pod,
                "rental_containers": {pod.pod_id: pod.container_name for pod in node.rented_pods},
                "owned_rental_gpu_count": node.owned_rental_gpu_count,
                "gpu_splitting_min_count": node_backend_data.gpu_splitting_min_count,
                "min_free_disk_gb": settings.MIN_FREE_DISK_GB,
                "rental_container_ids": {pod.pod_id: pod.container_id for pod in node.rented_pods},
                "fleet_ssh_target_count": (
                    node.fleet_ssh_target_count if node_now and node_now.fleet_ssh_target_count == node.fleet_ssh_target_count
                    else None
                ),
                **({"executor_port": node.executor_port} if node.executor_port is not None else {}),
                "started_at": commands_started_at, "finished_at": finished_at,
                "is_spot": node_backend_data.is_spot,
                "cycle_at_start": cycle_at_start, "cycle_at_finish": cycle_at_finish,
                "score_policy": {
                    "base_price": shared_client.config.machine_prices.get(reading.gpu_model or "", 0) if reading else None,
                    "max_price_rate": shared_client.config.machine_max_price_rate,
                    "tcb_enforced": settings.ENABLE_TCB_ENFORCEMENT,
                    "provider_load_enforced": settings.PROVIDER_SIDE_LOAD_ENFORCEMENT_ENABLED,
                    "machine_evidence_mode": settings.VALIDATOR_LIUMD_EVIDENCE_MODE,
                },
                "specs": reading.specs if reading is not None else None, "checks": comparison_checks,
                "host_capabilities_read": ProbeHostCapabilities() in readings_by_command,
            })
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

    def get_seconds_until_next_run(self, due_check: DueCheck, decision: Decision | None) -> float:
        # a decision may ask to come back sooner than the period; no decision comes back soon by itself
        period_seconds = due_check.check.period_seconds or self.period_seconds_by_family[due_check.check.family]
        if decision is None:
            return min(period_seconds, RETRY_AFTER_NO_DECISION_SECONDS)
        if decision.recheck_after_minutes is not None:
            return decision.recheck_after_minutes * 60
        return period_seconds
