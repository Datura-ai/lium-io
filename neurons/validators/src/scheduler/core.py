"""One loop and a due-time table instead of the wave: find the checks that are due, run them, save what they decided."""

import asyncio
import logging
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, ClassVar, Generic, Protocol, TypeVar

from protocol.vc_protocol.compute_requests import RentedExecutorsResponse

logger = logging.getLogger(__name__)

Memory = TypeVar("Memory")
Evidence = TypeVar("Evidence")

LOOP_PAUSE_SECONDS: float = 1.0
# a failed verdict older than this many periods of its family no longer blocks other checks
BLOCKING_VERDICT_MAX_AGE_PERIODS: int = 3
# a check due within this share of its family's period runs with the family now: one request per node, not two
JOINING_PERIOD_SHARE: float = 0.5


class Family(StrEnum):
    # one family = one task per node; a StrEnum so the table stores the plain word
    TELEMETRY = "telemetry"
    POD_WATCH = "pod_watch"
    READS = "reads"
    PORTS = "ports"
    GPU = "gpu"
    NETWORK = "network"
    RENTAL_PROBE = "rental_probe"
    HOST_CONFIG = "host_config"    # probes that start containers; rare
    HOST_UPKEEP = "host_upkeep"


class TargetKind(StrEnum):
    NODE = "node"    # rented or not
    IDLE_NODE = "idle_node"
    RENTED_POD = "rented_pod"


class Verdict(StrEnum):
    OK = "ok"
    FAILED = "failed"
    UNKNOWN = "unknown"    # changes nothing: the previous verdict stands


@dataclass(frozen=True)
class RentedPod:
    pod_id: str
    executor_id: str
    node_ip_address: str
    ssh_port: int | None

    @property
    def target_id(self) -> str:
        return self.pod_id


@dataclass(frozen=True)
class Node:
    executor_id: str
    miner_hotkey: str
    is_rented: bool
    rented_pods: tuple[RentedPod, ...]    # only the running ones with an SSH port

    @property
    def target_id(self) -> str:
        return self.executor_id


Target = Node | RentedPod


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
    name: ClassVar[str]            # the liumd command with its version, "read_disk_usage/1"
    reading_type: ClassVar[type]   # what the node's answer is parsed into


@dataclass(frozen=True)
class Decision(Generic[Memory, Evidence]):
    # what every check returns; the scheduler saves it without knowing the check
    verdict: Verdict
    reason: str | None = None              # short code of why it failed
    next_memory: Memory | None = None      # handed back to the same check next time
    evidence: Evidence | None = None       # the figures behind the verdict, saved and published with it
    recheck_after_minutes: float | None = None    # sooner than the family period


@dataclass(frozen=True)
class CheckInput(Generic[Memory]):
    # the one input of every rule
    target: Target
    readings: dict[type[Command], Any]     # what this check's own commands returned
    backend_data: RentedExecutorsResponse
    memory: Memory | None
    checked_at: float    # unix time of this decision; a rule never reads the clock itself


class Check(Generic[Memory]):
    name: ClassVar[str]
    family: ClassVar[Family]
    target_kind: ClassVar[TargetKind]
    memory_type: ClassVar[type | None] = None    # how the table reads the saved memory back
    # checks of the node itself; while one of them stands failed this check is not started
    blocked_by: ClassVar[tuple[type["Check"], ...]] = ()
    # False: only a changed verdict is published; True for a check whose evidence is the news each time
    is_every_decision_published: ClassVar[bool] = False

    def get_needed_commands(self, target: Any) -> list[Command]:
        raise NotImplementedError

    def decide_verdict(self, check_input: CheckInput[Memory]) -> Decision[Memory, Any]:
        raise NotImplementedError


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
        # one task per node per family; the task object is held because asyncio keeps only a weak reference
        self.task_by_running_family: dict[tuple[str, Family], asyncio.Task] = {}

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
                running_family = (node.executor_id, due_family.family)
                if running_family in families_running_before_load:
                    continue
                task = asyncio.create_task(self.check_node(due_family, backend_data))
                self.task_by_running_family[running_family] = task
                task.add_done_callback(lambda finished_task, key=running_family: self.forget_task(key, finished_task))

    def forget_task(self, running_family: tuple[str, Family], task: asyncio.Task) -> None:
        del self.task_by_running_family[running_family]
        if not task.cancelled() and task.exception() is not None:
            logger.error("check task failed: %s", running_family, exc_info=task.exception())

    def get_due_families(self, node: Node, rows: dict[tuple[str, str], CheckRow], now: float) -> list[DueFamily]:
        # a family is due when one of its checks is; its checks due soon join it; a check with no row is due at once
        joining_checks_by_family: dict[Family, list[DueCheck]] = defaultdict(list)
        due_families: set[Family] = set()
        for check in self.checks:
            if is_check_blocked_on_node(check, node, rows, now, self.period_seconds_by_family):
                continue
            joins_when_due_before = now + JOINING_PERIOD_SHARE * self.period_seconds_by_family[check.family]
            for target in get_check_targets(node, check):
                row = rows.get((target.target_id, check.name))
                if row is not None and row.next_due_at > joins_when_due_before:
                    continue
                if row is None or row.next_due_at <= now:
                    due_families.add(check.family)
                joining_checks_by_family[check.family].append(
                    DueCheck(
                        check,
                        target,
                        check.get_needed_commands(target),
                        row.memory if row else None,
                        row.verdict if row else None,
                    )
                )
        return [
            DueFamily(node, family, joining_checks)
            for family, joining_checks in joining_checks_by_family.items()
            if family in due_families
        ]

    async def check_node(self, due_family: DueFamily, backend_data: RentedExecutorsResponse) -> None:
        # run the commands the family's due checks need, then each rule decides
        node, family = due_family.node, due_family.family
        # checks share commands; the order each check asked for is kept
        commands = list(dict.fromkeys(command for due_check in due_family.due_checks for command in due_check.commands))
        readings_by_command: dict[Command, Any] = {}
        try:
            readings_by_command = await asyncio.wait_for(
                self.command_runner.do_many(node, commands, one_at_a_time=family is not Family.READS),
                timeout=self.task_timeout_seconds,
            )
        except Exception:
            logger.exception("commands failed: node=%s family=%s", node.executor_id, family)
        family_period_seconds = self.period_seconds_by_family[family]
        # one time for the whole family: its checks come due together again
        finished_at = time.time()
        for due_check in due_family.due_checks:
            try:
                await self.decide_and_save(
                    due_check, readings_by_command, backend_data, family_period_seconds, finished_at
                )
            except Exception:
                # one failed save must not leave the family's other checks unsaved
                logger.exception("save failed: node=%s check=%s", node.executor_id, due_check.check.name)

    async def decide_and_save(
        self,
        due_check: DueCheck,
        readings_by_command: dict[Command, Any],
        backend_data: RentedExecutorsResponse,
        family_period_seconds: float,
        finished_at: float,
    ) -> None:
        # a missing reading or a broken rule means no decision: the previous verdict runs out on its own
        decision: Decision | None = None
        if all(command in readings_by_command for command in due_check.commands):
            try:
                decision = due_check.check.decide_verdict(
                    CheckInput(
                        target=due_check.target,
                        readings={type(command): readings_by_command[command] for command in due_check.commands},
                        backend_data=backend_data,
                        memory=due_check.memory,
                        checked_at=finished_at,
                    )
                )
            except Exception:
                logger.exception("rule failed: target=%s check=%s", due_check.target.target_id, due_check.check.name)
        next_due_after_seconds = family_period_seconds
        if decision is not None and decision.recheck_after_minutes is not None:
            next_due_after_seconds = decision.recheck_after_minutes * 60
        if decision is not None:
            is_verdict_changed = decision.verdict not in (Verdict.UNKNOWN, due_check.previous_verdict)
            if is_verdict_changed or due_check.check.is_every_decision_published:
                is_recorded = await self.decision_publisher.publish_decision(due_check, decision, finished_at)
                if not is_recorded:
                    # saved as no decision: the row keeps the previous verdict, so the next run publishes the change again
                    decision = None
        await self.check_table.save_finished(due_check, decision, finished_at + next_due_after_seconds)
