"""DAH-8032: the scheduler core (src/scheduler/core.py) driven by fake sources, table, runner and checks."""

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import pytest
from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command, ValidatorCommand
from scheduler.core import (
    BLOCKING_VERDICT_MAX_AGE_PERIODS,
    CheckRow,
    DueCheck,
    RunningFamily,
    Scheduler,
    get_check_targets,
)
from scheduler.targets import Node, RentedPod

from protocol.vc_protocol.compute_requests import RentedExecutorsResponse

TASK_TIMEOUT_SECONDS = 600.0
PERIOD_SECONDS_BY_FAMILY = {Family.READS: 900.0, Family.NETWORK: 3600.0, Family.POD_WATCH: 60.0}
BACKEND_DATA = RentedExecutorsResponse(executors={})
IDLE_NODE = Node(executor_id="executor-idle", miner_hotkey="miner-hotkey", is_rented=False, rented_pods=())
RENTED_POD = RentedPod(pod_id="pod-1", executor_id="executor-rented", node_ip_address="10.0.0.1", ssh_port=2222)
RENTED_NODE = Node(executor_id="executor-rented", miner_hotkey="miner-hotkey", is_rented=True, rented_pods=(RENTED_POD,))


@dataclass(frozen=True)
class ReadAlpha(ValidatorCommand):
    pass


@dataclass(frozen=True)
class ReadBeta(ValidatorCommand):
    pass


@dataclass(frozen=True)
class ReadGamma(ValidatorCommand):
    pass


class RecordingCheck(Check[str]):
    def __init__(
        self,
        name: str,
        family: Family,
        commands: list[Command],
        decision: Decision = Decision(verdict=Verdict.OK),
        target_kind: TargetKind = TargetKind.IDLE_NODE,
    ) -> None:
        self.name = name
        self.family = family
        self.target_kind = target_kind
        self.commands = commands
        self.decision = decision
        self.check_inputs: list[CheckInput[str]] = []

    def get_needed_commands(self, target: Any) -> list[Command]:
        return self.commands

    def decide_verdict(self, check_input: CheckInput[str]) -> Decision[str, Any]:
        self.check_inputs.append(check_input)
        return self.decision


class BlockingStubCheck(RecordingCheck):
    name = "blocking"
    family = Family.READS


class FakeNodeSource:
    def __init__(self, nodes: list[Node]) -> None:
        self.nodes = nodes

    async def get_nodes(self) -> list[Node]:
        return self.nodes


class FakeBackendDataSource:
    async def get_backend_data(self) -> RentedExecutorsResponse:
        return BACKEND_DATA


@dataclass(frozen=True)
class SavedFinish:
    due_check: DueCheck
    decision: Decision | None
    next_due_at: float


class FakeCheckTable:
    def __init__(self, rows: dict[tuple[str, str], CheckRow], failing_check_names: tuple[str, ...]) -> None:
        self.rows = rows
        self.failing_check_names = failing_check_names
        self.saved_finishes: list[SavedFinish] = []
        # awaited inside load_rows, so a test can let running tasks end while the rows load
        self.while_rows_load: Callable[[], Awaitable[None]] | None = None

    async def load_rows(self) -> dict[tuple[str, str], CheckRow]:
        if self.while_rows_load is not None:
            await self.while_rows_load()
        return self.rows

    async def save_finished(self, due_check: DueCheck, decision: Decision | None, next_due_at: float) -> None:
        if due_check.check.name in self.failing_check_names:
            raise RuntimeError("save failed")
        self.saved_finishes.append(SavedFinish(due_check, decision, next_due_at))


class FakeCommandRunner:
    def __init__(self, missing_commands: tuple[Command, ...], held_commands: tuple[Command, ...]) -> None:
        self.missing_commands = missing_commands
        self.held_commands = held_commands
        # a call asking for a held command waits until the test releases it
        self.release_held_calls = asyncio.Event()
        self.asked_commands: list[list[Command]] = []

    async def do_many(self, node: Node, commands: list[Command], *, one_at_a_time: bool) -> dict[Command, Any]:
        self.asked_commands.append(commands)
        if any(command in self.held_commands for command in commands):
            await self.release_held_calls.wait()
        return {
            command: f"{type(command).__name__} reading"
            for command in commands
            if command not in self.missing_commands
        }


class FakeDecisionPublisher:
    def __init__(self) -> None:
        self.published_decisions: list[Decision] = []
        self.is_backend_recording = True

    async def publish_decision(self, due_check: DueCheck, decision: Decision, decided_at: float) -> bool:
        self.published_decisions.append(decision)
        return self.is_backend_recording


@dataclass
class SchedulerWithFakes:
    scheduler: Scheduler
    check_table: FakeCheckTable
    command_runner: FakeCommandRunner
    decision_publisher: FakeDecisionPublisher


def build_scheduler(
    checks: list[Check],
    nodes: list[Node],
    rows: dict[tuple[str, str], CheckRow] | None = None,
    missing_commands: tuple[Command, ...] = (),
    held_commands: tuple[Command, ...] = (),
    failing_check_names: tuple[str, ...] = (),
) -> SchedulerWithFakes:
    check_table = FakeCheckTable(rows or {}, failing_check_names)
    command_runner = FakeCommandRunner(missing_commands, held_commands)
    decision_publisher = FakeDecisionPublisher()
    scheduler = Scheduler(
        checks=checks,
        node_source=FakeNodeSource(nodes),
        backend_data_source=FakeBackendDataSource(),
        check_table=check_table,
        command_runner=command_runner,
        decision_publisher=decision_publisher,
        period_seconds_by_family=PERIOD_SECONDS_BY_FAMILY,
        task_timeout_seconds=TASK_TIMEOUT_SECONDS,
    )
    return SchedulerWithFakes(scheduler, check_table, command_runner, decision_publisher)


async def wait_for_started_tasks(scheduler: Scheduler) -> None:
    await asyncio.gather(*scheduler.task_by_running_family.values())


async def run_one_pass(scheduler: Scheduler) -> None:
    await scheduler.start_due_checks()
    await wait_for_started_tasks(scheduler)


def build_row(
    *,
    next_due_at: float,
    memory: str | None = None,
    verdict: Verdict | None = None,
    checked_seconds_ago: float = 0,
) -> CheckRow:
    # a row with a verdict was decided `checked_seconds_ago`; a row without one was never decided
    checked_at = time.time() - checked_seconds_ago if verdict is not None else None
    return CheckRow(verdict=verdict, checked_at=checked_at, memory=memory, next_due_at=next_due_at)


@pytest.mark.asyncio
async def test_a_check_with_no_row_is_due_at_once():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])
    fakes = build_scheduler([check], [IDLE_NODE])

    await run_one_pass(fakes.scheduler)

    assert [saved.due_check for saved in fakes.check_table.saved_finishes] == [
        DueCheck(check, IDLE_NODE, [ReadAlpha()], None)
    ]
    assert len(check.check_inputs) == 1


@pytest.mark.asyncio
async def test_a_row_due_in_the_future_is_not_started():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])
    rows = {(IDLE_NODE.target_id, "alpha"): build_row(next_due_at=time.time() + 60)}
    fakes = build_scheduler([check], [IDLE_NODE], rows)

    await run_one_pass(fakes.scheduler)

    assert fakes.command_runner.asked_commands == []
    assert fakes.check_table.saved_finishes == []


@pytest.mark.asyncio
async def test_a_check_due_soon_runs_together_with_its_due_family():
    due_check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])
    check_due_soon = RecordingCheck("beta", Family.READS, [ReadBeta()])
    rows = {(IDLE_NODE.target_id, "beta"): build_row(next_due_at=time.time() + 400)}
    fakes = build_scheduler([due_check, check_due_soon], [IDLE_NODE], rows)

    await run_one_pass(fakes.scheduler)

    assert fakes.command_runner.asked_commands == [[ReadAlpha(), ReadBeta()]]
    assert [saved.due_check.check.name for saved in fakes.check_table.saved_finishes] == ["alpha", "beta"]


@pytest.mark.asyncio
async def test_a_check_due_later_than_half_a_period_does_not_run_with_its_due_family():
    due_check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])
    check_due_late = RecordingCheck("beta", Family.READS, [ReadBeta()])
    rows = {(IDLE_NODE.target_id, "beta"): build_row(next_due_at=time.time() + 500)}
    fakes = build_scheduler([due_check, check_due_late], [IDLE_NODE], rows)

    await run_one_pass(fakes.scheduler)

    assert [saved.due_check.check.name for saved in fakes.check_table.saved_finishes] == ["alpha"]


@pytest.mark.asyncio
async def test_the_checks_of_one_family_pass_come_due_at_the_same_time():
    checks = [RecordingCheck("alpha", Family.READS, [ReadAlpha()]), RecordingCheck("beta", Family.READS, [ReadBeta()])]
    fakes = build_scheduler(checks, [IDLE_NODE])

    await run_one_pass(fakes.scheduler)

    first_saved, second_saved = fakes.check_table.saved_finishes
    assert first_saved.next_due_at == second_saved.next_due_at


@pytest.mark.asyncio
async def test_a_family_whose_task_still_runs_is_not_started_again():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])
    fakes = build_scheduler([check], [IDLE_NODE], held_commands=(ReadAlpha(),))
    await fakes.scheduler.start_due_checks()
    await asyncio.sleep(0)

    await fakes.scheduler.start_due_checks()
    await asyncio.sleep(0)

    assert fakes.command_runner.asked_commands == [[ReadAlpha()]]
    fakes.command_runner.release_held_calls.set()
    await wait_for_started_tasks(fakes.scheduler)


@pytest.mark.asyncio
async def test_a_family_is_started_again_after_its_task_is_over():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])
    fakes = build_scheduler([check], [IDLE_NODE], held_commands=(ReadAlpha(),))
    await fakes.scheduler.start_due_checks()
    fakes.command_runner.release_held_calls.set()
    await wait_for_started_tasks(fakes.scheduler)

    await run_one_pass(fakes.scheduler)

    assert fakes.command_runner.asked_commands == [[ReadAlpha()], [ReadAlpha()]]
    assert fakes.scheduler.task_by_running_family == {}


@pytest.mark.asyncio
async def test_a_task_that_ends_while_the_rows_load_is_not_started_again_in_the_same_pass():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])
    fakes = build_scheduler([check], [IDLE_NODE], held_commands=(ReadAlpha(),))
    await fakes.scheduler.start_due_checks()
    running_task = fakes.scheduler.task_by_running_family[RunningFamily(IDLE_NODE.executor_id, Family.READS)]

    async def finish_the_running_task() -> None:
        fakes.command_runner.release_held_calls.set()
        await running_task
        await asyncio.sleep(0)

    fakes.check_table.while_rows_load = finish_the_running_task

    await fakes.scheduler.start_due_checks()

    assert fakes.command_runner.asked_commands == [[ReadAlpha()]]
    assert fakes.scheduler.task_by_running_family == {}


@pytest.mark.asyncio
async def test_a_running_family_does_not_hold_back_another_family_of_the_node():
    held_check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])
    network_check = RecordingCheck("beta", Family.NETWORK, [ReadBeta()])
    fakes = build_scheduler([held_check, network_check], [IDLE_NODE], held_commands=(ReadAlpha(),))
    await fakes.scheduler.start_due_checks()
    await fakes.scheduler.task_by_running_family[RunningFamily(IDLE_NODE.executor_id, Family.NETWORK)]
    await asyncio.sleep(0)

    await fakes.scheduler.start_due_checks()
    await fakes.scheduler.task_by_running_family[RunningFamily(IDLE_NODE.executor_id, Family.NETWORK)]

    assert fakes.command_runner.asked_commands.count([ReadAlpha()]) == 1
    assert fakes.command_runner.asked_commands.count([ReadBeta()]) == 2
    fakes.command_runner.release_held_calls.set()
    await wait_for_started_tasks(fakes.scheduler)


@pytest.mark.asyncio
async def test_every_due_family_of_every_node_gets_its_own_task():
    reads_check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])
    network_check = RecordingCheck("beta", Family.NETWORK, [ReadBeta()])
    other_idle_node = Node(executor_id="executor-other", miner_hotkey="miner-hotkey", is_rented=False, rented_pods=())
    fakes = build_scheduler([reads_check, network_check], [IDLE_NODE, other_idle_node])

    await run_one_pass(fakes.scheduler)

    assert len(fakes.command_runner.asked_commands) == 4
    assert {(saved.due_check.check.name, saved.due_check.target.target_id) for saved in fakes.check_table.saved_finishes} == {
        ("alpha", "executor-idle"),
        ("beta", "executor-idle"),
        ("alpha", "executor-other"),
        ("beta", "executor-other"),
    }


@pytest.mark.asyncio
async def test_commands_shared_by_two_checks_run_once_in_the_asked_order():
    first_check = RecordingCheck("alpha", Family.READS, [ReadAlpha(), ReadBeta()])
    second_check = RecordingCheck("beta", Family.READS, [ReadBeta(), ReadGamma()])
    fakes = build_scheduler([first_check, second_check], [IDLE_NODE])

    await run_one_pass(fakes.scheduler)

    assert fakes.command_runner.asked_commands == [[ReadAlpha(), ReadBeta(), ReadGamma()]]


@pytest.mark.asyncio
async def test_a_missing_reading_saves_no_decision_while_the_other_check_of_the_family_decides():
    deciding_check = RecordingCheck("alpha", Family.READS, [ReadAlpha()], decision=Decision(verdict=Verdict.FAILED))
    starved_check = RecordingCheck("beta", Family.READS, [ReadBeta()])
    fakes = build_scheduler([deciding_check, starved_check], [IDLE_NODE], missing_commands=(ReadBeta(),))

    await run_one_pass(fakes.scheduler)

    decision_by_check_name = {
        saved.due_check.check.name: saved.decision for saved in fakes.check_table.saved_finishes
    }
    assert decision_by_check_name == {"alpha": Decision(verdict=Verdict.FAILED), "beta": None}
    assert starved_check.check_inputs == []


@pytest.mark.asyncio
async def test_a_failed_save_of_one_check_does_not_stop_the_next_check_of_the_family():
    failing_check = RecordingCheck("alpha", Family.READS, [ReadAlpha()], decision=Decision(verdict=Verdict.FAILED))
    next_check = RecordingCheck("beta", Family.READS, [ReadBeta()])
    fakes = build_scheduler([failing_check, next_check], [IDLE_NODE], failing_check_names=("alpha",))

    await run_one_pass(fakes.scheduler)

    assert [saved.due_check.check.name for saved in fakes.check_table.saved_finishes] == ["beta"]
    # published before the save: a decision whose save failed is published again by the next run, never lost
    assert fakes.decision_publisher.published_decisions == [Decision(verdict=Verdict.FAILED), Decision(verdict=Verdict.OK)]


@pytest.mark.asyncio
async def test_recheck_after_minutes_overrides_the_family_period():
    soon_check = RecordingCheck(
        "alpha", Family.READS, [ReadAlpha()], decision=Decision(verdict=Verdict.FAILED, recheck_after_minutes=2)
    )
    periodic_check = RecordingCheck("beta", Family.READS, [ReadBeta()])
    fakes = build_scheduler([soon_check, periodic_check], [IDLE_NODE])
    before = time.time()

    await run_one_pass(fakes.scheduler)

    after = time.time()
    next_due_at_by_check_name = {
        saved.due_check.check.name: saved.next_due_at for saved in fakes.check_table.saved_finishes
    }
    assert before + 120 <= next_due_at_by_check_name["alpha"] <= after + 120
    assert before + 900 <= next_due_at_by_check_name["beta"] <= after + 900


def test_an_idle_node_check_targets_an_idle_node():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])

    targets = get_check_targets(IDLE_NODE, check)

    assert targets == [IDLE_NODE]


def test_an_idle_node_check_skips_a_rented_node():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])

    targets = get_check_targets(RENTED_NODE, check)

    assert targets == []


def test_a_node_check_targets_an_idle_node():
    check = RecordingCheck("alpha", Family.TELEMETRY, [ReadAlpha()], target_kind=TargetKind.NODE)

    targets = get_check_targets(IDLE_NODE, check)

    assert targets == [IDLE_NODE]


def test_a_node_check_targets_a_rented_node():
    check = RecordingCheck("alpha", Family.TELEMETRY, [ReadAlpha()], target_kind=TargetKind.NODE)

    targets = get_check_targets(RENTED_NODE, check)

    assert targets == [RENTED_NODE]


def test_a_rented_pod_check_targets_every_rented_pod_of_the_node():
    check = RecordingCheck("alpha", Family.POD_WATCH, [ReadAlpha()], target_kind=TargetKind.RENTED_POD)

    targets = get_check_targets(RENTED_NODE, check)

    assert targets == [RENTED_POD]


@pytest.mark.asyncio
async def test_the_rule_gets_readings_by_command_class_and_its_own_memory():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha(), ReadBeta()])
    rows = {(IDLE_NODE.target_id, "alpha"): build_row(next_due_at=time.time() - 1, memory="remembered")}
    fakes = build_scheduler([check], [IDLE_NODE], rows)
    before = time.time()

    await run_one_pass(fakes.scheduler)

    after = time.time()
    [check_input] = check.check_inputs
    assert before <= check_input.checked_at <= after
    assert check_input == CheckInput(
        target=IDLE_NODE,
        readings={ReadAlpha: "ReadAlpha reading", ReadBeta: "ReadBeta reading"},
        backend_data=BACKEND_DATA,
        memory="remembered",
        checked_at=check_input.checked_at,
    )


class RaisingCheck(RecordingCheck):
    def decide_verdict(self, check_input: CheckInput[str]) -> Decision[str, Any]:
        raise RuntimeError("rule failed")


@pytest.mark.asyncio
async def test_a_raising_rule_saves_no_decision_while_the_other_check_of_the_family_decides():
    raising_check = RaisingCheck("alpha", Family.READS, [ReadAlpha()])
    deciding_check = RecordingCheck("beta", Family.READS, [ReadBeta()], decision=Decision(verdict=Verdict.FAILED))
    fakes = build_scheduler([raising_check, deciding_check], [IDLE_NODE])

    await run_one_pass(fakes.scheduler)

    decision_by_check_name = {
        saved.due_check.check.name: saved.decision for saved in fakes.check_table.saved_finishes
    }
    assert decision_by_check_name == {"alpha": None, "beta": Decision(verdict=Verdict.FAILED)}


@pytest.mark.asyncio
async def test_a_decided_check_is_published_once_and_a_check_without_its_reading_is_not():
    deciding_check = RecordingCheck("alpha", Family.READS, [ReadAlpha()], decision=Decision(verdict=Verdict.FAILED))
    starved_check = RecordingCheck("beta", Family.READS, [ReadBeta()])
    fakes = build_scheduler([deciding_check, starved_check], [IDLE_NODE], missing_commands=(ReadBeta(),))

    await run_one_pass(fakes.scheduler)

    assert fakes.decision_publisher.published_decisions == [Decision(verdict=Verdict.FAILED)]


@pytest.mark.asyncio
async def test_a_raising_rule_is_not_published():
    raising_check = RaisingCheck("alpha", Family.READS, [ReadAlpha()])
    fakes = build_scheduler([raising_check], [IDLE_NODE])

    await run_one_pass(fakes.scheduler)

    assert fakes.decision_publisher.published_decisions == []



def build_check_blocked_by_the_stub() -> RecordingCheck:
    blocked_check = RecordingCheck("alpha", Family.NETWORK, [ReadAlpha()])
    blocked_check.blocked_by = (BlockingStubCheck,)
    return blocked_check


@pytest.mark.asyncio
async def test_a_check_is_not_started_while_a_check_it_is_blocked_by_stands_failed_on_the_node():
    blocked_check = build_check_blocked_by_the_stub()
    rows = {(IDLE_NODE.executor_id, "blocking"): build_row(next_due_at=time.time() + 60, verdict=Verdict.FAILED)}
    fakes = build_scheduler([blocked_check], [IDLE_NODE], rows=rows)

    await run_one_pass(fakes.scheduler)

    assert blocked_check.check_inputs == []
    assert fakes.check_table.saved_finishes == []


@pytest.mark.asyncio
async def test_a_check_is_started_when_the_check_it_is_blocked_by_stands_ok_on_the_node():
    blocked_check = build_check_blocked_by_the_stub()
    rows = {(IDLE_NODE.executor_id, "blocking"): build_row(next_due_at=time.time() + 60, verdict=Verdict.OK)}
    fakes = build_scheduler([blocked_check], [IDLE_NODE], rows=rows)

    await run_one_pass(fakes.scheduler)

    assert len(blocked_check.check_inputs) == 1


@pytest.mark.asyncio
async def test_a_check_is_started_when_the_check_it_is_blocked_by_has_no_row_yet():
    blocked_check = build_check_blocked_by_the_stub()
    fakes = build_scheduler([blocked_check], [IDLE_NODE])

    await run_one_pass(fakes.scheduler)

    assert len(blocked_check.check_inputs) == 1


@pytest.mark.asyncio
async def test_a_failed_blocking_check_of_another_node_does_not_block():
    blocked_check = build_check_blocked_by_the_stub()
    rows = {("executor-other", "blocking"): build_row(next_due_at=time.time() + 60, verdict=Verdict.FAILED)}
    fakes = build_scheduler([blocked_check], [IDLE_NODE], rows=rows)

    await run_one_pass(fakes.scheduler)

    assert len(blocked_check.check_inputs) == 1


@pytest.mark.asyncio
async def test_a_rented_pod_check_is_blocked_by_a_failed_check_of_its_node():
    blocked_check = RecordingCheck("alpha", Family.POD_WATCH, [ReadAlpha()], target_kind=TargetKind.RENTED_POD)
    blocked_check.blocked_by = (BlockingStubCheck,)
    rows = {(RENTED_NODE.executor_id, "blocking"): build_row(next_due_at=time.time() + 60, verdict=Verdict.FAILED)}
    fakes = build_scheduler([blocked_check], [RENTED_NODE], rows=rows)

    await run_one_pass(fakes.scheduler)

    assert blocked_check.check_inputs == []


@pytest.mark.asyncio
async def test_a_failed_verdict_nobody_decided_again_for_long_no_longer_blocks():
    blocked_check = build_check_blocked_by_the_stub()
    older_than_the_blocking_age = BLOCKING_VERDICT_MAX_AGE_PERIODS * PERIOD_SECONDS_BY_FAMILY[BlockingStubCheck.family] + 1
    rows = {
        (IDLE_NODE.executor_id, "blocking"): build_row(
            next_due_at=time.time() + 60, verdict=Verdict.FAILED, checked_seconds_ago=older_than_the_blocking_age
        )
    }
    fakes = build_scheduler([blocked_check], [IDLE_NODE], rows=rows)

    await run_one_pass(fakes.scheduler)

    assert len(blocked_check.check_inputs) == 1


@pytest.mark.asyncio
async def test_a_changed_verdict_the_backend_did_not_record_is_saved_as_no_decision():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()], decision=Decision(verdict=Verdict.FAILED))
    rows = {(IDLE_NODE.executor_id, "alpha"): build_row(next_due_at=time.time() - 1, verdict=Verdict.OK)}
    fakes = build_scheduler([check], [IDLE_NODE], rows=rows)
    fakes.decision_publisher.is_backend_recording = False

    await run_one_pass(fakes.scheduler)

    assert fakes.decision_publisher.published_decisions == [Decision(verdict=Verdict.FAILED)]
    assert [saved.decision for saved in fakes.check_table.saved_finishes] == [None]


@pytest.mark.asyncio
async def test_a_verdict_equal_to_the_saved_one_is_not_published():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()], decision=Decision(verdict=Verdict.OK))
    rows = {(IDLE_NODE.executor_id, "alpha"): build_row(next_due_at=time.time() - 1, verdict=Verdict.OK)}
    fakes = build_scheduler([check], [IDLE_NODE], rows=rows)

    await run_one_pass(fakes.scheduler)

    assert len(fakes.check_table.saved_finishes) == 1
    assert fakes.decision_publisher.published_decisions == []


@pytest.mark.asyncio
async def test_a_verdict_that_differs_from_the_saved_one_is_published():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()], decision=Decision(verdict=Verdict.FAILED))
    rows = {(IDLE_NODE.executor_id, "alpha"): build_row(next_due_at=time.time() - 1, verdict=Verdict.OK)}
    fakes = build_scheduler([check], [IDLE_NODE], rows=rows)

    await run_one_pass(fakes.scheduler)

    assert fakes.decision_publisher.published_decisions == [Decision(verdict=Verdict.FAILED)]


@pytest.mark.asyncio
async def test_an_unknown_verdict_is_not_published():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()], decision=Decision(verdict=Verdict.UNKNOWN))
    rows = {(IDLE_NODE.executor_id, "alpha"): build_row(next_due_at=time.time() - 1, verdict=Verdict.OK)}
    fakes = build_scheduler([check], [IDLE_NODE], rows=rows)

    await run_one_pass(fakes.scheduler)

    assert fakes.decision_publisher.published_decisions == []


@pytest.mark.asyncio
async def test_a_check_that_publishes_every_decision_publishes_an_unchanged_verdict():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()], decision=Decision(verdict=Verdict.OK))
    check.is_every_decision_published = True
    rows = {(IDLE_NODE.executor_id, "alpha"): build_row(next_due_at=time.time() - 1, verdict=Verdict.OK)}
    fakes = build_scheduler([check], [IDLE_NODE], rows=rows)

    await run_one_pass(fakes.scheduler)

    assert fakes.decision_publisher.published_decisions == [Decision(verdict=Verdict.OK)]
