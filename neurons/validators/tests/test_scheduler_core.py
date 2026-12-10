"""DAH-8032: the scheduler core (src/scheduler/core.py) driven by a fake storage, table, runner and checks."""

import asyncio
import dataclasses
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import pytest
from scheduler.checks.base import Check, CheckInput, Decision, Family, KnownVerdict, StartBlocker, TargetKind, Verdict
from scheduler.commands.base import Command, ValidatorCommand
from scheduler.core import DUE_SOON_SECONDS, RETRY_AFTER_NO_DECISION_SECONDS, Scheduler
from scheduler.due_checks import CheckRow, DueCheck, get_check_targets
from scheduler.storage import NodeBackendData, StoredTelemetry
from scheduler.targets import Node, RentedPod
from scheduler_factories import CHECKED_AT, EMPTY_NODE_BACKEND_DATA, TELEMETRY_READING

# short: a failing test that leaves a command held ends after this long instead of hanging
TASK_TIMEOUT_SECONDS = 5.0
PERIOD_SECONDS_BY_FAMILY = {
    Family.READS: 900.0,
    Family.NETWORK: 3600.0,
    Family.POD_WATCH: 60.0,
    Family.HOST_CONFIG: 86400.0,
}
PASS_STARTED_AT = CHECKED_AT
IDLE_NODE = Node(
    executor_id="executor-idle",
    miner_hotkey="miner-hotkey",
    public_address="203.0.113.7",
    is_rented=False,
    rented_pods=(),
)
OTHER_IDLE_NODE = Node(
    executor_id="executor-other",
    miner_hotkey="miner-hotkey",
    public_address="203.0.113.7",
    is_rented=False,
    rented_pods=(),
)
RENTED_POD = RentedPod(
    pod_id="pod-1",
    executor_id="executor-rented",
    node_ip_address="10.0.0.1",
    ssh_port=2222,
    container_name="container_pod-1",
)
RENTED_NODE = Node(
    executor_id="executor-rented",
    miner_hotkey="miner-hotkey",
    public_address="203.0.113.7",
    is_rented=True,
    rented_pods=(RENTED_POD,),
)


@dataclass(frozen=True)
class ReadAlpha(ValidatorCommand):
    pass


@dataclass(frozen=True)
class ReadBeta(ValidatorCommand):
    pass


@dataclass(frozen=True)
class ReadGamma(ValidatorCommand):
    pass


class CheckNamedAlpha(Check):
    name = "alpha"
    family = Family.HOST_CONFIG
    target_kind = TargetKind.IDLE_NODE


class RecordingCheck(Check):
    def __init__(
        self,
        name: str,
        family: Family,
        commands: list[Command],
        decision: Decision = Decision(verdict=Verdict.OK),
        target_kind: TargetKind = TargetKind.IDLE_NODE,
        start_blockers: tuple[StartBlocker, ...] = (),
    ) -> None:
        self.name = name
        self.family = family
        self.target_kind = target_kind
        self.start_blockers = start_blockers
        self.commands = commands
        self.decision = decision
        self.check_inputs: list[CheckInput] = []

    def get_needed_commands(self, target: Any) -> list[Command]:
        return self.commands

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        self.check_inputs.append(check_input)
        return self.decision


class FakeClock:
    def __init__(self) -> None:
        self.now = PASS_STARTED_AT

    def get_now(self) -> float:
        return self.now


@pytest.fixture(autouse=True)
def clock(monkeypatch) -> FakeClock:
    # the core reads the wall clock for the pass start and the end of a task
    fake_clock = FakeClock()
    monkeypatch.setattr("scheduler.core.time.time", fake_clock.get_now)
    return fake_clock


class FakeStorage:
    def __init__(self, nodes: list[Node]) -> None:
        self.nodes = nodes
        # what get_node answers after the node's commands; a test changes or removes a node here
        self.current_node_by_executor_id: dict[str, Node] = {node.executor_id: node for node in nodes}
        # nodes the storage has no telemetry for
        self.silent_executor_ids: tuple[str, ...] = ()
        self.telemetry_asked_executor_ids: list[str] = []

    async def get_nodes(self) -> list[Node]:
        return self.nodes

    async def get_node(self, executor_id: str) -> Node | None:
        return self.current_node_by_executor_id.get(executor_id)

    async def get_new_renter_pod(self, node: Node, pass_started_at: float) -> str | None:
        return None

    async def get_node_backend_data(self, executor_id: str) -> NodeBackendData:
        return EMPTY_NODE_BACKEND_DATA

    async def get_telemetry(self, executor_id: str) -> StoredTelemetry | None:
        self.telemetry_asked_executor_ids.append(executor_id)
        if executor_id in self.silent_executor_ids:
            return None
        return StoredTelemetry(reading=TELEMETRY_READING, read_at=PASS_STARTED_AT)


@dataclass(frozen=True)
class SavedFinish:
    due_check: DueCheck
    decision: Decision | None
    next_due_at: float


@dataclass(frozen=True)
class SavedBlock:
    due_check: DueCheck
    start_blocker: StartBlocker
    blocked_at: float


class FakeCheckTable:
    def __init__(self, rows: dict[tuple[str, str], CheckRow], failing_check_names: tuple[str, ...]) -> None:
        self.rows = dict(rows)
        self.failing_check_names = failing_check_names
        self.saved_finishes: list[SavedFinish] = []
        self.saved_blocks: list[SavedBlock] = []
        # awaited inside load_rows after the rows were read, so a test can let running tasks end while they load
        self.while_rows_load: Callable[[], Awaitable[None]] | None = None

    async def load_rows(self) -> dict[tuple[str, str], CheckRow]:
        rows = dict(self.rows)
        if self.while_rows_load is not None:
            await self.while_rows_load()
        return rows

    async def save_finished(self, due_check: DueCheck, decision: Decision | None, next_due_at: float) -> None:
        if due_check.check.name in self.failing_check_names:
            raise RuntimeError("save failed")
        self.saved_finishes.append(SavedFinish(due_check, decision, next_due_at))
        # of the row only the due time and the block matter to the passes that follow
        self.rows[(due_check.target.target_id, due_check.check.name)] = CheckRow(
            verdict=due_check.previous_verdict, verdict_at=None, memory=due_check.memory, next_due_at=next_due_at
        )

    async def save_blocked(self, due_check: DueCheck, start_blocker: StartBlocker, blocked_at: float) -> None:
        self.saved_blocks.append(SavedBlock(due_check, start_blocker, blocked_at))
        row_key = (due_check.target.target_id, due_check.check.name)
        row = self.rows.get(row_key)
        if row is None:
            row = CheckRow(verdict=None, verdict_at=None, memory=None, next_due_at=blocked_at)
        self.rows[row_key] = dataclasses.replace(row, start_blocker=start_blocker)


class FakeCommandRunner:
    def __init__(self, missing_commands: tuple[Command, ...], held_commands: tuple[Command, ...]) -> None:
        self.missing_commands = missing_commands
        self.held_commands = held_commands
        # a call asking for a held command waits until the test releases it
        self.release_held_calls = asyncio.Event()
        self.held_call_started = asyncio.Event()
        self.asked_commands: list[list[Command]] = []
        self.one_at_a_time_flags: list[bool] = []

    async def do_many(self, node: Node, commands: list[Command], *, one_at_a_time: bool) -> dict[Command, Any]:
        self.asked_commands.append(commands)
        self.one_at_a_time_flags.append(one_at_a_time)
        if any(command in self.held_commands for command in commands):
            self.held_call_started.set()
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
    storage: FakeStorage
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
    storage = FakeStorage(nodes)
    check_table = FakeCheckTable(rows or {}, failing_check_names)
    command_runner = FakeCommandRunner(missing_commands, held_commands)
    decision_publisher = FakeDecisionPublisher()
    scheduler = Scheduler(
        checks=checks,
        storage=storage,
        check_table=check_table,
        command_runner=command_runner,
        decision_publisher=decision_publisher,
        period_seconds_by_family=PERIOD_SECONDS_BY_FAMILY,
        task_timeout_seconds=TASK_TIMEOUT_SECONDS,
    )
    return SchedulerWithFakes(scheduler, storage, check_table, command_runner, decision_publisher)


async def wait_for_started_tasks(scheduler: Scheduler) -> None:
    # a node task that raised is the core's to log, not the test's to re-raise
    await asyncio.gather(*scheduler.task_by_executor_id.values(), return_exceptions=True)


async def let_started_tasks_advance() -> None:
    # long enough for a task that should not exist to reach the command runner
    await asyncio.sleep(0.01)


async def run_one_pass(scheduler: Scheduler) -> None:
    await scheduler.run_pass()
    await wait_for_started_tasks(scheduler)


def build_row(*, next_due_at: float, memory: str | None = None, verdict: Verdict | None = None) -> CheckRow:
    # a row with a verdict was decided at the pass start; a row without one was never decided
    verdict_at = PASS_STARTED_AT if verdict is not None else None
    return CheckRow(verdict=verdict, verdict_at=verdict_at, memory=memory, next_due_at=next_due_at)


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
    rows = {(IDLE_NODE.target_id, "alpha"): build_row(next_due_at=PASS_STARTED_AT + 60)}
    fakes = build_scheduler([check], [IDLE_NODE], rows)

    await run_one_pass(fakes.scheduler)

    assert fakes.command_runner.asked_commands == []
    assert fakes.check_table.saved_finishes == []


@pytest.mark.asyncio
async def test_a_check_due_before_the_middle_of_the_gap_to_the_next_pass_runs_in_this_pass():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])
    rows = {(IDLE_NODE.target_id, "alpha"): build_row(next_due_at=PASS_STARTED_AT + DUE_SOON_SECONDS - 1)}
    fakes = build_scheduler([check], [IDLE_NODE], rows)

    await run_one_pass(fakes.scheduler)

    assert len(check.check_inputs) == 1


@pytest.mark.asyncio
async def test_a_check_due_after_the_middle_of_the_gap_to_the_next_pass_waits_for_the_next_pass():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])
    rows = {(IDLE_NODE.target_id, "alpha"): build_row(next_due_at=PASS_STARTED_AT + DUE_SOON_SECONDS + 1)}
    fakes = build_scheduler([check], [IDLE_NODE], rows)

    await run_one_pass(fakes.scheduler)

    assert check.check_inputs == []


@pytest.mark.asyncio
async def test_the_checks_of_one_family_pass_come_due_at_the_same_time():
    checks = [RecordingCheck("alpha", Family.READS, [ReadAlpha()]), RecordingCheck("beta", Family.READS, [ReadBeta()])]
    fakes = build_scheduler(checks, [IDLE_NODE])

    await run_one_pass(fakes.scheduler)

    first_saved, second_saved = fakes.check_table.saved_finishes
    assert first_saved.next_due_at == second_saved.next_due_at


@pytest.mark.asyncio
async def test_a_node_whose_task_still_runs_is_not_started_again():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])
    fakes = build_scheduler([check], [IDLE_NODE], held_commands=(ReadAlpha(),))
    await fakes.scheduler.run_pass()
    await fakes.command_runner.held_call_started.wait()

    await fakes.scheduler.run_pass()
    await let_started_tasks_advance()

    assert fakes.command_runner.asked_commands == [[ReadAlpha()]]
    assert fakes.storage.telemetry_asked_executor_ids == [IDLE_NODE.executor_id]
    fakes.command_runner.release_held_calls.set()
    await wait_for_started_tasks(fakes.scheduler)


@pytest.mark.asyncio
async def test_a_node_is_started_again_after_its_task_is_over(clock: FakeClock):
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])
    fakes = build_scheduler([check], [IDLE_NODE], held_commands=(ReadAlpha(),))
    await fakes.scheduler.run_pass()
    fakes.command_runner.release_held_calls.set()
    await wait_for_started_tasks(fakes.scheduler)
    clock.now += PERIOD_SECONDS_BY_FAMILY[Family.READS]

    await run_one_pass(fakes.scheduler)

    assert fakes.command_runner.asked_commands == [[ReadAlpha()], [ReadAlpha()]]
    assert fakes.scheduler.task_by_executor_id == {}


@pytest.mark.asyncio
async def test_a_node_whose_task_was_running_before_the_rows_were_read_is_not_started_again_in_that_pass():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])
    fakes = build_scheduler([check], [IDLE_NODE], held_commands=(ReadAlpha(),))
    await fakes.scheduler.run_pass()
    running_task = fakes.scheduler.task_by_executor_id[IDLE_NODE.executor_id]

    async def finish_the_running_task() -> None:
        fakes.command_runner.release_held_calls.set()
        await running_task
        await asyncio.sleep(0)

    fakes.check_table.while_rows_load = finish_the_running_task

    await fakes.scheduler.run_pass()

    assert fakes.command_runner.asked_commands == [[ReadAlpha()]]
    assert fakes.scheduler.task_by_executor_id == {}


@pytest.mark.asyncio
async def test_a_node_busy_with_one_check_starts_no_other_check_until_it_is_done(clock: FakeClock):
    held_check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])
    network_check = RecordingCheck("beta", Family.NETWORK, [ReadBeta()])
    fakes = build_scheduler([held_check, network_check], [IDLE_NODE], held_commands=(ReadAlpha(),))
    await fakes.scheduler.run_pass()
    await fakes.command_runner.held_call_started.wait()
    clock.now += PERIOD_SECONDS_BY_FAMILY[Family.NETWORK]

    await fakes.scheduler.run_pass()
    await let_started_tasks_advance()

    assert fakes.command_runner.asked_commands == [[ReadAlpha(), ReadBeta()]]
    fakes.command_runner.release_held_calls.set()
    await wait_for_started_tasks(fakes.scheduler)


@pytest.mark.asyncio
async def test_every_due_check_of_a_node_goes_to_it_in_one_request():
    reads_check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])
    network_check = RecordingCheck("beta", Family.NETWORK, [ReadBeta()])
    fakes = build_scheduler([reads_check, network_check], [IDLE_NODE, OTHER_IDLE_NODE])

    await run_one_pass(fakes.scheduler)

    assert fakes.command_runner.asked_commands == [[ReadAlpha(), ReadBeta()], [ReadAlpha(), ReadBeta()]]
    assert {(saved.due_check.check.name, saved.due_check.target.target_id) for saved in fakes.check_table.saved_finishes} == {
        ("alpha", "executor-idle"),
        ("beta", "executor-idle"),
        ("alpha", "executor-other"),
        ("beta", "executor-other"),
    }


@pytest.mark.asyncio
async def test_a_request_with_only_reads_checks_lets_the_node_run_its_commands_side_by_side():
    checks = [RecordingCheck("alpha", Family.READS, [ReadAlpha()]), RecordingCheck("beta", Family.READS, [ReadBeta()])]
    fakes = build_scheduler(checks, [IDLE_NODE])

    await run_one_pass(fakes.scheduler)

    assert fakes.command_runner.one_at_a_time_flags == [False]


@pytest.mark.asyncio
async def test_a_request_with_a_check_that_is_not_reads_makes_the_node_run_its_commands_one_at_a_time():
    reads_check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])
    network_check = RecordingCheck("beta", Family.NETWORK, [ReadBeta()])
    fakes = build_scheduler([reads_check, network_check], [IDLE_NODE])

    await run_one_pass(fakes.scheduler)

    assert fakes.command_runner.one_at_a_time_flags == [True]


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

    await run_one_pass(fakes.scheduler)

    next_due_at_by_check_name = {
        saved.due_check.check.name: saved.next_due_at for saved in fakes.check_table.saved_finishes
    }
    assert next_due_at_by_check_name == {"alpha": PASS_STARTED_AT + 120, "beta": PASS_STARTED_AT + 900}


def test_an_idle_node_check_targets_an_idle_node():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])

    targets = get_check_targets(IDLE_NODE, check)

    assert targets == [IDLE_NODE]


def test_an_idle_node_check_skips_a_rented_node():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])

    targets = get_check_targets(RENTED_NODE, check)

    assert targets == []


def test_a_node_check_targets_an_idle_node():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()], target_kind=TargetKind.NODE)

    targets = get_check_targets(IDLE_NODE, check)

    assert targets == [IDLE_NODE]


def test_a_node_check_targets_a_rented_node():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()], target_kind=TargetKind.NODE)

    targets = get_check_targets(RENTED_NODE, check)

    assert targets == [RENTED_NODE]


def test_a_rented_pod_check_targets_every_rented_pod_of_the_node():
    check = RecordingCheck("alpha", Family.POD_WATCH, [ReadAlpha()], target_kind=TargetKind.RENTED_POD)

    targets = get_check_targets(RENTED_NODE, check)

    assert targets == [RENTED_POD]


@pytest.mark.asyncio
async def test_the_rule_gets_readings_by_command_class_and_its_own_memory():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha(), ReadBeta()])
    rows = {(IDLE_NODE.target_id, "alpha"): build_row(next_due_at=PASS_STARTED_AT - 1, memory="remembered")}
    fakes = build_scheduler([check], [IDLE_NODE], rows)

    await run_one_pass(fakes.scheduler)

    assert check.check_inputs == [
        CheckInput(
            target=IDLE_NODE,
            readings={ReadAlpha: "ReadAlpha reading", ReadBeta: "ReadBeta reading"},
            backend_data=EMPTY_NODE_BACKEND_DATA,
            memory="remembered",
            checked_at=PASS_STARTED_AT,
        )
    ]


class RaisingCheck(RecordingCheck):
    def decide_verdict(self, check_input: CheckInput) -> Decision:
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


@pytest.mark.asyncio
async def test_a_changed_verdict_the_backend_did_not_record_is_saved_as_no_decision():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()], decision=Decision(verdict=Verdict.FAILED))
    rows = {(IDLE_NODE.executor_id, "alpha"): build_row(next_due_at=PASS_STARTED_AT - 1, verdict=Verdict.OK)}
    fakes = build_scheduler([check], [IDLE_NODE], rows=rows)
    fakes.decision_publisher.is_backend_recording = False

    await run_one_pass(fakes.scheduler)

    assert fakes.decision_publisher.published_decisions == [Decision(verdict=Verdict.FAILED)]
    assert [saved.decision for saved in fakes.check_table.saved_finishes] == [None]


@pytest.mark.asyncio
async def test_a_verdict_equal_to_the_saved_one_is_not_published():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()], decision=Decision(verdict=Verdict.OK))
    rows = {(IDLE_NODE.executor_id, "alpha"): build_row(next_due_at=PASS_STARTED_AT - 1, verdict=Verdict.OK)}
    fakes = build_scheduler([check], [IDLE_NODE], rows=rows)

    await run_one_pass(fakes.scheduler)

    assert len(fakes.check_table.saved_finishes) == 1
    assert fakes.decision_publisher.published_decisions == []


@pytest.mark.asyncio
async def test_a_verdict_that_differs_from_the_saved_one_is_published():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()], decision=Decision(verdict=Verdict.FAILED))
    rows = {(IDLE_NODE.executor_id, "alpha"): build_row(next_due_at=PASS_STARTED_AT - 1, verdict=Verdict.OK)}
    fakes = build_scheduler([check], [IDLE_NODE], rows=rows)

    await run_one_pass(fakes.scheduler)

    assert fakes.decision_publisher.published_decisions == [Decision(verdict=Verdict.FAILED)]


@pytest.mark.asyncio
async def test_an_unknown_verdict_is_not_published():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()], decision=Decision(verdict=Verdict.UNKNOWN))
    rows = {(IDLE_NODE.executor_id, "alpha"): build_row(next_due_at=PASS_STARTED_AT - 1, verdict=Verdict.OK)}
    fakes = build_scheduler([check], [IDLE_NODE], rows=rows)

    await run_one_pass(fakes.scheduler)

    assert fakes.decision_publisher.published_decisions == []



@pytest.mark.asyncio
async def test_a_due_check_without_start_blockers_starts_on_a_node_that_gave_no_telemetry():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])
    fakes = build_scheduler([check], [IDLE_NODE])
    fakes.storage.silent_executor_ids = (IDLE_NODE.executor_id,)

    await run_one_pass(fakes.scheduler)

    assert len(check.check_inputs) == 1


@pytest.mark.asyncio
async def test_a_check_that_needs_telemetry_is_not_started_on_a_silent_node():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()], start_blockers=(StartBlocker.NO_TELEMETRY,))
    fakes = build_scheduler([check], [IDLE_NODE])
    fakes.storage.silent_executor_ids = (IDLE_NODE.executor_id,)

    await run_one_pass(fakes.scheduler)

    assert fakes.command_runner.asked_commands == []
    assert fakes.check_table.saved_finishes == []


@pytest.mark.asyncio
async def test_a_check_held_back_by_a_start_blocker_is_saved_as_blocked():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()], start_blockers=(StartBlocker.NO_TELEMETRY,))
    fakes = build_scheduler([check], [IDLE_NODE])
    fakes.storage.silent_executor_ids = (IDLE_NODE.executor_id,)

    await run_one_pass(fakes.scheduler)

    assert fakes.check_table.saved_blocks == [
        SavedBlock(DueCheck(check, IDLE_NODE, [ReadAlpha()], None), StartBlocker.NO_TELEMETRY, PASS_STARTED_AT)
    ]


@pytest.mark.asyncio
async def test_a_check_held_back_by_the_same_blocker_in_the_next_pass_is_not_saved_as_blocked_again(clock: FakeClock):
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()], start_blockers=(StartBlocker.NO_TELEMETRY,))
    fakes = build_scheduler([check], [IDLE_NODE])
    fakes.storage.silent_executor_ids = (IDLE_NODE.executor_id,)
    await run_one_pass(fakes.scheduler)
    clock.now += 60

    await run_one_pass(fakes.scheduler)

    assert len(fakes.check_table.saved_blocks) == 1
    assert check.check_inputs == []


@pytest.mark.asyncio
async def test_a_blocked_check_starts_in_the_pass_where_its_blocker_no_longer_holds(clock: FakeClock):
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()], start_blockers=(StartBlocker.NO_TELEMETRY,))
    fakes = build_scheduler([check], [IDLE_NODE])
    fakes.storage.silent_executor_ids = (IDLE_NODE.executor_id,)
    await run_one_pass(fakes.scheduler)
    fakes.storage.silent_executor_ids = ()
    clock.now += 60

    await run_one_pass(fakes.scheduler)

    assert len(check.check_inputs) == 1


@pytest.mark.asyncio
async def test_a_blocked_check_does_not_hold_back_the_other_check_of_its_family():
    blocked_check = RecordingCheck("alpha", Family.READS, [ReadAlpha()], start_blockers=(StartBlocker.NO_TELEMETRY,))
    free_check = RecordingCheck("beta", Family.READS, [ReadBeta()])
    fakes = build_scheduler([blocked_check, free_check], [IDLE_NODE])
    fakes.storage.silent_executor_ids = (IDLE_NODE.executor_id,)

    await run_one_pass(fakes.scheduler)

    assert fakes.command_runner.asked_commands == [[ReadBeta()]]


@pytest.mark.asyncio
async def test_a_check_with_a_60_second_period_is_due_in_the_next_pass_although_its_task_took_time(clock: FakeClock):
    check = RecordingCheck("alpha", Family.POD_WATCH, [ReadAlpha()])
    fakes = build_scheduler([check], [IDLE_NODE], held_commands=(ReadAlpha(),))
    await fakes.scheduler.run_pass()
    await fakes.command_runner.held_call_started.wait()
    clock.now = PASS_STARTED_AT + 45
    fakes.command_runner.release_held_calls.set()
    await wait_for_started_tasks(fakes.scheduler)
    clock.now = PASS_STARTED_AT + 60

    await run_one_pass(fakes.scheduler)

    assert [saved.next_due_at for saved in fakes.check_table.saved_finishes] == [
        PASS_STARTED_AT + 60,
        PASS_STARTED_AT + 120,
    ]


@pytest.mark.asyncio
async def test_a_node_whose_rented_state_changed_during_the_task_gets_no_decision_and_comes_back_soon():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])
    fakes = build_scheduler([check], [IDLE_NODE])
    fakes.storage.current_node_by_executor_id[IDLE_NODE.executor_id] = dataclasses.replace(IDLE_NODE, is_rented=True)

    await run_one_pass(fakes.scheduler)

    assert check.check_inputs == []
    assert fakes.check_table.saved_finishes == [
        SavedFinish(
            DueCheck(check, IDLE_NODE, [ReadAlpha()], None), None, PASS_STARTED_AT + RETRY_AFTER_NO_DECISION_SECONDS
        )
    ]


@pytest.mark.asyncio
async def test_replacing_a_rented_pod_without_ssh_discards_the_checks():
    node = dataclasses.replace(IDLE_NODE, is_rented=True, rental_pod_ids=frozenset({"first"}))
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()], target_kind=TargetKind.NODE)
    fakes = build_scheduler([check], [node])
    fakes.storage.current_node_by_executor_id[node.executor_id] = dataclasses.replace(
        node, rental_pod_ids=frozenset({"second"})
    )

    await run_one_pass(fakes.scheduler)

    assert not check.check_inputs
    assert fakes.check_table.saved_finishes[0].decision is None


@pytest.mark.asyncio
async def test_shadow_discards_readings_if_a_renter_create_finished_between_backend_snapshots(monkeypatch):
    monkeypatch.setattr("core.config.settings.VALIDATION_COMPARISON_ENABLED", True)
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])
    fakes = build_scheduler([check], [IDLE_NODE])
    async def new_renter_pod(node, pass_started_at):
        return "test-pod"
    fakes.storage.get_new_renter_pod = new_renter_pod
    captured = []
    monkeypatch.setattr("scheduler.core.queue_observation", lambda source, payload: captured.append((source, payload)))

    await run_one_pass(fakes.scheduler)

    assert captured[0][1]["checks"][0]["validator_readings"] == {"ReadAlpha": "ReadAlpha reading"}
    assert captured[0][1]["rental_unchanged"] is False
    assert not check.check_inputs
    assert fakes.check_table.saved_finishes[0].decision is None


@pytest.mark.asyncio
@pytest.mark.parametrize("family", [Family.GPU, Family.READS])
async def test_shadow_does_not_start_idle_commands_after_a_renter_create(monkeypatch, family):
    monkeypatch.setattr("core.config.settings.VALIDATION_COMPARISON_ENABLED", True)
    monkeypatch.setattr("core.config.settings.SCHEDULER_GPU_CHECKS_ENABLED", True)
    check = RecordingCheck("active", family, [ReadAlpha()])
    fakes = build_scheduler([check], [IDLE_NODE])
    async def new_renter_pod(node, pass_started_at):
        return "test-pod"
    fakes.storage.get_new_renter_pod = new_renter_pod

    captured = []
    monkeypatch.setattr("scheduler.core.queue_observation", lambda source, payload: captured.append((source, payload)))

    await run_one_pass(fakes.scheduler)

    assert captured[0][0] == "scheduler_no_checks"
    assert captured[0][1]["due_checks"] == ["active"]
    assert not fakes.command_runner.asked_commands
    assert not fakes.check_table.saved_finishes


@pytest.mark.asyncio
async def test_a_node_gone_during_the_task_gets_no_decision_and_comes_back_soon():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])
    fakes = build_scheduler([check], [IDLE_NODE])
    del fakes.storage.current_node_by_executor_id[IDLE_NODE.executor_id]

    await run_one_pass(fakes.scheduler)

    assert check.check_inputs == []
    assert fakes.check_table.saved_finishes == [
        SavedFinish(
            DueCheck(check, IDLE_NODE, [ReadAlpha()], None), None, PASS_STARTED_AT + RETRY_AFTER_NO_DECISION_SECONDS
        )
    ]


@pytest.mark.asyncio
async def test_a_check_of_a_24_hour_family_that_decided_nothing_comes_back_after_the_retry_time():
    check = RecordingCheck("alpha", Family.HOST_CONFIG, [ReadAlpha()])
    fakes = build_scheduler([check], [IDLE_NODE], missing_commands=(ReadAlpha(),))

    await run_one_pass(fakes.scheduler)

    [saved_finish] = fakes.check_table.saved_finishes
    assert saved_finish.decision is None
    assert saved_finish.next_due_at == PASS_STARTED_AT + RETRY_AFTER_NO_DECISION_SECONDS


@pytest.mark.asyncio
async def test_a_decision_of_a_24_hour_family_the_backend_did_not_record_comes_back_after_the_retry_time():
    check = RecordingCheck("alpha", Family.HOST_CONFIG, [ReadAlpha()], decision=Decision(verdict=Verdict.FAILED))
    fakes = build_scheduler([check], [IDLE_NODE])
    fakes.decision_publisher.is_backend_recording = False

    await run_one_pass(fakes.scheduler)

    [saved_finish] = fakes.check_table.saved_finishes
    assert saved_finish.next_due_at == PASS_STARTED_AT + RETRY_AFTER_NO_DECISION_SECONDS


@pytest.mark.asyncio
async def test_a_rule_gets_the_last_verdict_of_the_check_it_names_on_the_same_node():
    reading_check = RecordingCheck("beta", Family.READS, [ReadBeta()], decision=Decision(verdict=Verdict.OK))
    reading_check.needed_checks = (CheckNamedAlpha,)
    rows = {(IDLE_NODE.executor_id, "alpha"): build_row(next_due_at=PASS_STARTED_AT + 3600, verdict=Verdict.FAILED)}
    fakes = build_scheduler([reading_check], [IDLE_NODE], rows=rows)

    await run_one_pass(fakes.scheduler)

    [check_input] = reading_check.check_inputs
    assert check_input.known_verdicts == {CheckNamedAlpha: KnownVerdict(Verdict.FAILED, PASS_STARTED_AT)}


@pytest.mark.asyncio
async def test_a_check_with_its_own_period_comes_back_after_it_and_not_after_the_family_period():
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()], decision=Decision(verdict=Verdict.OK))
    check.period_seconds = 7200
    fakes = build_scheduler([check], [IDLE_NODE])

    await run_one_pass(fakes.scheduler)

    [saved_finish] = fakes.check_table.saved_finishes
    assert saved_finish.next_due_at == PASS_STARTED_AT + 7200


@pytest.mark.asyncio
async def test_a_check_of_a_60_second_family_that_decided_nothing_comes_back_after_its_period():
    check = RecordingCheck("alpha", Family.POD_WATCH, [ReadAlpha()])
    fakes = build_scheduler([check], [IDLE_NODE], missing_commands=(ReadAlpha(),))

    await run_one_pass(fakes.scheduler)

    [saved_finish] = fakes.check_table.saved_finishes
    assert saved_finish.next_due_at == PASS_STARTED_AT + PERIOD_SECONDS_BY_FAMILY[Family.POD_WATCH]


class CheckRaisingOnTheIdleNode(RecordingCheck):
    def get_needed_commands(self, target: Any) -> list[Command]:
        if target == IDLE_NODE:
            raise RuntimeError("commands not known")
        return self.commands


@pytest.mark.asyncio
async def test_a_node_whose_task_raises_does_not_stop_the_other_nodes():
    check = CheckRaisingOnTheIdleNode("alpha", Family.READS, [ReadAlpha()])
    fakes = build_scheduler([check], [IDLE_NODE, OTHER_IDLE_NODE])

    await run_one_pass(fakes.scheduler)

    assert [saved.due_check.target for saved in fakes.check_table.saved_finishes] == [OTHER_IDLE_NODE]
    assert fakes.scheduler.task_by_executor_id == {}


@pytest.mark.asyncio
async def test_shadow_skips_a_registration_with_another_nodes_rental(monkeypatch):
    monkeypatch.setattr("core.config.settings.VALIDATION_COMPARISON_ENABLED", True)
    node = dataclasses.replace(IDLE_NODE, is_rented=True, rental_registration_conflict=True)
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()], target_kind=TargetKind.NODE)
    fakes = build_scheduler([check], [node])
    captured = []
    monkeypatch.setattr("scheduler.core.queue_observation", lambda source, payload: captured.append((source, payload)))

    await run_one_pass(fakes.scheduler)

    assert [source for source, _ in captured] == ["scheduler_registration_conflict"]
    assert not fakes.command_runner.asked_commands
    assert not fakes.check_table.saved_finishes


@pytest.mark.asyncio
async def test_shadow_records_the_prepared_cycle_on_both_sides_of_node_checks(monkeypatch):
    monkeypatch.setattr("core.config.settings.VALIDATION_COMPARISON_ENABLED", True)
    check = RecordingCheck("alpha", Family.READS, [ReadAlpha()])
    fakes = build_scheduler([check], [IDLE_NODE], held_commands=(ReadAlpha(),))
    first = {"job_block": 75, "job_batch_id": "2026-12-10 12:00:00", "started_at": 100.0}
    second = {**first, "started_at": 110.0}
    current = first
    fakes.scheduler.cycle_identity = lambda: current
    captured = []
    monkeypatch.setattr("scheduler.core.queue_observation", lambda source, payload: captured.append((source, payload)))

    await fakes.scheduler.run_pass()
    await fakes.command_runner.held_call_started.wait()
    current = second
    fakes.command_runner.release_held_calls.set()
    await wait_for_started_tasks(fakes.scheduler)

    (source, record), = captured
    assert source == "scheduler"
    assert record["cycle_at_start"] == first
    assert record["cycle_at_finish"] == second
    assert record["checks"][0]["decision"].verdict is Verdict.OK
