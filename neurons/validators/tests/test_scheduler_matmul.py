"""DAH-8032: the matmul challenge command (src/scheduler/commands/matmul.py) over a fake native library."""

import json
from unittest.mock import MagicMock

import pytest
import services.matrix_validation_service as matrix_validation_service
from pydantic import TypeAdapter
from scheduler.command_runner import CommandRunner
from scheduler.commands.base import NodeCommand
from scheduler.commands.machine_specs import ReadMachineSpecs
from core.config import settings
from scheduler.commands.matmul import (
    CIPHER_TEXT_OF_NO_PRIMARY_CHALLENGE,
    CardGpuWorkAnswer,
    CardGpuWorkProof,
    EveryCardGpuWorkProof,
    EveryCardGpuWorkRun,
    GpuWorkAnswer,
    GpuWorkProof,
    MatmulCardChallenge,
    OpenEveryCardGpuWorkChallenge,
    OpenGpuWorkChallenge,
    ProveGpuWork,
    ProveGpuWorkOnEveryCard,
    RunMatmul,
)
from scheduler.commands.step_result import StepResultReading, StepStatus
from scheduler.liumd_node_command_client import get_command_input
from scheduler.targets import Node
from scheduler_factories import NODE
from test_scheduler_machine_specs import H100_UUIDS, build_machine_specs_reading, build_raw_machine_specs

SEALED_METRICS = {"tflops": 42.0}


class FakeMatmulLibrary:
    """Stands in for libdmcompverify: the cipher is fixed, the unseal gives back what the test sealed."""

    _has_sealed = True

    def __init__(self, cipher_text: str = "deadbeef") -> None:
        self.cipher_text = cipher_text
        self.challenge_uuids: list[str] = []
        self.freed_pointers: list[str] = []

    def DMCompVerify_new(self, dim_n: int, dim_k: int) -> str:
        return "generator-pointer"

    def setDimension(self, pointer: str, dim_n: int, dim_k: int) -> None:
        pass

    def generateChallenge(self, pointer: str, seed: int, machine_info: str, challenge_uuid: str) -> None:
        self.challenge_uuids.append(challenge_uuid)

    def getCipherText(self, pointer: str) -> str:
        return self.cipher_text

    def unsealResult(self, pointer: str, sealed_hex: str) -> str:
        return bytes.fromhex(sealed_hex).decode()

    def free(self, pointer: str) -> None:
        self.freed_pointers.append(pointer)


def build_validation_service(monkeypatch, library: FakeMatmulLibrary):
    monkeypatch.setattr(matrix_validation_service, "DMCompVerifyWrapper", lambda *_args: library)
    return matrix_validation_service.ValidationService()


def build_step_answer(proven_uuid: str, **changed_fields) -> StepResultReading:
    # what the node's matmul worker prints: the sealed blob is the part the validator trusts
    sealed_hex = json.dumps({"uuid": proven_uuid, "metrics": SEALED_METRICS}).encode().hex()
    stdout = "RESULT_JSON: " + json.dumps({"uuid": proven_uuid, "metrics": {"tflops": 1.0}, "sealed": sealed_hex})
    return StepResultReading(**{"status": StepStatus.OK, "ms": 5000, "exit_status": 0, "stdout": stdout, **changed_fields})


def open_challenge_on_the_fake_library(monkeypatch, library: FakeMatmulLibrary) -> OpenGpuWorkChallenge:
    command = ProveGpuWork(
        executor_id=NODE.executor_id,
        miner_hotkey=NODE.miner_hotkey,
        validation_service=build_validation_service(monkeypatch, library),
    )
    return command.open_challenge({ReadMachineSpecs(): build_machine_specs_reading(build_raw_machine_specs())})


def build_raw_machine_specs_of_one_card() -> dict:
    raw_machine_specs = build_raw_machine_specs()
    raw_machine_specs["data_gpu"]["gpu_count"] = 1
    raw_machine_specs["data_gpu"]["gpu_details"] = raw_machine_specs["data_gpu"]["gpu_details"][:1]
    return raw_machine_specs


def build_card_run(card_index: int, proven_uuid: str, **changed_fields) -> dict:
    # one entry of the step's `per_card`, as liumd reports a card's run
    step_answer = build_step_answer(proven_uuid)
    return {"card_index": card_index, "status": "ok", "exit_status": 0, "stdout": step_answer.stdout, **changed_fields}


def build_cards_step_answer(card_runs: list[dict], **changed_fields) -> StepResultReading:
    return StepResultReading(**{"status": StepStatus.OK, "ms": 5000, "data": {"per_card": card_runs}, **changed_fields})


def open_every_card_challenge_on_the_fake_library(
    monkeypatch, library: FakeMatmulLibrary, raw_machine_specs: dict | None = None
) -> OpenEveryCardGpuWorkChallenge:
    command = ProveGpuWorkOnEveryCard(
        executor_id=NODE.executor_id,
        miner_hotkey=NODE.miner_hotkey,
        validation_service=build_validation_service(monkeypatch, library),
    )
    machine_specs = build_machine_specs_reading(raw_machine_specs or build_raw_machine_specs())
    return command.open_challenge({ReadMachineSpecs(): machine_specs})


class AnsweringNodeCommandClient:
    def __init__(self, library: FakeMatmulLibrary, raw_machine_specs: dict | None = None) -> None:
        self.library = library
        self.raw_machine_specs = raw_machine_specs or build_raw_machine_specs()
        self.asked_commands: list[list[NodeCommand]] = []

    async def do_many(self, node: Node, commands: list[NodeCommand], *, one_at_a_time: bool) -> dict[NodeCommand, object]:
        self.asked_commands.append(commands)
        if commands == [ReadMachineSpecs()]:
            return {commands[0]: build_machine_specs_reading(self.raw_machine_specs)}
        if commands[0].devices:
            card_challenge_uuids = self.library.challenge_uuids[-len(commands[0].devices) :]
            card_runs = [build_card_run(card_index, uuid) for card_index, uuid in enumerate(card_challenge_uuids)]
            return {commands[0]: build_cards_step_answer(card_runs)}
        return {commands[0]: build_step_answer(self.library.challenge_uuids[-1])}


def test_the_request_to_the_node_carries_the_matmul_step_fields_as_integers_and_text():
    # Arrange
    run_matmul = RunMatmul(dim_n=1950, dim_k=2_100_000, seed=7, cipher_text="deadbeef")

    # Act
    command_input = get_command_input(run_matmul)

    # Assert
    assert run_matmul.name == "run_matmul/1"
    assert command_input == {
        "dim_n": 1950,
        "dim_k": 2_100_000,
        "seed": 7,
        "cipher_text": "deadbeef",
        "devices": None,
        "primary": True,
    }


def test_the_request_for_the_cards_carries_each_cards_challenge_and_asks_for_no_primary_run():
    # Arrange
    card_challenge = MatmulCardChallenge(
        index=1, uuid=H100_UUIDS[1], dim_n=1950, dim_k=2_100_000, seed=7, cipher_text="c0ffee"
    )
    run_matmul = RunMatmul(dim_n=0, dim_k=0, seed=0, cipher_text="unused", devices=(card_challenge,), primary=False)

    # Act
    command_input = get_command_input(run_matmul)

    # Assert
    assert json.loads(json.dumps(command_input)) == {
        "dim_n": 0,
        "dim_k": 0,
        "seed": 0,
        "cipher_text": "unused",
        "devices": [
            {"index": 1, "uuid": H100_UUIDS[1], "dim_n": 1950, "dim_k": 2_100_000, "seed": 7, "cipher_text": "c0ffee"}
        ],
        "primary": False,
    }


def test_a_step_result_the_node_sends_is_read_with_its_absent_fields_empty():
    # Arrange
    node_document = {"status": "timeout", "ms": 120000, "error": "matmul timed out"}

    # Act
    reading = TypeAdapter(RunMatmul.reading_type).validate_python(node_document)

    # Assert
    assert reading == StepResultReading(status=StepStatus.TIMEOUT, ms=120000, error="matmul timed out")


def test_two_commands_for_one_node_are_equal_whatever_service_they_hold():
    # Arrange / Act
    first_command = ProveGpuWork(executor_id="executor-1", miner_hotkey="miner-hotkey", validation_service=MagicMock())
    second_command = ProveGpuWork(executor_id="executor-1", miner_hotkey="miner-hotkey", validation_service=MagicMock())

    # Assert
    assert first_command == second_command
    assert first_command.get_needed_node_commands() == [ReadMachineSpecs()]


def test_the_opened_challenge_asks_the_node_for_the_prepared_matmul(monkeypatch):
    # Arrange
    library = FakeMatmulLibrary(cipher_text="c0ffee")

    # Act
    open_challenge = open_challenge_on_the_fake_library(monkeypatch, library)

    # Assert
    params = open_challenge.matmul_challenge.params
    assert open_challenge.node_command == RunMatmul(
        dim_n=params.dim_n, dim_k=params.dim_k, seed=params.seed, cipher_text="c0ffee"
    )


def test_a_challenge_without_a_cipher_text_is_not_opened_and_its_generator_is_freed(monkeypatch):
    # Arrange
    library = FakeMatmulLibrary(cipher_text="")

    # Act / Assert
    with pytest.raises(RuntimeError):
        open_challenge_on_the_fake_library(monkeypatch, library)
    assert library.freed_pointers == ["generator-pointer"]


def test_the_sealed_answer_of_the_challenge_is_judged_correct(monkeypatch):
    # Arrange
    library = FakeMatmulLibrary()
    open_challenge = open_challenge_on_the_fake_library(monkeypatch, library)

    # Act
    gpu_work_proof = open_challenge.judge_answer(build_step_answer(library.challenge_uuids[-1]), 6.5)

    # Assert
    assert gpu_work_proof == GpuWorkProof(
        step_status=StepStatus.OK,
        answer=GpuWorkAnswer.CORRECT,
        is_timed_out=False,
        seconds_waited=6.5,
        is_sealed=True,
        metrics=SEALED_METRICS,
    )


def test_a_sealed_answer_to_another_challenge_is_judged_rejected(monkeypatch):
    # Arrange
    library = FakeMatmulLibrary()
    open_challenge = open_challenge_on_the_fake_library(monkeypatch, library)

    # Act
    gpu_work_proof = open_challenge.judge_answer(build_step_answer("another-challenge"), 6.5)

    # Assert
    assert gpu_work_proof.answer is GpuWorkAnswer.REJECTED
    assert gpu_work_proof.error_message.startswith("UUID mismatch")


def test_an_answer_without_a_uuid_is_classed_by_what_the_card_printed(monkeypatch):
    # Arrange
    library = FakeMatmulLibrary()
    open_challenge = open_challenge_on_the_fake_library(monkeypatch, library)
    step_answer = StepResultReading(
        status=StepStatus.OK, exit_status=0, stdout="UUID:  None", stderr_tail="CUDA error: out of memory"
    )

    # Act
    gpu_work_proof = open_challenge.judge_answer(step_answer, 3.0)

    # Assert
    assert gpu_work_proof.answer is GpuWorkAnswer.VRAM_UNAVAILABLE


@pytest.mark.parametrize(
    "step_answer",
    [
        StepResultReading(status=StepStatus.TIMEOUT, error="matmul timed out"),
        StepResultReading(status=StepStatus.SKIPPED),
        StepResultReading(status=StepStatus.FAILED, error="worker exited"),
        StepResultReading(status=StepStatus.OK, stdout=None),
    ],
)
def test_a_step_that_gave_no_output_is_not_judged(monkeypatch, step_answer):
    # Arrange
    open_challenge = open_challenge_on_the_fake_library(monkeypatch, FakeMatmulLibrary())

    # Act
    gpu_work_proof = open_challenge.judge_answer(step_answer, 2.0)

    # Assert
    assert gpu_work_proof == GpuWorkProof(
        step_status=step_answer.status,
        answer=GpuWorkAnswer.NOT_JUDGED,
        is_timed_out=step_answer.status is StepStatus.TIMEOUT,
        seconds_waited=2.0,
        error_message=step_answer.error,
    )


def test_a_correct_answer_the_validator_waited_too_long_for_is_not_judged(monkeypatch):
    # Arrange
    library = FakeMatmulLibrary()
    open_challenge = open_challenge_on_the_fake_library(monkeypatch, library)
    seconds_waited = matrix_validation_service.MATRIX_VERIFY_TIMEOUT_SECONDS + 1.0

    # Act
    gpu_work_proof = open_challenge.judge_answer(build_step_answer(library.challenge_uuids[-1]), seconds_waited)

    # Assert
    assert gpu_work_proof.answer is GpuWorkAnswer.NOT_JUDGED
    assert gpu_work_proof.is_timed_out is True


def test_closing_the_challenge_frees_its_generator(monkeypatch):
    # Arrange
    library = FakeMatmulLibrary()
    open_challenge = open_challenge_on_the_fake_library(monkeypatch, library)

    # Act
    open_challenge.close()

    # Assert
    assert library.freed_pointers == ["generator-pointer"]


def test_the_opened_challenge_for_two_cards_asks_the_node_for_one_pinned_matmul_on_each_card(monkeypatch):
    # Arrange
    library = FakeMatmulLibrary(cipher_text="c0ffee")

    # Act
    open_challenge = open_every_card_challenge_on_the_fake_library(monkeypatch, library)

    # Assert
    first_card, second_card = open_challenge.all_cards_plan.challenges
    assert open_challenge.node_command == RunMatmul(
        dim_n=0,
        dim_k=0,
        seed=0,
        cipher_text=CIPHER_TEXT_OF_NO_PRIMARY_CHALLENGE,
        devices=(
            MatmulCardChallenge(
                index=0,
                uuid=H100_UUIDS[0],
                dim_n=first_card.params.dim_n,
                dim_k=first_card.params.dim_k,
                seed=first_card.params.seed,
                cipher_text="c0ffee",
            ),
            MatmulCardChallenge(
                index=1,
                uuid=H100_UUIDS[1],
                dim_n=second_card.params.dim_n,
                dim_k=second_card.params.dim_k,
                seed=second_card.params.seed,
                cipher_text="c0ffee",
            ),
        ),
        primary=False,
    )
    assert len(set(library.challenge_uuids)) == 2


def test_the_sealed_answers_of_both_cards_are_judged_correct_with_each_cards_figures(monkeypatch):
    # Arrange
    library = FakeMatmulLibrary()
    open_challenge = open_every_card_challenge_on_the_fake_library(monkeypatch, library)
    card_runs = [build_card_run(card_index, uuid) for card_index, uuid in enumerate(library.challenge_uuids)]

    # Act
    every_card = open_challenge.judge_answer(build_cards_step_answer(card_runs), 30.0)

    # Assert
    assert every_card == EveryCardGpuWorkProof(
        run=EveryCardGpuWorkRun.JUDGED,
        seconds_waited=30.0,
        step_status=StepStatus.OK,
        card_proofs=(
            CardGpuWorkProof(
                card_index=0, answer=CardGpuWorkAnswer.CORRECT, wave_reason="", is_sealed=True, metrics=SEALED_METRICS
            ),
            CardGpuWorkProof(
                card_index=1, answer=CardGpuWorkAnswer.CORRECT, wave_reason="", is_sealed=True, metrics=SEALED_METRICS
            ),
        ),
    )


@pytest.mark.parametrize(
    ("changed_fields_of_the_second_card_run", "expected_answer", "expected_wave_reason"),
    [
        ({"stdout": build_step_answer("another-challenge").stdout}, CardGpuWorkAnswer.REFUSED, "wrong_answer"),
        ({"stdout": "UUID:  None"}, CardGpuWorkAnswer.REFUSED, "no_answer"),
        ({"status": "failed", "exit_status": 1, "stdout": None}, CardGpuWorkAnswer.REFUSED, "exit_status=1"),
        ({"stdout": None}, CardGpuWorkAnswer.REFUSED, "empty_output"),
        (
            {"stdout": "UUID:  None", "stderr_tail": "CUDA error: out of memory"},
            CardGpuWorkAnswer.VRAM_BUSY,
            "vram_busy",
        ),
        ({"status": "timeout", "stdout": None}, CardGpuWorkAnswer.NOT_JUDGED, "timeout"),
    ],
)
def test_a_card_without_a_correct_answer_is_classed_as_the_wave_classes_it_and_fails_the_node_when_enforced(
    monkeypatch, changed_fields_of_the_second_card_run, expected_answer, expected_wave_reason
):
    # Arrange
    monkeypatch.setattr(settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", True)
    library = FakeMatmulLibrary()
    open_challenge = open_every_card_challenge_on_the_fake_library(monkeypatch, library)
    card_runs = [
        build_card_run(0, library.challenge_uuids[0]),
        build_card_run(1, library.challenge_uuids[1], **changed_fields_of_the_second_card_run),
    ]

    # Act
    every_card = open_challenge.judge_answer(build_cards_step_answer(card_runs, status=StepStatus.FAILED), 30.0)

    # Assert
    first_card_proof, second_card_proof = every_card.card_proofs
    assert first_card_proof.answer is CardGpuWorkAnswer.CORRECT
    assert (second_card_proof.answer, second_card_proof.wave_reason) == (expected_answer, expected_wave_reason)
    assert every_card.fails_the_node is True
    assert every_card.error_message == "1/2 card(s) failed device work-proof"


def test_a_card_missing_from_the_answer_is_refused(monkeypatch):
    # Arrange
    monkeypatch.setattr(settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", True)
    library = FakeMatmulLibrary()
    open_challenge = open_every_card_challenge_on_the_fake_library(monkeypatch, library)
    card_runs = [build_card_run(0, library.challenge_uuids[0])]

    # Act
    every_card = open_challenge.judge_answer(build_cards_step_answer(card_runs), 30.0)

    # Assert
    assert every_card.card_proofs[1] == CardGpuWorkProof(
        card_index=1, answer=CardGpuWorkAnswer.REFUSED, wave_reason="missing"
    )
    assert every_card.fails_the_node is True


def test_a_refused_card_does_not_fail_the_node_without_the_waves_enforcement(monkeypatch):
    # Arrange
    monkeypatch.setattr(settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", False)
    library = FakeMatmulLibrary()
    open_challenge = open_every_card_challenge_on_the_fake_library(monkeypatch, library)
    card_runs = [build_card_run(0, library.challenge_uuids[0]), build_card_run(1, "another-challenge")]

    # Act
    every_card = open_challenge.judge_answer(build_cards_step_answer(card_runs), 30.0)

    # Assert
    assert every_card.card_proofs[1].answer is CardGpuWorkAnswer.REFUSED
    assert every_card.fails_the_node is False


def test_correct_answers_the_validator_waited_over_the_waves_wall_clock_for_fail_the_node(monkeypatch):
    # Arrange
    monkeypatch.setattr(settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", True)
    library = FakeMatmulLibrary()
    open_challenge = open_every_card_challenge_on_the_fake_library(monkeypatch, library)
    card_runs = [build_card_run(card_index, uuid) for card_index, uuid in enumerate(library.challenge_uuids)]
    seconds_waited = matrix_validation_service.MATMUL_ALLCARDS_WALL_CLOCK_SECONDS + 1.0

    # Act
    every_card = open_challenge.judge_answer(build_cards_step_answer(card_runs), seconds_waited)

    # Assert
    assert {card_proof.answer for card_proof in every_card.card_proofs} == {CardGpuWorkAnswer.CORRECT}
    assert every_card.is_over_wall_clock is True
    assert every_card.fails_the_node is True


def test_a_step_that_gave_no_cards_run_is_not_answered(monkeypatch):
    # Arrange
    open_challenge = open_every_card_challenge_on_the_fake_library(monkeypatch, FakeMatmulLibrary())
    step_answer = StepResultReading(status=StepStatus.TIMEOUT, error="matmul timed out")

    # Act
    every_card = open_challenge.judge_answer(step_answer, 2.0)

    # Assert
    assert every_card == EveryCardGpuWorkProof(
        run=EveryCardGpuWorkRun.NOT_ANSWERED,
        seconds_waited=2.0,
        step_status=StepStatus.TIMEOUT,
        error_message="matmul timed out",
    )


def test_a_node_with_one_card_is_sent_no_card_challenge_and_needs_none(monkeypatch):
    # Arrange
    library = FakeMatmulLibrary()

    # Act
    open_challenge = open_every_card_challenge_on_the_fake_library(
        monkeypatch, library, build_raw_machine_specs_of_one_card()
    )
    every_card = open_challenge.judge_answer(None, 0.0)
    open_challenge.close()

    # Assert
    assert open_challenge.node_command is None
    assert every_card == EveryCardGpuWorkProof(run=EveryCardGpuWorkRun.NOT_NEEDED, seconds_waited=0.0)
    assert library.challenge_uuids == []
    assert library.freed_pointers == []


def test_cards_the_specs_give_no_details_of_are_not_probed(monkeypatch):
    # Arrange
    raw_machine_specs = build_raw_machine_specs()
    raw_machine_specs["data_gpu"]["gpu_details"] = []

    # Act
    open_challenge = open_every_card_challenge_on_the_fake_library(monkeypatch, FakeMatmulLibrary(), raw_machine_specs)
    every_card = open_challenge.judge_answer(None, 0.0)

    # Assert
    assert open_challenge.node_command is None
    assert every_card.run is EveryCardGpuWorkRun.NOT_PROBED
    assert every_card.error_message == "not probed: 2 cards claimed with no card details"


def test_a_card_challenge_without_a_cipher_text_is_not_probed_and_every_generator_is_freed(monkeypatch):
    # Arrange
    library = FakeMatmulLibrary(cipher_text="")

    # Act
    open_challenge = open_every_card_challenge_on_the_fake_library(monkeypatch, library)

    # Assert
    assert open_challenge.node_command is None
    assert open_challenge.judge_answer(None, 0.0).run is EveryCardGpuWorkRun.NOT_PROBED
    assert library.freed_pointers == ["generator-pointer"]


def test_closing_the_challenge_for_two_cards_frees_the_generator_of_each(monkeypatch):
    # Arrange
    library = FakeMatmulLibrary()
    open_challenge = open_every_card_challenge_on_the_fake_library(monkeypatch, library)

    # Act
    open_challenge.close()

    # Assert
    assert library.freed_pointers == ["generator-pointer", "generator-pointer"]
    assert [card_challenge.gen_ptr for card_challenge in open_challenge.all_cards_plan.challenges] == [None, None]


@pytest.mark.asyncio
async def test_the_runner_sends_the_cards_then_the_challenge_on_no_card_and_frees_every_generator(monkeypatch):
    # Arrange
    library = FakeMatmulLibrary()
    node_command_client = AnsweringNodeCommandClient(library)
    validation_service = build_validation_service(monkeypatch, library)
    every_card_command = ProveGpuWorkOnEveryCard(
        executor_id=NODE.executor_id, miner_hotkey=NODE.miner_hotkey, validation_service=validation_service
    )
    command = ProveGpuWork(
        executor_id=NODE.executor_id, miner_hotkey=NODE.miner_hotkey, validation_service=validation_service
    )

    # Act
    readings_by_command = await CommandRunner(node_command_client=node_command_client).do_many(
        NODE, [ReadMachineSpecs(), every_card_command, command], one_at_a_time=True
    )

    # Assert
    sent_matmuls = [commands[0] for commands in node_command_client.asked_commands[1:]]
    assert [(len(matmul.devices or ()), matmul.primary) for matmul in sent_matmuls] == [(2, False), (0, True)]
    assert [card_proof.answer for card_proof in readings_by_command[every_card_command].card_proofs] == [
        CardGpuWorkAnswer.CORRECT,
        CardGpuWorkAnswer.CORRECT,
    ]
    assert readings_by_command[command].answer is GpuWorkAnswer.CORRECT
    assert len(library.freed_pointers) == 3


@pytest.mark.asyncio
async def test_the_runner_sends_a_node_with_one_card_only_the_challenge_on_no_card(monkeypatch):
    # Arrange
    library = FakeMatmulLibrary()
    node_command_client = AnsweringNodeCommandClient(library, build_raw_machine_specs_of_one_card())
    validation_service = build_validation_service(monkeypatch, library)
    every_card_command = ProveGpuWorkOnEveryCard(
        executor_id=NODE.executor_id, miner_hotkey=NODE.miner_hotkey, validation_service=validation_service
    )
    command = ProveGpuWork(
        executor_id=NODE.executor_id, miner_hotkey=NODE.miner_hotkey, validation_service=validation_service
    )

    # Act
    readings_by_command = await CommandRunner(node_command_client=node_command_client).do_many(
        NODE, [ReadMachineSpecs(), every_card_command, command], one_at_a_time=True
    )

    # Assert
    assert [type(commands[0]) for commands in node_command_client.asked_commands] == [ReadMachineSpecs, RunMatmul]
    assert readings_by_command[every_card_command].run is EveryCardGpuWorkRun.NOT_NEEDED
    assert readings_by_command[command].answer is GpuWorkAnswer.CORRECT


@pytest.mark.asyncio
async def test_the_runner_reads_the_specs_then_sends_the_challenge_alone_judges_it_and_frees_the_generator(monkeypatch):
    # Arrange
    library = FakeMatmulLibrary()
    node_command_client = AnsweringNodeCommandClient(library)
    command = ProveGpuWork(
        executor_id=NODE.executor_id,
        miner_hotkey=NODE.miner_hotkey,
        validation_service=build_validation_service(monkeypatch, library),
    )

    # Act
    readings_by_command = await CommandRunner(node_command_client=node_command_client).do_many(
        NODE, [ReadMachineSpecs(), command], one_at_a_time=False
    )

    # Assert
    assert [type(commands[0]) for commands in node_command_client.asked_commands] == [ReadMachineSpecs, RunMatmul]
    assert readings_by_command[command].answer is GpuWorkAnswer.CORRECT
    assert library.freed_pointers == ["generator-pointer"]
