"""DAH-8032: the matmul challenge command (src/scheduler/commands/matmul.py) over a fake native library."""

import json
from unittest.mock import MagicMock

import pytest
import services.matrix_validation_service as matrix_validation_service
from pydantic import TypeAdapter
from scheduler.command_runner import CommandRunner
from scheduler.commands.base import NodeCommand
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.commands.matmul import GpuWorkAnswer, GpuWorkProof, OpenGpuWorkChallenge, ProveGpuWork, RunMatmul
from scheduler.commands.step_result import StepResultReading, StepStatus
from scheduler.liumd_node_command_client import get_command_input
from scheduler.targets import Node
from scheduler_factories import NODE
from test_scheduler_machine_specs import build_machine_specs_reading, build_raw_machine_specs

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


class AnsweringNodeCommandClient:
    def __init__(self, library: FakeMatmulLibrary) -> None:
        self.library = library
        self.asked_commands: list[list[NodeCommand]] = []

    async def do_many(self, node: Node, commands: list[NodeCommand], *, one_at_a_time: bool) -> dict[NodeCommand, object]:
        self.asked_commands.append(commands)
        if commands == [ReadMachineSpecs()]:
            return {commands[0]: build_machine_specs_reading(build_raw_machine_specs())}
        return {commands[0]: build_step_answer(self.library.challenge_uuids[-1])}


def test_the_request_to_the_node_carries_the_matmul_step_fields_as_integers_and_text():
    # Arrange
    run_matmul = RunMatmul(dim_n=1950, dim_k=2_100_000, seed=7, cipher_text="deadbeef")

    # Act
    command_input = get_command_input(run_matmul)

    # Assert
    assert run_matmul.name == "run_matmul/1"
    assert command_input == {"dim_n": 1950, "dim_k": 2_100_000, "seed": 7, "cipher_text": "deadbeef"}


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
