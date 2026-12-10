"""DAH-8032: the VerifyX challenge command (src/scheduler/commands/verifyx.py) over a fake native library."""

from unittest.mock import MagicMock

import pytest
import services.verifyx_validation_service as verifyx_validation_service
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.commands.step_result import StepResultReading, StepStatus
from scheduler.commands.verifyx import OpenVerifyXChallenge, ProveHostResources, RunVerifyX, VerifyXProof
from scheduler.liumd_node_command_client import get_command_input
from scheduler_factories import NODE
from test_scheduler_machine_specs import build_machine_specs_reading, build_raw_machine_specs

JUDGED_FIGURES = {"success": True, "ram": {}, "network": {"download_speed": 900.0, "upload_speed": 500.0}}
ACCEPTED_RESPONSE = "accepted".ljust(verifyx_validation_service.MIN_CIPHER_LEN, "0")
REFUSED_RESPONSE = "refused".ljust(verifyx_validation_service.MIN_CIPHER_LEN, "0")


class FakeVerifyXLibrary:
    """Stands in for libverifyx: the challenge names its seed, and only the accepted response is deciphered."""

    def __init__(self, lib_name: str, seed: int) -> None:
        self.seed = seed

    def generate_challenge(self, challenge_input: dict) -> str:
        return f"challenge-{self.seed}"

    def verify_response(self, response_cipher_hex: str) -> dict:
        if response_cipher_hex != ACCEPTED_RESPONSE:
            raise RuntimeError("cipher rejected")
        return {"challenge_data": {}, "response_data": {}}


@pytest.fixture
def open_verifyx_challenge(monkeypatch) -> OpenVerifyXChallenge:
    monkeypatch.setattr(verifyx_validation_service, "VerifyXValidator", FakeVerifyXLibrary)
    monkeypatch.setattr(verifyx_validation_service, "sha256_from_path", lambda _path: "validator-library-sha")
    record_tally_arguments: list[bool] = []

    def judge_payload(payload: dict, *, record_tally: bool) -> dict:
        record_tally_arguments.append(record_tally)
        return JUDGED_FIGURES

    monkeypatch.setattr(verifyx_validation_service, "_perform_verification_checks", judge_payload)
    command = ProveHostResources(
        executor_id=NODE.executor_id,
        miner_hotkey=NODE.miner_hotkey,
        verifyx_validation_service=verifyx_validation_service.VerifyXValidationService(),
    )
    open_challenge = command.open_challenge({ReadMachineSpecs(): build_machine_specs_reading(build_raw_machine_specs())})
    open_challenge.record_tally_arguments = record_tally_arguments
    return open_challenge


def test_the_request_to_the_node_carries_the_verifyx_step_fields():
    # Arrange
    run_verifyx = RunVerifyX(seed=2**64 - 1, cipher_text="c0ffee")

    # Act
    command_input = get_command_input(run_verifyx)

    # Assert
    assert run_verifyx.name == "run_verifyx/1"
    assert command_input == {"seed": 2**64 - 1, "cipher_text": "c0ffee"}


def test_two_commands_for_one_node_are_equal_whatever_service_they_hold():
    # Arrange / Act
    first_command = ProveHostResources(
        executor_id="executor-1", miner_hotkey="miner-hotkey", verifyx_validation_service=MagicMock()
    )
    second_command = ProveHostResources(
        executor_id="executor-1", miner_hotkey="miner-hotkey", verifyx_validation_service=MagicMock()
    )

    # Assert
    assert first_command == second_command
    assert first_command.get_needed_node_commands() == [ReadMachineSpecs()]


def test_the_opened_challenge_asks_the_node_for_the_prepared_verifyx(open_verifyx_challenge):
    # Arrange / Act
    verifyx_challenge = open_verifyx_challenge.verifyx_challenge

    # Assert
    assert open_verifyx_challenge.node_command == RunVerifyX(
        seed=verifyx_challenge.seed, cipher_text=f"challenge-{verifyx_challenge.seed}"
    )


def test_an_accepted_response_is_judged_into_figures_without_counting_in_the_wave_tally(open_verifyx_challenge):
    # Arrange
    step_answer = StepResultReading(
        status=StepStatus.OK, exit_status=0, stdout=ACCEPTED_RESPONSE, data={"lib_sha256": "node-library-sha"}
    )

    # Act
    verifyx_proof = open_verifyx_challenge.judge_answer(step_answer, 75.0)

    # Assert
    assert verifyx_proof == VerifyXProof(
        step_status=StepStatus.OK,
        is_judged=True,
        is_timed_out=False,
        seconds_waited=75.0,
        judged_figures=JUDGED_FIGURES,
        node_library_sha256="node-library-sha",
        expected_library_sha256="validator-library-sha",
    )
    assert open_verifyx_challenge.record_tally_arguments == [False]


@pytest.mark.parametrize(
    ("step_answer", "expected_failure_class"),
    [
        (
            StepResultReading(status=StepStatus.OK, exit_status=0, stdout=REFUSED_RESPONSE),
            verifyx_validation_service.VerifyXFailureClass.CIPHER_REJECTED,
        ),
        (
            StepResultReading(status=StepStatus.OK, exit_status=0, stdout=""),
            verifyx_validation_service.VerifyXFailureClass.EMPTY_RESPONSE,
        ),
        (
            StepResultReading(status=StepStatus.OK, exit_status=1, stdout=ACCEPTED_RESPONSE),
            verifyx_validation_service.VerifyXFailureClass.EXECUTOR_CRASH,
        ),
    ],
)
def test_a_response_the_service_does_not_accept_is_judged_with_its_failure_class(
    open_verifyx_challenge, step_answer, expected_failure_class
):
    # Arrange / Act
    verifyx_proof = open_verifyx_challenge.judge_answer(step_answer, 75.0)

    # Assert
    assert verifyx_proof.is_judged is True
    assert verifyx_proof.judged_figures is None
    assert verifyx_proof.failure_class is expected_failure_class
    assert verifyx_proof.error_message


@pytest.mark.parametrize(
    "step_answer",
    [
        StepResultReading(status=StepStatus.TIMEOUT, error="verifyx timed out"),
        StepResultReading(status=StepStatus.SKIPPED),
        StepResultReading(status=StepStatus.FAILED, error="worker exited"),
        StepResultReading(status=StepStatus.OK, stdout=None),
    ],
)
def test_a_step_that_gave_no_output_is_not_judged(open_verifyx_challenge, step_answer):
    # Arrange / Act
    verifyx_proof = open_verifyx_challenge.judge_answer(step_answer, 2.0)

    # Assert
    assert verifyx_proof == VerifyXProof(
        step_status=step_answer.status,
        is_judged=False,
        is_timed_out=step_answer.status is StepStatus.TIMEOUT,
        seconds_waited=2.0,
        error_message=step_answer.error,
    )


def test_an_accepted_response_the_validator_waited_too_long_for_is_not_judged(open_verifyx_challenge):
    # Arrange
    step_answer = StepResultReading(status=StepStatus.OK, exit_status=0, stdout=ACCEPTED_RESPONSE)
    seconds_waited = verifyx_validation_service.VERIFYX_COMMAND_TIMEOUT_SECONDS + 1.0

    # Act
    verifyx_proof = open_verifyx_challenge.judge_answer(step_answer, seconds_waited)

    # Assert
    assert verifyx_proof.is_judged is False
    assert verifyx_proof.is_timed_out is True


def test_closing_the_challenge_raises_nothing(open_verifyx_challenge):
    # Arrange / Act
    closed = open_verifyx_challenge.close()

    # Assert
    assert closed is None
