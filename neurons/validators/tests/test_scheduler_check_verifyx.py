"""DAH-8032: the verifyx rule on the judged answer to the VerifyX challenge, with the averages kept in its memory."""

from unittest.mock import MagicMock

import pytest
from scheduler.checks.base import CONTAINER_PROBE_START_BLOCKERS, Decision, Family, StartBlocker, TargetKind, Verdict
from scheduler.checks.verifyx import VerifyXCheck, VerifyXMemory, VerifyXReason
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.commands.step_result import StepStatus
from scheduler.commands.verifyx import ProveHostResources, VerifyXProof
from scheduler_factories import NODE, build_check_input
from services.task.checks.verifyx import MIN_VERIFYX_EMA_DOWNLOAD_SPEED_MBPS, MIN_VERIFYX_EMA_UPLOAD_SPEED_MBPS
from services.verifyx_validation_service import VerifyXFailureClass

FAST_DOWNLOAD_MBPS = MIN_VERIFYX_EMA_DOWNLOAD_SPEED_MBPS * 4
SLOW_DOWNLOAD_MBPS = MIN_VERIFYX_EMA_DOWNLOAD_SPEED_MBPS / 4
FAST_UPLOAD_MBPS = MIN_VERIFYX_EMA_UPLOAD_SPEED_MBPS * 4
SLOW_UPLOAD_MBPS = MIN_VERIFYX_EMA_UPLOAD_SPEED_MBPS / 4
MEASURED_MEMORY = VerifyXMemory(
    ema_verifyx_download_speed=FAST_DOWNLOAD_MBPS, ema_verifyx_upload_speed=FAST_UPLOAD_MBPS
)


def build_judged_figures(download_speed: object, upload_speed: object, is_success: bool = True) -> dict:
    return {"success": is_success, "network": {"download_speed": download_speed, "upload_speed": upload_speed}}


def decide_on_verifyx_proof(memory: VerifyXMemory | None = None, **changed_fields) -> Decision:
    verifyx_proof = VerifyXProof(
        **{
            "step_status": StepStatus.OK,
            "is_judged": True,
            "is_timed_out": False,
            "seconds_waited": 75.0,
            "judged_figures": build_judged_figures(FAST_DOWNLOAD_MBPS, FAST_UPLOAD_MBPS),
            **changed_fields,
        }
    )
    check = VerifyXCheck(verifyx_validation_service=MagicMock())
    reading = MachineSpecsReading.model_validate({"data_hard_disk": {"free": 20}})
    return check.decide_verdict(build_check_input({ProveHostResources: verifyx_proof, ReadMachineSpecs: reading}, memory=memory))


def test_the_needed_commands_are_the_specs_and_the_challenge_built_from_them():
    # Arrange
    verifyx_validation_service = MagicMock()

    # Act
    commands = VerifyXCheck(verifyx_validation_service=verifyx_validation_service).get_needed_commands(NODE)

    # Assert
    assert commands == [
        ReadMachineSpecs(),
        ProveHostResources(
            executor_id="executor-1", miner_hotkey="miner-hotkey", verifyx_validation_service=verifyx_validation_service
        ),
    ]
    assert commands[1].verifyx_validation_service is verifyx_validation_service


def test_the_check_runs_on_idle_nodes_in_the_gpu_family_with_the_container_blockers_and_the_busy_card_one():
    # Arrange / Act
    check = VerifyXCheck(verifyx_validation_service=MagicMock())

    # Assert
    assert check.family is Family.GPU
    assert check.target_kind is TargetKind.IDLE_NODE
    assert check.memory_type is VerifyXMemory
    assert check.start_blockers == (*CONTAINER_PROBE_START_BLOCKERS, StartBlocker.GPU_BUSY)


def test_a_first_fast_sample_is_ok_and_becomes_the_remembered_average():
    # Arrange / Act
    decision = decide_on_verifyx_proof(memory=None)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.next_memory == VerifyXMemory(
        ema_verifyx_download_speed=FAST_DOWNLOAD_MBPS, ema_verifyx_upload_speed=FAST_UPLOAD_MBPS
    )
    assert decision.evidence.download_speed == FAST_DOWNLOAD_MBPS
    assert decision.evidence.ema_verifyx_download_speed == FAST_DOWNLOAD_MBPS


def test_a_slow_sample_of_a_measured_node_is_ok_while_the_average_holds_and_the_average_moves():
    # Arrange
    memory = VerifyXMemory(
        ema_verifyx_download_speed=MIN_VERIFYX_EMA_DOWNLOAD_SPEED_MBPS * 8, ema_verifyx_upload_speed=FAST_UPLOAD_MBPS
    )

    # Act
    decision = decide_on_verifyx_proof(
        memory=memory, judged_figures=build_judged_figures(SLOW_DOWNLOAD_MBPS, FAST_UPLOAD_MBPS)
    )

    # Assert
    assert decision.verdict is Verdict.OK
    assert SLOW_DOWNLOAD_MBPS < decision.next_memory.ema_verifyx_download_speed < memory.ema_verifyx_download_speed


@pytest.mark.parametrize(
    "judged_figures",
    [
        build_judged_figures(0.0, FAST_UPLOAD_MBPS),
        build_judged_figures(FAST_DOWNLOAD_MBPS, 0.0),
    ],
)
def test_an_average_under_the_wave_floor_fails_as_too_slow_and_the_memory_stays(judged_figures):
    # Arrange
    memory = VerifyXMemory(
        ema_verifyx_download_speed=MIN_VERIFYX_EMA_DOWNLOAD_SPEED_MBPS, ema_verifyx_upload_speed=MIN_VERIFYX_EMA_UPLOAD_SPEED_MBPS
    )

    # Act
    decision = decide_on_verifyx_proof(memory=memory, judged_figures=judged_figures)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == VerifyXReason.NETWORK_SPEED_TOO_SLOW
    assert decision.next_memory == memory


def test_the_first_slow_download_sample_of_a_never_measured_node_is_unknown_and_marked_as_taken():
    # Arrange / Act
    decision = decide_on_verifyx_proof(
        memory=None, judged_figures=build_judged_figures(SLOW_DOWNLOAD_MBPS, FAST_UPLOAD_MBPS)
    )

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason == VerifyXReason.COLD_SAMPLE
    assert decision.next_memory == VerifyXMemory(is_cold_sample_taken=True)


def test_the_next_slow_download_sample_of_that_node_fails_as_too_slow():
    # Arrange
    memory = VerifyXMemory(is_cold_sample_taken=True)

    # Act
    decision = decide_on_verifyx_proof(
        memory=memory, judged_figures=build_judged_figures(SLOW_DOWNLOAD_MBPS, FAST_UPLOAD_MBPS)
    )

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == VerifyXReason.NETWORK_SPEED_TOO_SLOW
    assert decision.next_memory == memory


def test_the_next_fast_download_sample_of_that_node_is_ok_and_seeds_the_average_alone():
    # Arrange
    memory = VerifyXMemory(is_cold_sample_taken=True)

    # Act
    decision = decide_on_verifyx_proof(memory=memory)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.next_memory.ema_verifyx_download_speed == FAST_DOWNLOAD_MBPS


def test_figures_the_service_judged_as_not_passing_fail_as_verify_failed():
    # Arrange / Act
    decision = decide_on_verifyx_proof(
        memory=MEASURED_MEMORY, judged_figures=build_judged_figures(FAST_DOWNLOAD_MBPS, FAST_UPLOAD_MBPS, is_success=False)
    )

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == VerifyXReason.VERIFY_FAILED
    assert decision.next_memory == MEASURED_MEMORY


@pytest.mark.parametrize(
    ("failure_class", "expected_reason"),
    [
        (VerifyXFailureClass.EXECUTOR_CRASH, VerifyXReason.EXECUTOR_CRASH),
        (VerifyXFailureClass.EMPTY_RESPONSE, VerifyXReason.EMPTY_RESPONSE),
        (VerifyXFailureClass.CIPHER_REJECTED, VerifyXReason.CIPHER_REJECTED),
        (VerifyXFailureClass.UNKNOWN, VerifyXReason.VERIFY_FAILED),
    ],
)
def test_a_response_the_service_did_not_accept_fails_with_the_reason_of_its_class(failure_class, expected_reason):
    # Arrange / Act
    decision = decide_on_verifyx_proof(
        memory=MEASURED_MEMORY, judged_figures=None, failure_class=failure_class, error_message="not accepted"
    )

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == expected_reason
    assert decision.next_memory == MEASURED_MEMORY
    assert decision.evidence.error_message == "not accepted"


@pytest.mark.parametrize(
    ("step_status", "expected_reason"),
    [
        (StepStatus.TIMEOUT, VerifyXReason.TIMED_OUT),
        (StepStatus.SKIPPED, VerifyXReason.STEP_SKIPPED),
        (StepStatus.FAILED, VerifyXReason.STEP_FAILED),
        (StepStatus.OK, VerifyXReason.NO_OUTPUT),
    ],
)
def test_a_step_that_was_not_judged_is_unknown_and_the_memory_stays(step_status, expected_reason):
    # Arrange / Act
    decision = decide_on_verifyx_proof(
        memory=MEASURED_MEMORY, step_status=step_status, is_judged=False, judged_figures=None
    )

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason == expected_reason
    assert decision.next_memory == MEASURED_MEMORY


def test_a_response_the_validator_waited_too_long_for_is_unknown_as_timed_out():
    # Arrange / Act
    decision = decide_on_verifyx_proof(
        memory=MEASURED_MEMORY, is_judged=False, is_timed_out=True, judged_figures=None
    )

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason == VerifyXReason.TIMED_OUT
    assert decision.next_memory == MEASURED_MEMORY


def test_resource_fields_preserve_scraped_disk_usage():
    figures = build_judged_figures(FAST_DOWNLOAD_MBPS, FAST_UPLOAD_MBPS)
    figures.update(ram={"total": 400}, hard_disk={"free": 3, "device": "disk0"})

    decision = decide_on_verifyx_proof(judged_figures=figures)

    assert decision.spec_values == {
        "ram": {"total": 400}, "hard_disk": {"free": 20, "device": "disk0"},
        "network": {
            "verifyx_download_speed": FAST_DOWNLOAD_MBPS, "verifyx_upload_speed": FAST_UPLOAD_MBPS,
            "ema_verifyx_download_speed": FAST_DOWNLOAD_MBPS, "ema_verifyx_upload_speed": FAST_UPLOAD_MBPS,
        },
    }


def test_network_report_omits_the_direction_whose_sample_source_needs_cycle_history():
    figures = build_judged_figures(FAST_DOWNLOAD_MBPS, FAST_UPLOAD_MBPS)
    figures["network"]["cloudflare_fallback"] = True

    decision = decide_on_verifyx_proof(memory=MEASURED_MEMORY, judged_figures=figures)

    assert decision.spec_values["network"] == {"verifyx_upload_speed": FAST_UPLOAD_MBPS, "ema_verifyx_upload_speed": FAST_UPLOAD_MBPS}


def test_report_keeps_the_measured_speed_and_the_independent_running_average():
    previous = decide_on_verifyx_proof()
    figures = build_judged_figures(FAST_DOWNLOAD_MBPS * 2, FAST_UPLOAD_MBPS * 2)

    decision = decide_on_verifyx_proof(memory=previous.next_memory, judged_figures=figures)

    assert previous.next_memory.ema_verifyx_download_speed < decision.spec_values["network"]["ema_verifyx_download_speed"] < figures["network"]["download_speed"]
    assert decision.spec_values["network"]["ema_verifyx_upload_speed"] == decision.next_memory.ema_verifyx_upload_speed
