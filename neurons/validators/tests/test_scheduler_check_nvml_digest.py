"""DAH-8032: the nvml_digest rule on the machine specs reading."""

from datetime import UTC, datetime
from types import SimpleNamespace

from scheduler.checks.base import CheckInput, Decision, Verdict
from scheduler.checks.nvml_digest import (
    MISMATCH_RECHECK_MINUTES,
    NvmlDigestCheck,
    NvmlDigestMemory,
    NvmlDigestReason,
)
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.targets import Node
from test_scheduler_machine_specs import build_machine_specs_reading, build_raw_machine_specs

from daos.scheduler_check_state import SchedulerCheckStateDao, dump_to_json_value
from models.scheduler_check_state import SchedulerCheckState
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse

CHECKED_AT = 1_765_000_000.0
NODE = Node(executor_id="executor-1", miner_hotkey="miner-hotkey", is_rented=False, rented_pods=())
DRIVER = "570.124.06"
GOOD_DIGEST = "a" * 32 + ":" + "b" * 64
TAMPERED_DIGEST = "c" * 32 + ":" + "d" * 64
OTHER_TAMPERED_DIGEST = "e" * 32 + ":" + "f" * 64
SPOOFED_DRIVER = "999.99.99"


def build_check() -> NvmlDigestCheck:
    shared_config_client = SimpleNamespace(
        config=SimpleNamespace(nvml_ml_digests={DRIVER: GOOD_DIGEST}, nvml_invalid_drivers=[SPOOFED_DRIVER])
    )
    return NvmlDigestCheck(shared_config_client=shared_config_client)


def decide_on_digest(
    digest: str, driver: str = DRIVER, memory: NvmlDigestMemory | None = None
) -> Decision:
    raw_document = build_raw_machine_specs()
    raw_document["data_gpu"]["gpu_driver"] = driver
    raw_document["data_md5_checksums"] = {"md5_checksums_libnvidia_ml": digest}
    return build_check().decide_verdict(
        CheckInput(
            target=NODE,
            readings={ReadMachineSpecs: build_machine_specs_reading(raw_document)},
            backend_data=RentedExecutorsResponse(executors={}),
            memory=memory,
            checked_at=CHECKED_AT,
        )
    )


def test_a_digest_that_matches_its_driver_is_ok_and_clears_the_memory():
    # Act
    decision = decide_on_digest(GOOD_DIGEST, memory=NvmlDigestMemory(mismatching_digest=TAMPERED_DIGEST))

    # Assert
    assert decision.verdict == Verdict.OK
    assert decision.next_memory is None


def test_a_first_mismatch_decides_nothing_and_asks_for_an_early_reread():
    # Act
    decision = decide_on_digest(TAMPERED_DIGEST)

    # Assert
    assert decision.verdict == Verdict.UNKNOWN
    assert decision.reason == NvmlDigestReason.DIGEST_MISMATCH_UNCONFIRMED
    assert decision.next_memory == NvmlDigestMemory(mismatching_digest=TAMPERED_DIGEST)
    assert decision.recheck_after_minutes == MISMATCH_RECHECK_MINUTES


def test_the_same_mismatch_on_the_next_reading_fails():
    # Act
    decision = decide_on_digest(TAMPERED_DIGEST, memory=NvmlDigestMemory(mismatching_digest=TAMPERED_DIGEST))

    # Assert
    assert decision.verdict == Verdict.FAILED
    assert decision.reason == NvmlDigestReason.DIGEST_MISMATCH
    assert decision.next_memory == NvmlDigestMemory(mismatching_digest=TAMPERED_DIGEST)


def test_a_different_mismatch_on_the_next_reading_is_unconfirmed_again():
    # Act
    decision = decide_on_digest(OTHER_TAMPERED_DIGEST, memory=NvmlDigestMemory(mismatching_digest=TAMPERED_DIGEST))

    # Assert
    assert decision.verdict == Verdict.UNKNOWN
    assert decision.next_memory == NvmlDigestMemory(mismatching_digest=OTHER_TAMPERED_DIGEST)


def test_a_driver_not_in_the_map_fails_as_unknown():
    # Act
    decision = decide_on_digest(GOOD_DIGEST, driver="580.1.1")

    # Assert
    assert decision.verdict == Verdict.FAILED
    assert decision.reason == NvmlDigestReason.DRIVER_UNKNOWN
    assert decision.evidence.is_confirmed_spoof is False


def test_a_driver_confirmed_as_a_spoof_is_marked_in_the_evidence():
    # Act
    decision = decide_on_digest(GOOD_DIGEST, driver=SPOOFED_DRIVER)

    # Assert
    assert decision.reason == NvmlDigestReason.DRIVER_UNKNOWN
    assert decision.evidence.is_confirmed_spoof is True


def test_a_node_reporting_no_driver_fails():
    # Act
    decision = decide_on_digest(GOOD_DIGEST, driver="")

    # Assert
    assert decision.verdict == Verdict.FAILED
    assert decision.reason == NvmlDigestReason.DRIVER_MISSING


def test_the_memory_reads_back_from_the_check_table():
    # Arrange
    memory = NvmlDigestMemory(mismatching_digest=TAMPERED_DIGEST)
    check = build_check()
    saved_state = SchedulerCheckState(
        target_id=NODE.target_id,
        check_name=check.name,
        executor_id=NODE.executor_id,
        family=check.family,
        memory=dump_to_json_value(memory),
        next_due_at=datetime.fromtimestamp(CHECKED_AT, UTC),
    )

    # Act
    row = SchedulerCheckStateDao(checks=[check]).convert_state_to_row(saved_state)

    # Assert
    assert row.memory == memory


def test_an_unread_digest_decides_nothing_and_does_not_confirm_a_remembered_mismatch():
    # Arrange
    remembered_mismatch = NvmlDigestMemory(mismatching_digest=TAMPERED_DIGEST)

    # Act
    decision = decide_on_digest("", memory=remembered_mismatch)

    # Assert
    assert decision.verdict == Verdict.UNKNOWN
    assert decision.reason == NvmlDigestReason.DIGEST_UNREAD
    assert decision.next_memory == remembered_mismatch


def test_an_unread_digest_is_never_remembered_as_a_mismatch():
    # Act
    decision = decide_on_digest("")

    # Assert
    assert decision.reason == NvmlDigestReason.DIGEST_UNREAD
    assert decision.next_memory is None
