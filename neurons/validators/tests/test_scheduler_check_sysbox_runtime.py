"""DAH-8032: the sysbox_runtime rule on the host capabilities reading."""

from scheduler.checks.base import CheckInput, Decision, Verdict
from scheduler.checks.sysbox_runtime import (
    SysboxRuntimeCheck,
    SysboxRuntimeEvidence,
    SysboxRuntimeReason,
)
from scheduler.commands.host_capabilities import ProbeHostCapabilities
from scheduler.targets import Node
from test_scheduler_host_capabilities import (
    build_host_capabilities_reading,
    build_raw_host_capabilities,
)

from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.task.checks.port_connectivity import SYSBOX_TEST_TIMED_OUT

CHECKED_AT = 1_765_000_000.0
NODE = Node(executor_id="executor-1", miner_hotkey="miner-hotkey", is_rented=False, rented_pods=())


def decide_on_sysbox(raw_document: dict) -> Decision:
    return SysboxRuntimeCheck().decide_verdict(
        CheckInput(
            target=NODE,
            readings={ProbeHostCapabilities: build_host_capabilities_reading(raw_document)},
            backend_data=RentedExecutorsResponse(executors={}),
            memory=None,
            checked_at=CHECKED_AT,
        )
    )


def test_a_working_sysbox_runtime_is_ok():
    # Act
    decision = decide_on_sysbox(build_raw_host_capabilities())

    # Assert
    assert decision == Decision(
        Verdict.OK, evidence=SysboxRuntimeEvidence(sysbox_runtime_scrape_error=None, sysbox_version="0.6.7")
    )


def test_a_sysbox_runtime_that_does_not_work_fails_with_the_probe_error_and_version():
    # Arrange
    raw_document = build_raw_host_capabilities(
        data_sysbox_runtime=False, data_sysbox_runtime_scrape_error="unknown runtime: sysbox-runc"
    )

    # Act
    decision = decide_on_sysbox(raw_document)

    # Assert
    assert decision == Decision(
        Verdict.FAILED,
        reason=SysboxRuntimeReason.NOT_WORKING,
        evidence=SysboxRuntimeEvidence(sysbox_runtime_scrape_error="unknown runtime: sysbox-runc", sysbox_version="0.6.7"),
    )


def test_a_sysbox_test_that_timed_out_decides_nothing():
    # Arrange
    raw_document = build_raw_host_capabilities(
        data_sysbox_runtime=False, data_sysbox_runtime_scrape_error=SYSBOX_TEST_TIMED_OUT
    )

    # Act
    decision = decide_on_sysbox(raw_document)

    # Assert
    assert decision.verdict == Verdict.UNKNOWN
    assert decision.reason == SysboxRuntimeReason.TEST_TIMED_OUT
