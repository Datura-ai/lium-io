"""DAH-8032: the storage_limit rule on the host capabilities reading."""

from scheduler.checks.base import CheckInput, Decision, Verdict
from scheduler.checks.storage_limit import (
    StorageLimitCheck,
    StorageLimitEvidence,
    StorageLimitFailure,
)
from scheduler.commands.host_capabilities import ProbeHostCapabilities
from scheduler.targets import Node
from test_scheduler_host_capabilities import (
    build_host_capabilities_reading,
    build_raw_host_capabilities,
)

from protocol.vc_protocol.compute_requests import RentedExecutorsResponse

CHECKED_AT = 1_765_000_000.0
NODE = Node(executor_id="executor-1", miner_hotkey="miner-hotkey", is_rented=False, rented_pods=())


def decide_on_storage_limit(raw_document: dict) -> Decision:
    return StorageLimitCheck().decide_verdict(
        CheckInput(
            target=NODE,
            readings={ProbeHostCapabilities: build_host_capabilities_reading(raw_document)},
            backend_data=RentedExecutorsResponse(executors={}),
            memory=None,
            checked_at=CHECKED_AT,
        )
    )


def test_a_supported_storage_limit_is_ok():
    # Act
    decision = decide_on_storage_limit(build_raw_host_capabilities())

    # Assert
    assert decision == Decision(Verdict.OK, evidence=StorageLimitEvidence(storage_limit_scrape_error=None))


def test_an_unsupported_storage_limit_fails_with_the_probe_error():
    # Arrange
    raw_document = build_raw_host_capabilities(
        data_storage_limit_supported=False, data_storage_limit_scrape_error="x" * 500
    )

    # Act
    decision = decide_on_storage_limit(raw_document)

    # Assert
    assert decision.verdict == Verdict.FAILED
    assert decision.reason == StorageLimitFailure.NOT_SUPPORTED
    assert decision.evidence == StorageLimitEvidence(storage_limit_scrape_error="x" * 300)
