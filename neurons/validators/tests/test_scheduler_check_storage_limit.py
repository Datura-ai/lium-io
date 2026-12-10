"""DAH-8032: the storage_limit rule on the host capabilities reading."""

from scheduler.checks.base import Decision, Verdict
from scheduler.checks.disk_pressure import DiskPressureCheck
from scheduler.checks.disk_space import DiskSpaceCheck
from scheduler.checks.storage_limit import (
    StorageLimitCheck,
    StorageLimitEvidence,
    StorageLimitFailure,
)
from scheduler.commands.host_capabilities import ProbeHostCapabilities
from scheduler_factories import build_check_input
from test_scheduler_host_capabilities import (
    build_host_capabilities_reading,
    build_raw_host_capabilities,
)


def decide_on_storage_limit(raw_document: dict) -> Decision:
    readings = {ProbeHostCapabilities: build_host_capabilities_reading(raw_document)}
    return StorageLimitCheck().decide_verdict(build_check_input(readings))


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


def test_the_probe_is_not_started_while_the_disk_checks_stand_failed():
    # Assert
    assert StorageLimitCheck.blocked_by == (DiskSpaceCheck, DiskPressureCheck)
