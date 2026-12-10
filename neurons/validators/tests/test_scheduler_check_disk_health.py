"""DAH-8032: the disk_health rule on the machine specs reading."""

from scheduler.checks.base import Decision, Verdict
from scheduler.checks.disk_health import DiskHealthCheck, DiskHealthFailure, DiskHealthUnknown
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler_factories import build_check_input
from test_scheduler_machine_specs import build_machine_specs_reading, build_raw_machine_specs


def decide_on_document(raw_document: dict) -> Decision:
    readings = {ReadMachineSpecs: build_machine_specs_reading(raw_document)}
    return DiskHealthCheck().decide_verdict(build_check_input(readings))


def test_a_writable_docker_root_is_ok():
    # Arrange
    raw_document = build_raw_machine_specs()

    # Act
    decision = decide_on_document(raw_document)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.docker_root_dir == "/var/lib/docker"


def test_a_failed_write_probe_fails():
    # Arrange
    raw_document = build_raw_machine_specs()
    raw_document["data_disk_health"]["dh_write_probe"] = "failed"
    raw_document["data_disk_health"]["dh_write_probe_error"] = "EROFS"

    # Act
    decision = decide_on_document(raw_document)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == DiskHealthFailure.NOT_WRITABLE
    assert decision.evidence.write_probe_error == "EROFS"


def test_a_read_only_mount_fails():
    # Arrange
    raw_document = build_raw_machine_specs()
    raw_document["data_disk_health"]["dh_read_only_mounts"] = ["/var/lib/docker"]

    # Act
    decision = decide_on_document(raw_document)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == DiskHealthFailure.NOT_WRITABLE


def test_a_disk_health_not_read_is_unknown():
    # Arrange
    raw_document = build_raw_machine_specs()
    del raw_document["data_disk_health"]
    raw_document["data_disk_health_scrape_error"] = "probe timed out"

    # Act
    decision = decide_on_document(raw_document)

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason == DiskHealthUnknown.NOT_READ
    assert decision.evidence.scrape_error == "probe timed out"
