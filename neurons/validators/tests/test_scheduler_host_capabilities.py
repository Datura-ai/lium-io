"""DAH-8032: the host capabilities reading, built from liumd's raw probe keys."""

import pytest
from pydantic import TypeAdapter, ValidationError
from scheduler.commands.host_capabilities import HostCapabilitiesReading, ProbeHostCapabilities


def build_raw_host_capabilities(**changed_keys) -> dict:
    # the raw `data_*` keys liumd prints for a node whose probes all passed
    return {
        "data_sysbox_runtime": True,
        "data_sysbox_runtime_test_ms": 4200,
        "data_sysbox_version": "0.6.7",
        "data_sysbox_layer_reset_version": "1",
        "data_storage_limit_supported": True,
        "data_storage_limit_test_ms": 3100,
        "data_vloopback_check": {"ok": True},
        "data_egress_ip": "203.0.113.7",
        **changed_keys,
    }


def build_host_capabilities_reading(raw_document: dict) -> HostCapabilitiesReading:
    return TypeAdapter(ProbeHostCapabilities.reading_type).validate_python(raw_document)


def test_the_raw_keys_are_read_under_their_normalized_names():
    # Arrange
    raw_document = build_raw_host_capabilities(
        data_sysbox_runtime=False,
        data_sysbox_runtime_scrape_error="sysbox-runc not found",
        data_storage_limit_supported=False,
        data_storage_limit_scrape_error="--storage-opt is supported only for overlay over xfs",
    )

    # Act
    reading = build_host_capabilities_reading(raw_document)

    # Assert
    assert reading.sysbox_runtime is False
    assert reading.sysbox_runtime_scrape_error == "sysbox-runc not found"
    assert reading.sysbox_version == "0.6.7"
    assert reading.storage_limit_supported is False
    assert reading.storage_limit_scrape_error == "--storage-opt is supported only for overlay over xfs"


def test_the_keys_no_rule_reads_stay_in_specs():
    # Act
    reading = build_host_capabilities_reading(build_raw_host_capabilities())

    # Assert
    assert reading.specs["egress_ip"] == "203.0.113.7"
    assert reading.specs["sysbox_layer_reset_version"] == "1"
    assert reading.specs["vloopback_check"] == {"ok": True}


def test_an_answer_without_a_probe_verdict_is_not_a_reading():
    # Arrange
    raw_document = build_raw_host_capabilities()
    del raw_document["data_storage_limit_supported"]
    del raw_document["data_sysbox_runtime"]

    # Act / Assert
    with pytest.raises(ValidationError):
        build_host_capabilities_reading(raw_document)


@pytest.mark.parametrize("missing", ["data_storage_limit_supported", "data_sysbox_runtime"])
def test_only_the_missing_capability_is_unknown(missing):
    raw_document = build_raw_host_capabilities()
    del raw_document[missing]

    reading = build_host_capabilities_reading(raw_document)

    assert reading.sysbox_runtime is (None if missing == "data_sysbox_runtime" else True)
    assert reading.storage_limit_supported is (None if missing == "data_storage_limit_supported" else True)
