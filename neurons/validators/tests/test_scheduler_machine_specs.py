"""DAH-8032: the machine specs reading, built from liumd's raw document by the wave's own functions."""

import copy

from pydantic import TypeAdapter
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs

from services.task.checks.machine_spec_scrape import _normalize_liumd_document, derive_gpu_facts

H100_UUIDS = ("GPU-1b2c3d4e-5f60-7182-93a4-b5c6d7e8f901", "GPU-2c3d4e5f-6071-8293-a4b5-c6d7e8f90a12")


def build_raw_machine_specs() -> dict:
    # the raw `data_*` document liumd prints, without the keys only container probes produce
    return {
        "data_gpu": {
            "gpu_count": 2,
            "gpu_driver": "570.124.06",
            "gpu_details": [
                {"gpu.name": "NVIDIA H100 80GB HBM3", "gpu.uuid": gpu_uuid, "gpu.capacity": 81559}
                for gpu_uuid in H100_UUIDS
            ],
        },
        "data_cpu": {"cpu_count": 128, "cpu_model": "AMD EPYC 9454 48-Core Processor"},
        "data_ram": {"ram_total": 1056768000},
        "data_machine_arch": "x86_64",
        "data_boot_id": "0f8e7d6c-5b4a-4392-8170-6f5e4d3c2b1a",
        "data_disk_health": {
            "dh_docker_root_dir": "/var/lib/docker",
            "dh_read_only_mounts": [],
            "dh_write_probe": "ok",
            "dh_write_probe_error": None,
        },
    }


def build_machine_specs_reading(raw_document: dict) -> MachineSpecsReading:
    return TypeAdapter(ReadMachineSpecs.reading_type).validate_python(raw_document)


def test_the_reading_carries_the_normalized_specs_and_the_derived_gpu_fields():
    # Arrange
    raw_document = build_raw_machine_specs()

    # Act
    reading = build_machine_specs_reading(raw_document)

    # Assert
    assert reading.specs["machine_arch"] == "x86_64"
    assert reading.specs["disk_health"]["write_probe"] == "ok"
    assert reading.gpu_count == 2
    assert reading.gpu_model == "NVIDIA H100 80GB HBM3"
    assert reading.gpu_model_count == "NVIDIA H100 80GB HBM3:2"
    assert reading.gpu_uuids == ",".join(H100_UUIDS)


def test_the_reading_equals_what_the_wave_derives_from_the_same_document():
    # Arrange
    raw_document = build_raw_machine_specs()
    wave_specs = _normalize_liumd_document(copy.deepcopy(raw_document))
    wave_gpu_facts = derive_gpu_facts(wave_specs)

    # Act
    reading = build_machine_specs_reading(raw_document)

    # Assert
    assert reading.specs == wave_specs
    assert reading.gpu_details == wave_gpu_facts.gpu_details
    assert (reading.gpu_model, reading.gpu_count, reading.gpu_uuids, reading.gpu_model_count) == (
        wave_gpu_facts.gpu_model,
        wave_gpu_facts.gpu_count,
        wave_gpu_facts.gpu_uuids,
        wave_gpu_facts.gpu_model_count,
    )


def test_a_document_without_the_container_probe_keys_is_a_reading():
    # Arrange
    raw_document = build_raw_machine_specs()

    # Act
    reading = build_machine_specs_reading(raw_document)

    # Assert
    assert {"storage_limit_supported", "storage_limit_test_ms", "sysbox_runtime", "egress_ip"}.isdisjoint(reading.specs)


def test_a_document_with_a_gpu_scrape_error_and_no_gpus_is_a_reading_without_a_model():
    # Arrange
    raw_document = {"gpu_scrape_error": "NVMLError(16)", "data_machine_arch": "x86_64"}

    # Act
    reading = build_machine_specs_reading(raw_document)

    # Assert
    assert reading.specs["gpu_scrape_error"] == "NVMLError(16)"
    assert (reading.gpu_count, reading.gpu_model, reading.gpu_details, reading.gpu_uuids) == (0, None, [], "")


def test_the_raw_document_is_not_changed_by_building_the_reading():
    # Arrange
    raw_document = build_raw_machine_specs()
    snapshot = copy.deepcopy(raw_document)

    # Act
    build_machine_specs_reading(raw_document)

    # Assert
    assert raw_document == snapshot
