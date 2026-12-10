"""DAH-8032: the GPU health reading, parsed from what liumd's `read_gpu_health/1` answers."""

import json
from pathlib import Path

from pydantic import TypeAdapter
from scheduler.commands.gpu_health import (
    EccHealthReading,
    GpuHealthNvmlReading,
    GpuHealthReading,
    KernelHealthReading,
    PcieReading,
    ReadGpuHealth,
    RemappedRowsReading,
    UsageReading,
    XidLineReading,
)

# printed by liumd from its own fixture (`liumd-facts/tests/fixtures/gpu_health`): two cards and two Xid lines
GPU_HEALTH_SAMPLE_PATH = Path(__file__).parent / "fixtures" / "liumd_read_gpu_health.json"
BOOT_ID = "11111111-2222-3333-4444-555555555555"
# what liumd answered on a host without the driver library and without a readable kernel log
NO_DRIVER_WIRE = {
    "nvml": {
        "available": False,
        "version": None,
        "driver": None,
        "error": "libnvidia-ml.so: libnvidia-ml.so: cannot open shared object file: No such file or directory",
    },
    "gpus": [],
    "kernel": {
        "boot_id": "05980041-91d8-41b0-9adf-5c5608508196",
        "xid_lines": [],
        "error": "/dev/kmsg: No such file or directory (os error 2)",
    },
    "raw": {
        "gpus": [],
        "kernel": {
            "boot_id": "05980041-91d8-41b0-9adf-5c5608508196",
            "error": "/dev/kmsg: No such file or directory (os error 2)",
            "xid_lines": [],
        },
        "nvml": {
            "available": False,
            "driver": None,
            "error": "libnvidia-ml.so: libnvidia-ml.so: cannot open shared object file: No such file or directory",
            "version": None,
        },
    },
}


def build_gpu_health_wire() -> dict:
    return json.loads(GPU_HEALTH_SAMPLE_PATH.read_text())


def build_gpu_health_reading(wire: dict) -> GpuHealthReading:
    return TypeAdapter(ReadGpuHealth.reading_type).validate_python(wire)


def test_the_sample_is_read_with_its_cards_and_its_kernel_block():
    # Arrange
    wire = build_gpu_health_wire()

    # Act
    reading = build_gpu_health_reading(wire)

    # Assert
    assert reading.nvml == GpuHealthNvmlReading(
        available=True, version="12.4.550.90.07", driver="550.90.07", error=None
    )
    first_card, second_card = reading.gpus
    assert first_card.index == 0
    assert first_card.uuid == "GPU-11111111-1111-1111-1111-111111111111"
    assert first_card.model == "NVIDIA H100 80GB HBM3"
    assert first_card.pci_bus == "0000:18:00.0"
    assert first_card.ecc == EccHealthReading(
        mode_current="enabled",
        mode_pending="enabled",
        corrected_volatile=0,
        corrected_aggregate=12,
        uncorrected_volatile=0,
        uncorrected_aggregate=0,
    )
    assert first_card.remapped_rows == RemappedRowsReading(corrected=0, uncorrected=0, pending=False, failure=False)
    assert first_card.recovery_action == 0
    assert first_card.temperature_c == 41
    assert first_card.clocks_event_reasons == 0
    assert first_card.power_draw_w == 70.5
    assert first_card.power_limit_w == 700.0
    assert first_card.utilization == UsageReading(gpu_percent=0, memory_percent=0)
    assert first_card.pcie == PcieReading(link_width=16, link_speed=26250)
    assert first_card.nvlink_active_links == 18
    assert second_card.remapped_rows is None
    assert second_card.recovery_action is None
    assert second_card.power_draw_w is None
    assert second_card.nvlink_active_links is None
    assert reading.kernel == KernelHealthReading(
        boot_id=BOOT_ID,
        xid_lines=(
            XidLineReading(
                timestamp_s=123.456789,
                code=79,
                pci_bus="0000:18:00",
                text="NVRM: Xid (PCI:0000:18:00): 79, pid=4242, name=python3",
            ),
            XidLineReading(
                timestamp_s=900.5,
                code=48,
                pci_bus="0000:3B:00",
                text="NVRM: Xid (PCI:0000:3B:00): 48, pid=4243, name=python3",
            ),
        ),
        error=None,
    )
    assert reading.raw == wire["raw"]


def test_a_host_without_the_driver_library_is_read_with_its_errors_and_no_cards():
    # Act
    reading = build_gpu_health_reading(NO_DRIVER_WIRE)

    # Assert
    assert reading.nvml.available is False
    assert reading.nvml.error.startswith("libnvidia-ml.so")
    assert reading.gpus == ()
    assert reading.kernel.xid_lines == ()
    assert reading.kernel.error == "/dev/kmsg: No such file or directory (os error 2)"
