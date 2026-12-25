"""DAH-5863: NVIDIA GB10 (DGX Spark) is a known model, and its GPU uses the host RAM.

NVML answers Not Supported for a GB10's memory (and its power cap), so the scrape reports the host RAM as its
capacity; every VRAM reading downstream (precheck window, disk-to-VRAM rule, matmul size) then reads that.
"""

from types import SimpleNamespace

import pytest
from incentive.config import BASE_GPU_MAP, MAX_UNRENTED_GPUS_BY_TYPE, RENTAL_PRICES_PER_HOUR
from preflight import utils as preflight_utils
from services.const import GPU_MODEL_RATES
from services.gpu_reference_table import GPU_REFERENCE_TABLE
from services.gpu_precheck import GpuPrecheckError, precheck_gpu_spec
from services.gpu_spec_table import matmul_memory_mb, reference_gpu_model

GB10 = "NVIDIA GB10"
HOST_RAM_BYTES = 121_856 * 1024**2  # a DGX Spark's MemTotal, ~119 GiB of its 128 GB


def test_gb10_is_its_own_model_and_idle_tier():
    assert GPU_MODEL_RATES[GB10] == 0.0
    assert BASE_GPU_MAP[GB10] == "GB10"
    assert MAX_UNRENTED_GPUS_BY_TYPE["GB10"] == {1: 10, 8: 64}
    # the owner's idle rate, below the backend's listing price 0.25
    assert RENTAL_PRICES_PER_HOUR[GB10] == 0.20
    assert GB10 not in GPU_REFERENCE_TABLE
    assert reference_gpu_model(GB10, HOST_RAM_BYTES / 1024**2) == GB10


def test_the_host_ram_reading_passes_the_gb10_precheck_and_half_of_it_does_not():
    precheck_gpu_spec(GB10, HOST_RAM_BYTES // 1024**2)
    with pytest.raises(GpuPrecheckError):
        precheck_gpu_spec(GB10, HOST_RAM_BYTES // 1024**2 // 2)


def test_a_gb10_matmul_leaves_the_host_its_share_of_the_memory():
    assert matmul_memory_mb(GB10, 120_000) == 90_000
    assert matmul_memory_mb("NVIDIA H100 80GB HBM3", 81_559) == 81_559
    assert matmul_memory_mb(GB10, None) is None


class _NotSupported(Exception):
    pass


def _failing_pynvml(error: Exception) -> SimpleNamespace:
    def read(handle):
        raise error

    return SimpleNamespace(nvmlDeviceGetMemoryInfo=read, NVMLError_NotSupported=_NotSupported)


def test_preflight_reads_the_host_ram_for_a_gb10(monkeypatch):
    monkeypatch.setattr(
        preflight_utils.psutil, "virtual_memory", lambda: SimpleNamespace(total=HOST_RAM_BYTES)
    )

    assert preflight_utils._memory_total_mb(_failing_pynvml(_NotSupported()), None, GB10) == 121_856
    assert preflight_utils._memory_total_mb(_failing_pynvml(_NotSupported()), None, "NVIDIA H100 80GB HBM3") == 0


def test_preflight_takes_the_host_ram_only_on_not_supported(monkeypatch):
    """As the machine scrape: another NVML error on a GB10 is no unified-memory answer (review, lio#2111)."""
    monkeypatch.setattr(
        preflight_utils.psutil, "virtual_memory", lambda: SimpleNamespace(total=HOST_RAM_BYTES)
    )

    assert preflight_utils._memory_total_mb(_failing_pynvml(RuntimeError("GPU is lost")), None, GB10) == 0
