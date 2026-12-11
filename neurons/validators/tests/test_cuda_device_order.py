"""Both sides of the matmul key list the GPUs in one order.

The validator lists GPU uuids in NVML (PCI bus) order, while libdmcompverify rebuilds them in CUDA's device order. CUDA's
default order can rank identical cards differently, which gives a different key. So every process that loads the .so to
decrypt runs with CUDA_DEVICE_ORDER=PCI_BUS_ID, whatever the host had set.
"""

import importlib
import importlib.util
import os

import pytest

from services import executor_payload


@pytest.fixture
def host_order(monkeypatch):
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")  # CUDA's default, spelled out


def test_the_preflight_matmul_check_runs_cuda_in_pci_bus_order(host_order):
    import preflight.checks.matrix_check as matrix_check

    importlib.reload(matrix_check)

    assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


def test_the_executor_decrypt_script_runs_cuda_in_pci_bus_order(host_order):
    script = executor_payload.PAYLOAD_DIR / "decrypt_challenge.py"
    spec = importlib.util.spec_from_file_location("decrypt_challenge_under_test", script)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))

    assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
