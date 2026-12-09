"""The NVML-only probe keeps a card's "reset required" answer as a recovery ask."""

import sys
import types

from miner_jobs.gpu_fault_probe import nvml_recovery_action


class _Field:
    def __init__(self, code: int) -> None:
        self.nvmlReturn = code
        self.value = types.SimpleNamespace(uiVal=0)


def test_a_card_answering_reset_required_asks_for_a_gpu_reset(monkeypatch) -> None:
    fake = types.ModuleType("pynvml")
    fake.NVML_SUCCESS = 0
    fake.NVMLError = RuntimeError
    fake.nvmlDeviceGetFieldValues = lambda handle, fields: [_Field(16)]
    monkeypatch.setitem(sys.modules, "pynvml", fake)

    assert nvml_recovery_action(object()) == 1


def test_an_unsupported_field_stays_unread(monkeypatch) -> None:
    fake = types.ModuleType("pynvml")
    fake.NVML_SUCCESS = 0
    fake.NVMLError = RuntimeError
    fake.nvmlDeviceGetFieldValues = lambda handle, fields: [_Field(3)]
    monkeypatch.setitem(sys.modules, "pynvml", fake)

    try:
        nvml_recovery_action(object())
    except RuntimeError as exc:
        assert exc.args == (3,)
    else:
        raise AssertionError("an unsupported field must raise")
