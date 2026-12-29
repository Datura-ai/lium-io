"""The NVML-only probe keeps a card's "reset required" answer as a recovery ask."""

import sys
import types

import pytest

from miner_jobs.gpu_fault_probe import nvml_recovery_action


class _Field:
    def __init__(self, code: int) -> None:
        self.nvmlReturn = code
        self.value = types.SimpleNamespace(uiVal=0)


class _Error(RuntimeError):
    def __init__(self, value: int) -> None:
        super().__init__(value)
        self.value = value


def _fake_nvml(monkeypatch, read) -> None:
    fake = types.ModuleType("pynvml")
    fake.NVML_SUCCESS = 0
    fake.NVMLError = _Error
    fake.nvmlDeviceGetFieldValues = read
    monkeypatch.setitem(sys.modules, "pynvml", fake)


def test_a_card_answering_reset_required_asks_for_a_gpu_reset(monkeypatch) -> None:
    _fake_nvml(monkeypatch, lambda handle, fields: [_Field(16)])

    assert nvml_recovery_action(object()) == 1


def test_a_call_answering_reset_required_asks_for_a_gpu_reset(monkeypatch) -> None:
    def read(handle, fields):
        raise _Error(16)

    _fake_nvml(monkeypatch, read)

    assert nvml_recovery_action(object()) == 1


def test_an_unsupported_field_stays_unread(monkeypatch) -> None:
    _fake_nvml(monkeypatch, lambda handle, fields: [_Field(3)])

    with pytest.raises(_Error) as raised:
        nvml_recovery_action(object())
    assert raised.value.value == 3
