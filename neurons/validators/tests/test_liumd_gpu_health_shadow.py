"""The GPU health collection-parity shadow: field statuses, log-only, sampled, off by default."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime

import pytest
import services.task.checks.liumd_gpu_health_shadow as gpu_health_shadow
from services.executor_api_client import LiumdUnavailable
from services.liumd_exec_client import LiumdGpuHealthSnapshot
from services.task.checks.liumd_gpu_health_shadow import (
    LiumdGpuHealthShadowCheck,
    compare_gpu_health,
)
from services.task.pipeline import MemoryHealthRead
from services.task.runner import SSHCommandResult

from core.config import settings
from tests.helpers import build_context_config, build_services, build_state, make_context

REPORT = {
    "status": "ok",
    "flags": [],
    "warnings": [],
    "nvml": {
        "available": True,
        "gpus": [
            {
                "index": 0,
                "uuid": "GPU-1",
                "pci_bus_id": "0000:18:00.0",
                "ecc_uncorrected": 0,
                "remapped_rows": [0, 0, 0, 0],
                "recovery_action": 0,
            },
            {
                "index": 1,
                "uuid": "GPU-2",
                "pci_bus_id": "0000:3B:00.0",
                "ecc_uncorrected": 0,
                "remapped_rows": None,
                "recovery_action": None,
            },
        ],
    },
    "xid_faults": [],
    "xid": {"available": True, "count": 2, "last_ts": 900.5},
    "boot_id": "boot-1",
}

SNAPSHOT = {
    "nvml": {"available": True, "version": "12.4.550.90.07", "driver": "550.90.07", "error": None},
    "gpus": [
        {
            "index": 0,
            "uuid": "GPU-1",
            "model": "NVIDIA H100 80GB HBM3",
            "pci_bus": "0000:18:00.0",
            "ecc": {
                "mode_current": "enabled",
                "mode_pending": "enabled",
                "corrected_volatile": 0,
                "corrected_aggregate": 12,
                "uncorrected_volatile": 0,
                "uncorrected_aggregate": 0,
            },
            "remapped_rows": {"corrected": 0, "uncorrected": 0, "pending": False, "failure": False},
            "recovery_action": 0,
            "temperature_c": 41,
            "clocks_event_reasons": 0,
            "power_draw_w": 70.5,
            "power_limit_w": 700.0,
            "utilization": {"gpu_percent": 0, "memory_percent": 0},
            "pcie": {"link_width": 16, "link_speed": 26250},
            "nvlink_active_links": 18,
        },
        {
            "index": 1,
            "uuid": "GPU-2",
            "model": "NVIDIA A10",
            "pci_bus": "0000:3B:00.0",
            "ecc": {
                "mode_current": "disabled",
                "mode_pending": "disabled",
                "corrected_volatile": 3,
                "corrected_aggregate": 3,
                "uncorrected_volatile": 0,
                "uncorrected_aggregate": 0,
            },
            "remapped_rows": None,
            "recovery_action": None,
            "temperature_c": 55,
            "clocks_event_reasons": 16,
            "power_draw_w": None,
            "power_limit_w": None,
            "utilization": {"gpu_percent": 12, "memory_percent": 3},
            "pcie": {"link_width": 8, "link_speed": 16000},
            "nvlink_active_links": None,
        },
    ],
    "kernel": {
        "boot_id": "boot-1",
        "xid_lines": [
            {
                "timestamp_s": 123.456789,
                "code": 79,
                "pci_bus": "0000:18:00",
                "text": "NVRM: Xid (PCI:0000:18:00): 79, pid=4242",
            },
            {
                "timestamp_s": 900.5,
                "code": 48,
                "pci_bus": "0000:3B:00",
                "text": "NVRM: Xid (PCI:0000:3B:00): 48, pid=4243",
            },
        ],
        "error": None,
    },
}


class _Redis:
    def __init__(self, counter: int = 1):
        self.counter = counter

    async def incr(self, key, ex=None):
        return self.counter


class _CollectClient:
    def __init__(self, answer=None, error: Exception | None = None):
        self.answer = answer
        self.error = error
        self.intents: list[dict] = []

    async def collect_gpu_health(self, ssh, intent):
        self.intents.append(intent)
        if self.error is not None:
            raise self.error
        return self.answer


def _answer(snapshot=None) -> LiumdGpuHealthSnapshot:
    return LiumdGpuHealthSnapshot(
        nonce="0123456789abcdef0123456789abcdef",
        executor_uuid="executor-123",
        collected_at=1_800_000_000,
        elapsed_ms=12,
        snapshot=json.loads(json.dumps(snapshot or SNAPSHOT)),
        build_sha="abc1234",
        round_trip_ms=420,
    )


def _memory_read(report=None) -> MemoryHealthRead:
    now = datetime.now(UTC)
    return MemoryHealthRead(
        run=SSHCommandResult(
            command="python -I - --nvml-only",
            command_id="cid",
            exit_code=0,
            stdout="{}",
            stderr="",
            duration_ms=1200,
            started_at=now,
            finished_at=now,
            success=True,
        ),
        report=json.loads(json.dumps(REPORT if report is None else report)),
    )


def _context(*, redis=None, memory_health="default"):
    return make_context(
        services=build_services(redis=redis or _Redis()),
        config=build_context_config(validator_keypair=object()),
        state=build_state(
            memory_health=_memory_read() if memory_health == "default" else memory_health,
        ),
    )


@pytest.fixture(autouse=True)
def _flags(monkeypatch):
    monkeypatch.setattr(settings, "LIUMD_GPU_HEALTH_SHADOW_ENABLED", True)
    monkeypatch.setattr(settings, "LIUMD_GPU_HEALTH_SHADOW_EVERY_N_CYCLES", 1)
    monkeypatch.setattr(settings, "LIUMD_GPU_HEALTH_TIMEOUT_SECONDS", 90)


@pytest.fixture
def client(monkeypatch):
    fake = _CollectClient(_answer())
    monkeypatch.setattr(gpu_health_shadow, "_collect_client", lambda ctx, timeout_s: fake)
    return fake


def _records(caplog) -> list[dict]:
    return [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == gpu_health_shadow.__name__ and record.getMessage().startswith("{")
    ]


@pytest.mark.asyncio
async def test_every_parity_field_matches_and_one_line_per_field_is_logged(caplog, client):
    caplog.set_level(logging.INFO, logger=gpu_health_shadow.__name__)
    result = await LiumdGpuHealthShadowCheck().run(_context())
    assert result.passed is True
    assert result.updates == {}
    records = _records(caplog)
    fields = {record["field"]: record for record in records if "field" in record}
    for name in (
        "index",
        "uuid",
        "pci_bus_id",
        "ecc_uncorrected_volatile",
        "remapped_rows",
        "recovery_action",
    ):
        assert fields[f"gpu.GPU-1.{name}"]["status"] == "match", name
        assert fields[f"gpu.GPU-1.{name}"]["scope"] == "parity", name
    assert fields["gpu.GPU-2.ecc_uncorrected_volatile"]["status"] == "match"
    # the old probe could not read this card's row remap or recovery action either
    assert fields["gpu.GPU-2.remapped_rows"]["status"] == "missing_old"
    assert fields["gpu.GPU-2.recovery_action"]["status"] == "missing_old"
    assert fields["kernel.boot_id"]["status"] == "match"
    assert fields["xid.available"]["status"] == "match"
    assert fields["xid.count"]["status"] == "match"
    assert fields["xid.last_ts"]["status"] == "match"
    # live readings are recorded against the new side only
    assert fields["gpu.GPU-1.temperature_c"]["scope"] == "new"
    assert fields["gpu.GPU-1.temperature_c"]["status"] == "missing_old"
    assert fields["gpu.GPU-1.ecc_corrected_aggregate"]["status"] == "missing_old"
    summary = [record for record in records if "summary" in record][0]
    assert summary["summary"]["parity"]["different"] == 0
    assert summary["summary"]["parity"]["missing_new"] == 0
    assert summary["summary"]["new"]["missing_old"] > 0
    assert summary["derived_old"]["xid_faults"] == []
    assert len([record for record in records if "field" in record]) == len(
        compare_gpu_health(SNAPSHOT, report=REPORT)
    )


@pytest.mark.asyncio
async def test_a_different_counter_is_logged_and_never_fails_the_node(caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger=gpu_health_shadow.__name__)
    changed = json.loads(json.dumps(SNAPSHOT))
    changed["gpus"][0]["ecc"]["uncorrected_volatile"] = 2
    changed["gpus"][0]["remapped_rows"]["pending"] = True
    monkeypatch.setattr(
        gpu_health_shadow, "_collect_client", lambda ctx, timeout_s: _CollectClient(_answer(changed))
    )
    result = await LiumdGpuHealthShadowCheck().run(_context())
    assert result.passed is True
    assert result.updates == {}
    fields = {record["field"]: record for record in _records(caplog) if "field" in record}
    assert fields["gpu.GPU-1.ecc_uncorrected_volatile"]["status"] == "different"
    assert fields["gpu.GPU-1.ecc_uncorrected_volatile"]["old"] == 0
    assert fields["gpu.GPU-1.ecc_uncorrected_volatile"]["new"] == 2
    assert fields["gpu.GPU-1.remapped_rows"]["status"] == "different"
    assert fields["gpu.GPU-1.remapped_rows"]["new"] == [0, 0, True, False]


def test_missing_sides_get_their_own_status():
    # the new side lacks a card the old read listed
    snapshot = json.loads(json.dumps(SNAPSHOT))
    snapshot["gpus"] = snapshot["gpus"][:1]
    report = json.loads(json.dumps(REPORT))
    report["nvml"]["gpus"][0]["ecc_uncorrected"] = 1
    report["boot_id"] = None
    comparisons = compare_gpu_health(snapshot, report=report)
    by_field = {comparison.field: comparison for comparison in comparisons}
    assert by_field["gpu.GPU-2.ecc_uncorrected_volatile"].status == "missing_new"
    assert by_field["gpu.GPU-2.pci_bus_id"].status == "missing_new"
    assert by_field["gpu.GPU-1.ecc_uncorrected_volatile"].status == "different"
    assert by_field["kernel.boot_id"].status == "missing_old"
    # a card the old read did not list is missing_old for parity, new-only for the live readings
    report["nvml"]["gpus"] = report["nvml"]["gpus"][:1]
    by_field = {c.field: c for c in compare_gpu_health(SNAPSHOT, report=report)}
    assert by_field["gpu.GPU-2.uuid"].status == "missing_old"
    assert by_field["gpu.GPU-2.uuid"].scope == "parity"
    assert by_field["gpu.GPU-2.temperature_c"].scope == "new"


def test_a_read_without_xid_lines_compares_last_ts_as_zero():
    snapshot = json.loads(json.dumps(SNAPSHOT))
    snapshot["kernel"]["xid_lines"] = []
    report = json.loads(json.dumps(REPORT))
    report["xid"]["count"] = 0
    report["xid"]["last_ts"] = 0.0
    by_field = {c.field: c for c in compare_gpu_health(snapshot, report=report)}
    assert by_field["xid.count"].status == "match"
    assert by_field["xid.last_ts"].status == "match"


def test_an_unreadable_kernel_log_is_compared_as_unavailable():
    snapshot = json.loads(json.dumps(SNAPSHOT))
    snapshot["kernel"]["error"] = "/dev/kmsg: Permission denied"
    snapshot["kernel"]["xid_lines"] = []
    by_field = {c.field: c for c in compare_gpu_health(snapshot, report=REPORT)}
    assert by_field["xid.available"].status == "different"
    assert by_field["xid.count"].status == "missing_new"


@pytest.mark.asyncio
async def test_the_collect_carries_the_gpu_health_domain_and_a_bounded_deadline(client):
    await LiumdGpuHealthShadowCheck().run(_context())
    [intent] = client.intents
    assert intent["domain"] == "gpu_health"
    assert intent["schema"] == "lium.collect/1"
    assert intent["deadline_s"] == 60
    assert len(intent["nonce"]) == 32
    assert intent["executor_uuid"] == "executor-123"


@pytest.mark.asyncio
async def test_no_memory_read_logs_a_skip_and_never_fails(caplog, client):
    caplog.set_level(logging.INFO, logger=gpu_health_shadow.__name__)
    result = await LiumdGpuHealthShadowCheck().run(_context(memory_health=None))
    assert result.passed is True
    assert result.updates == {}
    assert _records(caplog) == []
    assert client.intents == []


@pytest.mark.asyncio
async def test_an_unavailable_collect_is_a_skip_not_a_failure(caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger=gpu_health_shadow.__name__)
    failing = _CollectClient(error=LiumdUnavailable("timeout", "no exit status within 90s"))
    monkeypatch.setattr(gpu_health_shadow, "_collect_client", lambda ctx, timeout_s: failing)
    result = await LiumdGpuHealthShadowCheck().run(_context())
    assert result.passed is True
    assert result.updates == {}
    assert _records(caplog) == []


@pytest.mark.asyncio
async def test_an_unsampled_cycle_makes_no_record(caplog, client, monkeypatch):
    caplog.set_level(logging.INFO, logger=gpu_health_shadow.__name__)
    monkeypatch.setattr(settings, "LIUMD_GPU_HEALTH_SHADOW_EVERY_N_CYCLES", 4)
    result = await LiumdGpuHealthShadowCheck().run(_context(redis=_Redis(counter=3)))
    assert result.passed is True
    assert _records(caplog) == []
    assert client.intents == []


def test_the_flag_is_the_only_gate(monkeypatch):
    from services.task.pipeline_factory import _gpu_health_shadow_checks

    monkeypatch.setattr(settings, "LIUMD_GPU_HEALTH_SHADOW_ENABLED", False)
    assert _gpu_health_shadow_checks() == []
    monkeypatch.setattr(settings, "LIUMD_GPU_HEALTH_SHADOW_ENABLED", True)
    assert len(_gpu_health_shadow_checks()) == 1


def test_the_sample_sits_after_the_cycle_read_and_before_the_rented_halt(monkeypatch):
    from neurons.validators.src.services.task.pipeline_factory import PipelineFactory

    monkeypatch.setattr(settings, "LIUMD_GPU_HEALTH_SHADOW_ENABLED", True)
    names = [type(check).__name__ for check in PipelineFactory.build_checks()]
    assert (
        names.index("GpuMemoryHealthCheck")
        < names.index("LiumdGpuHealthShadowCheck")
        < names.index("TenantEnforcementCheck")
    )
