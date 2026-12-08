"""The host collection-parity shadow: field statuses, log-only, sampled, off by default."""

from __future__ import annotations

import json
import logging

import pytest
import services.task.checks.liumd_snapshot_shadow as snapshot_shadow
from services.gpu_spec_table import classify_gpu_model
from services.task.checks.liumd_snapshot_shadow import (
    LiumdSnapshotShadowCheck,
    compare_host_snapshot,
)

from core.config import settings
from tests.helpers import build_context_config, build_services, build_state, make_context

_MODEL = "NVIDIA H100 80GB HBM3"
_VRAM = 81559
_CLASSIFIED = classify_gpu_model(_MODEL, _VRAM)

SNAPSHOT = {
    "cpu": {
        "model": "Intel(R) Xeon(R) Platinum 8480C",
        "threads": 16,
        "sockets": 1,
        "present_threads": 16,
    },
    "memory": {"total_bytes": 137438953472},
    "disks": [{"path": "/", "total_bytes": 1073741824000}],
    "os": {
        "description": "Ubuntu 22.04.4 LTS",
        "kernel": "5.15.0-118-generic",
        "arch": "x86_64",
    },
    "drivers": {"nvidia": "550.90.07", "cuda_driver": 12040},
    "tdx": {"cpu_supported": True},
    "gpus": [
        {
            "index": 0,
            "uuid": "GPU-1",
            "model": _MODEL,
            "vram_mb": _VRAM,
            "pci_bus": "0000:18:00.0",
            "serial": None,
            "minor": 0,
        },
        {
            "index": 1,
            "uuid": "GPU-2",
            "model": _MODEL,
            "vram_mb": _VRAM,
            "pci_bus": "0000:3B:00.0",
            "serial": None,
            "minor": 1,
        },
    ],
    "nvml": {"version": "12.4.550.90.07"},
    "ssh_host_keys": [{"key_type": "ssh-ed25519"}],
    "kernel_gpu_view": {"uuids": ["GPU-1", "GPU-2"]},
    "dmi": {"product_uuid": "01234567-89ab-cdef-0123-456789abcdef"},
}

SPECS = {
    "gpu": {"count": 2, "driver": "550.90.07", "cuda_driver": 12040},
    "cpu": {"model": "Intel(R) Xeon(R) Platinum 8480C", "count": 16},
    "ram": {"total": 134217728.0},
    "hard_disk": {"total": 1048576000.0},
    "os": "Ubuntu 22.04.4 LTS",
    "kernel": "5.15.0-118-generic",
    "machine_arch": "x86_64",
    "tdx_host_supported": True,
}
GPU_DETAILS = [
    {"uuid": "GPU-1", "name": _CLASSIFIED, "capacity": _VRAM},
    {"uuid": "GPU-2", "name": _CLASSIFIED, "capacity": _VRAM},
]
GPU_IDENTITY = {
    "cards": [
        {
            "uuid": "GPU-1",
            "pci": "0000:18:00.0",
            "minor": 0,
            "sources": {"proc": {"uuid": "GPU-1"}},
        },
        {
            "uuid": "GPU-2",
            "pci": "0000:3B:00.0",
            "minor": 1,
            "sources": {"proc": {"uuid": "GPU-2"}},
        },
    ]
}


class _Redis:
    def __init__(self, counter: int = 1):
        self.counter = counter

    async def incr(self, key, ex=None):
        return self.counter


def _collected(snapshot=None) -> dict:
    return {
        "snapshot": json.loads(json.dumps(snapshot or SNAPSHOT)),
        "nonce": "0123456789abcdef0123456789abcdef",
        "executor_uuid": "executor-123",
        "collected_at": 1_800_000_000,
        "elapsed_ms": 12,
        "build_sha": "abc1234",
        "round_trip_ms": 900,
    }


def _context(*, redis=None, host_snapshot="default"):
    return make_context(
        services=build_services(redis=redis or _Redis()),
        config=build_context_config(validator_keypair=object()),
        state=build_state(
            specs=SPECS,
            gpu_details=GPU_DETAILS,
            gpu_uuids="GPU-1,GPU-2",
            gpu_count=2,
            gpu_identity=GPU_IDENTITY,
            host_snapshot=_collected() if host_snapshot == "default" else host_snapshot,
        ),
    )


@pytest.fixture(autouse=True)
def _flags(monkeypatch):
    monkeypatch.setattr(settings, "LIUMD_SNAPSHOT_SHADOW_ENABLED", True)
    monkeypatch.setattr(settings, "LIUMD_SNAPSHOT_SHADOW_EVERY_N_CYCLES", 1)
    monkeypatch.setattr(settings, "LIUMD_SNAPSHOT_TIMEOUT_SECONDS", 90)


def _records(caplog) -> list[dict]:
    return [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == snapshot_shadow.__name__ and record.getMessage().startswith("{")
    ]


@pytest.mark.asyncio
async def test_every_parity_field_matches_and_one_line_per_field_is_logged(caplog):
    caplog.set_level(logging.INFO, logger=snapshot_shadow.__name__)
    result = await LiumdSnapshotShadowCheck().run(_context())
    assert result.passed is True
    assert result.updates == {}
    records = _records(caplog)
    fields = {record["field"]: record for record in records if "field" in record}
    assert fields["gpu_count"]["status"] == "match"
    assert fields["gpu_uuids"]["status"] == "match"
    assert fields["gpu_details.GPU-1.name"]["status"] == "match"
    assert fields["gpu_details.GPU-1.capacity"]["status"] == "match"
    assert fields["gpu_details.GPU-1.pci"]["status"] == "match"
    assert fields["specs.cpu.model"]["status"] == "match"
    assert fields["specs.ram.total"]["status"] == "match"
    assert fields["specs.hard_disk.total"]["status"] == "match"
    assert fields["specs.gpu.driver"]["status"] == "match"
    assert fields["specs.tdx_host_supported"]["status"] == "match"
    assert fields["kernel_gpu_view.uuids"]["status"] == "match"
    summary = [record for record in records if "summary" in record][0]
    assert summary["summary"]["parity"]["different"] == 0
    assert summary["summary"]["parity"]["missing_new"] == 0


@pytest.mark.asyncio
async def test_a_different_value_is_logged_and_never_fails_the_node(caplog):
    caplog.set_level(logging.INFO, logger=snapshot_shadow.__name__)
    changed = json.loads(json.dumps(SNAPSHOT))
    changed["gpus"][0]["vram_mb"] = 80000
    changed["gpus"][0]["model"] = "NVIDIA A10"
    result = await LiumdSnapshotShadowCheck().run(_context(host_snapshot=_collected(changed)))
    assert result.passed is True
    fields = {record["field"]: record for record in _records(caplog) if "field" in record}
    assert fields["gpu_details.GPU-1.capacity"]["status"] == "different"
    assert fields["gpu_details.GPU-1.capacity"]["old"] == _VRAM
    assert fields["gpu_details.GPU-1.capacity"]["new"] == 80000
    assert fields["gpu_details.GPU-1.name"]["status"] == "different"


def test_missing_sides_get_their_own_status_and_new_facts_are_marked_new():
    changed = json.loads(json.dumps(SNAPSHOT))
    changed["gpus"] = changed["gpus"][:1]
    comparisons = compare_host_snapshot(
        changed,
        specs={**SPECS, "tdx_host_supported": None},
        gpu_details=GPU_DETAILS,
        gpu_uuids="GPU-1,GPU-2",
        gpu_count=2,
        gpu_identity=GPU_IDENTITY,
    )
    by_field = {comparison.field: comparison for comparison in comparisons}
    assert by_field["gpu_details.GPU-2.capacity"].status == "missing_new"
    assert by_field["gpu_uuids"].status == "different"
    assert by_field["specs.tdx_host_supported"].status == "missing_old"
    assert by_field["dmi.product_uuid"].scope == "new"
    assert by_field["dmi.product_uuid"].status == "missing_old"
    assert by_field["nvml.version"].scope == "new"
    assert by_field["nvml.version"].status == "missing_old"
    assert by_field["ssh_host_keys.count"].scope == "new"


@pytest.mark.asyncio
async def test_no_snapshot_logs_a_skip_and_never_fails():
    result = await LiumdSnapshotShadowCheck().run(_context(host_snapshot=None))
    assert result.passed is True
    assert result.updates == {}


@pytest.mark.asyncio
async def test_an_unsampled_cycle_makes_no_record(caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger=snapshot_shadow.__name__)
    monkeypatch.setattr(settings, "LIUMD_SNAPSHOT_SHADOW_EVERY_N_CYCLES", 4)
    result = await LiumdSnapshotShadowCheck().run(_context(redis=_Redis(counter=3)))
    assert result.passed is True
    assert _records(caplog) == []


def test_the_flag_is_the_only_gate(monkeypatch):
    from services.task.pipeline_factory import _snapshot_shadow_checks

    monkeypatch.setattr(settings, "LIUMD_SNAPSHOT_SHADOW_ENABLED", False)
    assert _snapshot_shadow_checks() == []
    monkeypatch.setattr(settings, "LIUMD_SNAPSHOT_SHADOW_ENABLED", True)
    assert len(_snapshot_shadow_checks()) == 1
