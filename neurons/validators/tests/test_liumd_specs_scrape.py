"""DAH-4689: the liumd machine-scrape document is the only machine scrape."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from helpers import build_context_config, build_services, build_state, make_context
from services.liumd_exec_client import LiumdRefusal
from services.executor_api_client import LiumdAnswer, LiumdUnavailable
from services.executor_rollout import ROLLOUT_FAILURE_REASONS
from services.nvidia_devices import KernelGpuView
from services.task import liumd_facts
from services.task.checks import gpu_identity, machine_spec_scrape
from services.task.checks.machine_spec_scrape import MachineSpecScrapeCheck, normalize_liumd_specs
from services.task.messages import MachineSpecMessages as Msg
from protocol.vc_protocol.validator_requests import ValidationEvent
from test_machine_spec_scrape_check import (
    FERNET_TOKEN,
    RAW_SPECS,
    DummySSHCommandRunner,
    DummySSHService,
    make_command_result,
)

LIUMD_SPECS = {
    "gpu": {
        "count": 2,
        "details": [
            {"name": "NVIDIA A10", "uuid": "GPU-1", "capacity": 24576},
            {"name": "NVIDIA A10", "uuid": "GPU-2", "capacity": 24576},
        ],
    },
    "gpu_identity": {
        "cards": [
            {
                "index": 0,
                "uuid": "GPU-1",
                "pci": "0000:31:00.0",
                "model": "NVIDIA A10",
                "vram_mb": 24576,
                "driver": "595.112.07",
                "dev_node_present": True,
                "minor": 0,
                "sources": {
                    "nvml": {
                        "status": "agree",
                        "uuid": "GPU-1",
                        "pci": "0000:31:00.0",
                        "model": "NVIDIA A10",
                        "vram_mb": 24576,
                        "error": None,
                    },
                    "proc": {
                        "status": "ok",
                        "uuid": "GPU-1",
                        "pci": "0000:31:00.0",
                        "model": "NVIDIA A10",
                        "irq": "0",
                    },
                    "sysfs": {
                        "status": "ok",
                        "vendor": "0x10de",
                        "device": "0x2236",
                        "class": None,
                        "subsystem_vendor": "0x10de",
                        "subsystem_device": "0x145f",
                        "link_speed": "16.0 GT/s PCIe",
                        "link_width": "16",
                    },
                },
                "mismatches": [],
            },
            {
                "index": 1,
                "uuid": "GPU-2",
                "pci": "0000:32:00.0",
                "model": "NVIDIA A10",
                "vram_mb": 24576,
                "driver": "595.112.07",
                "dev_node_present": True,
                "minor": 1,
                "sources": {
                    "nvml": {
                        "status": "agree",
                        "uuid": "GPU-2",
                        "pci": "0000:32:00.0",
                        "model": "NVIDIA A10",
                        "vram_mb": 24576,
                        "error": None,
                    },
                    "proc": {
                        "status": "ok",
                        "uuid": "GPU-2",
                        "pci": "0000:32:00.0",
                        "model": "NVIDIA A10",
                        "irq": "0",
                    },
                    "sysfs": {
                        "status": "ok",
                        "vendor": "0x10de",
                        "device": "0x2236",
                        "class": None,
                        "subsystem_vendor": "0x10de",
                        "subsystem_device": "0x145f",
                        "link_speed": "16.0 GT/s PCIe",
                        "link_width": "16",
                    },
                },
                "mismatches": [],
            },
        ],
        "nvidia_module_present": True,
        "proc_driver_present": True,
    },
    "gpu_processes": [],
    "sysbox_runtime": True,
    "storage_limit_supported": True,
    "vloopback_check": {"verdict": "supported"},
}


def _answer(specs):
    return LiumdAnswer(
        nonce="nonce",
        executor_uuid="executor-123",
        executor_version="liumd/0.1.0",
        elapsed_ms=10,
        deadline_hit=False,
        steps={},
        round_trip_ms=20,
        specs=specs,
    )


def _ctx(runner, *, ssh=None, **config):
    return make_context(
        ssh=ssh,
        services=build_services(ssh=DummySSHService(decrypted_data=RAW_SPECS)),
        config=build_context_config(
            machine_scrape_source="scrape source",
            machine_scrape_filename="scrape.sh",
            obfuscation_keys={},
            **config,
        ),
        state=build_state(remote_dir="/remote"),
        runner=runner,
        encrypt_key="test-encrypt-key",
    )


def _start_reading(monkeypatch, result):
    async def done():
        return result

    task = asyncio.ensure_future(done())
    calls = []

    def start(ctx):
        calls.append(ctx)
        return task

    monkeypatch.setattr(liumd_facts, "start_liumd_facts", start)
    return calls


def _liumd_on(monkeypatch):
    monkeypatch.setattr(machine_spec_scrape.settings, "DRY_RUN", False)


@pytest.mark.asyncio
async def test_the_liumd_document_replaces_the_python_scrape(monkeypatch):
    _liumd_on(monkeypatch)
    start = _start_reading(monkeypatch, _answer(LIUMD_SPECS))
    runner = DummySSHCommandRunner(result=make_command_result(success=False))

    result = await MachineSpecScrapeCheck().run(_ctx(runner))

    assert result.passed is True
    assert result.event.reason_code == Msg.SCRAPE_OK.reason
    assert result.event.what_we_saw["delivery"] == "liumd"
    state = result.updates["state"]
    assert state.specs["gpu"]["count"] == 2
    assert state.gpu_count == 2
    assert [detail["uuid"] for detail in state.gpu_details] == ["GPU-1", "GPU-2"]
    assert "vloopback_check" not in state.specs
    assert len(start) == 1
    assert runner.calls == []


@pytest.mark.asyncio
async def test_a_passed_scrape_remembers_the_node_it_read(monkeypatch):
    _liumd_on(monkeypatch)
    _start_reading(monkeypatch, _answer({**copy.deepcopy(LIUMD_SPECS), "boot_id": "boot-1"}))
    ctx = _ctx(DummySSHCommandRunner(result=make_command_result(success=False)))

    result = await MachineSpecScrapeCheck().run(ctx)

    assert result.passed
    (node, state), = ctx.services.node_states.by_node.items()
    assert node == f"{ctx.miner_hotkey}:{ctx.executor.uuid}"
    assert (state.gpu_uuids, state.boot_id) == ("GPU-1,GPU-2", "boot-1")
    assert state.port_setup.startswith(f"{ctx.executor.address}|")


@pytest.mark.asyncio
async def test_a_failed_scrape_leaves_the_remembered_node_as_it_was(monkeypatch):
    _liumd_on(monkeypatch)
    _start_reading(monkeypatch, LiumdUnavailable("timeout"))
    ctx = _ctx(DummySSHCommandRunner(result=make_command_result(success=False)))
    node = f"{ctx.miner_hotkey}:{ctx.executor.uuid}"
    ctx.services.node_states.remember(node, gpu_uuids="GPU-1", port_setup="ports", boot_id="boot-1")
    remembered = dict(ctx.services.node_states.by_node)

    result = await MachineSpecScrapeCheck().run(ctx)

    assert not result.passed
    assert ctx.services.node_states.by_node == remembered


@pytest.mark.asyncio
async def test_the_raw_a10_name_survives_for_the_native_challenge(monkeypatch):
    _liumd_on(monkeypatch)
    _start_reading(monkeypatch, _answer(LIUMD_SPECS))
    runner = DummySSHCommandRunner(result=make_command_result(success=False))

    result = await MachineSpecScrapeCheck().run(_ctx(runner))

    assert result.passed is True
    state = result.updates["state"]
    assert state.specs["gpu"]["details"][0]["name"] == "NVIDIA A10"
    assert state.gpu_details[0]["name"] == "NVIDIA A10 Tensor Core GPU"
    assert state.gpu_model == "NVIDIA A10 Tensor Core GPU"
    assert state.gpu_model_count == "NVIDIA A10 Tensor Core GPU:2"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "forged",
    [
        # DAH-3698: PortConnectivityCheck's marker; a provider-sent one would bypass the split-remainder port gate
        {"port_verify_first_miss": True},
        # the validator's own kernel read: a document that carries it would stand in when that read fails or is skipped
        {"kernel_gpu_uuids": ["GPU-forged"], "kernel_gpu_uuids_last_seen": ["GPU-forged"]},
        # the disk check's split sizing must not reach the listing from the provider
        {"split_disk": {"listable_split_count": 8}},
    ],
)
async def test_a_provider_reported_validator_owned_key_is_dropped(monkeypatch, forged):
    _liumd_on(monkeypatch)
    _start_reading(monkeypatch, _answer({**copy.deepcopy(LIUMD_SPECS), **forged}))
    runner = DummySSHCommandRunner(result=make_command_result(success=False))

    result = await MachineSpecScrapeCheck().run(_ctx(runner))

    assert result.passed is True
    assert not forged.keys() & result.updates["state"].specs.keys()


@pytest.mark.asyncio
async def test_a_provider_reported_host_power_limit_is_dropped(monkeypatch):
    # DAH-5302: power_host_limit is GpuPowerLimitCheck's, written only under our Pearl cap
    _liumd_on(monkeypatch)
    specs = copy.deepcopy(LIUMD_SPECS)
    for detail in specs["gpu"]["details"]:
        detail["power_host_limit"] = 999
    _start_reading(monkeypatch, _answer(specs))
    runner = DummySSHCommandRunner(result=make_command_result(success=False))

    result = await MachineSpecScrapeCheck().run(_ctx(runner))

    details = result.updates["state"].specs["gpu"]["details"]
    assert details and all("power_host_limit" not in detail for detail in details)


@pytest.mark.parametrize(
    ("outcome", "reason"),
    [
        (None, "no_early_read"),
        (LiumdUnavailable("not_supported", "exit 127: no liumd on this host"), "not_supported"),
        (_answer({}), "malformed"),
        (_answer({"cpu": {}}), "malformed"),
    ],
    ids=["no-early-read", "not-supported", "empty-specs", "no-gpu-key"],
)
@pytest.mark.asyncio
async def test_an_unusable_liumd_document_fails_the_scrape(monkeypatch, outcome, reason):
    _liumd_on(monkeypatch)
    start = _start_reading(monkeypatch, outcome)
    runner = DummySSHCommandRunner(result=make_command_result(success=True, stdout=FERNET_TOKEN))

    result = await MachineSpecScrapeCheck().run(_ctx(runner))

    assert result.passed is False
    assert result.event.what_we_saw["delivery"] == "liumd"
    assert result.event.what_we_saw["liumd_reason"] == reason
    assert runner.calls == []
    assert len(start) == 1


@pytest.mark.asyncio
async def test_a_failed_liumd_read_fails_the_scrape(monkeypatch):
    _liumd_on(monkeypatch)
    _start_reading(monkeypatch, LiumdUnavailable("binary_refresh_failed", "curl exit None"))
    runner = DummySSHCommandRunner(result=make_command_result(success=False))

    result = await MachineSpecScrapeCheck().run(_ctx(runner))

    assert result.passed is False
    assert result.event.what_we_saw["delivery"] == "liumd"
    assert result.event.what_we_saw["liumd_reason"] == "binary_refresh_failed"
    assert runner.calls == []


@pytest.mark.asyncio
async def test_a_liumd_refusal_keeps_its_error_and_detail(monkeypatch):
    _liumd_on(monkeypatch)
    refusal = LiumdRefusal(
        exit_status=3, error="docker_unavailable", detail="cannot reach the docker daemon",
        echoed=True, round_trip_ms=15,
    )
    _start_reading(monkeypatch, refusal)
    runner = DummySSHCommandRunner(result=make_command_result(success=True, stdout=FERNET_TOKEN))

    result = await MachineSpecScrapeCheck().run(_ctx(runner))

    assert result.passed is False
    assert result.event.what_we_saw["liumd_reason"] == "docker_unavailable"
    assert result.event.what_we_saw["detail"] == "cannot reach the docker daemon"


@pytest.mark.asyncio
async def test_a_busy_host_gets_its_own_code_not_a_host_failure(monkeypatch):
    _liumd_on(monkeypatch)
    refusal = LiumdRefusal(
        exit_status=5, error="busy", detail="another verify is running on this host",
        echoed=True, round_trip_ms=15,
    )
    _start_reading(monkeypatch, refusal)
    runner = DummySSHCommandRunner(result=make_command_result(success=True, stdout=FERNET_TOKEN))

    result = await MachineSpecScrapeCheck().run(_ctx(runner))

    assert result.passed is False
    assert result.event.reason_code == "SCRAPE_HOST_BUSY"
    assert result.event.reason_code in ROLLOUT_FAILURE_REASONS


@pytest.mark.asyncio
async def test_a_slow_liumd_read_fails_with_timeout(monkeypatch):
    _liumd_on(monkeypatch)

    async def slow():
        await asyncio.sleep(5)
        return _answer(LIUMD_SPECS)

    task = asyncio.ensure_future(slow())
    monkeypatch.setattr(liumd_facts, "start_liumd_facts", lambda ctx: task)
    runner = DummySSHCommandRunner(result=make_command_result(success=True, stdout=FERNET_TOKEN))

    result = await MachineSpecScrapeCheck().run(_ctx(runner, machine_scrape_timeout=1))

    assert result.passed is False
    assert result.event.what_we_saw["liumd_reason"] == "timeout"
    assert runner.calls == []


@pytest.mark.asyncio
async def test_an_unexpected_liumd_read_error_fails_the_scrape(monkeypatch):
    _liumd_on(monkeypatch)

    async def boom():
        raise RuntimeError("read bug")

    task = asyncio.ensure_future(boom())
    monkeypatch.setattr(liumd_facts, "start_liumd_facts", lambda ctx: task)
    runner = DummySSHCommandRunner(result=make_command_result(success=True, stdout=FERNET_TOKEN))

    result = await MachineSpecScrapeCheck().run(_ctx(runner))

    assert result.passed is False
    assert result.event.what_we_saw["liumd_reason"] == "error"
    assert runner.calls == []


@pytest.mark.asyncio
async def test_a_liumd_document_without_gpus_keeps_the_scrape_failure_handling(monkeypatch):
    _liumd_on(monkeypatch)
    _start_reading(monkeypatch, _answer({"gpu": {"count": 0, "details": []}}))
    runner = DummySSHCommandRunner(result=make_command_result(success=False))
    reset = AsyncMock(return_value=False)
    hold = ValidationEvent(
        event="GPU lost",
        reason_code="GPU_LOST_TEST",
        severity="error",
        impact="held",
        when=datetime.now(UTC),
    )
    loss = AsyncMock(return_value=[hold])
    monkeypatch.setattr(machine_spec_scrape, "missing_gpus_under_reset", reset)
    monkeypatch.setattr(machine_spec_scrape, "_report_rented_gpu_loss", loss)

    result = await MachineSpecScrapeCheck().run(_ctx(runner))

    assert result.passed is False
    assert result.event.reason_code == Msg.SCRAPE_FAILED_NO_GPU.reason
    assert result.event.what_we_saw["delivery"] == "liumd"
    reset.assert_awaited_once()
    loss.assert_awaited_once()
    assert loss.await_args.args[1]["gpu"] == {"count": 0, "details": []}
    assert result.extra_events == [hold]
    assert runner.calls == []


@pytest.mark.asyncio
async def test_a_liumd_document_without_gpus_during_a_renter_reset_is_held(monkeypatch):
    _liumd_on(monkeypatch)
    _start_reading(monkeypatch, _answer({"gpu": {"count": 0, "details": []}}))
    runner = DummySSHCommandRunner(result=make_command_result(success=False))
    loss = AsyncMock(return_value=[])
    monkeypatch.setattr(machine_spec_scrape, "missing_gpus_under_reset", AsyncMock(return_value=True))
    monkeypatch.setattr(machine_spec_scrape, "_report_rented_gpu_loss", loss)

    result = await MachineSpecScrapeCheck().run(_ctx(runner))

    assert result.passed is False
    assert result.event.reason_code == Msg.SCRAPE_GPU_RESET_IN_PROGRESS.reason
    loss.assert_not_awaited()
    assert runner.calls == []


@pytest.mark.asyncio
async def test_a_liumd_nvml_error_is_reported_as_a_driver_failure(monkeypatch):
    _liumd_on(monkeypatch)
    _start_reading(
        monkeypatch,
        _answer({"gpu": {"count": 0, "details": []}, "gpu_scrape_error": "NVMLError(16)"}),
    )
    runner = DummySSHCommandRunner(result=make_command_result(success=False))
    monkeypatch.setattr(machine_spec_scrape, "missing_gpus_under_reset", AsyncMock(return_value=False))
    monkeypatch.setattr(machine_spec_scrape, "_report_rented_gpu_loss", AsyncMock(return_value=[]))

    result = await MachineSpecScrapeCheck().run(_ctx(runner))

    assert result.passed is False
    assert result.event.reason_code == Msg.SCRAPE_FAILED_DRIVER.reason
    assert result.event.what_we_saw["gpu_scrape_error"] == "NVMLError(16)"
    assert runner.calls == []


def test_normalization_maps_the_liumd_contract_without_mutating_the_snapshot():
    raw = {
        "data_gpu": {
            "gpu_count": 1,
            "gpu_details": [
                {
                    "gpu.name": "NVIDIA A10",
                    "gpu.uuid": "GPU-1",
                    "gpu.capacity": 24576.0,
                    "gpu.pci_device_id": "0x223610DE",
                    "gpu.pci_sub_device_id": None,
                }
            ],
        },
        "data_processes": [{"processes_pid": 7, "processes_info": "info", "processes_container_name": None}],
        "data_ram": {"ram_total": 1024.0, "ram_free": 512.0, "ram_used": 512.0, "ram_available": 900.0, "ram_utilization": 12.5},
        "data_os": "Ubuntu 24.04 LTS",
        "data_network": {},
        "data_vloopback_check": {"vc_verdict": "pass"},
    }
    snapshot = json.loads(json.dumps(raw))

    normalized = normalize_liumd_specs(raw)

    assert "data_gpu" not in normalized
    assert normalized["gpu"]["count"] == 1
    assert normalized["gpu"]["details"][0] == {
        "name": "NVIDIA A10",
        "uuid": "GPU-1",
        "capacity": 24576.0,
        "pci_device_id": "0x223610DE",
        "pci_sub_device_id": None,
    }
    assert normalized["gpu_processes"][0]["pid"] == 7
    assert normalized["gpu_processes"][0]["container_name"] is None
    assert normalized["ram"]["total"] == 1024.0
    assert normalized["os"] == "Ubuntu 24.04 LTS"
    assert "vloopback_check" not in normalized
    assert raw == snapshot


def test_normalization_maps_every_infiniband_port_key_liumd_emits():
    """The backend pairs InfiniBand nodes by sm_guid (DAH-6480); an unmapped key would reach it as ib_sm_guid."""
    port = {
        key: ""
        for key in (
            "ib_device", "ib_port", "ib_node_guid", "ib_link_layer", "ib_state", "ib_phys_state", "ib_rate",
            "ib_lid", "ib_sm_lid", "ib_sm_guid", "ib_sys_image_guid", "ib_pkey", "ib_gids", "ib_driver",
        )
    }
    port["ib_sm_guid"] = "0x0002c90300a1b2c3"

    normalized = normalize_liumd_specs({"data_infiniband_ports": [port]})

    (mapped,) = normalized["infiniband_ports"]
    assert mapped["sm_guid"] == "0x0002c90300a1b2c3"
    assert not [key for key in mapped if key.startswith("ib_")]


def test_normalization_keeps_the_cache_bytes_liumd_counted_as_free():
    # the backend takes them back off a fit check; a key that is not mapped never reaches it
    raw = {"data_hard_disk": {"hard_disk_engy_cache_released_gb": 1561, "hard_disk_dphn_cache_released_gb": 590}}

    normalized = normalize_liumd_specs(raw)

    assert normalized["hard_disk"] == {"engy_cache_released_gb": 1561, "dphn_cache_released_gb": 590}


def test_the_storage_driver_reaches_the_backend_under_its_model_name():
    # the backend sizes a many-layer image's one-layer copy by it: twice the image on the containerd store
    assert normalize_liumd_specs({"data_store_driver": "overlayfs"}) == {"docker_storage_driver": "overlayfs"}


def test_normalization_keeps_what_each_volume_stores_beside_its_host_held_size():
    # DAH-8014: a preallocated /root volume's host-held size is its whole allotment; the pod page reads the stored bytes
    raw = {"data_hard_disk": {"hard_disk_by_volume": {"volume_a": 372}, "hard_disk_stored_by_volume": {"volume_a": 2}}}

    normalized = normalize_liumd_specs(raw)

    assert normalized["hard_disk"] == {"by_volume": {"volume_a": 372}, "stored_by_volume": {"volume_a": 2}}


LIUMD_ONLY_HOST_MEMORY = {
    "hm_kreclaimable_kb": 3000000,
    "hm_sunreclaim_kb": 700000,
    "hm_anon_pages_kb": 21000000,
    "hm_page_tables_kb": 400000,
    "hm_kernel_stack_kb": 300000,
    "hm_zfs_arc_kb": 8000000,
    "hm_zfs_arc_evictable_kb": 2000000,
    "hm_outside_workloads_unreclaimable_kb": 1200000,
    "hm_last_oom_constraint": "none",
    "hm_last_oom_victim_cgroup": "/user.slice",
    "hm_last_oom_victim_in_workload": False,
}


def test_the_liumd_host_memory_readings_reach_the_backend_under_their_model_names():
    # the backend model declares these without the wire prefix and drops any key it does not declare
    raw = {"data_host_memory": {"hm_mem_total_kb": 1, "hm_errors": {}, **LIUMD_ONLY_HOST_MEMORY}}

    host_memory = normalize_liumd_specs(raw)["host_memory"]

    assert {key: host_memory.get(key.removeprefix("hm_")) for key in LIUMD_ONLY_HOST_MEMORY} == LIUMD_ONLY_HOST_MEMORY
    assert [key for key in host_memory if key.startswith("hm_")] == []


def _with_identity(mutation=None):
    specs = copy.deepcopy(LIUMD_SPECS)
    if mutation is not None:
        mutation(specs["gpu_identity"])
    return specs


@pytest.mark.asyncio
async def test_shadow_logs_a_mismatch_and_passes(monkeypatch, caplog):
    _liumd_on(monkeypatch)
    monkeypatch.setattr(machine_spec_scrape.settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", "shadow")
    specs = _with_identity(lambda identity: identity["cards"][1].update(uuid="GPU-1"))
    _start_reading(monkeypatch, _answer(specs))
    runner = DummySSHCommandRunner(result=make_command_result(success=False))

    with caplog.at_level(logging.WARNING, logger=gpu_identity.__name__):
        result = await MachineSpecScrapeCheck().run(_ctx(runner))

    assert result.passed is True
    [line] = [r for r in caplog.records if r.getMessage() == gpu_identity.GPU_IDENTITY_EVENT]
    extra = line.msg.extra
    assert extra["mode"] == "shadow" and extra["would_fail"] is True
    assert "duplicate_uuid" in extra["reasons"]
    assert any("duplicate uuid" in d for d in extra["details"])
    assert extra["claimed_count"] == extra["evidence_count"] == 2


@pytest.mark.asyncio
async def test_shadow_logs_missing_identity_and_passes(monkeypatch, caplog):
    _liumd_on(monkeypatch)
    monkeypatch.setattr(machine_spec_scrape.settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", "shadow")
    specs = _with_identity()
    specs.pop("gpu_identity")
    _start_reading(monkeypatch, _answer(specs))
    runner = DummySSHCommandRunner(result=make_command_result(success=False))

    with caplog.at_level(logging.WARNING, logger=gpu_identity.__name__):
        result = await MachineSpecScrapeCheck().run(_ctx(runner))

    assert result.passed is True
    [line] = [r for r in caplog.records if r.getMessage() == gpu_identity.GPU_IDENTITY_EVENT]
    assert line.msg.extra["reasons"] == ["identity_missing"]
    assert line.msg.extra["would_fail"] is True


@pytest.mark.asyncio
async def test_enforce_passes_a_clean_identity_and_drops_the_block(monkeypatch):
    _liumd_on(monkeypatch)
    monkeypatch.setattr(machine_spec_scrape.settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", "enforce")
    specs = _with_identity()
    specs["gpu_identity"]["wall_clock_ms"] = 1
    specs["gpu_identity"]["first_result_spread_ms"] = 999_999
    specs["gpu_identity"]["cards"][0]["tflops"] = 0.01
    _start_reading(monkeypatch, _answer(specs))
    runner = DummySSHCommandRunner(result=make_command_result(success=False))

    result = await MachineSpecScrapeCheck().run(_ctx(runner))

    assert result.passed is True
    assert result.event.reason_code == Msg.SCRAPE_OK.reason
    assert "gpu_identity" not in result.updates["state"].specs
    assert result.updates["state"].gpu_identity["cards"]


@pytest.mark.asyncio
async def test_enforce_fails_a_duplicate_card(monkeypatch):
    _liumd_on(monkeypatch)
    monkeypatch.setattr(machine_spec_scrape.settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", "enforce")
    specs = _with_identity(lambda identity: identity["cards"][1].update(pci="0000:31:00.0"))
    _start_reading(monkeypatch, _answer(specs))
    runner = DummySSHCommandRunner(result=make_command_result(success=False))

    result = await MachineSpecScrapeCheck().run(_ctx(runner))

    assert result.passed is False
    assert result.event.reason_code == Msg.GPU_IDENTITY_MISMATCH.reason
    assert "duplicate_pci" in result.event.what_we_saw["reasons"]
    assert result.event.what_we_saw["delivery"] == "liumd"
    assert MachineSpecScrapeCheck.fatal is True


@pytest.mark.asyncio
async def test_enforce_fails_when_the_binary_sends_no_identity_block(monkeypatch):
    _liumd_on(monkeypatch)
    monkeypatch.setattr(machine_spec_scrape.settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", "enforce")
    specs = _with_identity()
    specs.pop("gpu_identity")
    _start_reading(monkeypatch, _answer(specs))
    runner = DummySSHCommandRunner(result=make_command_result(success=False))

    result = await MachineSpecScrapeCheck().run(_ctx(runner))

    assert result.passed is False
    assert result.event.reason_code == Msg.GPU_IDENTITY_MISMATCH.reason
    assert result.event.what_we_saw["reasons"] == ["identity_missing"]


@pytest.mark.parametrize("mode", ["shadow", "enforce"])
@pytest.mark.asyncio
async def test_a_missing_liumd_scrape_fails_in_every_mode(monkeypatch, mode):
    _liumd_on(monkeypatch)
    monkeypatch.setattr(machine_spec_scrape.settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", mode)
    _start_reading(monkeypatch, LiumdUnavailable("not_supported", "exit 127: no liumd"))
    runner = DummySSHCommandRunner(result=make_command_result(success=True, stdout=FERNET_TOKEN))

    result = await MachineSpecScrapeCheck().run(_ctx(runner))

    assert result.passed is False
    assert result.event.what_we_saw["delivery"] == "liumd"
    assert result.event.what_we_saw["liumd_reason"] == "not_supported"
    assert runner.calls == []


def _kernel_view(*uuids):
    async def read_view(ssh, *, host_view=False):
        return KernelGpuView(uuids=None if host_view is False else list(uuids), foreign_mounts=[])

    return read_view


@pytest.mark.asyncio
async def test_an_identity_without_the_driver_procfs_passes_on_the_host_kernel_view(monkeypatch):
    _liumd_on(monkeypatch)
    monkeypatch.setattr(machine_spec_scrape.settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", "enforce")
    specs = copy.deepcopy(LIUMD_SPECS)
    specs["gpu_identity"]["proc_driver_present"] = False
    for card in specs["gpu_identity"]["cards"]:
        card["sources"]["proc"] = None
        card["minor"] = None
        card["dev_node_present"] = False
    _start_reading(monkeypatch, _answer(specs))
    monkeypatch.setattr(machine_spec_scrape, "read_kernel_gpu_view", _kernel_view("GPU-1", "GPU-2"))
    runner = DummySSHCommandRunner(result=make_command_result(success=False))

    result = await MachineSpecScrapeCheck().run(_ctx(runner, ssh=AsyncMock()))

    assert result.passed is True
    assert result.event.reason_code == Msg.SCRAPE_OK.reason


@pytest.mark.asyncio
async def test_a_card_only_the_kernel_names_passes_enforce(monkeypatch):
    _liumd_on(monkeypatch)
    monkeypatch.setattr(machine_spec_scrape.settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", "enforce")
    specs = copy.deepcopy(LIUMD_SPECS)
    extra = copy.deepcopy(specs["gpu_identity"]["cards"][1])
    extra.update(uuid="GPU-3", pci="0000:33:00.0", minor=2)
    extra["sources"]["nvml"] = None
    extra["sources"]["proc"].update(uuid="GPU-3", pci="0000:33:00.0")
    specs["gpu_identity"]["cards"].append(extra)
    _start_reading(monkeypatch, _answer(specs))
    monkeypatch.setattr(
        machine_spec_scrape, "read_kernel_gpu_view", _kernel_view("GPU-1", "GPU-2", "GPU-3")
    )
    runner = DummySSHCommandRunner(result=make_command_result(success=False))

    result = await MachineSpecScrapeCheck().run(_ctx(runner, ssh=AsyncMock()))

    assert result.passed is True


JUNK_DOCUMENTS = {
    "count": lambda specs: specs["gpu"].update(count="2"),
    "uuid": lambda specs: specs["gpu"]["details"][0].update(uuid=7),
    "identity": lambda specs: specs.update(gpu_identity="junk"),
    "cards": lambda specs: specs["gpu_identity"].update(cards="junk"),
    "sources": lambda specs: specs["gpu_identity"]["cards"][0].update(sources="junk"),
}


@pytest.mark.parametrize("mode", ["shadow", "enforce"])
@pytest.mark.parametrize("name", list(JUNK_DOCUMENTS))
@pytest.mark.asyncio
async def test_a_junk_document_is_a_result_not_an_exception(monkeypatch, name, mode):
    _liumd_on(monkeypatch)
    monkeypatch.setattr(machine_spec_scrape.settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", mode)
    specs = copy.deepcopy(LIUMD_SPECS)
    JUNK_DOCUMENTS[name](specs)
    _start_reading(monkeypatch, _answer(specs))
    runner = DummySSHCommandRunner(result=make_command_result(success=False))

    await MachineSpecScrapeCheck().run(_ctx(runner))


@pytest.mark.asyncio
async def test_a_non_text_gpu_name_does_not_abort_a_shadow_run(monkeypatch):
    _liumd_on(monkeypatch)
    monkeypatch.setattr(machine_spec_scrape.settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", "shadow")
    specs = copy.deepcopy(LIUMD_SPECS)
    specs["gpu"]["details"][0]["name"] = 7
    _start_reading(monkeypatch, _answer(specs))
    runner = DummySSHCommandRunner(result=make_command_result(success=False))

    result = await MachineSpecScrapeCheck().run(_ctx(runner))

    assert result.passed is True


@pytest.mark.asyncio
async def test_identity_kernel_reads_the_host_only_in_enforce(monkeypatch):
    calls = []
    empty = KernelGpuView(uuids=None, foreign_mounts=[])

    async def views(ctx):
        calls.append("cycle")
        return machine_spec_scrape.KernelGpuViews(
            KernelGpuView(
                uuids=["GPU-a"],
                foreign_mounts=[],
                minors={"GPU-a": 0},
                pcis={"GPU-a": "0000:31:00.0"},
            ),
            "container",
            empty,
            None,
        )

    async def host(ssh, *, host_view=False):
        calls.append("host")
        return KernelGpuView(
            uuids=["GPU-a", "GPU-b"],
            foreign_mounts=[],
            minors={"GPU-a": 0, "GPU-b": 1},
            pcis={"GPU-a": "0000:31:00.0", "GPU-b": "0000:32:00.0"},
        )

    monkeypatch.setattr(machine_spec_scrape, "kernel_gpu_view_with_source", views)
    monkeypatch.setattr(machine_spec_scrape, "read_kernel_gpu_view", host)
    ctx = SimpleNamespace(ssh=object())
    cards = [{"uuid": "GPU-a"}, {"uuid": "GPU-b"}]

    monkeypatch.setattr(machine_spec_scrape.settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", "shadow")
    uuids, _ = await machine_spec_scrape._identity_kernel_uuids(ctx, cards)
    assert calls == ["cycle"]
    assert uuids == ["GPU-a"]

    calls.clear()
    monkeypatch.setattr(machine_spec_scrape.settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", "enforce")
    uuids, _ = await machine_spec_scrape._identity_kernel_uuids(ctx, cards)
    assert calls == ["cycle", "host"]
    assert uuids == ["GPU-a", "GPU-b"]


@pytest.mark.asyncio
async def test_identity_kernel_uses_the_reads_whole_host_list(monkeypatch):
    async def views(ctx):
        return machine_spec_scrape.KernelGpuViews(
            KernelGpuView(uuids=["GPU-a"], foreign_mounts=[]),
            "host_pid1_root",
            KernelGpuView(uuids=["GPU-a"], foreign_mounts=[]),
            ["GPU-a", "GPU-b"],
        )

    async def no_read(ssh, *, host_view=False):
        raise AssertionError("the read's whole host list is enough")

    monkeypatch.setattr(machine_spec_scrape, "kernel_gpu_view_with_source", views)
    monkeypatch.setattr(machine_spec_scrape, "read_kernel_gpu_view", no_read)
    monkeypatch.setattr(machine_spec_scrape.settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", "enforce")

    uuids, _ = await machine_spec_scrape._identity_kernel_uuids(
        SimpleNamespace(ssh=object()), [{"uuid": "GPU-a"}, {"uuid": "GPU-b"}]
    )

    assert uuids == ["GPU-a", "GPU-b"]


@pytest.mark.asyncio
async def test_the_identity_kernel_read_is_stored_whole(monkeypatch):
    _liumd_on(monkeypatch)
    monkeypatch.setattr(machine_spec_scrape.settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", "shadow")
    specs = copy.deepcopy(LIUMD_SPECS)
    for card in specs["gpu_identity"]["cards"]:
        card["sources"]["proc"] = None
    _start_reading(monkeypatch, _answer(specs))

    async def views(ctx):
        return machine_spec_scrape.KernelGpuViews(
            KernelGpuView(uuids=["GPU-1", "GPU-2"], foreign_mounts=[], minors={"GPU-1": 0}),
            "host_pid1_root",
            KernelGpuView(uuids=["GPU-1", "GPU-2"], foreign_mounts=[]),
            ["GPU-1", "GPU-2"],
        )

    monkeypatch.setattr(machine_spec_scrape, "kernel_gpu_view_with_source", views)
    runner = DummySSHCommandRunner(result=make_command_result(success=False))

    result = await MachineSpecScrapeCheck().run(_ctx(runner, ssh=AsyncMock()))

    state = result.updates["state"]
    assert state.kernel_gpu_uuids == ["GPU-1", "GPU-2"]
    assert state.kernel_gpu_uuids_read_attempted is True
    assert state.kernel_gpu_view_source == "host_pid1_root"
    assert state.container_kernel_gpu_uuids == ["GPU-1", "GPU-2"]
    assert state.host_all_kernel_gpu_uuids == ["GPU-1", "GPU-2"]


@pytest.mark.asyncio
async def test_a_partial_identity_read_runs_the_loss_handling_before_failing(monkeypatch):
    _liumd_on(monkeypatch)
    monkeypatch.setattr(machine_spec_scrape.settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", "enforce")
    specs = copy.deepcopy(LIUMD_SPECS)
    specs["gpu"]["details"] = specs["gpu"]["details"][:1]
    specs["gpu"]["count"] = 1
    specs["gpu_identity"]["cards"].pop()
    specs["gpu_identity"]["nvml_error"] = "nvidia-smi exit Some(15)"
    _start_reading(monkeypatch, _answer(specs))
    hold = ValidationEvent(
        event="GPU lost",
        reason_code="GPU_LOST_TEST",
        severity="error",
        impact="held",
        when=datetime.now(UTC),
    )
    calls = []

    async def report(ctx, reported_specs, *, gpu_details=None):
        calls.append((reported_specs, gpu_details))
        return [hold]

    monkeypatch.setattr(machine_spec_scrape, "_report_rented_gpu_loss", report)
    runner = DummySSHCommandRunner(result=make_command_result(success=False))

    result = await MachineSpecScrapeCheck().run(_ctx(runner))

    assert result.passed is False
    assert "nvml_error" in result.event.what_we_saw["reasons"]
    assert len(calls) == 1
    assert [detail["uuid"] for detail in calls[0][1]] == ["GPU-1"]
    assert result.extra_events == [hold]


@pytest.mark.asyncio
async def test_an_identity_mismatch_does_not_run_the_loss_handling(monkeypatch):
    _liumd_on(monkeypatch)
    monkeypatch.setattr(machine_spec_scrape.settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", "enforce")
    specs = copy.deepcopy(LIUMD_SPECS)
    specs["gpu_identity"]["cards"][1]["uuid"] = "GPU-1"
    _start_reading(monkeypatch, _answer(specs))
    calls = []

    async def report(ctx, reported_specs, *, gpu_details=None):
        calls.append(reported_specs)
        return []

    monkeypatch.setattr(machine_spec_scrape, "_report_rented_gpu_loss", report)
    runner = DummySSHCommandRunner(result=make_command_result(success=False))

    result = await MachineSpecScrapeCheck().run(_ctx(runner))

    assert result.passed is False
    assert "duplicate_uuid" in result.event.what_we_saw["reasons"]
    assert calls == []
    assert result.extra_events == []
