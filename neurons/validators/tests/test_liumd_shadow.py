"""The liumd shadow comparison is logged, never scored, and runs nothing
with VALIDATOR_LIUMD_SHADOW off."""

from __future__ import annotations

import asyncio
from dataclasses import replace
import logging
import time
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import bittensor
import pytest
import services.verifyx_validation_service as vvs
from datura.requests.miner_requests import ExecutorSSHInfo
from payload_models.payloads import MinerJobRequestPayload
from protocol.vc_protocol.compute_requests import NetworkEMA, RentedExecutorsResponse
from protocol.vc_protocol.validator_requests import ValidationEvent
from services.attestation_service import HostPolicyResult
from services.liumd_binary_refresh import LiumdRefresh
from services.liumd_exec_client import LiumdRefusal
from services.local_verify_client import (
    DETAIL_MAX_CHARS,
    SCHEMA,
    LocalVerifyAnswer,
    LocalVerifyUnavailable,
    parse_answer,
)
from services.task import liumd_shadow
from services.task import service as task_service_module
from services.task.checks import verifyx as verifyx_check
from services.task.checks.verifyx import VerifyXCheck, VerifyXColdRetryCheck
from services.task.liumd_shadow import (
    EVIDENCE_SHADOW_EVENT,
    LIUMD_SHADOW_EVENT,
    TodayStep,
    evaluate_evidence,
    run_liumd_shadow,
    start_facts_after_scrape,
    today_verdicts,
)
from services.task.models import JobResult
from services.task.service import TaskService

from core.config import settings
from tests.helpers import build_context_config, build_services, build_state, make_context
from tests.test_local_verify import _FakeVerifyXValidator, matmul_service, matmul_stdout
from tests.test_verifyx_cold_sample_retry import _idle_now

SPECS = {"gpu": {"count": 1, "details": [{"uuid": "GPU-1", "name": "H100", "capacity": 81559}]}}
UUID = "exec-shadow"
EXECUTOR_INFO = ExecutorSSHInfo(
    uuid=UUID,
    address="10.0.0.5",
    port=8001,
    ssh_username="root",
    ssh_port=2200,
    python_path="/usr/bin/python",
    root_dir="/root/app",
)
RESERVED = f"5Miner/{UUID}/10.0.0.5/2200"
CAPABILITY = "gpu.validate.capability"
VERIFYX = "gpu.validate.verifyx"


def _event(check_id: str, reason: str, ms: int = 1500) -> ValidationEvent:
    return ValidationEvent(
        event="e",
        reason_code=reason,
        severity="info",
        impact="",
        check_id=check_id,
        when=datetime.now(UTC),
        context={"execution_time_ms": ms},
    )


PASSED = [_event(VERIFYX, "VERIFYX_OK", 80_000), _event(CAPABILITY, "GPU_VERIFY_OK", 26_000)]


@pytest.fixture(autouse=True)
def reserved_executor(monkeypatch):
    """The test executor is a reserved dev executor, the only kind the shadow runs on."""
    monkeypatch.setattr(
        settings, "LIUMD_SHADOW_RESERVED_EXECUTORS", f"5Miner/other-dev/10.0.0.6/22, {RESERVED}"
    )


@pytest.fixture(autouse=True)
def allcards_off(monkeypatch):
    """The one call carries the matmul only while the all-cards check (on by default) is off."""
    monkeypatch.setattr(settings, "MATMUL_ALLCARDS_CHECK_ENABLED", False)


@pytest.fixture
def gpu_steps(monkeypatch):
    """The shadow's GPU steps are off by default; these tests cover what they compare."""
    monkeypatch.setattr(settings, "LIUMD_SHADOW_GPU_STEPS_ENABLED", True)


@pytest.fixture
def keypair():
    return bittensor.Keypair.create_from_uri("//LiumdShadowTest")


JUDGED_VERIFYX = {"success": True, "ram": {}, "network": {"download_speed": 900.0}}


@pytest.fixture
def verifyx_service(monkeypatch):
    """The real service around a fake validator; `.judged` is what the checks return and
    `.record_tally` what each judgement was asked to do with the network-gate tally."""
    monkeypatch.setattr(vvs, "VerifyXValidator", _FakeVerifyXValidator)
    monkeypatch.setattr(vvs, "sha256_from_path", lambda _p: "lib-sha")
    service = vvs.VerifyXValidationService()
    service.judged = JUDGED_VERIFYX
    service.record_tally = []

    def checks(payload, *, record_tally=True):
        service.record_tally.append(record_tally)
        return service.judged

    monkeypatch.setattr(vvs, "_perform_verification_checks", checks)
    return service


class FakeLiumd:
    """`LiumdExecClient` answering as the binary does, per step as told."""

    def __init__(
        self,
        *,
        verifyx_ok=True,
        lib_sha="lib-sha",
        result=None,
        matmul=None,
        deadline_hit=False,
        facts=None,
        specs=None,
        evidence=None,
    ):
        self.matmul = matmul  # a dict replacing the matmul step's reply
        self.deadline_hit = deadline_hit  # the document-wide flag: any step reached the deadline
        self.verifyx_ok = verifyx_ok
        self.lib_sha = lib_sha
        self.result = result
        self.facts = facts or {}
        self.specs = specs or {}
        self.evidence = evidence  # the GPU evidence document, when the fake executor sends one
        self.intents: list[dict] = []
        self.timeouts: list[float] = []

    def factory(self, ctx, timeout_s):
        self.timeouts.append(timeout_s)
        return self

    async def run(self, ssh, intent):
        self.intents.append(intent)
        if callable(self.result):
            return await self.result(intent)
        if self.result is not None:
            if isinstance(self.result, BaseException):
                raise self.result
            return self.result
        steps = {}
        if intent["steps"]["matmul"]:
            steps["matmul"] = {
                "status": "ok",
                "ms": 20_000,
                "exit_status": 0,
                "stdout": matmul_stdout("GPU-1"),
                "stderr_tail": "",
            }
        if intent["steps"]["verifyx"]:
            cipher = intent["steps"]["verifyx"]["cipher_text"]
            steps["verifyx"] = {
                "status": "ok",
                "ms": 70_000,
                "exit_status": 0,
                "stdout": cipher + ("-ok" if self.verifyx_ok else "-no"),
                "data": {"lib_sha256": self.lib_sha},
            }
        if self.matmul is not None:
            steps["matmul"] = self.matmul
        for name in ("docker", "ports", "inspector"):
            steps[name] = {"status": "ok", "ms": 3, **self.facts.get(name, {})}
        raw = {
            "schema": SCHEMA,
            "nonce": intent["nonce"],
            "executor_uuid": intent["executor_uuid"],
            "executor_version": "liumd/0.1.0",
            "elapsed_ms": 91_000,
            "deadline_hit": self.deadline_hit,
            "steps": steps,
            "specs": self.specs,
        }
        if self.evidence is not None:
            raw["evidence"] = self.evidence
        return parse_answer(raw, intent=intent, round_trip_ms=92_000)


def _ctx(keypair, monkeypatch, verifyx_service, *, sealed="challenge", state=None, **config):
    return make_context(
        executor=EXECUTOR_INFO,
        miner_hotkey="5Miner",
        ssh=object(),
        services=build_services(
            validation=matmul_service(monkeypatch, sealed=sealed),
            verifyx=verifyx_service,
            redis=SimpleNamespace(
                renting_in_progress=AsyncMock(return_value=False), get=AsyncMock(return_value=None)
            ),
        ),
        config=build_context_config(
            validator_keypair=keypair,
            first_pass=config.get("first_pass", False),
        ),
        state=state or build_state(specs=SPECS),
    )


async def _shadow(ctx, fake, *, ok=True, events=PASSED, deadline_s=10_000.0):
    return await run_liumd_shadow(
        ctx,
        ok=ok,
        events=events,
        deadline_monotonic=time.monotonic() + deadline_s,
        client_factory=fake.factory,
    )


# --- today's verdicts -----------------------------------------------------------------------


def test_todays_verdicts_come_from_the_runs_events():
    assert today_verdicts(True, PASSED) == {
        "matmul": TodayStep("pass", "GPU_VERIFY_OK", 26_000),
        "verifyx": TodayStep("pass", "VERIFYX_OK", 80_000),
    }
    failed = [_event(VERIFYX, "VERIFYX_OK"), _event(CAPABILITY, "GPU_VERIFY_TIMEOUT")]
    assert today_verdicts(False, failed)["matmul"].verdict == "fail"
    assert today_verdicts(False, failed)["verifyx"].verdict == "pass"
    stopped_at_verifyx = [_event(VERIFYX, "VERIFYX_NETWORK_TOO_SLOW")]
    assert today_verdicts(False, stopped_at_verifyx) == {
        "matmul": TodayStep("not_reached"),
        "verifyx": TodayStep("fail", "VERIFYX_NETWORK_TOO_SLOW", 1500),
    }
    filler = [
        _event(VERIFYX, "VERIFYX_SKIPPED_ACTIVE_FILLER"),
        _event(CAPABILITY, "GPU_VERIFY_SKIPPED_ACTIVE_FILLER"),
    ]
    assert {s.verdict for s in today_verdicts(True, filler).values()} == {"skipped"}
    assert today_verdicts(True, [])["matmul"] == TodayStep("not_reached")


# --- the comparison -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agreeing_verdicts_are_logged_as_one_structured_line(
    keypair, monkeypatch, verifyx_service, gpu_steps, caplog
):
    fake = FakeLiumd()
    ctx = _ctx(keypair, monkeypatch, verifyx_service)

    with caplog.at_level(logging.INFO, logger=liumd_shadow.__name__):
        record = await _shadow(ctx, fake)

    assert record["outcome"] == "compared" and record["agree"] is True
    assert record["steps"]["matmul"] == {
        "today": "pass",
        "today_reason_code": "GPU_VERIFY_OK",
        "today_ms": 26_000,
        "liumd_status": "ok",
        "liumd_verdict": "pass",
        "liumd_reason": "ok",
        "liumd_ms": 20_000,
        "agree": True,
    }
    assert record["steps"]["verifyx"]["agree"] is True
    # The shadow's judgement never counts in the live network-gate tally.
    assert verifyx_service.record_tally == [False]
    assert record["steps"]["docker"] == {"liumd_status": "ok", "liumd_ms": 3}
    assert (record["round_trip_ms"], record["executor_elapsed_ms"]) == (92_000, 91_000)
    [line] = [r for r in caplog.records if r.getMessage() == LIUMD_SHADOW_EVENT]
    assert line.msg.extra["transport"] == "liumd_shadow"
    assert line.msg.extra["agree"] is True and line.msg.extra["steps"] == record["steps"]


@pytest.mark.asyncio
async def test_all_reserved_runs_on_any_executor(keypair, monkeypatch, verifyx_service):
    monkeypatch.setattr(settings, "LIUMD_SHADOW_RESERVED_EXECUTORS", "all")
    fake = FakeLiumd()

    record = await _shadow(_ctx(keypair, monkeypatch, verifyx_service), fake)

    assert record["outcome"] == "compared"
    assert fake.intents


def test_all_reserved_cannot_enable_gpu_steps(monkeypatch):
    monkeypatch.setattr(settings, "LIUMD_SHADOW_RESERVED_EXECUTORS", "all")
    monkeypatch.setattr(settings, "LIUMD_SHADOW_GPU_STEPS_ENABLED", True)

    with pytest.raises(ValueError, match="rental-overlap guard"):
        settings.get_liumd_shadow_reserved_executors()


@pytest.mark.asyncio
async def test_gpu_steps_are_off_by_default(keypair, monkeypatch, verifyx_service):
    fake = FakeLiumd()

    record = await _shadow(_ctx(keypair, monkeypatch, verifyx_service), fake)

    [intent] = fake.intents
    assert intent["steps"]["matmul"] is None and intent["steps"]["verifyx"] is None
    assert intent["steps"]["inspector"] is False
    assert record["outcome"] == "compared" and record["agree"] is None
    assert "liumd_verdict" not in record["steps"]["matmul"]


@pytest.mark.asyncio
async def test_facts_are_compared_when_both_sides_have_them(keypair, monkeypatch, verifyx_service):
    specs = {**SPECS, "docker": {"containers": [{"name": "filler", "container_id": "c1"}]}}
    state = build_state(specs=specs)
    ctx = _ctx(keypair, monkeypatch, verifyx_service, state=state)
    fake = FakeLiumd(
        facts={
            "docker": {
                "data": {
                    "containers": [
                        {"name": "filler", "status": "running"},
                        {"name": "gone", "status": "exited"},
                    ]
                },
            },
            "ports": {"data": {"port_range": None, "port_mappings": None}},
        }
    )

    record = await _shadow(ctx, fake)

    assert record["facts_agree"] is True
    assert {c["field"] for c in record["facts"]} == {
        "docker.container_names",
        "ports.port_range",
        "ports.port_mappings",
    }


def _docker(*names):
    return {"docker": {"data": {"containers": [{"name": n, "status": "running"} for n in names]}}}


PYTHON_GPU_DETAILS = [
    {
        "uuid": "GPU-1",
        "name": "H100",
        "capacity": 81559,
        "temperature": 34,
        "gpu_utilization": 1,
        "memory_utilization": 2,
        "memory_used_mb": 3,
        "graphics_speed": 4,
        "memory_speed": 5,
        "power_limit": 600,
        "pcie": 16,
        "pcie_speed": 8000,
        "clocks_event_reasons": 0,
    }
]
LIUMD_GPU_DETAILS = [
    {
        "uuid": "GPU-1",
        "name": "H100",
        "capacity": 81559,
        "temperature": 35,
        "gpu_utilization": 91,
        "memory_utilization": 92,
        "memory_used_mb": 93,
        "graphics_speed": 94,
        "memory_speed": 95,
        "power_limit": 420,
        "pcie": 8,
        "pcie_speed": 2500,
        "clocks_event_reasons": 1,
    }
]
PYTHON_SCRAPE = {
    **SPECS,
    "gpu": {"count": 1, "details": PYTHON_GPU_DETAILS},
    "cpu": {"utilization": 10},
    "ram": {"free": 1, "used": 2, "available": 3, "utilization": 4},
    "hard_disk": {
        "used": 5,
        "free": 6,
        "utilization": 7,
        "engy_cache_used_gb": 8,
        "containers": 210288,
        "images": 100,
        "by_container": {"c1": 100},
        "by_volume": {"v1": 100},
        "volumes": 200,
    },
    "gpu_processes": [{"pid": 100, "info": "live", "container_name": "c1"}],
    "docker": {
        "version": "29.10.0",
        "host_cpu_percent": 9,
        "containers": [
            {"name": "c1", "cpu_percent": 10, "net_rx_bytes": 11, "net_tx_bytes": 12}
        ],
    },
}
LIUMD_SCRAPE = {
    **SPECS,
    "gpu": {"count": 1, "details": LIUMD_GPU_DETAILS},
    "cpu": {"utilization": 90},
    "ram": {"free": 91, "used": 92, "available": 93, "utilization": 94},
    "hard_disk": {
        "used": 95,
        "free": 96,
        "utilization": 97,
        "engy_cache_used_gb": 98,
        "containers": 210300,
        "images": 200,
        "by_container": {"c1": 112},
        "by_volume": {"v1": 112},
        "volumes": 212,
    },
    "gpu_processes": [{"pid": 101, "info": "live", "container_name": "c1"}],
    "docker": {
        "version": "29.9.3",
        "host_cpu_percent": 99,
        "containers": [
            {"name": "c1", "cpu_percent": 100, "net_rx_bytes": 101, "net_tx_bytes": 102}
        ],
    },
    "vloopback_check": {"verdict": "supported"},
}


@pytest.mark.asyncio
async def test_specs_are_compared_from_the_post_scrape_snapshot(
    keypair, monkeypatch, verifyx_service
):
    later = {**SPECS, "port_verify_first_miss": True, "split_disk": {"free": 1}}
    state = build_state(specs=later, scrape_specs=PYTHON_SCRAPE)
    ctx = _ctx(keypair, monkeypatch, verifyx_service, state=state)

    record = await _shadow(ctx, FakeLiumd(specs=LIUMD_SCRAPE))

    assert record["specs_agree"] is True
    assert record["specs_diff"] == []


@pytest.mark.asyncio
async def test_live_host_memory_values_are_not_a_specs_difference(
    keypair, monkeypatch, verifyx_service
):
    python_specs = {
        **PYTHON_SCRAPE,
        "host_memory": {"mem_total_kb": 100, "mem_available_kb": 50, "mapped_kb": 10},
    }
    liumd_specs = {
        **LIUMD_SCRAPE,
        "host_memory": {"mem_total_kb": 100, "mem_available_kb": 40, "mapped_kb": 12},
    }
    state = build_state(specs=SPECS, scrape_specs=python_specs)
    ctx = _ctx(keypair, monkeypatch, verifyx_service, state=state)

    record = await _shadow(ctx, FakeLiumd(specs=liumd_specs))

    assert record["specs_agree"] is True
    assert record["specs_diff"] == []


@pytest.mark.asyncio
async def test_missing_host_memory_is_still_a_specs_difference(
    keypair, monkeypatch, verifyx_service
):
    python_specs = {**PYTHON_SCRAPE, "host_memory": {"mem_total_kb": 100}}
    state = build_state(specs=SPECS, scrape_specs=python_specs)
    ctx = _ctx(keypair, monkeypatch, verifyx_service, state=state)

    record = await _shadow(ctx, FakeLiumd(specs=LIUMD_SCRAPE))

    assert record["specs_agree"] is False
    assert [diff["path"] for diff in record["specs_diff"]] == ["host_memory"]


@pytest.mark.asyncio
async def test_a_stable_host_memory_value_is_still_compared(
    keypair, monkeypatch, verifyx_service
):
    python_specs = {
        **PYTHON_SCRAPE,
        "host_memory": {"mem_total_kb": 100, "mem_available_kb": 50},
    }
    liumd_specs = {
        **LIUMD_SCRAPE,
        "host_memory": {"mem_total_kb": 90, "mem_available_kb": 40},
    }
    state = build_state(specs=SPECS, scrape_specs=python_specs)
    ctx = _ctx(keypair, monkeypatch, verifyx_service, state=state)

    record = await _shadow(ctx, FakeLiumd(specs=liumd_specs))

    assert record["specs_agree"] is False
    assert [diff["path"] for diff in record["specs_diff"]] == ["host_memory.mem_total_kb"]


@pytest.mark.asyncio
async def test_live_and_python_timeout_fields_are_not_a_specs_difference(
    keypair, monkeypatch, verifyx_service
):
    python_specs = {
        **PYTHON_SCRAPE,
        "egress_ip": "1.1.1.1",
        "infiniband_ports": [{"state": "active"}],
        "needrestart_guard": "missing",
        "needrestart_guard_unguarded": ["sysbox.service"],
        "needrestart_guard_reason": "a later conf file runs code",
        "storage_limit_supported": False,
        "storage_limit_scrape_error": "Test command timed out.",
        "sysbox_runtime": False,
        "sysbox_runtime_scrape_error": "Test command timed out.",
        "interconnect_scrape_error": '"parse: IndexError"',
    }
    liumd_specs = {
        **LIUMD_SCRAPE,
        "egress_ip": "2.2.2.2",
        "infiniband_ports": [{"state": "down"}],
        "needrestart_guard": "present",
        "needrestart_guard_unguarded": [],
        "needrestart_guard_reason": "a later conf file runs code",
        "storage_limit_supported": True,
        "sysbox_runtime": True,
        "interconnect_scrape_error": "NVMLError(999)",
    }
    state = build_state(specs=SPECS, scrape_specs=python_specs)
    ctx = _ctx(keypair, monkeypatch, verifyx_service, state=state)

    record = await _shadow(ctx, FakeLiumd(specs=liumd_specs))

    assert record["specs_agree"] is True
    assert record["specs_diff"] == []


@pytest.mark.asyncio
async def test_the_containerd_store_disk_fields_only_liumd_reads_are_not_a_specs_difference(
    keypair, monkeypatch, verifyx_service
):
    # DAH-5238 (jam6099 review on lium-io#1892): liumd reads data-root apart from a containerd store; the Python scrape
    # has no such fields, so each one would read as a difference on every node
    liumd_specs = {
        **LIUMD_SCRAPE,
        "hard_disk": {
            **LIUMD_SCRAPE["hard_disk"],
            "data_root_used": 1,
            "data_root_docker_used": 2,
            "data_root_free": 3,
            "engy_cache_released_gb": 4,
        },
        # top level, where liumd emits it (jam6099 review on lium-io#1892)
        "hard_disk_content_scrape_error": "ctr: not found",
    }
    state = build_state(specs=SPECS, scrape_specs=PYTHON_SCRAPE)
    ctx = _ctx(keypair, monkeypatch, verifyx_service, state=state)

    record = await _shadow(ctx, FakeLiumd(specs=liumd_specs))

    assert record["specs_diff"] == []
    assert record["specs_agree"] is True


@pytest.mark.asyncio
async def test_the_gpu_pci_ids_only_liumd_reads_are_not_a_specs_difference(keypair, monkeypatch, verifyx_service):
    # DAH-7289: machine_scrape is deprecated and gets no PCI ids, so each card would read as a difference
    liumd_details = [{**LIUMD_GPU_DETAILS[0], "pci_device_id": "0x20B510DE", "pci_sub_device_id": None}]
    liumd_specs = {**LIUMD_SCRAPE, "gpu": {"count": 1, "details": liumd_details}}
    state = build_state(specs=SPECS, scrape_specs=PYTHON_SCRAPE)
    ctx = _ctx(keypair, monkeypatch, verifyx_service, state=state)

    record = await _shadow(ctx, FakeLiumd(specs=liumd_specs))

    assert record["specs_diff"] == []
    assert record["specs_agree"] is True


@pytest.mark.asyncio
async def test_a_missing_python_needrestart_guard_does_not_beat_the_node_view(
    keypair, monkeypatch, verifyx_service
):
    python_specs = {
        **PYTHON_SCRAPE,
        "needrestart_guard": "missing",
        "needrestart_guard_unguarded": ["sysbox.service"],
    }
    liumd_specs = {
        **LIUMD_SCRAPE,
        "needrestart_guard": "present",
        "needrestart_guard_unguarded": [],
    }
    state = build_state(specs=SPECS, scrape_specs=python_specs)
    ctx = _ctx(keypair, monkeypatch, verifyx_service, state=state)

    record = await _shadow(ctx, FakeLiumd(specs=liumd_specs))

    assert record["specs_agree"] is True
    assert record["specs_diff"] == []


@pytest.mark.asyncio
async def test_specs_agree_is_none_without_the_python_snapshot(
    keypair, monkeypatch, verifyx_service
):
    ctx = _ctx(keypair, monkeypatch, verifyx_service)

    record = await _shadow(ctx, FakeLiumd(specs=SPECS))

    assert record["specs_agree"] is None
    assert record["specs_diff"] == []


@pytest.mark.asyncio
async def test_a_real_specs_difference_is_reported(keypair, monkeypatch, verifyx_service):
    changed = {**SPECS, "gpu": {"count": 2, "details": SPECS["gpu"]["details"]}}
    state = build_state(specs=SPECS, scrape_specs=SPECS)
    ctx = _ctx(keypair, monkeypatch, verifyx_service, state=state)

    record = await _shadow(ctx, FakeLiumd(specs=changed))

    assert record["specs_agree"] is False
    assert [diff["path"] for diff in record["specs_diff"]] == ["gpu.count"]


@pytest.mark.asyncio
async def test_docker_facts_come_from_the_scrape_snapshot(
    keypair, monkeypatch, verifyx_service
):
    snapshot = {**SPECS, "docker": {"containers": [{"name": "executor-1", "container_id": "c1"}]}}
    later = {
        **SPECS,
        "docker": {
            "containers": [
                {"name": "executor-1", "container_id": "c1"},
                {"name": "pod_x", "container_id": "c2"},
            ]
        },
    }
    state = build_state(specs=later, scrape_specs=snapshot)
    ctx = _ctx(keypair, monkeypatch, verifyx_service, state=state)

    record = await _shadow(ctx, FakeLiumd(facts=_docker("executor-1")))

    assert record["facts_agree"] is True


def _with_facts_task(ctx, early):
    task = start_facts_after_scrape(ctx, early.factory)
    return task, ctx.model_copy(update={"state": replace(ctx.state, liumd_shadow_facts_task=task)})


@pytest.fixture
def shadow_on(monkeypatch):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_SHADOW", True)
    monkeypatch.setattr(settings, "DRY_RUN", False)


@pytest.mark.asyncio
async def test_facts_come_from_the_read_right_after_the_scrape(
    keypair, monkeypatch, verifyx_service, shadow_on
):
    # Prod 11 Nov: a read at the end of the run saw the check's own pod_<uuid> the scrape had not.
    specs = {**SPECS, "docker": {"containers": [{"name": "executor-1", "container_id": "c1"}]}}
    ctx = _ctx(keypair, monkeypatch, verifyx_service, state=build_state(specs=specs))
    early = FakeLiumd(facts=_docker("executor-1"))
    task, ctx = _with_facts_task(ctx, early)
    late = FakeLiumd(facts=_docker("executor-1", "pod_x"))

    record = await _shadow(ctx, late)

    assert task is not None and record["facts_agree"] is True
    assert len(early.intents) == 1
    assert not early.intents[0]["steps"]["matmul"] and not early.intents[0]["steps"]["verifyx"]
    assert late.intents == []  # GPU steps off: liumd is not called a second time


@pytest.mark.asyncio
async def test_no_late_read_when_the_early_facts_task_is_missing(
    keypair, monkeypatch, verifyx_service, shadow_on
):
    ctx = _ctx(keypair, monkeypatch, verifyx_service)
    ctx = ctx.model_copy(update={"state": replace(ctx.state, liumd_shadow_facts_attempted=True)})
    late = FakeLiumd(facts=_docker("executor-1", "pod_x"))

    record = await _shadow(ctx, late)

    assert (record["outcome"], record["reason"]) == ("skipped", "no_facts_read")
    assert late.intents == []


def test_a_malformed_reserved_entry_starts_no_early_read_and_raises_nothing(
    keypair, monkeypatch, verifyx_service, shadow_on
):
    # start_facts_after_scrape runs inside the fatal scrape check: a bad shadow setting must not fail it
    monkeypatch.setattr(settings, "LIUMD_SHADOW_RESERVED_EXECUTORS", f"{RESERVED},{UUID}")
    early = FakeLiumd()

    assert start_facts_after_scrape(_ctx(keypair, monkeypatch, verifyx_service), early.factory) is None
    assert early.intents == []


@pytest.mark.asyncio
async def test_no_post_scrape_read_on_a_rented_node(keypair, monkeypatch, verifyx_service, shadow_on):
    node = {
        "miner_hotkey": "5Miner",
        "executor_ip_address": EXECUTOR_INFO.address,
        "executor_ip_port": "8001",
        "pods": [{"pod_id": "p1", "container_name": "c1"}],
    }
    rented = RentedExecutorsResponse.model_validate({"executors": {UUID: node}})
    ctx = _ctx(keypair, monkeypatch, verifyx_service, state=build_state(specs=SPECS, rented_data=rented))

    assert start_facts_after_scrape(ctx, FakeLiumd().factory) is None


@pytest.mark.asyncio
async def test_a_failed_post_scrape_read_is_logged_unavailable(
    keypair, monkeypatch, verifyx_service, shadow_on
):
    ctx = _ctx(keypair, monkeypatch, verifyx_service)
    _, ctx = _with_facts_task(ctx, FakeLiumd(result=LocalVerifyUnavailable("transport", "closed")))

    record = await _shadow(ctx, FakeLiumd())

    assert (record["outcome"], record["reason"]) == ("unavailable", "transport")


@pytest.mark.asyncio
async def test_a_skipped_repair_keeps_the_stale_answer(keypair, monkeypatch, verifyx_service):
    monkeypatch.setattr(settings, "LIUMD_BINARY_REFRESH_ENABLED", True)
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_SPECS", True)
    repair = AsyncMock(
        return_value=LiumdRefresh(False, "old-build", "download failed", skipped=True)
    )
    monkeypatch.setattr(liumd_shadow, "refresh_liumd_from_answer", repair)
    ctx = _ctx(keypair, monkeypatch, verifyx_service)
    early = FakeLiumd()

    answer = await liumd_shadow._facts_only(ctx, early.factory)

    assert isinstance(answer, LocalVerifyAnswer)
    repair.assert_awaited_once()
    assert len(early.intents) == 1


@pytest.mark.asyncio
async def test_a_failed_repair_under_specs_mode_does_not_use_the_stale_answer(
    keypair, monkeypatch, verifyx_service
):
    monkeypatch.setattr(settings, "LIUMD_BINARY_REFRESH_ENABLED", True)
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_SPECS", True)
    repair = AsyncMock(
        return_value=LiumdRefresh(False, None, "no task budget for the liumd download")
    )
    monkeypatch.setattr(liumd_shadow, "refresh_liumd_from_answer", repair)
    ctx = _ctx(keypair, monkeypatch, verifyx_service)
    early = FakeLiumd()

    answer = await liumd_shadow._facts_only(ctx, early.factory)

    assert isinstance(answer, LocalVerifyUnavailable)
    assert answer.reason == "binary_refresh_failed"
    repair.assert_awaited_once()
    assert len(early.intents) == 1


@pytest.mark.asyncio
async def test_a_changed_repair_reruns_the_read(keypair, monkeypatch, verifyx_service):
    monkeypatch.setattr(settings, "LIUMD_BINARY_REFRESH_ENABLED", True)
    repair = AsyncMock(return_value=LiumdRefresh(True, "new-build", changed=True))
    monkeypatch.setattr(liumd_shadow, "refresh_liumd_from_answer", repair)
    ctx = _ctx(keypair, monkeypatch, verifyx_service)
    early = FakeLiumd()

    answer = await liumd_shadow._facts_only(ctx, early.factory)

    assert isinstance(answer, LocalVerifyAnswer)
    assert len(early.intents) == 2


@pytest.mark.asyncio
async def test_a_read_without_a_build_checks_the_installed_binary(
    keypair, monkeypatch, verifyx_service
):
    monkeypatch.setattr(settings, "LIUMD_BINARY_REFRESH_ENABLED", True)
    check = AsyncMock(return_value=None)
    monkeypatch.setattr(liumd_shadow, "ensure_liumd_binary", check)
    repair = AsyncMock()
    monkeypatch.setattr(liumd_shadow, "refresh_liumd_from_answer", repair)
    ctx = _ctx(keypair, monkeypatch, verifyx_service)
    early = FakeLiumd(result=LocalVerifyUnavailable("transport", "closed"))

    answer = await liumd_shadow._facts_only(ctx, early.factory)

    assert isinstance(answer, LocalVerifyUnavailable)
    check.assert_awaited_once()
    repair.assert_not_awaited()
    assert len(early.intents) == 1


@pytest.mark.asyncio
async def test_fact_values_are_capped_in_the_log(keypair, monkeypatch, verifyx_service):
    long_name = "n" * (DETAIL_MAX_CHARS * 2)
    specs = {**SPECS, "docker": {"containers": [{"name": long_name, "container_id": "c1"}]}}
    ctx = _ctx(keypair, monkeypatch, verifyx_service, state=build_state(specs=specs))
    fake = FakeLiumd(
        facts={
            "docker": {
                "data": {"containers": [{"name": long_name, "status": "running"}]},
            }
        }
    )

    record = await _shadow(ctx, fake)

    entry = {c["field"]: c for c in record["facts"]}["docker.container_names"]
    assert entry["agree"] is True
    assert isinstance(entry["liumd"], str) and len(entry["liumd"]) == DETAIL_MAX_CHARS
    assert isinstance(entry["python"], str) and len(entry["python"]) == DETAIL_MAX_CHARS


@pytest.mark.asyncio
async def test_the_intent_mirrors_todays_steps_and_sizing(
    keypair, monkeypatch, verifyx_service, gpu_steps
):
    fake = FakeLiumd()
    ctx = _ctx(keypair, monkeypatch, verifyx_service, first_pass=True)

    await _shadow(ctx, fake, deadline_s=200.0)

    [intent] = fake.intents
    assert intent["miner_hotkey"] == "5Miner" and intent["executor_uuid"] == UUID
    assert intent["parallel_gpu"] is True
    assert intent["steps"]["matmul"] and intent["steps"]["verifyx"]
    # The budget is what the task has left, and the host is told to stop 30 s before it.
    [timeout] = fake.timeouts
    assert 199.0 < timeout <= 200.0
    assert intent["deadline_s"] == int(timeout) - 30


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sealed,fake_args,ok,events,matmul_agree,verifyx_agree,agree",
    [
        ("GPU-SPOOFED", dict(verifyx_ok=False), True, PASSED, False, False, False),
        (
            "challenge",
            {},
            False,
            [_event(VERIFYX, "VERIFYX_OK"), _event(CAPABILITY, "GPU_VERIFY_FAILED")],
            False,
            True,
            False,
        ),
        ("challenge", dict(matmul={"status": "skipped", "ms": 0}), True, PASSED, None, True, None),
        (
            "challenge",
            dict(
                matmul={
                    "status": "failed",
                    "ms": 5,
                    "exit_status": 1,
                    "stdout": "",
                    "stderr_tail": "",
                }
            ),
            True,
            PASSED,
            False,
            True,
            False,
        ),
        # Matmul timed out at its own 120 s cap while another step reached the suite deadline:
        # the agent keeps the step's time, so it is a failure, not a deadline cut.
        (
            "challenge",
            dict(
                matmul={"status": "timeout", "ms": 120_005, "error": "timed out after 120s"},
                deadline_hit=True,
            ),
            True,
            PASSED,
            False,
            True,
            False,
        ),
        # Cut at the suite deadline: the agent resets the step's time to 0; it never ran to a verdict.
        (
            "challenge",
            dict(
                matmul={"status": "timeout", "ms": 0, "error": "suite deadline reached"},
                deadline_hit=True,
            ),
            True,
            PASSED,
            None,
            True,
            None,
        ),
    ],
    ids=[
        "liumd-fails",
        "today-fails",
        "step-skipped",
        "step-failed",
        "own-cap-timeout",
        "deadline-cut",
    ],
)
async def test_agreement_per_step_and_overall(
    keypair,
    monkeypatch,
    verifyx_service,
    gpu_steps,
    sealed,
    fake_args,
    ok,
    events,
    matmul_agree,
    verifyx_agree,
    agree,
):
    ctx = _ctx(keypair, monkeypatch, verifyx_service, sealed=sealed)

    record = await _shadow(ctx, FakeLiumd(**fake_args), ok=ok, events=events)

    assert record["steps"]["matmul"].get("agree") is matmul_agree
    assert record["steps"]["verifyx"]["agree"] is verifyx_agree
    assert record["agree"] is agree


def test_only_a_step_cut_at_the_suite_deadline_is_not_run():
    own_cap = SimpleNamespace(status="timeout", ms=120005, error="timed out after 120s")
    cut = SimpleNamespace(status="timeout", ms=0, error="suite deadline reached")
    hit, not_hit = SimpleNamespace(deadline_hit=True), SimpleNamespace(deadline_hit=False)
    assert liumd_shadow._not_run_or_fail(own_cap, hit) == "fail"
    assert liumd_shadow._not_run_or_fail(own_cap, not_hit) == "fail"
    assert liumd_shadow._not_run_or_fail(cut, hit) == "not_run"
    assert liumd_shadow._not_run_or_fail(cut, not_hit) == "fail"


class _TodaysVerifyX:
    """Today's SSH transport, answering with the judged result the shadow gets too, then with
    each of `then` in turn (a cold-sample retry's samples)."""

    def __init__(self, judged, then=()):
        self.answers = [judged, *then]

    async def validate_verifyx_and_process_job(self, **_):
        data = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        return SimpleNamespace(data=data, error=None, diagnostics=None)


def _network_ema(download, upload=None):
    ema = NetworkEMA(ema_verifyx_download_speed=download, ema_verifyx_upload_speed=upload)
    return RentedExecutorsResponse(executors={}, network_ema={UUID: ema})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prev_ema,network,first_pass,today,retry,prior_fallbacks,prior_upload_kept",
    [
        # The reviewer's probe: raw success, but the EMA (100 → 75) falls under the floor.
        (100.0, {"download_speed": 50.0}, False, "fail", None, 0, 0),
        (100.0, {"download_speed": 50.0}, True, "fail", None, 0, 0),
        (None, {"download_speed": 50.0}, False, "fail", None, 0, 0),
        # A first pass on a never-measured host defers the floor to the first scored cycle.
        (None, {"download_speed": 50.0}, True, "pass", None, 0, 0),
        (300.0, {"download_speed": 900.0}, False, "pass", None, 0, 0),
        # A Cloudflare fallback with no reading keeps the stored EMA, under and over the floor.
        (80.0, {"download_speed": None, "cloudflare_fallback": True}, False, "fail", None, 0, 0),
        (150.0, {"download_speed": None, "cloudflare_fallback": True}, False, "pass", None, 0, 0),
        # Nothing stored and nothing read: the EMA stays unseeded and the check passes.
        (None, {"download_speed": None, "cloudflare_fallback": True}, False, "pass", None, 0, 0),
        # Never measured: today re-measures 50 then 150 Mbps and passes, where
        # the shadow's one 50 Mbps sample would fail. Not compared.
        (None, {"download_speed": 50.0}, False, "pass", {"download_speed": 150.0}, 0, 0),
        # A stored EMA: no retry today, so compared as ever.
        (100.0, {"download_speed": 50.0}, False, "fail", {"download_speed": 150.0}, 0, 0),
        # Past the package-fallback cap today's check scores the package reading as zero (EMA 150 →
        # 75, fail) while the shadow would read 1,000 Mbps and pass. Not compared.
        (
            150.0,
            {
                "download_speed": 1000.0,
                "capacity_download_speed": None,
                "cloudflare_fallback": True,
            },
            False,
            "fail",
            None,
            8,
            0,
        ),
        # Past the upload keep cap today's check feeds the 429's 0 (EMA 10 -> 5, fail) while the
        # shadow's verdict keeps the stored EMA and passes. Not compared.
        (
            2000.0,
            {"download_speed": 2100.0, "upload_speed": None, "cloudflare_upload_fallback": True},
            False,
            "fail",
            None,
            0,
            8,
        ),
    ],
    ids=[
        "ema-drops-under-floor",
        "first-pass-known-host",
        "never-measured-scored",
        "first-pass-deferred",
        "fast",
        "fallback-keeps-slow-ema",
        "fallback-keeps-fast-ema",
        "unseeded",
        "cold-retry-not-compared",
        "cold-retry-on-known-host",
        "package-fallback-cap-not-compared",
        "upload-fallback-cap-not-compared",
    ],
)
async def test_verifyx_verdict_is_the_checks_own_including_the_ema_gate(
    keypair,
    monkeypatch,
    verifyx_service,
    gpu_steps,
    prev_ema,
    network,
    first_pass,
    today,
    retry,
    prior_fallbacks,
    prior_upload_kept,
):
    verifyx_check._package_fallback_probes.clear()
    verifyx_check._kept_upload_probes.clear()
    if prior_fallbacks:
        verifyx_check._package_fallback_probes[("5Miner", UUID)] = prior_fallbacks
    if prior_upload_kept:
        verifyx_check._kept_upload_probes[("5Miner", UUID)] = prior_upload_kept
    # a disk reading that clears the floor: the retry check judges the disk of the sample it keeps (DiskSpaceCheck)
    retry_disk = {"total": 1000, "utilization": 50.0, "free": 500 * 1024 * 1024}
    judged = {"success": True, "ram": {}, "hard_disk": retry_disk, "network": network}
    retried = [{"success": True, "ram": {}, "hard_disk": retry_disk, "network": retry}] if retry else []
    verifyx_service.judged = judged
    rented = _network_ema(prev_ema, 10.0 if prior_upload_kept else None)
    ctx = _ctx(
        keypair,
        monkeypatch,
        verifyx_service,
        first_pass=first_pass,
        state=build_state(specs=SPECS, rented_data=rented),
    )
    # Today's verdict is the real check's, on the same judged result and the same stored EMA.
    todays_ctx = _ctx(
        keypair,
        monkeypatch,
        _TodaysVerifyX(judged, retried),
        first_pass=first_pass,
        state=build_state(specs=SPECS, rented_data=rented),
    )
    stored_before = rented.network_ema[UUID].model_dump()
    _idle_now(todays_ctx.services)
    checked = await VerifyXCheck().run(todays_ctx)
    if checked.passed and checked.updates["state"].verifyx_cold_retry is not None:
        # the cold retry, last before scoring, gives today's verdict on a cold first sample
        checked = await VerifyXColdRetryCheck().run(todays_ctx.model_copy(update=checked.updates))
    assert ("pass" if checked.passed else "fail") == today
    events = (
        [checked.event, _event(CAPABILITY, "GPU_VERIFY_OK")] if checked.passed else [checked.event]
    )
    tally_before = vvs.NETWORK_GATE_TALLY.probe_fallback

    fake = FakeLiumd()
    record = await _shadow(ctx, fake, ok=checked.passed, events=events)

    entry = record["steps"]["verifyx"]
    assert entry["today"] == today
    if prev_ema is None:
        # never measured: today's check may re-measure (DAH-2959), so the shadow does not compare
        assert entry.get("agree") is None
        assert entry["liumd_reason"] == "cold_sample_retry"
        assert "liumd_verdict" not in entry
        # a failed run with no other GPU step to compare sends no intent at all
        assert not fake.intents or fake.intents[0]["steps"]["verifyx"] is None
    elif prior_fallbacks:
        assert entry.get("agree") is None
        assert entry["liumd_reason"] == "package_fallback_cap"
    elif prior_upload_kept:
        assert entry.get("agree") is None
        assert entry["liumd_reason"] == "upload_fallback_cap"
    else:
        assert entry["liumd_verdict"] == today
        assert entry["agree"] is True
        if today == "fail":
            assert entry["liumd_reason"] == "network_too_slow"
    # The stored EMA and the live tally are read, never written.
    assert rented.network_ema[UUID].model_dump() == stored_before
    assert vvs.NETWORK_GATE_TALLY.probe_fallback == tally_before


@pytest.mark.asyncio
async def test_an_outdated_verifyx_library_disagrees(
    keypair, monkeypatch, verifyx_service, gpu_steps
):
    fake = FakeLiumd(lib_sha="old")

    record = await _shadow(_ctx(keypair, monkeypatch, verifyx_service), fake, events=PASSED)

    expected = {"liumd_reason": "lib_mismatch", "agree": False}
    assert expected.items() <= record["steps"]["verifyx"].items()


@pytest.mark.asyncio
async def test_all_cards_mode_does_not_compare_the_matmul(
    keypair, monkeypatch, verifyx_service, gpu_steps
):
    monkeypatch.setattr(settings, "MATMUL_ALLCARDS_CHECK_ENABLED", True)
    fake = FakeLiumd()

    record = await _shadow(_ctx(keypair, monkeypatch, verifyx_service), fake)

    assert fake.intents[0]["steps"]["matmul"] is None
    assert record["steps"]["matmul"]["liumd_reason"] == "allcards_ssh"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "events,ok,reason,extra",
    [
        (
            [
                _event(VERIFYX, "VERIFYX_SKIPPED_ACTIVE_FILLER"),
                _event(CAPABILITY, "GPU_VERIFY_SKIPPED_ACTIVE_FILLER"),
            ],
            True,
            "workload",
            {},
        ),
        (
            [_event(VERIFYX, "VERIFYX_OK"), _event(CAPABILITY, "GPU_VERIFY_SKIPPED_RENTED")],
            True,
            "workload",
            {},
        ),
        ([], True, "compared", {}),
        ([_event("gpu.count", "GPU_COUNT_MISMATCH")], False, "compared", {}),
        (PASSED, True, "workload", {"rented": True}),
        (PASSED, True, "no_budget", {"deadline_s": 59.0}),
        # Only reserved dev executors run the shadow: a rentable executor never does, idle or not.
        (PASSED, True, "not_reserved", {"reserved": ""}),
        (PASSED, True, "not_reserved", {"reserved": "5Miner/other-dev/10.0.0.5/2200"}),
        (
            PASSED,
            True,
            "not_reserved",
            {"reserved": "5Miner/other-dev/10.0.0.5/2200", "rented": True},
        ),
        # UUIDs are miner-chosen: the reserved UUID under another miner or endpoint is not it.
        (PASSED, True, "not_reserved", {"reserved": f"5OtherMiner/{UUID}/10.0.0.5/2200"}),
        (PASSED, True, "not_reserved", {"reserved": f"5Miner/{UUID}/10.0.0.9/2200"}),
        (PASSED, True, "not_reserved", {"reserved": f"5Miner/{UUID}/10.0.0.5/2201"}),
    ],
    ids=[
        "filler",
        "rented-by-event",
        "no-events",
        "stopped-before-gpu",
        "rented-by-snapshot",
        "no-budget",
        "allowlist-empty",
        "rentable-idle",
        "rentable-rented",
        "same-uuid-other-miner",
        "same-uuid-other-address",
        "same-uuid-other-ssh-port",
    ],
)
async def test_no_gpu_work_where_today_ran_none(
    keypair, monkeypatch, verifyx_service, events, ok, reason, extra
):
    fake = FakeLiumd()
    extra = dict(extra)
    if "reserved" in extra:
        monkeypatch.setattr(settings, "LIUMD_SHADOW_RESERVED_EXECUTORS", extra.pop("reserved"))
    state = None
    if extra.pop("rented", False):
        pod = {"pod_id": "p1", "container_name": "c1"}
        node = {
            "miner_hotkey": "5Miner",
            "executor_ip_address": "10.0.0.5",
            "executor_ip_port": "8001",
            "pods": [pod],
        }
        rented = RentedExecutorsResponse.model_validate({"executors": {UUID: node}})
        state = build_state(specs=SPECS, rented_data=rented)
    ctx = _ctx(keypair, monkeypatch, verifyx_service, state=state)

    record = await _shadow(ctx, fake, ok=ok, events=events, **extra)

    if reason == "compared":
        assert record["outcome"] == "compared" and record["agree"] is None
        assert fake.intents
    else:
        assert (record["outcome"], record["reason"]) == ("skipped", reason)
        assert fake.intents == []


@pytest.mark.parametrize("entry", [UUID, f"5Miner/{UUID}/10.0.0.5", f"5Miner/{UUID}/10.0.0.5/ssh"])
@pytest.mark.asyncio
async def test_a_malformed_reserved_entry_runs_nothing(
    keypair, monkeypatch, verifyx_service, entry
):
    monkeypatch.setattr(settings, "LIUMD_SHADOW_RESERVED_EXECUTORS", f"{RESERVED},{entry}")
    fake = FakeLiumd()

    record = await _shadow(_ctx(keypair, monkeypatch, verifyx_service), fake)

    assert (record["outcome"], record["reason"]) == ("error", "internal_error")
    assert "LIUMD_SHADOW_RESERVED_EXECUTORS" in record["detail"]
    assert fake.intents == []


@pytest.mark.asyncio
async def test_a_host_that_outlives_the_task_budget_is_cut_off(
    keypair, monkeypatch, verifyx_service
):
    monkeypatch.setattr(liumd_shadow, "MIN_BUDGET_SECONDS", 0)

    async def never(intent):
        await asyncio.Event().wait()

    started = time.monotonic()
    record = await asyncio.wait_for(
        _shadow(
            _ctx(keypair, monkeypatch, verifyx_service), FakeLiumd(result=never), deadline_s=0.2
        ),
        5,
    )

    assert (record["outcome"], record["reason"]) == ("unavailable", "timeout")
    assert time.monotonic() - started < 2


@pytest.mark.asyncio
async def test_refusals_and_unavailability_are_logged_outcomes(
    keypair, monkeypatch, verifyx_service, gpu_steps
):
    refused = LiumdRefusal(
        exit_status=5, error="busy", detail="another verify", echoed=True, round_trip_ms=4
    )
    ctx = _ctx(keypair, monkeypatch, verifyx_service)
    record = await _shadow(ctx, FakeLiumd(result=refused))
    assert (record["outcome"], record["reason"], record["exit_status"]) == ("refused", "busy", 5)
    # The native matmul generator is freed on every way out, not only after a judged answer.
    ctx.services.validation.wrapper.free.assert_called_once_with("ptr")

    gone = LocalVerifyUnavailable("not_supported", "exit 127: no liumd on this host")
    ctx = _ctx(keypair, monkeypatch, verifyx_service)
    record = await _shadow(ctx, FakeLiumd(result=gone))
    assert (record["outcome"], record["reason"]) == ("unavailable", "not_supported")
    ctx.services.validation.wrapper.free.assert_called_once_with("ptr")


# --- the GPU evidence document ---------------------------------------------------------------


def _evidence_card(
    index=0,
    *,
    uuid="GPU-1",
    pci="0000:31:00.0",
    model="NVIDIA L4",
    vram_mb=22565,
    started=0,
    first=100,
    finished=2377,
):
    return {
        "index": index,
        "uuid": uuid,
        "pci": pci,
        "model": model,
        "vram_mb": vram_mb,
        "driver": "595.112.07",
        "timing": {
            "started_at_ms": started,
            "first_result_at_ms": first,
            "finished_at_ms": finished,
            "ms": finished - started,
        },
        "sources": {
            "nvml": {
                "status": "agree",
                "uuid": uuid,
                "pci": pci,
                "model": model,
                "vram_mb": vram_mb,
                "error": None,
            },
            "proc": {"status": "ok", "uuid": uuid, "pci": pci, "model": model, "irq": "0"},
            "sysfs": {"status": "ok", "vendor": "0x10de", "device": "0x27b8"},
            "gpusig": None,
        },
        "mismatches": [],
    }


def _evidence(*cards, wall=2377):
    return {
        "schema": "lium.evidence/1",
        "mode": "shadow",
        "run_id": "run-1",
        "gpus": list(cards),
        "timing": {"worker_count": 1, "first_result_spread_ms": None, "wall_clock_ms": wall},
        "would_fail": False,
        "reasons": [],
    }


def test_a_clean_evidence_document_has_no_would_fail():
    judged = evaluate_evidence(_evidence(_evidence_card()), 1)

    assert (judged["present"], judged["claimed_count"], judged["evidence_count"]) == (True, 1, 1)
    assert judged["reasons"] == [] and judged["would_fail"] is False
    assert judged["first_result_spread_ms"] is None
    assert judged["wall_clock_ms"] == 2377


def test_executor_would_fail_reasons_are_carried_into_the_shadow_verdict():
    document = _evidence(_evidence_card())
    document["would_fail"] = True
    document["reasons"] = ["card 7 is claimed but has no ok matmul result"]

    judged = evaluate_evidence(document, 1)

    assert judged["executor_would_fail"] is True
    assert judged["executor_reasons"] == ["card 7 is claimed but has no ok matmul result"]
    assert "executor_would_fail" in judged["reasons"]
    assert "card 7 is claimed but has no ok matmul result" in judged["reasons"]
    assert judged["would_fail"] is True


def test_a_single_card_run_without_a_timing_sample_is_not_a_wall_clock_failure():
    card = _evidence_card()
    card.pop("timing")
    document = _evidence(card, wall=0)
    document["timing"]["worker_count"] = 0

    judged = evaluate_evidence(document, 1)

    assert judged["wall_clock_ms"] == 0
    assert judged["reasons"] == [] and judged["would_fail"] is False


def test_a_claimed_card_with_no_result_is_a_reason():
    judged = evaluate_evidence(_evidence(_evidence_card()), 2)

    assert judged["evidence_count"] == 1
    assert "missing_card" in judged["reasons"] and judged["would_fail"] is True


def test_a_duplicate_uuid_or_pci_is_a_reason():
    same_uuid = _evidence(
        _evidence_card(0, uuid="GPU-1"), _evidence_card(1, uuid="GPU-1", pci="0000:32:00.0")
    )
    assert "duplicate_uuid" in evaluate_evidence(same_uuid, 2)["reasons"]

    same_pci = _evidence(
        _evidence_card(0, uuid="GPU-1", pci="0000:31:00.0"),
        _evidence_card(1, uuid="GPU-2", pci="0000:31:00.0"),
    )
    judged = evaluate_evidence(same_pci, 2)
    assert "duplicate_pci" in judged["reasons"] and judged["would_fail"] is True


def test_a_source_that_disagrees_with_the_card_is_a_reason():
    card = _evidence_card()
    card["sources"]["nvml"]["uuid"] = "GPU-OTHER"
    assert "nvml_uuid_mismatch" in evaluate_evidence(_evidence(card), 1)["reasons"]

    card = _evidence_card()
    card["sources"]["nvml"]["vram_mb"] = 1024
    assert "nvml_vram_mismatch" in evaluate_evidence(_evidence(card), 1)["reasons"]

    card = _evidence_card()
    card["sources"]["proc"]["pci"] = "0000:99:00.0"
    assert "proc_pci_mismatch" in evaluate_evidence(_evidence(card), 1)["reasons"]

    card = _evidence_card()
    card["sources"]["proc"]["model"] = "NVIDIA H100"
    judged = evaluate_evidence(_evidence(card), 1)
    assert "proc_model_mismatch" in judged["reasons"] and judged["would_fail"] is True


def test_a_missing_proc_or_sysfs_source_is_a_reason():
    card = _evidence_card()
    card["sources"]["proc"] = None
    card["sources"]["sysfs"] = None

    judged = evaluate_evidence(_evidence(card), 1)

    assert "proc_source_missing" in judged["reasons"]
    assert "sysfs_source_missing" in judged["reasons"]
    assert judged["would_fail"] is True


def test_a_card_model_that_differs_from_the_claim_is_a_reason():
    judged = evaluate_evidence(_evidence(_evidence_card()), 1, claimed_model="NVIDIA H100")

    assert "claimed_model_mismatch" in judged["reasons"]
    assert judged["would_fail"] is True


def test_a_first_result_spread_over_the_configured_limit_is_a_reason():
    cards = [
        _evidence_card(0, first=1_000),
        _evidence_card(1, uuid="GPU-2", pci="0000:32:00.0", first=1_006),
    ]

    judged = evaluate_evidence(_evidence(*cards, wall=10_000), 2, spread_fail_ms=5)

    assert judged["first_result_spread_ms"] == 6
    assert "spread_over_limit" in judged["reasons"] and judged["would_fail"] is True


def test_a_wall_clock_under_the_configured_floor_is_a_reason():
    judged = evaluate_evidence(_evidence(_evidence_card(), wall=9), 1, wall_clock_min_ms=10)

    assert judged["wall_clock_ms"] == 9
    assert "wall_clock_too_short" in judged["reasons"] and judged["would_fail"] is True


@pytest.mark.parametrize("value", [None, "junk", 7, [], {"gpus": "nope"}, {"gpus": None}])
def test_malformed_evidence_is_ignored_not_fatal(value):
    judged = evaluate_evidence(value, 1)

    assert judged["reasons"] == [] and judged["would_fail"] is False


@pytest.mark.asyncio
async def test_shadow_logs_one_evidence_line_and_keeps_the_verdict(
    keypair, monkeypatch, verifyx_service, gpu_steps, caplog
):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", "shadow")
    fake = FakeLiumd(evidence=_evidence(_evidence_card()))

    with caplog.at_level(logging.INFO, logger=liumd_shadow.__name__):
        record = await _shadow(_ctx(keypair, monkeypatch, verifyx_service), fake)

    assert record["outcome"] == "compared" and record["agree"] is True
    assert "_evidence" not in record
    [line] = [r for r in caplog.records if r.getMessage() == EVIDENCE_SHADOW_EVENT]
    extra = line.msg.extra
    assert extra["executor_uuid"] == UUID and extra["address"] == "10.0.0.5"
    assert (extra["claimed_count"], extra["evidence_count"]) == (1, 1)
    assert extra["reasons"] == [] and extra["would_fail"] is False
    assert extra["first_result_spread_ms"] is None and extra["wall_clock_ms"] == 2377
    assert extra["mode"] == "shadow" and extra["transport"] == "liumd_evidence"


@pytest.mark.asyncio
async def test_evidence_that_would_fail_never_changes_the_result(
    keypair, monkeypatch, verifyx_service, gpu_steps, caplog
):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", "shadow")
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_EVIDENCE_WALL_CLOCK_MIN_MS", 150)
    fake = FakeLiumd(evidence=_evidence(_evidence_card(), wall=149))

    with caplog.at_level(logging.INFO, logger=liumd_shadow.__name__):
        record = await _shadow(_ctx(keypair, monkeypatch, verifyx_service), fake)

    assert record["outcome"] == "compared" and record["agree"] is True
    [line] = [r for r in caplog.records if r.getMessage() == EVIDENCE_SHADOW_EVENT]
    assert line.msg.extra["would_fail"] is True
    assert "wall_clock_too_short" in line.msg.extra["reasons"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["off", "warn", "enforce"])
async def test_only_shadow_reads_evidence(
    keypair, monkeypatch, verifyx_service, gpu_steps, caplog, mode
):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", mode)
    fake = FakeLiumd(evidence=_evidence(_evidence_card()))

    with caplog.at_level(logging.INFO, logger=liumd_shadow.__name__):
        record = await _shadow(_ctx(keypair, monkeypatch, verifyx_service), fake)

    assert record["outcome"] == "compared"
    assert not [r for r in caplog.records if r.getMessage() == EVIDENCE_SHADOW_EVENT]


@pytest.mark.asyncio
async def test_malformed_evidence_never_breaks_the_comparison(
    keypair, monkeypatch, verifyx_service, gpu_steps, caplog
):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_EVIDENCE_MODE", "shadow")
    fake = FakeLiumd(evidence={"gpus": "nope"})

    with caplog.at_level(logging.INFO, logger=liumd_shadow.__name__):
        record = await _shadow(_ctx(keypair, monkeypatch, verifyx_service), fake)

    assert record["outcome"] == "compared" and record["agree"] is True
    [line] = [r for r in caplog.records if r.getMessage() == EVIDENCE_SHADOW_EVENT]
    assert line.msg.extra["reasons"] == [] and line.msg.extra["would_fail"] is False


# --- scoring: identical with the flag on and off ----------------------------------------------


class _Shell:
    ssh_client = object()

    def __init__(self, **_):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _result() -> JobResult:
    return JobResult(
        executor_info=EXECUTOR_INFO,
        score=3.25,
        job_score=1.5,
        job_batch_id="batch-1",
        log_status="info",
        log_text="ok",
        gpu_model="H100",
        gpu_count=1,
    )


async def _cycle(pipeline_ctx, *, ok=True, events=PASSED, first_pass=False) -> JobResult:
    service = TaskService.__new__(TaskService)
    service.ssh_service = MagicMock(decrypt_payload=MagicMock(return_value="key"))
    service.attestation_service = MagicMock(
        prepare_host_policy=AsyncMock(return_value=HostPolicyResult())
    )
    service.redis_service = MagicMock()
    service.pipeline_factory = MagicMock()
    service.pipeline_factory.build_context = AsyncMock(return_value=pipeline_ctx)
    service.pipeline_factory.build_pipeline.return_value = MagicMock(
        run=AsyncMock(return_value=(ok, events, pipeline_ctx))
    )
    handler = MagicMock()
    handler.return_value.handle_result = AsyncMock(side_effect=lambda **_: _result())
    with (
        patch.object(task_service_module, "InteractiveShellService", _Shell),
        patch.object(task_service_module, "ResultHandler", handler),
    ):
        return await service.create_task(
            miner_info=MinerJobRequestPayload(
                job_batch_id="batch-1",
                miner_hotkey="5Miner",
                miner_coldkey="5Cold",
                miner_address="10.0.0.5",
                miner_port=8080,
                executors=[],
            ),
            executor_info=pipeline_ctx.executor,
            keypair=MagicMock(ss58_address="5Val"),
            private_key="key",
            public_key="pub",
            encrypted_files=MagicMock(),
            rented_data=MagicMock(),
            default_docker_image_digests={},
            first_pass=first_pass,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "liumd",
    [
        pytest.param(dict(), id="liumd-agrees"),
        pytest.param(dict(verifyx_ok=False, lib_sha="old"), id="liumd-disagrees"),
        pytest.param(dict(result=RuntimeError("boom")), id="shadow-crashes"),
    ],
)
async def test_the_result_is_identical_with_the_shadow_on_and_off(
    keypair, monkeypatch, verifyx_service, liumd
):
    fake = FakeLiumd(**liumd)
    monkeypatch.setattr(liumd_shadow, "_default_client", fake.factory)
    ctx = _ctx(keypair, monkeypatch, verifyx_service)

    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_SHADOW", False)
    off = await _cycle(ctx)
    assert fake.intents == []

    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_SHADOW", True)
    on = await _cycle(ctx)
    assert len(fake.intents) == 1

    assert on.model_dump() == off.model_dump()
    assert (on.score, on.job_score) == (3.25, 1.5)


@pytest.mark.asyncio
async def test_flag_off_or_dry_run_never_calls_the_shadow(keypair, monkeypatch, verifyx_service):
    shadow = AsyncMock()
    monkeypatch.setattr(task_service_module, "run_liumd_shadow", shadow)
    ctx = _ctx(keypair, monkeypatch, verifyx_service)

    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_SHADOW", False)
    await _cycle(ctx)
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_SHADOW", True)
    monkeypatch.setattr(settings, "DRY_RUN", True)
    await _cycle(ctx)
    assert shadow.await_count == 0

    monkeypatch.setattr(settings, "DRY_RUN", False)
    # An express-lane first pass publishes only after create_task returns: no shadow there.
    await _cycle(ctx, first_pass=True)
    assert shadow.await_count == 0

    await _cycle(ctx, ok=False, events=PASSED[:1])
    [call] = shadow.await_args_list
    assert call.args == (ctx,)
    assert call.kwargs["ok"] is False and call.kwargs["events"] == PASSED[:1]


@pytest.mark.asyncio
async def test_a_failed_post_scrape_read_is_not_overwritten_by_a_later_gpu_answer(
    keypair, monkeypatch, verifyx_service, shadow_on, gpu_steps
):
    ctx = _ctx(keypair, monkeypatch, verifyx_service)
    _, ctx = _with_facts_task(ctx, FakeLiumd(result=LocalVerifyUnavailable("transport", "closed")))
    late = FakeLiumd()

    record = await _shadow(ctx, late)

    assert (record["outcome"], record["reason"]) == ("unavailable", "transport")
    assert late.intents
