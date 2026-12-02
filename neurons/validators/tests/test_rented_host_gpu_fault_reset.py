"""A rented node whose own scrape finds the GPU runtime dead on the host is reset (marked inactive).

Node bcf6eb87 (28 Sep): NVML dead on the host, every cycle halted at the scrape with SCRAPE_FAILED_DRIVER, which
carried no reset, so the executor stayed active and the renter's pod kept billing. The cycle never reached
TenantEnforcementCheck, whose POD_NOT_RUNNING is the reset a rented node gets.

Each cycle runs the scrape, the fingerprint and the rented check through the real Pipeline, and the outcome goes
through the real ResultHandler into a RedisService on fakeredis, so the assertions read the reset the backend is sent
(RESET_VERIFIED_JOB_CHANNEL) — the publish that marks the executor inactive.
"""

import asyncio
import json
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis

from neurons.validators.src.services.task.checks import machine_spec_scrape
from neurons.validators.src.services.task.checks.gpu_fingerprint import GpuFingerprintCheck
from neurons.validators.src.services.task.checks.machine_spec_scrape import MachineSpecScrapeCheck
from neurons.validators.src.services.task.checks.rented_machine import TenantEnforcementCheck
from neurons.validators.src.services.task.messages import MachineSpecMessages as Msg
from neurons.validators.src.services.task.pipeline import Pipeline
from neurons.validators.src.services.task.result_handler import ResultHandler
from neurons.validators.src.services.task.runner import SSHCommandResult
from services.local_verify_client import LocalVerifyAnswer
from services.redis_service import RESET_VERIFIED_JOB_CHANNEL, VERIFIED_JOB_COUNT_KEY, RedisService
from services.ssh_service import SSHService
from test_rented_machine_check import (
    DummyBackendClient,
    DummyScoreCalculator,
    DummySSHClient,
    MockContainerCleanup,
    build_rented_data,
)

from helpers import build_context_config, build_services, build_state

EXECUTOR = "executor-123"
# build_rented_data's owner of the rental
RENTAL_OWNER = "miner-hotkey"
ENCRYPT_KEY = "test-encrypt-key"
POD_ID = "pod-1"
# repr() of the shipped scrape's NVMLError (machine_scrape.py): the class name and the nvml.h return code


def _driver_report(gpu_scrape_error: str) -> str:
    return json.dumps(
        {
            "error": "no_gpu_details",
            "data": {"data_gpu": {"gpu_count": 0, "gpu_details": []}, "gpu_scrape_error": gpu_scrape_error},
        }
    )


NO_GPU_REPORT = json.dumps({"error": "no_gpu_details", "data": {"data_gpu": {"gpu_count": 0, "gpu_details": []}}})
HEALTHY_SPECS = {
    "gpu": {"count": 1, "details": [{"name": "NVIDIA RTX 4090", "uuid": "GPU-abc123"}]},
    "gpu_processes": [],
}


def _scrape_result(*, stdout: str, exit_code: int) -> SSHCommandResult:
    return SSHCommandResult(
        command="scrape.sh",
        command_id="cmd-1",
        exit_code=exit_code,
        stdout=stdout,
        stderr="",
        duration_ms=100,
        started_at=datetime.now(UTC),
        finished_at=datetime.now(UTC),
        success=exit_code == 0,
    )


class _Runner:
    def __init__(self, result: SSHCommandResult):
        self.result = result

    async def run(self, command, timeout=300, retryable=False, stdin_text=None):
        return self.result


class _Sink:
    async def emit(self, event) -> None:
        return None


def _redis_service() -> RedisService:
    service = RedisService.__new__(RedisService)
    service.redis = FakeRedis(server=FakeServer())
    service.lock = asyncio.Lock()
    service.publish = AsyncMock()
    return service




def _liumd_specs(scrape: SSHCommandResult) -> dict:
    """The specs a liumd answer would carry for this test's legacy scrape result."""
    if scrape.success and scrape.stdout:
        try:
            return json.loads(SSHService().decrypt_payload(ENCRYPT_KEY, scrape.stdout))
        except Exception:  # noqa: BLE001 - a fixture that does not decrypt is empty specs
            return {}
    try:
        report = json.loads(scrape.stdout)
    except Exception:  # noqa: BLE001 - a fixture without a report is empty specs
        return {}
    data = report.get("data") or {}
    gpu = data.get("data_gpu") or {}
    specs = {"gpu": {"count": gpu.get("gpu_count") or 0, "details": gpu.get("gpu_details") or []}}
    if data.get("gpu_scrape_error"):
        specs["gpu_scrape_error"] = data["gpu_scrape_error"]
    return specs


def _start_liumd_with(scrape: SSHCommandResult):
    answer = LocalVerifyAnswer(
        nonce="nonce",
        executor_uuid=EXECUTOR,
        executor_version="liumd/0.1.0",
        elapsed_ms=1,
        deadline_hit=False,
        steps={},
        round_trip_ms=2,
        specs=_liumd_specs(scrape),
    )

    async def done():
        return answer

    task = asyncio.ensure_future(done())
    return lambda _ctx: task

async def _cycle(
    context_factory,
    service,
    *,
    scrape: SSHCommandResult,
    rented: bool = True,
    enabled=True,
    miner_hotkey: str = RENTAL_OWNER,
):
    """One validation cycle as the service runs it: the record from Redis, the checks through the Pipeline, the
    outcome persisted by the ResultHandler."""
    verified = await service.get_verified_job_info("hk", EXECUTOR)
    containers = [{"name": "tenant-123", "pod_id": POD_ID}] if rented else []
    ctx = context_factory(
        miner_hotkey=miner_hotkey,
        services=build_services(
            ssh=SSHService(),
            score_calculator=DummyScoreCalculator(actual_score=1.0, job_score=1.0, warning=""),
            container_cleanup=MockContainerCleanup(),
            backend=DummyBackendClient(active=True),
        ),
        config=build_context_config(machine_scrape_filename="scrape.sh", obfuscation_keys={}),
        state=build_state(
            remote_dir="/remote",
            rented_data=build_rented_data(EXECUTOR, {"containers": containers, "owner_flag": False}),
        ),
        runner=_Runner(scrape),
        ssh=DummySSHClient(pod_running=True),
        encrypt_key=ENCRYPT_KEY,
        verified=verified,
        collateral_deposited=True,
        is_rental_succeed=True,
        contract_version="v1.0.0",
    )
    with (
        patch.object(machine_spec_scrape.settings, "RENTED_HOST_GPU_FAULT_RESET_ENABLED", enabled),
        patch("neurons.validators.src.services.task.liumd_facts.start_liumd_facts", _start_liumd_with(scrape)),
    ):
        ok, events, ctx = await Pipeline(
            [MachineSpecScrapeCheck(), GpuFingerprintCheck(), TenantEnforcementCheck()], _Sink()
        ).run(ctx)
    await ResultHandler(redis_service=service, dry_run=False)._persist_verification_data(
        miner_hotkey="hk", executor_id=EXECUTOR, verified_job_info=verified, context=ctx, success=ok
    )
    if not ok:
        print("DEBUG EVENT", events[-1].reason_code, events[-1].what_we_saw)
    return ok, events[-1], ctx


def _resets(service: RedisService) -> list[dict]:
    return [
        call.args[1] for call in service.publish.await_args_list if call.args[0] == RESET_VERIFIED_JOB_CHANNEL
    ]


async def _record(service: RedisService) -> dict:
    return json.loads(await service.redis.hget(VERIFIED_JOB_COUNT_KEY, f"hk:{EXECUTOR}"))


HEALTHY = _scrape_result(stdout=SSHService()._encrypt(ENCRYPT_KEY, json.dumps(HEALTHY_SPECS)), exit_code=0)
DRIVER = Msg.SCRAPE_FAILED_DRIVER.reason


@pytest.mark.parametrize(
    ("stdout", "reason_code", "gpu_scrape_error"),
    [
        pytest.param(NO_GPU_REPORT, Msg.SCRAPE_FAILED_NO_GPU.reason, None, id="zero-gpus"),
        pytest.param(_driver_report("NVMLError(9)"), DRIVER, "NVMLError(9)", id="driver-not-loaded"),
        pytest.param(_driver_report("NVMLError(15)"), DRIVER, "NVMLError(15)", id="gpu-lost"),
        pytest.param(_driver_report("NVMLError(16)"), DRIVER, "NVMLError(16)", id="reset-required"),
        pytest.param(_driver_report("NVMLError(28)"), DRIVER, "NVMLError(28)", id="gpu-not-found"),
    ],
)
@pytest.mark.asyncio
async def test_a_dead_gpu_runtime_on_a_rented_node_marks_the_executor_inactive(
    context_factory, stdout, reason_code, gpu_scrape_error
):
    service = _redis_service()
    ok, _, _ = await _cycle(context_factory, service, scrape=HEALTHY)
    assert ok is True and _resets(service) == []

    ok, event, ctx = await _cycle(context_factory, service, scrape=_scrape_result(stdout=stdout, exit_code=1))

    assert ok is False
    assert event.reason_code == reason_code
    assert event.check_id == MachineSpecScrapeCheck.check_id
    assert event.what_we_saw["host_gpu_fault_reset"] is True
    [reset] = _resets(service)
    assert reset["executor_uuid"] == EXECUTOR
    assert reset["reason_code"] == reason_code
    assert reset["check_id"] == MachineSpecScrapeCheck.check_id
    evidence = {
        "pod_id": POD_ID,
        "rented_pod_ids": [POD_ID],
        "scrape_error": "no_gpu_details",
        "executor_ip": ctx.executor.address,
        "executor_port": ctx.executor.port,
        "job_batch_id": ctx.config.job_batch_id,
    }
    if gpu_scrape_error is not None:
        evidence["gpu_scrape_error"] = gpu_scrape_error
    assert reset["evidence"] == evidence
    record = await _record(service)
    assert (record["count"], record["uuids"]) == (0, "GPU-abc123")


