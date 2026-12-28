import asyncio
import json
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import asyncssh
import pytest
from core.config import settings
from datura.requests.validator_requests import upload_nonce_issued_at
from neurons.validators.src.core.docker_utils import ContainerDeathDiagnostics
from neurons.validators.src.protocol.vc_protocol.compute_requests import (
    CPU_QUOTA_EXCEEDS_HOST_REASON,
    GPU_RUNTIME_DEVICE_FAULT_REASON,
    GPU_RUNTIME_NVML_MISMATCH_REASON,
    HOST_PACKAGE_INDEX_UNREACHABLE_REASON,
    ExecutorHealthCheckResponse,
    FillerRunActiveResponse,
)
from neurons.validators.src.services.container_cleanup import ContainerCleanup
from neurons.validators.src.services.task.checks.rental_verification import RentalVerificationCheck
from neurons.validators.src.services.task.checks.sshd_bootstrap import remove_lium_fillers
from neurons.validators.src.services.task.messages import CYCLE_END_READ_REASONS
from neurons.validators.src.services.task.messages import RentalVerificationMessages as Msg
from neurons.validators.src.services.task.pipeline import CheckResult, Context

from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse, RentedPod
from tests.helpers import build_services, build_state


class DummyBackendClient:
    def __init__(
        self,
        *,
        response: ExecutorHealthCheckResponse | None,
        filler_run_active: FillerRunActiveResponse | None = None,
    ):
        self.response = response
        self.called_with: dict | None = None
        self.filler_run_active = filler_run_active
        self.filler_run_active_calls: list[str] = []
        self.filler_run_container_missing_flags: list[bool] = []
        self.filler_run_boot_ids: list[str | None] = []
        self.filler_run_move_params: list[tuple[bool, datetime | None]] = []
        # the backend's rented list read now (get_rented_executors_now); None: it did not answer
        self.rented_now: RentedExecutorsResponse | None = None

    async def get_rented_executors_now(self) -> RentedExecutorsResponse | None:
        return self.rented_now

    async def get_filler_run_active(
        self,
        filler_run_id: str,
        *,
        container_missing: bool = False,
        boot_id: str | None = None,
        gpu_set_moved: bool = False,
        check_started_at: datetime | None = None,
    ) -> FillerRunActiveResponse | None:
        self.filler_run_active_calls.append(filler_run_id)
        self.filler_run_container_missing_flags.append(container_missing)
        self.filler_run_boot_ids.append(boot_id)
        self.filler_run_move_params.append((gpu_set_moved, check_started_at))
        return self.filler_run_active

    async def check_executor_health(
        self,
        miner_address: str,
        miner_port: int,
        miner_hotkey: str,
        container_port: int,
        host_port: int | None = None,
        executor_id: str | None = None,
        rental_in_progress: bool = False,
        gpu_uuids: list[str] | None = None,
        cpu_count: int | None = None,
        loopback_plugin: str | None = None,
        upload_nonce: str | None = None,
        timeout: int = 300,
    ):
        self.timeout = timeout
        self.called_with = {
            "miner_address": miner_address,
            "miner_port": miner_port,
            "miner_hotkey": miner_hotkey,
            "container_port": container_port,
            "host_port": host_port,
            "executor_id": executor_id,
            "rental_in_progress": rental_in_progress,
            "gpu_uuids": gpu_uuids,
            "cpu_count": cpu_count,
            "loopback_plugin": loopback_plugin,
            "upload_nonce": upload_nonce,
        }
        return self.response


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "v2_enabled, v3_enabled, alias",
    [(True, False, "vloopback:v2"), (True, True, "vloopback:v3"), (False, True, "vloopback")],
    ids=["v2", "v3", "legacy-when-v2-switch-off"],
)
async def test_rental_verification_selects_loopback_alias_from_the_switches(
    context_factory, monkeypatch, v2_enabled, v3_enabled, alias
):
    # Arrange
    backend = DummyBackendClient(response=ExecutorHealthCheckResponse(success=True, error=None, details={}))
    services = build_services(backend=backend, container_cleanup=ContainerCleanup())
    ctx = context_factory(services=services, state=build_state(specs={"verified_ports": [8080]}))
    monkeypatch.setattr(settings, "LOOPBACK_PLUGIN_V2_ENABLED", v2_enabled)
    monkeypatch.setattr(settings, "LOOPBACK_PLUGIN_V3_ENABLED", v3_enabled)

    # Act
    result = await RentalVerificationCheck().run(ctx)

    # Assert: the backend probes the plugin selected for new rental volumes by this validator.
    assert result.passed is True
    assert backend.called_with["loopback_plugin"] == alias


@pytest.mark.asyncio
@pytest.mark.parametrize("axon_version, dated", [(10_005_000, True), (9_010_001, False)])
async def test_the_backend_upload_is_dated_for_a_miner_that_relays_the_nonce(
    context_factory, monkeypatch, axon_version, dated
):
    # DAH-6606: the backend's health-check upload carried no nonce, so the executor could not require one
    from clients.subtensor_client import SubtensorClient

    backend = DummyBackendClient(response=ExecutorHealthCheckResponse(success=True, error=None, details={}))
    services = build_services(backend=backend, container_cleanup=ContainerCleanup())
    ctx = context_factory(services=services, state=build_state(specs={"verified_ports": [8080]}))
    miner = SimpleNamespace(hotkey=ctx.miner_hotkey, axon_info=SimpleNamespace(version=axon_version))
    fake = SimpleNamespace(miners=[miner], hotkeys_routed_via_central_miner=frozenset())
    monkeypatch.setattr(SubtensorClient, "get_instance", classmethod(lambda cls: fake))

    await RentalVerificationCheck().run(ctx)

    issued_at = upload_nonce_issued_at(backend.called_with["upload_nonce"])
    assert (issued_at is not None and abs(issued_at - time.time()) < 5) if dated else issued_at is None


@pytest.mark.asyncio
async def test_rental_verification_always_calls_backend(context_factory):
    """Rental verification always asks the backend; there is no setting that skips it."""
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={})
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [8080]})

    ctx = context_factory(services=services, state=state)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.VERIFIED.reason
    assert backend_client.called_with is not None


@pytest.mark.asyncio
async def test_rental_verification_health_check_waits_no_longer_than_the_task_has_left(context_factory):
    # Arrange: 200 s before the executor task is cancelled
    backend = DummyBackendClient(response=ExecutorHealthCheckResponse(success=True, error=None, details={}))
    services = build_services(backend=backend, container_cleanup=ContainerCleanup())
    ctx = context_factory(services=services, state=build_state(specs={"verified_ports": [8080]}))
    elapsed = settings.JOB_TIME_OUT - 120 - 200
    ctx = ctx.model_copy(update={"started_at_monotonic": time.monotonic() - elapsed})

    # Act
    await RentalVerificationCheck().run(ctx)

    # Assert: the wait ends before the cancel, leaving the probe cleanup its time
    assert 165 <= backend.timeout <= 170


@pytest.mark.asyncio
@pytest.mark.parametrize("seconds_left", [149, 31, 1])
async def test_too_little_task_time_sends_no_probe_and_says_so_not_an_api_error(context_factory, seconds_left):
    # Arrange: less than the probe's 120 s plus the 30 s cleanup reserve before the task is cancelled
    backend = DummyBackendClient(response=None)
    services = build_services(backend=backend, container_cleanup=ContainerCleanup())
    ctx = context_factory(services=services, state=build_state(specs={"verified_ports": [8080]}))
    elapsed = settings.JOB_TIME_OUT - 120 - seconds_left
    ctx = ctx.model_copy(update={"started_at_monotonic": time.monotonic() - elapsed})

    # Act
    result = await RentalVerificationCheck().run(ctx)

    # Assert
    assert backend.called_with is None
    assert result.passed is False
    assert result.event.reason_code == Msg.NO_TASK_TIME.reason
    assert result.event.what_we_saw["seconds_left"] <= max(0, seconds_left - 30)


@pytest.mark.asyncio
async def test_the_probe_is_sent_with_exactly_its_minimum_time_left(context_factory):
    # Arrange: 120 s for the probe once the 30 s cleanup reserve is kept
    backend = DummyBackendClient(response=ExecutorHealthCheckResponse(success=True, error=None, details={}))
    services = build_services(backend=backend, container_cleanup=ContainerCleanup())
    ctx = context_factory(services=services, state=build_state(specs={"verified_ports": [8080]}))
    ctx = ctx.model_copy(update={"started_at_monotonic": time.monotonic() - (settings.JOB_TIME_OUT - 120 - 151)})

    # Act
    result = await RentalVerificationCheck().run(ctx)

    # Assert
    assert result.passed is True
    assert 120 <= backend.timeout <= 121


class StalledCleanup(ContainerCleanup):
    """A cleanup whose ssh call never returns."""

    async def force_remove_health_checks(self, ssh_client, executor_uuid):
        await asyncio.sleep(3600)


@pytest.mark.asyncio
@pytest.mark.parametrize("seconds_left, cleanup_timeout", [(100, 20), (15, 5), (5, 1)])
async def test_rental_verification_stalled_cleanup_is_cut_and_the_result_kept(context_factory, seconds_left, cleanup_timeout):
    # Arrange: a cleanup that hangs, with 100 s left after the backend's answer, then inside the 30 s reserve
    backend = DummyBackendClient(response=ExecutorHealthCheckResponse(success=True, error=None, details={}))
    services = build_services(backend=backend, container_cleanup=StalledCleanup())
    ctx = context_factory(services=services, state=build_state(specs={"verified_ports": [8080]}))
    # the probe starts with 200 s left; the cleanup then runs with `seconds_left`, as after a long backend wait
    task_time = iter([200, seconds_left])
    waits = []
    real_wait_for = asyncio.wait_for

    async def recording_wait_for(aw, timeout):
        waits.append(timeout)
        return await real_wait_for(aw, timeout=0.01)

    # Act
    with (
        patch("neurons.validators.src.services.task.checks.rental_verification.asyncio.wait_for", recording_wait_for),
        patch(
            "neurons.validators.src.services.task.checks.rental_verification.task_seconds_left",
            lambda ctx: next(task_time),
        ),
    ):
        result = await RentalVerificationCheck().run(ctx)

    # Assert: the cleanup wait is bounded and leaves time for the result, which still arrives
    assert result.passed is True
    assert len(waits) == 1 and cleanup_timeout - 1 <= waits[0] <= cleanup_timeout
    assert backend.timeout == 170


@pytest.mark.asyncio
async def test_rental_verification_health_check_keeps_its_full_wait_early_in_the_task(context_factory):
    # Arrange
    backend = DummyBackendClient(response=ExecutorHealthCheckResponse(success=True, error=None, details={}))
    services = build_services(backend=backend, container_cleanup=ContainerCleanup())
    ctx = context_factory(services=services, state=build_state(specs={"verified_ports": [8080]}))

    # Act
    await RentalVerificationCheck().run(ctx)

    # Assert
    assert backend.timeout == 300


@pytest.mark.asyncio
async def test_rental_verification_no_ports():
    """Test that check fails when no verified ports are available."""
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={})
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    # No verified ports
    state = build_state(specs={})

    from tests.helpers import make_context
    ctx = make_context(services=services, state=state)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FAILED.reason
    assert "No verified ports available" in result.event.what_we_saw["error"]
    assert result.event.remediation.startswith("No renting port answered the validator from outside.")
    # Should not call API when no ports
    assert backend_client.called_with is None


@pytest.mark.asyncio
async def test_rental_verification_success():
    """Test successful rental verification."""
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(
            success=True,
            error=None,
            details={"container_healthy": True}
        )
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [8080, 8081, 8082]})

    from tests.helpers import make_context
    ctx = make_context(services=services, state=state)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.VERIFIED.reason
    assert result.event.what_we_saw["verified"] is True
    assert result.event.what_we_saw["details"]["container_healthy"] is True

    # Verify API was called with correct params
    assert backend_client.called_with == {
        "miner_address": "127.0.0.1",
        "miner_port": 8000,
        "miner_hotkey": "miner-hotkey",
        "container_port": 8080,  # First verified port
        "host_port": 8080,  # no mapping pair for it: the same number
        "executor_id": "executor-123",
        "rental_in_progress": False,  # no customer rental in this state
        "gpu_uuids": [],  # this state carries no scraped gpu details
        "cpu_count": None,  # this state carries no scraped cpu count
        "loopback_plugin": "vloopback:v3",  # the plugin alias new rental volumes are created on (v3 by default)
        "upload_nonce": None,  # a miner the metagraph does not show relaying the nonce gets none
    }


@pytest.mark.asyncio
async def test_rental_verification_failed():
    """Test rental verification failure."""
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(
            success=False,
            error="Container not responding",
            details={"timeout": True}
        )
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [8080]})

    from tests.helpers import make_context
    ctx = make_context(services=services, state=state)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FAILED.reason
    assert result.event.what_we_saw["verified"] is False
    assert result.event.what_we_saw["error"] == "Container not responding"
    assert result.event.what_we_saw["details"]["timeout"] is True
    assert "clear_verified_job_info" not in result.updates
    assert "clear_verified_job_reason" not in result.updates


@pytest.mark.asyncio
async def test_rental_verification_empty_kernel_gpu_list_says_restart_the_executor():
    """An empty kernel GPU list is a stale executor container, so the remediation must say restart it."""
    error = "GPU 'GPU-4edea549-e08e-fdc6-09f2-b3c7880cc708' requested by tenant not present on executor; visible: []"
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=False, error=error, details={"docker_stderr": error})
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [8080]})

    from tests.helpers import make_context
    ctx = make_context(services=services, state=state)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FAILED.reason
    assert "docker restart executor-executor-1" in result.event.remediation
    assert result.event.what_we_saw["error"] == error


@pytest.mark.asyncio
async def test_rental_verification_dns_fault_in_containers_says_fix_dns():
    """The container had no DNS: restarting the executor cannot help, so the remediation names DNS."""
    error = (
        "SSH server failed to install in the health-check container (alpine, exit=1): WARNING: fetching "
        "https://cdn.alpinelinux.org/v3.25/main/x86_64/APKINDEX.tar.gz: DNS: transient error (try again later)"
    )
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(
            success=False,
            error=error,
            details={"docker_stderr": error, "reason_code": HOST_PACKAGE_INDEX_UNREACHABLE_REASON},
        )
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [8080]})

    from tests.helpers import make_context
    ctx = make_context(services=services, state=state)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FAILED.reason
    assert '"dns" in /etc/docker/daemon.json' in result.event.remediation
    assert "executor-runner" not in result.event.remediation
    assert result.event.what_we_saw["error"] == error


@pytest.mark.asyncio
async def test_rental_verification_nvml_mismatch_clears_verified_job_info():
    """Exact GPU runtime mismatch should mark the executor unhealthy."""
    stderr = (
        "docker: Error response from daemon: failed to create task for container: "
        "failed to initialize NVML: Driver/library version mismatch"
    )
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(
            success=False,
            error=stderr,
            details={"docker_stderr": stderr},
            reason_code=GPU_RUNTIME_NVML_MISMATCH_REASON,
        )
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [8080]})

    from tests.helpers import make_context
    ctx = make_context(services=services, state=state)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == GPU_RUNTIME_NVML_MISMATCH_REASON
    assert result.event.what_we_saw["source"] == "rental_verification"
    assert "failed to initialize NVML" in result.event.what_we_saw["stderr"]
    assert result.updates["clear_verified_job_info"] is True
    assert "clear_verified_job_reason" not in result.updates
    # judged on a node the backend saw unrented: idle-only, so a rental placed since keeps its node
    assert result.updates["clear_verified_job_unrented_only"] is True


@pytest.mark.asyncio
async def test_rental_verification_device_fault_quarantines_the_host_too():
    """DAH-2336: a GPU that fell off the bus is as fatal as a driver mismatch — the probe must
    quarantine it, not fall into the generic fail branch that leaves the host rentable."""
    stderr = "nvidia-container-cli: device error: GPU-d2d12cfb-eb9e-03f0-b007-785d32aed1b2: unknown device"
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(
            success=False,
            error=stderr,
            details={"docker_stderr": stderr},
            reason_code=GPU_RUNTIME_DEVICE_FAULT_REASON,
        )
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [8080]})

    from tests.helpers import make_context
    ctx = make_context(services=services, state=state)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == GPU_RUNTIME_DEVICE_FAULT_REASON
    assert result.updates["score"] == 0.0
    assert result.updates["clear_verified_job_info"] is True
    assert "unknown device" in result.event.what_we_saw["stderr"]


@pytest.mark.asyncio
async def test_rental_verification_api_error():
    """Test handling of API errors (returns None)."""
    backend_client = DummyBackendClient(response=None)  # API failure
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [8080]})

    from tests.helpers import make_context
    ctx = make_context(services=services, state=state)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.API_ERROR.reason
    assert "API returned None" in result.event.what_we_saw["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "seconds_left, reason",
    [(200, Msg.NO_TASK_TIME.reason), (500, Msg.API_ERROR.reason)],
    ids=["wait-cut-by-the-task-time", "full-300s-wait"],
)
async def test_a_probe_wait_cut_by_the_task_time_is_no_task_time_not_an_api_error(context_factory, seconds_left, reason):
    # review: only the task's budget shortened the wait; a timeout at the full 300 s stays an API error
    from clients.backend_client import HealthCheckTimedOut

    class TimingOutBackend(DummyBackendClient):
        async def check_executor_health(self, **kwargs):
            raise HealthCheckTimedOut(kwargs["timeout"])

    backend = TimingOutBackend(response=None)
    services = build_services(backend=backend, container_cleanup=ContainerCleanup())
    ctx = context_factory(services=services, state=build_state(specs={"verified_ports": [8080]}))
    ctx = ctx.model_copy(update={"started_at_monotonic": time.monotonic() - (settings.JOB_TIME_OUT - 120 - seconds_left)})

    result = await RentalVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == reason


@pytest.mark.asyncio
async def test_rental_verification_exception():
    """Test handling of exceptions during API call."""
    class ExceptionBackendClient:
        async def check_executor_health(self, **kwargs):
            raise Exception("Network timeout")

    backend_client = ExceptionBackendClient()
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [8080]})

    from tests.helpers import make_context
    ctx = make_context(services=services, state=state)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.API_ERROR.reason
    assert "Network timeout" in result.event.what_we_saw["error"]


@pytest.mark.asyncio
async def test_rental_verification_uses_first_verified_port():
    """Test that the check uses the first verified port from the list."""
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={})
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    # Multiple verified ports
    state = build_state(specs={"verified_ports": [9001, 9002, 9003]})

    from tests.helpers import make_context
    ctx = make_context(services=services, state=state)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is True
    # Should use first port (9001)
    assert backend_client.called_with["container_port"] == 9001
    assert backend_client.called_with["host_port"] == 9001


@pytest.mark.asyncio
async def test_rental_verification_sends_the_host_port_a_mapped_outside_port_is_forwarded_to():
    # DAH-6946: RENTING_PORT_MAPPINGS [[41002, 5892], [41003, 5893]] - the router forwards 5892 to host port 41002
    backend_client = DummyBackendClient(response=ExecutorHealthCheckResponse(success=True, error=None, details={}))
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(
        specs={"verified_ports": [5892, 5893]}, verified_port_pairs=[(41002, 5892), (41003, 5893)]
    )

    from tests.helpers import make_context
    ctx = make_context(services=services, state=state)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is True
    assert (backend_client.called_with["container_port"], backend_client.called_with["host_port"]) == (5892, 41002)


# ---------------------------------------------------------------------------
# DAH-1991: post-rental-check cleanup of `health_check_*` containers.
# Force-remove must run on success, on backend failure, and on exception
# paths — but never alter the check's outcome.
# ---------------------------------------------------------------------------


class _RecordingSSH:
    def __init__(self):
        self.commands: list[str] = []

    async def run(self, cmd):
        self.commands.append(cmd)

        class _R:
            stdout = ""
            stderr = ""
            exit_status = 0

        return _R()


def _has_health_check_cleanup(commands: list[str]) -> bool:
    return any(
        "docker ps" in c
        and "name=^health_check_" in c
        and "docker rm -f" in c
        for c in commands
    )


@pytest.mark.asyncio
async def test_rental_verification_cleans_health_check_on_success():
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={})
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [8080]})

    from tests.helpers import make_context
    ssh = _RecordingSSH()
    ctx = make_context(services=services, state=state, ssh=ssh)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is True
    assert _has_health_check_cleanup(ssh.commands)


@pytest.mark.asyncio
async def test_rental_verification_cleans_health_check_on_failure():
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(
            success=False, error="Container not responding", details={}
        )
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [8080]})

    from tests.helpers import make_context
    ssh = _RecordingSSH()
    ctx = make_context(services=services, state=state, ssh=ssh)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is False
    assert _has_health_check_cleanup(ssh.commands)


@pytest.mark.asyncio
async def test_rental_verification_cleans_health_check_on_exception():
    class ExceptionBackendClient:
        async def check_executor_health(self, **kwargs):
            raise Exception("Network timeout")

    services = build_services(backend=ExceptionBackendClient(), container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [8080]})

    from tests.helpers import make_context
    ssh = _RecordingSSH()
    ctx = make_context(services=services, state=state, ssh=ssh)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is False
    assert _has_health_check_cleanup(ssh.commands)


@pytest.mark.asyncio
async def test_rental_verification_cleanup_failure_does_not_change_result():
    """SSH error during cleanup must not flip the check's outcome."""
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={})
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [8080]})

    class FailingSSH:
        async def run(self, cmd):
            raise Exception("ssh broken")

    from tests.helpers import make_context
    ctx = make_context(services=services, state=state, ssh=FailingSSH())

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    # Cleanup blew up, but verification still passed.
    assert result.passed is True


@pytest.mark.asyncio
async def test_rental_verification_skips_cleanup_when_no_ports():
    """When the check exits early (no verified ports) the cleanup must NOT run.

    The early-return paths happen before any health_check_* probe could exist,
    so issuing a destructive cleanup there would be wasted work.
    """
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={})
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={})

    from tests.helpers import make_context
    ssh = _RecordingSSH()
    ctx = make_context(services=services, state=state, ssh=ssh)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is False
    # Early-return path: no docker rm -f issued.
    assert not _has_health_check_cleanup(ssh.commands)


class FillerSSHClient:
    """Mock SSH client answering the filler docker-ps liveness probe."""

    def __init__(
        self,
        *,
        running: bool = True,
        exit_status: int = 0,
        raise_on_run: BaseException | None = None,
        dead_containers: set[str] | None = None,
        unreachable_containers: set[str] | None = None,
        removed_from_host: bool = True,
        exit_code: int = 255,
        oom_killed: bool = False,
        error: str = "error while mounting volume",
    ):
        self.error = error
        # True = `docker inspect` says "No such object" (a removal); False = still there, exited.
        self.removed_from_host = removed_from_host
        self.exit_code = exit_code
        self.oom_killed = oom_killed
        self.running = running
        self.exit_status = exit_status
        self.raise_on_run = raise_on_run
        # Per-container control for GPU-split nodes: these answer the probe as gone while the rest
        # of the node's containers answer as alive.
        self.dead_containers = dead_containers or set()
        # Per-container SSH failure, so one bundle can be unreachable while another is a real kill.
        self.unreachable_containers = unreachable_containers or set()
        self.commands: list[str] = []

    async def run(self, command: str) -> Mock:
        self.commands.append(command)
        if self.raise_on_run is not None:
            raise self.raise_on_run
        if any(container in command for container in self.unreachable_containers):
            raise asyncssh.Error(code=1, reason="transport lost")
        result = Mock()
        result.exit_status = self.exit_status
        probed_container_is_dead = any(container in command for container in self.dead_containers)
        container_running = self.running and not probed_container_is_dead
        result.stdout = "container_id_123" if container_running and "docker ps" in command else ""
        result.stderr = ""
        if "docker inspect" in command and not container_running:
            if self.removed_from_host:
                result.exit_status = 1
                result.stderr = f"Error: No such object: {command.split()[-1]}"
            else:
                result.stdout = (
                    f'{{"Status": "exited", "ExitCode": {self.exit_code},'
                    f' "OOMKilled": {str(self.oom_killed).lower()},'
                    f' "Error": {json.dumps(self.error)}, "StartedAt": "2026-08-18T06:45:54Z",'
                    ' "FinishedAt": "2026-08-18T22:44:30Z"}'
                )
        return result


def _filler_context(
    *,
    backend_client: DummyBackendClient,
    ssh_client: FillerSSHClient,
    filler_container: str = "filler_11111111-2222-3333-4444-555555555555",
    filler_containers: list[str] | None = None,
    running_fillers: bool = True,
    create_killed: bool = False,
    rented_pods: list[RentedPod] | None = None,
) -> Context:
    # filler_containers = a GPU-split node's full bundle list (DAH-2465); the legacy single map is
    # still populated so the protocol's fallback path stays covered. running_fillers=False is the
    # DAH-2703 shape: the node reports no filler container because none ever survived its create.
    all_containers: list[str] = filler_containers if filler_containers else [filler_container]
    legacy_filler_by_executor: dict[str, str] = (
        {"executor-123": all_containers[0]} if running_fillers else {}
    )
    all_fillers_by_executor: dict[str, list[str]] = (
        {"executor-123": all_containers} if running_fillers else {}
    )
    executors: dict[str, RentedExecutor] = (
        {
            "executor-123": RentedExecutor(
                miner_hotkey="miner-hotkey",
                executor_ip_address="127.0.0.1",
                executor_ip_port="8000",
                pods=rented_pods,
            )
        }
        if rented_pods
        else {}
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(
        specs={"verified_ports": [8080]},
        rented_data=RentedExecutorsResponse(
            executors=executors,
            filler_containers_by_executor=legacy_filler_by_executor,
            all_filler_containers_by_executor=all_fillers_by_executor,
            filler_create_kill_executor_ids=["executor-123"] if create_killed else [],
        ),
    )
    from tests.helpers import make_context

    return make_context(services=services, state=state, ssh=ssh_client)


async def _run_filler_check(ctx: Context) -> CheckResult:
    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        return await RentalVerificationCheck().run(ctx)


def _killed_filler_backend() -> DummyBackendClient:
    return DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={}),
        filler_run_active=FillerRunActiveResponse(
            active=True,
            status="RUNNING",
            started_at=datetime.utcnow() - timedelta(minutes=30),
        ),
    )


@pytest.mark.asyncio
async def test_rental_verification_filler_running_passes():
    """A filler container alive on the host passes; no health check, no re-check."""
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={})
    )
    ssh_client = FillerSSHClient(running=True)
    ctx = _filler_context(backend_client=backend_client, ssh_client=ssh_client)

    result = await _run_filler_check(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.FILLER_VERIFIED.reason
    assert backend_client.called_with is None
    assert backend_client.filler_run_active_calls == []


@pytest.mark.asyncio
async def test_rental_verification_filler_killed_enforcement_fails():
    """Enforcement mode: a killed filler fails the fatal check -> no unrented incentive."""
    backend_client = _killed_filler_backend()
    ssh_client = FillerSSHClient(running=False, removed_from_host=True)
    ctx = _filler_context(backend_client=backend_client, ssh_client=ssh_client)

    result = await _run_filler_check(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FILLER_KILLED.reason
    assert result.event.what_we_saw["enforced"] is True
    assert backend_client.called_with is None


@pytest.mark.asyncio
async def test_a_filler_the_validator_removed_itself_is_not_a_kill_and_is_still_reported_missing():
    """The post-rental GPU recheck removes the node's fillers to probe the cards; until the backend closes the run,
    the missing container must not fail the node, and the missing report must keep feeding that close."""
    backend_client = _killed_filler_backend()
    ssh_client = FillerSSHClient(running=False, removed_from_host=True)
    ctx = _filler_context(backend_client=backend_client, ssh_client=ssh_client)
    removed_filler = "filler_11111111-2222-3333-4444-555555555555"
    ctx.services.redis.store[f"filler_removed_by_validator:{ctx.executor.uuid}:{removed_filler}"] = "1"

    result = await _run_filler_check(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.FILLER_STATE_UNKNOWN.reason
    assert backend_client.filler_run_container_missing_flags == [True]


async def _removed_by_us(ctx: Context, backend_client: DummyBackendClient, filler: str) -> None:
    """Our own removal of a filler that had already stopped: `rm -fv` removes the exited container and names it."""
    removal_ssh = Mock()

    async def removal_run(command, **_):
        return SimpleNamespace(exit_status=0, stdout=f"{filler}\n", stderr="")

    removal_ssh.run = removal_run
    removal_ctx = SimpleNamespace(
        ssh=removal_ssh,
        executor=ctx.executor,
        services=SimpleNamespace(redis=ctx.services.redis, backend=backend_client),
        default_extra={},
    )
    assert await remove_lium_fillers(removal_ctx, [filler]) == [filler]


@pytest.mark.asyncio
async def test_a_stopped_filler_the_validator_removed_itself_is_not_booked_as_a_kill():
    """DAH-7661 review: our own `rm -fv` of a filler that had already stopped left no mark, so the filler check read
    the missing container as the host removing it (FILLER_KILLED). Our removal is ours, running or stopped."""
    removed_filler = "filler_11111111-2222-3333-4444-555555555555"
    backend_client = _killed_filler_backend()
    ctx = _filler_context(
        backend_client=backend_client, ssh_client=FillerSSHClient(running=False, removed_from_host=True)
    )

    await _removed_by_us(ctx, backend_client, removed_filler)
    result = await _run_filler_check(ctx)

    assert result.event.reason_code != Msg.FILLER_KILLED.reason
    assert result.passed is True and result.event.reason_code == Msg.FILLER_STATE_UNKNOWN.reason


@pytest.mark.asyncio
async def test_our_removal_does_not_cover_a_later_kill_of_a_new_filler_on_the_node():
    """(a) The mark names the one container we removed: the node's next filler, killed by the host, still books."""
    backend_client = _killed_filler_backend()
    new_filler = "filler_99999999-8888-7777-6666-555555555555"
    ctx = _filler_context(
        backend_client=backend_client,
        ssh_client=FillerSSHClient(running=False, removed_from_host=True),
        filler_container=new_filler,
    )
    await _removed_by_us(ctx, backend_client, "filler_11111111-2222-3333-4444-555555555555")

    result = await _run_filler_check(ctx)

    assert result.passed is False and result.event.reason_code == Msg.FILLER_KILLED.reason


@pytest.mark.asyncio
async def test_a_host_stop_seen_before_our_removal_still_books():
    """(b) The mark only spares a missing container: a host stop the check sees (the container still there, exited by
    `docker stop`) books FILLER_STOPPED_BY_HOST even with a mark for that container."""
    backend_client = _killed_filler_backend()
    filler = "filler_11111111-2222-3333-4444-555555555555"
    ctx = _filler_context(
        backend_client=backend_client,
        ssh_client=FillerSSHClient(running=False, removed_from_host=False, exit_code=143, error=""),
    )
    ctx.services.redis.store[f"filler_removed_by_validator:{ctx.executor.uuid}:{filler}"] = "1"

    result = await _run_filler_check(ctx)

    assert result.passed is False and result.event.reason_code == Msg.FILLER_STOPPED_BY_HOST.reason


@pytest.mark.asyncio
async def test_a_mark_for_another_node_books_as_today():
    """(c) No mark for this node's container: the missing container books FILLER_KILLED as before."""
    backend_client = _killed_filler_backend()
    filler = "filler_11111111-2222-3333-4444-555555555555"
    ctx = _filler_context(
        backend_client=backend_client, ssh_client=FillerSSHClient(running=False, removed_from_host=True)
    )
    ctx.services.redis.store[f"filler_removed_by_validator:other-node:{filler}"] = "1"

    result = await _run_filler_check(ctx)

    assert result.passed is False and result.event.reason_code == Msg.FILLER_KILLED.reason


@pytest.mark.asyncio
async def test_the_previous_releases_unscoped_mark_is_still_not_a_kill():
    """review 4829060503: a removal by the release before this one left only `filler_removed_by_validator:<container>`;
    within its TTL that container's absence is ours, as it was on that release."""
    backend_client = _killed_filler_backend()
    filler = "filler_11111111-2222-3333-4444-555555555555"
    ctx = _filler_context(
        backend_client=backend_client, ssh_client=FillerSSHClient(running=False, removed_from_host=True)
    )
    ctx.services.redis.store[f"filler_removed_by_validator:{filler}"] = "1"

    result = await _run_filler_check(ctx)

    assert result.passed is True and result.event.reason_code == Msg.FILLER_STATE_UNKNOWN.reason
    assert backend_client.filler_run_container_missing_flags == [True]


@pytest.mark.asyncio
async def test_a_removal_that_took_nothing_away_leaves_no_mark():
    """`rm -f` exits 0 for a container already gone: the host removed it, so no mark is left and it books."""
    backend_client = _killed_filler_backend()
    filler = "filler_11111111-2222-3333-4444-555555555555"
    ctx = _filler_context(
        backend_client=backend_client, ssh_client=FillerSSHClient(running=False, removed_from_host=True)
    )
    removal_ssh = Mock()

    async def already_gone(command, **_):
        return SimpleNamespace(exit_status=0, stdout="", stderr="")

    removal_ssh.run = already_gone
    removal_ctx = SimpleNamespace(
        ssh=removal_ssh,
        executor=ctx.executor,
        services=SimpleNamespace(redis=ctx.services.redis, backend=backend_client),
        default_extra={},
    )
    await remove_lium_fillers(removal_ctx, [filler])

    result = await _run_filler_check(ctx)

    assert not any(key.startswith("filler_removed_by_validator:") for key in ctx.services.redis.store)
    assert result.passed is False and result.event.reason_code == Msg.FILLER_KILLED.reason


async def _removal_pass(ctx: Context, backend_client: DummyBackendClient, filler: str, *, state: str, rm_out: str) -> None:
    """One `remove_lium_fillers` pass: `docker inspect` answers `state`, `docker rm -fv` names `rm_out`."""
    removal_ssh = Mock()

    async def run(command, **_):
        stdout = state if "docker inspect" in command else rm_out
        return SimpleNamespace(exit_status=0, stdout=stdout, stderr="")

    removal_ssh.run = run
    removal_ctx = SimpleNamespace(
        ssh=removal_ssh,
        executor=ctx.executor,
        services=SimpleNamespace(redis=ctx.services.redis, backend=backend_client),
        default_extra={},
    )
    await remove_lium_fillers(removal_ctx, [filler])


_RUNNING_STATE = '{"Status": "running", "ExitCode": 0, "OOMKilled": false, "Error": ""}'
_HOST_STOPPED_STATE = '{"Status": "exited", "ExitCode": 143, "OOMKilled": false, "Error": ""}'


@pytest.mark.asyncio
async def test_a_host_stop_then_our_removal_in_the_same_cycle_still_books():
    """c1989: the host stops the filler, then our removal takes the stopped container away before the filler check
    looks. The check sees only a missing container, yet the stop was the host's and books FILLER_STOPPED_BY_HOST."""
    backend_client = _killed_filler_backend()
    filler = "filler_11111111-2222-3333-4444-555555555555"
    ctx = _filler_context(
        backend_client=backend_client, ssh_client=FillerSSHClient(running=False, removed_from_host=True)
    )

    await _removal_pass(ctx, backend_client, filler, state=_HOST_STOPPED_STATE, rm_out=f"{filler}\n")
    result = await _run_filler_check(ctx)

    assert result.passed is False and result.event.reason_code == Msg.FILLER_STOPPED_BY_HOST.reason
    assert result.event.what_we_saw["stopped_before_validator_removal"] is True


@pytest.mark.asyncio
async def test_a_second_removal_pass_keeps_the_mark_of_the_first():
    """arhangel66 on lio#2613: the backend still lists the filler we removed, so a later pass runs `rm -fv` again and it
    names nothing. That pass must not drop the first pass's mark, or the filler check books our removal as a kill."""
    backend_client = _killed_filler_backend()
    filler = "filler_11111111-2222-3333-4444-555555555555"
    ctx = _filler_context(
        backend_client=backend_client, ssh_client=FillerSSHClient(running=False, removed_from_host=True)
    )

    await _removal_pass(ctx, backend_client, filler, state=_RUNNING_STATE, rm_out=f"{filler}\n")
    await _removal_pass(ctx, backend_client, filler, state="", rm_out="")
    result = await _run_filler_check(ctx)

    assert result.passed is True and result.event.reason_code == Msg.FILLER_STATE_UNKNOWN.reason


@pytest.mark.asyncio
async def test_a_removal_whose_ssh_reply_was_lost_is_not_booked_as_a_kill():
    """arhangel66 QA scenario 2 on lio#2613: `rm -fv` removed the filler but its SSH reply was lost (`ssh.run` raised
    after the removal). The mark written before the removal must stand, so the filler check books no kill."""
    backend_client = _killed_filler_backend()
    filler = "filler_11111111-2222-3333-4444-555555555555"
    ctx = _filler_context(
        backend_client=backend_client, ssh_client=FillerSSHClient(running=False, removed_from_host=True)
    )
    removal_ssh = Mock()

    async def reply_lost(command, **_):
        if "docker inspect" in command:
            return SimpleNamespace(exit_status=0, stdout=_RUNNING_STATE, stderr="")
        raise ConnectionResetError("ssh reply lost after the container was removed")

    removal_ssh.run = reply_lost
    removal_ctx = SimpleNamespace(
        ssh=removal_ssh,
        executor=ctx.executor,
        services=SimpleNamespace(redis=ctx.services.redis, backend=backend_client),
        default_extra={},
    )

    assert await remove_lium_fillers(removal_ctx, [filler]) == []
    result = await _run_filler_check(ctx)

    assert result.event.reason_code != Msg.FILLER_KILLED.reason
    assert result.passed is True and result.event.reason_code == Msg.FILLER_STATE_UNKNOWN.reason


@pytest.mark.parametrize("moved", [None, {"previous": ["gpu-old"], "current": ["gpu-new"]}])
@pytest.mark.asyncio
async def test_the_missing_filler_recheck_carries_the_move_flag_only_in_a_cycle_the_gpu_check_set_it(moved):
    """A filler missing in a cycle whose GPU set moved is judged as in any other cycle, and the missing report is still
    sent."""
    backend_client = _killed_filler_backend()
    ssh_client = FillerSSHClient(running=False, removed_from_host=True)
    started = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)
    ctx = _filler_context(backend_client=backend_client, ssh_client=ssh_client)
    ctx = ctx.model_copy(update={"gpu_set_moved": moved, "check_started_at": started})

    result = await _run_filler_check(ctx)

    assert (result.passed, result.event.reason_code) == (False, Msg.FILLER_KILLED.reason)
    assert backend_client.filler_run_container_missing_flags == [True]
    assert backend_client.filler_run_move_params == [(moved is not None, started)]


@pytest.mark.asyncio
async def test_the_missing_container_report_carries_the_boot_id_this_cycle_read():
    # the backend ends a run at once when the host booted again since the run was seen on it
    backend_client = _killed_filler_backend()
    ctx = _filler_context(
        backend_client=backend_client, ssh_client=FillerSSHClient(running=False, removed_from_host=True)
    )
    ctx.state.specs["boot_id"] = "0f3a85d0-b861-4fca-a353-dc374fffa971"

    await _run_filler_check(ctx)

    assert backend_client.filler_run_boot_ids == ["0f3a85d0-b861-4fca-a353-dc374fffa971"]


@pytest.mark.asyncio
async def test_rental_verification_filler_missing_within_grace_passes():
    """A run younger than the grace window is not penalized for a missing container."""
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={}),
        filler_run_active=FillerRunActiveResponse(
            active=True,
            status="RUNNING",
            started_at=datetime.utcnow() - timedelta(minutes=2),
        ),
    )
    ssh_client = FillerSSHClient(running=False)
    ctx = _filler_context(backend_client=backend_client, ssh_client=ssh_client)

    result = await _run_filler_check(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.FILLER_STATE_UNKNOWN.reason


@pytest.mark.asyncio
async def test_rental_verification_filler_not_running_state_is_benign():
    """A run not in RUNNING (stopped or mid-transition) is benign: pass, no health check."""
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={}),
        filler_run_active=FillerRunActiveResponse(active=False, status="STOPPED"),
    )
    ssh_client = FillerSSHClient(running=False)
    ctx = _filler_context(backend_client=backend_client, ssh_client=ssh_client)

    result = await _run_filler_check(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.FILLER_STATE_UNKNOWN.reason
    assert backend_client.called_with is None


@pytest.mark.asyncio
async def test_rental_verification_filler_docker_ps_error_fails_open():
    """A failing docker daemon (non-zero docker ps exit) must not be mistaken for a kill."""
    backend_client = _killed_filler_backend()
    ssh_client = FillerSSHClient(running=False, exit_status=1)
    ctx = _filler_context(backend_client=backend_client, ssh_client=ssh_client)

    result = await _run_filler_check(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.FILLER_STATE_UNKNOWN.reason
    assert backend_client.filler_run_active_calls == []


@pytest.mark.asyncio
async def test_rental_verification_filler_active_api_error_fails_open():
    """If the filler-run re-check API is unavailable, do not punish the miner."""
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={}),
        filler_run_active=None,
    )
    ssh_client = FillerSSHClient(running=False)
    ctx = _filler_context(backend_client=backend_client, ssh_client=ssh_client)

    result = await _run_filler_check(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.FILLER_STATE_UNKNOWN.reason
    assert backend_client.called_with is None


@pytest.mark.asyncio
async def test_rental_verification_filler_ssh_transport_error_fails_without_recheck():
    """Enforcement: a dead SSH transport means filler state is unknown -> fail the cycle, no re-check."""
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={})
    )
    ssh_client = FillerSSHClient(raise_on_run=asyncssh.Error(code=1, reason="connection lost"))
    ctx = _filler_context(backend_client=backend_client, ssh_client=ssh_client)

    result = await _run_filler_check(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FILLER_TRANSPORT_UNREACHABLE.reason
    assert result.event.severity == "error"
    assert backend_client.filler_run_active_calls == []


@pytest.mark.asyncio
async def test_rental_verification_sends_flag_when_customer_rental():
    """When this validator already sees a customer rental, it flags the backend to skip the check."""
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={"skipped": True})
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(
        specs={"verified_ports": [8080]},
        rented_data=RentedExecutorsResponse(
            executors={
                "executor-123": RentedExecutor(
                    miner_hotkey="miner-hotkey",
                    executor_ip_address="127.0.0.1",
                    executor_ip_port="8000",
                    pods=[RentedPod(pod_id="pod-1", container_name="c1")],
                )
            }
        ),
    )

    from tests.helpers import make_context

    ctx = make_context(services=services, state=state, rented=True)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is True
    assert backend_client.called_with is not None
    assert backend_client.called_with["rental_in_progress"] is True


class _EchoingBackend(DummyBackendClient):
    """The backend as it answers: with the rental hint set it skips its probe and says so (skipped_rented)."""

    async def check_executor_health(self, *args, rental_in_progress: bool = False, **kwargs):
        await super().check_executor_health(*args, rental_in_progress=rental_in_progress, **kwargs)
        if rental_in_progress:
            return ExecutorHealthCheckResponse(success=True, error=None, reason_code="skipped_rented", details={})
        return self.response


@pytest.mark.asyncio
async def test_a_pod_the_halt_judged_closed_is_no_rental_hint_and_the_probe_runs():
    """DAH-5933 review: the snapshot still lists a customer pod the rented halt judged closed. The hint came from that
    list, so the backend skipped its probe and its skipped_rented echo read as a rental the snapshot missed. The hint
    is now this run's verdict (not rented), so the backend probes the node."""
    backend_client = _EchoingBackend(response=ExecutorHealthCheckResponse(success=True, error=None, details={}))
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(
        specs={"verified_ports": [8080]},
        rented_data=RentedExecutorsResponse(
            executors={
                "executor-123": RentedExecutor(
                    miner_hotkey="miner-hotkey",
                    executor_ip_address="127.0.0.1",
                    executor_ip_port="8000",
                    pods=[RentedPod(pod_id="pod-1", container_name="c1")],
                )
            }
        ),
    )

    from tests.helpers import make_context

    ctx = make_context(services=services, state=state, rented=False)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert backend_client.called_with["rental_in_progress"] is False
    assert result.event.reason_code != Msg.RENTED_SINCE_THE_SNAPSHOT.reason
    assert result.passed is True


@pytest.mark.asyncio
async def test_rental_verification_flag_false_when_no_customer_rental():
    """No customer rental → the flag is False and the backend still runs its own DB check."""
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={})
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [8080]})

    from tests.helpers import make_context

    ctx = make_context(services=services, state=state)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is True
    assert backend_client.called_with["rental_in_progress"] is False



@pytest.mark.asyncio
async def test_rental_verification_flag_false_for_another_miners_rental():
    """DAH-5548: the rental hint is this miner's node's rental only, as in TenantEnforcementCheck."""
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={})
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(
        specs={"verified_ports": [8080]},
        rented_data=RentedExecutorsResponse(
            executors={
                "executor-123": RentedExecutor(
                    miner_hotkey="other-miner-hotkey",
                    executor_ip_address="127.0.0.1",
                    executor_ip_port="2222",
                    pods=[RentedPod(pod_id="pod-1", container_name="c1")],
                )
            }
        ),
    )

    from tests.helpers import make_context

    ctx = make_context(services=services, state=state)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        await RentalVerificationCheck().run(ctx)

    assert backend_client.called_with["rental_in_progress"] is False

# ---------------------------------------------------------------- GPU-split nodes (DAH-2465 bundles)

_BUNDLE_A = "filler_aaaaaaaa-1111-2222-3333-444444444444"
_BUNDLE_B = "filler_bbbbbbbb-1111-2222-3333-444444444444"


@pytest.mark.asyncio
async def test_filler_liveness_probes_every_bundle_container():
    """A GPU-split node has one filler per bundle; all of them must be probed, not just the first."""
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={})
    )
    ssh_client = FillerSSHClient(running=True)
    ctx = _filler_context(
        backend_client=backend_client, ssh_client=ssh_client, filler_containers=[_BUNDLE_A, _BUNDLE_B]
    )

    result = await _run_filler_check(ctx)

    probed = [c for c in ssh_client.commands if "docker ps" in c]
    assert any(_BUNDLE_A in c for c in probed)
    assert any(_BUNDLE_B in c for c in probed)
    assert result.passed is True
    assert [entry["reason_code"] for entry in result.event.what_we_saw["checked_containers"]] == [
        Msg.FILLER_VERIFIED.reason,
        Msg.FILLER_VERIFIED.reason,
    ]


@pytest.mark.asyncio
async def test_filler_liveness_reports_dead_non_first_bundle_to_backend():
    """Regression: a removed SIBLING bundle used to be invisible — no probe, no re-check, so the
    backend never got the container_missing evidence and DAH-2471 could not reconcile that run."""
    backend_client = _killed_filler_backend()
    ssh_client = FillerSSHClient(dead_containers={_BUNDLE_B})
    ctx = _filler_context(
        backend_client=backend_client, ssh_client=ssh_client, filler_containers=[_BUNDLE_A, _BUNDLE_B]
    )

    await _run_filler_check(ctx)

    # Only the dead sibling triggers the live re-check, and it carries the reconciliation flag.
    assert backend_client.filler_run_active_calls == [_BUNDLE_B.removeprefix("filler_")]
    assert backend_client.filler_run_container_missing_flags == [True]


@pytest.mark.asyncio
async def test_filler_liveness_dead_sibling_decides_the_node_under_enforcement():
    """Under enforcement one killed bundle withholds incentive even if the other bundle is fine."""
    backend_client = _killed_filler_backend()
    ssh_client = FillerSSHClient(dead_containers={_BUNDLE_B})
    ctx = _filler_context(
        backend_client=backend_client, ssh_client=ssh_client, filler_containers=[_BUNDLE_A, _BUNDLE_B]
    )

    result = await _run_filler_check(ctx)

    assert result.passed is False
    reason_codes = [entry["reason_code"] for entry in result.event.what_we_saw["checked_containers"]]
    assert reason_codes[0] == Msg.FILLER_VERIFIED.reason
    assert reason_codes[1] != Msg.FILLER_VERIFIED.reason


@pytest.mark.asyncio
async def test_killed_bundle_decides_even_when_a_healthy_sibling_comes_last():
    """A positional pick would emit the healthy sibling's event and the kill would never
    surface — the node must be judged by its worst container."""
    backend_client = _killed_filler_backend()
    # A is removed, B is alive and LAST in the list.
    ssh_client = FillerSSHClient(dead_containers={_BUNDLE_A})
    ctx = _filler_context(
        backend_client=backend_client, ssh_client=ssh_client, filler_containers=[_BUNDLE_A, _BUNDLE_B]
    )

    result = await _run_filler_check(ctx)

    assert result.event.reason_code == Msg.FILLER_KILLED.reason
    assert result.event.what_we_saw["filler_container"] == _BUNDLE_A
    assert result.passed is False


@pytest.mark.asyncio
async def test_unreachable_bundle_does_not_mask_a_kill_behind_it():
    """Enforcement: an SSH failure on an earlier bundle must not decide the node while a real kill
    sits behind it — otherwise the node is penalised under the wrong reason and the kill is lost."""
    backend_client = _killed_filler_backend()
    ssh_client = FillerSSHClient(unreachable_containers={_BUNDLE_A}, dead_containers={_BUNDLE_B})
    ctx = _filler_context(
        backend_client=backend_client, ssh_client=ssh_client, filler_containers=[_BUNDLE_A, _BUNDLE_B]
    )

    result = await _run_filler_check(ctx)

    assert result.event.reason_code == Msg.FILLER_KILLED.reason
    assert result.event.what_we_saw["filler_container"] == _BUNDLE_B
    assert result.passed is False
    assert [entry["reason_code"] for entry in result.event.what_we_saw["checked_containers"]] == [
        Msg.FILLER_TRANSPORT_UNREACHABLE.reason,
        Msg.FILLER_KILLED.reason,
    ]


# ---------------------------------------------------------------------------
# DAH-2614: the backend's probe must name the cards this cycle's scrape saw,
# instead of `--gpus all`, which never names one.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rental_verification_sends_scraped_gpu_uuids():
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={})
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(
        specs={
            "verified_ports": [9001],
            "gpu": {
                "count": 2,
                "details": [
                    {"uuid": "GPU-f2bfa67f-5281-aabc-aa90-c91764f90d17", "name": "B200"},
                    {"uuid": "GPU-f2bfa67f-5281-aabc-aa90-c91764f90d18", "name": "B200"},
                ],
            },
        }
    )

    from tests.helpers import make_context

    ctx = make_context(services=services, state=state)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is True
    assert backend_client.called_with["gpu_uuids"] == [
        "GPU-f2bfa67f-5281-aabc-aa90-c91764f90d17",
        "GPU-f2bfa67f-5281-aabc-aa90-c91764f90d18",
    ]


@pytest.mark.asyncio
async def test_rental_verification_sends_empty_list_when_the_scrape_has_no_gpu_details():
    # The backend falls back to `--gpus all`, i.e. exactly the behaviour before this change.
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={})
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [9001]})

    from tests.helpers import make_context

    ctx = make_context(services=services, state=state)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is True
    assert backend_client.called_with["gpu_uuids"] == []


@pytest.mark.asyncio
async def test_rental_verification_skips_gpu_details_without_a_uuid():
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={})
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(
        specs={
            "verified_ports": [9001],
            "gpu": {
                "count": 3,
                "details": [
                    {"uuid": "GPU-f2bfa67f-5281-aabc-aa90-c91764f90d17"},
                    {"uuid": ""},
                    {"name": "B200"},
                ],
            },
        }
    )

    from tests.helpers import make_context

    ctx = make_context(services=services, state=state)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is True
    assert backend_client.called_with["gpu_uuids"] == ["GPU-f2bfa67f-5281-aabc-aa90-c91764f90d17"]


# --- DAH-2671 item 2b: send the advertised CPU count, quarantine a daemon-rejected count ---

_CPU_QUOTA_STDERR = (
    "docker: Error response from daemon: Range of CPUs is from 0.01 to 20.00, "
    "as there are only 20 CPUs available."
)


class _OnlineCpuSSH(_RecordingSSH):
    """An executor reporting `online` logical CPUs in `/proc/cpuinfo` and `present` kernel-present
    cores in sysfs; every other command is a no-op. `present` defaults to `online`."""

    def __init__(self, online: int, present: int | None = None):
        super().__init__()
        self.online = online
        self.present = online if present is None else present

    async def run(self, cmd):
        res = await super().run(cmd)
        if "processor /proc/cpuinfo" in cmd:
            res.stdout = f"{self.online}\n"
        if "/sys/devices/system/cpu/present" in cmd:
            res.stdout = f"0-{self.present - 1}\n"
        return res


def _cpu_quota_response() -> ExecutorHealthCheckResponse:
    return ExecutorHealthCheckResponse(
        success=False,
        error=_CPU_QUOTA_STDERR,
        details={"docker_stderr": _CPU_QUOTA_STDERR},
        reason_code=CPU_QUOTA_EXCEEDS_HOST_REASON,
    )


@pytest.mark.asyncio
async def test_cpu_quota_verdict_zeroes_score():
    backend_client = DummyBackendClient(response=_cpu_quota_response())
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [8080], "cpu": {"count": 176}})

    from tests.helpers import make_context
    ctx = make_context(services=services, state=state, ssh=_RecordingSSH())

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == CPU_QUOTA_EXCEEDS_HOST_REASON
    assert result.updates["score"] == 0.0
    assert result.updates["job_score"] == 0.0
    assert "clear_verified_job_info" not in result.updates


@pytest.mark.asyncio
async def test_advertised_cpu_count_is_sent_to_the_backend():
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={})
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [8080], "cpu": {"count": 44}})

    from tests.helpers import make_context
    ctx = make_context(services=services, state=state, ssh=_RecordingSSH())

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        await RentalVerificationCheck().run(ctx)

    assert backend_client.called_with["cpu_count"] == 44


@pytest.mark.asyncio
async def test_fake_present_population_does_not_cap_the_advertised_count():
    """Bypass regression: a spoofer faking `present` == advertised (176) while /proc/cpuinfo stays
    real (44) must NOT get the advertised count capped to the online population — a host-read cap
    would turn the lie into a quota the daemon happily grants. The count goes out AS-IS and the
    daemon/backend classifier judges it."""
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={})
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [8080], "cpu": {"count": 176}})

    from tests.helpers import make_context
    ctx = make_context(services=services, state=state, ssh=_OnlineCpuSSH(44, present=176))

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        await RentalVerificationCheck().run(ctx)

    assert backend_client.called_with["cpu_count"] == 176


@pytest.mark.asyncio
async def test_cpu_count_is_not_sent_for_a_tdx_host():
    """A real rent skips `--cpus` on a confidential VM (docker_service.py), so verification does too."""
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={})
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [8080], "cpu": {"count": 44}})

    from tests.helpers import default_executor, make_context
    executor = default_executor()
    executor.tdx_quote = '{"quote": "..."}'
    ctx = make_context(executor=executor, services=services, state=state)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        await RentalVerificationCheck().run(ctx)

    assert backend_client.called_with["cpu_count"] is None


# DAH-2703: a host reaper that removes the filler seconds after `docker run` leaves no container
# to probe, so the liveness check above never runs. The backend reports the kill streak instead.


@pytest.mark.asyncio
async def test_rental_verification_filler_create_kill_enforcement_fails():
    """Enforcement mode: the streak fails the fatal check -> no unrented incentive."""
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={})
    )
    ctx = _filler_context(
        backend_client=backend_client,
        ssh_client=FillerSSHClient(),
        running_fillers=False,
        create_killed=True,
    )

    result = await _run_filler_check(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FILLER_KILLED_AT_CREATE.reason
    assert result.event.what_we_saw["enforced"] is True
    # The node is never contacted for a health check once the streak decides the verdict.
    assert backend_client.called_with is None


@pytest.mark.asyncio
async def test_rental_verification_filler_create_kill_ignored_for_a_customer_rental():
    """A paying customer's pod is never punished for the node's default-job history."""
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={})
    )
    ctx = _filler_context(
        backend_client=backend_client,
        ssh_client=FillerSSHClient(),
        running_fillers=False,
        create_killed=True,
        rented_pods=[RentedPod(pod_id="pod-1", container_name="pod_1")],
    ).model_copy(update={"rented": True})  # the run's rented halt judged the customer rental live

    result = await _run_filler_check(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.VERIFIED.reason


@pytest.mark.asyncio
async def test_rental_verification_create_kill_is_not_masked_by_a_surviving_filler():
    """A split node that lets one bundle run while killing the others is still killing them."""
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={})
    )
    ctx = _filler_context(
        backend_client=backend_client,
        ssh_client=FillerSSHClient(running=True),
        create_killed=True,
    )

    result = await _run_filler_check(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FILLER_KILLED_AT_CREATE.reason


@pytest.mark.asyncio
async def test_filler_that_exited_on_the_host_is_not_a_kill():
    """Container still on the host, exit code 255: the node crashed the job, it did not remove it."""
    backend_client = _killed_filler_backend()
    ssh_client = FillerSSHClient(running=False, removed_from_host=False)
    ctx = _filler_context(backend_client=backend_client, ssh_client=ssh_client)

    result = await _run_filler_check(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.FILLER_CONTAINER_EXITED.reason
    assert result.event.what_we_saw["container_exit_code"] == 255
    assert result.event.what_we_saw["container_status"] == "exited"


@pytest.mark.asyncio
async def test_filler_terminated_by_a_signal_is_a_kill():
    """Exit 143 = SIGTERM, i.e. `docker stop`. Fillers carry `restart: unless-stopped`, so a
    container that is still exited was stopped deliberately — the restart policy would have brought
    back anything else. Prod: all 4 such runs in 7 days came from the one host with a container
    auto-killer."""
    backend_client = _killed_filler_backend()
    ssh_client = FillerSSHClient(running=False, removed_from_host=False, exit_code=143, error="")
    ctx = _filler_context(backend_client=backend_client, ssh_client=ssh_client)

    result = await _run_filler_check(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FILLER_STOPPED_BY_HOST.reason
    assert result.event.what_we_saw["container_exit_code"] == 143


@pytest.mark.asyncio
async def test_filler_killed_by_sigkill_is_a_kill():
    """Exit 137 = SIGKILL from outside the container."""
    backend_client = _killed_filler_backend()
    ssh_client = FillerSSHClient(running=False, removed_from_host=False, exit_code=137, error="")
    ctx = _filler_context(backend_client=backend_client, ssh_client=ssh_client)

    result = await _run_filler_check(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FILLER_STOPPED_BY_HOST.reason


@pytest.mark.asyncio
async def test_out_of_memory_kill_is_not_a_host_kill():
    """Same exit 137, but the kernel reclaimed memory — the host did not choose to stop the job."""
    backend_client = _killed_filler_backend()
    ssh_client = FillerSSHClient(
        running=False, removed_from_host=False, exit_code=137, oom_killed=True
    )
    ctx = _filler_context(backend_client=backend_client, ssh_client=ssh_client)

    result = await _run_filler_check(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.FILLER_CONTAINER_EXITED.reason


@pytest.mark.asyncio
async def test_signal_stop_docker_could_not_restart_is_not_a_host_kill():
    """A VM reboot SIGTERMs the filler (143) and docker's restart then fails on a GPU device that is gone:
    docker never restarts a container stopped on purpose, so this is not the host's choice."""
    backend_client = _killed_filler_backend()
    ssh_client = FillerSSHClient(
        running=False,
        removed_from_host=False,
        exit_code=143,
        error='error gathering device information while adding custom device "/dev/nvidia4": no such file or directory',
    )
    ctx = _filler_context(backend_client=backend_client, ssh_client=ssh_client)

    result = await _run_filler_check(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.FILLER_CONTAINER_EXITED.reason


@pytest.mark.asyncio
async def test_signal_killed_bundle_outranks_a_healthy_sibling_on_a_split_node():
    """A stopped bundle must decide the node even when its siblings are fine (DAH-2465)."""
    backend_client = _killed_filler_backend()
    healthy_container = "filler_11111111-2222-3333-4444-555555555555"
    stopped_container = "filler_99999999-8888-7777-6666-555555555555"
    ssh_client = FillerSSHClient(
        dead_containers={stopped_container}, removed_from_host=False, exit_code=143, error=""
    )
    ctx = _filler_context(
        backend_client=backend_client,
        ssh_client=ssh_client,
        filler_containers=[healthy_container, stopped_container],
    )

    result = await _run_filler_check(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FILLER_STOPPED_BY_HOST.reason


@pytest.mark.asyncio
async def test_container_state_without_evidence_is_unknown_not_exited():
    """Docker answered nothing useful: we cannot claim the container is still there either."""
    backend_client = _killed_filler_backend()
    ssh_client = FillerSSHClient(running=False)
    ctx = _filler_context(backend_client=backend_client, ssh_client=ssh_client)

    with patch(
        "neurons.validators.src.services.task.checks.rental_verification.collect_container_death_diagnostics",
        return_value=ContainerDeathDiagnostics(capture_error="inspect: Cannot connect to the Docker daemon"),
    ):
        result = await _run_filler_check(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.FILLER_STATE_UNKNOWN.reason


@pytest.mark.asyncio
async def test_exited_bundle_outranks_a_healthy_sibling_on_a_split_node():
    """DAH-2465 split node: the bundle that lost its job decides the node's logged verdict."""
    backend_client = _killed_filler_backend()
    healthy_container = "filler_11111111-2222-3333-4444-555555555555"
    exited_container = "filler_99999999-8888-7777-6666-555555555555"
    ssh_client = FillerSSHClient(dead_containers={exited_container}, removed_from_host=False)
    ctx = _filler_context(
        backend_client=backend_client,
        ssh_client=ssh_client,
        filler_containers=[healthy_container, exited_container],
    )

    result = await _run_filler_check(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.FILLER_CONTAINER_EXITED.reason


@pytest.mark.asyncio
async def test_container_running_again_by_the_time_we_inspect_is_not_a_death():
    """Filler containers run with `restart: unless-stopped`, so docker can bring one back
    between the ps probe and the inspect. A running container is not an exit and not a kill."""
    backend_client = _killed_filler_backend()
    ssh_client = FillerSSHClient(running=False)
    ctx = _filler_context(backend_client=backend_client, ssh_client=ssh_client)

    with patch(
        "neurons.validators.src.services.task.checks.rental_verification.collect_container_death_diagnostics",
        return_value=ContainerDeathDiagnostics(status="running"),
    ):
        result = await _run_filler_check(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.FILLER_STATE_UNKNOWN.reason


@pytest.mark.asyncio
async def test_container_caught_mid_removal_is_still_a_kill():
    """`docker rm` leaves State.Status="removing" for a moment — that is the offence in progress,
    not a container that exited (observed in prod on the ISSUE-050 class)."""
    backend_client = _killed_filler_backend()
    ssh_client = FillerSSHClient(running=False)
    ctx = _filler_context(backend_client=backend_client, ssh_client=ssh_client)

    with patch(
        "neurons.validators.src.services.task.checks.rental_verification.collect_container_death_diagnostics",
        return_value=ContainerDeathDiagnostics(status="removing"),
    ):
        result = await _run_filler_check(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FILLER_KILLED.reason


@pytest.mark.parametrize("docker_status", ["created", "restarting", "paused", "dead", None])
@pytest.mark.asyncio
async def test_states_that_do_not_prove_a_death_are_never_punished(docker_status):
    """Only a recorded exit is an exit; every other state stays unproven and unpunished."""
    backend_client = _killed_filler_backend()
    ctx = _filler_context(backend_client=backend_client, ssh_client=FillerSSHClient(running=False))

    with patch(
        "neurons.validators.src.services.task.checks.rental_verification.collect_container_death_diagnostics",
        return_value=ContainerDeathDiagnostics(status=docker_status),
    ):
        result = await _run_filler_check(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.FILLER_STATE_UNKNOWN.reason


@pytest.mark.asyncio
@pytest.mark.parametrize("reason_code", ["skipped_rented", "rented_during_check"])
async def test_a_rental_the_snapshot_missed_stops_the_pipeline_as_rented(reason_code):
    """The backend answers success=True for a node it found rented after this cycle's snapshot: the pipeline stops, so
    no later check (the liumd check, VerifyX) loads the renter's pod, and nothing is scored from the snapshot, which still
    has the node idle (its GPU count of a split rental would be None). The cycle-end rented read decides."""
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, reason_code=reason_code)
    )
    backend_client.rented_now = _rented_list_with_this_nodes_pod()
    services = build_services(
        backend=backend_client,
        container_cleanup=ContainerCleanup(),
        score_calculator=lambda ctx, rented: (1.5, 2.5, "") if rented else (0.0, 0.0, ""),
    )
    state = build_state(specs={"verified_ports": [8080]})

    from tests.helpers import make_context
    ctx = make_context(services=services, state=state)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.RENTED_SINCE_THE_SNAPSHOT.reason
    assert result.event.reason_code in CYCLE_END_READ_REASONS
    assert result.updates == {}


def _rented_list_with_this_nodes_pod() -> RentedExecutorsResponse:
    return RentedExecutorsResponse(
        executors={
            "executor-123": RentedExecutor(
                miner_hotkey="miner-hotkey",
                executor_ip_address="127.0.0.1",
                executor_ip_port="8000",
                pods=[RentedPod(pod_id="pod-1", container_name="c1")],
            )
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("reason_code", ["skipped_rented", "rented_during_check"])
@pytest.mark.parametrize(
    "rented_now", [RentedExecutorsResponse(executors={}), None], ids=["pod-not-listed", "re-read-unanswered"]
)
async def test_a_pod_the_backend_is_still_removing_is_no_rental_and_the_check_fails(reason_code, rented_now):
    """DAH-5933 review: the backend's rented answer counts a pod row it is still removing, which its rented list (the
    snapshot's and the rented halt's source) leaves out. Such a pod is not a rental that started since the snapshot:
    the node is not held without a verdict, and with no probe run the check fails."""
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, reason_code=reason_code)
    )
    backend_client.rented_now = rented_now
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [8080]})

    from tests.helpers import make_context
    ctx = make_context(services=services, state=state)

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.PROBE_SKIPPED_FOR_AN_UNLISTED_POD.reason
    assert result.event.reason_code not in CYCLE_END_READ_REASONS


class _InspectSSH:
    """The host's `docker inspect` of the held pods: one running, one removed (docker's "No such object")."""

    def __init__(self, stderr="Error: No such object: pod_gone\n"):
        self.commands: list[str] = []
        self.stderr = stderr

    async def run(self, command, **kwargs):
        self.commands.append(command)
        if command.startswith("/usr/bin/docker inspect"):
            return SimpleNamespace(stdout='"/pod_still" "running"\n', stderr=self.stderr, exit_status=1)
        return SimpleNamespace(stdout="", stderr="", exit_status=0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stderr", ["Error: No such object: pod_gone\n", "error: no such object: pod_gone\n"]  # Docker 29 is lowercase
)
async def test_the_containers_of_pods_the_backend_is_still_deleting_are_read_and_reported(stderr):
    """DAH-7816: a delete whose docker rm outlived its reply finishes on the host later, and no check read the
    container of a DELETING pod (the rented list leaves it out), so the backend never learned it was gone and penalised
    a live node. The backend's skipped answer names those pods; their containers are read here and reported."""
    deleting = [
        {"pod_id": "pod-gone", "container_name": "pod_gone"},
        {"pod_id": "pod-still", "container_name": "pod_still"},
    ]
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(
            success=True, error=None, reason_code="skipped_rented", details={"deleting_pods": deleting}
        )
    )
    backend_client.rented_now = RentedExecutorsResponse(executors={})
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [8080]})

    from tests.helpers import make_context

    ctx = make_context(services=services, state=state, ssh=_InspectSSH(stderr))

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.event.reason_code == Msg.PROBE_SKIPPED_FOR_AN_UNLISTED_POD.reason
    states = {s.pod_id: s.container_state.value for s in result.updates["state"].pod_states}
    assert states == {"pod-gone": "absent", "pod-still": "running"}


@pytest.mark.asyncio
@pytest.mark.parametrize("stderr", ["Error: No such object: pod_gone0\n", "error: no such object: pod_gone0\n"])
async def test_a_missing_object_line_about_another_container_leaves_the_deleting_pod_unread(stderr):
    """lio#2704 review: "pod_gone0" is missing, not "pod_gone"; a prefix match told the backend a pod it was still
    deleting is gone."""
    deleting = [
        {"pod_id": "pod-gone", "container_name": "pod_gone"},
        {"pod_id": "pod-still", "container_name": "pod_still"},
    ]
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(
            success=True, error=None, reason_code="skipped_rented", details={"deleting_pods": deleting}
        )
    )
    backend_client.rented_now = RentedExecutorsResponse(executors={})
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [8080]})

    from tests.helpers import make_context

    ctx = make_context(services=services, state=state, ssh=_InspectSSH(stderr))

    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    states = {s.pod_id: s.container_state.value for s in result.updates["state"].pod_states}
    assert states == {"pod-still": "running"}


class _SlowInspectSSH(_InspectSSH):
    """A host whose `docker inspect` takes longer than the task has left."""

    async def run(self, command, **kwargs):
        if command.startswith("/usr/bin/docker inspect"):
            self.commands.append(command)
            await asyncio.sleep(5)
        return await super().run(command, **kwargs)


@pytest.mark.asyncio
async def test_a_late_backend_answer_leaves_the_deleting_pods_read_only_the_task_time_left():
    """DAH-7816 review: the backend's answer came at +120 s of the task and a 29.6 s inspect ran into the task cancel,
    so the cycle published nothing. The read gets only the time left past the cleanup and result reserve, so the
    result still comes back."""
    deleting = [{"pod_id": "pod-gone", "container_name": "pod_gone"}]
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(
            success=True, error=None, reason_code="skipped_rented", details={"deleting_pods": deleting}
        )
    )
    backend_client.rented_now = RentedExecutorsResponse(executors={})
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    state = build_state(specs={"verified_ports": [8080]})

    from tests.helpers import make_context

    ssh = _SlowInspectSSH()
    ctx = make_context(services=services, state=state, ssh=ssh)

    # 200 s before the backend answers, 31 s after: one second for the read once the 30 s reserve is kept
    started = asyncio.get_running_loop().time()
    with (
        patch("neurons.validators.src.services.task.checks.rental_verification.settings"),
        patch(
            "neurons.validators.src.services.task.checks.rental_verification.task_seconds_left",
            lambda ctx: 31 if backend_client.called_with is not None else 200,
        ),
    ):
        result = await RentalVerificationCheck().run(ctx)

    assert asyncio.get_running_loop().time() - started < 3
    assert result.event.reason_code == Msg.PROBE_SKIPPED_FOR_AN_UNLISTED_POD.reason
    assert any(c.startswith("/usr/bin/docker inspect") for c in ssh.commands)
    assert not result.updates.get("state") or not result.updates["state"].pod_states


# DAH-6784: only a container check the backend really ran on an idle node lists the check as passed in full


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reason_code", "listed"),
    [(None, True), ("skipped_filler", False), ("raced_rent", False)],  # skipped_rented fails as a rental (see above)
)
async def test_only_a_health_check_the_backend_really_ran_is_the_full_check(reason_code, listed):
    backend_client = DummyBackendClient(
        response=ExecutorHealthCheckResponse(success=True, error=None, details={}, reason_code=reason_code)
    )
    services = build_services(backend=backend_client, container_cleanup=ContainerCleanup())
    from tests.helpers import make_context

    ctx = make_context(services=services, state=build_state(specs={"verified_ports": [8080]}))
    with patch("neurons.validators.src.services.task.checks.rental_verification.settings"):
        result = await RentalVerificationCheck().run(ctx)

    assert result.passed is True
    assert (result.updates.get("idle_check_passed") is True) is listed


@pytest.mark.asyncio
async def test_a_pass_on_a_rented_node_is_not_the_full_check():
    backend_client = DummyBackendClient(response=ExecutorHealthCheckResponse(success=True, error=None, details={}))
    ctx = _filler_context(
        backend_client=backend_client,
        ssh_client=FillerSSHClient(running=True),
        running_fillers=False,
        rented_pods=[RentedPod(pod_id="pod-1", container_name="c1")],
    ).model_copy(update={"rented": True})  # the pipeline sets ctx.rented from the cycle's snapshot

    result = await _run_filler_check(ctx)

    assert result.passed is True and "idle_check_passed" not in result.updates


@pytest.mark.asyncio
async def test_a_verified_filler_is_not_the_full_check():
    """With a filler on the node the check verifies the filler and runs no container check of its own."""
    backend_client = DummyBackendClient(response=ExecutorHealthCheckResponse(success=True, error=None, details={}))
    ctx = _filler_context(backend_client=backend_client, ssh_client=FillerSSHClient(running=True))

    result = await _run_filler_check(ctx)

    assert result.passed is True and "idle_check_passed" not in result.updates
    assert backend_client.called_with is None
