"""After a failed pod reboot the validator checks whether the host can start a GPU container.

A rented pod in REBOOT_FAILED whose container is not running gets POD_NOT_RUNNING, which the backend
skips for a pod under a platform operation, so a host that can no longer start a container stayed
active and billed. The host is asked to start the executor's own image with
`nvidia-smi -L`; with the flag on, a refusal clears the verified job without the POD_NOT_RUNNING reason.
"""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from neurons.validators.src.services.task.checks import rented_machine
from neurons.validators.src.services.task.checks.rented_machine import TenantEnforcementCheck
from neurons.validators.src.services.task.messages import TenantEnforcementMessages as Msg
from neurons.validators.src.services.task.runner import SSHCommandResult
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse, RentedPod
from protocol.vc_protocol.validator_requests import ResetVerifiedJobReason
from test_rented_machine_check import (
    DummyBackendClient,
    DummyScoreCalculator,
    DummySSHClient,
    MockContainerCleanup,
)

from helpers import build_context_config, build_services, build_state

EXECUTOR_UUID = "executor-123"
MINER = "miner-hotkey"
CONTAINER_ID = "executor-container-id"
IMAGE_ID = "sha256:" + "a" * 64
NVIDIA_HOOK_ERROR = (
    "docker: Error response from daemon: failed to create task for container: OCI runtime create failed:"
    " nvidia-container-cli: initialization error: nvml error: driver not loaded"
)


class FakeRunner:
    def __init__(self, *, image: SSHCommandResult | None = None, gpu_run: SSHCommandResult | None = None):
        self.image = image or _result(0, stdout=IMAGE_ID)
        self.gpu_run = gpu_run or _result(0, stdout="GPU 0: NVIDIA H100 (UUID: GPU-1)")
        self.commands: list[str] = []

    async def run(self, cmd: str, **kwargs) -> SSHCommandResult:
        self.commands.append(cmd)
        return self.image if "docker inspect" in cmd else self.gpu_run


def _result(exit_code: int, *, stdout: str = "", stderr: str = "", error_type: str | None = None) -> SSHCommandResult:
    now = datetime.now(UTC)
    return SSHCommandResult(
        command="",
        command_id="id",
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        duration_ms=1,
        started_at=now,
        finished_at=now,
        success=exit_code == 0,
        error_type=error_type,
    )


def _context(
    context_factory,
    runner: FakeRunner,
    *,
    pod_status: str | None = "REBOOT_FAILED",
    owner: str = MINER,
    neighbours: int = 0,
    validator: str = "validator-a",
):
    rented_data = RentedExecutorsResponse(
        executors={
            EXECUTOR_UUID: RentedExecutor(
                miner_hotkey=owner,
                executor_ip_address="127.0.0.1",
                executor_ip_port="22",
                pods=[RentedPod(pod_id="pod-1", container_name="pod_pod-1", status=pod_status)]
                + [
                    RentedPod(pod_id=f"pod-n{i}", container_name=f"pod_pod-n{i}", status="RUNNING")
                    for i in range(neighbours)
                ],
            )
        },
        banned_guids=[],
    )
    recovery = AsyncMock()
    recovery.recover_pod_after_stale_vloopback_mount.return_value = False
    return context_factory(
        services=build_services(
            score_calculator=DummyScoreCalculator(),
            container_cleanup=MockContainerCleanup(),
            backend=DummyBackendClient(active=True),
            pod_recovery=recovery,
        ),
        config=build_context_config(validator_keypair=SimpleNamespace(ss58_address=validator)),
        state=build_state(
            specs={"docker": {"container_id": CONTAINER_ID}},
            gpu_processes=[],
            gpu_details=[],
            rented_data=rented_data,
        ),
        ssh=DummySSHClient(pod_running=False),
        runner=runner,
        miner_hotkey=MINER,
        executor_ssh_private_key="ssh-key",
    )


async def _run(ctx, *, enabled: bool = True, recover_stale_pods: bool = True):
    with patch.object(rented_machine.settings, "REBOOT_FAILED_HOST_CHECK_ENABLED", enabled):
        return await TenantEnforcementCheck(recover_stale_pods=recover_stale_pods).run(ctx)


@pytest.mark.asyncio
async def test_a_host_that_cannot_start_a_gpu_container_after_a_failed_reboot_is_reset(context_factory):
    runner = FakeRunner(gpu_run=_result(125, stderr=NVIDIA_HOOK_ERROR))

    result = await _run(_context(context_factory, runner))

    assert result.passed is False
    assert result.event.reason_code == Msg.REBOOT_FAILED_HOST_FAULT.reason
    assert result.updates["clear_verified_job_info"] is True
    assert "clear_verified_job_reason" not in result.updates
    evidence = result.updates["clear_verified_job_evidence"]
    assert evidence["reason_code"] == "REBOOT_FAILED_HOST_FAULT"
    assert evidence["pod_id"] == "pod-1"
    assert evidence["rented_pod_ids"] == ["pod-1"]
    assert evidence["host_gpu_container"]["exit_code"] == 125
    assert "nvidia-container-cli" in evidence["host_gpu_container"]["stderr_tail"]


@pytest.mark.asyncio
async def test_the_host_check_runs_the_executors_own_image_with_gpus(context_factory):
    runner = FakeRunner(gpu_run=_result(125, stderr=NVIDIA_HOOK_ERROR))

    await _run(_context(context_factory, runner))

    assert CONTAINER_ID in runner.commands[0]
    assert "--gpus all" in runner.commands[1]
    name = f"{rented_machine._HOST_GPU_CONTAINER_NAME}-validator-a"
    assert runner.commands[1].startswith(f"/usr/bin/docker rm -f {name} >/dev/null 2>&1; exec /usr/bin/docker run ")
    assert f"docker run --rm --name {name} " in runner.commands[1]
    assert f"--entrypoint nvidia-smi {IMAGE_ID} -L" in runner.commands[1]


@pytest.mark.asyncio
async def test_the_leftover_cleanup_leaves_another_validators_probe_alone(context_factory):
    runner = FakeRunner()

    await _run(_context(context_factory, runner, validator="validator-b"))

    assert runner.commands[1].count("-validator-b ") == 2
    assert "validator-a" not in runner.commands[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_a_dry_run_starts_nothing_on_the_host(context_factory, enabled):
    runner = FakeRunner(gpu_run=_result(125, stderr=NVIDIA_HOOK_ERROR))

    result = await _run(_context(context_factory, runner), enabled=enabled, recover_stale_pods=False)

    assert result.event.reason_code == Msg.POD_NOT_RUNNING.reason
    assert runner.commands == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "image", [_result(-1, error_type="timeout"), _result(1, stderr="Error: No such object")]
)
async def test_a_failed_inspect_is_logged_and_decides_nothing(context_factory, caplog, image):
    runner = FakeRunner(image=image)

    with caplog.at_level("INFO"):
        result = await _run(_context(context_factory, runner))

    assert result.event.reason_code == Msg.POD_NOT_RUNNING.reason
    assert len(runner.commands) == 1
    assert "REBOOT_FAILED_HOST_CHECK" in caplog.text


@pytest.mark.asyncio
async def test_a_leftover_still_being_removed_is_no_host_fault(context_factory):
    name = f"{rented_machine._HOST_GPU_CONTAINER_NAME}-validator-a"
    conflict = f'docker: Error response from daemon: Conflict. The container name "/{name}" is already in use by container "1".'
    runner = FakeRunner(gpu_run=_result(125, stderr=conflict))

    result = await _run(_context(context_factory, runner))

    assert result.event.reason_code == Msg.POD_NOT_RUNNING.reason


@pytest.mark.asyncio
async def test_a_healthy_host_keeps_pod_not_running(context_factory):
    runner = FakeRunner()

    result = await _run(_context(context_factory, runner))

    assert result.event.reason_code == Msg.POD_NOT_RUNNING.reason
    assert result.updates["clear_verified_job_reason"] == ResetVerifiedJobReason.POD_NOT_RUNNING.value


@pytest.mark.asyncio
async def test_a_timeout_decides_nothing(context_factory):
    runner = FakeRunner(gpu_run=_result(-1, error_type="timeout"))

    result = await _run(_context(context_factory, runner))

    assert result.event.reason_code == Msg.POD_NOT_RUNNING.reason


@pytest.mark.asyncio
async def test_an_image_id_that_is_not_a_digest_skips_the_check(context_factory):
    runner = FakeRunner(image=_result(0, stdout="busybox; reboot"))

    result = await _run(_context(context_factory, runner))

    assert result.event.reason_code == Msg.POD_NOT_RUNNING.reason
    assert len(runner.commands) == 1


@pytest.mark.asyncio
async def test_the_flag_off_only_logs_the_hosts_answer(context_factory, caplog):
    runner = FakeRunner(gpu_run=_result(125, stderr=NVIDIA_HOOK_ERROR))

    with caplog.at_level("INFO"):
        result = await _run(_context(context_factory, runner), enabled=False)

    assert result.event.reason_code == Msg.POD_NOT_RUNNING.reason
    assert len(runner.commands) == 2
    assert "REBOOT_FAILED_HOST_CHECK" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("gpu_run", [_result(0), _result(125, stderr=NVIDIA_HOOK_ERROR)], ids=["host_ok", "host_fault"])
async def test_a_reboot_retry_that_finishes_during_the_check_keeps_the_node(context_factory, enabled, gpu_run):
    runner = FakeRunner(gpu_run=gpu_run)
    ctx = _context(context_factory, runner)
    answer = runner.run

    async def run(cmd: str, **kwargs) -> SSHCommandResult:
        ctx.ssh.pod_running = "docker run" in cmd
        return await answer(cmd, **kwargs)

    runner.run = run

    result = await _run(ctx, enabled=enabled)

    assert len(runner.commands) == 2
    assert result.passed is True
    assert "clear_verified_job_info" not in result.updates


@pytest.mark.asyncio
async def test_a_running_pod_status_runs_no_host_check(context_factory):
    runner = FakeRunner(gpu_run=_result(125, stderr=NVIDIA_HOOK_ERROR))

    result = await _run(_context(context_factory, runner, pod_status="RUNNING"))

    assert result.event.reason_code == Msg.POD_NOT_RUNNING.reason
    assert runner.commands == []


@pytest.mark.asyncio
async def test_a_rental_another_miner_owns_runs_no_host_check(context_factory):
    runner = FakeRunner(gpu_run=_result(125, stderr=NVIDIA_HOOK_ERROR))

    result = await _run(_context(context_factory, runner, owner="other-miner"))

    assert result.event.reason_code == Msg.POD_NOT_RUNNING.reason
    assert runner.commands == []


def test_the_flag_ships_off():
    assert type(rented_machine.settings).model_fields["REBOOT_FAILED_HOST_CHECK_ENABLED"].default is False


@pytest.mark.asyncio
async def test_a_split_box_with_a_healthy_neighbour_is_not_reset(context_factory):
    """taiberium on #1526: the verdict resets the whole node, so on a box another pod shares it
    would stop billing the healthy neighbour too; the host check runs only for the node's only
    pod."""
    runner = FakeRunner(gpu_run=_result(125, stderr=NVIDIA_HOOK_ERROR))

    result = await _run(_context(context_factory, runner, neighbours=1))

    assert result.event.reason_code == Msg.POD_NOT_RUNNING.reason
    assert not any("docker run" in command for command in runner.commands)


@pytest.mark.asyncio
async def test_a_signal_killed_docker_client_is_not_a_host_fault(context_factory):
    """asyncssh reports -1 when a signal kills the `docker` client: unknown, not a host refusal."""
    runner = FakeRunner(gpu_run=_result(-1))

    result = await _run(_context(context_factory, runner))

    assert result.event.reason_code == Msg.POD_NOT_RUNNING.reason
