"""DAH-7429: a customer pod outlives its start command; the code it ended with is reported, not POD_NOT_RUNNING."""
import os
import signal
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from neurons.validators.src.services.task.checks.rented_machine import (
    PodRunningAndAuthorizedKeys,
    TenantEnforcementCheck,
    _check_pod_running_and_read_authorized_keys,
)
from payload_models.payloads import ContainerCreateRequest, CustomOptions, WorkloadKind
from services.docker_service import DockerService
from services.rental_docker_sdk import (
    START_COMMAND_EXIT_CODE_FILE,
    START_COMMAND_WRAPPER_ENTRYPOINT,
    START_COMMAND_WRAPPER_SCRIPT,
    ContainerRunSpec,
    GpuDockerConfig,
    _build_host_config_kwargs,
    wrapped_start_argv,
)

from tests.test_gpu_usage_check import _scored_ctx, _snapshot_with_pod


def _wrapper(tmp_path, *command):
    code_file = tmp_path / "code"
    script = START_COMMAND_WRAPPER_SCRIPT.replace(START_COMMAND_EXIT_CODE_FILE, str(code_file))
    return code_file, subprocess.Popen(["/bin/sh", "-c", script, "lium-start", *command])


def _wait_for(predicate, seconds=5.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_wrapper_outlives_the_command_and_records_its_exit_code(tmp_path):
    code_file, proc = _wrapper(tmp_path, "sh", "-c", "exit 3")
    try:
        assert _wait_for(code_file.exists)
        assert code_file.read_text().strip() == "3"
        assert proc.poll() is None
    finally:
        proc.kill()
        proc.wait()


def test_docker_stop_term_ends_the_command_and_the_wrapper_promptly(tmp_path):
    marker, ready = tmp_path / "termed", tmp_path / "ready"
    code_file, proc = _wrapper(
        tmp_path, "sh", "-c", f"trap 'touch {marker}; exit 0' TERM; touch {ready}; sleep 30 & wait"
    )
    assert _wait_for(ready.exists)
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=5) == 0
    assert marker.exists()
    assert not code_file.exists()


def test_term_after_the_command_ended_exits_promptly(tmp_path):
    code_file, proc = _wrapper(tmp_path, "true")
    assert _wait_for(code_file.exists)
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(timeout=5) == 0


def test_a_restart_clears_the_previous_exit_code(tmp_path):
    code_file = tmp_path / "code"
    code_file.write_text("1\n")
    _, proc = _wrapper(tmp_path, "sleep", "30")
    try:
        assert _wait_for(lambda: not code_file.exists())
    finally:
        os.kill(proc.pid, signal.SIGTERM)
        proc.wait(timeout=5)


@pytest.mark.parametrize(
    ("entrypoint", "command", "image", "expected"),
    [
        (None, (), (("/opt/nvidia/nvidia_entrypoint.sh",), ("python", "app.py")),
         ("/opt/nvidia/nvidia_entrypoint.sh", "python", "app.py")),
        # a given Cmd replaces the image's, its Entrypoint stays
        (None, ("python", "train.py"), (("/start.sh",), ("serve",)), ("/start.sh", "python", "train.py")),
        # a given Entrypoint drops the image's Cmd (Docker's merge)
        ("/run.sh --fast", (), (("/start.sh",), ("serve",)), ("/run.sh", "--fast")),
        ("/run.sh", ("x",), None, ("/run.sh", "x")),
        # image not read: Docker's own merge is unknown, so no wrapper
        (None, ("python", "train.py"), None, ()),
        (None, (), ((), ()), ()),
        # these must be PID 1 themselves
        (None, (), ((), ("/sbin/init",)), ()),
        (None, (), (("/lib/systemd/systemd",), ()), ()),
    ],
)
def test_wrapped_start_argv(entrypoint, command, image, expected):
    assert wrapped_start_argv(entrypoint, command, image) == expected


def _run_spec(*, is_sysbox=None, workload_kind=WorkloadKind.CUSTOMER_RENTAL, startup_commands=None):
    docker_service = DockerService(
        ssh_service=Mock(), redis_service=Mock(), attestation_service=Mock(), rental_docker_client_factory=Mock()
    )
    return docker_service._build_rental_container_run_spec(
        payload=ContainerCreateRequest(
            miner_hotkey="hk",
            executor_id="ex",
            pod_id="pod",
            docker_image="img:tag",
            gpu_uuids=["g0"],
            is_sysbox=is_sysbox,
            workload_kind=workload_kind,
        ),
        container_name="pod",
        custom_options=CustomOptions(startup_commands=startup_commands),
        port_maps=[],
        local_volume="volume_pod",
        local_volume_path="/root",
        encrypted_local_volume=False,
        external_volume_name=None,
        gpu_devices=GpuDockerConfig(),
        effective_storage_limit_gb=None,
        cpu_count=None,
        image_default_command=(("/start.sh",), ("serve",)),
    )


def test_customer_pod_runs_its_command_under_the_wrapper_and_docker_init():
    spec = _run_spec(startup_commands="python train.py")
    assert (spec.entrypoint, spec.command, spec.init) == (
        START_COMMAND_WRAPPER_ENTRYPOINT,
        ("/start.sh", "python", "train.py"),
        True,
    )
    assert _build_host_config_kwargs(spec)["init"] is True


@pytest.mark.parametrize("spec_kwargs", [{"is_sysbox": True}, {"workload_kind": WorkloadKind.FILLER}])
def test_sysbox_and_filler_pods_keep_their_own_command(spec_kwargs):
    spec = _run_spec(startup_commands="python train.py", **spec_kwargs)
    assert (spec.entrypoint, spec.command, spec.init) == (None, ("python", "train.py"), False)
    assert "init" not in _build_host_config_kwargs(spec)


def test_plain_spec_sets_no_init():
    assert "init" not in _build_host_config_kwargs(ContainerRunSpec(image="i", name="n"))


class _SSH:
    def __init__(self, code_stdout, code_status=0):
        self.code_stdout, self.code_status = code_stdout, code_status

    async def run(self, command):
        if "docker ps" in command:
            return SimpleNamespace(stdout="cid", stderr="", exit_status=0)
        if START_COMMAND_EXIT_CODE_FILE in command:
            return SimpleNamespace(stdout=self.code_stdout, stderr="", exit_status=self.code_status)
        return SimpleNamespace(stdout="ssh-ed25519 AAAA renter\n", stderr="", exit_status=0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stdout", "status", "expected"),
    [("137\n", 0, 137), ("0\n", 0, 0), ("", 1, None), ("garbage", 0, None), ("99999", 0, None)],
)
async def test_running_pod_read_carries_the_start_command_exit_code(stdout, status, expected):
    read = await _check_pod_running_and_read_authorized_keys(_SSH(stdout, status), "pod_x")
    assert (read.running, read.authorized_keys, read.start_command_exit_code) == (
        True, ["ssh-ed25519 AAAA renter"], expected
    )


@pytest.mark.asyncio
async def test_a_pod_whose_command_ended_is_running_with_its_exit_code(context_factory):
    ctx = _scored_ctx(context_factory, rented_data=_snapshot_with_pod(last_verifyx_download_speed=800.0))
    rented_machine = "neurons.validators.src.services.task.checks.rented_machine"
    read = PodRunningAndAuthorizedKeys(running=True, authorized_keys=[], start_command_exit_code=1)
    with (
        patch(f"{rented_machine}._check_pod_running_and_read_authorized_keys", AsyncMock(return_value=read)),
        patch(f"{rented_machine}._restore_missing_volume_mount", AsyncMock(return_value=True)),
    ):
        result = await TenantEnforcementCheck().run(ctx)
    (state,) = result.updates["state"].pod_states
    assert (state.container_state.value, state.start_command_exit_code) == ("running", 1)
    assert result.updates["rented"] is True
