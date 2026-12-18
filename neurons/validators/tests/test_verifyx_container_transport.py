from __future__ import annotations

import asyncio
from dataclasses import replace
import stat
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from core.config import settings
from protocol.vc_protocol.compute_requests import (
    NetworkEMA,
    RentedExecutor,
    RentedExecutorsResponse,
    RentedPod,
)
from services import verifyx_validation_service as service_module
from services.task.checks import verifyx as module
from services.task.checks.verifyx import VerifyXCheck, VerifyXColdRetryCheck, _in_container
from services.verifyx_validation_service import (
    LIB_PATH,
    STDERR_TAIL_BYTES,
    VERIFYX_CONTAINER_NET_MARKER,
    VERIFYX_CONTAINER_UNAVAILABLE_EXIT,
    VerifyXFailureClass,
    VerifyXResponse,
    VerifyXValidationService,
    container_command,
    container_name_for_run,
)

from tests.helpers import build_state, make_context

DIGEST = "a" * 64
LOCAL_IMAGE = "sha256:" + "1" * 64


def test_the_container_command_runs_the_executor_on_the_rentals_bridge():
    cmd = container_command("python:3.12-slim", 42, "deadbeef", DIGEST, run_dir=".verifyx-abc123", timeout_seconds=120)
    assert "net=lium-rentals" in cmd and "net=bridge" in cmd
    assert "--name lium-verifyx-abc123" in cmd
    assert "--gpus all" in cmd
    assert "-e NVIDIA_DRIVER_CAPABILITIES=utility" in cmd
    assert "--seed 42" in cmd and "--cipher_text deadbeef" in cmd
    assert "sha256sum /usr/lib/libverifyx.so" in cmd
    assert f'[ "$got" = {DIGEST} ]' in cmd
    assert "timeout -k 10 120 " in cmd
    assert VERIFYX_CONTAINER_NET_MARKER in cmd
    assert "find /src" not in cmd


def test_the_probe_container_gets_its_files_from_the_executor_not_a_bind_mount():
    cmd = container_command("python:3.12-slim", 42, "deadbeef", DIGEST)
    assert " -v " not in cmd
    assert '/usr/bin/docker cp /usr/lib/libverifyx.so "$c":/usr/lib/libverifyx.so' in cmd
    assert '/usr/bin/docker cp "$d"/verifyx_executor.py "$c":/tmp/verifyx_executor.py' in cmd
    assert "/usr/bin/docker create" in cmd
    assert '/usr/bin/docker start -a "$c"' in cmd
    assert '/usr/bin/docker rm -f "$c"' in cmd


def test_default_container_image_uses_executor_local_image():
    assert settings.VERIFYX_CONTAINER_IMAGE == ""


def _ctx(remote_dir="/root/app/abc", rented_data=None, specs=None):
    return make_context(state=build_state(specs=specs or {}, remote_dir=remote_dir, rented_data=rented_data))


def _ok_response(download_speed: float = 400.0, **diagnostics) -> VerifyXResponse:
    return VerifyXResponse(
        data={
            "success": True,
            "network": {
                "download_speed": download_speed,
                "upload_speed": 100.0,
                "package_download_speed": download_speed,
                "capacity_download_speed": download_speed,
                "success": True,
            },
            "ram": {"total": 1, "used": 0, "free": 1, "available": 1, "utilization": 0, "success": True},
            "hard_disk": {"total": 1, "used": 0, "free": 1, "utilization": 0, "success": True},
            "errors": [],
        },
        diagnostics=diagnostics or None,
    )


@pytest.mark.asyncio
async def test_the_container_run_carries_the_gated_library_digest_and_resolves_local_image():
    service = VerifyXValidationService()
    commands = []

    async def gate(shell, default_extra):
        return LIB_PATH, "b" * 64

    def prepare(machine_spec, default_extra, overrides=None, *, lib_name=None):
        return SimpleNamespace(seed=7, cipher_text="cd" * 64, log_extra={})

    async def run(cmd, **kwargs):
        commands.append((cmd, kwargs))
        if "inspect --format" in cmd:
            return SimpleNamespace(stdout=LOCAL_IMAGE, stderr="", exit_code=0, error_type=None, error_message=None)
        return SimpleNamespace(
            stdout="cipher-output",
            stderr=f"{VERIFYX_CONTAINER_NET_MARKER}lium-rentals\n",
            exit_code=0,
            error_type=None,
            error_message=None,
        )

    ctx = _ctx(specs={"docker": {"container_id": "exec123"}})
    ctx = ctx.model_copy(update={"runner": SimpleNamespace(run=run)})
    with (
        patch.object(service, "_executor_library", gate),
        patch.object(service, "prepare_verifyx_challenge", prepare),
        patch.object(service, "evaluate_verifyx_capture", lambda *args: _ok_response()),
    ):
        response = await service.validate_verifyx_in_container(
            ctx,
            ctx.state.specs,
            run_dir=".verifyx-abc123",
            deadline_monotonic=time.monotonic() + 200,
        )

    assert response is not None
    assert response.diagnostics["transport"] == "container"
    assert response.diagnostics["container_network"] == "lium-rentals"
    assert "inspect --format '{{.Image}}' exec123" in commands[0][0]
    assert LOCAL_IMAGE in commands[1][0]
    assert "--name lium-verifyx-abc123" in commands[1][0]
    assert f'[ "$got" = {"b" * 64} ]' in commands[1][0]


@pytest.mark.asyncio
async def test_container_setup_unavailable_falls_back_to_host_ssh(monkeypatch):
    service = VerifyXValidationService()

    async def gate(shell, default_extra):
        return LIB_PATH, DIGEST

    def prepare(machine_spec, default_extra, overrides=None, *, lib_name=None):
        return SimpleNamespace(seed=7, cipher_text="cd" * 64, log_extra={})

    async def run(cmd, **kwargs):
        if "inspect --format" in cmd:
            return SimpleNamespace(stdout=LOCAL_IMAGE, stderr="", exit_code=0, error_type=None, error_message=None)
        return SimpleNamespace(
            stdout="",
            stderr="lium_verifyx_container_unavailable=docker_create\n",
            exit_code=VERIFYX_CONTAINER_UNAVAILABLE_EXIT,
            error_type=None,
            error_message=None,
        )

    ssh_calls = []

    async def host_fallback(**kwargs):
        ssh_calls.append(kwargs)
        return _ok_response(350.0)

    monkeypatch.setattr(module.settings, "VERIFYX_IN_CONTAINER", True)
    monkeypatch.setattr(service_module.settings, "VERIFYX_CONTAINER_IMAGE", "")
    ctx = _ctx(specs={"gpu": {"count": 1, "details": []}, "docker": {"container_id": "exec123"}})
    ctx = ctx.model_copy(
        update={
            "runner": SimpleNamespace(run=run),
            "services": replace(ctx.services, verifyx=service),
        }
    )
    with (
        patch.object(service, "_executor_library", gate),
        patch.object(service, "prepare_verifyx_challenge", prepare),
        patch.object(service, "validate_verifyx_and_process_job", host_fallback),
        patch.object(module, "task_seconds_left", lambda _ctx: 600.0),
    ):
        result = await VerifyXCheck().run(ctx)

    assert result.passed is True
    assert result.event.what_we_saw["transport"] == "ssh"
    assert len(ssh_calls) == 1
    assert ssh_calls[0]["run_dir"].startswith(".verifyx-")
    assert ssh_calls[0]["deadline_monotonic"] is not None


@pytest.mark.asyncio
async def test_inner_container_failure_does_not_fall_back_to_host_ssh(monkeypatch):
    service = VerifyXValidationService()

    async def gate(shell, default_extra):
        return LIB_PATH, DIGEST

    def prepare(machine_spec, default_extra, overrides=None, *, lib_name=None):
        return SimpleNamespace(seed=7, cipher_text="cd" * 64, log_extra={})

    async def run(cmd, **kwargs):
        return SimpleNamespace(
            stdout="",
            stderr="lium_verifyx_net=lium-rentals\nlibrary digest deadbeef\n",
            exit_code=3,
            error_type=None,
            error_message=None,
        )

    host_fallback = AsyncMock(return_value=_ok_response(350.0))
    monkeypatch.setattr(module.settings, "VERIFYX_IN_CONTAINER", True)
    monkeypatch.setattr(service_module.settings, "VERIFYX_CONTAINER_IMAGE", "custom:pinned")
    ctx = _ctx(specs={"gpu": {"count": 1, "details": []}})
    ctx = ctx.model_copy(
        update={
            "runner": SimpleNamespace(run=run),
            "services": replace(ctx.services, verifyx=service),
        }
    )
    with (
        patch.object(service, "_executor_library", gate),
        patch.object(service, "prepare_verifyx_challenge", prepare),
        patch.object(service, "validate_verifyx_and_process_job", host_fallback),
        patch.object(module, "task_seconds_left", lambda _ctx: 600.0),
    ):
        result = await VerifyXCheck().run(ctx)

    assert result.passed is False
    assert host_fallback.await_count == 0
    assert result.event.what_we_saw["transport"] == "container"
    assert result.event.what_we_saw["container_network"] == "lium-rentals"


@pytest.mark.asyncio
async def test_container_probe_catches_unexpected_exceptions_and_bounds_stderr(monkeypatch):
    service = VerifyXValidationService()
    monkeypatch.setattr(service_module.settings, "VERIFYX_CONTAINER_IMAGE", "custom:pinned")

    async def gate(shell, default_extra):
        return LIB_PATH, DIGEST

    ctx = _ctx()
    with (
        patch.object(service, "_executor_library", gate),
        patch.object(service, "prepare_verifyx_challenge", side_effect=RuntimeError("boom")),
    ):
        res = await service.validate_verifyx_in_container(ctx, {})

    assert res is not None
    assert res.error == "unexpected error (boom)"
    assert res.diagnostics["failure_class"] == VerifyXFailureClass.UNKNOWN.value
    assert res.diagnostics["transport"] == "container"

    huge_stderr = "x" * (STDERR_TAIL_BYTES + 1000)

    async def run(cmd, **kwargs):
        return SimpleNamespace(stdout="", stderr=huge_stderr, exit_code=1, error_type=None, error_message=None)

    ctx = ctx.model_copy(
        update={"runner": SimpleNamespace(run=run)}
    )
    with (
        patch.object(service, "_executor_library", gate),
        patch.object(
            service,
            "prepare_verifyx_challenge",
            lambda *a, **kw: SimpleNamespace(seed=1, cipher_text="aa", log_extra={}),
        ),
    ):
        res2 = await service.validate_verifyx_in_container(ctx, {})

    assert res2 is not None
    assert len(res2.diagnostics["stderr_tail"].encode("utf-8")) <= STDERR_TAIL_BYTES


@pytest.mark.asyncio
async def test_verifyx_check_and_cold_retry_report_container_transport_and_network(monkeypatch):
    monkeypatch.setattr(module.settings, "VERIFYX_IN_CONTAINER", True)
    seen = []

    class FakeVerifyX:
        async def validate_verifyx_in_container(self, ctx, specs, challenge_config_overrides=None, **kwargs):
            seen.append(kwargs)
            speed = 50.0 if len(seen) == 1 else 300.0
            return _ok_response(speed, transport="container", container_network="lium-rentals")

        async def kill_remote_verifyx(self, shell, run_dir, default_extra):
            return True

    rented = RentedExecutorsResponse(
        executors={},
        network_ema={"executor-123": NetworkEMA(ema_verifyx_download_speed=None, ema_verifyx_upload_speed=None)},
    )
    ctx = _ctx(specs={"gpu": {"count": 1, "details": []}}, rented_data=rented)
    ctx = ctx.model_copy(
        update={
            "executor": ctx.executor.model_copy(update={"uuid": "executor-123"}),
            "services": replace(ctx.services, verifyx=FakeVerifyX()),
        }
    )

    async def stay_idle(*_args):
        await asyncio.sleep(60)

    with (
        patch.object(module, "task_seconds_left", lambda _ctx: 600.0),
        patch.object(module, "_not_idle_now", AsyncMock(return_value=(None, time.time()))),
        patch.object(module, "_until_not_idle", stay_idle),
        patch.object(module.DiskSpaceCheck, "run", AsyncMock(return_value=SimpleNamespace(passed=True))),
    ):
        first = await VerifyXCheck().run(ctx)
        assert first.passed is True
        assert first.event.what_we_saw["transport"] == "container"
        assert first.event.what_we_saw["container_network"] == "lium-rentals"
        assert seen[0]["run_dir"].startswith(".verifyx-")
        assert seen[0]["deadline_monotonic"] is not None

        ctx2 = ctx.model_copy(update=first.updates)
        retry = await VerifyXColdRetryCheck().run(ctx2)
        assert retry.passed is True
        assert retry.event.what_we_saw["transport"] == "container"
        assert retry.event.what_we_saw["container_network"] == "lium-rentals"
        assert seen[1]["run_dir"].startswith(".verifyx-retry-")
        assert seen[1]["deadline_monotonic"] is not None


@pytest.mark.asyncio
async def test_cut_off_container_run_is_stopped_by_kill_remote_verifyx(tmp_path, monkeypatch):
    fake_docker = tmp_path / "docker"
    state_dir = tmp_path / "docker-state"
    state_dir.mkdir()
    fake_docker.write_text(
        "#!/bin/sh\n"
        f"STATE={state_dir}\n"
        'cmd="$1"; shift\n'
        'case "$cmd" in\n'
        "  network) exit 0 ;;\n"
        "  create)\n"
        '    name=""\n'
        '    while [ "$#" -gt 0 ]; do\n'
        '      if [ "$1" = "--name" ]; then name="$2"; shift 2; else shift; fi\n'
        "    done\n"
        '    : > "$STATE/$name"\n'
        '    echo "$name"\n'
        "    exit 0 ;;\n"
        "  cp) exit 0 ;;\n"
        "  start)\n"
        '    name="$2"\n'
        '    echo $$ > "$STATE/$name.pid"\n'
        '    while [ -e "$STATE/$name" ]; do sleep 0.05; done\n'
        "    exit 137 ;;\n"
        "  inspect)\n"
        '    [ -e "$STATE/$1" ] ;;\n'
        "  rm)\n"
        '    shift\n'
        '    rm -f "$STATE/$1"\n'
        '    [ -f "$STATE/$1.pid" ] && kill -KILL "$(cat "$STATE/$1.pid")" 2>/dev/null || true\n'
        "    exit 0 ;;\n"
        "esac\n"
    )
    fake_docker.chmod(fake_docker.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(service_module, "DOCKER_BIN", str(fake_docker))

    run_dir = ".verifyx-cut1234"
    cname = container_name_for_run(run_dir)
    cmd = container_command("img", 7, "deadbeef", DIGEST, run_dir=run_dir, timeout_seconds=30)

    proc = await asyncio.create_subprocess_shell(
        cmd,
        cwd=tmp_path,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    for _ in range(100):
        if (state_dir / f"{cname}.pid").exists():
            break
        await asyncio.sleep(0.05)
    else:
        proc.kill()
        pytest.fail("stub container never started")

    class LocalShell:
        class _Client:
            async def run(self, command, timeout=None):
                p = await asyncio.create_subprocess_shell(
                    command,
                    cwd=tmp_path,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                out, err = await asyncio.wait_for(p.communicate(), timeout=timeout)
                return SimpleNamespace(stdout=out.decode(), stderr=err.decode(), exit_status=p.returncode)

        ssh_client = _Client()

    assert await VerifyXValidationService().kill_remote_verifyx(LocalShell(), run_dir, {}) is True
    await asyncio.wait_for(proc.wait(), 5)
    assert not (state_dir / cname).exists()
    assert (tmp_path / run_dir / "gone").exists()


def test_gone_mark_blocks_container_start_and_cleans_up(tmp_path, monkeypatch):
    fake_docker = tmp_path / "docker"
    started = tmp_path / "started"
    fake_docker.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        "  start) touch " + str(started) + "; exit 0 ;;\n"
        "  *) exit 0 ;;\n"
        "esac\n"
    )
    fake_docker.chmod(fake_docker.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(service_module, "DOCKER_BIN", str(fake_docker))

    run_dir = ".verifyx-early"
    (tmp_path / run_dir).mkdir()
    (tmp_path / run_dir / "gone").touch()
    cmd = container_command("img", 7, "deadbeef", DIGEST, run_dir=run_dir, timeout_seconds=30)
    res = subprocess.run(["/bin/sh", "-c", cmd], cwd=tmp_path, capture_output=True, text=True)

    assert res.returncode == 1
    assert not started.exists()


def test_remote_timeout_stops_and_removes_hung_container(tmp_path, monkeypatch):
    fake_docker = tmp_path / "docker"
    state_dir = tmp_path / "docker-state"
    state_dir.mkdir()
    fake_docker.write_text(
        "#!/bin/sh\n"
        f"STATE={state_dir}\n"
        'cmd="$1"; shift\n'
        'case "$cmd" in\n'
        "  network) exit 1 ;;\n"
        "  create)\n"
        '    name=""\n'
        '    while [ "$#" -gt 0 ]; do\n'
        '      if [ "$1" = "--name" ]; then name="$2"; shift 2; else shift; fi\n'
        "    done\n"
        '    : > "$STATE/$name"\n'
        '    echo "$name"\n'
        "    exit 0 ;;\n"
        "  cp) exit 0 ;;\n"
        "  start)\n"
        "    sleep 30\n"
        "    exit 0 ;;\n"
        "  rm)\n"
        "    shift\n"
        '    rm -f "$STATE/$1"\n'
        "    exit 0 ;;\n"
        "esac\n"
    )
    fake_docker.chmod(fake_docker.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(service_module, "DOCKER_BIN", str(fake_docker))

    run_dir = ".verifyx-hang"
    cname = container_name_for_run(run_dir)
    cmd = container_command("img", 7, "deadbeef", DIGEST, run_dir=run_dir, timeout_seconds=1)
    res = subprocess.run(["/bin/sh", "-c", cmd], cwd=tmp_path, capture_output=True, text=True, timeout=10)

    assert res.returncode == 124
    assert f"{VERIFYX_CONTAINER_NET_MARKER}bridge" in res.stderr
    assert not (state_dir / cname).exists()


@pytest.mark.asyncio
async def test_image_lookup_fallback_via_compose_label_and_host_fallback_when_missing(monkeypatch):
    service = VerifyXValidationService()
    monkeypatch.setattr(service_module.settings, "VERIFYX_CONTAINER_IMAGE", "")

    async def gate(shell, default_extra):
        return LIB_PATH, DIGEST

    seen = []

    async def run_label(cmd, **kwargs):
        seen.append(cmd)
        if "com.docker.compose.service=executor" in cmd:
            return SimpleNamespace(stdout=LOCAL_IMAGE, stderr="", exit_code=0, error_type=None, error_message=None)
        return SimpleNamespace(
            stdout="cipher",
            stderr=f"{VERIFYX_CONTAINER_NET_MARKER}bridge\n",
            exit_code=0,
            error_type=None,
            error_message=None,
        )

    ctx = _ctx(specs={}).model_copy(update={"runner": SimpleNamespace(run=run_label)})
    with (
        patch.object(service, "_executor_library", gate),
        patch.object(service, "prepare_verifyx_challenge", lambda *a, **kw: SimpleNamespace(seed=1, cipher_text="aa")),
        patch.object(service, "evaluate_verifyx_capture", lambda *a: _ok_response()),
    ):
        res = await service.validate_verifyx_in_container(ctx, {})
    assert res is not None and res.diagnostics["container_network"] == "bridge"
    assert "com.docker.compose.service=executor" in seen[0]

    async def run_missing(cmd, **kwargs):
        return SimpleNamespace(stdout="", stderr="not found", exit_code=1, error_type=None, error_message=None)

    ctx_missing = _ctx(specs={}).model_copy(update={"runner": SimpleNamespace(run=run_missing)})
    with patch.object(service, "_executor_library", gate):
        res_missing = await service.validate_verifyx_in_container(ctx_missing, {})
    assert res_missing is not None
    assert res_missing.diagnostics["container_unavailable"] == "image_unavailable"


@pytest.mark.asyncio
async def test_cold_retry_container_deadline_cut_kills_and_keeps_first_sample(monkeypatch):
    monkeypatch.setattr(module.settings, "VERIFYX_IN_CONTAINER", True)
    kills = []

    class FakeVerifyX:
        async def validate_verifyx_in_container(self, ctx, specs, challenge_config_overrides=None, **kwargs):
            return None

        async def kill_remote_verifyx(self, shell, run_dir, default_extra):
            kills.append(run_dir)
            return True

    first = _ok_response(50.0, transport="container")
    pending = module.ColdRetryPending(
        sizing={},
        prev_ema=None,
        first_download_speed_mbps=50.0,
        first_result=first,
        transport="container",
        base_specs={},
    )
    ctx = _ctx(specs={"gpu": {"count": 1, "details": []}})
    ctx = ctx.model_copy(
        update={
            "state": build_state(specs={"gpu": {"count": 1, "details": []}}, verifyx_cold_retry=pending),
            "services": replace(ctx.services, verifyx=FakeVerifyX()),
        }
    )
    async def stay_idle(*_args):
        await asyncio.sleep(60)

    with (
        patch.object(module, "task_seconds_left", lambda _ctx: 600.0),
        patch.object(module, "_not_idle_now", AsyncMock(return_value=(None, time.time()))),
        patch.object(module, "_until_not_idle", stay_idle),
    ):
        result = await VerifyXColdRetryCheck().run(ctx)

    assert result.passed is False
    assert result.event.what_we_saw["cold_sample_retry"]["timed_out"] is True
    assert len(kills) == 1 and kills[0].startswith(".verifyx-retry-")


def test_the_container_path_is_off_by_default():
    assert _in_container(_ctx()) is False


def test_it_runs_in_a_container_without_an_uploaded_run_dir():
    fake = SimpleNamespace(VERIFYX_IN_CONTAINER=True)
    with patch.object(module, "settings", fake):
        assert _in_container(_ctx()) is True
        assert _in_container(_ctx(remote_dir=None)) is True


def test_it_stays_on_the_host_while_a_pod_runs():
    pod = RentedPod(pod_id="pod-1", container_name="container_pod-1", rented_ports=[65000])
    rented = RentedExecutorsResponse(
        executors={
            "executor-123": RentedExecutor(
                miner_hotkey="miner-hotkey",
                executor_ip_address="127.0.0.1",
                executor_ip_port="8001",
                pods=[pod],
            )
        }
    )
    ctx = _ctx(rented_data=rented)
    ctx = ctx.model_copy(update={"executor": ctx.executor.model_copy(update={"uuid": "executor-123"})})
    fake = SimpleNamespace(VERIFYX_IN_CONTAINER=True)
    with patch.object(module, "settings", fake):
        assert _in_container(ctx) is False
