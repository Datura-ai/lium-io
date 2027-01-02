"""DAH-3240 rental volume fast path: a failed loopback plugin enable never leaks host text into errors or logs."""

from __future__ import annotations

import asyncio
import os
import subprocess
import shlex
from unittest.mock import AsyncMock, Mock

import asyncssh
import pytest
from core.config import settings
from payload_models.payloads import ContainerCreateRequest, WorkloadKind
from services import docker_service as docker_service_module
from services import loopback_plugin_setup as loopback_plugin_setup_module
from services.image_flatten import FLATTEN_LOCK_PATH, FlattenLockTimedOut, FlattenMeasureFailed, flatten_wait_command
from services.loopback_plugin_setup import (
    LOOPBACK_PLUGIN_BUILDS,
    loopback_plugin_probe_marker_path,
    loopback_plugin_setup_command,
)
from services.docker_service import (
    DockerService,
    NoUsableLoopbackPluginError,
    SshSessionMayStillBeTakenError,
    VolumeHostProbe,
    _docker_root_dir_shell,
    _parse_docker_root_dir,
    _parse_volume_host_probe,
    _run_with_host_timeout,
    _volume_host_probe_command,
)
from test_deploy_optimizations import (
    _patch_happy,
    _payload as _deploy_payload,
    _run as _run_create_container,
    _ssh_client as _deploy_ssh_client,
)
from test_docker_service import (
    _SIZING_GB,
    _FakeRentalDockerFactory,
    ssh_client_answering_through_run,
)


def _bounded(command: str, seconds: int = 10) -> str:
    return f"timeout -k 5 {seconds} sh -c {shlex.quote(command)}"


async def _hang(command: str):
    await asyncio.Event().wait()


@pytest.fixture
def docker_service():
    return DockerService(
        ssh_service=Mock(),
        redis_service=Mock(mget=AsyncMock(side_effect=lambda keys: [None] * len(keys)), set=AsyncMock(), write_atomically=AsyncMock(), get_rented_machine=AsyncMock(return_value=None), rented_machines_synced=AsyncMock(return_value=True)),
        attestation_service=Mock(),
        rental_docker_client_factory=_FakeRentalDockerFactory(),
    )


# ---------------------------------------------------------------------------
# the probe command
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# the parser
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# the command and the parser together, through a real shell and a docker stub
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# probe_volume_host is never fatal
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _v3_is_the_current_plugin(monkeypatch):
    # this module describes the v3 generation; the flag-off tests switch it back to v2
    monkeypatch.setattr(settings, "LOOPBACK_PLUGIN_V3_ENABLED", True)


@pytest.mark.parametrize(
    "v3_enabled, named, other",
    [(True, "vloopback:v3", "vloopback:v2"), (False, "vloopback:v2", "vloopback:v3")],
)
def test_host_probe_command_reads_the_current_alias_at_call_time(
    monkeypatch, v3_enabled, named, other
):
    monkeypatch.setattr(settings, "LOOPBACK_PLUGIN_V3_ENABLED", v3_enabled)

    command = _volume_host_probe_command(with_df=False)

    assert named in command and other not in command


def test_host_probe_reads_the_docker_root_filesystem_and_its_free_disk_through_the_host_view():
    # DAH-7683: the executor shares the host's PIDs, so pid 1's root is the host's filesystem
    assert "stat -f -c '%T %a %S' \"/proc/1/root$root\"" in _volume_host_probe_command(with_df=False)

    stdout = "ROOT\t/var/lib/docker\nROOTFS\txfs 1000 4096\nVOLS\t0\nPLUGIN\ttrue\n"
    probe = _parse_volume_host_probe(stdout, with_df=False)
    assert (probe.docker_root_fs_type, probe.docker_root_free_bytes) == ("xfs", 4_096_000)
    # stat names a filesystem it does not know with a space in the name
    unknown = _parse_volume_host_probe(stdout.replace("xfs 1000", "UNKNOWN (0x2fc12fc1) 1000"), with_df=False)
    assert (unknown.docker_root_fs_type, unknown.docker_root_free_bytes) == ("UNKNOWN (0x2fc12fc1)", 4_096_000)
    # no answer from stat: unknown, never an error
    no_answer = _parse_volume_host_probe(stdout.replace("ROOTFS\txfs 1000 4096\n", "ROOTFS\t\n"), with_df=False)
    assert (no_answer.docker_root_fs_type, no_answer.docker_root_free_bytes) == ("", None)


@pytest.mark.asyncio
async def test_probe_volume_host_lets_a_session_that_may_stay_taken_stop_the_create(
    docker_service, monkeypatch
):
    monkeypatch.setattr(
        docker_service_module,
        "_run_with_host_timeout",
        AsyncMock(side_effect=SshSessionMayStillBeTakenError()),
    )

    with pytest.raises(SshSessionMayStillBeTakenError):
        await docker_service.probe_volume_host(Mock(), with_df=True, log_extra={})


# ---------------------------------------------------------------------------
# resolve_volume_sizing: same numbers, fewer commands
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# create_local_volume: skip the Docker Hub round trip when the plugin is enabled
# ---------------------------------------------------------------------------


async def _create_volume(docker_service, ssh_client, probe, *, limit=40):
    docker_service.stream_log = AsyncMock()
    docker_client = docker_service.rental_docker_client_factory.client
    await docker_service.create_local_volume(
        ssh_client=ssh_client,
        docker_client=docker_client,
        local_volume="volume_test",
        log_tag="tag",
        log_text="Creating docker volume volume_test",
        log_extra={},
        limit=limit,
        timeout=10,
        host_probe=probe,
    )
    return docker_client.created_volumes


_OVERSIZED_VOLUME_GB = docker_service_module._FRESH_SIZING_MAX_VOLUME_GB + 1


@pytest.mark.asyncio
async def test_create_local_volume_rejects_a_size_above_the_ext4_file_limit_before_any_host_command(docker_service):
    # Arrange: legacy and fallback sizing pass the requested size through unchanged
    ssh_client = Mock(run=AsyncMock())

    # Act
    with pytest.raises(ValueError, match=f"{_OVERSIZED_VOLUME_GB} GB exceeds the 16383 GB limit"):
        await _create_volume(docker_service, ssh_client, None, limit=_OVERSIZED_VOLUME_GB)

    # Assert: no root probe, plugin install or enable, volume call or success log
    ssh_client.run.assert_not_called()
    docker_service.stream_log.assert_not_called()
    assert docker_service.rental_docker_client_factory.client.created_volumes == []


@pytest.mark.asyncio
async def test_create_local_volume_at_the_ext4_file_limit_creates_the_volume(docker_service, monkeypatch):
    # Arrange
    monkeypatch.setattr(settings, "LOOPBACK_PLUGIN_V2_ENABLED", False)
    probe = VolumeHostProbe("/var/lib/docker", None, [], loopback_plugin_enabled=True)

    # Act
    created = await _create_volume(
        docker_service, _plugin_host(old_state="true"), probe, limit=_OVERSIZED_VOLUME_GB - 1
    )

    # Assert
    assert created[0]["driver_opts"]["size"] == f"{_OVERSIZED_VOLUME_GB - 1}g"


@pytest.mark.asyncio
async def test_v2_switch_uses_enabled_v1_even_when_the_probe_saw_enabled_v2(
    docker_service, monkeypatch
):
    # Arrange
    monkeypatch.setattr(settings, "LOOPBACK_PLUGIN_V2_ENABLED", False)
    ssh_client = _plugin_host(old_state="true")
    probe = VolumeHostProbe("/var/lib/docker", None, [], loopback_plugin_enabled=True)

    # Act
    created = await _create_volume(docker_service, ssh_client, probe)

    # Assert: the switch prevents v2 installation, verification, enable and volume creation.
    assert created[0]["driver"] == "vloopback"
    commands = [call.args[0] for call in ssh_client.run.await_args_list]
    assert commands and all("plugin inspect" in command for command in commands)
    assert not any("vloopback:v3" in command or "python3" in command for command in commands)


@pytest.mark.asyncio
async def test_v2_setup_transport_loss_stops_without_fallback_or_volume_creation(
    docker_service, monkeypatch
):
    # Arrange
    run = AsyncMock(side_effect=asyncssh.ConnectionLost("connection closed"))
    monkeypatch.setattr(docker_service_module, "_run_with_host_timeout", run)

    # Act
    with pytest.raises(asyncssh.ConnectionLost):
        await _create_volume(docker_service, Mock(), _disabled_plugin_probe())

    # Assert: a lost SSH transport cannot carry another command or a Docker SDK operation.
    assert run.await_count == 1
    assert docker_service.rental_docker_client_factory.client.created_volumes == []


def _disabled_plugin_probe() -> VolumeHostProbe:
    return VolumeHostProbe(
        docker_root_dir="/var/lib/docker",
        df_avail_bytes=None,
        vloopback_volume_names=[],
        loopback_plugin_enabled=False,
        loopback_plugin_installed=True,
    )


@pytest.mark.asyncio
async def test_create_local_volume_disabled_plugin_enable_error_logs_only_its_type(
    docker_service, monkeypatch
):
    secret_text = "ssh ubuntu@10.1.2.3: token=ghp_leakme at /home/provider/.ssh/id_rsa"
    ssh_client = Mock()
    ssh_client.run = AsyncMock(
        side_effect=[OSError(secret_text), TimeoutError(), TimeoutError(), TimeoutError()]
    )
    ssh_client = ssh_client_answering_through_run(ssh_client.run)
    warning = Mock()
    monkeypatch.setattr(docker_service_module.logger, "warning", warning)

    with pytest.raises(NoUsableLoopbackPluginError) as exc_info:
        await _create_volume(docker_service, ssh_client, _disabled_plugin_probe())

    assert "v3 setup error: OSError" in str(exc_info.value)
    assert secret_text not in str(exc_info.value)
    assert all(secret_text not in str(call) for call in warning.call_args_list)


# v2 beside the old plugin: a stalled command frees its SSH channel (MaxSessions=1) or stops the create;
# a v2 that cannot be used falls back to the old plugin only when it is enabled


def _channel_ssh(*, open_s: float, run_s: float, closes: bool = True) -> tuple[Mock, Mock]:
    async def wait():
        await asyncio.sleep(run_s)
        return "answer"

    async def wait_closed():
        if not closes:
            await asyncio.Event().wait()

    async def create_process(command: str):
        await asyncio.sleep(open_s)
        return channel

    channel = Mock(wait=wait, wait_closed=wait_closed)
    return Mock(create_process=create_process), channel


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "open_s, run_s, closes, outcome",
    [
        (0, 0, True, None),
        (0, 1, True, TimeoutError),  # the command outlives the deadline: its channel is closed
        (0, 1, False, SshSessionMayStillBeTakenError),  # ... and the close is not confirmed
        (
            0.075,
            0,
            True,
            TimeoutError,
        ),  # the open answers after the deadline, within the second wait
        (
            0.3,
            0,
            True,
            SshSessionMayStillBeTakenError,
        ),  # never in time: closed whenever it does answer
    ],
)
async def test_run_with_host_timeout_frees_the_channel_or_stops_the_create(
    monkeypatch, open_s, run_s, closes, outcome
):
    monkeypatch.setattr(docker_service_module, "_HOST_TIMEOUT_VALIDATOR_MARGIN_SECONDS", 0)
    ssh_client, channel = _channel_ssh(open_s=open_s, run_s=run_s, closes=closes)

    ran = asyncio.wait_for(_run_with_host_timeout(ssh_client, "cmd", 0.05), timeout=5)
    if outcome is None:
        assert await ran == "answer"
    else:
        with pytest.raises(outcome):
            await ran
    await asyncio.sleep(open_s)

    assert channel.close.called is (outcome is not None)


@pytest.mark.asyncio
@pytest.mark.parametrize("during_grace", [False, True])
async def test_cancel_pending_open_closes_late_channel(monkeypatch, during_grace):
    opening = asyncio.get_running_loop().create_future()
    client = Mock()
    client.create_process.return_value = opening
    channel = Mock()
    waiting = asyncio.Event()
    original_wait = asyncio.wait

    async def grace(*args, **kwargs):
        waiting.set()
        return await original_wait(*args, **kwargs)

    monkeypatch.setattr(asyncio, "wait", grace)
    task = asyncio.create_task(
        docker_service_module._run_closing_channel_on_timeout(client, "probe", 0.1 if during_grace else 5)
    )
    if during_grace:
        await asyncio.wait_for(waiting.wait(), 2)
    else:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not opening.done()
    opening.set_result(channel)
    await asyncio.sleep(0)
    channel.close.assert_called_once_with()
    client.create_process.assert_called_once_with("probe")


@pytest.mark.asyncio
async def test_cancel_while_the_command_runs_closes_its_channel():
    channel = Mock()
    running = asyncio.Event()

    async def wait():
        running.set()
        await asyncio.Event().wait()

    channel.wait = wait
    client = Mock()
    client.create_process = AsyncMock(return_value=channel)
    task = asyncio.create_task(docker_service_module._run_closing_channel_on_timeout(client, "probe", 5))
    await asyncio.wait_for(running.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    channel.close.assert_called_once_with()


def _plugin_host(
    *,
    v2_state: str = "absent",
    previous_state: str = "absent",
    old_state: str = "true",
    install: str = "fails",
    docker_root: str = "/var/lib/docker",
    enable_succeeds: bool = False,
    previous_install: str = "fails",
) -> Mock:
    # the host's docker through ssh: a v2 install or enable that fails (or never answers), and the plugin states
    async def answer(command: str):
        nonlocal v2_state
        command = shlex.split(command)[-1] if command.startswith("timeout -k 5 ") else command
        if command.startswith("python3 ") and "vloopback:v2" in command and settings.LOOPBACK_PLUGIN_V3_ENABLED:
            # the previous plugin's setup, run when v3 cannot be used on a node without an enabled v2
            if previous_install == "succeeds":
                return Mock(stdout="verified plugin ready\n", stderr="", exit_status=0)
            return Mock(stdout="", stderr="installation did not produce a plugin", exit_status=1)
        if command.startswith("python3 "):
            if v2_state == "true" or (v2_state == "false" and enable_succeeds):
                return Mock(stdout="verified plugin ready\n", stderr="", exit_status=0)
            if install == "hangs":
                await asyncio.Event().wait()
            return Mock(stdout="", stderr="installation did not produce a plugin", exit_status=1)
        if command == "uname -m":
            return Mock(stdout="x86_64\n", stderr="", exit_status=0)
        if "docker info" in command:
            return Mock(stdout=f"{docker_root}\n", stderr="", exit_status=0)
        if "plugin inspect" in command:
            state = (
                v2_state
                if "vloopback:v3" in command
                else previous_state
                if "vloopback:v2" in command
                else old_state
            )
            if state == "unreadable":
                raise TimeoutError
            return Mock(stdout=f"{state}\n", stderr="", exit_status=0)
        if install == "hangs":
            await asyncio.Event().wait()
        return Mock(
            stdout="", stderr="Error response from daemon: registry unreachable", exit_status=1
        )

    return ssh_client_answering_through_run(AsyncMock(side_effect=answer))


@pytest.mark.asyncio
async def test_run_with_host_timeout_waits_the_margin_past_the_host_timeout(monkeypatch):
    monkeypatch.setattr(docker_service_module, "_HOST_TIMEOUT_VALIDATOR_MARGIN_SECONDS", 0.2)
    ssh_client, channel = _channel_ssh(open_s=0, run_s=0.1)

    assert await _run_with_host_timeout(ssh_client, "cmd", 0.05) == "answer"
    assert not channel.close.called


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "probe, install, v2_state, reason",
    [
        (None, "fails", "absent", "v3 setup exit 1:"),
        (None, "hangs", "absent", "v3 setup timed out"),
        (_disabled_plugin_probe(), "fails", "false", "v3 setup exit 1:"),
        (None, "fails", "false", "v3 setup exit 1:"),
        (None, "fails", "unreadable", "v3 setup exit 1:"),
    ],
)
async def test_create_local_volume_falls_back_to_the_enabled_old_plugin_when_v2_cannot_be_used(
    docker_service, monkeypatch, probe, install, v2_state, reason
):
    warning = Mock()
    monkeypatch.setattr(docker_service_module.logger, "warning", warning)
    monkeypatch.setattr(docker_service_module, "_LOOPBACK_PLUGIN_INSTALL_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(docker_service_module, "_LOOPBACK_PLUGIN_PROBED_SETUP_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(docker_service_module, "_HOST_TIMEOUT_VALIDATOR_MARGIN_SECONDS", 0.05)
    ssh_client = _plugin_host(v2_state=v2_state, install=install)

    created = await asyncio.wait_for(_create_volume(docker_service, ssh_client, probe), timeout=5)

    assert [volume["driver"] for volume in created] == ["vloopback"]
    commands = [call.args[0] for call in ssh_client.run.await_args_list]
    assert all(
        command.startswith("timeout -k 5 ") for command in commands if "docker info" not in command
    )
    (logged,), _ = warning.call_args
    assert str(logged).startswith(
        "Loopback plugin unusable; creating this volume on an older plugin"
    )
    assert logged.extra["reason"].startswith(reason)


@pytest.mark.asyncio
@pytest.mark.parametrize("old_state", ["absent", "true"])
async def test_create_local_volume_falls_back_to_the_enabled_previous_plugin_before_the_legacy_one(
    docker_service, monkeypatch, old_state
):
    monkeypatch.setattr(docker_service_module.logger, "warning", Mock())
    monkeypatch.setattr(docker_service_module, "_LOOPBACK_PLUGIN_INSTALL_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(docker_service_module, "_LOOPBACK_PLUGIN_PROBED_SETUP_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(docker_service_module, "_HOST_TIMEOUT_VALIDATOR_MARGIN_SECONDS", 0.05)
    ssh_client = _plugin_host(v2_state="absent", previous_state="true", old_state=old_state)

    created = await asyncio.wait_for(_create_volume(docker_service, ssh_client, None), timeout=5)

    assert [volume["driver"] for volume in created] == ["vloopback:v2"]
    commands = [call.args[0] for call in ssh_client.run.await_args_list]
    legacy_state_command = docker_service_module._loopback_plugin_state_command("vloopback")
    assert not any(legacy_state_command in command for command in commands)
    assert not any("plugin enable" in command for command in commands)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "old_state, outcome",
    [("true", "vloopback"), ("absent", NoUsableLoopbackPluginError)],
    ids=["legacy-enabled", "only-v2-enabled"],
)
async def test_v2_switch_off_never_creates_on_the_previous_plugin(
    docker_service, monkeypatch, old_state, outcome
):
    # the switch off makes RentalVerificationCheck name the legacy plugin to the backend's health
    # check, so a volume on v2 would be one the check never probes
    monkeypatch.setattr(settings, "LOOPBACK_PLUGIN_V2_ENABLED", False)
    monkeypatch.setattr(docker_service_module.logger, "warning", Mock())
    ssh_client = _plugin_host(previous_state="true", old_state=old_state)

    if outcome is NoUsableLoopbackPluginError:
        with pytest.raises(NoUsableLoopbackPluginError) as exc_info:
            await _create_volume(docker_service, ssh_client, None)
        assert "vloopback:v2" not in str(exc_info.value)
        created = []
    else:
        created = await _create_volume(docker_service, ssh_client, None)

    assert [volume["driver"] for volume in created] == ([outcome] if created else [])
    commands = [call.args[0] for call in ssh_client.run.await_args_list]
    assert not any("vloopback:v2" in command for command in commands)


@pytest.mark.asyncio
async def test_v3_switch_off_creates_on_v2_exactly_as_before(docker_service, monkeypatch):
    monkeypatch.setattr(settings, "LOOPBACK_PLUGIN_V3_ENABLED", False)
    ssh_client = _plugin_host(v2_state="true")

    created = await _create_volume(docker_service, ssh_client, None)

    assert [volume["driver"] for volume in created] == ["vloopback:v2"]
    commands = [call.args[0] for call in ssh_client.run.await_args_list]
    assert commands[-1] == _bounded(
        loopback_plugin_setup_command("/var/lib/docker", "vloopback:v2", 60), 60
    )
    assert "1.0.0-lium1" in commands[-1]
    assert not any("vloopback:v3" in command or "lium3" in command for command in commands)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "old_state, outcome", [("true", "vloopback"), ("absent", NoUsableLoopbackPluginError)]
)
async def test_v3_switch_off_falls_back_from_v2_straight_to_the_legacy_plugin(
    docker_service, monkeypatch, old_state, outcome
):
    # with v3 off, v2 is the current plugin: when it cannot be used only the legacy one is left
    monkeypatch.setattr(settings, "LOOPBACK_PLUGIN_V3_ENABLED", False)
    monkeypatch.setattr(docker_service_module.logger, "warning", Mock())
    ssh_client = _plugin_host(v2_state="absent", previous_state="absent", old_state=old_state)

    if outcome is NoUsableLoopbackPluginError:
        with pytest.raises(NoUsableLoopbackPluginError) as exc_info:
            await _create_volume(docker_service, ssh_client, None)
        assert str(exc_info.value).endswith("; old plugin vloopback state absent)")
        created = []
    else:
        created = await _create_volume(docker_service, ssh_client, None)

    assert [volume["driver"] for volume in created] == ([outcome] if created else [])
    commands = [call.args[0] for call in ssh_client.run.await_args_list]
    assert not any("vloopback:v3" in command for command in commands)


@pytest.mark.asyncio
@pytest.mark.parametrize("old_state", ["absent", "false"])
async def test_create_local_volume_fails_naming_both_setups_and_never_sets_up_the_legacy_plugin(
    docker_service, old_state
):
    ssh_client = _plugin_host(old_state=old_state)

    with pytest.raises(NoUsableLoopbackPluginError) as exc_info:
        await _create_volume(docker_service, ssh_client, None)

    message = str(exc_info.value)
    # the message names the generation that failed, not v2 (review, 27.10)
    assert message.startswith("no usable vloopback plugin on host (v3: v3 setup exit 1:")
    assert message.endswith(
        "; old plugin vloopback:v2 state absent (v2 setup exit 1: installation did not produce a plugin), "
        f"plugin vloopback state {old_state})"
    )
    setup_commands = [call.args[0] for call in ssh_client.run.await_args_list if "python3 " in call.args[0]]
    assert ["vloopback:v3" in command for command in setup_commands] == [True, False]
    assert all("vloopback:v3" in command or "vloopback:v2" in command for command in setup_commands)
    assert docker_service.rental_docker_client_factory.client.created_volumes == []


@pytest.mark.asyncio
@pytest.mark.parametrize("previous_state", ["absent", "false"])
async def test_create_local_volume_sets_up_v2_when_v3_cannot_be_used_on_a_node_without_an_enabled_v2(
    docker_service, monkeypatch, previous_state
):
    # Arrange: a node that joined with v3 on never had v2 installed; the host refuses v3's probe
    # (review, 30.10: such a node lost every size-limited rent, the fallback only read states)
    warning = Mock()
    monkeypatch.setattr(docker_service_module.logger, "warning", warning)
    ssh_client = _plugin_host(previous_state=previous_state, old_state="absent", previous_install="succeeds")

    # Act
    created = await _create_volume(docker_service, ssh_client, None)

    # Assert: v2 is set up as the flag off would, under the plain install budget, before the legacy plugin is read
    assert [volume["driver"] for volume in created] == ["vloopback:v2"]
    commands = [call.args[0] for call in ssh_client.run.await_args_list]
    assert commands[-1] == _bounded(loopback_plugin_setup_command("/var/lib/docker", "vloopback:v2", 60), 60)
    legacy_state_command = docker_service_module._loopback_plugin_state_command("vloopback")
    assert not any(legacy_state_command in command for command in commands)
    (logged,), _ = warning.call_args
    assert logged.extra["loopback_plugin"] == "vloopback:v2"
    assert logged.extra["reason"].startswith("v3 setup exit 1:")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "v2_state, old_state, driver",
    [("true", "absent", "vloopback:v3"), ("absent", "true", "vloopback")],
)
async def test_create_local_volume_without_a_docker_data_root_never_installs_v2(
    docker_service, v2_state, old_state, driver
):
    ssh_client = _plugin_host(v2_state=v2_state, old_state=old_state, docker_root="")

    created = await _create_volume(docker_service, ssh_client, None)

    assert [volume["driver"] for volume in created] == [driver]
    assert not any("plugin install" in call.args[0] for call in ssh_client.run.await_args_list)


@pytest.mark.asyncio
async def test_the_fallback_without_a_data_root_names_why_docker_info_gave_none(docker_service, monkeypatch):
    warning = Mock()
    monkeypatch.setattr(docker_service_module.logger, "warning", warning)
    ssh_client = _plugin_host(v2_state="absent", old_state="true", docker_root="ROOTERR\t1 context deadline exceeded")

    created = await _create_volume(docker_service, ssh_client, None)

    assert [volume["driver"] for volume in created] == ["vloopback"]
    (logged,), _ = warning.call_args
    assert logged.extra["reason"] == "Docker data root unknown (docker info exit 1: context deadline exceeded)"


@pytest.mark.asyncio
@pytest.mark.parametrize("v2_state", ["true", "false"])
@pytest.mark.parametrize("old_state", ["absent", "false", "true"])
async def test_create_local_volume_without_probe_keeps_v2_when_its_install_says_already_exists(
    docker_service, v2_state, old_state
):
    # Arrange: a failed probe leaves the per-command path with an installed v2.
    ssh_client = _plugin_host(v2_state=v2_state, old_state=old_state, enable_succeeds=True)
    # Act
    created = await _create_volume(docker_service, ssh_client, None)
    # Assert: recover disabled v2 before considering any legacy plugin, whatever its state.
    assert [volume["driver"] for volume in created] == ["vloopback:v3"]
    commands = [call.args[0] for call in ssh_client.run.await_args_list]
    assert commands[-1] == _bounded(
        loopback_plugin_setup_command("/var/lib/docker", "vloopback:v3", 150), 150
    )
    assert all("vloopback:v3" in command for command in commands if "plugin" in command)


@pytest.mark.asyncio
@pytest.mark.parametrize("probe", [None, _disabled_plugin_probe()])
async def test_create_local_volume_sends_no_fallback_command_when_a_channel_may_still_hold_the_session(
    docker_service, monkeypatch, probe
):
    run_with_host_timeout = AsyncMock(side_effect=SshSessionMayStillBeTakenError())
    monkeypatch.setattr(docker_service_module, "_run_with_host_timeout", run_with_host_timeout)

    with pytest.raises(SshSessionMayStillBeTakenError):
        await _create_volume(docker_service, _plugin_host(), probe)

    assert run_with_host_timeout.await_count == 1


# ---------------------------------------------------------------------------
# create_container: the flag decides whether the probe runs at all
# ---------------------------------------------------------------------------


@pytest.fixture
def svc():
    return DockerService(ssh_service=Mock(), redis_service=Mock(mget=AsyncMock(side_effect=lambda keys: [None] * len(keys)), set=AsyncMock(), write_atomically=AsyncMock(), get_rented_machine=AsyncMock(return_value=None), rented_machines_synced=AsyncMock(return_value=True)), attestation_service=Mock())


def _create_payload() -> ContainerCreateRequest:
    return _deploy_payload(disk_share=0.5, storage_limit_gb=1, volume_limit_gb=2)


@pytest.mark.asyncio
async def test_create_container_probes_once_and_passes_it_on(svc, monkeypatch):
    ssh_client = _deploy_ssh_client()
    _patch_happy(svc, monkeypatch, ssh_client)
    probe = VolumeHostProbe(
        docker_root_dir="/var/lib/docker",
        df_avail_bytes=900 * _SIZING_GB,
        vloopback_volume_names=[],
        loopback_plugin_enabled=True,
    )
    monkeypatch.setattr(svc, "probe_volume_host", AsyncMock(return_value=probe))

    await _run_create_container(svc, _create_payload())

    svc.probe_volume_host.assert_awaited_once()
    assert svc.probe_volume_host.await_args.kwargs["with_df"] is False  # a split pod is sized after the flatten wait
    assert svc.resolve_volume_sizing.await_args.kwargs["host_probe"] is probe
    assert svc.create_local_volume.await_args.kwargs["host_probe"] is probe


@pytest.mark.asyncio
async def test_a_split_pod_is_sized_only_once_a_siblings_volume_exists(svc, monkeypatch):
    _patch_happy(svc, monkeypatch, _deploy_ssh_client())
    monkeypatch.setattr(svc, "probe_volume_host", AsyncMock(return_value=None))
    monkeypatch.setattr(svc, "reclaim_dphn_cache_for_rental", AsyncMock(return_value=False))
    first = _create_payload()
    sibling = first.model_copy(update={"pod_id": "0b7a1b5e-6f0e-4b43-9d1c-0f6f3f1f9a11"})
    creating, created = asyncio.Event(), asyncio.Event()

    async def create_volume(*, local_volume, **_):
        if local_volume == f"volume_{first.pod_id}":
            creating.set()
            await created.wait()

    svc.create_local_volume.side_effect = create_volume
    # the first pod may hold its turn through an image copy, longer than the node lock's budget
    monkeypatch.setattr(docker_service_module, "EXECUTOR_CREATE_LOCK_BLOCKING_TIMEOUT", 0.1)
    first_create = asyncio.create_task(_run_create_container(svc, first))
    await asyncio.wait_for(creating.wait(), 10)
    sibling_create = asyncio.create_task(_run_create_container(svc, sibling))
    await asyncio.sleep(0.5)
    # Reclaim can clamp the order before resolve_volume_sizing sees it.
    assert svc.reclaim_dphn_cache_for_rental.await_count == 1
    assert svc.resolve_volume_sizing.await_count == 1

    created.set()
    await asyncio.wait_for(asyncio.gather(first_create, sibling_create), 10)
    assert svc.reclaim_dphn_cache_for_rental.await_count == 2
    assert svc.resolve_volume_sizing.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("workload_kind", [WorkloadKind.CUSTOMER_RENTAL, WorkloadKind.FILLER])
async def test_a_queued_start_renews_its_ports_until_docker_binds_them(svc, monkeypatch, workload_kind):
    _patch_happy(svc, monkeypatch, _deploy_ssh_client())
    monkeypatch.delattr(svc, "generate_portMappings")
    svc.redis_service.probe_held_ports = AsyncMock(return_value=set())
    svc.redis_service.pending_pod_port_claims = AsyncMock(return_value=[])
    payload = _create_payload()
    payload.workload_kind = workload_kind
    renewed = asyncio.Event()
    svc.redis_service.record_pending_pod_ports = AsyncMock(side_effect=lambda *a, **kw: kw["renew"] and renewed.set())
    monkeypatch.setattr(docker_service_module, "POD_PORTS_PENDING_TTL_SECONDS", 0.03)
    lock = docker_service_module.inflight_creates.volume_sizing_locks.setdefault(
        docker_service_module.executor_key(payload), asyncio.Lock()
    )
    async with lock:
        create = asyncio.create_task(_run_create_container(svc, payload))
        await asyncio.wait_for(renewed.wait(), 5)
        claim, renewal = svc.redis_service.record_pending_pod_ports.await_args_list[:2]
        assert claim.args == renewal.args == (payload.executor_id, [20001], 0.03)
        assert claim.kwargs["pod_id"] == payload.pod_id
        assert claim.kwargs["renew"] is False
        assert renewal.kwargs == {**claim.kwargs, "renew": True}
        svc._run_rental_docker_create_with_port_retry.assert_not_awaited()

    assert type(await asyncio.wait_for(create, 5)).__name__ == "ContainerCreated"
    svc.redis_service.record_pending_pod_ports.reset_mock()
    await asyncio.sleep(0.03)
    svc.redis_service.record_pending_pod_ports.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_stalled_disk_read_during_cache_reclaim_releases_the_sizing_lock(svc, monkeypatch):
    _patch_happy(svc, monkeypatch, _deploy_ssh_client())
    payload = _create_payload()
    lock = docker_service_module.inflight_creates.volume_sizing_locks.setdefault(
        docker_service_module.executor_key(payload), asyncio.Lock()
    )

    async def docker_info(ssh_client):
        await asyncio.Event().wait()

    monkeypatch.setattr(docker_service_module, "CACHE_RECLAIM_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(svc, "_find_cache_volumes_to_sweep", AsyncMock(return_value=["dphn_cache_weights"]))
    monkeypatch.setattr(svc, "get_docker_root_dir", AsyncMock(side_effect=docker_info))
    result = await asyncio.wait_for(_run_create_container(svc, payload), 5)

    svc.get_docker_root_dir.assert_awaited_once()
    assert result.failure_step == "volume_sizing"
    assert not lock.locked()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stall_at, step, overrides",
    [
        ("info", None, {}),  # failed probe and disk measure, but the driver is already enabled
        ("info", None, dict(disk_share=None)),  # legacy sizing skips the disk measure
        ("volume ls", "volume_sizing", {}),
        ("volume inspect", "volume_sizing", {}),
        ("image inspect", "encrypted_volume_image_inspect", dict(is_sysbox=True, enable_volume_encryption=True)),
        # the full-node flatten budget read, still reported under the step before it
        ("image inspect", "volume_host_probe", dict(is_sysbox=True, disk_share=1.0)),
    ],
)
async def test_a_stalled_docker_read_releases_the_sizing_lock(svc, monkeypatch, stall_at, step, overrides):
    ssh_client = _deploy_ssh_client()
    _patch_happy(svc, monkeypatch, ssh_client)
    monkeypatch.delattr(svc, "resolve_volume_sizing")
    monkeypatch.setattr(svc, "reclaim_dphn_cache_for_rental", AsyncMock(return_value=False))
    monkeypatch.setattr(svc, "probe_volume_host", AsyncMock(return_value=_disabled_plugin_probe()))
    monkeypatch.setattr(docker_service_module, "wait_for_node_flatten", AsyncMock(return_value=90 * _SIZING_GB))
    monkeypatch.setattr(docker_service_module, "VOLUME_SIZING_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(svc, "probe_prerun_host", AsyncMock(return_value=None))
    payload = _create_payload().model_copy(update=overrides)
    lock = docker_service_module.inflight_creates.volume_sizing_locks.setdefault(
        docker_service_module.executor_key(payload), asyncio.Lock()
    )
    run = ssh_client.run
    stalled = AsyncMock(side_effect=_hang)
    if stall_at == "info":
        svc.probe_volume_host.return_value = None
        docker_service_module.wait_for_node_flatten.side_effect = FlattenMeasureFailed("measure failed")
        monkeypatch.delattr(svc, "create_local_volume")
        svc.rental_docker_client_factory.client.create_volume = AsyncMock()
        monkeypatch.setattr(docker_service_module, "_VOLUME_HOST_PROBE_TIMEOUT_SECONDS", 0.05)
        monkeypatch.setattr(docker_service_module, "_HOST_TIMEOUT_VALIDATOR_MARGIN_SECONDS", 0)

    async def read(command, *args, **kwargs):
        if command.startswith(f"/usr/bin/docker {stall_at} ") or (stall_at == "info" and "DOCKERROOT=" in command):
            assert lock.locked()
            return await stalled(command)
        if "docker plugin inspect" in command:
            return Mock(stdout="true\n")
        if command.startswith("/usr/bin/docker volume ls "):
            return Mock(exit_status=0, stdout="volume_sibling vloopback:latest\n")
        return await run(command, *args, **kwargs)

    ssh_client.run = read
    result = await asyncio.wait_for(_run_create_container(svc, payload), 5)

    stalled.assert_awaited_once()
    if step is None:
        assert type(result).__name__ == "ContainerCreated"
        assert svc.rental_docker_client_factory.client.create_volume.await_args.kwargs["driver"] == "vloopback:v3"
    else:
        assert result.failure_step == step
        svc.create_local_volume.assert_not_awaited()
    assert not lock.locked()


@pytest.mark.asyncio
async def test_sizing_wait_expiry_during_a_siblings_cache_reclaim_is_not_a_host_failure(svc, monkeypatch):
    _patch_happy(svc, monkeypatch, _deploy_ssh_client())
    monkeypatch.setattr(svc, "probe_volume_host", AsyncMock(return_value=None))
    first = _create_payload()
    queued = _create_payload().model_copy(update={"executor_id": first.executor_id})
    reclaiming, reclaimed = asyncio.Event(), asyncio.Event()

    async def reclaim(**_):
        reclaiming.set()
        await reclaimed.wait()
        return True

    monkeypatch.setattr(svc, "reclaim_dphn_cache_for_rental", reclaim)
    holder = asyncio.create_task(_run_create_container(svc, first))
    try:
        await asyncio.wait_for(reclaiming.wait(), 10)
        # An earlier image copy used up the extra wait. The reclaim can still succeed.
        monkeypatch.setattr(docker_service_module, "FLATTEN_WAIT_TIMEOUT_SECONDS", 0)
        monkeypatch.setattr(docker_service_module, "EXECUTOR_CREATE_LOCK_BLOCKING_TIMEOUT", 0.01)
        result = await asyncio.wait_for(_run_create_container(svc, queued), 10)
        assert result.failure_step == "volume_sizing_wait"
        svc.resolve_volume_sizing.assert_not_awaited()
        svc.redis_service.set.assert_not_awaited()
    finally:
        reclaimed.set()
        created = await asyncio.wait_for(holder, 10)
    assert type(created).__name__ == "ContainerCreated"


@pytest.mark.asyncio
async def test_create_container_sizes_on_the_disk_measured_under_the_flatten_lock(svc, monkeypatch):
    # review: the early probe measured 120 GiB while a deleted rental's 30 GiB copy was still being written;
    # the sizing takes the 90 GiB read under the flatten lock, not the early probe's figure
    ssh_client = _deploy_ssh_client()
    _patch_happy(svc, monkeypatch, ssh_client)
    early = VolumeHostProbe("/var/lib/docker", 120 * _SIZING_GB, [], True)
    monkeypatch.setattr(svc, "probe_volume_host", AsyncMock(return_value=early))
    wait = AsyncMock(return_value=90 * _SIZING_GB)
    monkeypatch.setattr(docker_service_module, "wait_for_node_flatten", wait)

    await _run_create_container(svc, _create_payload())

    wait.assert_awaited_once()
    assert svc.resolve_volume_sizing.await_args.kwargs["host_probe"] is early
    assert svc.resolve_volume_sizing.await_args.kwargs["locked_df_avail_bytes"] == 90 * _SIZING_GB


@pytest.mark.asyncio
async def test_a_failed_measure_under_the_flatten_lock_takes_the_sizing_fallback(svc, monkeypatch):
    # review: a transient failure of the locked measure must not abort the create
    ssh_client = _deploy_ssh_client()
    _patch_happy(svc, monkeypatch, ssh_client)
    monkeypatch.setattr(svc, "probe_volume_host", AsyncMock(return_value=None))
    error = FlattenMeasureFailed("measure failed")
    monkeypatch.setattr(docker_service_module, "wait_for_node_flatten", AsyncMock(side_effect=error))

    await _run_create_container(svc, _create_payload())

    assert svc.resolve_volume_sizing.await_args.kwargs["locked_df_error"] is error
    assert svc.resolve_volume_sizing.await_args.kwargs["locked_df_avail_bytes"] is None


@pytest.mark.asyncio
async def test_a_flatten_lock_or_mark_failure_stops_the_create_before_any_sizing(svc, monkeypatch):
    # review: without the lock or the mark, no sizing is safe (a copy may hold disk it would grant)
    ssh_client = _deploy_ssh_client()
    _patch_happy(svc, monkeypatch, ssh_client)
    monkeypatch.setattr(svc, "probe_volume_host", AsyncMock(return_value=None))
    error = RuntimeError("waiting for any image copy on this node failed (exit 1)")
    monkeypatch.setattr(docker_service_module, "wait_for_node_flatten", AsyncMock(side_effect=error))

    result = await _run_create_container(svc, _create_payload())

    assert type(result).__name__ != "ContainerCreated"
    svc.resolve_volume_sizing.assert_not_awaited()
    svc.create_local_volume.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_flock_exiting_the_measure_code_stops_the_create_before_any_sizing(svc, monkeypatch, tmp_path):
    # review: the host flock's own status 90 must not read as a failed measure under a held lock (fallback sizing
    # without the lock or the sizing mark); the real wait command runs against a flock that exits 90
    (tmp_path / "flock").write_text("#!/bin/sh\nexit 90\n")
    (tmp_path / "flock").chmod(0o755)
    wait = flatten_wait_command().replace(FLATTEN_LOCK_PATH, str(tmp_path / "lock"))
    done = subprocess.run(["sh", "-c", wait], env={"PATH": f"{tmp_path}:{os.environ['PATH']}"}, capture_output=True)
    ssh = Mock(run=AsyncMock(return_value=Mock(exit_status=done.returncode, stdout="", stderr=done.stderr.decode())))
    real_wait = docker_service_module.wait_for_node_flatten

    async def wait_on_the_host(_ssh_client):
        return await real_wait(ssh)

    ssh_client = _deploy_ssh_client()
    _patch_happy(svc, monkeypatch, ssh_client)
    monkeypatch.setattr(svc, "probe_volume_host", AsyncMock(return_value=None))
    monkeypatch.setattr(docker_service_module, "wait_for_node_flatten", wait_on_the_host)

    result = await _run_create_container(svc, _create_payload())

    assert type(result).__name__ != "ContainerCreated"
    svc.resolve_volume_sizing.assert_not_awaited()
    svc.create_local_volume.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "step_detail"),
    [
        (FlattenLockTimedOut("held"), docker_service_module.FLATTEN_LOCK_TIMEOUT_STEP_DETAIL),
        # prod 23 Nov 2026: the wait command crashed in 13 s with no copy running
        (
            RuntimeError("waiting for any image copy on this node failed (exit 139)"),
            docker_service_module.FLATTEN_WAIT_FAILED_STEP_DETAIL,
        ),
        (asyncssh.ConnectionLost("Connection lost"), docker_service_module.FLATTEN_WAIT_FAILED_STEP_DETAIL),
    ],
)
async def test_a_failed_flatten_wait_tells_the_backend_whether_its_lock_timed_out(svc, monkeypatch, error, step_detail):
    # the backend tells the renter to wait only when a copy held the lock past the wait
    ssh_client = _deploy_ssh_client()
    _patch_happy(svc, monkeypatch, ssh_client)
    monkeypatch.setattr(svc, "probe_volume_host", AsyncMock(return_value=None))
    monkeypatch.setattr(docker_service_module, "wait_for_node_flatten", AsyncMock(side_effect=error))

    result = await _run_create_container(svc, _create_payload())

    assert (result.failure_step, result.step_detail) == ("flatten_wait", step_detail)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [
        dict(disk_share=None, storage_limit_gb=1, volume_limit_gb=2),  # legacy passthrough
        dict(storage_limit_gb=None, volume_limit_gb=2),  # storage_opt_unsupported passthrough
    ],
)
async def test_create_container_passthrough_sizing_with_a_limit_probes_without_df(
    svc, monkeypatch, overrides
):
    # Sizing is a passthrough (no df to measure) but the volume has a size, so the create still
    # needs the root dir and the plugin state: probe, without the helper container.
    ssh_client = _deploy_ssh_client()
    _patch_happy(svc, monkeypatch, ssh_client)
    monkeypatch.setattr(svc, "probe_volume_host", AsyncMock(return_value=None))

    await _run_create_container(svc, _deploy_payload(**overrides))

    assert svc.probe_volume_host.await_args.kwargs["with_df"] is False
    assert svc.create_local_volume.await_args.kwargs["host_probe"] is None


@pytest.mark.asyncio
async def test_create_container_unlimited_volume_on_passthrough_never_probes(svc, monkeypatch):
    # No df to measure (passthrough) and no `-o size=` volume (no plugin, no root dir needed):
    # nothing would read the probe, so it is not run.
    ssh_client = _deploy_ssh_client()
    _patch_happy(svc, monkeypatch, ssh_client)
    monkeypatch.setattr(svc, "probe_volume_host", AsyncMock())

    await _run_create_container(svc, _deploy_payload(storage_limit_gb=None, volume_limit_gb=None))

    svc.probe_volume_host.assert_not_awaited()
    assert svc.create_local_volume.await_args.kwargs["host_probe"] is None


@pytest.mark.asyncio
async def test_create_container_probe_failure_takes_the_per_command_path(svc, monkeypatch):
    ssh_client = _deploy_ssh_client()
    _patch_happy(svc, monkeypatch, ssh_client)
    monkeypatch.setattr(svc, "probe_volume_host", AsyncMock(return_value=None))

    result = await _run_create_container(svc, _create_payload())

    assert result.__class__.__name__ == "ContainerCreated"
    assert svc.resolve_volume_sizing.await_args.kwargs["host_probe"] is None
    assert svc.create_local_volume.await_args.kwargs["host_probe"] is None


@pytest.mark.parametrize(
    "enabled, marker, expected",
    [
        ("true", "current", "true"),
        ("true", None, "unverified"),
        ("true", "old", "unverified"),
        ("true", "another-install", "unverified"),
        ("true", "another-data-dir", "unverified"),
        ("false", None, "false"),
    ],
    ids=[
        "probed",
        "enabled-unprobed",
        "enabled-probed-as-old-build",
        "enabled-probed-as-another-install",
        "enabled-probed-in-another-data-dir",
        "disabled",
    ],
)
def test_plugin_state_reads_unverified_for_an_enabled_v3_without_its_probe_marker(
    tmp_path, enabled, marker, expected
):
    # an enabled v3 is handed out by the fast path only once the setup script's probe volume mounted
    # on it: a probe cut short by the validator's deadline leaves the plugin enabled without the
    # marker, and the next create must probe again instead of renting on it (reread, 27.10). The
    # marker holds the digest, plugin ID and Env it was written for: the marker of another build, of a
    # plugin since removed and installed again, or set to another data directory, does not count
    # (review, 30.10)
    installation = "a" * 64 + ' ["DATA_DIR=/srv/var/lib/docker/vloopback-v3"]'
    docker = tmp_path / "docker"
    docker.write_text(f"#!/bin/sh\ncase \"$*\" in *.Id*) echo '{installation}' ;; *) echo {enabled} ;; esac\n")
    docker.chmod(0o700)
    marker_path = tmp_path / "probe-ok"
    digest = LOOPBACK_PLUGIN_BUILDS["vloopback:v3"].digest
    if marker == "current":
        marker_path.write_text(f"{digest} {installation}")
    elif marker == "another-install":
        marker_path.write_text(f"{digest} {installation.replace('a', 'b')}")
    elif marker == "another-data-dir":
        marker_path.write_text(f"{digest} {installation.replace('vloopback-v3', 'moved')}")
    elif marker == "old":
        marker_path.write_text("sha256:" + "0" * 64)
    command = (
        docker_service_module._loopback_plugin_state_command("vloopback:v3")
        .replace("/usr/bin/docker", str(docker))
        .replace(loopback_plugin_probe_marker_path("vloopback:v3"), str(marker_path))
    )

    state = subprocess.run(["sh", "-c", command], capture_output=True, text=True, timeout=5)

    assert state.stdout.strip() == expected
    assert "probe-ok" not in docker_service_module._loopback_plugin_state_command("vloopback:v2")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "v3_enabled, alias, budget",
    [(True, "vloopback:v3", "150"), (False, "vloopback:v2", "60")],
)
async def test_plugin_setup_runs_under_the_probed_budget_only_for_the_generation_that_probes(
    docker_service, monkeypatch, v3_enabled, alias, budget
):
    # the direct-I/O setup also mounts a probe volume, so it gets more host time than a plain install
    monkeypatch.setattr(settings, "LOOPBACK_PLUGIN_V3_ENABLED", v3_enabled)
    ssh_client = _plugin_host(v2_state="true", previous_state="true")

    created = await asyncio.wait_for(_create_volume(docker_service, ssh_client, None), timeout=5)

    assert [volume["driver"] for volume in created] == [alias]
    setup_commands = [
        call.args[0] for call in ssh_client.run.await_args_list if "python3 " in call.args[0]
    ]
    assert len(setup_commands) == 1
    assert setup_commands[0].startswith(f"timeout -k 5 {budget} ")
    # the script measures its probe against the same deadline
    assert shlex.split(shlex.split(setup_commands[0])[-1])[9] == budget


@pytest.mark.asyncio
async def test_create_container_with_an_oversized_new_volume_fails_without_launching(svc, monkeypatch):
    # Arrange: the real create_local_volume behind the stubbed deploy flow
    ssh_client = _deploy_ssh_client()
    _patch_happy(svc, monkeypatch, ssh_client)
    monkeypatch.setattr(
        svc, "resolve_volume_sizing", AsyncMock(return_value=Mock(volume_limit_gb=_OVERSIZED_VOLUME_GB, storage_limit_gb=1))
    )
    monkeypatch.setattr(svc, "create_local_volume", DockerService.create_local_volume.__get__(svc))

    # Act
    result = await _run_create_container(svc, _deploy_payload(volume_limit_gb=_OVERSIZED_VOLUME_GB))

    # Assert: the failure reaches the backend and no container starts
    assert result.__class__.__name__ == "FailedContainerRequest"
    assert f"{_OVERSIZED_VOLUME_GB} GB exceeds the 16383 GB limit" in result.detail
    svc._run_rental_docker_create_with_port_retry.assert_not_called()


def test_the_v3_plugin_has_a_pinned_arm64_build():
    build = loopback_plugin_setup_module.loopback_plugin_build("vloopback:v3", "aarch64")

    assert build is not None and build.tag.endswith("-arm64") and build.digest.startswith("sha256:")


def _on_aarch64(ssh_client: Mock) -> Mock:
    # the same host, answering `uname -m` as a GB10 / Grace executor does
    inner = ssh_client.run

    async def run(command: str):
        if command.endswith(" uname -m") or command.endswith("'uname -m'"):
            return Mock(stdout="aarch64\n", stderr="", exit_status=0)
        return await inner(command)

    return ssh_client_answering_through_run(AsyncMock(side_effect=run))


@pytest.mark.asyncio
async def test_aarch64_host_never_installs_the_x86_plugin_while_no_arm64_build_is_pinned(docker_service, monkeypatch):
    monkeypatch.setattr(loopback_plugin_setup_module, "LOOPBACK_PLUGIN_ARM64_BUILDS", {
        "vloopback:v3": loopback_plugin_setup_module.LoopbackPluginBuild("daturaai/docker-volume-loopback:1.0.0-lium11-arm64", "", "v3"),
    })
    ssh_client = _on_aarch64(_plugin_host(old_state="true"))

    created = await _create_volume(docker_service, ssh_client, None)

    assert [volume["driver"] for volume in created] == ["vloopback"]
    commands = [call.args[0] for call in ssh_client.run.await_args_list]
    assert not any("python3 " in command for command in commands)


@pytest.mark.asyncio
async def test_aarch64_host_installs_the_pinned_arm64_build(docker_service, monkeypatch):
    arm64_digest = "sha256:" + "a" * 64
    monkeypatch.setattr(loopback_plugin_setup_module, "LOOPBACK_PLUGIN_ARM64_BUILDS", {
        "vloopback:v3": loopback_plugin_setup_module.LoopbackPluginBuild(
            "daturaai/docker-volume-loopback:1.0.0-lium11-arm64", arm64_digest, "v3"
        ),
    })
    ssh_client = _on_aarch64(_plugin_host(v2_state="true"))

    created = await _create_volume(docker_service, ssh_client, None)

    assert [volume["driver"] for volume in created] == ["vloopback:v3"]
    (setup,) = [call.args[0] for call in ssh_client.run.await_args_list if "python3 " in call.args[0]]
    args = shlex.split(shlex.split(setup)[-1])
    assert args[5:7] == ["daturaai/docker-volume-loopback:1.0.0-lium11-arm64", arm64_digest]
    # a marker the arm64 build's probe wrote reads as verified, not as another build's
    assert arm64_digest in docker_service_module._loopback_plugin_state_command("vloopback:v3")


# a host whose `docker info` prints no DockerRootDir while the volume API answers (seen on live
# hosts): local volumes in $VOLUMES live under /data/fs/docker
_DATA_ROOT_FAKE_DOCKER = r"""#!/bin/sh
case "$1 $2" in
  "info --format") [ -n "$CALLS" ] && echo info >> "$CALLS"; echo "error during connect: context deadline exceeded" >&2; exit 1 ;;
  "volume ls")
    case "$*" in *"-q"*) [ -n "$VOLUMES" ] && printf '%s\n' $VOLUMES ;; esac; exit 0 ;;
  "volume inspect") eval "name=\${$#}"; echo "/data/fs/docker/volumes/$name/_data" ;;
  "plugin inspect") exit 1 ;;
esac
"""


def _run_with_fake_docker(tmp_path, command: str, **env: str) -> str:
    docker = tmp_path / "docker"
    docker.write_text(_DATA_ROOT_FAKE_DOCKER)
    docker.chmod(0o755)
    result = subprocess.run(
        ["sh", "-c", command.replace("/usr/bin/docker", str(docker))],
        capture_output=True, text=True, timeout=10, env={"PATH": "/usr/bin:/bin", **env},
    )
    return result.stdout


def test_the_host_probe_reads_the_data_root_from_a_local_volume_when_docker_info_prints_none(tmp_path):
    # Act: the real probe command under sh, an empty ROOT from docker info next to a working volume list
    stdout = _run_with_fake_docker(tmp_path, _volume_host_probe_command(with_df=False), VOLUMES="renter_cache other")
    probe = _parse_volume_host_probe(stdout, with_df=False)

    # Assert: the root the volume API shows
    assert probe.docker_root_dir == "/data/fs/docker"
    assert "ROOTERR\t1 error during connect: context deadline exceeded" in stdout


def test_an_unknown_data_root_names_why_docker_info_gave_none(tmp_path):
    # Act: no local volume to read the root from
    stdout = _run_with_fake_docker(tmp_path, _docker_root_dir_shell() + "printf '%s\\n' \"$root\"")

    # Assert
    assert _parse_docker_root_dir(stdout) == ("", "docker info exit 1: error during connect: context deadline exceeded")
    probe = _parse_volume_host_probe(
        _run_with_fake_docker(tmp_path, _volume_host_probe_command(with_df=True)), with_df=True
    )
    # the probe's answer stands (no root, and why), so no caller asks docker info again
    assert (probe.docker_root_dir, probe.root_error) == (
        "", "docker info exit 1: error during connect: context deadline exceeded"
    )
    assert probe.df_avail_bytes is None


def test_a_failing_docker_info_is_asked_once_per_reader(tmp_path):
    # review 23 Nov: a docker info failing after 16 s was asked twice by the probe and twice more by the
    # fallback reader, so the v2 fallback took 62 s; each reader now calls it once
    calls = tmp_path / "calls"
    for command in (_docker_root_dir_shell() + "printf '%s\\n' \"$root\"", _volume_host_probe_command(with_df=False)):
        calls.write_text("")
        stdout = _run_with_fake_docker(tmp_path, command, CALLS=str(calls))
        assert calls.read_text().count("info") == 1
        assert "ROOTERR\t1 error during connect" in stdout


@pytest.mark.asyncio
async def test_a_probe_without_a_root_falls_back_to_v2_without_asking_docker_again(monkeypatch):
    service = DockerService.__new__(DockerService)
    probe = VolumeHostProbe(
        docker_root_dir="", df_avail_bytes=None, vloopback_volume_names=[],
        loopback_plugin_enabled=False, root_error="docker info exit 1: boom",
    )
    asked = []

    async def ask(*_args, **_kwargs):
        asked.append(_args)
        raise AssertionError("docker asked again")

    fallbacks = []

    async def fall_back(_ssh, _timeout, _extra, reason, _root):
        fallbacks.append(reason)
        return "v2"

    monkeypatch.setattr(DockerService, "read_docker_root_dir", staticmethod(ask))
    monkeypatch.setattr(service, "_get_current_loopback_plugin_state", ask)
    monkeypatch.setattr(service, "_fall_back_to_old_loopback_plugin", fall_back)
    monkeypatch.setattr(docker_service_module.settings, "LOOPBACK_PLUGIN_V2_ENABLED", True)

    assert await service._pick_loopback_driver_for_new_volume(object(), 10, {}, probe) == "v2"
    assert fallbacks == ["Docker data root unknown (docker info exit 1: boom)"] and not asked


_ROOT_FAKE_DOCKER = r"""#!/bin/sh
case "$1 $2" in
  "info --format") echo "WARNING: No swap limit support" >&2; echo DOCKERROOT=/var/lib/docker ;;
  "volume ls") exit 0 ;;
  "plugin inspect") exit 1 ;;
esac
"""


def test_both_data_root_readers_need_no_temporary_file(tmp_path):
    # Arrange: a working docker info (with a warning on stderr) on a host where mktemp fails, as with no
    # writable /tmp (review 23 Nov: a redirect into the empty name stopped docker info before it ran)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "mktemp").write_text("#!/bin/sh\nexit 1\n")
    (bin_dir / "mktemp").chmod(0o755)
    docker = tmp_path / "docker"
    docker.write_text(_ROOT_FAKE_DOCKER)
    docker.chmod(0o755)

    def run(command: str) -> str:
        return subprocess.run(
            ["sh", "-c", command.replace("/usr/bin/docker", str(docker))],
            capture_output=True, text=True, env={"PATH": f"{bin_dir}:/usr/bin:/bin"},
        ).stdout

    # Act
    plain = run(_docker_root_dir_shell() + "printf '%s\\n' \"$root\"")
    probe = _parse_volume_host_probe(run(_volume_host_probe_command(with_df=False)), with_df=False)

    # Assert: both readers get the root docker info gives, and no error is reported
    assert _parse_docker_root_dir(plain) == ("/var/lib/docker", "")
    assert probe.docker_root_dir == "/var/lib/docker"


def test_a_readable_data_root_is_read_as_before():
    assert _parse_docker_root_dir("/var/lib/docker\n") == ("/var/lib/docker", "")
