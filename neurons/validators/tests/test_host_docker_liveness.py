"""A customer create whose host dockerd gives no answer fails at once as the host's fault.

Two places ask the daemon. The Docker SDK connect already asks it for its version (`/version`, under the client's own
timeout) before the create uses the host: no answer over a live SSH session now raises HostDockerUnresponsive, not
retried on the same host. A filler rm that times out asks `docker version` before the stuck-filler probe and re-list:
a daemon that stopped answering mid-removal fails the create the same way, instead of at the removal's deadline.
Either way the create fails at `host_docker_unresponsive`, and the node is held until a rental probe passes (the
existing host-fault path).
"""

from __future__ import annotations

import asyncio
import threading
from unittest.mock import AsyncMock, Mock

import asyncssh
import docker
import paramiko
import pytest

from payload_models.payloads import FailedContainerRequest, WorkloadKind
from test_deploy_optimizations import _docker_client, _patch_happy, _payload, _run, _ssh_client, _ssh_result
from test_rental_docker_ssh_channel_pool import BASE_URL, _close_at_once, _FakeDockerHost, _FakeSSHClient

import services.docker_service as ds_module
from services.docker_service import (
    HOST_DOCKER_LIVENESS_COMMAND,
    HOST_DOCKER_UNRESPONSIVE_STEP,
    RENTAL_PROBE_FAILED_PREFIX,
    DockerService,
)
from services.rental_docker_sdk import (
    HostDockerUnresponsive,
    RentalDockerSdkClientFactory,
    _create_docker_api_client_with_rental_ssh_adapter,
)

pytestmark = pytest.mark.real_docker_liveness


@pytest.fixture
def svc():
    redis = Mock(
        get=AsyncMock(return_value=None),
        mget=AsyncMock(side_effect=lambda keys: [None] * len(keys)),
        set=AsyncMock(),
        delete=AsyncMock(),
        write_atomically=AsyncMock(),
        get_rented_machine=AsyncMock(return_value=None),
        rented_machines_synced=AsyncMock(return_value=True),
    )
    return DockerService(ssh_service=Mock(), redis_service=redis, attestation_service=Mock())


def _assert_held_as_host_fault(svc, result):
    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == HOST_DOCKER_UNRESPONSIVE_STEP
    # the existing host-fault hold: the node scores 0 until a rental probe passes on it
    key, value = svc.redis_service.set.await_args.args
    assert key == f"{RENTAL_PROBE_FAILED_PREFIX}:{result.executor_id}"
    assert value.endswith(HOST_DOCKER_UNRESPONSIVE_STEP)


# --- the SDK connect's version request ---


class _SilentDaemonHost(_FakeDockerHost):
    """The SSH session and its channels are fine; dockerd behind `dial-stdio` never answers (hung) or is gone."""

    def __init__(self, *, gone: bool):
        super().__init__("silent-daemon")
        self._gone = gone
        self._released = threading.Event()

    def _serve(self, daemon_end, channel_number):
        if self._gone:
            _close_at_once(daemon_end)
            return
        daemon_end.recv(65536)
        self._released.wait(timeout=10)

    def close(self):
        self._released.set()
        super().close()


class _ChannelRefusingHost(_FakeDockerHost):
    def __init__(self, refusal: Exception):
        super().__init__("no-channel")
        self._refusal = refusal

    def open_session(self, timeout=None):
        raise self._refusal


def _build(monkeypatch, tmp_path, host):
    monkeypatch.setattr(paramiko, "SSHClient", lambda: _FakeSSHClient(host))
    return _create_docker_api_client_with_rental_ssh_adapter(
        docker_module=docker,
        key_path=tmp_path / "id_executor",
        known_hosts_path=tmp_path / "known_hosts",
        base_url=BASE_URL,
        version=None,
        timeout=0.2,
        use_ssh_client=False,
    )


@pytest.mark.parametrize("gone", [False, True], ids=["hung", "gone"])
def test_a_daemon_that_does_not_answer_the_connects_version_request_is_a_host_fault(monkeypatch, tmp_path, gone):
    host = _SilentDaemonHost(gone=gone)
    try:
        with pytest.raises(HostDockerUnresponsive, match="did not answer its version request"):
            _build(monkeypatch, tmp_path, host)
    finally:
        host.close()


@pytest.mark.parametrize(
    "refusal",
    [paramiko.SSHException("Timeout opening channel."), paramiko.ChannelException(1, "Administratively prohibited")],
    ids=["open_timed_out", "open_refused"],
)
def test_a_channel_the_ssh_session_does_not_open_is_not_the_daemons_fault(monkeypatch, tmp_path, refusal):
    host = _ChannelRefusingHost(refusal)
    with pytest.raises(Exception) as raised:
        _build(monkeypatch, tmp_path, host)
    assert not isinstance(raised.value, HostDockerUnresponsive)


@pytest.mark.asyncio
async def test_the_connect_does_not_retry_a_silent_daemon(tmp_path):
    builds = []

    def api_client_factory(**kwargs):
        builds.append(kwargs)
        # what the version request raises from the real build; a read timeout under it would read as a transport drop
        raise HostDockerUnresponsive("the host's Docker daemon did not answer its version request: Read timed out")

    factory = RentalDockerSdkClientFactory(api_client_factory=api_client_factory)
    executor_info = Mock(address="203.0.113.10", ssh_port=2222, ssh_username="root", ssh_host_key="ssh-ed25519 AAAA")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("services.rental_docker_sdk.require_rental_docker_ssh_host_key", lambda info: "ssh-ed25519 AAAA")
        patch.setattr("services.rental_docker_sdk.resolve_node_host", AsyncMock(return_value=[]))
        patch.setattr("services.rental_docker_sdk._build_known_hosts_text", lambda **kwargs: "")
        patch.setattr("services.rental_docker_sdk._validate_paramiko_known_hosts", lambda path: None)
        with pytest.raises(HostDockerUnresponsive):
            async with factory.connect(executor_info=executor_info, private_key="key"):
                pass
    assert len(builds) == 1


class _SilentDaemonFactory:
    def connect(self, *, executor_info, private_key):
        return self

    async def __aenter__(self):
        raise HostDockerUnresponsive("the host's Docker daemon did not answer its version request: Read timed out")

    async def __aexit__(self, *exc):
        return None


@pytest.mark.asyncio
async def test_a_create_whose_daemon_does_not_answer_the_connect_fails_at_once_as_a_host_fault(svc, monkeypatch):
    ssh_client = _ssh_client(inspect_exit=1)
    _patch_happy(svc, monkeypatch, ssh_client)
    svc.rental_docker_client_factory = _SilentDaemonFactory()

    result = await _run(svc, _payload(workload_kind=WorkloadKind.CUSTOMER_RENTAL))

    _assert_held_as_host_fault(svc, result)
    svc.clean_existing_containers.assert_not_awaited()


# --- a daemon that stops answering during filler removal ---

_FILLER_ID = "f" * 64


async def _hangs(cmd):
    await asyncio.Event().wait()


async def _answers(cmd):
    return _ssh_result(exit_status=0, stdout="27.3.1\n")


@pytest.mark.asyncio
async def test_a_dockerd_that_hangs_during_filler_removal_fails_the_create_at_once(svc, monkeypatch):
    # the connect's version request was answered (the fake SDK client); then the filler's rm never returns
    monkeypatch.setattr(ds_module, "_FILLER_ONLY_RM_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(ds_module, "_STUCK_FILLER_PROBE_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(ds_module, "_STUCK_FILLER_RELIST_SECONDS", 0.01)
    # a deadline far past the read's bound: a create that waits for it fails the wait_for below
    monkeypatch.setattr(ds_module, "_CUSTOMER_CONTAINER_REMOVAL_TIMEOUT_SECONDS", 30.0)
    ssh_client = _ssh_client(inspect_exit=0)  # image present: the fillers go at SSH connect
    _patch_happy(svc, monkeypatch, ssh_client)
    default_run = ssh_client.run.side_effect
    versions_asked = 0

    async def run(cmd, *args, **kwargs):
        nonlocal versions_asked
        if cmd == ds_module._host_bounded_command(HOST_DOCKER_LIVENESS_COMMAND, 0.05):
            versions_asked += 1
            return _ssh_result(exit_status=124)
        if cmd == ds_module.DOCKER_PS_ALL_NAMES_IDS_CMD:
            return _ssh_result(stdout=f"filler_stuck {_FILLER_ID}\n")
        if "docker rm -fv" in cmd and _FILLER_ID in cmd:
            await asyncio.Event().wait()
        return default_run(cmd, *args, **kwargs)

    ssh_client.run.side_effect = run

    # its volume kept (the renter's), so the filler-only rm bound applies
    payload = _payload(workload_kind=WorkloadKind.CUSTOMER_RENTAL, active_volume_names=["volume_stuck"])

    result = await asyncio.wait_for(_run(svc, payload), timeout=10)

    _assert_held_as_host_fault(svc, result)
    assert versions_asked == 1
    assert _docker_client(svc).pulled_images == []


class _ProcessWhoseConnectionDrops:
    async def wait(self):
        raise asyncssh.ConnectionLost("connection lost")


@pytest.mark.asyncio
@pytest.mark.parametrize("dropped", [False, True], ids=["channel_refused", "connection_lost_during_read"])
async def test_an_ssh_failure_of_the_daemon_check_leaves_the_removal_to_the_re_list(svc, monkeypatch, dropped):
    # MaxSessions=1: the unfinished rm holds the session, so the check gets no channel; that says nothing about
    # dockerd, nor does an SSH connection lost while its answer is read
    monkeypatch.setattr(ds_module, "_FILLER_ONLY_RM_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(ds_module, "_STUCK_FILLER_PROBE_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(ds_module, "_STUCK_FILLER_RELIST_SECONDS", 0.01)
    monkeypatch.setattr(ds_module, "fillers_exiting_after_kill", set())
    rms = 0

    async def run(cmd, *args, **kwargs):
        nonlocal rms
        if cmd == ds_module.DOCKER_PS_ALL_NAMES_IDS_CMD:
            return _ssh_result(stdout=f"filler_stuck {_FILLER_ID}\n")
        if "docker rm -fv" in cmd:
            rms += 1
            if rms == 1:
                await asyncio.Event().wait()  # the first rm never finishes
            return _ssh_result(stdout="RM\t0\nPS\t0\n")  # the re-list's rm: the filler is gone
        return _ssh_result(stdout="")  # the kill-and-read probe: nothing proves it is exiting

    async def create_process(command, **kwargs):
        if dropped:
            return _ProcessWhoseConnectionDrops()
        raise asyncssh.ChannelOpenError(asyncssh.OPEN_ADMINISTRATIVELY_PROHIBITED, "open failed")

    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(side_effect=run)
    ssh_client.create_process = create_process

    removed = await asyncio.wait_for(
        svc.remove_fillers_at_ssh_connect(ssh_client, {"executor_uuid": "exec-1"}, "pod_target", ["volume_stuck"]),
        timeout=5,
    )

    assert removed.listed_id_by_filler_name == {"filler_stuck": _FILLER_ID}
    assert rms >= 2  # the re-list ran


@pytest.mark.asyncio
async def test_a_live_daemon_leaves_a_slow_removal_to_the_stuck_filler_handling(svc, monkeypatch):
    ssh_client = _ssh_client()
    ssh_client.run.side_effect = lambda cmd, *a, **k: _ssh_result(exit_status=0, stdout="27.3.1\n")

    await DockerService._require_host_docker_answers(ssh_client)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        _ssh_result(exit_status=1, stderr="Cannot connect to the Docker daemon"),
        _ssh_result(exit_status=0, stdout=""),
    ],
)
async def test_a_daemon_that_is_down_or_answers_nothing_is_refused(answer):
    ssh_client = _ssh_client()
    ssh_client.run.side_effect = lambda cmd, *a, **k: answer

    with pytest.raises(HostDockerUnresponsive):
        await DockerService._require_host_docker_answers(ssh_client)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["late_refusal", "late_open", "read"])
async def test_only_a_timeout_after_channel_setup_implicates_docker(monkeypatch, phase):
    from unittest.mock import Mock

    monkeypatch.setattr(ds_module, "_STUCK_FILLER_PROBE_TIMEOUT_SECONDS", 0.02)
    monkeypatch.setattr(ds_module, "_HOST_TIMEOUT_VALIDATOR_MARGIN_SECONDS", 0.01)
    process = Mock(wait_closed=AsyncMock(), wait=AsyncMock(side_effect=TimeoutError))
    opening = asyncio.Future()
    if phase == "read":
        opening.set_result(process)
    else:
        # Complete setup only once the first deadline has expired and cleanup starts.
        original_wait = asyncio.wait

        async def finish_open(tasks, *, timeout):
            if phase == "late_refusal":
                opening.set_exception(asyncssh.ChannelOpenError(asyncssh.OPEN_ADMINISTRATIVELY_PROHIBITED, "refused"))
            else:
                opening.set_result(process)

            return await original_wait(tasks, timeout=timeout)

        monkeypatch.setattr(ds_module.asyncio, "wait", finish_open)

    client = Mock(create_process=Mock(return_value=opening))
    with pytest.raises(HostDockerUnresponsive if phase == "read" else OSError):
        await DockerService._require_host_docker_answers(client)
    assert process.wait.await_count == int(phase == "read")
    if phase != "late_refusal":
        process.close.assert_called_once_with()
        process.wait_closed.assert_awaited_once()
