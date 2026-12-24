import asyncio
import contextlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call, patch
from uuid import uuid4

import pytest
import pytest_asyncio
import services.docker_service as docker_service_module
from datura.requests.miner_requests import ExecutorSSHInfo
from helpers import no_host_start_lock, shared_pod_start_stop_lock
from payload_models.payloads import (
    AddSshPublicKeyRequest,
    ContainerCreateRequest,
    ContainerDeleteRequest,
    ContainerStartRequest,
    ContainerStopRequest,
    CustomOptions,
    FailedContainerErrorCodes,
    FailedContainerErrorTypes,
    FailedContainerRequest,
    PayloadPortMapping,
    RemoveSshPublicKeysRequest,
    VolumeEncryptionStatus,
    WorkloadKind,
)
from services.docker_service import (
    DockerService,
    _resolve_model_cache_targets,
    _should_encrypt_local_volume,
)
from services.redis_service import RENTAL_PROBE_FAILED_PREFIX
from services.rental_docker_sdk import (
    ContainerExecResult,
    ContainerRunSpec,
    ContainerStateSnapshot,
    RentalPodBridgeGone,
    build_gpu_docker_config,
    rental_network_for,
)
from ssh_channel_double import create_process_answering_through

FAKE_SSH_HOST_KEY = "ssh-ed25519 AAAATESTKEY"


def _executor_without_host_key(executor_id: str) -> ExecutorSSHInfo:
    return ExecutorSSHInfo(
        uuid=executor_id,
        address="127.0.0.1",
        port=8001,
        ssh_username="root",
        ssh_port=2200,
        python_path="/usr/bin/python3",
        root_dir="/root/app",
    )


# a container's "<Id>@<StartedAt>" as Docker reports it, and a failure recorded 5 s after that start
_RUN = "cid@2026-11-16T14:00:00.123456789Z"


class _FakeRentalDockerClient:
    def __init__(self):
        self.login_calls = []
        self.inspected_images = []
        self.existing_images = set()
        self.pulled_images = []
        self.run_specs = []
        self.exec_specs = []
        self.started_containers = []
        self.start_networks = []
        self.stopped_containers = []
        # what inspect_container_state reports; start sets it, a successful stop clears it
        self.running = True
        self.stop_grace_seconds_calls = []
        self.removed_containers = []
        # (operation, container_name) tuples shared by stop/remove, so tests can assert ordering
        self.container_call_order = []
        self.created_volumes = []
        self.removed_volumes = []
        self.removed_pod_images = 0
        self.login_error = None
        self.pull_error = None
        self.run_error = None
        self.start_error = None
        self.stop_error = None
        self.kill_error = None
        self.killed_containers = []
        self.identity = _RUN
        self.identity_error = None
        self.identities: dict[str, str | None] | None = None
        self.remove_error = None
        self.remove_volume_error = None
        # per-call answers for remove_volume, consumed in order (None = success); once empty,
        # remove_volume_error applies
        self.remove_volume_errors: list[Exception | None] = []
        self.remove_image_error = None
        # DAH-3467: answers for container_status, consumed in order; the last one repeats.
        # None = 404 (gone), a str = State.Status, an Exception = the inspect raised it.
        self.container_statuses: list[str | Exception | None] = []
        self.inspected_containers = []

    async def container_status(self, *, container_name: str) -> str | None:
        self.inspected_containers.append(container_name)
        if not self.container_statuses:
            raise AssertionError("container_status called without a scripted answer")
        answer = (
            self.container_statuses.pop(0)
            if len(self.container_statuses) > 1
            else self.container_statuses[0]
        )
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def login(self, *, username: str, password: str, image: str) -> None:
        self.login_calls.append({"username": username, "password": password, "image": image})
        if self.login_error is not None:
            raise self.login_error

    async def image_exists(self, *, image: str) -> bool:
        self.inspected_images.append(image)
        return image in self.existing_images

    async def local_image_repo_digests(self, *, image: str) -> tuple[str, ...] | None:
        return (f"{image}@sha256:current",) if await self.image_exists(image=image) else None

    async def registry_digest(self, *, image: str, auth_config: dict[str, str] | None = None) -> str:
        return "sha256:current"

    async def pull(self, *, image: str) -> None:
        self.pulled_images.append(image)
        if self.pull_error is not None:
            raise self.pull_error

    async def run_container(self, spec) -> None:
        self.run_specs.append(spec)
        if self.run_error is not None:
            raise self.run_error

    async def exec_in_container(self, spec) -> ContainerExecResult:
        self.exec_specs.append(spec)
        return ContainerExecResult(exit_status=0)

    async def container_identity(self, *, container_name: str) -> str | None:
        if self.identity_error is not None:
            raise self.identity_error
        if self.identities is not None:  # name or id -> "<id>@<StartedAt>", as Docker resolves either
            return self.identities.get(container_name)
        return self.identity

    async def inspect_container_state(self, *, container_name: str) -> ContainerStateSnapshot:
        return ContainerStateSnapshot(
            status="running" if self.running else "exited", running=self.running, restarting=False, exit_code=0,
            restart_count=0, error=None, oom_killed=False,
        )

    async def start(self, *, container_name: str, network: str | None = None, network_id: str | None = None) -> None:
        self.started_containers.append(container_name)
        self.start_networks.append(network)
        if self.start_error is not None:
            raise self.start_error
        self.running = True

    async def stop(self, *, container_name: str, stop_grace_seconds: int | None = None) -> None:
        self.stopped_containers.append(container_name)
        self.stop_grace_seconds_calls.append(stop_grace_seconds)
        self.container_call_order.append(("stop", container_name))
        if self.stop_error is not None:
            raise self.stop_error
        self.running = False

    async def kill(self, *, container_name: str) -> None:
        self.killed_containers.append(container_name)
        if self.kill_error is not None:
            raise self.kill_error
        self.running = False

    async def remove_container(
        self,
        *,
        container_name: str,
        force: bool = True,
        remove_volumes: bool = True,
    ) -> None:
        self.removed_containers.append(
            {
                "container_name": container_name,
                "force": force,
                "remove_volumes": remove_volumes,
            }
        )
        self.container_call_order.append(("remove", container_name))
        if self.remove_error is not None:
            raise self.remove_error

    async def create_volume(
        self,
        *,
        volume_name: str,
        driver: str | None = None,
        driver_opts: dict[str, str] | None = None,
        timeout: int | None = None,
        labels: dict[str, str] | None = None,
    ) -> None:
        self.created_volumes.append(
            {
                "volume_name": volume_name,
                "driver": driver,
                "driver_opts": driver_opts,
                "timeout": timeout,
            }
        )

    async def remove_volume(self, *, volume_name: str, force: bool = False) -> None:
        self.removed_volumes.append(
            {"volume_name": volume_name, "force": force}
        )
        if self.remove_volume_errors:
            error = self.remove_volume_errors.pop(0)
            if error is not None:
                raise error
            return
        if self.remove_volume_error is not None:
            raise self.remove_volume_error

    async def mount_source_for_destination(
        self, *, container_name: str, destination: str
    ) -> str | None:
        return None

    async def container_image_id(self, *, container: str) -> str:
        return "sha256:pod-image"

    async def remove_image_if_untagged(self, *, image_id: str) -> bool:
        self.removed_pod_images += 1
        if self.remove_image_error is not None:
            raise self.remove_image_error
        return True


class _FakeRentalDockerFactory:
    def __init__(self):
        self.client = _FakeRentalDockerClient()
        self.connect_calls = []

    def connect(self, *, executor_info: ExecutorSSHInfo, private_key: str):
        self.connect_calls.append(
            {"executor_info": executor_info, "private_key": private_key}
        )
        return self

    async def __aenter__(self):
        return self.client

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return None


@pytest.fixture
def mock_dependencies():
    """Mock all DockerService dependencies."""
    ssh_service = Mock()
    redis_service = Mock(mget=AsyncMock(side_effect=lambda keys: [None] * len(keys)), set=AsyncMock(), write_atomically=AsyncMock(), get_rented_machine=AsyncMock(return_value=None), rented_machines_synced=AsyncMock(return_value=True), delete=AsyncMock(), sadd=AsyncMock(), srem=AsyncMock(), smembers=AsyncMock(return_value=set()), hset=AsyncMock(), hget=AsyncMock(return_value=None), hdel=AsyncMock(), hgetall=AsyncMock(return_value={}), mark_half_started_stop=AsyncMock(), forget_half_started_stop=AsyncMock(), half_started_stop_executors=AsyncMock(return_value=frozenset()), backfill_half_started_stop_executors=AsyncMock())
    attestation_service = Mock()

    # Mock the async context manager for Redis lock
    lock_mock = AsyncMock()
    lock_mock.__aenter__ = AsyncMock(return_value=lock_mock)
    lock_mock.__aexit__ = AsyncMock(return_value=None)
    redis_service.acquire_executor_lock = Mock(return_value=lock_mock)
    redis_service.pod_start_stop_lock = shared_pod_start_stop_lock({})

    return ssh_service, redis_service, attestation_service


@pytest_asyncio.fixture
async def docker_service(mock_dependencies):
    """Create DockerService instance with mocked dependencies."""
    ssh_service, redis_service, attestation_service = mock_dependencies
    service = DockerService(
        ssh_service=ssh_service,
        redis_service=redis_service,
        attestation_service=attestation_service,
        rental_docker_client_factory=_FakeRentalDockerFactory(),
    )
    # the pre-run kernel.pid_max read is mandatory; the SSH doubles here do not model /proc
    service._read_host_pid_max = AsyncMock(return_value=4_194_304)
    service._hold_pod_start_host_lock = no_host_start_lock
    return service


class DummySSHConnectionManager:
    def __init__(self, ssh_client):
        self.ssh_client = ssh_client

    async def __aenter__(self):
        return self.ssh_client

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return None


def _make_ssh_command_result(exit_status: int = 0, stdout: str = "", stderr: str = ""):
    result = Mock()
    result.exit_status = exit_status
    result.stdout = stdout
    result.stderr = stderr
    return result


def _patch_create_container_happy_path(docker_service, monkeypatch):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result())
    monkeypatch.setattr(
        docker_service_module.asyncssh,
        "connect",
        Mock(return_value=DummySSHConnectionManager(ssh_client)),
    )
    monkeypatch.setattr(docker_service_module.asyncssh, "import_private_key", Mock())
    monkeypatch.setattr(docker_service_module, "build_gpu_flags", AsyncMock(return_value=""))

    docker_service.ssh_service.decrypt_payload = Mock(return_value="private-key")
    docker_service.redis_service.add_pending_pod = AsyncMock()
    docker_service.redis_service.remove_pending_pod = AsyncMock()
    docker_service.redis_service.add_rented_pod = AsyncMock()
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr(
        docker_service,
        "generate_portMappings",
        AsyncMock(return_value=([(22, 20001, 20001)], None)),
    )
    monkeypatch.setattr(docker_service, "execute_and_stream_logs", AsyncMock(return_value=(True, "")))
    monkeypatch.setattr(docker_service, "clean_existing_containers", AsyncMock())
    monkeypatch.setattr(docker_service, "clean_stale_vloopback_volumes", AsyncMock())
    monkeypatch.setattr(docker_service, "create_local_volume", AsyncMock())
    monkeypatch.setattr(
        docker_service,
        "wait_for_port_check_containers",
        AsyncMock(return_value=(True, "ok")),
    )
    monkeypatch.setattr(docker_service, "_run_docker_create_with_port_retry", AsyncMock())
    monkeypatch.setattr(docker_service, "check_container_running", AsyncMock(return_value=True))
    monkeypatch.setattr(
        docker_service,
        "install_open_ssh_server_and_start_ssh_service",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(docker_service, "stream_log", AsyncMock())
    monkeypatch.setattr(docker_service, "finish_stream_logs", AsyncMock())
    monkeypatch.setattr(docker_service, "handle_stream_logs", AsyncMock())

    return ssh_client


def _patch_create_container_happy_path(docker_service, monkeypatch):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result())

    # the edit swap's bounded commands open with create_process; answer them through run, as a test sets it
    async def create_process(command: str):
        return Mock(wait=lambda: ssh_client.run(command), wait_closed=AsyncMock())

    ssh_client.create_process = create_process
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(return_value=DummySSHConnectionManager(ssh_client)),
    )
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock())
    monkeypatch.setattr(
        "services.docker_service.build_gpu_docker_config_for_executor",
        AsyncMock(return_value=build_gpu_docker_config(["GPU-test"])),
    )

    docker_service.ssh_service.decrypt_payload = Mock(return_value="private-key")
    docker_service.redis_service.add_pending_pod = AsyncMock()
    docker_service.redis_service.remove_pending_pod = AsyncMock()
    docker_service.redis_service.add_rented_pod = AsyncMock()
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr(
        docker_service,
        "generate_portMappings",
        AsyncMock(return_value=([(20000, 20020, 20020)], None)),
    )
    monkeypatch.setattr(docker_service, "execute_and_stream_logs", AsyncMock())
    monkeypatch.setattr(docker_service, "clean_existing_containers", AsyncMock())
    monkeypatch.setattr(docker_service, "clean_stale_vloopback_volumes", AsyncMock())
    monkeypatch.setattr(docker_service, "create_local_volume", AsyncMock())
    monkeypatch.setattr(
        docker_service,
        "wait_for_port_check_containers",
        AsyncMock(return_value=(True, "ok")),
    )
    monkeypatch.setattr(docker_service, "_run_docker_create_with_port_retry", AsyncMock())
    monkeypatch.setattr(docker_service, "check_container_running", AsyncMock(return_value=True))
    monkeypatch.setattr(docker_service, "install_open_ssh_server_and_start_ssh_service", AsyncMock())
    monkeypatch.setattr(docker_service, "stream_log", AsyncMock())
    monkeypatch.setattr(docker_service, "finish_stream_logs", AsyncMock())
    monkeypatch.setattr(docker_service, "handle_stream_logs", AsyncMock())
    return ssh_client


@pytest.mark.asyncio
async def test_start_container_fails_when_encrypted_setup_fails(docker_service, monkeypatch):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result(stdout=""))
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(return_value=DummySSHConnectionManager(ssh_client)),
    )

    docker_service.ssh_service.decrypt_payload.return_value = "private-key"
    docker_service._prepare_known_hosts_policy = AsyncMock(return_value=None)
    docker_service.install_open_ssh_server_and_start_ssh_service_with_rental_docker = (
        AsyncMock(return_value=True)
    )
    docker_service.setup_encrypted_local_volume = AsyncMock(side_effect=RuntimeError("mount failed"))
    monkeypatch.setattr(docker_service, "_encrypted_local_volume_name", AsyncMock(return_value="volume_test"))
    docker_service.rental_docker_client_factory.client.running = False

    payload = ContainerStartRequest(
        miner_hotkey="miner-hotkey",
        miner_address="127.0.0.1",
        miner_port=8000,
        executor_id=str(uuid4()),
        pod_id="pod-id",
        container_name="pod_test",
        local_volume_path="/workspace",
    )
    executor_info = ExecutorSSHInfo(
        uuid=str(uuid4()),
        address="127.0.0.1",
        port=8001,
        ssh_username="root",
        ssh_port=2200,
        python_path="/usr/bin/python3",
        root_dir="/root/app",
        ssh_host_key=FAKE_SSH_HOST_KEY,
    )

    result = await docker_service.start_container(
        payload,
        executor_info,
        Mock(ss58_address="validator-hotkey"),
        "encrypted-private-key",
    )

    assert isinstance(result, FailedContainerRequest)
    assert docker_service.rental_docker_client_factory.client.started_containers == ["cid"]
    # a pod up without its plaintext mount would write renter data unencrypted: it is put back down
    assert docker_service.rental_docker_client_factory.client.stopped_containers == ["cid"]


@pytest.fixture(autouse=True)
def fresh_pending_set_state():
    # a fresh validator process: nothing read, not backfilled (no monkeypatch: it would tear down after the loop)
    docker_service_module._HALF_STARTED_STOP_EXECUTORS_READS = {}
    docker_service_module._HALF_STARTED_STOP_BACKFILL = None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method_name", "payload", "error_type"),
    [
        (
            "stop_container",
            ContainerStopRequest(
                miner_hotkey="miner-hotkey",
                miner_address="127.0.0.1",
                miner_port=8000,
                executor_id=str(uuid4()),
                pod_id="pod-id",
                container_name="pod_test",
            ),
            FailedContainerErrorTypes.ContainerStopFailed,
        ),
        (
            "start_container",
            ContainerStartRequest(
                miner_hotkey="miner-hotkey",
                miner_address="127.0.0.1",
                miner_port=8000,
                executor_id=str(uuid4()),
                pod_id="pod-id",
                container_name="pod_test",
                local_volume_path="/root",
            ),
            FailedContainerErrorTypes.ContainerStartFailed,
        ),
        (
            "delete_container",
            ContainerDeleteRequest(
                miner_hotkey="miner-hotkey",
                miner_address="127.0.0.1",
                miner_port=8000,
                executor_id=str(uuid4()),
                pod_id="pod-id",
                container_name="pod_test",
            ),
            FailedContainerErrorTypes.ContainerDeletionFailed,
        ),
        (
            "add_ssh_key",
            AddSshPublicKeyRequest(
                miner_hotkey="miner-hotkey",
                miner_address="127.0.0.1",
                miner_port=8000,
                executor_id=str(uuid4()),
                pod_id="pod-id",
                container_name="pod_test",
                user_public_keys=["ssh-ed25519 test-key"],
            ),
            FailedContainerErrorTypes.AddSSkeyFailed,
        ),
        (
            "remove_ssh_keys",
            RemoveSshPublicKeysRequest(
                miner_hotkey="miner-hotkey",
                miner_address="127.0.0.1",
                miner_port=8000,
                executor_id=str(uuid4()),
                pod_id="pod-id",
                container_name="pod_test",
                user_public_keys=["ssh-ed25519 test-key"],
            ),
            FailedContainerErrorTypes.AddSSkeyFailed,
        ),
    ],
)
async def test_sdk_lifecycle_missing_host_key_returns_typed_failure_without_sdk_connect(
    docker_service,
    monkeypatch,
    method_name,
    payload,
    error_type,
):
    docker_service.ssh_service.decrypt_payload.return_value = "private-key"
    docker_service._prepare_known_hosts_policy = AsyncMock(return_value=None)
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    connect_mock = Mock(side_effect=AssertionError("asyncssh connect is not expected"))
    monkeypatch.setattr("services.docker_service.asyncssh.connect", connect_mock)

    result = await getattr(docker_service, method_name)(
        payload,
        _executor_without_host_key(payload.executor_id),
        Mock(ss58_address="validator-hotkey"),
        "encrypted-private-key",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.error_type == error_type
    if method_name == "delete_container":
        assert result.msg == "Error: Executor unreachable"
        assert result.error_code == FailedContainerErrorCodes.ExecutorUnreachable
        assert "Missing executor SSH host key" in result.detail
    else:
        assert "Missing executor SSH host key" in result.msg
    assert docker_service.rental_docker_client_factory.connect_calls == []
    assert connect_mock.call_count == 0


def test_should_encrypt_local_volume_requires_local_sysbox_customer_volume(monkeypatch):
    monkeypatch.setattr(
        docker_service_module.settings,
        "VOLUME_MASTER_SECRET",
        "test-master-secret-32-chars-long!!",
    )

    assert _should_encrypt_local_volume(
        "volume_test",
        WorkloadKind.CUSTOMER_RENTAL,
        True,
        True,
    )
    assert not _should_encrypt_local_volume(
        "volume_test",
        WorkloadKind.FILLER,
        True,
        True,
    )
    assert not _should_encrypt_local_volume(
        "volume_test",
        WorkloadKind.CUSTOMER_RENTAL,
        False,
        True,
    )
    assert not _should_encrypt_local_volume(
        "volume_test",
        WorkloadKind.CUSTOMER_RENTAL,
        True,
        False,
    )


@pytest.mark.asyncio
async def test_setup_encrypted_local_volume_does_not_log_key(docker_service, caplog):
    from services.volume_keys import derive_volume_passphrase

    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result())
    ssh_client.create_process = create_process_answering_through(ssh_client.run)
    master_secret = "test-master-secret-32-chars-long!!"
    volume_name = "volume_test"
    pod_id = "pod-id"
    passphrase = derive_volume_passphrase(master_secret, pod_id)

    with caplog.at_level("INFO"):
        with patch.object(docker_service_module.settings, "VOLUME_MASTER_SECRET", master_secret):
            await docker_service.setup_encrypted_local_volume(
                ssh_client=ssh_client,
                container_name="pod_test",
                plaintext_path="/root",
                volume_name=volume_name,
                pod_id=pod_id,
                log_tag="test",
                log_extra={},
                authorized_keys=["ssh-ed25519 AAAA'$(id)' renter"],
            )

    logged = " ".join(rec.getMessage() for rec in caplog.records)
    assert master_secret not in logged
    assert passphrase not in logged
    assert all(master_secret not in str(rec.msg or "") for rec in caplog.records)
    commands = [
        call.args[0]
        for call in ssh_client.run.await_args_list
        if call.args
    ]
    assert all("docker cp" not in command for command in commands)
    assert all(master_secret not in command for command in commands)
    assert all(passphrase not in command for command in commands)
    # The script that carries the (wrapped) passphrase travels on the SSH channel's stdin, never
    # in a command string: the command string is the remote shell's argv, which every process on
    # the host can read. Nothing else may use stdin here.
    stdin_calls = [
        call for call in ssh_client.run.await_args_list if call.kwargs.get("input") is not None
    ]
    assert len(stdin_calls) == 1
    upload_call = stdin_calls[0]
    upload_cmd = upload_call.args[0]
    # 0600 from the first byte: the script holds the same material as the passfile it writes; the host ends a stuck exec
    timeout_s = docker_service_module._VOLUME_SETUP_COMMAND_TIMEOUT_SECONDS
    assert upload_cmd.startswith(f"timeout -k 5 {timeout_s} sh -c '/usr/bin/docker exec -u 0 -i pod_test sh -c ")
    assert "(umask 077 && dd bs=1 " in upload_cmd
    assert f"{docker_service_module._VOLUME_SETUP_TMPFS}/.x" in upload_cmd
    assert "<<" not in upload_cmd
    # the renter's key is data on stdin behind the script, never shell text
    assert "AAAA" not in upload_cmd
    stdin_data = upload_call.kwargs["input"]
    setup_script, renter_keys = stdin_data.split("ssh-ed25519", 1)
    assert renter_keys == " AAAA'$(id)' renter\n"
    assert f"dd bs=1 count={len(setup_script)} of=" in upload_cmd
    assert "gocryptfs" in setup_script
    assert passphrase not in setup_script
    assert passphrase.encode("ascii").hex() not in setup_script
    assert f'_pf={docker_service_module._VOLUME_SETUP_TMPFS}/.x' in setup_script
    # nothing about the key ever lands on the container's writable layer
    assert all("/tmp/.x" not in command for command in commands)
    assert "/tmp/" not in setup_script


@contextlib.asynccontextmanager
async def _docker_client(**_kwargs):
    yield Mock()


@pytest.mark.parametrize(
    "private_key, local_volume_path, master_secret, remount_error, expected",
    [
        pytest.param("key", "/workspace", True, None, "restored", id="restored"),
        pytest.param("key", None, True, None, "stopped", id="plaintext_path_unknown"),
        pytest.param(None, "/workspace", True, None, "stopped", id="no_ssh_key"),
        pytest.param("key", "/workspace", False, None, "stopped", id="no_master_secret"),
        pytest.param("key", "/workspace", True, RuntimeError("gocryptfs failed"), "stopped", id="remount_failed"),
        pytest.param("key", "/workspace", True, asyncio.CancelledError(), "cancelled", id="deadline_cancels_it"),
    ],
)
@pytest.mark.parametrize("container_id", [None, "c0ffee"], ids=["by-name", "by-id"])
@pytest.mark.parametrize("mark_fails", [False, True], ids=["marked", "mark-write-failed"])
@pytest.mark.asyncio
async def test_restore_volume_mount_of_running_container_remounts_or_stops_the_pod(
    docker_service, monkeypatch, private_key, local_volume_path, master_secret, remount_error, expected, container_id,
    mark_fails,
):
    # ticket-0729: a pod known to run without its encrypted mount is either remounted or stopped,
    # never left up taking the renter's writes unencrypted
    if not master_secret:
        monkeypatch.setattr(docker_service_module.settings, "VOLUME_MASTER_SECRET", None)
    remount = AsyncMock(side_effect=remount_error)
    monkeypatch.setattr(docker_service, "_restore_mount_and_sshd_after_start", remount)
    monkeypatch.setattr(docker_service, "rental_docker_client_factory", Mock(connect=_docker_client))
    stop = AsyncMock(return_value="stopped")
    monkeypatch.setattr(docker_service, "_stop_outcome", stop)
    # an unwritten mark parks the pod under <name>__stopped first; a container that takes that name meanwhile is
    # never the stop's target when the caller checked the pod by its id
    monkeypatch.setattr(docker_service, "_park_by_id", AsyncMock(return_value=True))
    monkeypatch.setattr(docker_service_module, "_record_unmarked_recovery_stop", AsyncMock(return_value=True))
    monkeypatch.setattr(docker_service, "_retry_stopped_mark_in_background", Mock())
    docker_service.redis_service.set = AsyncMock(side_effect=ConnectionError("redis down") if mark_fails else None)
    docker_service.redis_service.delete = AsyncMock()
    restore = docker_service.restore_volume_mount_of_running_container(
        ssh_client=AsyncMock(),
        executor_info=_executor_without_host_key("executor-1"),
        private_key=private_key,
        container_name="pod_pod-1",
        container_id=container_id,
        pod_id="pod-1",
        local_volume_path=local_volume_path,
        default_extra={},
    )

    if expected == "cancelled":
        with pytest.raises(asyncio.CancelledError):
            await restore
    else:
        assert await restore is (expected == "restored")
    assert stop.await_count == int(expected != "restored")
    # remounted and stopped by the id the caller checked, never by a name another container can take
    target = container_id or "pod_pod-1"
    assert [c.kwargs["container_name"] for c in remount.await_args_list] in ([], [target])
    # parked by its id, the stop keeps that id; only the legacy call without one stops by the parked name
    stop_target = container_id or ("pod_pod-1__stopped" if mark_fails else "pod_pod-1")
    assert [c.args[1] for c in stop.await_args_list] in ([], [stop_target])
    # marked before the stop, so the next cycle starts it with its mount
    assert docker_service.redis_service.set.await_count == int(expected != "restored")
    # remounted: a mark from an earlier stop that did not take is cleared, so it never restarts a later provider stop
    assert docker_service.redis_service.delete.await_args_list == (
        [call("stopped_by_recovery:pod-1")] if expected == "restored" else []
    )


def test_model_cache_targets_never_link_the_hf_home_or_its_token():
    assert _resolve_model_cache_targets(
        "/root",
        home="/root",
        hf_home="/root/.cache/huggingface",
        hf_hub_cache="/root/.cache/huggingface",
    ) == [
        ("/root/.ollama/models/blobs", "ollama-blobs"),
        ("/root/.cache/huggingface/xet", "hf-xet"),
    ]


def _filler_executor_info(payload: ContainerCreateRequest) -> ExecutorSSHInfo:
    return ExecutorSSHInfo(
        uuid=payload.executor_id,
        address="127.0.0.1",
        port=8080,
        ssh_username="root",
        ssh_port=2200,
        python_path="/usr/bin/python",
        root_dir="/root/app",
        ssh_host_key=FAKE_SSH_HOST_KEY,
    )


_CUDA_IMAGE = "nvidia/cuda:12.8.0-cudnn-runtime-ubuntu24.04"


def _state(**overrides) -> ContainerStateSnapshot:
    base = dict(
        status="running", running=True, restarting=False, exit_code=0, restart_count=0, error=None, oom_killed=False
    )
    return ContainerStateSnapshot(**{**base, **overrides})


async def _create_with_volume_setup_exit(docker_service, monkeypatch, *, exit_status, state):
    monkeypatch.setattr(
        docker_service_module.settings, "VOLUME_MASTER_SECRET", "test-master-secret-32-chars-long!!"
    )
    ssh_client = _patch_create_container_happy_path(docker_service, monkeypatch)

    async def run(command, *_args, **_kwargs):
        if "(umask 077 && dd bs=1 " in command:
            return _make_ssh_command_result(exit_status=exit_status)
        return _make_ssh_command_result()

    ssh_client.run = AsyncMock(side_effect=run)
    ssh_client.create_process = create_process_answering_through(ssh_client.run)  # the host-bounded setup exec
    monkeypatch.setattr(docker_service, "_image_has_encrypted_volume_label", AsyncMock(return_value=True))
    inspect = AsyncMock(return_value=state)
    docker_service.rental_docker_client_factory.client.inspect_container_state = inspect
    cleanup = AsyncMock(return_value=False)
    monkeypatch.setattr(docker_service, "cleanup_failed_container_creation", cleanup)
    payload = ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        docker_image=_CUDA_IMAGE,
        user_public_keys=["ssh-ed25519 test-key"],
        gpu_uuids=["GPU-test"],
        cpu_count=1,
        memory_gb=1,
        volume_limit_gb=2,
        storage_limit_gb=1,
        is_sysbox=True,
        enable_volume_encryption=True,
        available_ports=[PayloadPortMapping(internal_port=20020, external_port=20020)],
        pod_mapping=[],
        active_container_names=[],
        active_volume_names=[],
    )

    result = await docker_service.create_container(
        payload=payload,
        executor_info=_filler_executor_info(payload),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )
    assert isinstance(result, FailedContainerRequest)
    cleanup.assert_awaited_once()
    assert cleanup.await_args.kwargs["container_name"] == f"pod_{payload.pod_id}"
    assert cleanup.await_args.kwargs["remove_volume"] is True
    return result, inspect


@pytest.mark.parametrize("exit_status", [90, 91, 92])
@pytest.mark.asyncio
async def test_a_failed_mount_in_the_volume_setup_exec_fails_the_encryption(
    docker_service, monkeypatch, exit_status
):
    result, inspect = await _create_with_volume_setup_exit(
        docker_service, monkeypatch, exit_status=exit_status, state=_state()
    )

    assert result.failure_step == "encrypted_volume_setup"
    assert result.volume_encryption_status == VolumeEncryptionStatus.FAILED
    inspect.assert_not_awaited()


@pytest.mark.real_egress_guard
@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["create", "start"])
@pytest.mark.parametrize("outcome", ["applied", "error", "raises", "bridge_gone_after_the_guard"])
async def test_a_pod_never_starts_on_a_bridge_without_the_egress_drop(docker_service, monkeypatch, path, outcome):
    # DAH-6737: the bridge exists and the host-locked egress guard ran before the first start, on create and on the
    # start that moves a stopped pod onto its own bridge; when the guard did not apply, nothing starts (fail closed)
    events: list = []

    async def guard(ssh, attempts=None, required_network_id=None):
        # gateway review at 129a43b: the pod's own bridge is required in the rules, so a template-only apply refuses
        events.append(("guard", required_network_id))
        if outcome == "raises":
            raise RuntimeError("inventory unknown")
        return {}, ("DOCKER-USER chain not found" if outcome == "error" else None)

    monkeypatch.setattr("services.task.checks.rental_egress_guard.apply_rental_egress_guard", guard)

    class Client:
        async def ensure_network(self, name):
            events.append(("ensure_network", name))
            return "guarded-id"

        # the SDK's own check (test_rental_docker_sdk): the bridge bound by the guarded ID is gone
        async def run_container(self, spec):
            events.append(("run_container", spec.network, spec.network_id))
            if outcome == "bridge_gone_after_the_guard":
                raise RentalPodBridgeGone("Docker network gone since its egress drop was applied")
            return "cid"

        async def start(self, *, container_name, network=None, network_id=None):
            events.append(("start", network, network_id))
            if outcome == "bridge_gone_after_the_guard":
                raise RentalPodBridgeGone("Docker network gone since its egress drop was applied")

        async def container_identity(self, *, container_name):
            return "cid@2026-11-19T00:00:00Z"

        async def inspect_container_state(self, *, container_name):
            return SimpleNamespace(running=False, restarting=False)

    net = rental_network_for("pod_a")
    docker_service._restore_mount_and_sshd_after_start = AsyncMock()
    docker_service._pod_start_exclusion = lambda *args: contextlib.nullcontext()
    if path == "create":
        spec = ContainerRunSpec(name="pod_a", image="img", network=net)
        bring_up = docker_service._run_rental_docker_create_attempts(
            docker_client=Client(),
            ssh_client=Mock(),
            run_spec=spec,
            container_name="pod_a",
            default_extra={},
            flatten_lease=None,
        )
    else:
        bring_up = docker_service._bring_up_existing_container(
            executor_info=Mock(uuid="exec-1"),
            private_key="private-key",
            docker_client=Client(),
            ssh_client=Mock(),
            container_name="pod_a",
            local_volume_path=None,
            pod_id="p",
            default_extra={},
        )
    started = (("run_container" if path == "create" else "start"), net, "guarded-id")
    if outcome == "applied":
        await bring_up
        # F-28: the pod is created on, or moved to, the ID the guard applied the drop to
        assert events == [("ensure_network", net), ("guard", "guarded-id"), started]
    elif outcome == "bridge_gone_after_the_guard":
        with pytest.raises(RentalPodBridgeGone):
            await bring_up
        assert events == [("ensure_network", net), ("guard", "guarded-id"), started]
        assert docker_service_module.is_host_fault_create_failure("docker_run", RentalPodBridgeGone("x"))
    else:
        with pytest.raises(docker_service_module.RentalEgressGuardRefused) as refused:
            await bring_up
        assert events == [("ensure_network", net), ("guard", "guarded-id")]
        # a host fault for a create: its failure handler holds the node until a rental probe passes on it
        assert docker_service_module.is_host_fault_create_failure("docker_run", refused.value)
    if path == "start":
        # finding 3: the edit's undo stamps no hold; its failure handler decides with the reply's code
        assert not [
            c for c in docker_service.redis_service.set.await_args_list if RENTAL_PROBE_FAILED_PREFIX in str(c.args[:1])
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "volume",
    [
        "/mnt",
        "/mnt/data/",
        "/lium-cipher",
        "/lium-cipher/x",
        "volume_pod:/mnt/data",
        "/data:/lium-cipher",
        "volume::/mnt",
        "volume::/lium-cipher",
        "//mnt",
        "//lium-cipher",
        "/./mnt",
        "/workspace/../mnt",
        "///lium-cipher/x/",
        "volume:://mnt",
    ],
)
async def test_create_refuses_a_reserved_volume_path_instead_of_moving_the_volume_to_root(
    docker_service, monkeypatch, volume
):
    # DAH-6579: the path was dropped and the encrypted volume made at /root while the pod showed encryption on
    _patch_create_container_happy_path(docker_service, monkeypatch)
    payload = ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        docker_image="daturaai/dlph:test",
        user_public_keys=["ssh-ed25519 test-key"],
        gpu_uuids=["GPU-test"],
        cpu_count=1,
        memory_gb=1,
        volume_limit_gb=2,
        storage_limit_gb=1,
        available_ports=[PayloadPortMapping(internal_port=20020, external_port=20020)],
        pod_mapping=[],
        active_container_names=[],
        active_volume_names=[],
        custom_options=CustomOptions(volumes=[volume]),
    )
    executor_info = ExecutorSSHInfo(
        uuid=payload.executor_id,
        address="127.0.0.1",
        port=8080,
        ssh_username="root",
        ssh_port=2200,
        python_path="/usr/bin/python",
        root_dir="/root/app",
        ssh_host_key=FAKE_SSH_HOST_KEY,
    )

    result = await docker_service.create_container(
        payload=payload, executor_info=executor_info, keypair=Mock(ss58_address="validator-hotkey"), private_key="k"
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "reserved_volume_path"
    assert "Use another folder, such as /workspace" in str(result.msg)
