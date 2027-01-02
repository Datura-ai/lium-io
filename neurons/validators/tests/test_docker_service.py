import asyncio
import re
import contextlib
import contextvars
import dataclasses
import json
from datetime import datetime
from pathlib import Path
import logging
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, Mock, MagicMock, call, patch
from uuid import uuid4, UUID

import asyncssh
from docker.errors import APIError
import pytest
import pytest_asyncio
from tenacity import Future, RetryError

from core.docker_utils import DockerCommand
import services.docker_service as docker_service_module
from ssh_channel_double import create_process_answering_through
from services.attestation_service import AttestationError
from services.image_flatten import (
    FLATTEN_NO_DISK_RENTER_SENTENCE,
    IMAGE_VOLUME_PATH_RENTER_SENTENCE,
    ImageFlattenNoDisk,
    ImageFlattenRefused,
)
import services.image_flatten as image_flatten_module
from services.container_cleanup import FREE_DISK_UNDER_DOCKER_ROOT
from services.cvm_quote_broker import DSTACK_GUEST_SOCKET_PATH, QUOTE_BROKER_SOCKET_PATH
from services.prerun_host_probe import IMAGE_CONFIG_MISSING, PrerunHostProbe
from services.docker_service import (
    CONTAINER_STOP_GRACE_SECONDS,
    FILLER_CONTAINER_STOP_GRACE_SECONDS,
    DockerService,
    NoUsableLoopbackPluginError,
    VolumeHostProbe,
    VolumeMinSizeError,
    _LIUM_CIPHER_MOUNT,
    _MODEL_CACHE_COMMAND_TIMEOUT_SECONDS,
    _MODEL_CACHE_ROOT,
    _build_gocryptfs_setup_and_mount_script,
    _build_model_cache_passthrough_script,
    _docker_root_dir_shell,
    _is_docker_container_removal_in_progress_error,
    _is_docker_read_timeout_error,
    _is_docker_volume_in_use_error,
    _parse_volume_size_to_bytes,
    _pod_volume_path,
    _resolve_model_cache_targets,
    _should_encrypt_local_volume,
    rental_volume_is_sparse,
)
from services.rental_docker_sdk import (
    START_COMMAND_WRAPPER_ENTRYPOINT,
    ContainerExecResult,
    ContainerImage,
    ContainerNameTakenOnRetry,
    ContainerRunSpec,
    ContainerStateSnapshot,
    DriverVolumeMount,
    RentalDockerOperationError,
    RentalDockerSdkClient,
    RentalPodBridgeGone,
    RentalDockerTransportNotReopened,
    VolumeFileMount,
    _wrap_error_message,
    build_gpu_docker_config,
    rental_network_for,
)
from payload_models.payloads import (
    AddSshPublicKeyRequest,
    BootstrapRestoreSpec,
    ContainerCreated,
    ContainerCreateRequest,
    CustomOptions,
    ContainerDeleteRequest,
    ContainerDeleted,
    ContainerStartRequest,
    ContainerStopRequest,
    ExternalVolumeInfo,
    FailedContainerErrorTypes,
    FailedContainerErrorCodes,
    FailedContainerRequest,
    PayloadPortMapping,
    ProfilerStepName,
    RemoveSshPublicKeysRequest,
    VolumeEncryptionStatus,
    WorkloadKind,
)
from datura.requests.miner_requests import ExecutorSSHInfo
from test_dah2740_edit_park_then_swap import _edit_payload, _run as _run_edit, _ssh_recording
from test_deploy_optimizations import _patch_happy
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
import redis.asyncio as aioredis
import redis.exceptions

from helpers import no_host_start_lock, shared_pod_start_stop_lock
from services.redis_service import RENTAL_PROBE_FAILED_PREFIX, RedisService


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


def ssh_client_answering_through_run(run: AsyncMock) -> Mock:
    # a bounded command opens its channel with create_process; asyncssh's run() bundles open and wait
    async def create_process(command: str):
        return Mock(wait=lambda: run(command), wait_closed=AsyncMock())

    return Mock(run=run, create_process=create_process)


# a container's "<Id>@<StartedAt>" as Docker reports it, and a failure recorded 5 s after that start
_RUN = "cid@2026-11-16T14:00:00.123456789Z"
_RECORDED_AT = "2026-11-16T14:00:05+00:00"


def _pending_record(identity=_RUN, plaintext_path=None):
    record = {"container_name": "pod_test", "identity": identity, "recorded_at": _RECORDED_AT}
    if plaintext_path is not None:
        record["plaintext_path"] = plaintext_path
    return json.dumps(record)


def _mount_reads(docker_service, monkeypatch, exit_status=2, fence_exit=0):
    """The host-side commands of a pending stop over a pinned policy: the mount read (0 mounted, 1 not, 2 no encrypted
    volume) and the fenced stop (0 stopped, recorded on the fake client like a Docker stop; 4 started again; 10 mounted)."""
    docker_service._prepare_known_hosts_policy = AsyncMock(return_value=Mock())
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    client = docker_service.rental_docker_client_factory.client

    async def host(connect, command, timeout):
        if "flock -n -x" not in command:  # the fence takes the host start lock first
            return _make_ssh_command_result(exit_status)
        if fence_exit == 0:
            client.stopped_containers.append(re.search(r"; id=(\S+);", command).group(1))
            client.running = False
        return _make_ssh_command_result(fence_exit)

    run = AsyncMock(side_effect=host)
    monkeypatch.setattr(docker_service_module, "_run_on_own_ssh_connection", run)
    return run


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
        self.image_name = "daturaai/pytorch:latest"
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

    async def image_runs_shell(self, *, image: str, runtime: str | None = None) -> bool:
        return True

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

    async def start(
        self, *, container_name: str, network: str | None = None, network_id: str | None = None, timeout: int | None = None
    ) -> None:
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

    async def container_image(self, *, container: str) -> ContainerImage:
        return ContainerImage(image_id="sha256:pod-image", image_name=self.image_name)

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


def create_mock_port_dict(
    ports: list[int],
    miner_hotkey: str,
    executor_id: UUID
) -> dict[int, dict]:
    """Helper to create mock port dictionary from list of ports."""
    return {
        port: {
            "miner_hotkey": miner_hotkey,
            "executor_id": executor_id,
            "internal_port": port,
            "external_port": port,
            "is_successful": True
        }
        for port in ports
    }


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


@pytest.fixture
def test_executor_id():
    """Fixture for test executor ID."""
    return str(uuid4())


@pytest.fixture
def test_miner_hotkey():
    """Fixture for test miner hotkey."""
    return "test_miner"


@pytest.mark.asyncio
async def test_generate_portMappings_exact_matches(docker_service, test_executor_id, test_miner_hotkey):
    """Test port mappings with exact docker_port == external_port matches."""
    docker_ports = [22, 20000, 20001]

    # Mock backend response with exact matches for all requested ports
    available_ports_raw = [
        PayloadPortMapping(internal_port=p, external_port=p, docker_port=None)
        for p in docker_ports
    ]

    # Act
    result = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, UUID(test_executor_id), docker_ports,
        available_ports_raw=available_ports_raw, pod_mapping_raw=[]
    )
    result = result[0]

    # Assert
    # Expect exact matches for all ports
    assert len(result) == 3
    assert (22, 22, 22) in result
    assert (20000, 20000, 20000) in result
    assert (20001, 20001, 20001) in result


@pytest.mark.asyncio
async def test_generate_portMappings_mixed_scenario(docker_service, test_executor_id, test_miner_hotkey):
    """Test port mappings with both exact matches and random selection."""
    docker_ports = [22, 20000, 20001]

    # Mock backend response: exact match for 22, random for others
    available_ports_raw = [
        PayloadPortMapping(internal_port=p, external_port=p, docker_port=None)
        for p in [22, 8080, 9090]
    ]

    # Act
    result = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, UUID(test_executor_id), docker_ports,
        available_ports_raw=available_ports_raw, pod_mapping_raw=[]
    )
    result = result[0]

    # Assert
    # Expect exact match for 22, random selection for others
    assert len(result) == 3
    assert (22, 22, 22) in result  # Exact match

    # Other docker ports should get random available ports from {8080, 9090}
    other_mappings = [m for m in result if m[0] != 22]
    assert len(other_mappings) == 2
    external_ports_used = {m[2] for m in other_mappings}
    assert external_ports_used.issubset({8080, 9090})


@pytest.mark.parametrize(
    "available_ports,expected_mappings,initial_port_count,enable_jupyter",
    [
        # Exact match with PREFERRED_POD_PORTS
        (
            [22, 20000, 20001],
            [(22, 22, 22), (20000, 20000, 20000), (20001, 20001, 20001)],
            None,
            False,
        ),
        # Simple available ports - SSH missing, gets max port
        (
            [20000, 20001, 20002],
            [(22, 20002, 20002), (20000, 20000, 20000), (20001, 20001, 20001)],
            None,
            False,
        ),
        # Available ports don't match PREFERRED_POD_PORTS - flexible mode assigns SSH to max port
        (
            [9000, 9001, 9002],
            [(22, 9002, 9002), (9000, 9000, 9000), (9001, 9001, 9001)],
            None,
            False,
        ),
        # many ports available, only 1 initial_port_count
        (
            [r for r in range(20000, 20100)],
            [(22, 20099, 20099), (20000, 20000, 20000)],
            1,
            False,
        ),
        # initial_port_count 0 - SSH only
        (
            [r for r in range(20000, 20100)],
            [(22, 20099, 20099)],
            0,
            False,
        ),
        # negative initial_port_count - unset, like None
        (
            [r for r in range(20000, 20100)],
            [(22, 20099, 20099)] + [(port, port, port) for port in range(20000, 20004)],
            -3,
            False,
        ),
        # many ports available, 50 initial_port_count
        (
            [r for r in range(20000, 20100)],
            [(22, 20099, 20099)] + [(port, port, port) for port in range(20000, 20050)],
            50,
            False,
        ),
        # case - we have a small amount of ports available, but big initial_port_count
        (
            [r for r in range(20000, 20005)],
            [(22, 20004, 20004)]  + [(port, port, port) for port in range(20000, 20004)],
            50,
            False,
        ),
        # enable_jupyter=True, 8888 available - exact match
        (
            [22, 8888, 20000, 20001],
            [(22, 22, 22), (8888, 8888, 8888), (20000, 20000, 20000), (20001, 20001, 20001)],
            None,
            True,
        ),
        # enable_jupyter=True, 8888 not available - SSH gets max, Jupyter gets next available
        (
            [9000, 9001, 9002, 9003],
            [(22, 9003, 9003), (8888, 9002, 9002), (9000, 9000, 9000), (9001, 9001, 9001)],
            None,
            True,
        ),
        # enable_jupyter=True with initial_port_count - SSH, Jupyter, then 2 more ports
        (
            [r for r in range(20000, 20100)],
            [(22, 20099, 20099), (8888, 20098, 20098), (20000, 20000, 20000), (20001, 20001, 20001)],
            2,
            True,
        ),
    ],
)
@pytest.mark.asyncio
async def test_flexible_mode_port_mappings(
    docker_service, test_executor_id, test_miner_hotkey, available_ports, expected_mappings, initial_port_count, enable_jupyter, monkeypatch
):
    """Test FLEXIBLE mode with various available port scenarios.

    In flexible mode (internal_ports=None):
    - If exact matches exist, use them
    - If no exact matches, docker_port = external_port from available set
    - SSH port (22) gets special handling: max port if not available
    - When enable_jupyter=True, Jupyter port (8888) is inserted at position 1
    """
    # Mock PREFERRED_POD_PORTS to a shorter list for easier testing
    monkeypatch.setattr("services.docker_service.PREFERRED_POD_PORTS", [20000, 20001, 20002, 20003])

    # Mock backend response
    available_ports_raw = [
        PayloadPortMapping(internal_port=p, external_port=p, docker_port=None)
        for p in available_ports
    ]

    # Act - internal_ports=None triggers flexible mode
    result = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, UUID(test_executor_id), None, initial_port_count,
        enable_jupyter=enable_jupyter, available_ports_raw=available_ports_raw, pod_mapping_raw=[]
    )
    result = result[0]

    # Assert
    assert len(result) == len(expected_mappings)
    assert set(result) == set(expected_mappings)


@pytest.mark.asyncio
async def test_no_exact_match_custom_ports_uses_random_selection(docker_service, test_executor_id, test_miner_hotkey):
    """Test random selection when no exact matches found with custom internal_ports."""
    custom_internal_ports = [8080, 8081, 8082]

    # Available ports don't match requested ports
    available_ports_raw = [
        PayloadPortMapping(internal_port=p, external_port=p, docker_port=None)
        for p in [9000, 9001, 9002]
    ]

    # Act
    result = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, UUID(test_executor_id), custom_internal_ports,
        available_ports_raw=available_ports_raw, pod_mapping_raw=[]
    )
    result = result[0]

    # Assert
    # Expect random selection: docker ports from custom list, external ports from available set
    assert len(result) == 3
    docker_ports_used = {m[0] for m in result}
    assert docker_ports_used == {8080, 8081, 22}

    external_ports_used = {m[2] for m in result}
    assert external_ports_used == {9000, 9001, 9002}
    possible_internal_ports = custom_internal_ports + [22]

    # Verify mapping structure
    for docker_port, internal_port, external_port in result:
        assert docker_port in possible_internal_ports
        assert external_port in {9000, 9001, 9002}
        assert internal_port == external_port


@pytest.mark.parametrize("initial_port_count,expected_length,expected_first_port,should_have_extra_ports", [
    # No initial count - returns all PREFERRED_POD_PORTS
    (None, 11, 22, False),
    (2, 2, 22, False),  # +1 for SSH port = 3 total
    (5, 5, 22, False),  # +1 for SSH port = 6 total
    # More than PREFERRED_POD_PORTS length - returns PREFERRED_POD_PORTS + extra
    (11, 11, 22, True),  # +1 for SSH port = 12 total, 1 extra port needed
    (15, 15, 22, True),  # +1 for SSH port = 16 total, 5 extra ports needed
])
def test_get_preferred_ports(
    docker_service,
    initial_port_count,
    expected_length,
    expected_first_port,
    should_have_extra_ports,
    monkeypatch
):
    """Test get_preferred_ports method with various initial_port_count scenarios.

    The method adds 1 to initial_port_count for SSH port and returns:
    - All PREFERRED_POD_PORTS if initial_port_count is None/0
    - Limited PREFERRED_POD_PORTS if initial_port_count < len(PREFERRED_POD_PORTS)
    - PREFERRED_POD_PORTS + extra ports if initial_port_count > len(PREFERRED_POD_PORTS)
    """
    # Arrange - Mock PREFERRED_POD_PORTS to a known list
    mock_preferred_ports = [22, 20000, 20001, 20002, 20003, 20004, 20005, 20006, 20007, 20008, 20009]
    monkeypatch.setattr("services.docker_service.PREFERRED_POD_PORTS", mock_preferred_ports)

    # Act
    result = docker_service._get_preferred_ports(initial_port_count)

    # Assert
    assert len(result) == expected_length
    assert len(set(result)) == len(result)  # each container port once
    assert result[0] == expected_first_port

    # Verify all ports are from PREFERRED_POD_PORTS or are extra sequential ports
    if should_have_extra_ports:
        # Check that first 11 ports are from PREFERRED_POD_PORTS
        assert result[:11] == mock_preferred_ports
        # Check that extra ports are sequential after max preferred port
        max_preferred = max(mock_preferred_ports)
        extra_ports = result[11:]
        for i, port in enumerate(extra_ports):
            assert port == max_preferred + 1 + i
    else:
        # All ports should be from PREFERRED_POD_PORTS
        for port in result:
            assert port in mock_preferred_ports


@pytest.mark.parametrize(
    "enable_jupyter,internal_ports,available_ports,expected_jupyter_in_mappings,jupyter_port_position",
    [
        # Scenario 1: enable_jupyter=True, STRICT mode, 8888 available (exact match)
        (True, [22, 8080, 8888], [22, 8080, 8888, 9000], True, 1),
        # Scenario 2: enable_jupyter=True, STRICT mode, 8888 not available (random assignment)
        (True, [22, 8080, 8888], [22, 8080, 9000, 9100], True, 1),
        # Scenario 3: enable_jupyter=True, FLEXIBLE mode, 8888 available
        (True, None, [22, 8888, 20000, 20001], True, 1),
        # Scenario 4: enable_jupyter=True, FLEXIBLE mode, 8888 not available
        (True, None, [9000, 9001, 9002, 9003], True, 1),
        # Scenario 5: enable_jupyter=False, should not include jupyter port
        (False, [22, 8080, 9000], [22, 8080, 9000], False, None),
    ],
)
@pytest.mark.asyncio
async def test_enable_jupyter_feature(
    docker_service,
    test_executor_id,
    test_miner_hotkey,
    enable_jupyter,
    internal_ports,
    available_ports,
    expected_jupyter_in_mappings,
    jupyter_port_position,
    monkeypatch,
):
    """Test enable_jupyter feature in various scenarios.

    Covers:
    - STRICT mode (with internal_ports): jupyter port 8888 inserted at position 1
    - FLEXIBLE mode (without internal_ports): jupyter port 8888 inserted at position 1
    - Disabled jupyter: no jupyter port in mappings, jupyter_port_map is None
    """
    # Arrange
    monkeypatch.setattr("services.docker_service.PREFERRED_POD_PORTS", [20000, 20001, 20002, 20003])
    available_ports_raw = [
        PayloadPortMapping(internal_port=p, external_port=p, docker_port=None)
        for p in available_ports
    ]

    # Act
    mappings, jupyter_port_map = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, UUID(test_executor_id), internal_ports,
        enable_jupyter=enable_jupyter, available_ports_raw=available_ports_raw, pod_mapping_raw=[]
    )

    # Assert
    # SSH port should always be first
    assert mappings[0][0] == 22

    if expected_jupyter_in_mappings:
        # Jupyter port should be at specified position
        assert mappings[jupyter_port_position][0] == 8888
        # Jupyter port map should be returned
        assert jupyter_port_map is not None
        assert jupyter_port_map[0] == 8888
        assert jupyter_port_map[1] in available_ports
    else:
        # Jupyter port should not be in mappings
        jupyter_ports = [m for m in mappings if m[0] == 8888]
        assert len(jupyter_ports) == 0
        # Jupyter port map should be None
        assert jupyter_port_map is None


@pytest.mark.asyncio
async def test_generate_portMappings_does_not_leak_ports_into_the_next_rent(
    docker_service, test_executor_id, test_miner_hotkey, monkeypatch
):
    # Arrange: a fresh copy of the real list, so a failure here cannot leak into other tests
    preferred_ports = list(docker_service_module.PREFERRED_POD_PORTS)
    monkeypatch.setattr("services.docker_service.PREFERRED_POD_PORTS", preferred_ports)
    available_ports_raw = [
        PayloadPortMapping(internal_port=p, external_port=p, docker_port=None) for p in range(20000, 20100)
    ]
    await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, UUID(test_executor_id),
        initial_port_count=None, enable_jupyter=True,
        available_ports_raw=available_ports_raw, pod_mapping_raw=[],
    )

    # Act
    mappings, jupyter_port_map = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, UUID(test_executor_id),
        initial_port_count=10, enable_jupyter=False,
        available_ports_raw=available_ports_raw, pod_mapping_raw=[],
    )

    # Assert
    assert [docker_port for docker_port, _, _ in mappings] == [22, *range(20000, 20010)]
    assert jupyter_port_map is None
    assert preferred_ports == list(range(20000, 20010))


@pytest.mark.asyncio
async def test_pod_mapping_reuse(docker_service, test_executor_id, test_miner_hotkey):
    """Test that existing pod mappings are reused when pod_id is provided."""
    pod_id = uuid4()

    # Existing pod mappings for ports 22, 8080, 8081 (with docker_port set)
    pod_mapping_raw = [
        PayloadPortMapping(internal_port=20000, external_port=20000, docker_port=22),
        PayloadPortMapping(internal_port=20001, external_port=20001, docker_port=8080),
        PayloadPortMapping(internal_port=20002, external_port=20002, docker_port=8081),
    ]

    # Available ports (not used in this test since we have pod_mapping)
    available_ports_raw = [
        PayloadPortMapping(internal_port=p, external_port=p, docker_port=None)
        for p in [9000, 9001, 9002]
    ]

    # Act - request same ports that are in pod_mapping
    requested_ports = [22, 8080, 8081]
    result, _ = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, pod_id, requested_ports,
        available_ports_raw=available_ports_raw, pod_mapping_raw=pod_mapping_raw
    )

    # Assert - should reuse existing pod mappings
    assert len(result) == 3
    # Check that we got the exact mappings from pod_mapping
    assert (22, 20000, 20000) in result
    assert (8080, 20001, 20001) in result
    assert (8081, 20002, 20002) in result


@pytest.mark.asyncio
async def test_pod_mapping_reuse_no_duplicate_external_port(docker_service, test_executor_id, test_miner_hotkey):
    """DAH-2068: new user-defined port must not steal an external_port already reused from pod_mapping.

    Reproduces the production failure where edit_pod=true and a new container port
    (e.g. 8091) was not in pod_mapping.  Before the fix, random.choice(available_ports)
    could return an external_port that was also reused by a pod_mapping entry, producing
    two mappings with the same internal_port and a Docker "port is already allocated" error.
    """
    pod_id = uuid4()

    # Existing pod has ssh→40040 and data ports 40001-40009 already mapped.
    pod_mapping_raw = [
        PayloadPortMapping(internal_port=40040, external_port=40040, docker_port=22),
        *[
            PayloadPortMapping(internal_port=p, external_port=p, docker_port=p)
            for p in range(40001, 40010)
        ],
    ]

    # Backend returns the pod's own external ports as available (excluded from busy_set).
    available_ports_raw = [
        PayloadPortMapping(internal_port=p, external_port=p, docker_port=None)
        for p in range(40001, 40041)  # 40001-40040
    ]

    # User edits the pod and adds container port 8091 (new, not in old mapping).
    requested_ports = [22, 8091, *range(40001, 40010)]
    result, _ = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, pod_id, requested_ports,
        available_ports_raw=available_ports_raw, pod_mapping_raw=pod_mapping_raw
    )

    assert result, "expected non-empty port mappings"

    # No two mappings may share the same external_port (index 2 of each tuple).
    external_ports = [m[2] for m in result]
    assert len(external_ports) == len(set(external_ports)), (
        f"duplicate external_ports in mappings: {result}"
    )

    # SSH must keep its original external_port.
    ssh_mapping = next((m for m in result if m[0] == 22), None)
    assert ssh_mapping is not None
    assert ssh_mapping[2] == 40040


def _offered(ports):
    return [PayloadPortMapping(internal_port=p, external_port=p, docker_port=None) for p in ports]


@pytest.mark.asyncio
async def test_min_port_count_validation(docker_service, test_executor_id, test_miner_hotkey):
    """DAH-3698: no free port means no pod; a Jupyter pod needs a second one."""
    result, jupyter_map = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, UUID(test_executor_id), [22, 8080, 8081],
        available_ports_raw=[], pod_mapping_raw=[]
    )
    assert (result, jupyter_map) == ([], None)

    result, jupyter_map = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, UUID(test_executor_id),
        enable_jupyter=True, available_ports_raw=_offered([9000]), pod_mapping_raw=[]
    )
    assert (result, jupyter_map) == ([], None)


@pytest.mark.asyncio
async def test_one_port_split_pod_gets_only_ssh(docker_service, test_executor_id, test_miner_hotkey):
    """DAH-3698: a 1-GPU split offered one port is created with SSH on it, not refused for a 3-port floor."""
    result, jupyter_map = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, uuid4(), initial_port_count=None,
        available_ports_raw=_offered([40001]), pod_mapping_raw=[]
    )
    assert result == [(22, 40001, 40001)]
    assert jupyter_map is None


@pytest.mark.asyncio
async def test_two_port_jupyter_pod(docker_service, test_executor_id, test_miner_hotkey):
    result, jupyter_map = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, uuid4(), enable_jupyter=True,
        available_ports_raw=_offered([40001, 40002]), pod_mapping_raw=[]
    )
    assert [m[0] for m in result] == [22, 8888]
    assert {m[2] for m in result} == {40001, 40002}
    assert jupyter_map == (8888, next(m[2] for m in result if m[0] == 8888))


@pytest.mark.asyncio
async def test_full_node_pod_still_takes_every_preferred_port(docker_service, test_executor_id, test_miner_hotkey):
    """An older platform offering a full node's ports: unchanged, SSH plus the 10 preferred ports."""
    result, _ = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, uuid4(),
        available_ports_raw=_offered(range(20000, 20040)), pod_mapping_raw=[]
    )
    assert [m[0] for m in result] == [22, *range(20000, 20010)]
    assert len({m[2] for m in result}) == 11


@pytest.mark.asyncio
async def test_split_pods_never_share_an_external_port(docker_service, test_executor_id, test_miner_hotkey):
    """Collisions: each 1-port split pod takes the one port it was offered; a port another pod holds is never offered,
    and a port the offer lists twice maps once."""
    taken = set()
    for port in range(40001, 40009):  # 8x1 node, 8 ports, one per split
        result, _ = await docker_service.generate_portMappings(
            test_miner_hotkey, test_executor_id, uuid4(),
            available_ports_raw=_offered([port, port]), pod_mapping_raw=[]
        )
        assert result == [(22, port, port)]
        taken.add(port)
    assert len(taken) == 8

@pytest.mark.asyncio
async def test_reserve_ports_with_backend_data(docker_service, test_executor_id, test_miner_hotkey):
    """Test port mapping with backend data."""
    # Available ports with different external port numbers
    available_ports_raw = [
        PayloadPortMapping(internal_port=20000, external_port=20000, docker_port=None),
        PayloadPortMapping(internal_port=20001, external_port=20001, docker_port=None),
        PayloadPortMapping(internal_port=20002, external_port=20002, docker_port=None),
    ]

    pod_id = uuid4()

    # Act
    result, _ = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, pod_id, [22, 8080, 8081],
        available_ports_raw=available_ports_raw, pod_mapping_raw=[]
    )

    # Assert
    assert len(result) == 3
    # Verify we got appropriate mappings
    docker_ports_used = {m[0] for m in result}
    assert 22 in docker_ports_used  # SSH port should be included
    external_ports_used = {m[2] for m in result}
    assert external_ports_used.issubset({20000, 20001, 20002})


@pytest.mark.asyncio
async def test_generate_portMappings_offsets_filler_custom_external_port(
    docker_service,
    test_executor_id,
    test_miner_hotkey,
):
    available_ports_raw = [
        PayloadPortMapping(internal_port=p, external_port=p, docker_port=None)
        for p in range(20000, 20026)
    ]

    result, _ = await docker_service.generate_portMappings(
        test_miner_hotkey,
        test_executor_id,
        UUID(test_executor_id),
        [20000],
        available_ports_raw=available_ports_raw,
        pod_mapping_raw=[],
        workload_kind=WorkloadKind.FILLER,
    )

    assert (20000, 20020, 20020) in result
    assert (20000, 20000, 20000) not in result


@pytest.mark.asyncio
async def test_pod_mapping_partial_reuse(docker_service, test_executor_id, test_miner_hotkey):
    """Test that some ports are reused from pod_mapping and some are allocated from available."""
    pod_id = uuid4()

    # Existing pod mappings only for port 22
    pod_mapping_raw = [
        PayloadPortMapping(internal_port=20000, external_port=20000, docker_port=22),
    ]

    # Available ports for the rest
    available_ports_raw = [
        PayloadPortMapping(internal_port=p, external_port=p, docker_port=None)
        for p in [8080, 8081, 9000]
    ]

    # Act - request ports: 22 (in pod_mapping), 8080, 8081 (from available)
    requested_ports = [22, 8080, 8081]
    result, _ = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, pod_id, requested_ports,
        available_ports_raw=available_ports_raw, pod_mapping_raw=pod_mapping_raw
    )

    # Assert
    assert len(result) == 3
    # Port 22 should be reused from pod_mapping
    assert (22, 20000, 20000) in result
    # Ports 8080 and 8081 should be allocated from available
    assert (8080, 8080, 8080) in result
    assert (8081, 8081, 8081) in result


# =============================================================================
# Tests for _convert_payload_ports and backend data flow
# =============================================================================


@pytest.mark.asyncio
async def test_generate_portMappings_uses_backend_data(docker_service, test_executor_id, test_miner_hotkey):
    """Test backend data is used when provided."""
    available_raw = [PayloadPortMapping(internal_port=p, external_port=p, docker_port=None) for p in [22, 8080, 8081]]

    result, _ = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, uuid4(), [22, 8080, 8081],
        available_ports_raw=available_raw, pod_mapping_raw=[],
    )

    assert set(result) == {(22, 22, 22), (8080, 8080, 8080), (8081, 8081, 8081)}


@pytest.mark.asyncio
async def test_generate_portMappings_without_backend_data(docker_service, test_executor_id, test_miner_hotkey):
    """Test behavior when backend data is None - should return empty."""
    result, _ = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, uuid4(), [22, 8080, 8081],
        available_ports_raw=None, pod_mapping_raw=None
    )

    # Without backend data, should return empty
    assert result == []


@pytest.mark.asyncio
async def test_generate_portMappings_with_backend_pod_mapping(docker_service, test_executor_id, test_miner_hotkey):
    """Test pod mappings from backend are applied correctly."""
    available_raw = [PayloadPortMapping(internal_port=p, external_port=p, docker_port=None) for p in [9000, 9001]]
    pod_raw = [PayloadPortMapping(internal_port=20000, external_port=20000, docker_port=22)]

    result, _ = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, uuid4(), [22, 8080, 8081],
        available_ports_raw=available_raw, pod_mapping_raw=pod_raw,
    )

    assert len(result) == 3
    assert (22, 20000, 20000) in result  # from backend pod_mapping


# =============================================================================
# Tests for clean_existing_containers
# =============================================================================


def _make_ssh_run_result(stdout: str):
    """Helper to create a mock SSH run result."""
    mock_result = Mock()
    mock_result.stdout = stdout
    return mock_result


class DummySSHConnectionManager:
    def __init__(self, ssh_client):
        self.ssh_client = ssh_client

    async def __aenter__(self):
        return self.ssh_client

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return None


@pytest.fixture
def retry_ssh_mock(monkeypatch):
    """Mock retry_ssh_command to capture SSH commands without executing."""
    import services.docker_service as ds_module
    mock = AsyncMock()
    monkeypatch.setattr(ds_module, "retry_ssh_command", mock)
    return mock


def _make_ssh_command_result(exit_status: int = 0, stdout: str = "", stderr: str = ""):
    result = Mock()
    result.exit_status = exit_status
    result.stdout = stdout
    result.stderr = stderr
    return result


def _make_retry_error(exc: Exception) -> RetryError:
    future = Future(1)
    future.set_exception(exc)
    return RetryError(future)


def test_docker_container_removal_in_progress_detection_covers_docker_py_api_error():
    exc = APIError(
        "409 Client Error for http+docker://ssh/v1.52/containers/pod_stuck: "
        'Conflict ("removal of container pod_stuck is already in progress")'
    )
    wrapped = RentalDockerOperationError(_wrap_error_message("Docker SDK remove container failed", exc))

    assert _is_docker_container_removal_in_progress_error(exc)
    assert _is_docker_container_removal_in_progress_error(wrapped)
    assert _is_docker_container_removal_in_progress_error(_make_retry_error(exc))
    assert _is_docker_container_removal_in_progress_error(_make_retry_error(wrapped))
    assert not _is_docker_container_removal_in_progress_error(
        APIError(
            "409 Client Error for http+docker://ssh/v1.52/containers/pod_stuck: "
            'Conflict ("container name is already in use")'
        )
    )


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


def _patch_delete_container_connect(docker_service, monkeypatch, retry_ssh_mock):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result())
    monkeypatch.setattr(
        docker_service_module.asyncssh,
        "connect",
        Mock(return_value=DummySSHConnectionManager(ssh_client)),
    )
    monkeypatch.setattr(docker_service_module.asyncssh, "import_private_key", Mock())
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))

    docker_service.ssh_service.decrypt_payload = Mock(return_value="private-key")
    docker_service.redis_service.remove_rented_machine = AsyncMock()
    retry_ssh_mock.return_value = None

    return ssh_client


@pytest.mark.asyncio
async def test_delete_filler_container_treats_missing_container_as_deleted(
    docker_service,
    monkeypatch,
):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result())
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(return_value=DummySSHConnectionManager(ssh_client)),
    )
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock())
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))

    docker_service.ssh_service.decrypt_payload = Mock(return_value="private-key")
    docker_service.redis_service.remove_rented_machine = AsyncMock()
    docker_service.rental_docker_client_factory.client.remove_error = Exception(
        "Error response from daemon: No such container: filler_missing"
    )

    payload = ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.FILLER,
        container_name="filler_missing",
        local_volume="volume_missing",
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
    keypair = Mock(ss58_address="validator-hotkey")

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted",
    )

    assert isinstance(result, ContainerDeleted)
    assert result.pod_id == payload.pod_id
    assert docker_service.rental_docker_client_factory.client.removed_containers == [
        {
            "container_name": payload.container_name,
            "force": True,
            "remove_volumes": True,
        }
    ]
    assert docker_service.rental_docker_client_factory.client.removed_pod_images == 1
    assert docker_service.rental_docker_client_factory.client.removed_volumes == [
        {"volume_name": payload.local_volume, "force": False}
    ]
    docker_service.redis_service.remove_rented_machine.assert_awaited_once_with(
        executor_info,
        payload.container_name,
    )


@pytest.mark.asyncio
async def test_delete_customer_rental_treats_missing_container_as_deleted(
    docker_service,
    monkeypatch,
):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result())
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(return_value=DummySSHConnectionManager(ssh_client)),
    )
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock())
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))

    docker_service.ssh_service.decrypt_payload = Mock(return_value="private-key")
    docker_service.redis_service.remove_rented_machine = AsyncMock()
    docker_service.redis_service.get_rented_machine = AsyncMock(return_value=None)
    docker_service.rental_docker_client_factory.client.remove_error = Exception(
        "Docker SDK remove container failed: 404 Client Error: Not Found "
        '("No such container: pod_missing")'
    )

    payload = ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        container_name="pod_missing",
        local_volume="volume_missing",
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
    keypair = Mock(ss58_address="validator-hotkey")

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted",
    )

    assert isinstance(result, ContainerDeleted)
    assert result.pod_id == payload.pod_id
    assert docker_service.rental_docker_client_factory.client.removed_pod_images == 1
    assert docker_service.rental_docker_client_factory.client.removed_volumes == [
        {"volume_name": payload.local_volume, "force": False}
    ]
    docker_service.redis_service.remove_rented_machine.assert_awaited_once_with(
        executor_info,
        payload.container_name,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        "Error response from daemon: internal error\nerror: no such object: qa_other",
        "Error response from daemon: No such container: qa_target0",
    ],
)
async def test_delete_keeps_the_removal_error_when_docker_names_another_container_missing(
    docker_service, monkeypatch, error
):
    """lio#2704 review: a daemon error plus a missing-object line about another container was read as "already
    absent", so a failed removal reported the pod deleted. Only a line naming this exact container means gone."""
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result())
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(return_value=DummySSHConnectionManager(ssh_client)),
    )
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock())
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))

    docker_service.ssh_service.decrypt_payload = Mock(return_value="private-key")
    docker_service.redis_service.remove_rented_machine = AsyncMock()
    docker_service.redis_service.get_rented_machine = AsyncMock(return_value=None)
    docker_service.rental_docker_client_factory.client.remove_error = RuntimeError(error)

    payload = ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        container_name="qa_target",
        local_volume="volume_qa_target",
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

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert not isinstance(result, ContainerDeleted)
    docker_service.redis_service.remove_rented_machine.assert_not_awaited()


@pytest.mark.asyncio
async def test_delete_container_stops_gracefully_before_forced_removal(
    docker_service,
    monkeypatch,
):
    # Arrange: healthy teardown path (DAH-2364 — SIGTERM grace before force removal)
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result())
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(return_value=DummySSHConnectionManager(ssh_client)),
    )
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock())
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))

    docker_service.ssh_service.decrypt_payload = Mock(return_value="private-key")
    docker_service.redis_service.remove_rented_machine = AsyncMock()

    payload = ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        container_name="pod_graceful",
        local_volume="volume_graceful",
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

    docker_service.redis_service.release_pending_pod_ports = AsyncMock()
    # Act
    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    # Assert: graceful stop with the grace window happened, then the forced removal
    assert isinstance(result, ContainerDeleted)
    docker_service.redis_service.release_pending_pod_ports.assert_awaited_once_with(str(payload.executor_id), str(payload.pod_id))
    client = docker_service.rental_docker_client_factory.client
    assert client.container_call_order == [
        ("stop", payload.container_name),
        ("remove", payload.container_name),
    ]
    assert client.stop_grace_seconds_calls == [CONTAINER_STOP_GRACE_SECONDS]
    assert client.removed_containers == [
        {
            "container_name": payload.container_name,
            "force": True,
            "remove_volumes": True,
        }
    ]


@pytest.mark.asyncio
async def test_delete_container_stop_failure_still_removes(
    docker_service,
    monkeypatch,
):
    # Arrange: the graceful stop fails (e.g. wedged runtime) — removal must proceed
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result())
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(return_value=DummySSHConnectionManager(ssh_client)),
    )
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock())
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))

    docker_service.ssh_service.decrypt_payload = Mock(return_value="private-key")
    docker_service.redis_service.remove_rented_machine = AsyncMock()
    docker_service.rental_docker_client_factory.client.stop_error = Exception(
        "Docker SDK stop failed: 500 Server Error"
    )

    payload = ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        container_name="pod_stop_fails",
        local_volume="volume_stop_fails",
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

    # Act
    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    # Assert: stop failure is swallowed, forced removal still runs and succeeds
    assert isinstance(result, ContainerDeleted)
    client = docker_service.rental_docker_client_factory.client
    assert client.stopped_containers == [payload.container_name]
    assert client.removed_containers == [
        {
            "container_name": payload.container_name,
            "force": True,
            "remove_volumes": True,
        }
    ]


@pytest.mark.asyncio
async def test_delete_filler_stops_with_reduced_grace(
    docker_service,
    monkeypatch,
):
    # Arrange: FILLER teardown races the backend's FILLER_STOP_WAIT_TIMEOUT_SECONDS budget,
    # so it gets a shorter grace window than a customer rental — but still a graceful stop
    # so a well-behaved filler exits cleanly and avoids the containerd/sysbox wedge
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result())
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(return_value=DummySSHConnectionManager(ssh_client)),
    )
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock())
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))

    restore_filler_power = AsyncMock(return_value=0)
    monkeypatch.setattr(
        "services.docker_service.restore_filler_pod_gpu_power_limits",
        restore_filler_power,
    )

    docker_service.ssh_service.decrypt_payload = Mock(return_value="private-key")
    docker_service.redis_service.remove_rented_machine = AsyncMock()

    payload = ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.FILLER,
        container_name="filler_no_grace",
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

    # Act
    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    # Assert: graceful stop with the reduced filler grace window, then the forced removal
    assert isinstance(result, ContainerDeleted)
    client = docker_service.rental_docker_client_factory.client
    assert client.container_call_order == [
        ("stop", payload.container_name),
        ("remove", payload.container_name),
    ]
    assert client.stop_grace_seconds_calls == [FILLER_CONTAINER_STOP_GRACE_SECONDS]
    assert FILLER_CONTAINER_STOP_GRACE_SECONDS < CONTAINER_STOP_GRACE_SECONDS
    # DAH-2356 still restores the filler's GPU power caps after the graceful stop
    restore_filler_power.assert_awaited_once()
    assert restore_filler_power.await_args.args[2] == payload.pod_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("removal_fails", "stopped"), [(True, False), (True, True), (False, False), (False, True)]
)
async def test_delete_filler_restores_cap_claim_only_when_removal_fails(
    docker_service,
    monkeypatch,
    removal_fails,
    stopped,
):
    # Review (#1583): the claim is cleared before the stop; only if the graceful stop and the
    # forced removal both fail may the filler still run with our cap, so only then it goes back.
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result())
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(return_value=DummySSHConnectionManager(ssh_client)),
    )
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock())
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr(
        "services.docker_service.restore_filler_pod_gpu_power_limits", AsyncMock(return_value=0)
    )
    clear_claims = AsyncMock(return_value={"GPU-a": 280})
    monkeypatch.setattr("services.docker_service.clear_filler_pod_applied_caps", clear_claims)
    restore_claims = AsyncMock()
    monkeypatch.setattr("services.docker_service.restore_filler_pod_applied_caps", restore_claims)
    monkeypatch.setattr(docker_service, "_stop_container_gracefully", AsyncMock(return_value=stopped))
    if removal_fails:
        monkeypatch.setattr(
            docker_service, "_force_remove_or_kill", AsyncMock(side_effect=RuntimeError("remove failed"))
        )
    docker_service.ssh_service.decrypt_payload = Mock(return_value="private-key")
    docker_service.redis_service.remove_rented_machine = AsyncMock()

    payload = ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.FILLER,
        container_name="filler_claim",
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

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, ContainerDeleted) is not removal_fails
    if removal_fails and not stopped:
        restore_claims.assert_awaited_once()
        assert restore_claims.await_args.args[1] == {"GPU-a": 280}
    else:
        restore_claims.assert_not_awaited()
    # Review (#1924): once the container is gone the claim is cleared again
    assert clear_claims.await_count == (1 if removal_fails else 2)


@pytest.mark.asyncio
async def test_delete_container_redis_failures_still_deleted(
    docker_service,
    retry_ssh_mock,
    monkeypatch,
):
    # Arrange: redis is down — rented-machine cleanup and the inspector lookup both raise;
    # the container is already removed, so the undeploy must still succeed (DAH-2345)
    _patch_delete_container_connect(docker_service, monkeypatch, retry_ssh_mock)
    docker_service.redis_service.remove_rented_machine = AsyncMock(
        side_effect=Exception("redis down")
    )
    monkeypatch.setattr(
        docker_service,
        "_has_rented_containers",
        AsyncMock(side_effect=Exception("redis down")),
    )

    payload = ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        container_name="pod_redis_down",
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

    # Act
    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    # Assert: both failures are non-fatal, container removal happened, undeploy succeeded
    assert isinstance(result, ContainerDeleted)
    client = docker_service.rental_docker_client_factory.client
    assert client.removed_containers == [
        {
            "container_name": payload.container_name,
            "force": True,
            "remove_volumes": True,
        }
    ]


@pytest.mark.asyncio
async def test_delete_container_removal_in_progress_returns_soft_failure(
    docker_service,
    monkeypatch,
):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result())
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(return_value=DummySSHConnectionManager(ssh_client)),
    )
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock())
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))

    docker_service.ssh_service.decrypt_payload = Mock(return_value="private-key")
    docker_service.redis_service.remove_rented_machine = AsyncMock()
    remove_error = (
        "Docker SDK remove container failed: 409 Client Error: Conflict "
        '("removal of container pod_stuck is already in progress")'
    )
    docker_service.rental_docker_client_factory.client.remove_error = Exception(remove_error)

    payload = ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        container_name="pod_stuck",
        local_volume="volume_stuck",
    )
    executor_info = _delete_container_executor_info(payload.executor_id)
    keypair = Mock(ss58_address="validator-hotkey")

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.error_type == FailedContainerErrorTypes.ContainerDeletionFailed
    assert result.error_code == FailedContainerErrorCodes.DeletionInProgress
    assert result.msg == remove_error
    assert docker_service.rental_docker_client_factory.client.removed_pod_images == 0
    assert docker_service.rental_docker_client_factory.client.removed_volumes == []
    docker_service.redis_service.remove_rented_machine.assert_not_awaited()


def _delete_container_executor_info(executor_id: str) -> ExecutorSSHInfo:
    return ExecutorSSHInfo(
        uuid=executor_id,
        address="127.0.0.1",
        port=8080,
        ssh_username="root",
        ssh_port=2200,
        python_path="/usr/bin/python",
        root_dir="/root/app",
        ssh_host_key=FAKE_SSH_HOST_KEY,
    )


@pytest.mark.asyncio
async def test_delete_container_volume_read_timeout_still_deleted(
    docker_service,
    monkeypatch,
):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result())
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(return_value=DummySSHConnectionManager(ssh_client)),
    )
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock())
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))

    docker_service.ssh_service.decrypt_payload = Mock(return_value="private-key")
    docker_service.redis_service.remove_rented_machine = AsyncMock()
    docker_service.rental_docker_client_factory.client.remove_volume_error = Exception(
        "Docker SDK remove volume failed: HTTPConnectionPool: Read timed out (read timeout=60)"
    )

    payload = ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        container_name="pod_slow_volume",
        local_volume="volume_slow",
    )
    executor_info = _delete_container_executor_info(payload.executor_id)
    keypair = Mock(ss58_address="validator-hotkey")

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted",
    )

    assert isinstance(result, ContainerDeleted)
    assert result.pod_id == payload.pod_id
    # container was removed; the volume timeout must not fail the undeploy
    assert docker_service.rental_docker_client_factory.client.removed_containers == [
        {
            "container_name": payload.container_name,
            "force": True,
            "remove_volumes": True,
        }
    ]
    docker_service.redis_service.remove_rented_machine.assert_awaited_once_with(
        executor_info,
        payload.container_name,
    )


@pytest.mark.asyncio
async def test_delete_container_missing_volume_still_deleted(
    docker_service,
    monkeypatch,
):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result())
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(return_value=DummySSHConnectionManager(ssh_client)),
    )
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock())
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))

    docker_service.ssh_service.decrypt_payload = Mock(return_value="private-key")
    docker_service.redis_service.remove_rented_machine = AsyncMock()
    docker_service.rental_docker_client_factory.client.remove_volume_error = Exception(
        "Docker SDK remove volume failed: 404 Client Error: Not Found "
        '("No such volume: volume_gone")'
    )

    payload = ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        container_name="pod_retry",
        local_volume="volume_gone",
    )
    executor_info = _delete_container_executor_info(payload.executor_id)
    keypair = Mock(ss58_address="validator-hotkey")

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted",
    )

    assert isinstance(result, ContainerDeleted)
    docker_service.redis_service.remove_rented_machine.assert_awaited_once_with(
        executor_info,
        payload.container_name,
    )


@pytest.mark.asyncio
async def test_delete_container_image_removal_failure_still_deleted(
    docker_service,
    monkeypatch,
):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result())
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(return_value=DummySSHConnectionManager(ssh_client)),
    )
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock())
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))

    docker_service.ssh_service.decrypt_payload = Mock(return_value="private-key")
    docker_service.redis_service.remove_rented_machine = AsyncMock()
    docker_service.rental_docker_client_factory.client.remove_image_error = Exception(
        "Docker SDK remove image failed: 500 Server Error"
    )

    payload = ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        container_name="pod_prune_fail",
        local_volume="volume_ok",
    )
    executor_info = _delete_container_executor_info(payload.executor_id)
    keypair = Mock(ss58_address="validator-hotkey")

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted",
    )

    assert isinstance(result, ContainerDeleted)
    # the image removal ran (and raised); the local volume is removed too
    assert docker_service.rental_docker_client_factory.client.removed_pod_images == 1
    assert docker_service.rental_docker_client_factory.client.removed_volumes == [
        {"volume_name": payload.local_volume, "force": False}
    ]
    docker_service.redis_service.remove_rented_machine.assert_awaited_once_with(
        executor_info,
        payload.container_name,
    )


DIGEST_IMAGE = "ghcr.io/org/app@sha256:abc"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("image_name", "disk", "driver", "refusal", "removed"),
    [
        # a disk is (free GB, used GB)
        (DIGEST_IMAGE, (101, 900), "overlay2", None, 0),
        (DIGEST_IMAGE, (99, 100), "overlay2", None, 1),
        (DIGEST_IMAGE, (900, 9000), "overlay2", None, 1),  # 91 % of used + free, 90 % of the total with reserved blocks
        (DIGEST_IMAGE, None, "overlay2", None, 1),  # the disk cannot be read
        (DIGEST_IMAGE, (900, 900), "overlayfs", None, 0),
        (DIGEST_IMAGE, (900, 900), "overlayfs", "containerd root is not on Docker's data-root filesystem", 1),
        (DIGEST_IMAGE, (900, 900), "native", None, 1),  # a snapshotter whose directory nothing checks
        ("daturaai/pytorch:latest", (900, 900), "overlay2", None, 1),
    ],
)
async def test_delete_container_keeps_a_digest_image_only_while_the_disk_has_room(
    docker_service, monkeypatch, image_name, disk, driver, refusal, removed
):
    client = docker_service.rental_docker_client_factory.client
    client.image_name = image_name
    volumes_gone_at_check = []

    async def run(command, *args, **kwargs):
        if command == "/usr/bin/docker info --format '{{.Driver}}'":
            volumes_gone_at_check.append(len(client.removed_volumes))
            return _make_ssh_command_result(stdout=f"{driver}\n")
        if command != FREE_DISK_UNDER_DOCKER_ROOT or disk is None:
            return _make_ssh_command_result()
        free, used = (gb * 1024**3 for gb in disk)
        return _make_ssh_command_result(
            stdout=f"Filesystem 1B-blocks Used Available Capacity Mounted\n/dev/sda {10000 * 1024**3} {used} {free} 1% /hostfs"
        )

    monkeypatch.setattr("services.docker_service.containerd_store_refusal", AsyncMock(return_value=refusal))
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(return_value=DummySSHConnectionManager(AsyncMock(run=AsyncMock(side_effect=run)))),
    )
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock())
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    docker_service.ssh_service.decrypt_payload = Mock(return_value="private-key")
    docker_service.redis_service.remove_rented_machine = AsyncMock()

    payload = ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        container_name="pod_digest",
        local_volume="volume_digest",
    )
    result = await docker_service.delete_container(
        payload=payload,
        executor_info=_delete_container_executor_info(payload.executor_id),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, ContainerDeleted)
    assert client.removed_pod_images == removed
    # measured once the pod's volume is gone, and only for a digest image
    assert volumes_gone_at_check == ([1] if "@" in image_name else [])


@pytest.mark.asyncio
async def test_delete_container_remove_container_error_fails_undeploy(
    docker_service,
    monkeypatch,
):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result())
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(return_value=DummySSHConnectionManager(ssh_client)),
    )
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock())
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))

    docker_service.ssh_service.decrypt_payload = Mock(return_value="private-key")
    docker_service.redis_service.remove_rented_machine = AsyncMock()
    docker_service.rental_docker_client_factory.client.remove_error = Exception(
        "Docker SDK remove container failed: 500 Server Error: daemon exploded"
    )

    payload = ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        container_name="pod_stuck",
        local_volume="volume_stuck",
    )
    executor_info = _delete_container_executor_info(payload.executor_id)
    keypair = Mock(ss58_address="validator-hotkey")

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.error_type == FailedContainerErrorTypes.ContainerDeletionFailed
    assert "500 Server Error: daemon exploded" in result.msg
    docker_service.redis_service.remove_rented_machine.assert_not_awaited()


# DAH-3467: the remove's reply outlives the SDK's 60 s read timeout. dockerd has the request; the
# validator asks it what happened instead of failing the delete.
_REMOVE_READ_TIMEOUT_TEXT = (
    "Docker SDK remove container failed: SSHConnectionPool(host='localhost', port=None): "
    "Read timed out. (read timeout=60)"
)


def _remove_read_timeout_error() -> RentalDockerOperationError:
    # the shape RentalDockerSdkClient._call_api produces: our error wrapping requests' ReadTimeout
    from requests.exceptions import ReadTimeout

    cause = ReadTimeout("SSHConnectionPool(host='localhost', port=None): Read timed out. (read timeout=60)")
    error = RentalDockerOperationError(_wrap_error_message("Docker SDK remove container failed", cause))
    error.__cause__ = cause
    return error


def _arm_delete_after_remove_read_timeout(docker_service, monkeypatch, retry_ssh_mock, statuses):
    _patch_delete_container_connect(docker_service, monkeypatch, retry_ssh_mock)
    monkeypatch.setattr(docker_service_module, "REMOVE_CONFIRM_POLL_SECONDS", 0)
    monkeypatch.setattr(docker_service_module, "REMOVE_CONFIRM_TIMEOUT_SECONDS", 0.05)
    client = docker_service.rental_docker_client_factory.client
    client.remove_error = _remove_read_timeout_error()
    client.container_statuses = list(statuses)
    payload = ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        container_name="pod_slow_rm",
        local_volume="volume_slow_rm",
    )
    return client, payload, _delete_container_executor_info(payload.executor_id)


@pytest.mark.asyncio
async def test_delete_container_remove_read_timeout_then_gone_is_deleted(
    docker_service, monkeypatch, retry_ssh_mock
):
    client, payload, executor_info = _arm_delete_after_remove_read_timeout(
        docker_service, monkeypatch, retry_ssh_mock, statuses=[None]
    )

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, ContainerDeleted)
    assert result.pod_id == payload.pod_id
    assert client.inspected_containers == [payload.container_name]
    # the teardown after the removal still runs: image removal, the local volume, the redis rental record
    assert client.removed_pod_images == 1
    assert client.removed_volumes == [{"volume_name": payload.local_volume, "force": False}]
    docker_service.redis_service.remove_rented_machine.assert_awaited_once_with(
        executor_info, payload.container_name
    )


@pytest.mark.asyncio
async def test_delete_container_remove_read_timeout_polls_while_removing_then_gone(
    docker_service, monkeypatch, retry_ssh_mock
):
    client, payload, executor_info = _arm_delete_after_remove_read_timeout(
        docker_service, monkeypatch, retry_ssh_mock, statuses=["removing", "removing", None]
    )
    monkeypatch.setattr(docker_service_module, "REMOVE_CONFIRM_TIMEOUT_SECONDS", 5)

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, ContainerDeleted)
    assert client.inspected_containers == [payload.container_name] * 3


@pytest.mark.asyncio
async def test_delete_container_remove_read_timeout_still_removing_reports_in_progress(
    docker_service, monkeypatch, retry_ssh_mock
):
    client, payload, executor_info = _arm_delete_after_remove_read_timeout(
        docker_service, monkeypatch, retry_ssh_mock, statuses=["removing"]
    )

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.error_type == FailedContainerErrorTypes.ContainerDeletionFailed
    assert result.error_code == FailedContainerErrorCodes.DeletionInProgress
    assert "Read timed out" in result.msg and "still 'removing'" in result.msg
    assert len(client.inspected_containers) >= 2  # kept asking until the confirm window ran out
    # nothing after the removal ran: the container is not known to be gone
    assert client.removed_pod_images == 0
    assert client.removed_volumes == []
    docker_service.redis_service.remove_rented_machine.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["exited", "running", "dead"])
async def test_delete_container_remove_read_timeout_with_container_present_fails_undeploy(
    docker_service, monkeypatch, retry_ssh_mock, status
):
    client, payload, executor_info = _arm_delete_after_remove_read_timeout(
        docker_service, monkeypatch, retry_ssh_mock, statuses=[status]
    )

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.error_type == FailedContainerErrorTypes.ContainerDeletionFailed
    assert result.error_code == FailedContainerErrorCodes.UnknownError
    assert "Read timed out" in result.msg
    assert client.inspected_containers == [payload.container_name]
    docker_service.redis_service.remove_rented_machine.assert_not_awaited()


@pytest.mark.asyncio
async def test_delete_container_remove_read_timeout_with_failing_inspect_fails_undeploy(
    docker_service, monkeypatch, retry_ssh_mock
):
    client, payload, executor_info = _arm_delete_after_remove_read_timeout(
        docker_service,
        monkeypatch,
        retry_ssh_mock,
        statuses=[RentalDockerOperationError("Docker SDK inspect container failed: 500 Server Error")],
    )

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.error_code == FailedContainerErrorCodes.UnknownError
    assert "Read timed out" in result.msg
    assert client.inspected_containers == [payload.container_name]
    docker_service.redis_service.remove_rented_machine.assert_not_awaited()


@pytest.mark.asyncio
async def test_delete_container_remove_read_timeout_with_hung_inspect_fails_undeploy(
    docker_service, monkeypatch, retry_ssh_mock
):
    client, payload, executor_info = _arm_delete_after_remove_read_timeout(
        docker_service, monkeypatch, retry_ssh_mock, statuses=[None]
    )
    monkeypatch.setattr(docker_service_module, "REMOVE_CONFIRM_INSPECT_TIMEOUT_SECONDS", 0.01)

    async def hung_inspect(*, container_name: str):
        client.inspected_containers.append(container_name)
        await asyncio.sleep(1)
        return None

    client.container_status = hung_inspect

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.error_code == FailedContainerErrorCodes.UnknownError
    assert "Read timed out" in result.msg
    assert client.inspected_containers == [payload.container_name]
    docker_service.redis_service.remove_rented_machine.assert_not_awaited()


@pytest.mark.asyncio
async def test_delete_container_remove_read_timeout_with_stateless_inspect_fails_undeploy(
    docker_service, monkeypatch, retry_ssh_mock
):
    # dockerd knows the name but the inspect body carries no State.Status: not proof of anything
    client, payload, executor_info = _arm_delete_after_remove_read_timeout(
        docker_service, monkeypatch, retry_ssh_mock, statuses=[""]
    )

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.error_code == FailedContainerErrorCodes.UnknownError
    assert "Read timed out" in result.msg
    assert client.inspected_containers == [payload.container_name]
    docker_service.redis_service.remove_rented_machine.assert_not_awaited()


@pytest.mark.asyncio
async def test_delete_container_remove_connect_timeout_is_not_confirmed(
    docker_service, monkeypatch, retry_ssh_mock
):
    # a CONNECT timeout never reached dockerd: no inspect, the delete fails as before
    client, payload, executor_info = _arm_delete_after_remove_read_timeout(
        docker_service, monkeypatch, retry_ssh_mock, statuses=[None]
    )
    from requests.exceptions import ConnectTimeout

    cause = ConnectTimeout(
        "SSHConnectionPool(host='localhost', port=None): Connection to localhost timed out. "
        "(connect timeout=60)"
    )
    client.remove_error = RentalDockerOperationError(
        _wrap_error_message("Docker SDK remove container failed", cause)
    )
    client.remove_error.__cause__ = cause

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.error_code == FailedContainerErrorCodes.UnknownError
    assert client.inspected_containers == []


def _volume_in_use_error(volume_name: str) -> RentalDockerOperationError:
    # dockerd's 409 on `volume rm`, wrapped the way RentalDockerSdkClient._call_api does
    cause = APIError(
        f"409 Client Error for http+docker://ssh/v1.52/volumes/{volume_name}: "
        f'Conflict ("remove {volume_name}: volume is in use - [9f1c2d3e4a5b]")'
    )
    error = RentalDockerOperationError(_wrap_error_message("Docker SDK remove volume failed", cause))
    error.__cause__ = cause
    return error


def _arm_volume_retry_timing(monkeypatch, attempts: int = 3):
    monkeypatch.setattr(docker_service_module, "REMOVE_CONFIRM_VOLUME_ATTEMPTS", attempts)
    monkeypatch.setattr(docker_service_module, "REMOVE_CONFIRM_VOLUME_RETRY_SECONDS", 0)


@pytest.mark.asyncio
async def test_delete_container_remove_read_timeout_then_gone_retries_a_volume_still_in_use(
    docker_service, monkeypatch, retry_ssh_mock
):
    """Regression: the inspect 404 came before dockerd released the container's named-volume
    reference, `volume rm` answered "volume is in use", the best-effort step swallowed it and the
    pod closed on our success with the volume left on the executor. Now that answer is retried on
    this path and the delete succeeds once the reference is gone."""
    client, payload, executor_info = _arm_delete_after_remove_read_timeout(
        docker_service, monkeypatch, retry_ssh_mock, statuses=[None]
    )
    _arm_volume_retry_timing(monkeypatch)
    client.remove_volume_errors = [
        _volume_in_use_error(payload.local_volume),
        _volume_in_use_error(payload.local_volume),
        None,
    ]

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, ContainerDeleted)
    assert client.removed_volumes == [{"volume_name": payload.local_volume, "force": False}] * 3
    docker_service.redis_service.remove_rented_machine.assert_awaited_once_with(
        executor_info, payload.container_name
    )


@pytest.mark.asyncio
async def test_delete_container_remove_read_timeout_then_gone_with_volume_still_in_use_stays_best_effort_once_retries_run_out(
    docker_service, monkeypatch, retry_ssh_mock
):
    """Regression (review round 4): the retries run out while dockerd still holds the volume. The
    delete used to answer DeletionInProgress here; the backend counts that answer against its three
    delete attempts (POD_DELETE_MAX_ATTEMPTS) and, still held on the third, gives up into the penalty
    path for a node whose container was gone. The exhausted volume is now the best-effort failure any
    other volume error is: logged, the volume left on the host, ContainerDeleted, the redis rental
    record removed, no marker left for a re-ask that is not coming."""
    client, payload, executor_info = _arm_delete_after_remove_read_timeout(
        docker_service, monkeypatch, retry_ssh_mock, statuses=[None]
    )
    _arm_volume_retry_timing(monkeypatch, attempts=2)
    client.remove_volume_error = _volume_in_use_error(payload.local_volume)

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, ContainerDeleted)
    assert result.pod_id == payload.pod_id
    assert client.removed_volumes == [{"volume_name": payload.local_volume, "force": False}] * 2
    assert client.removed_pod_images == 1
    assert not docker_service_module.pending_deletions.is_pending(payload.pod_id)
    docker_service.redis_service.remove_rented_machine.assert_awaited_once_with(
        executor_info, payload.container_name
    )


@pytest.mark.asyncio
async def test_delete_container_remove_read_timeout_then_gone_with_external_volume_still_in_use_stays_best_effort(
    docker_service, monkeypatch, retry_ssh_mock
):
    # the external volume takes the same retry; its s3fs plugin is removed only after a successful
    # `volume rm`, so a volume given up leaves the plugin as the pre-DAH-3467 best-effort step did,
    # and the delete completes
    client, payload, executor_info = _arm_delete_after_remove_read_timeout(
        docker_service, monkeypatch, retry_ssh_mock, statuses=[None]
    )
    payload.local_volume = None
    payload.external_volume = "volume_slow_rm_ext"
    _arm_volume_retry_timing(monkeypatch, attempts=2)
    client.remove_volume_error = _volume_in_use_error(payload.external_volume)
    plugin_removal = AsyncMock()
    monkeypatch.setattr(docker_service, "remove_s3fs_volume_plugin", plugin_removal)

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, ContainerDeleted)
    assert client.removed_volumes == [{"volume_name": payload.external_volume, "force": False}] * 2
    plugin_removal.assert_not_awaited()
    docker_service.redis_service.remove_rented_machine.assert_awaited_once()


@pytest.mark.asyncio
async def test_delete_container_volume_in_use_after_a_plain_remove_stays_best_effort(
    docker_service, monkeypatch, retry_ssh_mock
):
    """The retry belongs to the confirmed-by-inspect path only: after a remove that answered in
    time, "volume is in use" is the best-effort failure it always was (one attempt, ContainerDeleted)."""
    _patch_delete_container_connect(docker_service, monkeypatch, retry_ssh_mock)
    _arm_volume_retry_timing(monkeypatch)
    client = docker_service.rental_docker_client_factory.client
    payload = ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        container_name="pod_plain_rm",
        local_volume="volume_plain_rm",
    )
    client.remove_volume_error = _volume_in_use_error(payload.local_volume)
    executor_info = _delete_container_executor_info(payload.executor_id)

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, ContainerDeleted)
    assert len(client.removed_volumes) == 1
    docker_service.redis_service.remove_rented_machine.assert_awaited_once()


@pytest.mark.asyncio
async def test_delete_container_remove_read_timeout_then_gone_other_volume_error_stays_best_effort(
    docker_service, monkeypatch, retry_ssh_mock
):
    # on the confirmed-by-inspect path too, only "volume is in use" is retried: a 404 on the volume
    # is one attempt and the delete succeeds as before
    client, payload, executor_info = _arm_delete_after_remove_read_timeout(
        docker_service, monkeypatch, retry_ssh_mock, statuses=[None]
    )
    _arm_volume_retry_timing(monkeypatch)
    client.remove_volume_error = Exception(
        'Docker SDK remove volume failed: 404 Client Error: Not Found ("No such volume: volume_slow_rm")'
    )

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, ContainerDeleted)
    assert len(client.removed_volumes) == 1


def _container_absent_error(container_name: str) -> Exception:
    return Exception(
        "Docker SDK remove container failed: 404 Client Error: Not Found "
        f'("No such container: {container_name}")'
    )


async def _delete(docker_service, payload, executor_info):
    return await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )


async def _delete_answered_in_progress(docker_service, monkeypatch, retry_ssh_mock):
    """Round 1 of a delete that answers DeletionInProgress: the container is still 'removing' after
    the read timeout (the one path that answers it since review round 4). Returns the fake client,
    the payload and the executor for the backend's re-ask."""
    client, payload, executor_info = _arm_delete_after_remove_read_timeout(
        docker_service, monkeypatch, retry_ssh_mock, statuses=["removing"]
    )
    _arm_volume_retry_timing(monkeypatch, attempts=2)

    first = await _delete(docker_service, payload, executor_info)

    assert isinstance(first, FailedContainerRequest)
    assert first.error_code == FailedContainerErrorCodes.DeletionInProgress
    assert docker_service_module.pending_deletions.is_pending(payload.pod_id)
    # the re-ask: dockerd has finished with the container, only the volume may still be held
    client.remove_error = _container_absent_error(payload.container_name)
    client.remove_volume_error = None
    client.container_statuses = []
    client.inspected_containers.clear()
    client.removed_volumes.clear()
    return client, payload, executor_info


@pytest.mark.asyncio
async def test_delete_re_asked_after_in_progress_retries_a_volume_still_in_use_then_gives_it_up(
    docker_service, monkeypatch, retry_ssh_mock
):
    """Regression (review round 3): the backend's re-ask after DeletionInProgress finds the
    container already absent, which is not the inspect-confirmed path, so "volume is in use" got the
    one best-effort attempt and the pod closed over a volume dockerd was about to release. The pod's
    marker keeps the volume cleanup on the retried path across delete requests; a volume still held
    after the retries is given up (round 4), the delete completes and the marker is cleared."""
    client, payload, executor_info = await _delete_answered_in_progress(
        docker_service, monkeypatch, retry_ssh_mock
    )
    client.remove_volume_error = _volume_in_use_error(payload.local_volume)

    result = await _delete(docker_service, payload, executor_info)

    assert isinstance(result, ContainerDeleted)
    assert client.removed_volumes == [{"volume_name": payload.local_volume, "force": False}] * 2
    assert client.inspected_containers == []  # an absent container needs no inspect
    assert not docker_service_module.pending_deletions.is_pending(payload.pod_id)
    docker_service.redis_service.remove_rented_machine.assert_awaited_once()


@pytest.mark.asyncio
async def test_delete_re_asked_after_in_progress_completes_once_the_volume_is_gone(
    docker_service, monkeypatch, retry_ssh_mock
):
    # the re-ask finds the container absent and the volume released on the second try:
    # ContainerDeleted, the redis rental record goes, and the marker is cleared
    client, payload, executor_info = await _delete_answered_in_progress(
        docker_service, monkeypatch, retry_ssh_mock
    )
    client.remove_volume_errors = [_volume_in_use_error(payload.local_volume), None]

    result = await _delete(docker_service, payload, executor_info)

    assert isinstance(result, ContainerDeleted)
    assert result.pod_id == payload.pod_id
    assert client.removed_volumes == [{"volume_name": payload.local_volume, "force": False}] * 2
    assert not docker_service_module.pending_deletions.is_pending(payload.pod_id)
    docker_service.redis_service.remove_rented_machine.assert_awaited_once_with(
        executor_info, payload.container_name
    )


@pytest.mark.asyncio
async def test_delete_of_an_absent_container_without_a_pending_deletion_stays_best_effort(
    docker_service, monkeypatch, retry_ssh_mock
):
    # no earlier DeletionInProgress for this pod (DAH-2345: the container was removed by failed-create
    # cleanup): an absent container plus "volume is in use" is the one-attempt best-effort it always was
    _patch_delete_container_connect(docker_service, monkeypatch, retry_ssh_mock)
    _arm_volume_retry_timing(monkeypatch, attempts=2)
    client = docker_service.rental_docker_client_factory.client
    payload = ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        container_name="pod_absent",
        local_volume="volume_absent",
    )
    client.remove_error = _container_absent_error(payload.container_name)
    client.remove_volume_error = _volume_in_use_error(payload.local_volume)

    result = await _delete(docker_service, payload, _delete_container_executor_info(payload.executor_id))

    assert isinstance(result, ContainerDeleted)
    assert len(client.removed_volumes) == 1
    assert not docker_service_module.pending_deletions.is_pending(payload.pod_id)


def test_pending_deletions_expire_after_the_ttl_and_a_new_mark_restarts_it():
    """Regression (review round 4): the marker set never evicted, so a pod the backend gave up on, or
    a rental-probe pod (a fresh id per run, never re-asked), stayed in it for the life of the process.
    A marker is gone PENDING_DELETION_TTL_SECONDS after it was set; marking again restarts the clock."""
    now = [1000.0]
    registry = docker_service_module._PendingDeletionRegistry(clock=lambda: now[0])
    ttl = docker_service_module.PENDING_DELETION_TTL_SECONDS

    registry.mark("pod-a")
    now[0] += ttl - 1
    assert registry.is_pending("pod-a")
    registry.mark("pod-a")  # the re-ask answered in progress again: a fresh marker
    now[0] += ttl - 1
    assert registry.is_pending("pod-a")
    now[0] += 2
    assert not registry.is_pending("pod-a")
    assert len(registry) == 0


def test_pending_deletions_do_not_accumulate_probe_pods():
    # sixty probe runs, each answering in progress once and never re-asked: after the TTL none is left,
    # and a clear on an expired or unknown id is a no-op
    now = [0.0]
    registry = docker_service_module._PendingDeletionRegistry(clock=lambda: now[0])
    for i in range(60):
        registry.mark(f"probe-{i}")
        now[0] += 360.0  # one probe every 6 min
    # 3600 s TTL over 360 s steps: only the last ten marks are younger than the TTL
    assert len(registry) == 10
    now[0] += docker_service_module.PENDING_DELETION_TTL_SECONDS
    assert len(registry) == 0
    registry.clear("probe-0")
    assert not registry.is_pending("probe-0")


def _arm_filler_delete_in_progress(
    docker_service, monkeypatch, retry_ssh_mock, how: str, kind: WorkloadKind = WorkloadKind.FILLER
):
    ssh_client = _patch_delete_container_connect(docker_service, monkeypatch, retry_ssh_mock)
    monkeypatch.setattr(docker_service_module, "REMOVE_CONFIRM_POLL_SECONDS", 0)
    monkeypatch.setattr(docker_service_module, "REMOVE_CONFIRM_TIMEOUT_SECONDS", 0.05)
    client = docker_service.rental_docker_client_factory.client
    if how == "read_timeout_still_removing":
        client.remove_error = _remove_read_timeout_error()
        client.container_statuses = ["removing"]
    else:  # dockerd's 409 "removal already in progress"
        client.remove_error = APIError(
            "409 Client Error for http+docker://ssh/v1.52/containers/filler_slow: "
            'Conflict ("removal of container filler_slow is already in progress")'
        )
    payload = ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=kind,
        container_name="filler_slow",
    )
    sweep = AsyncMock()
    monkeypatch.setattr(docker_service_module, "_sweep_wedged_gpus_after_teardown", sweep)
    return ssh_client, sweep, payload, _delete_container_executor_info(payload.executor_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["read_timeout_still_removing", "removal_already_in_progress"])
async def test_delete_filler_answering_deletion_in_progress_sweeps_wedged_gpus_first(
    docker_service, monkeypatch, retry_ssh_mock, how
):
    """Regression: a filler's read-timed-out remove used to raise, and the failed-remove path swept
    the wedged GPUs before propagating (DAH-2427). Answering DeletionInProgress instead returned
    without the sweep, so a wedged card outlived the answer while the backend kept retrying. The
    sweep now runs before either in-progress answer."""
    ssh_client, sweep, payload, executor_info = _arm_filler_delete_in_progress(
        docker_service, monkeypatch, retry_ssh_mock, how
    )

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.error_code == FailedContainerErrorCodes.DeletionInProgress
    sweep.assert_awaited_once()
    assert sweep.await_args.args[0] is ssh_client
    docker_service.redis_service.remove_rented_machine.assert_not_awaited()


@pytest.mark.asyncio
async def test_delete_customer_rental_answering_deletion_in_progress_does_not_sweep(
    docker_service, monkeypatch, retry_ssh_mock
):
    # the sweep is the filler teardown's (DAH-2427); a customer rental's in-progress answer stays as it was
    _, sweep, payload, executor_info = _arm_filler_delete_in_progress(
        docker_service, monkeypatch, retry_ssh_mock, "read_timeout_still_removing",
        kind=WorkloadKind.CUSTOMER_RENTAL,
    )

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert result.error_code == FailedContainerErrorCodes.DeletionInProgress
    sweep.assert_not_awaited()


def test_docker_volume_in_use_detection():
    assert _is_docker_volume_in_use_error(_volume_in_use_error("volume_x"))
    assert _is_docker_volume_in_use_error(_make_retry_error(_volume_in_use_error("volume_x")))
    assert not _is_docker_volume_in_use_error(
        Exception('Docker SDK remove volume failed: 404 Client Error: Not Found ("No such volume: v")')
    )
    assert not _is_docker_volume_in_use_error(Exception(_REMOVE_READ_TIMEOUT_TEXT))


def test_docker_read_timeout_detection_matches_the_wrapped_sdk_error_and_the_prod_text():
    assert _is_docker_read_timeout_error(_remove_read_timeout_error())
    assert _is_docker_read_timeout_error(Exception(_REMOVE_READ_TIMEOUT_TEXT))
    assert _is_docker_read_timeout_error(_make_retry_error(Exception(_REMOVE_READ_TIMEOUT_TEXT)))
    assert not _is_docker_read_timeout_error(
        Exception("Docker SDK remove container failed: Connection to localhost timed out. (connect timeout=60)")
    )
    from requests.exceptions import ConnectTimeout

    connect_timeout = RentalDockerOperationError("Docker SDK remove container failed: connect")
    connect_timeout.__cause__ = ConnectTimeout("Connection to localhost timed out. (connect timeout=60)")
    assert not _is_docker_read_timeout_error(connect_timeout)
    assert not _is_docker_read_timeout_error(
        Exception("Docker SDK remove container failed: 500 Server Error: daemon exploded")
    )


@pytest.mark.asyncio
async def test_inspector_lifecycle_command_quotes_executor_paths(docker_service):
    # the model refuses such a path from a node; the command quotes it all the same
    executor_info = ExecutorSSHInfo.model_construct(
        uuid="exec-1",
        address="127.0.0.1",
        port=8080,
        ssh_username="root",
        ssh_port=2200,
        python_path="/usr/bin/python3",
        root_dir="/root/app dir",
    )

    start_command = docker_service._build_inspector_collector_command(
        executor_info,
        "start",
    )
    stop_command = docker_service._build_inspector_collector_command(
        executor_info,
        "stop",
    )

    # the validator's own script and interpreter run; the executor's reported paths select nothing
    for command in (start_command, stop_command):
        assert "/usr/bin/python3" not in command and "/root/app dir" not in command
    assert start_command.endswith(
        "nohup /root/app/.venv/bin/python -E -s \"$d\"/inspector_executor.py --start-collector >/dev/null 2>&1 &"
    )
    assert stop_command.endswith(
        '/root/app/.venv/bin/python -E -s "$d"/inspector_executor.py --stop-collector'
    )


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


def _patch_delete_container_connect(docker_service, monkeypatch, retry_ssh_mock):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result())
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(return_value=DummySSHConnectionManager(ssh_client)),
    )
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock())
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    docker_service.ssh_service.decrypt_payload = Mock(return_value="private-key")
    docker_service.redis_service.remove_rented_machine = AsyncMock()
    retry_ssh_mock.return_value = None
    return ssh_client


@pytest.mark.asyncio
async def test_create_customer_rental_starts_inspector_collector(docker_service, monkeypatch):
    ssh_client = _patch_create_container_happy_path(docker_service, monkeypatch)
    lifecycle_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "_run_inspector_collector_lifecycle", lifecycle_spy)
    memory_guard_spy = AsyncMock(return_value={"set": [], "failed": []})
    monkeypatch.setattr("services.docker_service.apply_host_memory_guard", memory_guard_spy)
    guard_calls_at_docker_run: list[int] = []
    real_docker_run = docker_service._run_rental_docker_create_with_port_retry

    async def docker_run(**kwargs):
        guard_calls_at_docker_run.append(memory_guard_spy.await_count)
        return await real_docker_run(**kwargs)

    monkeypatch.setattr(docker_service, "_run_rental_docker_create_with_port_retry", docker_run)

    pod_id = str(uuid4())
    payload = ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=pod_id,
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

    ssh_session = RecordingSSHConnectionManager(ssh_client)
    # the create's session is the first dial; any later dial (the rules read's own connection) is a connection of its own
    dials = iter([ssh_session])
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(side_effect=lambda *a, **k: next(dials, None) or RecordingSSHConnectionManager(ssh_client)),
    )

    result = await docker_service.create_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    # the host memory guard is on the host before docker run starts the pod, on the create's session
    assert guard_calls_at_docker_run == [1]
    assert memory_guard_spy.await_args.args[0] is ssh_client
    # the reply does not wait for the collector or the session close: both come after the return
    lifecycle_spy.assert_not_awaited()
    assert ssh_session.closed is False
    await _drain_create_steps_after_reply(payload)
    lifecycle_spy.assert_awaited_once()
    memory_guard_spy.assert_awaited_once()
    assert ssh_session.closed is True
    assert lifecycle_spy.await_args.kwargs["action"] == "start"
    assert lifecycle_spy.await_args.kwargs["ssh_client"] is ssh_client
    assert lifecycle_spy.await_args.kwargs["executor_info"] == executor_info
    assert lifecycle_spy.await_args.kwargs["default_extra"]["container_name"] == f"pod_{pod_id}"
    inspector_step = next(
        p for p in result.profilers if p.name == ProfilerStepName.INSPECTOR_START_AFTER_REPLY
    )
    assert inspector_step.skipped is False
    # its time is outside the create's window, so no duration rather than a fake 0
    assert inspector_step.duration is None
    assert all(p.name != ProfilerStepName.INSPECTOR_START for p in result.profilers)


def test_only_rules_read_back_missing_tag_the_rental_egress_step():
    # PR review (DAH-6855): the probe holds no verdict on this tag alone; a refused rental network keeps none
    from datura.rental_egress import RULES_MISSING_STEP_DETAIL
    from services.docker_service import _RentalEgressRulesMissing, failure_step_detail

    missing = _RentalEgressRulesMissing("the node's rental network isolation is not in place")
    assert failure_step_detail(missing, "rental_egress") == RULES_MISSING_STEP_DETAIL
    network_refused = RentalDockerOperationError("Docker SDK rental network check failed")
    assert failure_step_detail(network_refused, "rental_egress") != RULES_MISSING_STEP_DETAIL


@pytest.mark.asyncio
@pytest.mark.parametrize("stall", ["dial", "command"])
async def test_an_unanswered_rental_egress_read_never_holds_up_the_create(docker_service, monkeypatch, stall):
    # PR review (DAH-6855): the create's rules read runs on its own connection under one deadline, aborted when
    # it fires, so an unanswered dial or command leaves the create's own session free for the rest and the cleanup
    from datura.rental_egress import RENTAL_EGRESS_CAPABILITY

    ssh_client = _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "_run_inspector_collector_lifecycle", AsyncMock())
    monkeypatch.setattr(
        "services.docker_service.apply_host_memory_guard", AsyncMock(return_value={"set": [], "failed": []})
    )

    class Capable:
        def __init__(self, keypair, **kwargs):
            pass

        async def advertised(self, executor_info):
            return Mock(capabilities={RENTAL_EGRESS_CAPABILITY})

        async def apply_rental_egress(self, executor_info, miner_hotkey):
            return await applied()

    applied = AsyncMock(return_value=True)
    monkeypatch.setattr(docker_service_module, "ExecutorApiClient", Capable)
    monkeypatch.setattr(docker_service_module, "HELPER_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(docker_service_module, "_OWN_SSH_CONNECTION_MARGIN_SEC", 0)
    read_connection = Mock(aborted=False)

    async def never_answers(*args, **kwargs):
        await asyncio.Event().wait()

    read_connection.run = never_answers
    read_connection.abort = lambda: setattr(read_connection, "aborted", True)

    @contextlib.asynccontextmanager
    async def own_connection(*args):
        if stall == "dial":
            await never_answers()
        yield read_connection

    monkeypatch.setattr(docker_service_module, "_connect_own_ssh", own_connection)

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

    result = await asyncio.wait_for(
        docker_service.create_container(
            payload=payload, executor_info=executor_info, keypair=Mock(ss58_address="validator-hotkey"),
            private_key="encrypted",
        ),
        10,
    )
    await _drain_create_steps_after_reply(payload)

    applied.assert_awaited_once()  # the create reached the rules read
    assert getattr(result, "error_type", None) is None and result.pod_id == payload.pod_id  # the create went on
    assert read_connection.aborted is (stall == "command")
    # the read never went on the create's own connection
    assert not [c for c in ssh_client.run.await_args_list if "$IPT -S" in str(c)]


@pytest.mark.asyncio
@pytest.mark.real_first_rules_read
async def test_a_node_whose_create_was_refused_on_missing_rules_is_not_rentable_on_its_next_cycle(
    docker_service, monkeypatch, context_factory
):
    # DAH-8207, through the public paths only: the create reads the executor's rules back missing and is refused; the
    # node's next guard cycle must keep it off the rent list, even though the validator's own write reads clean
    from helpers import build_services
    from services.task.checks.rental_egress_guard import RentalEgressGuardCheck
    from test_rental_egress_guard import _capable, _executor, _listed, _missing_codes, _reads, _reported, _ssh
    from datura.rental_egress import CHAINS

    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "_run_inspector_collector_lifecycle", AsyncMock())
    monkeypatch.setattr(
        "services.docker_service.apply_host_memory_guard", AsyncMock(return_value={"set": [], "failed": []})
    )
    monkeypatch.setattr(docker_service_module, "ExecutorApiClient", _executor([], True))
    monkeypatch.setattr(docker_service_module, "HELPER_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(docker_service_module, "_OWN_SSH_CONNECTION_MARGIN_SEC", 0)
    missing_rules = _reads([], False)  # the pod's own bridge has no rules after the executor's write
    monkeypatch.setattr(docker_service_module, "_connect_own_ssh", lambda *args: missing_rules())
    # the validation process: its own guard and memory, one Redis with the create's process; it read the node already
    services = build_services()
    docker_service.redis_service.set = services.redis.set
    _capable(monkeypatch)
    present = f"-N {CHAINS[0]}\n" + _listed(CHAINS[0], "br-0123456789ab")
    guard = RentalEgressGuardCheck(on_completion=False)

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
    def cycle(stdout):
        return guard.run(context_factory(
            executor=executor_info, miner_hotkey=payload.miner_hotkey, ssh=_ssh(helper_stdout=stdout), services=services,
        ))

    assert _reported(await cycle(present)) == []
    result = await asyncio.wait_for(
        docker_service.create_container(
            payload=payload, executor_info=executor_info, keypair=Mock(ss58_address="validator-hotkey"),
            private_key="encrypted",
        ),
        10,
    )
    await _drain_create_steps_after_reply(payload)
    assert isinstance(result, FailedContainerRequest)  # the create was refused

    # the node's next cycle: its rules still missing on the read, then present once the validator writes them
    next_cycle = await cycle(["", "", present])

    assert _reported(next_cycle) == _missing_codes(), "node still rentable after the refused create"


@pytest.mark.asyncio
@pytest.mark.real_egress_guard
async def test_a_create_outliving_its_ssh_key_still_guards_its_pod_bridge(docker_service, monkeypatch):
    # 8 Dec (5e0e8399): the executor purges the validator's key 15 min after its upload. A create whose image step ran
    # 17 min dialled a new connection for the pod bridge's guard after that: "Permission denied", the create failed
    # and the healthy node was held as the host's fault. The create's own connections were all still up.
    ssh_client = _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "_run_inspector_collector_lifecycle", AsyncMock())
    monkeypatch.setattr(
        "services.docker_service.apply_host_memory_guard", AsyncMock(return_value={"set": [], "failed": []})
    )
    ssh_client.is_closed = Mock(return_value=False)
    key = {"purged": False}
    dials = []

    @contextlib.asynccontextmanager
    async def own_connection(*args, **kwargs):
        dials.append(key["purged"])
        if key["purged"]:
            raise asyncssh.PermissionDenied("Permission denied for user root on host")
        yield ssh_client

    async def long_image_step(*args, **kwargs):
        # the step right before the pod's start: by now the key is gone, only open connections still work
        key["purged"] = True

    monkeypatch.setattr(docker_service_module, "_connect_own_ssh", own_connection)
    monkeypatch.setattr(docker_service, "_reset_leftover_clock_locks_before_create", long_image_step)
    held = AsyncMock()
    monkeypatch.setattr(docker_service, "hold_node_until_probe_passes", held)
    # the host's iptables apply itself is test_rental_egress_guard.py's; here only which connection it runs on counts
    monkeypatch.setattr(
        "services.task.checks.rental_egress_guard.apply_rental_egress_guard", AsyncMock(return_value=(None, None))
    )
    docker_service.rental_docker_client_factory.client.ensure_network = AsyncMock(return_value="bridge-id")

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

    result = await asyncio.wait_for(
        docker_service.create_container(
            payload=payload, executor_info=executor_info, keypair=Mock(ss58_address="validator-hotkey"),
            private_key="encrypted",
        ),
        10,
    )
    await _drain_create_steps_after_reply(payload)

    assert key["purged"]  # the create got past the long step
    assert getattr(result, "error_type", None) is None and result.pod_id == payload.pod_id, result
    held.assert_not_awaited()
    assert True not in dials  # nothing authenticated after the purge


@pytest.mark.asyncio
async def test_a_create_own_connection_lent_one_user_at_a_time_and_redialled_only_once_aborted():
    # MaxSessions=1: users take turns on the one connection; one a stalled user aborted is not lent again
    dials = []
    connection = Mock(closed=False)
    connection.is_closed = lambda: connection.closed
    connection.abort = lambda: setattr(connection, "closed", True)

    @contextlib.asynccontextmanager
    async def dial(**options):
        dials.append(options)
        yield connection if len(dials) == 1 else Mock(name="fresh")

    own = docker_service_module._CreateOwnSsh(dial)
    inside = []

    async def use(tag):
        async with own() as ssh:
            inside.append(tag)
            await asyncio.sleep(0.01)
            assert inside == [tag]
            inside.remove(tag)
            return ssh

    assert await asyncio.gather(use("a"), use("b")) == [connection, connection]
    assert len(dials) == 1 and "keepalive_interval" in dials[0]
    connection.abort()
    async with own() as ssh:
        assert ssh is not connection
    await own.aclose()
    assert len(dials) == 2 and own._holder.done()


@pytest.mark.asyncio
async def test_a_stalled_dial_of_a_creates_own_connection_ends_with_its_user():
    dials, ended = [], []

    @contextlib.asynccontextmanager
    async def dial(**options):
        dials.append(options)
        if len(dials) == 1:
            try:
                await asyncio.Event().wait()
            finally:
                ended.append(True)
        yield Mock(is_closed=lambda: False)

    own = docker_service_module._CreateOwnSsh(dial)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            async with own():
                pass
    assert ended  # closed before the next dial: the host's limit counts both
    async with asyncio.timeout(1), own() as ssh:
        assert ssh is not None
    await own.aclose()
    assert len(dials) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(("refused", "wait", "opens"), [(2, 1, True), (99, 0.05, False), (1, 0, False)])
async def test_an_own_connection_waits_for_a_full_host_only_as_long_as_it_may(monkeypatch, refused, wait, opens):
    monkeypatch.setattr(docker_service_module, "_FULL_HOST_REDIAL_SEC", 0.01)
    dials = []

    @contextlib.asynccontextmanager
    async def dial(**options):
        dials.append(options)
        if len(dials) <= refused:
            raise ConnectionResetError("the host takes no fifth connection")
        yield Mock(is_closed=lambda: False)

    own = docker_service_module._CreateOwnSsh(dial, wait)
    async with asyncio.timeout(5):
        assert (await own._ready is not None) == opens
        await own.aclose()
    assert len(dials) == 1 if not wait else len(dials) > 1


@pytest.mark.asyncio
async def test_a_login_under_way_ends_with_the_wait_for_a_full_host_and_an_open_connection_does_not(monkeypatch):
    monkeypatch.setattr(docker_service_module, "_FULL_HOST_REDIAL_SEC", 0.01)
    dials, ended = [], []

    @contextlib.asynccontextmanager
    async def dial(**options):
        dials.append(options)
        if len(dials) == 1:
            raise asyncssh.ConnectionLost("the host takes no fifth connection")
        try:
            if len(dials) == 2:
                await asyncio.Event().wait()  # a slot is free, the login gets no answer
            yield Mock(is_closed=lambda: False)
        finally:
            ended.append(len(dials))

    own = docker_service_module._CreateOwnSsh(dial, 0.3)
    async with asyncio.timeout(5):
        assert await own._ready is None and ended == [2]
        async with own():  # the next step has a wait of its own
            await asyncio.sleep(0.4)
            assert ended == [2]
        await own.aclose()
    assert len(dials) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("late", [False, True])
async def test_a_step_waits_for_a_full_host_once_and_the_next_step_has_the_second_wait(monkeypatch, late):
    monkeypatch.setattr(docker_service_module, "_FULL_HOST_REDIAL_SEC", 0.1)
    dials = []

    @contextlib.asynccontextmanager
    async def dial(**options):
        dials.append(options)
        if len(dials) == 1:
            await asyncio.Event().wait()  # no slot until the first wait is over
        yield Mock(is_closed=lambda: False)

    own = docker_service_module._CreateOwnSsh(dial, 0.6)
    async with asyncio.timeout(5):
        if late:  # it came halfway through the first wait: the rest of its own is left
            await asyncio.sleep(0.3)
        else:
            with pytest.raises(TimeoutError):
                async with own():
                    pass
            assert len(dials) == 1
        async with own():
            assert len(dials) == 2
        await own.aclose()


class RecordingSSHConnectionManager(DummySSHConnectionManager):
    closed = False

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self.closed = True


async def _drain_create_steps_after_reply(payload) -> None:
    assert await docker_service_module.create_steps_after_reply.wait_until_done(
        payload.pod_id, docker_service_module.executor_key(payload), 5
    )


@pytest.mark.asyncio
async def test_delete_waits_for_the_create_steps_after_reply_before_its_teardown(
    docker_service, retry_ssh_mock, monkeypatch
):
    _patch_delete_container_connect(docker_service, monkeypatch, retry_ssh_mock)
    pod_id = str(uuid4())
    events: list[str] = []

    async def inspector_start_after_reply() -> None:
        await asyncio.sleep(0.05)
        events.append("create steps after reply done")

    def connect_for_delete(**_):
        events.append("delete connected")
        return DummySSHConnectionManager(AsyncMock(run=AsyncMock(return_value=_make_ssh_command_result())))

    monkeypatch.setattr("services.docker_service.asyncssh.connect", Mock(side_effect=connect_for_delete))
    executor_id = str(uuid4())
    docker_service_module.create_steps_after_reply.start(pod_id, ("miner", executor_id), inspector_start_after_reply())
    payload = ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=executor_id,
        pod_id=pod_id,
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        container_name=f"pod_{pod_id}",
    )

    await docker_service.delete_container(
        payload=payload,
        executor_info=_executor_info_for(_create_payload(pod_id, encrypted=False), tdx_quote=None),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert events[:2] == ["create steps after reply done", "delete connected"]


@pytest.mark.asyncio
async def test_create_steps_after_reply_past_the_timeout_are_cancelled_and_closed():
    pod_id = str(uuid4())
    closed = asyncio.Event()

    async def hung_inspector_start() -> None:
        try:
            await asyncio.sleep(60)
        finally:
            closed.set()

    docker_service_module.create_steps_after_reply.start(pod_id, ("miner", "exec"), hung_inspector_start())

    finished = await docker_service_module.create_steps_after_reply.wait_until_done(pod_id, ("miner", "exec"), 0.01)

    assert finished is False
    assert closed.is_set()
    assert await docker_service_module.create_steps_after_reply.wait_until_done(pod_id, ("miner", "exec"), 0.01) is True


def _cvm_socket_payload(workload_kind: WorkloadKind = WorkloadKind.CUSTOMER_RENTAL) -> ContainerCreateRequest:
    return ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=workload_kind,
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
    )


def _executor_info_for(payload: ContainerCreateRequest, *, tdx_quote: str | None) -> ExecutorSSHInfo:
    return ExecutorSSHInfo(
        uuid=payload.executor_id,
        address="127.0.0.1",
        port=8080,
        ssh_username="root",
        ssh_port=2200,
        python_path="/usr/bin/python",
        root_dir="/root/app",
        ssh_host_key=FAKE_SSH_HOST_KEY,
        tdx_quote=tdx_quote,
    )


def _patch_quote_socket_path(docker_service, monkeypatch, *, broker_error: Exception | None = None):
    _patch_create_container_happy_path(docker_service, monkeypatch)
    run_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "_run_rental_docker_create_with_port_retry", run_spy)
    ensure_broker = AsyncMock(side_effect=broker_error)
    monkeypatch.setattr("services.docker_service.ensure_quote_broker", ensure_broker)
    return run_spy, ensure_broker


async def _create(docker_service, payload, *, tdx_quote: str | None):
    await docker_service.create_container(
        payload=payload,
        executor_info=_executor_info_for(payload, tdx_quote=tdx_quote),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )


@pytest.mark.asyncio
async def test_create_container_brokers_the_quote_socket_on_cvm_node(docker_service, monkeypatch):
    # The executor answered the SSH-key upload with a TDX quote → it runs in a dstack CVM guest →
    # the validator brings up the quote-only broker and the pod gets ITS socket at the SDK path.
    run_spy, ensure_broker = _patch_quote_socket_path(docker_service, monkeypatch)

    await _create(docker_service, _cvm_socket_payload(), tdx_quote='{"quote": "0xdeadbeef"}')

    ensure_broker.assert_awaited_once()
    run_spec = run_spy.await_args.kwargs["run_spec"]
    binds = [(m.source, m.target, m.read_only) for m in run_spec.volumes]
    assert (QUOTE_BROKER_SOCKET_PATH, DSTACK_GUEST_SOCKET_PATH, True) in binds
    # the raw guest-agent socket never reaches a pod
    assert DSTACK_GUEST_SOCKET_PATH not in {m.source for m in run_spec.volumes}
    # The existing CVM quirk stays: no --cpus inside a CVM.
    assert run_spec.cpu_count is None


@pytest.mark.asyncio
async def test_create_container_still_rents_when_the_broker_fails(docker_service, monkeypatch):
    # A guest whose broker cannot start (registry hiccup, disk) still rents; the pod has no
    # socket and its own log says why — a broker outage must not block every CVM rental.
    run_spy, _ = _patch_quote_socket_path(
        docker_service, monkeypatch, broker_error=RuntimeError("Docker SDK pull failed")
    )

    await _create(docker_service, _cvm_socket_payload(), tdx_quote='{"quote": "0xdeadbeef"}')

    run_spec = run_spy.await_args.kwargs["run_spec"]
    assert DSTACK_GUEST_SOCKET_PATH not in {m.target for m in run_spec.volumes}
    warnings = [
        call.args[0]
        for call in docker_service.stream_log.await_args_list
        if call.args[1] == "warning"
    ]
    assert any("TDX quote socket unavailable" in message for message in warnings)


@pytest.mark.asyncio
async def test_create_container_no_quote_socket_on_bare_metal(docker_service, monkeypatch):
    run_spy, ensure_broker = _patch_quote_socket_path(docker_service, monkeypatch)

    await _create(docker_service, _cvm_socket_payload(), tdx_quote=None)

    ensure_broker.assert_not_awaited()
    run_spec = run_spy.await_args.kwargs["run_spec"]
    assert DSTACK_GUEST_SOCKET_PATH not in {m.target for m in run_spec.volumes}
    assert run_spec.cpu_count == 1


@pytest.mark.asyncio
async def test_create_container_no_quote_socket_for_filler_on_cvm_node(docker_service, monkeypatch):
    run_spy, ensure_broker = _patch_quote_socket_path(docker_service, monkeypatch)

    await _create(docker_service, _cvm_socket_payload(WorkloadKind.FILLER), tdx_quote='{"quote": "0xdeadbeef"}')

    ensure_broker.assert_not_awaited()
    run_spec = run_spy.await_args.kwargs["run_spec"]
    assert DSTACK_GUEST_SOCKET_PATH not in {m.target for m in run_spec.volumes}


@pytest.mark.asyncio
async def test_create_filler_starts_inspector_collector(docker_service, monkeypatch):
    _patch_create_container_happy_path(docker_service, monkeypatch)
    lifecycle_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "_run_inspector_collector_lifecycle", lifecycle_spy)

    payload = ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.FILLER,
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
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    await _drain_create_steps_after_reply(payload)
    lifecycle_spy.assert_awaited_once()
    assert lifecycle_spy.await_args.kwargs["action"] == "start"
    inspector_step = next(
        p for p in result.profilers if p.name == ProfilerStepName.INSPECTOR_START_AFTER_REPLY
    )
    assert inspector_step.skipped is False


@pytest.mark.asyncio
async def test_delete_last_customer_rental_stops_inspector_collector(
    docker_service,
    retry_ssh_mock,
    monkeypatch,
):
    ssh_client = _patch_delete_container_connect(docker_service, monkeypatch, retry_ssh_mock)
    lifecycle_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "_run_inspector_collector_lifecycle", lifecycle_spy)
    docker_service.redis_service.get_rented_machine = AsyncMock(return_value=None)

    payload = ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        container_name="pod_last",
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

    result = await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, ContainerDeleted)
    lifecycle_spy.assert_awaited_once()
    assert lifecycle_spy.await_args.kwargs["action"] == "stop"
    assert lifecycle_spy.await_args.kwargs["ssh_client"] is ssh_client


@pytest.mark.asyncio
async def test_delete_customer_rental_keeps_collector_with_remaining_pods(
    docker_service,
    retry_ssh_mock,
    monkeypatch,
):
    _patch_delete_container_connect(docker_service, monkeypatch, retry_ssh_mock)
    lifecycle_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "_run_inspector_collector_lifecycle", lifecycle_spy)
    docker_service.redis_service.get_rented_machine = AsyncMock(
        return_value={"containers": [{"name": "pod_still_running", "pod_id": "other"}]}
    )

    payload = ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        container_name="pod_one",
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

    await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    lifecycle_spy.assert_not_awaited()


@pytest.mark.asyncio
async def test_delete_last_filler_stops_inspector_collector(
    docker_service,
    retry_ssh_mock,
    monkeypatch,
):
    _patch_delete_container_connect(docker_service, monkeypatch, retry_ssh_mock)
    lifecycle_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "_run_inspector_collector_lifecycle", lifecycle_spy)
    docker_service.redis_service.get_rented_machine = AsyncMock(return_value=None)

    payload = ContainerDeleteRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.FILLER,
        container_name="filler_1",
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

    await docker_service.delete_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    lifecycle_spy.assert_awaited_once()
    assert lifecycle_spy.await_args.kwargs["action"] == "stop"


@pytest.mark.asyncio
async def test_inspector_lifecycle_sees_remaining_rented_containers(docker_service):
    executor_info = ExecutorSSHInfo(
        uuid="exec-1",
        address="127.0.0.1",
        port=8080,
        ssh_username="root",
        ssh_port=2200,
        python_path="/usr/bin/python3",
        root_dir="/root/app",
    )
    docker_service.redis_service.get_rented_machine = AsyncMock(
        return_value={"containers": [{"name": "pod_still_running"}]}
    )

    assert await docker_service._has_rented_containers(executor_info) is True

    docker_service.redis_service.get_rented_machine = AsyncMock(return_value=None)

    assert await docker_service._has_rented_containers(executor_info) is False


@pytest.mark.asyncio
async def test_install_ssh_service_creates_bootstrap_script_inside_container(docker_service):
    """SSH bootstrap script is written directly in-container before execution."""
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result(exit_status=0))
    docker_service.execute_and_stream_logs = AsyncMock(return_value=(True, ""))

    result = await docker_service.install_open_ssh_server_and_start_ssh_service(
        ssh_client=ssh_client,
        container_name="pod_test",
        log_tag="test_log",
        log_extra={"pod_id": "pod-id"},
    )

    assert result is True
    ssh_client.run.assert_awaited_once()
    create_command = ssh_client.run.await_args_list[0].args[0]
    assert create_command.startswith('/usr/bin/docker exec -i pod_test sh -c ')
    assert "cat > /tmp/lium-ssh-bootstrap.sh" in create_command
    assert "chmod +x /tmp/lium-ssh-bootstrap.sh" in create_command
    assert "<< '__LIUM_SSHD_BOOTSTRAP_" in create_command
    assert "/usr/bin/docker cp" not in create_command

    assert docker_service.execute_and_stream_logs.await_count == 1
    commands = [call.kwargs["command"] for call in docker_service.execute_and_stream_logs.await_args_list]
    assert commands[0].endswith(" sh /tmp/lium-ssh-bootstrap.sh")
    assert all("/usr/bin/docker cp" not in command for command in commands)


@pytest.mark.asyncio
async def test_install_ssh_service_returns_false_when_in_container_script_creation_fails(docker_service):
    """Script creation failure returns False and skips bootstrap execution."""
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result(exit_status=1, stderr="permission denied"))
    docker_service.execute_and_stream_logs = AsyncMock(return_value=(True, ""))
    docker_service.stream_log = AsyncMock()

    result = await docker_service.install_open_ssh_server_and_start_ssh_service(
        ssh_client=ssh_client,
        container_name="pod_test",
        log_tag="test_log",
        log_extra={"pod_id": "pod-id"},
    )

    assert result is False
    ssh_client.run.assert_awaited_once()
    docker_service.execute_and_stream_logs.assert_not_awaited()


@pytest.mark.asyncio
async def test_start_container_restarts_ssh_after_docker_start(docker_service, monkeypatch):
    """start_container reruns the SSH bootstrap helper after SDK docker start."""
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

    payload = ContainerStartRequest(
        miner_hotkey="miner-hotkey",
        miner_address="127.0.0.1",
        miner_port=8000,
        executor_id=str(uuid4()),
        pod_id="pod-id",
        container_name="pod_test",
        local_volume_path="/root",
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
    keypair = Mock(ss58_address="validator-hotkey")

    await docker_service.start_container(payload, executor_info, keypair, "encrypted-private-key")

    assert docker_service.rental_docker_client_factory.client.started_containers == [
        "cid"  # started by the id read before the start
    ]
    assert docker_service.rental_docker_client_factory.client.start_networks == ["lium-rentals-pod_test"]  # its own bridge (DAH-6737)
    docker_service.install_open_ssh_server_and_start_ssh_service_with_rental_docker.assert_awaited_once_with(
        docker_client=docker_service.rental_docker_client_factory.client,
        container_name="cid",  # the run it started, by id
        log_tag="start_container_pod-id",
        log_extra={
            "miner_hotkey": "miner-hotkey",
            "executor_uuid": payload.executor_id,
            "executor_ip_address": "127.0.0.1",
            "executor_port": 8001,
            "executor_ssh_username": "root",
            "executor_ssh_port": 2200,
        },
        ssh_client=ssh_client,  # the static sshd is handed over from the host
    )


@pytest.mark.asyncio
async def test_start_container_sdk_failure_returns_failed_request_without_shell_fallback(
    docker_service,
    monkeypatch,
):
    docker_service.ssh_service.decrypt_payload.return_value = "private-key"
    docker_service._prepare_known_hosts_policy = AsyncMock(return_value=None)
    docker_service.rental_docker_client_factory.client.start_error = Exception(
        "SDK start failed"
    )
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    # the session opens only to guard the pod's bridge before the start (DAH-6737); never a shell start
    shell: list[str] = []

    async def _run(cmd, *args, **kwargs):
        shell.append(cmd)
        return Mock(exit_status=0, stdout="", stderr="")

    ssh = Mock(run=_run)
    connect_mock = Mock(return_value=contextlib.nullcontext(ssh))
    monkeypatch.setattr("services.docker_service.asyncssh.connect", connect_mock)
    monkeypatch.setattr("services.node_host.public_host_sock", AsyncMock(return_value={}))

    payload = ContainerStartRequest(
        miner_hotkey="miner-hotkey",
        miner_address="127.0.0.1",
        miner_port=8000,
        executor_id=str(uuid4()),
        pod_id="pod-id",
        container_name="pod_test",
        local_volume_path="/root",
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
    assert not [cmd for cmd in shell if "docker start" in cmd]
    assert docker_service.rental_docker_client_factory.client.started_containers == [
        "cid"  # started by the id read before the start
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "code"),
    [
        (docker_service_module.RentalEgressGuardRefused("not applied"), FailedContainerErrorCodes.ExecutorUnreachable),
        ("running", FailedContainerErrorCodes.UnknownError),
        (Exception("SDK start failed"), FailedContainerErrorCodes.UnknownError),
        # the guarded bridge vanished on the host before the start; the stopped pod stays down, the host's (review on
        # lium-platform#3246: a provider deleting it never gets the neutral code)
        (RentalPodBridgeGone("Docker network lium-rentals-pod_test is gone"), FailedContainerErrorCodes.ExecutorUnreachable),
    ],
    ids=["guard-refused-pod-down", "guard-refused-pod-running", "docker-failure", "bridge-gone-pod-down"],
)
async def test_a_guard_refused_restart_of_a_pod_that_is_down_replies_the_host_fault_code(
    docker_service, monkeypatch, error, code
):
    # F-9: a reboot the guard refused started nothing; the backend bills no host fault (ExecutorUnreachable)
    if error == "running":
        error = docker_service_module.RentalEgressGuardRefused("not applied")
        error.pod_running = True  # Docker took the start of a running pod as a no-op: it still runs
    docker_service.ssh_service.decrypt_payload.return_value = "private-key"
    docker_service._prepare_known_hosts_policy = AsyncMock(return_value=None)
    docker_service.start_existing_container = AsyncMock(side_effect=error)
    payload = ContainerStartRequest(
        miner_hotkey="miner-hotkey",
        miner_address="127.0.0.1",
        miner_port=8000,
        executor_id=str(uuid4()),
        pod_id="pod-id",
        container_name="pod_test",
        local_volume_path="/root",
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
        payload, executor_info, Mock(ss58_address="validator-hotkey"), "encrypted-private-key"
    )

    assert isinstance(result, FailedContainerRequest) and result.error_code == code


_STALE_START = (
    "Docker SDK start failed: 500 Server Error: error while mounting volume '': VolumeDriver.Mount: 01M6: "
    "cannot create mount point dir '/mnt/volume_x': mkdir /mnt/volume_x: file exists"
)
_MISSING_GPU_LINK_ERROR = (
    'error gathering device information while adding custom device "/dev/lium-gpu/GPU-aaa": no such file or directory'
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, repaired, starts", [(_STALE_START, "volume_x", 2), (_STALE_START, None, 1), (_MISSING_GPU_LINK_ERROR, None, 2)]
)
async def test_start_existing_container_repairs_what_a_reboot_left_and_starts_again(
    docker_service, monkeypatch, error, repaired, starts
):
    # 5 Nov: a GPU reset's start of a stopped pod failed on "file exists" with no repair, so the pod stayed down
    stale = RuntimeError(error)
    ssh_client = AsyncMock()
    link_gpus = AsyncMock(return_value=True)
    monkeypatch.setattr("services.docker_service.link_gpus", link_gpus)
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect", Mock(return_value=DummySSHConnectionManager(ssh_client))
    )
    client = docker_service.rental_docker_client_factory.client
    client.start = AsyncMock(side_effect=[stale, None])
    docker_service._repair_stale_mountpoint_of_container_volume = AsyncMock(return_value=repaired)
    docker_service._restore_mount_and_sshd_after_start = AsyncMock()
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

    async def start():
        await docker_service.start_existing_container(
            executor_info=executor_info,
            private_key="private-key",
            known_hosts_policy=None,
            container_name="pod_test",
            local_volume_path="/root",
            pod_id="pod-id",
            default_extra={},
            miner_hotkey="miner-hotkey",
        )

    if starts == 2:
        await start()
        link_gpus.assert_awaited_once_with(ssh_client)
        docker_service._restore_mount_and_sshd_after_start.assert_awaited_once()
    else:
        with pytest.raises(RuntimeError, match="file exists"):
            await start()
        docker_service._restore_mount_and_sshd_after_start.assert_not_awaited()
    assert client.start.await_count == starts
    docker_service._repair_stale_mountpoint_of_container_volume.assert_awaited_once_with(ssh_client, "cid", {})


@pytest.mark.asyncio
@pytest.mark.parametrize("bridge_lost", [False, True])
async def test_a_stopped_pod_start_keeps_its_bridge_from_every_reaper_from_the_guard_through_the_start(
    docker_service, monkeypatch, bridge_lost
):
    # DAH-6737 review (F-38, and the gateway review at 129a43b): between the guard (which records the bridge ID) and the
    # start (after which the container references the bridge), a stopped pod's bridge is unreferenced; its host-side
    # reservation, taken by the guard, is released only after the start, so no validator process's reaper removes it.
    # A bridge lost after the guard passed holds the node until a rental probe passes, as a refused guard does.
    from services.rental_docker_sdk import rental_network_for

    held = []

    async def guard(**kwargs):
        hold = kwargs["hold"]
        held.append(("guard", hold.network))

        @contextlib.asynccontextmanager
        async def session():
            yield Mock()

        # the guard passed: the hold is released on a connection of its own
        hold.connect = session
        hold.guarded = True
        return "guarded-id"

    async def start(**kwargs):
        held.append(("start", kwargs["network"]))
        if bridge_lost:
            raise RentalPodBridgeGone("Docker network gone since its egress drop was applied")

    async def release(ssh, network, token):
        held.append(("release", network))

    monkeypatch.setattr("services.task.checks.rental_egress_guard.release_pod_bridge", release)
    docker_service._stop_after_failed_start = AsyncMock()

    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect", Mock(return_value=DummySSHConnectionManager(AsyncMock()))
    )
    monkeypatch.setattr(docker_service, "_guard_pod_network_before_start", guard)
    docker_service.rental_docker_client_factory.client.start = AsyncMock(side_effect=start)
    docker_service._restore_mount_and_sshd_after_start = AsyncMock()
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

    started = docker_service.start_existing_container(
        executor_info=executor_info,
        private_key="private-key",
        known_hosts_policy=None,
        container_name="pod_test",
        local_volume_path="/root",
        pod_id="pod-id",
        default_extra={},
        miner_hotkey="miner-hotkey",
    )
    if bridge_lost:
        with pytest.raises(RentalPodBridgeGone):
            await started
    else:
        await started

    net = rental_network_for("pod_test")
    assert held == [("guard", net), ("start", net), ("release", net)]
    probe_holds = [
        c for c in docker_service.redis_service.set.await_args_list if RENTAL_PROBE_FAILED_PREFIX in str(c.args[:1])
    ]
    assert bool(probe_holds) is bridge_lost


@pytest.mark.asyncio
async def test_start_container_remounts_when_container_state_is_encrypted(docker_service, monkeypatch):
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
    docker_service.setup_encrypted_local_volume = AsyncMock()
    monkeypatch.setattr(docker_service, "_encrypted_local_volume_name", AsyncMock(return_value="volume_test"))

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
    keypair = Mock(ss58_address="validator-hotkey")

    await docker_service.start_container(payload, executor_info, keypair, "encrypted-private-key")

    docker_service.setup_encrypted_local_volume.assert_awaited_once_with(
        ssh_client=ssh_client,
        container_name="cid",
        plaintext_path="/workspace",
        volume_name="volume_test",
        log_tag="start_container_pod-id",
        pod_id="pod-id",
        log_extra={
            "miner_hotkey": "miner-hotkey",
            "executor_uuid": payload.executor_id,
            "executor_ip_address": "127.0.0.1",
            "executor_port": 8001,
            "executor_ssh_username": "root",
            "executor_ssh_port": 2200,
        },
        # an existing container's volume was initialised at create time: a missing gocryptfs.conf
        # here means the ciphertext is gone, and re-initialising would hide that
        allow_init=False,
    )
    # the executor's start watcher skips encrypted pods, so the validator restarts platform Jupyter after the remount
    assert any("lium-jupyter-restart.sh" in c.args[0] for c in ssh_client.run.await_args_list)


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


@pytest.mark.asyncio
async def test_a_start_cancelled_during_the_remount_stops_the_container(docker_service, monkeypatch):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result(stdout=""))
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(return_value=DummySSHConnectionManager(ssh_client)),
    )
    docker_service.install_open_ssh_server_and_start_ssh_service_with_rental_docker = AsyncMock(return_value=True)
    docker_service.setup_encrypted_local_volume = AsyncMock(side_effect=asyncio.CancelledError())
    monkeypatch.setattr(docker_service, "_encrypted_local_volume_name", AsyncMock(return_value="volume_test"))
    docker_service.rental_docker_client_factory.client.running = False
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

    with pytest.raises(asyncio.CancelledError):
        await docker_service.start_existing_container(
            executor_info=executor_info,
            private_key="private-key",
            known_hosts_policy=None,
            container_name="pod_test",
            local_volume_path="/workspace",
            pod_id="pod-id",
            default_extra={},
            miner_hotkey="miner-hotkey",
        )

    assert docker_service.rental_docker_client_factory.client.stopped_containers == ["cid"]


def _start_existing(docker_service, executor_uuid="exec-1", **kwargs):
    return docker_service.start_existing_container(
        executor_info=ExecutorSSHInfo(
            uuid=executor_uuid,
            address="127.0.0.1",
            port=8001,
            ssh_username="root",
            ssh_port=2200,
            python_path="/usr/bin/python3",
            root_dir="/root/app",
            ssh_host_key=FAKE_SSH_HOST_KEY,
        ),
        private_key="private-key",
        known_hosts_policy=None,
        container_name="pod_test",
        local_volume_path="/workspace",
        pod_id="pod-id",
        default_extra={},
        miner_hotkey="miner-hotkey",
        **kwargs,
    )


@pytest.mark.asyncio
async def test_a_failed_start_of_an_already_running_pod_leaves_it_running(docker_service, monkeypatch):
    # Docker's start of a running container is a no-op: an SSH failure after it must not stop the renter's pod
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    monkeypatch.setattr("services.docker_service.asyncssh.connect", Mock(side_effect=OSError("ssh refused")))

    with pytest.raises(OSError):
        await _start_existing(docker_service)

    assert docker_service.rental_docker_client_factory.client.stopped_containers == []


@pytest.mark.parametrize(
    "running_at_first, running_after_the_guard",
    [
        pytest.param(False, True, id="docker_started_it_during_the_guard"),
        pytest.param(True, False, id="it_exited_during_the_guard"),
    ],
)
@pytest.mark.asyncio
async def test_a_failed_start_goes_by_the_state_read_after_the_guard(
    docker_service, monkeypatch, running_at_first, running_after_the_guard
):
    client = docker_service.rental_docker_client_factory.client
    client.running = running_at_first

    async def guard(**_kwargs):
        client.running = running_after_the_guard

    monkeypatch.setattr(docker_service, "_guard_pod_network_before_start", guard)
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    monkeypatch.setattr("services.docker_service.asyncssh.connect", Mock(side_effect=OSError("ssh refused")))
    own_start_ran = asyncio.Event()

    with pytest.raises(OSError):
        await _start_existing(docker_service, own_start_ran=own_start_ran)

    # only a pod this call started is put back down
    assert own_start_ran.is_set() is not running_after_the_guard
    assert client.stopped_containers == ([] if running_after_the_guard else ["cid"])


@pytest.mark.asyncio
async def test_an_unreadable_state_fails_the_start_before_docker_is_asked(docker_service, monkeypatch):
    # unknown state could be a running pod: a later stop would cut the renter's workload
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    client = docker_service.rental_docker_client_factory.client
    client.inspect_container_state = AsyncMock(side_effect=RuntimeError("inspect timed out"))

    with pytest.raises(RuntimeError):
        await _start_existing(docker_service)

    assert client.started_containers == []
    assert client.stopped_containers == []


@pytest.mark.asyncio
async def test_a_container_gone_before_the_start_fails_it_before_docker_is_asked(docker_service, monkeypatch):
    # a start by name could run another container that took the name, which the cleanup (by id) cannot follow
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    client = docker_service.rental_docker_client_factory.client
    client.running = False
    client.identity = None

    with pytest.raises(RentalDockerOperationError, match="no longer exists"):
        await _start_existing(docker_service)

    assert client.started_containers == []


@pytest.mark.asyncio
async def test_a_cancel_waits_for_the_docker_start_still_in_flight_before_stopping(docker_service, monkeypatch):
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    client = docker_service.rental_docker_client_factory.client
    client.running = False
    release = asyncio.Event()
    in_flight = asyncio.Event()

    async def _thread_start():
        await release.wait()
        client.started_containers.append("pod_test")
        client.running = True

    async def start(*, container_name, network=None, network_id=None):
        # the SDK call runs in a thread a cancel cannot stop: model it as work that outlives the await
        in_flight.set()
        await asyncio.shield(asyncio.ensure_future(_thread_start()))

    client.start = start
    task = asyncio.ensure_future(_start_existing(docker_service))
    await asyncio.wait_for(in_flight.wait(), 5)  # a fake signature mismatch fails here, not hangs
    task.cancel()
    await asyncio.sleep(0)
    release.set()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert client.started_containers == ["pod_test"]
    assert client.stopped_containers == ["cid"]
    assert client.running is False


@pytest.mark.asyncio
async def test_a_refused_egress_guard_starts_nothing_and_stops_nothing(docker_service, monkeypatch, pod_bridge_guarded_on_fake_hosts):
    # DAH-6737: the guard runs before the start and outside its cleanup: a refusal leaves the pod exactly as it was
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    client = docker_service.rental_docker_client_factory.client
    client.running = False
    pod_bridge_guarded_on_fake_hosts.side_effect = docker_service_module.RentalEgressGuardRefused("not applied")

    with pytest.raises(docker_service_module.RentalEgressGuardRefused) as refused:
        await _start_existing(docker_service)

    assert refused.value.pod_running is False  # the pod is down: its reply carries the host-fault code (F-9)
    assert pod_bridge_guarded_on_fake_hosts.await_args.kwargs["network"] == rental_network_for("pod_test")
    assert client.started_containers == [] and client.stopped_containers == []


@pytest.mark.asyncio
async def test_a_start_cancelled_inside_the_docker_call_stops_the_container(docker_service, monkeypatch):
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    client = docker_service.rental_docker_client_factory.client
    client.running = False
    client.start_error = asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await _start_existing(docker_service)

    assert client.stopped_containers == ["cid"]


@pytest.mark.asyncio
async def test_a_half_started_pod_whose_stop_fails_is_stopped_again_until_docker_reports_it_stopped(
    docker_service, monkeypatch
):
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    monkeypatch.setattr("services.docker_service.asyncssh.connect", Mock(side_effect=OSError("ssh refused")))
    monkeypatch.setattr("services.docker_service._HALF_STARTED_STOP_RETRY_SEC", 0)
    client = docker_service.rental_docker_client_factory.client
    client.running = False
    client.stop_error = RuntimeError("stop refused")

    with pytest.raises(OSError):
        await _start_existing(docker_service)

    assert client.stopped_containers == ["cid"] * 3
    assert client.killed_containers == ["cid"]
    assert client.running is False


@pytest.mark.asyncio
async def test_a_half_started_pod_that_refuses_stop_and_kill_fails_the_start_as_possibly_still_running(
    docker_service, monkeypatch
):
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    monkeypatch.setattr("services.docker_service.asyncssh.connect", Mock(side_effect=OSError("ssh refused")))
    monkeypatch.setattr("services.docker_service._HALF_STARTED_STOP_RETRY_SEC", 0)
    client = docker_service.rental_docker_client_factory.client
    client.running = False
    client.stop_error = RuntimeError("stop refused")
    client.kill_error = RuntimeError("kill refused")

    with pytest.raises(RentalDockerOperationError, match="may still be running without its mount"):
        await _start_existing(docker_service)

    # one field in the node's index holds the record: no write can leave a record the node check cannot find
    key, field, value = docker_service.redis_service.mark_half_started_stop.await_args.args
    assert (key, field) == ("exec-1", "pod-id:cid")
    docker_service.redis_service.set.assert_not_awaited()
    docker_service.redis_service.sadd.assert_not_awaited()
    record = json.loads(value)
    # the mount path the retry checks the run against (the pod's own mount table, read on the host)
    assert (record["container_name"], record["identity"], record["plaintext_path"]) == ("pod_test", _RUN, "/workspace")
    assert datetime.fromisoformat(record["recorded_at"]).tzinfo is not None
    docker_service_module._HALF_STARTED_STOP_LATER.pop("exec-1:pod-id:cid").cancel()


@pytest.mark.asyncio
async def test_a_half_started_pod_that_refused_stop_and_kill_is_stopped_by_the_prompt_retry_which_clears_the_mark(
    docker_service, monkeypatch
):
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    monkeypatch.setattr("services.docker_service.asyncssh.connect", Mock(side_effect=OSError("ssh refused")))
    monkeypatch.setattr("services.docker_service._HALF_STARTED_STOP_RETRY_SEC", 0)
    monkeypatch.setattr("services.docker_service._HALF_STARTED_STOP_LATER_DELAYS_SEC", (0,))
    client = docker_service.rental_docker_client_factory.client
    client.running = False
    client.stop_error = RuntimeError("stop refused")
    client.kill_error = RuntimeError("kill refused")
    with pytest.raises(RentalDockerOperationError):
        await _start_existing(docker_service)
    retry = docker_service_module._HALF_STARTED_STOP_LATER["exec-1:pod-id:cid"]
    docker_service.redis_service.forget_half_started_stop.reset_mock()

    client.kill_error = None
    # the host reads the pod's mount table again by the retry: not mounted
    _mount_reads(docker_service, monkeypatch, 1)
    await retry

    assert client.running is False
    docker_service.redis_service.forget_half_started_stop.assert_awaited_once_with("exec-1", "pod-id:cid")
    assert "exec-1:pod-id:cid" not in docker_service_module._HALF_STARTED_STOP_LATER


@pytest.mark.asyncio
async def test_retry_half_started_stop_stops_the_recorded_container_and_clears_its_mark(docker_service, monkeypatch):
    _mount_reads(docker_service, monkeypatch)
    monkeypatch.setattr("services.docker_service._HALF_STARTED_STOP_RETRY_SEC", 0)
    docker_service.redis_service.hget = AsyncMock(return_value=_pending_record())
    client = docker_service.rental_docker_client_factory.client
    client.running = True

    stopped = await docker_service.retry_half_started_stop(
        executor_info=Mock(uuid="exec-1"), private_key="private-key", pod_id="pod-id", default_extra={}
    )

    assert stopped is True
    assert client.stopped_containers == ["cid"]
    docker_service.redis_service.forget_half_started_stop.assert_awaited_once_with("exec-1", "pod-id:cid")


@pytest.mark.asyncio
async def test_retry_half_started_stop_keeps_the_mark_while_docker_refuses(docker_service, monkeypatch):
    monkeypatch.setattr("services.docker_service._HALF_STARTED_STOP_RETRY_SEC", 0)
    docker_service.redis_service.hget = AsyncMock(return_value=_pending_record())
    client = docker_service.rental_docker_client_factory.client
    client.running = True
    client.identity = _RUN
    client.stop_error = RuntimeError("stop refused")
    client.kill_error = RuntimeError("kill refused")
    _mount_reads(docker_service, monkeypatch, 1, fence_exit=3)  # the host's kill refused too

    stopped = await docker_service.retry_half_started_stop(
        executor_info=Mock(uuid="exec-1"), private_key="private-key", pod_id="pod-id", default_extra={}
    )

    assert stopped is False
    docker_service.redis_service.forget_half_started_stop.assert_not_awaited()


@pytest.mark.asyncio
async def test_retry_half_started_stop_leaves_a_pod_started_again_since_running_and_drops_its_mark(docker_service, monkeypatch):
    _mount_reads(docker_service, monkeypatch)
    docker_service.redis_service.hget = AsyncMock(return_value=_pending_record())
    client = docker_service.rental_docker_client_factory.client
    client.running = True
    client.identity = "cid@2026-11-16T14:03:00Z"

    stopped = await docker_service.retry_half_started_stop(
        executor_info=Mock(uuid="exec-1"), private_key="private-key", pod_id="pod-id", default_extra={}
    )

    assert stopped is True
    assert client.stopped_containers == [] and client.killed_containers == []
    docker_service.redis_service.forget_half_started_stop.assert_awaited_once_with("exec-1", "pod-id:cid")


@pytest.mark.asyncio
async def test_retry_half_started_stop_does_not_stop_and_keeps_the_mark_when_the_inspect_fails(docker_service):
    docker_service.redis_service.hget = AsyncMock(return_value=_pending_record())
    client = docker_service.rental_docker_client_factory.client
    client.running = True
    client.identity_error = RuntimeError("docker down")

    stopped = await docker_service.retry_half_started_stop(
        executor_info=Mock(uuid="exec-1"), private_key="private-key", pod_id="pod-id", default_extra={}
    )

    assert stopped is False
    assert client.stopped_containers == []
    docker_service.redis_service.forget_half_started_stop.assert_not_awaited()


@pytest.mark.parametrize("renamed", [True, False], ids=["renamed_by_an_edit", "name_unchanged"])
@pytest.mark.asyncio
async def test_retry_half_started_stop_keeps_a_record_without_an_id_pending_and_stops_nothing(
    docker_service, monkeypatch, renamed
):
    # (b): an id-less record cannot follow an edit rename, so a missing name never drops it and no run is stopped
    run = _mount_reads(docker_service, monkeypatch, 1)
    docker_service.redis_service.hget = AsyncMock(return_value=_pending_record(identity=""))
    client = docker_service.rental_docker_client_factory.client
    client.running = True
    client.identities = {"pod_test": None if renamed else "cid@2026-11-16T14:00:00Z"}

    stopped = await docker_service.retry_half_started_stop(
        executor_info=Mock(uuid="exec-1"), private_key="private-key", pod_id="pod-id", default_extra={}
    )

    assert stopped is False
    assert client.stopped_containers == [] and client.killed_containers == []
    run.assert_not_awaited()
    docker_service.redis_service.forget_half_started_stop.assert_not_awaited()


@pytest.mark.parametrize(
    ("fence_exit", "expect_dropped"), [(4, False), (3, False), (10, True)], ids=["started_again", "unproven", "remounted"]
)
@pytest.mark.asyncio
async def test_retry_half_started_stop_that_read_unmounted_stops_nothing_when_its_fence_fails(
    docker_service, monkeypatch, fence_exit, expect_dropped
):
    # (a)/(c)/(d): the retry read the run unmounted, then a start whose lock acquire returned False (or whose lease
    # lapsed) restarted or remounted it; the host-side fence sees that at stop time and the retry stops nothing
    _mount_reads(docker_service, monkeypatch, 1, fence_exit=fence_exit)
    docker_service.redis_service.hget = AsyncMock(return_value=_pending_record())
    client = docker_service.rental_docker_client_factory.client
    client.running = True
    client.identity = _RUN

    stopped = await docker_service.retry_half_started_stop(
        executor_info=Mock(uuid="exec-1"), private_key="private-key", pod_id="pod-id", default_extra={}
    )

    assert stopped is expect_dropped
    assert client.stopped_containers == [] and client.killed_containers == [] and client.running is True
    if expect_dropped:
        docker_service.redis_service.forget_half_started_stop.assert_awaited_once_with("exec-1", "pod-id:cid")
    else:
        docker_service.redis_service.forget_half_started_stop.assert_not_awaited()

@pytest.fixture
def fresh_half_started_stop_state(monkeypatch):
    monkeypatch.setattr(docker_service_module, "_HALF_STARTED_STOP_LATER", {})


def _let_starts_succeed(docker_service, monkeypatch):
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect", Mock(return_value=DummySSHConnectionManager(AsyncMock()))
    )
    monkeypatch.setattr("services.node_host.public_host_sock", AsyncMock(return_value={}))
    docker_service._restore_mount_and_sshd_after_start = AsyncMock()


@pytest.mark.asyncio
async def test_a_start_ends_only_its_own_executors_pending_stop_retry(
    docker_service, monkeypatch, fresh_half_started_stop_state
):
    _let_starts_succeed(docker_service, monkeypatch)
    pending = asyncio.create_task(asyncio.sleep(3600))
    docker_service_module._HALF_STARTED_STOP_LATER["exec-1:pod-id:cid"] = pending

    await _start_existing(docker_service, executor_uuid="exec-2")
    await asyncio.sleep(0)
    assert not pending.cancelled()
    assert call("exec-1", "pod-id:cid") not in docker_service.redis_service.forget_half_started_stop.await_args_list

    await _start_existing(docker_service, executor_uuid="exec-1")
    await asyncio.sleep(0)
    assert pending.cancelled()
    docker_service.redis_service.forget_half_started_stop.assert_any_await("exec-1", "pod-id:cid")


@pytest.mark.asyncio
async def test_a_failed_start_keeps_an_earlier_failed_starts_pending_stop_and_its_retry(
    docker_service, monkeypatch, fresh_half_started_stop_state
):
    # start B failing must not leave start A's possibly unmounted run without its record and retry
    _let_starts_succeed(docker_service, monkeypatch)
    monkeypatch.setattr("services.docker_service.asyncssh.connect", Mock(side_effect=OSError("ssh refused")))
    pending = asyncio.create_task(asyncio.sleep(3600))
    docker_service_module._HALF_STARTED_STOP_LATER["exec-1:pod-id:cid"] = pending
    docker_service.rental_docker_client_factory.client.running = False

    with pytest.raises(OSError):
        await _start_existing(docker_service, executor_uuid="exec-1")
    await asyncio.sleep(0)

    assert not pending.cancelled()
    docker_service.redis_service.forget_half_started_stop.assert_not_awaited()
    pending.cancel()


@pytest.mark.asyncio
async def test_a_pending_stop_belongs_to_its_own_container_not_to_a_replacements_start(
    docker_service, monkeypatch, fresh_half_started_stop_state
):
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    monkeypatch.setattr("services.docker_service.asyncssh.connect", Mock(side_effect=OSError("ssh refused")))
    monkeypatch.setattr("services.docker_service._HALF_STARTED_STOP_RETRY_SEC", 0)
    client = docker_service.rental_docker_client_factory.client
    client.running = False
    client.stop_error = RuntimeError("stop refused")
    client.kill_error = RuntimeError("kill refused")
    with pytest.raises(RentalDockerOperationError):
        await _start_existing(docker_service)
    first_field = docker_service.redis_service.mark_half_started_stop.await_args.args[1]
    first_retry = docker_service_module._HALF_STARTED_STOP_LATER[f"exec-1:{first_field}"]

    # the pod's container is replaced (new id, same name); its own failed start records it separately
    client.identity = "cid2@2026-11-16T15:00:00.123456789Z"
    client.running = False
    with pytest.raises(RentalDockerOperationError):
        await _start_existing(docker_service)
    second_field = docker_service.redis_service.mark_half_started_stop.await_args.args[1]
    assert (first_field, second_field) == ("pod-id:cid", "pod-id:cid2")
    assert not first_retry.cancelled()

    # the replacement then starts and mounts: only its own record and retry end
    _let_starts_succeed(docker_service, monkeypatch)
    client.stop_error = client.kill_error = None
    await _start_existing(docker_service)
    await asyncio.sleep(0)
    assert not first_retry.cancelled()
    assert list(docker_service_module._HALF_STARTED_STOP_LATER) == ["exec-1:pod-id:cid"]
    assert [c.args[1] for c in docker_service.redis_service.forget_half_started_stop.await_args_list] == ["pod-id:cid2"]
    first_retry.cancel()


@pytest.mark.asyncio
async def test_a_start_is_refused_before_docker_when_the_host_start_lock_is_unavailable(
    docker_service, monkeypatch, fresh_half_started_stop_state
):
    # "none": no flock or lock dir on the host, so a pending stop's fence could not see this start
    process = Mock(stdout=Mock(readline=AsyncMock(return_value="none\n")))

    @contextlib.asynccontextmanager
    async def own_ssh(*args):
        yield Mock(create_process=AsyncMock(return_value=process))

    monkeypatch.setattr(docker_service_module, "_connect_own_ssh", own_ssh)
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    docker_service._prepare_known_hosts_policy = AsyncMock(return_value=object())
    docker_service._hold_pod_start_host_lock = DockerService._hold_pod_start_host_lock.__get__(docker_service)
    client = docker_service.rental_docker_client_factory.client
    client.running = False

    with pytest.raises(RentalDockerOperationError, match="host start lock"):
        await _start_existing(docker_service)

    assert client.started_containers == []


@pytest.mark.asyncio
async def test_the_pod_start_lock_on_a_lent_connection_dials_nothing_and_ends_its_holder(docker_service, monkeypatch):
    # the connection an edit opened at its start outlives the hold: the holder is ended with the hold, never left to
    # keep the lock until the connection closes
    process = Mock(stdout=Mock(readline=AsyncMock(return_value="held\n")))
    lent = Mock(create_process=AsyncMock(return_value=process))

    @contextlib.asynccontextmanager
    async def connect():
        yield lent

    monkeypatch.setattr(docker_service_module, "_connect_own_ssh", Mock(side_effect=AssertionError("dialled")))
    docker_service._prepare_known_hosts_policy = AsyncMock(side_effect=AssertionError("dialled"))
    hold = DockerService._hold_pod_start_host_lock.__get__(docker_service)

    async with hold(Mock(uuid="exec-1"), "private-key", "pod-id", connect):
        process.close.assert_not_called()
    process.close.assert_called_once()
    lent.create_process.assert_awaited_once_with(docker_service_module._pod_start_fence_hold_command("pod-id"))


@contextlib.asynccontextmanager
async def _host_lock_not_taken(*args):
    raise RentalDockerOperationError("the pod's host start lock could not be taken")
    yield


def _restore_mount(docker_service, ssh_client):
    return docker_service.restore_volume_mount_of_running_container(
        ssh_client=ssh_client,
        executor_info=Mock(uuid="exec-1"),
        private_key="private-key",
        container_name="pod_test",
        pod_id="pod-id",
        local_volume_path="/workspace",
        default_extra={},
    )


@pytest.mark.asyncio
async def test_a_remount_whose_host_lock_fails_stops_the_pod_still_holding_the_pod_lock(docker_service):
    locks: dict[str, asyncio.Lock] = {}
    docker_service.redis_service.pod_start_stop_lock = shared_pod_start_stop_lock(locks)
    docker_service._hold_pod_start_host_lock = _host_lock_not_taken
    docker_service._mark_stopped_by_recovery = AsyncMock()
    held_at_stop = []

    async def run(command, **kwargs):
        if command.startswith("/usr/bin/docker stop"):
            held_at_stop.append(locks["exec-1:pod-id"].locked())
        return Mock(exit_status=0, stdout="")

    assert await _restore_mount(docker_service, Mock(run=run)) is False
    assert held_at_stop == [True]


@pytest.mark.asyncio
async def test_a_remount_holding_neither_lock_stops_only_through_the_host_fence(docker_service):
    # Redis unreachable and the host lock not taken: a start may have remounted the pod, so no stop by name
    @contextlib.asynccontextmanager
    async def redis_down(slot):
        yield False

    docker_service.redis_service.pod_start_stop_lock = redis_down
    docker_service._hold_pod_start_host_lock = _host_lock_not_taken
    docker_service._mark_stopped_by_recovery = AsyncMock()
    commands = []

    async def run(command, **kwargs):
        commands.append(command)
        if command.startswith("/usr/bin/docker inspect -f"):
            return Mock(exit_status=0, stdout="a" * 64 + " 2026-11-16T14:00:00.123456789Z\n")
        return Mock(exit_status=4, stdout="")  # the fence: a start holds the pod's host lock

    assert await _restore_mount(docker_service, Mock(run=run)) is False
    assert not any(c.startswith("/usr/bin/docker stop") for c in commands)
    assert any("flock -n -x" in c and "a" * 64 in c for c in commands)
    assert await docker_service.unmounted_stop_outcome("pod-id") == "unknown"


@pytest.mark.asyncio
async def test_a_pending_stop_retry_racing_a_start_does_not_stop_the_new_run(
    docker_service, monkeypatch, fresh_half_started_stop_state
):
    # the retry matched the old run and is about to stop it: the start waits for that stop, so its run survives
    _let_starts_succeed(docker_service, monkeypatch)
    _mount_reads(docker_service, monkeypatch)
    monkeypatch.setattr("services.docker_service._HALF_STARTED_STOP_RETRY_SEC", 0)
    client = docker_service.rental_docker_client_factory.client
    client.running = True
    checked = asyncio.Event()
    release = asyncio.Event()
    read_identity = client.container_identity

    async def paused_identity(**kwargs):
        identity = await read_identity(**kwargs)
        checked.set()
        await release.wait()
        return identity

    client.container_identity = paused_identity
    retry = asyncio.create_task(
        docker_service.retry_half_started_stop(
            executor_info=Mock(uuid="exec-1"),
            private_key="private-key",
            pod_id="pod-id",
            default_extra={},
            recorded=("pod_test", _RUN, _RECORDED_AT, ""),
        )
    )
    await checked.wait()
    start = asyncio.create_task(_start_existing(docker_service, executor_uuid="exec-1"))
    await asyncio.sleep(0.01)
    assert client.started_containers == []  # the start waits on the retry's lock

    client.container_identity = read_identity
    release.set()
    assert await retry is True
    await start

    assert client.stopped_containers == ["cid"]  # the old run only
    assert client.started_containers == ["cid"] and client.running is True


@pytest.mark.asyncio
async def test_pending_half_started_stops_of_the_node_are_all_retried_and_none_is_dropped_without_its_stop(
    docker_service,
):
    docker_service.redis_service.hgetall = AsyncMock(return_value={b"pod-a:cid-a": b"{}", b"pod-b:cid-b": b"{}"})
    outcomes = {"pod-a": False, "pod-b": None}  # a still refuses its stop; b has no record left
    docker_service.retry_half_started_stop = AsyncMock(side_effect=lambda **kw: outcomes[kw["pod_id"]])

    await docker_service.retry_pending_half_started_stops(
        executor_info=Mock(uuid="exec-1"), private_key="private-key", default_extra={}
    )

    assert sorted(
        (c.kwargs["pod_id"], c.kwargs["container_id"]) for c in docker_service.retry_half_started_stop.await_args_list
    ) == [("pod-a", "cid-a"), ("pod-b", "cid-b")]
    docker_service.redis_service.hgetall.assert_awaited_once_with("half_started_stop_index:exec-1")
    docker_service.redis_service.forget_half_started_stop.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_slow_pending_stop_does_not_hold_back_the_nodes_other_pending_stops(docker_service):
    # gateway review: one deadline over a sorted loop let pod-a's stop starve pod-b every cycle
    docker_service.redis_service.hgetall = AsyncMock(return_value={b"pod-a:cid-a": b"{}", b"pod-b:cid-b": b"{}"})
    reached = []

    async def retry(**kw):
        reached.append(kw["pod_id"])
        if kw["pod_id"] == "pod-a":
            await asyncio.sleep(3600)
        return True

    docker_service.retry_half_started_stop = retry

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            await docker_service.retry_pending_half_started_stops(
                executor_info=Mock(uuid="exec-1"), private_key="private-key", default_extra={}
            )

    assert sorted(reached) == ["pod-a", "pod-b"]


@pytest.mark.asyncio
async def test_an_unreadable_pending_stop_record_is_kept_pending_not_read_as_absent(docker_service):
    docker_service.redis_service.hget = AsyncMock(side_effect=ConnectionError("redis down"))

    stopped = await docker_service.retry_half_started_stop(
        executor_info=Mock(uuid="exec-1"), private_key="private-key", pod_id="pod-id", default_extra={}
    )

    assert stopped is False
    docker_service.redis_service.forget_half_started_stop.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_confirmed_half_started_stop_leaves_the_nodes_index(docker_service, monkeypatch):
    assert await docker_service._forget_half_started_stop(Mock(uuid="exec-1"), "pod-id", "cid", {})
    docker_service.redis_service.forget_half_started_stop.assert_awaited_once_with("exec-1", "pod-id:cid")


@pytest.fixture(autouse=True)
def fresh_pending_set_state():
    # a fresh validator process: nothing read, not backfilled (no monkeypatch: it would tear down after the loop)
    docker_service_module._HALF_STARTED_STOP_EXECUTORS_READS = {}
    docker_service_module._HALF_STARTED_STOP_BACKFILL = None


def _backfilled(monkeypatch):
    done = asyncio.get_running_loop().create_future()
    done.set_result(None)
    monkeypatch.setattr(docker_service_module, "_HALF_STARTED_STOP_BACKFILL", done)


def _fake_redis_service() -> RedisService:
    service = RedisService.__new__(RedisService)
    service.redis = FakeRedis(server=FakeServer())
    return service


async def _retry_cycle(docker_service, uuids, job_batch_id="batch-1"):
    await asyncio.gather(
        *(
            docker_service.retry_pending_half_started_stops(
                executor_info=Mock(uuid=uuid), private_key="private-key", default_extra={"job_batch_id": job_batch_id}
            )
            for uuid in uuids
        )
    )


@pytest.mark.asyncio
async def test_one_cycle_reads_the_pending_set_once_and_only_flagged_nodes_read_their_index(
    docker_service, fresh_pending_set_state, monkeypatch
):
    _backfilled(monkeypatch)
    # the per-node index read at the cycle's Redis burst timed out on ~10% of nodes every cycle (19 Nov)
    redis_service = docker_service.redis_service
    redis_service.half_started_stop_executors = AsyncMock(return_value=frozenset({"exec-7"}))
    redis_service.hgetall = AsyncMock(return_value={b"pod-a:cid-a": b"{}"})
    docker_service.retry_half_started_stop = AsyncMock(return_value=False)

    await _retry_cycle(docker_service, [f"exec-{i}" for i in range(50)])

    redis_service.half_started_stop_executors.assert_awaited_once()
    redis_service.hgetall.assert_awaited_once_with("half_started_stop_index:exec-7")
    # the flagged node's pending stop is still retried
    assert [
        (c.kwargs["executor_info"].uuid, c.kwargs["pod_id"], c.kwargs["container_id"])
        for c in docker_service.retry_half_started_stop.await_args_list
    ] == [("exec-7", "pod-a", "cid-a")]
    redis_service.backfill_half_started_stop_executors.assert_not_awaited()

    # the next cycle reads the set again
    await _retry_cycle(docker_service, ["exec-1"], job_batch_id="batch-2")
    assert redis_service.half_started_stop_executors.await_count == 2


@pytest.mark.asyncio
async def test_before_the_backfill_every_node_reads_its_own_index_and_the_backfill_starts_once(
    docker_service, fresh_pending_set_state
):
    redis_service = docker_service.redis_service
    redis_service.half_started_stop_executors = AsyncMock(return_value=None)
    redis_service.hgetall = AsyncMock(return_value={})

    await _retry_cycle(docker_service, ["exec-1", "exec-2", "exec-3"])
    await asyncio.sleep(0)

    assert sorted(c.args[0] for c in redis_service.hgetall.await_args_list) == [
        "half_started_stop_index:exec-1",
        "half_started_stop_index:exec-2",
        "half_started_stop_index:exec-3",
    ]
    redis_service.backfill_half_started_stop_executors.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_failed_pending_set_read_is_not_kept_for_the_cycle(docker_service, fresh_pending_set_state, monkeypatch):
    _backfilled(monkeypatch)
    redis_service = docker_service.redis_service
    redis_service.half_started_stop_executors = AsyncMock(side_effect=[ConnectionError("down"), frozenset()])

    with pytest.raises(ConnectionError):
        await _retry_cycle(docker_service, ["exec-1"])
    await _retry_cycle(docker_service, ["exec-2"])

    assert redis_service.half_started_stop_executors.await_count == 2
    redis_service.hgetall.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_stale_pending_set_entry_is_dropped_by_the_node_that_finds_its_index_empty(
    docker_service, fresh_pending_set_state, monkeypatch
):
    _backfilled(monkeypatch)
    redis_service = docker_service.redis_service
    redis_service.half_started_stop_executors = AsyncMock(return_value=frozenset({"exec-1"}))
    redis_service.hgetall = AsyncMock(return_value={})

    await _retry_cycle(docker_service, ["exec-1"])

    redis_service.forget_half_started_stop.assert_awaited_once_with("exec-1", None)


@pytest.mark.asyncio
async def test_the_record_and_its_pending_set_entry_are_written_and_dropped_together():
    service = _fake_redis_service()
    service.write_atomically = AsyncMock(wraps=service.write_atomically)

    await service.mark_half_started_stop("exec-1", "pod-a:cid-a", "{}")
    await service.mark_half_started_stop("exec-1", "pod-b:cid-b", "{}")

    # one MULTI/EXEC each: the record and the set entry
    assert [[op.command for op in c.args[0].ops] for c in service.write_atomically.await_args_list] == [
        ["hset", "sadd"],
        ["hset", "sadd"],
    ]
    assert await service.redis.smembers("half_started_stop_executors") == {b"exec-1"}

    # the node keeps its entry while one of its records is pending, and loses it with the last
    await service.forget_half_started_stop("exec-1", "pod-a:cid-a")
    assert await service.redis.smembers("half_started_stop_executors") == {b"exec-1"}
    await service.forget_half_started_stop("exec-1", "pod-b:cid-b")
    assert await service.redis.hgetall("half_started_stop_index:exec-1") == {}
    assert await service.redis.smembers("half_started_stop_executors") == set()


@pytest.mark.asyncio
async def test_a_record_written_before_the_pending_set_existed_is_backfilled_and_retried(
    docker_service, fresh_pending_set_state
):
    service = _fake_redis_service()
    # written by the release before this one: a record, no set entry
    await service.redis.hset("half_started_stop_index:exec-old", "pod-a:cid-a", "{}")
    await service.redis.hset("half_started_stop_index:exec-empty", "x", "{}")
    await service.redis.hdel("half_started_stop_index:exec-empty", "x")
    docker_service.redis_service = service
    docker_service.retry_half_started_stop = AsyncMock(return_value=False)

    # not backfilled yet: the node reads its own index and its stop is retried; the cycle starts the backfill
    await _retry_cycle(docker_service, ["exec-old"])
    await docker_service_module._HALF_STARTED_STOP_BACKFILL
    assert [c.kwargs["pod_id"] for c in docker_service.retry_half_started_stop.await_args_list] == ["pod-a"]

    assert await service.half_started_stop_executors() == frozenset({"exec-old"})
    await _retry_cycle(docker_service, ["exec-old", "exec-other"], job_batch_id="batch-2")
    assert [c.kwargs["executor_info"].uuid for c in docker_service.retry_half_started_stop.await_args_list] == [
        "exec-old",
        "exec-old",
    ]


@pytest.mark.asyncio
async def test_a_record_written_by_a_rolled_back_release_after_a_backfill_is_retried_when_this_release_returns(
    docker_service, monkeypatch
):
    service = _fake_redis_service()
    docker_service.redis_service = service
    docker_service.retry_half_started_stop = AsyncMock(return_value=False)
    # this release ran and backfilled the (empty) set
    await _retry_cycle(docker_service, ["exec-1"])
    await docker_service_module._HALF_STARTED_STOP_BACKFILL

    # rolled back: the earlier release records a stop in the index only, no set entry
    await service.redis.hset("half_started_stop_index:exec-1", "pod-b:cid-b", "{}")

    # this release runs again (a new process): the record is retried, before and after its backfill
    monkeypatch.setattr(docker_service_module, "_HALF_STARTED_STOP_EXECUTORS_READS", {})
    monkeypatch.setattr(docker_service_module, "_HALF_STARTED_STOP_BACKFILL", None)
    def retried():
        return [
            (c.kwargs["executor_info"].uuid, c.kwargs["pod_id"], c.kwargs["container_id"])
            for c in docker_service.retry_half_started_stop.await_args_list
        ]

    await _retry_cycle(docker_service, ["exec-1"], job_batch_id="batch-2")
    assert retried() == [("exec-1", "pod-b", "cid-b")]
    await docker_service_module._HALF_STARTED_STOP_BACKFILL
    await _retry_cycle(docker_service, ["exec-1", "exec-2"], job_batch_id="batch-3")
    assert retried() == [("exec-1", "pod-b", "cid-b")] * 2


@pytest.mark.parametrize(
    ("probe", "stopped", "kept", "stops"),
    [
        pytest.param(_make_ssh_command_result(exit_status=0), True, False, [], id="remounted_left_running"),
        pytest.param(_make_ssh_command_result(exit_status=1), True, False, ["cid"], id="unmounted_stopped"),
        pytest.param(_make_ssh_command_result(exit_status=3), False, True, [], id="unreadable_kept_pending"),
        pytest.param(OSError("ssh down"), False, True, [], id="unreachable_kept_pending"),
    ],
)
@pytest.mark.asyncio
async def test_a_pending_stop_reads_the_pods_mount_on_the_host_and_never_stops_on_an_unknown(
    docker_service, monkeypatch, probe, stopped, kept, stops
):
    # gateway review: a start of the still-running pod remounted it (same run id) but its record outlived it; the
    # mount is read from the host, not from a program the renter controls inside the pod
    docker_service.redis_service.hget = AsyncMock(return_value=_pending_record(plaintext_path="/workspace"))
    docker_service._prepare_known_hosts_policy = AsyncMock(return_value=Mock())
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    if isinstance(probe, Exception):
        run = AsyncMock(side_effect=probe)
        monkeypatch.setattr(docker_service_module, "_run_on_own_ssh_connection", run)
    else:
        run = _mount_reads(docker_service, monkeypatch, probe.exit_status)
    client = docker_service.rental_docker_client_factory.client
    client.running = True

    result = await docker_service.retry_half_started_stop(
        executor_info=Mock(uuid="exec-1"), private_key="private-key", pod_id="pod-id", default_extra={}
    )

    assert result is stopped
    assert client.stopped_containers == stops
    assert client.exec_specs == []  # nothing run inside the pod
    assert run.await_args_list[0].args[1] == docker_service_module._encrypted_mount_probe("cid", "/workspace")
    assert (docker_service.redis_service.forget_half_started_stop.await_count == 0) is kept


@pytest.mark.asyncio
async def test_a_pending_stop_never_trusts_a_mount_read_over_an_unpinned_connection(docker_service, monkeypatch):
    # gateway review: a policy that could not be built (fail-open default) let an impersonating host report the mount
    run = _mount_reads(docker_service, monkeypatch, 0)
    docker_service._prepare_known_hosts_policy = AsyncMock(return_value=None)
    docker_service.redis_service.hget = AsyncMock(return_value=_pending_record(plaintext_path="/workspace"))
    client = docker_service.rental_docker_client_factory.client
    client.running = True

    result = await docker_service.retry_half_started_stop(
        executor_info=Mock(uuid="exec-1"), private_key="private-key", pod_id="pod-id", default_extra={}
    )

    assert result is False
    run.assert_not_awaited()
    assert client.stopped_containers == []
    docker_service.redis_service.forget_half_started_stop.assert_not_awaited()


@pytest.mark.parametrize(
    ("exit_status", "stops", "kept"),
    [
        pytest.param(1, ["cid"], False, id="restarted_unmounted_stopped"),
        pytest.param(0, [], False, id="restarted_remounted_left_running"),
        pytest.param(3, [], True, id="restarted_unread_kept_pending"),
        # gateway review: a plain local volume at the recorded path, restarted by Docker, is another run: left running
        pytest.param(2, [], False, id="restarted_plain_volume_left_running"),
    ],
)
@pytest.mark.asyncio
async def test_a_pending_stop_follows_its_container_across_a_docker_restart(
    docker_service, monkeypatch, exit_status, stops, kept
):
    # gateway review: unless-stopped restarted the half-started run (same id, new StartedAt) before the retry
    monkeypatch.setattr("services.docker_service._HALF_STARTED_STOP_RETRY_SEC", 0)
    _mount_reads(docker_service, monkeypatch, exit_status)
    docker_service.redis_service.hget = AsyncMock(return_value=_pending_record(plaintext_path="/workspace"))
    client = docker_service.rental_docker_client_factory.client
    client.running = True
    client.identity = "cid@2026-11-16T14:03:00Z"

    await docker_service.retry_half_started_stop(
        executor_info=Mock(uuid="exec-1"), private_key="private-key", pod_id="pod-id", default_extra={}
    )

    assert client.stopped_containers == stops
    assert (docker_service.redis_service.forget_half_started_stop.await_count == 0) is kept


@pytest.mark.asyncio
async def test_a_pending_stop_stops_the_container_it_read_not_one_that_took_its_name_since(docker_service, monkeypatch):
    # gateway review: a replacement created under the pod's name between the mount read and the stop is not reached
    monkeypatch.setattr("services.docker_service._HALF_STARTED_STOP_RETRY_SEC", 0)
    run = _mount_reads(docker_service, monkeypatch, 1)
    docker_service.redis_service.hget = AsyncMock(return_value=_pending_record(plaintext_path="/workspace"))
    client = docker_service.rental_docker_client_factory.client
    client.running = True

    host = run.side_effect

    async def replaced_after_the_read(connect, command, timeout):
        if "flock -n -x" not in command:  # the mount read; the fenced stop then names the id it read
            client.identity = "replacement-cid@2026-11-16T14:05:00Z"
        return await host(connect, command, timeout)

    run.side_effect = replaced_after_the_read

    await docker_service.retry_half_started_stop(
        executor_info=Mock(uuid="exec-1"), private_key="private-key", pod_id="pod-id", default_extra={}
    )

    assert run.await_args_list[0].args[1] == docker_service_module._encrypted_mount_probe("cid", "/workspace")
    assert client.stopped_containers == ["cid"]


@pytest.mark.asyncio
async def test_a_pending_stop_retry_waits_for_an_edit_undo_bringing_the_pod_back(
    docker_service, monkeypatch, fresh_half_started_stop_state
):
    # gateway review: the undo of a failed edit restarts and remounts the container; the retry must not read it
    # unmounted before the undo and stop it after
    _mount_reads(docker_service, monkeypatch, 0)
    docker_service.redis_service.hget = AsyncMock(return_value=_pending_record(plaintext_path="/workspace"))
    client = docker_service.rental_docker_client_factory.client
    in_undo = asyncio.Event()
    release = asyncio.Event()

    async def remount_after_start(**kwargs):
        in_undo.set()
        await release.wait()

    docker_service._restore_mount_and_sshd_after_start = remount_after_start
    undo = asyncio.create_task(
        docker_service._bring_up_existing_container(
            executor_info=Mock(uuid="exec-1"),
            private_key="private-key",
            docker_client=client,
            ssh_client=AsyncMock(),
            container_name="pod_test",
            local_volume_path="/workspace",
            pod_id="pod-id",
            default_extra={},
        )
    )
    await in_undo.wait()
    retry = asyncio.create_task(
        docker_service.retry_half_started_stop(
            executor_info=Mock(uuid="exec-1"), private_key="private-key", pod_id="pod-id", default_extra={}
        )
    )
    await asyncio.sleep(0.01)
    assert not retry.done() and docker_service.redis_service.hget.await_count == 0  # waits on the undo's lock

    release.set()
    await undo
    assert await retry is True

    assert client.stopped_containers == []  # read after the undo: mounted, left running


@pytest.mark.parametrize(
    ("identities", "stops"),
    [
        # an edit's park renamed the recorded run aside: its name finds nothing, its id still runs it
        pytest.param({"cid": _RUN, "pod_test": None}, ["cid"], id="renamed"),
        # renamed aside and a replacement took the name: only the recorded id is stopped
        pytest.param({"cid": _RUN, "pod_test": "other-cid@2026-11-16T14:03:00Z"}, ["cid"], id="replaced"),
        pytest.param({"cid": None, "pod_test": None}, [], id="removed"),
    ],
)
@pytest.mark.asyncio
async def test_a_pending_stop_follows_the_recorded_container_by_its_id(docker_service, monkeypatch, identities, stops):
    monkeypatch.setattr("services.docker_service._HALF_STARTED_STOP_RETRY_SEC", 0)
    _mount_reads(docker_service, monkeypatch, 1)
    docker_service.redis_service.hget = AsyncMock(return_value=_pending_record(plaintext_path="/workspace"))
    client = docker_service.rental_docker_client_factory.client
    client.running = True
    client.identities = identities

    assert await docker_service.retry_half_started_stop(
        executor_info=Mock(uuid="exec-1"), private_key="private-key", pod_id="pod-id", default_extra={}
    )

    assert client.stopped_containers == stops
    docker_service.redis_service.forget_half_started_stop.assert_awaited_once_with("exec-1", "pod-id:cid")


def _bring_up_by(holder: str, service, client):
    if holder == "start":
        return _start_existing(service)
    return service._bring_up_existing_container(
        executor_info=Mock(uuid="exec-1"),
        private_key="private-key",
        docker_client=client,
        ssh_client=AsyncMock(),
        container_name="pod_test",
        local_volume_path="/workspace",
        pod_id="pod-id",
        default_extra={},
    )


def _name_taken_by_a_running_replacement(client):
    """`pod_test` was a stopped run, then a running replacement took the name before the id read."""
    client.identities = {"pod_test": "new@2026-11-18T11:00:00Z", "new": "new@2026-11-18T11:00:00Z"}

    async def state_of(*, container_name):
        running = container_name == "new"
        return ContainerStateSnapshot(
            status="running" if running else "exited", running=running, restarting=False, exit_code=0,
            restart_count=0, error=None, oom_killed=False,
        )

    client.inspect_container_state = state_of


@pytest.mark.parametrize("holder", ["start", "edit_rollback"])
@pytest.mark.asyncio
async def test_a_failed_bring_up_judges_the_container_it_started_not_the_one_the_name_had(
    docker_service, monkeypatch, fresh_half_started_stop_state, holder
):
    # the state is read by the id the start runs: a replacement already running is not this start's to stop
    _let_starts_succeed(docker_service, monkeypatch)
    docker_service._restore_mount_and_sshd_after_start = AsyncMock(side_effect=RuntimeError("remount failed"))
    client = docker_service.rental_docker_client_factory.client
    _name_taken_by_a_running_replacement(client)

    with pytest.raises(RuntimeError, match="remount failed"):
        await _bring_up_by(holder, docker_service, client)

    assert client.started_containers == ["new"]
    assert client.stopped_containers == []


@pytest.mark.parametrize("holder", ["start", "edit_rollback"])
@pytest.mark.asyncio
async def test_a_bring_up_remounts_the_container_it_started_by_id(
    docker_service, monkeypatch, fresh_half_started_stop_state, holder
):
    # by name, the remount would read whatever holds the name now and could pass without mounting this run
    _let_starts_succeed(docker_service, monkeypatch)
    client = docker_service.rental_docker_client_factory.client
    client.running = False

    await _bring_up_by(holder, docker_service, client)

    assert client.started_containers == ["cid"]
    assert docker_service._restore_mount_and_sshd_after_start.await_args.kwargs["container_name"] == "cid"


def _process_sharing(docker_service, redis_service):
    """Another DockerService on the same host and the same Redis: the connector beside the validator."""
    other = DockerService(
        ssh_service=Mock(),
        redis_service=redis_service,
        attestation_service=Mock(),
        rental_docker_client_factory=docker_service.rental_docker_client_factory,
    )
    other._read_host_pid_max = AsyncMock(return_value=4_194_304)
    other._hold_pod_start_host_lock = no_host_start_lock
    return other


def _hold_pod(service, holder: str, client):
    if holder == "start":
        return _start_existing(service)
    common = dict(container_name="pod_test", local_volume_path="/workspace", pod_id="pod-id", default_extra={})
    if holder == "edit_rollback":
        return service._bring_up_existing_container(
            executor_info=Mock(uuid="exec-1"),
            private_key="private-key",
            docker_client=client,
            ssh_client=AsyncMock(),
            **common,
        )
    return service.restore_volume_mount_of_running_container(
        ssh_client=AsyncMock(), executor_info=Mock(uuid="exec-1"), private_key="private-key", **common
    )


@pytest.mark.parametrize("holder", ["start", "edit_rollback", "running_remount"])
@pytest.mark.asyncio
async def test_a_pending_stop_retry_in_one_process_waits_for_the_other_process_bringing_the_pod_up(
    docker_service, monkeypatch, fresh_half_started_stop_state, holder
):
    # validator and connector are separate processes: the exclusion is the Redis lock both take, not a local one
    monkeypatch.setattr(aioredis.lock.Lock, "reacquire", lambda self: self.redis.pexpire(self.name, int(self.timeout * 1000)))
    monkeypatch.setattr(aioredis.lock.Lock, "do_release", lambda self, expected_token: self.redis.delete(self.name))
    redis_service = RedisService.__new__(RedisService)
    redis_service.redis = FakeRedis(server=FakeServer())
    connector = _process_sharing(docker_service, docker_service.redis_service)
    docker_service.redis_service.pod_start_stop_lock = redis_service.pod_start_stop_lock
    _let_starts_succeed(docker_service, monkeypatch)
    _mount_reads(docker_service, monkeypatch, 0)  # read after the bring-up: mounted
    monkeypatch.setattr(docker_service_module, "_can_remount_encrypted_volume", lambda path: True)
    docker_service.redis_service.hget = AsyncMock(return_value=_pending_record(plaintext_path="/workspace"))
    client = docker_service.rental_docker_client_factory.client
    client.running = holder == "running_remount"
    in_bring_up, release = asyncio.Event(), asyncio.Event()

    async def remount(**kwargs):
        in_bring_up.set()
        await release.wait()

    connector._restore_mount_and_sshd_after_start = remount
    bring_up = asyncio.create_task(_hold_pod(connector, holder, client))
    await in_bring_up.wait()
    retry = asyncio.create_task(
        docker_service.retry_half_started_stop(
            executor_info=Mock(uuid="exec-1"), private_key="private-key", pod_id="pod-id", default_extra={}
        )
    )
    await asyncio.sleep(0.5)
    assert not retry.done() and docker_service.redis_service.hget.await_count == 0  # waits on the other's lock

    release.set()
    await bring_up
    assert await retry is True

    assert client.stopped_containers == []  # read once the pod was back up and mounted: left running


@pytest.mark.asyncio
async def test_a_pending_stop_stays_pending_without_its_stop_while_the_pod_lock_cannot_be_taken(docker_service, monkeypatch):
    # Redis unreachable: a start elsewhere could remount the pod between the read and the stop
    monkeypatch.setattr(aioredis.lock.Lock, "acquire", AsyncMock(side_effect=redis.exceptions.ConnectionError("down")))
    redis_service = RedisService.__new__(RedisService)
    redis_service.redis = FakeRedis(server=FakeServer())
    docker_service.redis_service.pod_start_stop_lock = redis_service.pod_start_stop_lock
    docker_service.redis_service.hget = AsyncMock(return_value=_pending_record(plaintext_path="/workspace"))
    client = docker_service.rental_docker_client_factory.client
    client.running = True

    assert await docker_service.retry_half_started_stop(
        executor_info=Mock(uuid="exec-1"), private_key="private-key", pod_id="pod-id", default_extra={}
    ) is False

    assert client.stopped_containers == []
    docker_service.redis_service.forget_half_started_stop.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_edit_undo_cancelled_mid_start_keeps_the_pod_lock_until_the_start_is_drained_and_stopped(
    docker_service, monkeypatch, fresh_half_started_stop_state
):
    # gateway review: the undo's deadline cancels it while the SDK start still runs in its thread; a retry let in then
    # would confirm the stopped container and drop its record, and the late start would leave it up without its mount
    monkeypatch.setattr("services.docker_service._HALF_STARTED_STOP_RETRY_SEC", 0)
    _mount_reads(docker_service, monkeypatch, 1)
    docker_service.redis_service.hget = AsyncMock(return_value=_pending_record(plaintext_path="/workspace"))
    client = docker_service.rental_docker_client_factory.client
    client.running = False
    in_start, finish_start = asyncio.Event(), asyncio.Event()
    start = client.start

    async def slow_start(**kwargs):
        in_start.set()
        await finish_start.wait()
        await start(**kwargs)

    client.start = slow_start
    undo = asyncio.create_task(_hold_pod(docker_service, "edit_rollback", client))
    await in_start.wait()
    undo.cancel()
    retry = asyncio.create_task(
        docker_service.retry_half_started_stop(
            executor_info=Mock(uuid="exec-1"), private_key="private-key", pod_id="pod-id", default_extra={}
        )
    )
    await asyncio.sleep(0.01)
    assert docker_service.redis_service.hget.await_count == 0  # the cancelled undo still holds the lock

    finish_start.set()
    with pytest.raises(asyncio.CancelledError):
        await undo
    await retry
    # the late start was put back down by the undo itself, under its lock, before the retry read anything
    assert client.running is False and client.stopped_containers[0] == "cid"


@pytest.mark.parametrize("unreadable", ["identity", "state"])
@pytest.mark.asyncio
async def test_an_edit_undo_that_cannot_read_the_parked_container_does_not_start_it(
    docker_service, fresh_half_started_stop_state, unreadable
):
    # a start the cleanup could not follow by its id would be left up without its remount
    client = docker_service.rental_docker_client_factory.client
    client.running = False
    if unreadable == "identity":
        client.identity_error = RuntimeError("docker down")
    else:
        client.inspect_container_state = AsyncMock(side_effect=RuntimeError("docker down"))

    with pytest.raises(RuntimeError, match="docker down"):
        await _hold_pod(docker_service, "edit_rollback", client)

    assert client.started_containers == [] and client.running is False


@pytest.mark.asyncio
async def test_a_pending_stop_drops_a_container_re_created_under_its_name_without_reading_it(
    docker_service, monkeypatch
):
    run = _mount_reads(docker_service, monkeypatch, 1)
    docker_service.redis_service.hget = AsyncMock(return_value=_pending_record(plaintext_path="/workspace"))
    client = docker_service.rental_docker_client_factory.client
    client.running = True
    client.identities = {"cid": None, "pod_test": "other-cid@2026-11-16T14:03:00Z"}

    assert await docker_service.retry_half_started_stop(
        executor_info=Mock(uuid="exec-1"), private_key="private-key", pod_id="pod-id", default_extra={}
    )

    run.assert_not_awaited()
    assert client.stopped_containers == []
    docker_service.redis_service.forget_half_started_stop.assert_awaited_once_with("exec-1", "pod-id:cid")


@pytest.mark.parametrize(
    ("exit_status", "stops", "kept"),
    [
        pytest.param(1, ["cid"], False, id="encrypted_volume_unmounted_stopped"),
        pytest.param(3, [], True, id="mounted_somewhere_or_unread_kept_pending"),
    ],
)
@pytest.mark.asyncio
async def test_a_pending_stop_without_a_recorded_path_never_takes_a_mount_as_its_own(
    docker_service, monkeypatch, exit_status, stops, kept
):
    # gateway review: a stale-mount recovery recorded "" and a later start remounted the same run at the real path
    monkeypatch.setattr("services.docker_service._HALF_STARTED_STOP_RETRY_SEC", 0)
    run = _mount_reads(docker_service, monkeypatch, exit_status)
    docker_service.redis_service.hget = AsyncMock(return_value=_pending_record(plaintext_path=""))
    client = docker_service.rental_docker_client_factory.client
    client.running = True

    await docker_service.retry_half_started_stop(
        executor_info=Mock(uuid="exec-1"), private_key="private-key", pod_id="pod-id", default_extra={}
    )

    assert run.await_args_list[0].args[1] == docker_service_module._encrypted_mount_probe("cid", "")
    assert client.stopped_containers == stops
    assert (docker_service.redis_service.forget_half_started_stop.await_count == 0) is kept


@pytest.mark.parametrize(
    ("mounts", "exit_status"),
    [
        # gateway review: with no recorded path a mount cannot be checked against the rental's destination
        pytest.param("/lium-cipher /lium-cipher ext4 rw 0 0\n/lium-cipher /data fuse.gocryptfs rw 0 0\n", 3, id="mounted_at_an_unchecked_path"),
        pytest.param("/dev/vda1 /lium-cipher ext4 rw 0 0\n", 1, id="encrypted_volume_unmounted"),
        pytest.param("/dev/vda1 /etc/hosts ext4 rw 0 0\n", 2, id="no_encrypted_volume"),
    ],
)
def test_the_mount_probe_without_a_path_tells_unmounted_no_encrypted_volume_and_unchecked_mount(tmp_path, mounts, exit_status):
    docker = tmp_path / "docker"
    docker.write_text("#!/bin/sh\necho 4242\n")
    docker.chmod(0o755)
    (tmp_path / "4242").write_text(mounts)
    probe = docker_service_module._encrypted_mount_probe("pod_test", "")
    probe = probe.replace("/usr/bin/docker", str(docker)).replace('"/proc/$p/mounts"', f'"{tmp_path}/$p"')

    completed = subprocess.run(["sh", "-c", probe], capture_output=True, check=False)

    assert completed.returncode == exit_status, completed.stderr


@pytest.mark.parametrize(
    ("pid", "mounts", "exit_status"),
    [
        pytest.param(
            "4242",
            "/dev/vda1 /lium-cipher ext4 rw 0 0\n/lium-cipher /workspace fuse.gocryptfs rw 0 0\n",
            0,
            id="own_mount",
        ),
        pytest.param(
            "4242",
            "/dev/vda1 /lium-cipher ext4 rw 0 0\n/lium-cipher /elsewhere fuse.gocryptfs rw 0 0\n",
            1,
            id="other_target",
        ),
        pytest.param(
            "4242", "/dev/vda1 /lium-cipher ext4 rw 0 0\n/lium-cipher /workspace ext4 rw 0 0\n", 1, id="not_gocryptfs"
        ),
        # a Docker restart keeps the ciphertext volume at /lium-cipher and drops the gocryptfs mount
        pytest.param("4242", "/dev/vda1 /lium-cipher ext4 rw 0 0\n", 1, id="encrypted_restarted_unmounted"),
        # gateway review: a plain local volume at the recorded path has no /lium-cipher: nothing written unencrypted
        pytest.param("4242", "/dev/vda1 /workspace ext4 rw 0 0\n", 2, id="plain_volume"),
        pytest.param("0", None, 1, id="not_running"),
        pytest.param(None, None, 3, id="inspect_failed"),
        pytest.param("4242", None, 3, id="mount_table_unreadable"),
    ],
)
def test_the_encrypted_mount_probe_reads_the_pods_mount_table_on_the_host(tmp_path, pid, mounts, exit_status):
    docker = tmp_path / "docker"
    docker.write_text(f"#!/bin/sh\n{'echo ' + pid if pid is not None else 'exit 1'}\n")
    docker.chmod(0o755)
    if mounts is not None:
        (tmp_path / "4242").write_text(mounts)
    probe = docker_service_module._encrypted_mount_probe("cid", "/workspace")
    assert '"/proc/$p/mounts"' in probe and probe.startswith("p=$(/usr/bin/docker inspect")
    probe = probe.replace("/usr/bin/docker", str(docker)).replace('"/proc/$p/mounts"', f'"{tmp_path}/$p"')

    completed = subprocess.run(["sh", "-c", probe], capture_output=True, check=False)

    assert completed.returncode == exit_status, completed.stderr


@pytest.mark.asyncio
async def test_a_cancelled_pending_stop_keeps_the_pod_lock_until_its_stop_is_done(
    docker_service, monkeypatch, fresh_half_started_stop_state
):
    # gateway review: the check's deadline cancelled the retry mid-stop and a start remounted before that stop landed
    _let_starts_succeed(docker_service, monkeypatch)
    run = _mount_reads(docker_service, monkeypatch)
    client = docker_service.rental_docker_client_factory.client
    client.running = True
    in_stop = asyncio.Event()
    release = asyncio.Event()
    host = run.side_effect

    async def slow_fenced_stop(connect, command, timeout):
        if "flock -n -x" in command:
            in_stop.set()
            await release.wait()
        return await host(connect, command, timeout)

    run.side_effect = slow_fenced_stop
    retry = asyncio.create_task(
        docker_service.retry_half_started_stop(
            executor_info=Mock(uuid="exec-1"),
            private_key="private-key",
            pod_id="pod-id",
            default_extra={},
            recorded=("pod_test", _RUN, _RECORDED_AT, ""),
        )
    )
    await in_stop.wait()
    retry.cancel()
    with pytest.raises(asyncio.CancelledError):
        await retry
    start = asyncio.create_task(_start_existing(docker_service, executor_uuid="exec-1"))
    await asyncio.sleep(0.01)
    assert client.started_containers == []  # the start waits for the stop still in flight

    release.set()
    await start
    assert client.stopped_containers == ["cid"] and client.started_containers == ["cid"]
    assert client.running is True


@pytest.mark.asyncio
async def test_retry_half_started_stop_does_nothing_without_a_mark(docker_service):
    docker_service.redis_service.hget = AsyncMock(return_value=None)

    assert (
        await docker_service.retry_half_started_stop(
            executor_info=Mock(uuid="exec-1"), private_key="private-key", pod_id="pod-id", default_extra={}
        )
        is None
    )
    assert docker_service.rental_docker_client_factory.client.stopped_containers == []


@pytest.mark.asyncio
async def test_start_container_fails_when_encrypted_volume_inspect_fails(docker_service, monkeypatch):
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
    docker_service.setup_encrypted_local_volume = AsyncMock()
    monkeypatch.setattr(
        docker_service,
        "_encrypted_local_volume_name",
        AsyncMock(side_effect=RuntimeError("docker inspect failed")),
    )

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
    docker_service.setup_encrypted_local_volume.assert_not_awaited()
    docker_service.install_open_ssh_server_and_start_ssh_service_with_rental_docker.assert_not_awaited()


@pytest.mark.asyncio
async def test_stop_container_sdk_failure_returns_failed_request_without_shell_fallback(
    docker_service,
    monkeypatch,
):
    docker_service.ssh_service.decrypt_payload.return_value = "private-key"
    docker_service._prepare_known_hosts_policy = AsyncMock(return_value=None)
    docker_service.rental_docker_client_factory.client.stop_error = Exception(
        "SDK stop failed"
    )
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    connect_mock = Mock(side_effect=AssertionError("asyncssh fallback is not allowed"))
    monkeypatch.setattr("services.docker_service.asyncssh.connect", connect_mock)

    payload = ContainerStopRequest(
        miner_hotkey="miner-hotkey",
        miner_address="127.0.0.1",
        miner_port=8000,
        executor_id=str(uuid4()),
        pod_id="pod-id",
        container_name="pod_test",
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

    result = await docker_service.stop_container(
        payload,
        executor_info,
        Mock(ss58_address="validator-hotkey"),
        "encrypted-private-key",
    )

    assert isinstance(result, FailedContainerRequest)
    # DAH-5510: Docker's own error reaches the backend, the renter-facing headline stays bare
    assert "SDK stop failed" in result.detail and "SDK stop failed" not in result.msg
    assert connect_mock.call_count == 0
    assert docker_service.rental_docker_client_factory.client.stopped_containers == [
        "pod_test"
    ]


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


@pytest.mark.asyncio
async def test_create_container_missing_host_key_reports_sdk_host_key_failure_step(
    docker_service,
    monkeypatch,
):
    docker_service.ssh_service.decrypt_payload.return_value = "private-key"
    docker_service.redis_service.add_pending_pod = AsyncMock()
    docker_service.redis_service.remove_pending_pod = AsyncMock()
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr(
        docker_service,
        "generate_portMappings",
        AsyncMock(return_value=([(22, 20001, 20001)], None)),
    )
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    connect_mock = Mock(side_effect=AssertionError("asyncssh connect is not expected"))
    monkeypatch.setattr("services.docker_service.asyncssh.connect", connect_mock)
    monkeypatch.setattr(docker_service, "finish_stream_logs", AsyncMock())

    payload = ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        docker_image="daturaai/pytorch:test",
        user_public_keys=["ssh-ed25519 test-key"],
        gpu_uuids=["GPU-test"],
        cpu_count=1,
        memory_gb=1,
        volume_limit_gb=2,
        storage_limit_gb=1,
        available_ports=[PayloadPortMapping(internal_port=20001, external_port=20001)],
        pod_mapping=[],
        active_container_names=[],
        active_volume_names=[],
    )

    result = await docker_service.create_container(
        payload=payload,
        executor_info=_executor_without_host_key(payload.executor_id),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.error_type == FailedContainerErrorTypes.ContainerCreationFailed
    assert result.failure_step == "docker_sdk_ssh_host_key"
    # DAH-2475: the diagnosis rides in `detail` (ops-only); `msg` is the renter-safe headline.
    assert "missing ssh_host_key" in result.detail
    assert result.msg == "Failed create_container"
    docker_service.finish_stream_logs.assert_awaited_once()
    docker_service.redis_service.remove_pending_pod.assert_awaited_once_with(
        payload.miner_hotkey,
        payload.executor_id,
        payload.pod_id,
        command_id=payload.command_id,
    )
    assert docker_service.rental_docker_client_factory.connect_calls == []
    assert connect_mock.call_count == 0


@pytest.mark.asyncio
async def test_clean_containers_active_siblings_not_removed(docker_service, retry_ssh_mock):
    """Active sibling containers listed in active_container_names must be preserved."""
    # Arrange
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_run_result(
        "pod_abc123\npod_sibling1\npod_sibling2\n"
    ))

    # Act
    await docker_service.clean_existing_containers(
        ssh_client=ssh_client,
        default_extra={},
        pod_name="pod_abc123",
        active_container_names=["pod_sibling1", "pod_sibling2"],
    )

    # Assert — only target pod removed, active siblings preserved
    rm_command = retry_ssh_mock.call_args_list[0][0][1]
    assert "pod_abc123" in rm_command
    assert "pod_sibling1" not in rm_command
    assert "pod_sibling2" not in rm_command


@pytest.mark.asyncio
async def test_clean_containers_stale_pods_removed(docker_service, retry_ssh_mock):
    """Stale pod_ containers not in active list should be cleaned up."""
    # Arrange
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_run_result(
        "pod_target\npod_stale_orphan\npod_active_sibling\nsome_other_container\n"
    ))

    # Act
    await docker_service.clean_existing_containers(
        ssh_client=ssh_client,
        default_extra={},
        pod_name="pod_target",
        active_container_names=["pod_active_sibling"],
    )

    # Assert — target + stale orphan removed; active sibling and non-pod container kept
    rm_command = retry_ssh_mock.call_args_list[0][0][1]
    assert "pod_target" in rm_command
    assert "pod_stale_orphan" in rm_command
    assert "pod_active_sibling" not in rm_command
    # non-pod containers are never touched
    assert "some_other_container" not in rm_command


@pytest.mark.asyncio
async def test_clean_containers_stale_fillers_removed(docker_service, retry_ssh_mock):
    """Stale filler_ containers are removed before creating a new container."""
    # Arrange
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_run_result(
        "pod_target\nfiller_stale\nfiller_active\nsome_other_container\n"
    ))

    # Act
    await docker_service.clean_existing_containers(
        ssh_client=ssh_client,
        default_extra={},
        pod_name="pod_target",
        active_container_names=["filler_active"],
    )

    # Assert
    rm_command = retry_ssh_mock.call_args_list[0][0][1]
    assert "pod_target" in rm_command
    assert "filler_stale" in rm_command
    assert "filler_active" not in rm_command
    assert "some_other_container" not in rm_command

    volume_command = retry_ssh_mock.call_args_list[1][0][1]
    assert "volume_target" in volume_command
    assert "volume_stale" in volume_command
    assert "volume_filler_stale" not in volume_command


@pytest.mark.asyncio
async def test_clean_containers_removes_young_unknown_filler(docker_service, retry_ssh_mock):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_run_result("pod_target\nfiller_young\n"))

    await docker_service.clean_existing_containers(
        ssh_client=ssh_client,
        default_extra={},
        pod_name="pod_target",
        active_container_names=[],
    )

    rm_command = retry_ssh_mock.call_args_list[0][0][1]
    assert "pod_target" in rm_command
    assert "filler_young" in rm_command


@pytest.mark.asyncio
async def test_clean_containers_none_fallback_removes_all_pods(docker_service, retry_ssh_mock):
    """When active_container_names is None (old backend), all pod_ containers are removed."""
    # Arrange
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_run_result(
        "pod_target\npod_other_pod\nsome_container\n"
    ))

    # Act
    await docker_service.clean_existing_containers(
        ssh_client=ssh_client,
        default_extra={},
        pod_name="pod_target",
        active_container_names=None,
    )

    # Assert — old behavior: all pod_ containers removed, non-pod containers untouched
    rm_command = retry_ssh_mock.call_args_list[0][0][1]
    assert "pod_target" in rm_command
    assert "pod_other_pod" in rm_command
    assert "some_container" not in rm_command


@pytest.mark.asyncio
async def test_clean_containers_targeted_volume_rm(docker_service, retry_ssh_mock):
    """Volume cleanup removes volumes for all removed containers, not prune -af."""
    # Arrange
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_run_result(
        "pod_target\npod_stale\npod_active_sibling\n"
    ))

    # Act
    await docker_service.clean_existing_containers(
        ssh_client=ssh_client,
        default_extra={},
        pod_name="pod_target",
        clear_volume=True,
        active_container_names=["pod_active_sibling"],
    )

    # Assert — two calls: container rm + volume rm for all removed containers
    assert retry_ssh_mock.call_count == 2
    volume_command = retry_ssh_mock.call_args_list[1][0][1]
    assert "volume_target" in volume_command
    assert "volume_stale" in volume_command
    assert "volume_active_sibling" not in volume_command
    assert "volume prune" not in volume_command


@pytest.mark.asyncio
async def test_clean_containers_empty_active_list_uses_targeted_volume_rm(docker_service, retry_ssh_mock):
    """Container cleanup never runs global docker volume prune."""
    # Arrange
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_run_result(
        "pod_target\npod_stale\n"
    ))

    # Act
    await docker_service.clean_existing_containers(
        ssh_client=ssh_client,
        default_extra={},
        pod_name="pod_target",
        clear_volume=True,
        active_container_names=[],
    )

    # Assert — targeted volume rm, not global prune
    assert retry_ssh_mock.call_count == 2
    volume_command = retry_ssh_mock.call_args_list[1][0][1]
    assert "volume_target" in volume_command
    assert "volume_stale" in volume_command
    assert "volume prune" not in volume_command


@pytest.mark.asyncio
async def test_clean_containers_respects_active_volume_names(docker_service, retry_ssh_mock):
    """Backend-known pod volumes are skipped even if the pod container is removed."""
    # Arrange
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_run_result(
        "pod_target\npod_rebooting\n"
    ))

    # Act
    await docker_service.clean_existing_containers(
        ssh_client=ssh_client,
        default_extra={},
        pod_name="pod_target",
        clear_volume=True,
        active_container_names=[],
        active_volume_names=["volume_rebooting"],
    )

    # Assert
    volume_command = retry_ssh_mock.call_args_list[1][0][1]
    assert "volume_target" in volume_command
    assert "volume_rebooting" not in volume_command
    assert "volume prune" not in volume_command


@pytest.mark.asyncio
async def test_clean_stale_vloopback_volumes_skips_mounted_and_backend_known(
    docker_service,
    retry_ssh_mock,
):
    """Only unmounted vloopback volumes absent from backend's skip list are removed."""
    # Arrange
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(
        side_effect=[
            _make_ssh_command_result(
                stdout=(
                    "volume_orphan vloopback:latest\n"
                    "volume_mounted vloopback\n"
                    "volume_backend_known vloopback:latest\n"
                    "hc_probe vloopback:latest\n"
                    "custom_loopback vloopback:latest\n"
                    "volume_local local\n"
                    "volume_other other:latest\n"
                )
            ),
            _make_ssh_command_result(stdout="volume_mounted\n"),
        ]
    )

    # Act
    await docker_service.clean_stale_vloopback_volumes(
        ssh_client=ssh_client,
        default_extra={},
        skip_volume_names={"volume_backend_known"},
    )

    # Assert
    assert retry_ssh_mock.call_count == 1
    volume_command = retry_ssh_mock.call_args_list[0][0][1]
    assert "volume_orphan" in volume_command
    assert "volume_mounted" not in volume_command
    assert "volume_backend_known" not in volume_command
    assert "hc_probe" not in volume_command
    assert "custom_loopback" not in volume_command
    assert "volume_local" not in volume_command
    assert "volume_other" not in volume_command


@pytest.mark.asyncio
@pytest.mark.parametrize("driver", ["vloopback:latest", "vloopback:v2"])
async def test_clean_stale_vloopback_volumes_accepts_tagged_driver(
    docker_service,
    retry_ssh_mock,
    driver,
):
    """Docker reports plugin drivers with tags, for example vloopback:latest."""
    # Arrange
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(
        side_effect=[
            _make_ssh_command_result(stdout=f"volume_tagged {driver}\n"),
            _make_ssh_command_result(stdout=""),
        ]
    )

    # Act
    await docker_service.clean_stale_vloopback_volumes(
        ssh_client=ssh_client,
        default_extra={},
    )

    # Assert
    assert retry_ssh_mock.call_count == 1
    assert "volume_tagged" in retry_ssh_mock.call_args_list[0][0][1]


@pytest.mark.asyncio
async def test_create_container_cleans_stale_vloopback_when_active_volumes_missing(
    docker_service,
    monkeypatch,
):
    """Connector requests may omit active_volume_names; cleanup should still run."""
    # Arrange
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result())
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
        AsyncMock(return_value=([(22, 20001, 20001)], None)),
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
    monkeypatch.setattr(docker_service, "check_container_running", AsyncMock(return_value=True))
    monkeypatch.setattr(docker_service, "stream_log", AsyncMock())
    monkeypatch.setattr(docker_service, "finish_stream_logs", AsyncMock())
    monkeypatch.setattr(docker_service, "handle_stream_logs", AsyncMock())

    payload = ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        docker_image="daturaai/pytorch:test",
        user_public_keys=["ssh-ed25519 test-key"],
        gpu_uuids=["GPU-test"],
        cpu_count=1,
        memory_gb=1,
        volume_limit_gb=2,
        storage_limit_gb=1,
        available_ports=[PayloadPortMapping(internal_port=20001, external_port=20001)],
        pod_mapping=[],
        active_container_names=[],
        active_volume_names=None,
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
    keypair = Mock(ss58_address="validator-hotkey")

    # Act
    await docker_service.create_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted",
    )

    # Assert
    docker_service.clean_stale_vloopback_volumes.assert_awaited_once()
    assert docker_service.clean_stale_vloopback_volumes.await_args.kwargs[
        "skip_volume_names"
    ] == set()
    run_spec = docker_service.rental_docker_client_factory.client.run_specs[-1]
    assert any(
        volume.source == f"volume_{payload.pod_id}"
        for volume in run_spec.volumes
    )


@pytest.mark.asyncio
async def test_create_container_clears_pending_pod_after_successful_filler_create(
    docker_service,
    monkeypatch,
):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result())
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
    monkeypatch.setattr(docker_service, "check_container_running", AsyncMock(return_value=True))
    monkeypatch.setattr(docker_service, "stream_log", AsyncMock())
    monkeypatch.setattr(docker_service, "finish_stream_logs", AsyncMock())
    monkeypatch.setattr(docker_service, "handle_stream_logs", AsyncMock())

    payload = ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.FILLER,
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
    keypair = Mock(ss58_address="validator-hotkey")

    await docker_service.create_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted",
    )

    docker_service.redis_service.remove_pending_pod.assert_awaited_once_with(
        payload.miner_hotkey,
        payload.executor_id,
        payload.pod_id,
        command_id=payload.command_id,
    )


@pytest.mark.asyncio
async def test_create_container_uses_keepalives_and_sdk_pull(
    docker_service,
    monkeypatch,
):
    ssh_client = AsyncMock()

    # DAH-1524: the pull is now preceded by a `docker image inspect` probe.
    # Report the image as ABSENT (exit !=0) so the pull this test asserts on
    # still runs; all other ssh commands succeed.
    def _ssh_run_side(cmd, *args, **kwargs):
        if "image inspect" in cmd:
            return _make_ssh_command_result(exit_status=1)
        return _make_ssh_command_result()

    ssh_client.run = AsyncMock(side_effect=_ssh_run_side)
    connect_mock = Mock(return_value=DummySSHConnectionManager(ssh_client))
    monkeypatch.setattr("services.docker_service.asyncssh.connect", connect_mock)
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
    monkeypatch.setattr(docker_service, "check_container_running", AsyncMock(return_value=True))
    monkeypatch.setattr(docker_service, "stream_log", AsyncMock())
    monkeypatch.setattr(docker_service, "finish_stream_logs", AsyncMock())
    monkeypatch.setattr(docker_service, "handle_stream_logs", AsyncMock())

    payload = ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        docker_image="daturaai/pytorch:test",
        user_public_keys=["ssh-ed25519 test-key"],
        gpu_uuids=["GPU-test"],
        cpu_count=1,
        memory_gb=1,
        volume_limit_gb=2,
        storage_limit_gb=1,
        available_ports=[PayloadPortMapping(internal_port=20001, external_port=20001)],
        pod_mapping=[],
        active_container_names=[],
        active_volume_names=[],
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

    await docker_service.create_container(
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    # the create's own session (the first dial); the rules read's short own connection comes after it
    assert connect_mock.call_args_list[0].kwargs["keepalive_interval"] == 30
    assert connect_mock.call_args_list[0].kwargs["keepalive_count_max"] == 4

    assert docker_service.rental_docker_client_factory.client.pulled_images == [
        payload.docker_image
    ]


def _pull_wrapped_not_reopened() -> Exception:
    refused = RentalDockerTransportNotReopened(
        "Docker SDK pull failed on a dropped SSH transport and the transport could not be re-opened"
    )
    try:
        raise RentalDockerOperationError("Docker SDK pull failed") from refused
    except RentalDockerOperationError as wrapped:
        return wrapped


def test_a_failure_diagnosed_above_an_unreopened_transport_keeps_its_own_step():
    """The key injection lost its transport, then an inspect found the container OOM-killed or its image exited:
    that diagnosis is the cause, not the node's SSH endpoint."""
    from services.docker_service import ContainerKilledDuringBootstrap, ImageExitedDuringKeyInjection
    from services.rental_docker_sdk import is_transport_not_reopened

    def raised_from_refusal(diagnosis: Exception) -> Exception:
        try:
            raise diagnosis from _pull_wrapped_not_reopened()
        except Exception as exc:
            return exc

    killed = ContainerKilledDuringBootstrap(
        container_name="pod_x", bootstrap_step="inject_keys", state=None, detail="OOM-killed"
    )
    exited = ImageExitedDuringKeyInjection("image exited")

    assert not is_transport_not_reopened(raised_from_refusal(killed))
    assert not is_transport_not_reopened(raised_from_refusal(exited))
    assert is_transport_not_reopened(_pull_wrapped_not_reopened())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pull_error", "expected_step"),
    [
        (Exception("[Errno 104] Connection reset by peer"), "docker_pull"),
        # the node refused a new SSH connection after the pull's dropped: still the step that was running, which
        # every backend rule keyed on the step reads; the error text names the dropped transport
        (
            RentalDockerTransportNotReopened(
                "Docker SDK pull failed on a dropped SSH transport and the transport could not be re-opened: "
                "IncompleteRead; re-open: Connection refused"
            ),
            "docker_pull",
        ),
        # as the real pull() raises it: wrapped, with the refusal as its __cause__
        (_pull_wrapped_not_reopened(), "docker_pull"),
    ],
)
async def test_create_container_reports_docker_pull_failure_step(
    docker_service,
    monkeypatch,
    pull_error,
    expected_step,
):
    ssh_client = AsyncMock()

    # DAH-1524: report the image as ABSENT so the pull runs and the
    # execute_and_stream_logs failure below is attributed to the docker_pull
    # step (the inspect probe precedes the pull).
    def _ssh_run_side(cmd, *args, **kwargs):
        if "image inspect" in cmd:
            return _make_ssh_command_result(exit_status=1)
        return _make_ssh_command_result()

    ssh_client.run = AsyncMock(side_effect=_ssh_run_side)
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(return_value=DummySSHConnectionManager(ssh_client)),
    )
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock())

    docker_service.ssh_service.decrypt_payload = Mock(return_value="private-key")
    docker_service.redis_service.add_pending_pod = AsyncMock()
    docker_service.redis_service.remove_pending_pod = AsyncMock()
    docker_service.rental_docker_client_factory.client.pull_error = pull_error
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr(
        docker_service,
        "generate_portMappings",
        AsyncMock(return_value=([(22, 20001, 20001)], None)),
    )
    monkeypatch.setattr(docker_service, "execute_and_stream_logs", AsyncMock())
    monkeypatch.setattr(docker_service, "finish_stream_logs", AsyncMock())
    monkeypatch.setattr(docker_service, "handle_stream_logs", AsyncMock())

    payload = ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        docker_image="daturaai/pytorch:test",
        user_public_keys=["ssh-ed25519 test-key"],
        gpu_uuids=["GPU-test"],
        cpu_count=1,
        memory_gb=1,
        volume_limit_gb=2,
        storage_limit_gb=1,
        available_ports=[PayloadPortMapping(internal_port=20001, external_port=20001)],
        pod_mapping=[],
        active_container_names=[],
        active_volume_names=[],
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
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert result.failure_step == expected_step
    docker_service.redis_service.remove_pending_pod.assert_awaited_once_with(
        payload.miner_hotkey,
        payload.executor_id,
        payload.pod_id,
        command_id=payload.command_id,
    )


def _private_registry_create_payload() -> ContainerCreateRequest:
    return ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        docker_image="registry.digitalocean.com/team/app:1.0",
        docker_username="team-user",
        docker_password="team-secret",
        user_public_keys=["ssh-ed25519 test-key"],
        gpu_uuids=["GPU-test"],
        cpu_count=1,
        memory_gb=1,
        volume_limit_gb=2,
        storage_limit_gb=1,
        available_ports=[PayloadPortMapping(internal_port=20001, external_port=20001)],
        pod_mapping=[],
        active_container_names=[],
        active_volume_names=[],
    )


@pytest.mark.asyncio
async def test_create_container_reports_docker_login_failure_step_when_pull_also_fails(
    docker_service,
    monkeypatch,
):
    _patch_create_container_happy_path(docker_service, monkeypatch)
    docker_client = docker_service.rental_docker_client_factory.client
    docker_client.login_error = Exception(
        "Docker SDK login for registry.digitalocean.com failed: 401 Client Error: Unauthorized"
    )
    docker_client.pull_error = Exception("blocked")
    payload = _private_registry_create_payload()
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
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "docker_login"
    assert (
        "Docker login failed: Docker SDK login for registry.digitalocean.com failed: 401 Client Error: Unauthorized"
        in result.detail
    )
    assert "pull without login then failed: blocked" in result.detail
    # the wire msg the backend shows the renter: the reason only, no registry or executor text
    assert result.msg == "Docker login refused by the image registry: check the template's registry credentials"


@pytest.mark.asyncio
@pytest.mark.parametrize("login_fails", [False, True])
async def test_a_stalled_pull_fails_the_create_with_the_renter_sentence(docker_service, monkeypatch, login_fails):
    """A pull that stopped making progress fails at once with a sentence the renter sees, never as a login fault."""
    from services.docker_service import PULL_STALLED_SENTENCE
    from services.rental_docker_sdk import RentalDockerPullStalled

    _patch_create_container_happy_path(docker_service, monkeypatch)
    docker_client = docker_service.rental_docker_client_factory.client
    if login_fails:
        docker_client.login_error = Exception("Docker SDK login for registry.digitalocean.com failed: 401")
    docker_client.pull_error = RentalDockerPullStalled("Docker image pull stalled: under 64 MB moved in 600 s")
    payload = _private_registry_create_payload()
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
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "docker_pull"
    assert result.msg == PULL_STALLED_SENTENCE


@pytest.mark.asyncio
async def test_create_container_reports_a_refused_ssh_reopen_after_a_failed_login_as_the_dropped_transport(
    docker_service,
    monkeypatch,
):
    _patch_create_container_happy_path(docker_service, monkeypatch)
    docker_client = docker_service.rental_docker_client_factory.client
    docker_client.login_error = Exception(
        "Docker SDK login for registry.digitalocean.com failed: 401 Client Error: Unauthorized"
    )
    docker_client.pull_error = _pull_wrapped_not_reopened()
    payload = _private_registry_create_payload()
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
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "docker_pull"
    assert "registry" not in result.msg


@pytest.mark.asyncio
async def test_a_create_whose_transport_drops_at_docker_run_keeps_docker_run_as_its_step(
    docker_service,
    monkeypatch,
):
    # the real step: `ssh_connect` would tell the rental probe the create never reached the host (no by-name removal),
    # and a new step name would drop out of every backend rule keyed on the step (host failure, renter hint)
    from services.task.checks.rental_probe import _CREATE_STEPS_BEFORE_THE_HOST

    _patch_create_container_happy_path(docker_service, monkeypatch)
    docker_service.rental_docker_client_factory.client.run_error = RentalDockerTransportNotReopened(
        "Docker SDK run container failed on a dropped SSH transport and the transport could not be re-opened"
    )
    payload = _private_registry_create_payload()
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
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "docker_run"
    assert result.failure_step not in _CREATE_STEPS_BEFORE_THE_HOST
    assert "dropped_during_step" not in result.detail
    assert "could not be re-opened" in result.detail


@pytest.mark.parametrize(
    ("login_error", "expected"),
    [
        ("Docker SDK login for r.example failed: 503 Server Error: Service Unavailable", "Docker login to the image registry failed"),
        ("Docker SDK login for r.example failed: UnixHTTPConnectionPool: Read timed out. (read timeout=60)", "Docker login to the image registry failed"),
        ('Get "https://r.example/v2/": dial tcp: i/o timeout', "Docker login timed out while contacting the image registry"),
        ("401 Client Error: unauthorized: incorrect username or password", "Docker login refused by the image registry: check the template's registry credentials"),
        ('Get "https://r.example/v2/": net/http: TLS handshake timeout', "Docker login timed out while contacting the image registry"),
        ('Get "https://r.example/v2/": net/http: timeout awaiting response headers', "Docker login timed out while contacting the image registry"),
        (
            'Docker SDK login for unauthorized.example failed: 503 Server Error for http+docker://ssh/v1.52/auth: '
            'Service Unavailable ("Get "https://unauthorized.example/v2/": service unavailable")',
            "Docker login to the image registry failed",
        ),
        (
            "Docker SDK login for unauthorized.example failed: 500 Server Error for http+docker://ssh/v1.52/auth: "
            '("Get "https://unauthorized.example/v2/": dial tcp: lookup unauthorized.example: no such host")',
            "Docker login to the image registry failed",
        ),
        (
            "Docker SDK login for unauthorized.example:5000 failed: 500 Server Error for http+docker://ssh/v1.52/auth: "
            '("Get "https://unauthorized.example:5000/v2/": dial tcp: lookup unauthorized.example on 127.0.0.53:53: '
            'no such host")',
            "Docker login to the image registry failed",
        ),
        (
            "Docker SDK login for unauthorized.example:5000 failed: 500 Server Error: (\"Get \"https://unauthorized.example:5000/v2/\": "
            'x509: certificate is valid for other.example, not unauthorized.example")',
            "Docker login to the image registry failed",
        ),
        (
            "Docker SDK login for auth:5000 failed: 401 Client Error for http+docker://ssh/v1.52/auth: "
            '("Get "https://auth:5000/v2/": unauthorized: incorrect username or password")',
            "Docker login refused by the image registry: check the template's registry credentials",
        ),
        (
            'Docker SDK login for unauthorized:5000 failed: 500 Server Error: ("Get "https://unauthorized:5000/v2/": '
            'dial tcp: lookup unauthorized: no such host")',
            "Docker login to the image registry failed",
        ),
        (
            'Docker SDK login for timeout:5000 failed: 500 Server Error: ("Get "https://timeout:5000/v2/": '
            'net/http: TLS handshake timeout")',
            "Docker login timed out while contacting the image registry",
        ),
        (
            'Docker SDK login for registry.example failed: 500 Server Error: ("Get "https://registry.example/v2/": '
            'x509: certificate is valid for unauthorized.example, not registry.example")',
            "Docker login to the image registry failed",
        ),
        (
            "Docker SDK login for unauthorized.example failed: 401 Client Error: unauthorized: authentication required",
            "Docker login refused by the image registry: check the template's registry credentials",
        ),
    ],
)
def test_docker_login_failed_names_only_the_reason_the_error_shows(login_error, expected):
    """A registry 5xx is not a credential problem, and a validator->daemon read timeout is not the registry's."""
    from services.docker_service import DockerLoginFailed

    assert DockerLoginFailed("text", login_error).renter_sentence == expected


@pytest.mark.asyncio
async def test_create_container_login_timeout_has_its_own_renter_headline(docker_service, monkeypatch):
    """A login that timed out reaching the registry must not read as bad credentials (30 Oct prod: Scaleway)."""
    _patch_create_container_happy_path(docker_service, monkeypatch)
    docker_client = docker_service.rental_docker_client_factory.client
    docker_client.login_error = Exception(
        'Docker SDK login for rg.fr-par.scw.cloud failed: 500 Server Error ("Get "https://rg.fr-par.scw.cloud/v2/":'
        ' context deadline exceeded")'
    )
    docker_client.pull_error = Exception("pull access denied, may require 'docker login'")
    payload = _private_registry_create_payload()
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
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "docker_login"
    assert result.msg == "Docker login timed out while contacting the image registry"
    assert "127.0.0.1" not in result.msg and "scw.cloud" not in result.msg
    assert "context deadline exceeded" in result.detail


@pytest.mark.asyncio
async def test_create_container_login_failure_does_not_block_successful_pull(
    docker_service,
    monkeypatch,
):
    _patch_create_container_happy_path(docker_service, monkeypatch)
    docker_client = docker_service.rental_docker_client_factory.client
    docker_client.login_error = Exception(
        "Docker SDK login for registry.digitalocean.com failed: 401 Client Error: Unauthorized"
    )
    payload = _private_registry_create_payload()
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
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, ContainerCreated)
    assert docker_client.pulled_images == [payload.docker_image]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "workload_kind, answers, outcome",
    [
        (WorkloadKind.CUSTOMER_RENTAL, True, "created"),
        (WorkloadKind.CUSTOMER_RENTAL, False, "failed at ssh_ready"),  # F-1679: a reboot said success
        (WorkloadKind.FILLER, False, "created, not checked"),
        # an image our bootstrap cannot give sshd: the renter may run it without SSH (never turned away)
        (WorkloadKind.CUSTOMER_RENTAL, False, "created, no sshd, not checked"),
    ],
)
async def test_a_create_succeeds_only_once_the_pods_ssh_port_answers(
    docker_service, monkeypatch, pod_ssh_answers_on_create_path, workload_kind, answers, outcome
):
    """DAH-5618: the check runs on the node's address and the port mapped to the pod's 22, only where
    SSH is expected (our bootstrap left sshd listening)."""
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "generate_portMappings", AsyncMock(return_value=([(22, 20001, 20001)], None)))
    monkeypatch.setattr(
        docker_service,
        "install_open_ssh_server_and_start_ssh_service_with_rental_docker",
        AsyncMock(return_value="no sshd" not in outcome),
    )
    if not answers:
        pod_ssh_answers_on_create_path.side_effect = RuntimeError("the pod's SSH port 20001 did not answer")
    payload = _private_registry_create_payload().model_copy(update={"workload_kind": workload_kind})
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
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    if outcome == "failed at ssh_ready":
        assert isinstance(result, FailedContainerRequest)
        assert result.failure_step == "ssh_ready" and "did not answer" in result.detail
    else:
        assert isinstance(result, ContainerCreated), getattr(result, "detail", result)
    if "not checked" in outcome:
        pod_ssh_answers_on_create_path.assert_not_awaited()
    else:
        pod_ssh_answers_on_create_path.assert_awaited_once()
        assert pod_ssh_answers_on_create_path.await_args.args == ("127.0.0.1", 20001)


@pytest.mark.asyncio
async def test_the_ssh_check_probes_the_port_a_collision_retry_moved_22_to(
    docker_service, monkeypatch, pod_ssh_answers_on_create_path
):
    """DAH-5618: a port collision on create remaps 22 in place; the check reads the port the pod got."""
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "generate_portMappings", AsyncMock(return_value=([(22, 20001, 20001)], None)))
    real_run = docker_service._run_rental_docker_create_with_port_retry

    async def run_and_remap(**kwargs):
        container_id = await real_run(**kwargs)
        kwargs["port_maps"][0] = (22, 20002, 20002)
        return container_id

    monkeypatch.setattr(docker_service, "_run_rental_docker_create_with_port_retry", run_and_remap)
    payload = _private_registry_create_payload()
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
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, ContainerCreated), getattr(result, "detail", result)
    assert pod_ssh_answers_on_create_path.await_args.args == ("127.0.0.1", 20002)


@pytest.mark.asyncio
async def test_a_template_that_starts_its_own_sshd_is_checked_without_the_bootstrap(
    docker_service, monkeypatch, pod_ssh_answers_on_create_path
):
    """DAH-5618: a template that declares SSH (ships_sshd) skips our bootstrap; SSH is still expected."""
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "generate_portMappings", AsyncMock(return_value=([(22, 20001, 20001)], None)))
    bootstrap = AsyncMock(return_value=False)
    monkeypatch.setattr(docker_service, "install_open_ssh_server_and_start_ssh_service_with_rental_docker", bootstrap)
    monkeypatch.setattr(docker_service, "register_vulkan_icd_with_rental_docker", AsyncMock())
    payload = _private_registry_create_payload().model_copy(update={"ships_sshd": True})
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
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, ContainerCreated), getattr(result, "detail", result)
    bootstrap.assert_not_awaited()
    pod_ssh_answers_on_create_path.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("ships_sshd", [True, False], ids=["cached_template", "bootstrap"])
async def test_the_vulkan_icd_is_registered_before_the_create_replies(
    docker_service, monkeypatch, pod_ssh_answers_on_create_path, ships_sshd
):
    """DAH-5847: a slow ICD registration still ends before ContainerCreated, on both create paths."""
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "generate_portMappings", AsyncMock(return_value=([(22, 20001, 20001)], None)))
    registered = []

    async def slow_registration(*args, **kwargs):
        await asyncio.sleep(0.05)
        registered.append(True)
        return True

    # the cached template registers it on its own; the bootstrap script registers it inside the bootstrap
    monkeypatch.setattr(docker_service, "register_vulkan_icd_with_rental_docker", slow_registration)
    monkeypatch.setattr(
        docker_service, "install_open_ssh_server_and_start_ssh_service_with_rental_docker", slow_registration
    )
    payload = _private_registry_create_payload().model_copy(update={"ships_sshd": ships_sshd})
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
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, ContainerCreated), getattr(result, "detail", result)
    assert registered == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("ships_sshd", [True, False], ids=["cached_template", "bootstrap"])
@pytest.mark.parametrize(
    ("pod_gpus", "host_gpu_count", "server_gpu_count", "installs"),
    [
        (["GPU-3", "GPU-2"], 4, 4, 1),
        (["GPU-1", "GPU-0"], 4, 4, 0),
        (["GPU-1", "GPU-0"], 2, 2, 0),
        (["GPU-3", "GPU-2"], 2, 4, 1),
        (["GPU-1", "GPU-0"], 2, 0, 0),
    ],
    ids=["without the lowest UUID", "with the lowest UUID", "whole server", "whole executor, lowest UUID in another", "server list empty"],
)
@pytest.mark.parametrize(("ram_rc", "gpu_count_rc", "server_rc"), [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
async def test_a_pod_without_the_servers_lowest_uuid_gpu_gets_the_nvenc_library_before_the_create_replies(
    docker_service, monkeypatch, pod_ssh_answers_on_create_path, pod_gpus, host_gpu_count, server_gpu_count, installs, ships_sshd, ram_rc, gpu_count_rc, server_rc
):
    from services.nvidia_devices import HOST_PROC_GPU_INFO_CMD, SERVER_GPU_INFO_CMD, build_gpu_docker_config_for_executor

    ssh_client = _patch_create_container_happy_path(docker_service, monkeypatch)
    cards = [f"GPU-{i}, {i}\n" for i in range(server_gpu_count or host_gpu_count)]
    reads = {
        "cat /proc/meminfo": _make_ssh_command_result(ram_rc, "MemTotal: 67108864 kB\n"),
        "ls -1d /dev/nvidia[0-9]* 2>/dev/null | wc -l": _make_ssh_command_result(gpu_count_rc, str(host_gpu_count)),
        HOST_PROC_GPU_INFO_CMD: _make_ssh_command_result(stdout="".join(cards[-host_gpu_count:])),
        SERVER_GPU_INFO_CMD: _make_ssh_command_result(server_rc, "".join(cards[:server_gpu_count])),
    }
    ssh_client.run.side_effect = lambda command, **kwargs: reads.get(command, _make_ssh_command_result())
    monkeypatch.setattr(docker_service_module, "build_gpu_docker_config_for_executor", build_gpu_docker_config_for_executor)
    monkeypatch.setattr(docker_service, "generate_portMappings", AsyncMock(return_value=([(22, 20001, 20001)], None)))
    installed = []

    client = docker_service.rental_docker_client_factory.client
    exec_in_container = client.exec_in_container

    async def slow_install(spec):
        if spec.argv[-1] == docker_service_module._INSTALL_NVENC_LIBRARY:
            await asyncio.sleep(0.05)
            installed.append(True)
        return await exec_in_container(spec)

    monkeypatch.setattr(client, "exec_in_container", slow_install)
    monkeypatch.setattr(docker_service_module, "_NVENC_LIBRARY_PATH", Path(__file__))
    payload = _private_registry_create_payload().model_copy(update={"ships_sshd": ships_sshd})
    payload.gpu_uuids = pod_gpus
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
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, ContainerCreated), getattr(result, "detail", result)
    assert client.run_specs[0].memory_gb == 1
    assert len(installed) == (0 if server_rc else installs)


@pytest.mark.asyncio
async def test_a_container_that_stops_during_the_icd_registration_is_not_reported_created(
    docker_service, monkeypatch, pod_ssh_answers_on_create_path
):
    """Sergej (lio#2105 F-2): the running check read the container before the registration ended."""
    from services.rental_docker_sdk import ContainerGoneBeforeExec

    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "generate_portMappings", AsyncMock(return_value=([(22, 20001, 20001)], None)))
    stopped = []

    async def registration_during_which_it_stops(*args, **kwargs):
        await asyncio.sleep(0.05)
        stopped.append(True)

    async def running_check(docker_client, *, container_name, container_id=None):
        if stopped:
            raise ContainerGoneBeforeExec("the container exited", container_name=container_name, state=None)

    monkeypatch.setattr(docker_service, "register_vulkan_icd_with_rental_docker", registration_during_which_it_stops)
    monkeypatch.setattr("services.docker_service._raise_unless_running_before_created", running_check)
    payload = _private_registry_create_payload().model_copy(update={"ships_sshd": True})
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
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert not isinstance(result, ContainerCreated)
@pytest.mark.asyncio
async def test_create_container_reports_set_environment_failure_step(
    docker_service,
    monkeypatch,
    caplog,
):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result())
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
        AsyncMock(return_value=([(22, 20001, 20001)], None)),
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
    monkeypatch.setattr(docker_service, "check_container_running", AsyncMock(return_value=True))
    monkeypatch.setattr(
        docker_service,
        "install_open_ssh_server_and_start_ssh_service_with_rental_docker",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        docker_service,
        "add_ssh_public_keys_with_rental_docker",
        AsyncMock(),
    )
    monkeypatch.setattr(
        docker_service,
        "add_environment_variables_with_rental_docker",
        AsyncMock(return_value="exit_status=1; stderr=cannot write /etc/environment; stdout="),
    )
    monkeypatch.setattr(docker_service, "stream_log", AsyncMock())
    monkeypatch.setattr(docker_service, "finish_stream_logs", AsyncMock())
    monkeypatch.setattr(docker_service, "handle_stream_logs", AsyncMock())

    payload = ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        docker_image="daturaai/pytorch:test",
        user_public_keys=["ssh-ed25519 test-key"],
        gpu_uuids=["GPU-test"],
        cpu_count=1,
        memory_gb=1,
        custom_options=CustomOptions(environment={"APP_MODE": "prod"}),
        volume_limit_gb=2,
        storage_limit_gb=1,
        available_ports=[PayloadPortMapping(internal_port=20001, external_port=20001)],
        pod_mapping=[],
        active_container_names=[],
        active_volume_names=[],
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

    with caplog.at_level(logging.ERROR, logger="services.docker_service"):
        result = await docker_service.create_container(
            payload=payload,
            executor_info=executor_info,
            keypair=Mock(ss58_address="validator-hotkey"),
            private_key="encrypted",
        )

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "set_environment"
    # the logged cause is what lium-stats classifies, so the bare wrapper must not swallow it
    failure_extra = next(
        record.msg.extra for record in caplog.records if str(record.msg) == "Failed create_container"
    )
    assert "cannot write /etc/environment" in failure_extra["error"]
    docker_service.redis_service.add_rented_pod.assert_not_awaited()
    docker_service.redis_service.remove_pending_pod.assert_awaited_once_with(
        payload.miner_hotkey,
        payload.executor_id,
        payload.pod_id,
        command_id=payload.command_id,
    )


@pytest.mark.asyncio
async def test_clean_containers_no_volume_cleanup_when_disabled(docker_service, retry_ssh_mock):
    """No volume cleanup when clear_volume=False (e.g. local volume reuse)."""
    # Arrange
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_run_result("pod_abc123\n"))

    # Act
    await docker_service.clean_existing_containers(
        ssh_client=ssh_client,
        default_extra={},
        pod_name="pod_abc123",
        clear_volume=False,
        active_container_names=[],
    )

    # Assert — only one call for container rm, no volume command
    assert retry_ssh_mock.call_count == 1
    assert "docker rm" in retry_ssh_mock.call_args_list[0][0][1]


def test_local_volume_timeout_stays_default_for_small_or_unlimited_volumes():
    assert DockerService._get_local_volume_create_timeout(None, 10) == 10
    assert DockerService._get_local_volume_create_timeout(100, 10) == 10


def test_local_volume_timeout_scales_for_large_limited_volumes():
    assert DockerService._get_local_volume_create_timeout(1024, 10) == 133
    assert DockerService._get_local_volume_create_timeout(5064, 10) == 180


def test_local_volume_timeout_preserves_larger_explicit_timeout():
    assert DockerService._get_local_volume_create_timeout(1024, 160) == 160
    assert DockerService._get_local_volume_create_timeout(1024, 0) == 0


def test_rental_pids_limit_scales_per_cpu_and_clamps_to_cap(monkeypatch):
    monkeypatch.setattr("services.docker_service.settings.RENTAL_PIDS_LIMIT_PER_CPU", 4096)
    monkeypatch.setattr("services.docker_service.settings.RENTAL_PIDS_LIMIT_CAP", 1_048_576)
    # a per-pod CPU cap gives a proportionate ceiling
    assert DockerService._rental_pids_limit(1) == 4096
    assert DockerService._rental_pids_limit(8) == 32768
    # a huge share is clamped to the cap, never above kernel.pid_max
    assert DockerService._rental_pids_limit(1000) == 1_048_576


def test_rental_pids_limit_uses_cap_for_whole_host_rentals(monkeypatch):
    monkeypatch.setattr("services.docker_service.settings.RENTAL_PIDS_LIMIT_PER_CPU", 4096)
    monkeypatch.setattr("services.docker_service.settings.RENTAL_PIDS_LIMIT_CAP", 1_048_576)
    # no per-pod CPU cap (whole host) still gets a finite ceiling
    assert DockerService._rental_pids_limit(None) == 1_048_576
    assert DockerService._rental_pids_limit(0) == 1_048_576


def test_rental_pids_limit_disabled_returns_none(monkeypatch):
    monkeypatch.setattr("services.docker_service.settings.RENTAL_PIDS_LIMIT_PER_CPU", 0)
    assert DockerService._rental_pids_limit(8) is None
    assert DockerService._rental_pids_limit(None) is None


def test_rental_pids_limit_clamps_below_a_low_host_pid_max(monkeypatch):
    # Review finding on #1531: on a host with a low kernel.pid_max the scaled cap must be clamped
    # below it (minus a host margin) or a fork bomb exhausts the global PID space first.
    monkeypatch.setattr("services.docker_service.settings.RENTAL_PIDS_LIMIT_PER_CPU", 4096)
    monkeypatch.setattr("services.docker_service.settings.RENTAL_PIDS_LIMIT_CAP", 1_048_576)
    monkeypatch.setattr("services.docker_service.settings.RENTAL_PIDS_LIMIT_HOST_MARGIN", 4096)
    # whole-host / CVM (cpu_count None) on a 32768-pid_max host: cap clamped to 32768 - 4096
    assert DockerService._rental_pids_limit(None, 32768) == 28672
    # an 8-CPU rental would scale to 32768, still clamped under the host ceiling
    assert DockerService._rental_pids_limit(8, 32768) == 28672
    # a roomy host (default ~4M) leaves the scaled cap alone
    assert DockerService._rental_pids_limit(8, 4_194_304) == 32768
    assert DockerService._rental_pids_limit(None, 4_194_304) == 1_048_576


def test_rental_pids_limit_never_emits_zero_or_negative(monkeypatch):
    # A pathologically low pid_max must not drive the limit to 0/negative (Docker reads that as
    # unlimited); it floors at _MIN_RENTAL_PIDS_LIMIT instead.
    monkeypatch.setattr("services.docker_service.settings.RENTAL_PIDS_LIMIT_PER_CPU", 4096)
    monkeypatch.setattr("services.docker_service.settings.RENTAL_PIDS_LIMIT_CAP", 1_048_576)
    monkeypatch.setattr("services.docker_service.settings.RENTAL_PIDS_LIMIT_HOST_MARGIN", 4096)
    assert DockerService._rental_pids_limit(None, 4096) == docker_service_module._MIN_RENTAL_PIDS_LIMIT
    assert DockerService._rental_pids_limit(8, 2048) == docker_service_module._MIN_RENTAL_PIDS_LIMIT


@pytest.mark.asyncio
async def test_create_local_volume_uses_scaled_timeout_for_large_limited_volume(
    docker_service,
    monkeypatch,
):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=Mock(stdout="/var/lib/docker\n", exit_status=0))
    ssh_client = ssh_client_answering_through_run(ssh_client.run)
    stream_log = AsyncMock()
    monkeypatch.setattr(docker_service, "stream_log", stream_log)
    docker_client = _FakeRentalDockerClient()

    await docker_service.create_local_volume(
        ssh_client=ssh_client,
        docker_client=docker_client,
        local_volume="volume_test",
        log_tag="tag",
        log_text="Creating docker volume volume_test",
        log_extra={},
        limit=1024,
        timeout=10,
    )

    stream_log.assert_awaited_once_with("Creating docker volume volume_test", "success", "tag")
    assert docker_client.created_volumes == [
        {
            "volume_name": "volume_test",
            "driver": "vloopback:v3",
            "driver_opts": {"size": "1024g"},
            "timeout": 133,
        }
    ]


# ---------------------------------------------------------------------------
# DAH-2265 Plan 3: sparse vloopback volume creation, gated to full-node rentals.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_create_local_volume_sparse_true_appends_sparse_flag(
    docker_service,
    monkeypatch,
):
    """sparse=True (full-node rental) → `-o sparse=true` appended after the size cap."""
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=Mock(stdout="/var/lib/docker\n", exit_status=0))
    ssh_client = ssh_client_answering_through_run(ssh_client.run)
    stream_log = AsyncMock()
    monkeypatch.setattr(docker_service, "stream_log", stream_log)
    docker_client = _FakeRentalDockerClient()

    await docker_service.create_local_volume(
        ssh_client=ssh_client,
        docker_client=docker_client,
        local_volume="volume_test",
        log_tag="tag",
        log_text="Creating docker volume volume_test",
        log_extra={},
        limit=200,
        sparse=True,
    )

    stream_log.assert_awaited_once_with("Creating docker volume volume_test", "success", "tag")
    assert docker_client.created_volumes == [
        {
            "volume_name": "volume_test",
            "driver": "vloopback:v3",
            "driver_opts": {"size": "200g", "sparse": "true"},
            "timeout": 50,
        }
    ]


@pytest.mark.asyncio
async def test_create_local_volume_sparse_false_keeps_preallocation(
    docker_service,
    monkeypatch,
):
    """sparse=False (partial / legacy rental) → no sparse flag; size cap unchanged."""
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=Mock(stdout="/var/lib/docker\n", exit_status=0))
    ssh_client = ssh_client_answering_through_run(ssh_client.run)
    stream_log = AsyncMock()
    monkeypatch.setattr(docker_service, "stream_log", stream_log)
    docker_client = _FakeRentalDockerClient()

    await docker_service.create_local_volume(
        ssh_client=ssh_client,
        docker_client=docker_client,
        local_volume="volume_test",
        log_tag="tag",
        log_text="Creating docker volume volume_test",
        log_extra={},
        limit=200,
    )

    stream_log.assert_awaited_once_with("Creating docker volume volume_test", "success", "tag")
    assert docker_client.created_volumes == [
        {
            "volume_name": "volume_test",
            "driver": "vloopback:v3",
            "driver_opts": {"size": "200g"},
            "timeout": 50,
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("folder_volume_without_loop_plugin", [True, False])
async def test_a_host_with_no_usable_loop_plugin_gets_a_folder_volume_only_beside_an_uncapped_container(
    docker_service, monkeypatch, folder_volume_without_loop_plugin
):
    # DAH-7683: such a host rented with a folder volume before the sized volume; it must not lose the rent
    no_plugin = NoUsableLoopbackPluginError("install failed", "vloopback:v3", {"vloopback": "absent"})
    monkeypatch.setattr(docker_service, "_pick_loopback_driver_for_new_volume", AsyncMock(side_effect=no_plugin))
    monkeypatch.setattr(docker_service, "stream_log", AsyncMock())
    docker_client = _FakeRentalDockerClient()
    create_arguments = dict(
        ssh_client=AsyncMock(),
        docker_client=docker_client,
        local_volume="volume_test",
        log_tag="tag",
        log_text="Creating docker volume volume_test",
        log_extra={},
        limit=200,
        folder_volume_without_loop_plugin=folder_volume_without_loop_plugin,
    )

    if not folder_volume_without_loop_plugin:
        with pytest.raises(NoUsableLoopbackPluginError):
            await docker_service.create_local_volume(**create_arguments)
        return
    assert await docker_service.create_local_volume(**create_arguments) is None
    assert [(volume["driver"], volume["driver_opts"]) for volume in docker_client.created_volumes] == [(None, None)]


@pytest.mark.parametrize(
    "disk_share, storage_limit_gb, expected_sparse",
    [
        (1.0, 100, True),    # exact full-node
        (1.5, 100, True),    # >1.0 (defensive) still full-node
        (0.5, 100, False),   # partial
        (0.99, 100, False),  # just-under partial
        (None, 100, False),  # legacy / unknown
        (1.0, None, False),  # DAH-7683: full-node, but the container disk has no limit
    ],
)
def test_full_node_sparse_gate(disk_share, storage_limit_gb, expected_sparse):
    """The call-site gate: sparse iff the rental is full-node (DAH-2265 Plan 3) and its container disk is capped."""
    assert rental_volume_is_sparse(disk_share, storage_limit_gb) is expected_sparse


# ---------------------------------------------------------------------------
# DAH-1991: port-9101 race — same-command retry on "port is already allocated"
# + wait_for_port_check_containers extended to include `health_check_*`.
# ---------------------------------------------------------------------------


_PORT_ALLOCATED_ERR = (
    "docker: Error response from daemon: failed to set up container "
    "networking: driver failed programming external connectivity on "
    "endpoint pod_599e3ed0-...: Bind for 0.0.0.0:9101 failed: port is "
    "already allocated"
)


@pytest.mark.asyncio
async def test_create_container_retries_on_port_allocated_then_succeeds(
    docker_service, monkeypatch,
):
    """First docker run hits port-allocated; retry with the SAME command succeeds.

    DAH-1991: the retry must NOT regenerate ports or rebuild the docker run
    command — it relies on the probe's bounded TTL. So both calls must see
    the identical command string.
    """
    seen_commands: list[str] = []
    calls = {"n": 0}

    async def fake_execute(*, ssh_client, command, log_tag, log_text, log_extra, timeout):
        seen_commands.append(command)
        calls["n"] += 1
        if calls["n"] == 1:
            raise Exception(_PORT_ALLOCATED_ERR)

    monkeypatch.setattr(docker_service, "execute_and_stream_logs", fake_execute)
    sleep_calls: list[float] = []

    async def fake_sleep(s):
        sleep_calls.append(s)

    monkeypatch.setattr("services.docker_service.asyncio.sleep", fake_sleep)

    await docker_service._run_docker_create_with_port_retry(
        ssh_client=Mock(),
        command="/usr/bin/docker run -d -p 9101:9101 --name pod_test img",
        container_name="pod_test",
        log_tag="t",
        default_extra={},
        timeout=120,
    )

    assert calls["n"] == 2
    # Same command on both attempts — no regeneration, no rebuild.
    assert seen_commands[0] == seen_commands[1]
    # Slept exactly once between attempts at the configured backoff.
    assert sleep_calls == [5]


# DAH-2065: kernel bind(2) EADDRINUSE — same retry path as port-allocated.
_EADDRINUSE_ERR = (
    "docker: Error response from daemon: failed to bind host port "
    "0.0.0.0:9030/tcp: address already in use"
)
_VLOOPBACK_STALE_MOUNT_ERR = (
    "docker: Error response from daemon: failed to populate volume: "
    "error while mounting volume '/mnt/volume_test': "
    "VolumeDriver.Mount: error while mounting volume: "
    "cannot create mount point dir '/mnt/volume_test': "
    "mkdir /mnt/volume_test: file exists"
)


@pytest.mark.asyncio
async def test_create_container_retries_on_eaddrinuse_then_succeeds(
    docker_service, monkeypatch,
):
    """DAH-2065: kernel-level bind(2) EADDRINUSE takes the same retry path."""
    calls = {"n": 0}

    async def fake_execute(*, ssh_client, command, log_tag, log_text, log_extra, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            raise Exception(_EADDRINUSE_ERR)

    monkeypatch.setattr(docker_service, "execute_and_stream_logs", fake_execute)

    async def fake_sleep(s):
        pass

    monkeypatch.setattr("services.docker_service.asyncio.sleep", fake_sleep)

    ssh_client = Mock()
    ssh_client.run = AsyncMock(return_value=Mock(exit_status=0, stdout="", stderr=""))

    await docker_service._run_docker_create_with_port_retry(
        ssh_client=ssh_client,
        command="/usr/bin/docker run -d -p 9030:9030 --name pod_test img",
        container_name="pod_test",
        log_tag="t",
        default_extra={},
        timeout=120,
    )

    assert calls["n"] == 2


@pytest.mark.asyncio
async def test_create_container_exhausts_retry_budget(docker_service, monkeypatch):
    """When port-allocated keeps firing past the 90s budget, the error propagates."""
    calls = {"n": 0}

    async def always_fail(*, ssh_client, command, log_tag, log_text, log_extra, timeout):
        calls["n"] += 1
        raise Exception(_PORT_ALLOCATED_ERR)

    monkeypatch.setattr(docker_service, "execute_and_stream_logs", always_fail)

    async def fake_sleep(s):
        pass

    monkeypatch.setattr("services.docker_service.asyncio.sleep", fake_sleep)

    # Move time forward past the 90s deadline after one attempt.
    times = iter([1000.0, 1000.0, 1095.0, 1095.0, 1100.0, 1100.0])

    monkeypatch.setattr(
        "services.docker_service.time.monotonic",
        lambda: next(times),
    )

    with pytest.raises(Exception) as exc:
        await docker_service._run_docker_create_with_port_retry(
            ssh_client=Mock(),
            command="/usr/bin/docker run -d -p 9101:9101 --name pod_test img",
            container_name="pod_test",
            log_tag="t",
            default_extra={},
            timeout=120,
        )

    assert _PORT_ALLOCATED_ERR in str(exc.value)
    # At least one attempt was made; we exit on the deadline, not a fixed count.
    assert calls["n"] >= 1


@pytest.mark.asyncio
async def test_create_container_does_not_retry_on_other_docker_errors(
    docker_service, monkeypatch,
):
    """Non-port-allocated errors must propagate immediately without any retry."""
    calls = {"n": 0}

    async def fail_other(*, ssh_client, command, log_tag, log_text, log_extra, timeout):
        calls["n"] += 1
        raise Exception("docker: Error response from daemon: No such image: bogus:latest")

    monkeypatch.setattr(docker_service, "execute_and_stream_logs", fail_other)

    sleep_called = {"n": 0}

    async def fake_sleep(s):
        sleep_called["n"] += 1

    monkeypatch.setattr("services.docker_service.asyncio.sleep", fake_sleep)

    with pytest.raises(Exception, match="No such image"):
        await docker_service._run_docker_create_with_port_retry(
            ssh_client=Mock(),
            command="/usr/bin/docker run -d --name pod_test bogus:latest",
            container_name="pod_test",
            log_tag="t",
            default_extra={},
            timeout=120,
        )

    assert calls["n"] == 1
    assert sleep_called["n"] == 0


@pytest.mark.asyncio
async def test_create_container_repairs_stale_vloopback_mountpoint_then_retries(
    docker_service, monkeypatch,
):
    calls = {"n": 0}
    seen_commands: list[str] = []

    async def fake_execute(*, ssh_client, command, log_tag, log_text, log_extra, timeout):
        calls["n"] += 1
        seen_commands.append(command)
        if calls["n"] == 1:
            raise Exception(_VLOOPBACK_STALE_MOUNT_ERR)

    monkeypatch.setattr(docker_service, "execute_and_stream_logs", fake_execute)
    repair = AsyncMock(return_value=True)
    monkeypatch.setattr(docker_service, "repair_stale_vloopback_mountpoint", repair)

    ssh_client = Mock()
    ssh_client.run = AsyncMock(return_value=Mock(exit_status=0, stdout="", stderr=""))

    await docker_service._run_docker_create_with_port_retry(
        ssh_client=ssh_client,
        command="/usr/bin/docker run -d -v volume_test:/root --name pod_test img",
        container_name="pod_test",
        log_tag="t",
        default_extra={},
        timeout=120,
        local_volume="volume_test",
    )

    assert calls["n"] == 2
    assert seen_commands[0] == seen_commands[1]
    repair.assert_awaited_once_with(ssh_client, "volume_test", {})
    ssh_client.run.assert_awaited_once_with("/usr/bin/docker rm -fv pod_test")


@pytest.mark.asyncio
async def test_rental_create_removes_the_failed_container_before_the_stale_mount_retry(
    docker_service, monkeypatch,
):
    events: list[str] = []

    class FakeRentalClient:
        async def run_container(self, spec):
            events.append("run")
            if events.count("run") == 1:
                raise Exception(_VLOOPBACK_STALE_MOUNT_ERR)
            return "cid"

        async def remove_container(self, *, container_name, force, remove_volumes):
            events.append(f"rm {container_name}")

    monkeypatch.setattr(
        docker_service, "repair_stale_vloopback_mountpoint", AsyncMock(return_value=True)
    )

    container_id = await docker_service._run_rental_docker_create_with_port_retry(
        docker_client=FakeRentalClient(),
        ssh_client=Mock(),
        run_spec=ContainerRunSpec(image="img", name="pod_test"),
        container_name="pod_test",
        default_extra={},
        local_volume="volume_test",
    )

    assert container_id == "cid"
    assert events == ["run", "rm pod_test", "run"]


@pytest.mark.asyncio
async def test_a_pod_whose_model_files_went_before_its_start_starts_without_them(docker_service):
    mounted, removed = [], []

    class FakeRentalClient:
        async def run_container(self, spec):
            mounted.append(len(spec.cached_model))
            if spec.cached_model:
                raise Exception("cannot access path /var/lib/docker/volumes/dphn_cache_hf_x/_data/blobs/a: no such file")
            return "cid"

        async def remove_container(self, *, container_name, force, remove_volumes):
            removed.append(container_name)

    run_spec = ContainerRunSpec(
        image="img", name="pod_test", cached_model=[VolumeFileMount("dphn_cache_hf_x", "/lium/model/a", "blobs/a")]
    )
    container_id = await docker_service._run_rental_docker_create_with_port_retry(
        docker_client=FakeRentalClient(),
        ssh_client=Mock(),
        run_spec=run_spec,
        container_name="pod_test",
        default_extra={},
        local_volume="volume_test",
    )

    assert (container_id, mounted, removed) == ("cid", [1, 0], ["pod_test"])
    assert not run_spec.cached_model  # what the create's reply reads


def _sysbox_spec(half_gb, **fields):
    docker_disk = DriverVolumeMount("/var/lib/docker", "vloopback", {"size": f"{half_gb}g"})
    return ContainerRunSpec(
        image="img", name="pod_test", storage_limit_gb=half_gb, driver_volumes=(docker_disk,), **fields
    )


@pytest.mark.asyncio
async def test_a_sysbox_pod_gets_its_whole_disk_back_when_its_model_files_went(docker_service, monkeypatch):
    """Both halves of the limit, and the copy of a many-layer image keeps that disk free."""
    started = []

    class FakeRentalClient:
        async def run_container(self, spec):
            started.append((spec.image, spec.storage_limit_gb, spec.driver_volumes[0].driver_opts["size"]))
            if spec.cached_model:
                raise Exception("cannot access path /var/lib/docker/volumes/dphn_cache_hf_x/_data/blobs/a: no such file")
            if spec.image == "img":
                raise Exception(_SYSBOX_MANY_LAYERS_ERR)
            return "cid"

        async def remove_container(self, **kwargs):
            pass

    flatten = AsyncMock(return_value="flat")
    monkeypatch.setattr(docker_service, "_flatten_rental_image", flatten)
    await docker_service._run_rental_docker_create_with_port_retry(
        docker_client=FakeRentalClient(),
        ssh_client=_node_ssh(),
        run_spec=_sysbox_spec(100, cached_model=[VolumeFileMount("dphn_cache_hf_x", "/lium/model/a", "blobs/a")]),
        container_name="pod_test",
        default_extra={},
        flatten_reserved_bytes=200,
        without_model=(_sysbox_spec(150), 300),
    )

    assert started == [("img", 100, "100g"), ("img", 150, "150g"), ("flat", 150, "150g")]
    assert flatten.await_args.kwargs["reserved_bytes"] == 300


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("free_gb", "writable_layers", "other_create", "starts", "short_gb"),
    [
        (310, "", False, True, None),  # the pod's 300 and the margin of 10
        (309, "", False, False, 1),
        # a neighbour's whole grant stays free: the 5 GB it wrote it can delete and write again
        (314, f"/pod_old 5g {5 * 1024**3}\n", False, False, 1),
        (315, f"/pod_old 5g {5 * 1024**3}\n", False, True, None),
        (310, "", True, False, 0),
        (None, "", False, False, None),  # unreadable
        ("stalls", "", False, False, None),
    ],
)
async def test_the_whole_disk_must_fit_beside_the_copy_made_before_the_model_files_went(
    docker_service, monkeypatch, free_gb, writable_layers, other_create, starts, short_gb
):
    started = []

    class FakeRentalClient:
        async def run_container(self, spec):
            started.append((spec.image, spec.storage_limit_gb))
            if spec.image == "img":
                raise Exception(_SYSBOX_MANY_LAYERS_ERR)
            if spec.cached_model:
                raise Exception("cannot access path /var/lib/docker/volumes/dphn_cache_hf_x/_data/blobs/a: no such file")
            return "cid"

        async def remove_container(self, **kwargs):
            pass

    async def free(*_):
        if free_gb is None:
            raise ValueError("df")
        if free_gb == "stalls":
            await asyncio.sleep(60)
        return free_gb * 1024**3

    if free_gb == "stalls":
        monkeypatch.setattr(docker_service_module, "CACHE_SIZE_READ_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(docker_service, "_get_fs_available_bytes", free)
    monkeypatch.setattr(docker_service, "get_docker_root_dir", AsyncMock(return_value="/var/lib/docker"))
    monkeypatch.setattr(docker_service, "_flatten_rental_image", AsyncMock(return_value="flat"))
    monkeypatch.setattr(docker_service, "stream_log", AsyncMock())
    with contextlib.nullcontext() if starts else pytest.raises(ImageFlattenNoDisk) as refused:
        await docker_service._run_rental_docker_create_with_port_retry(
            docker_client=FakeRentalClient(),
            ssh_client=_node_ssh(writable_layers),
            run_spec=_sysbox_spec(100, cached_model=[VolumeFileMount("dphn_cache_hf_x", "/lium/model/a", "blobs/a")]),
            container_name="pod_test",
            default_extra={},
            flatten_reserved_bytes=200 * 1024**3,
            flatten_beside_other_create=lambda: other_create,
            without_model=(_sysbox_spec(150), 300 * 1024**3),
        )

    assert started == [("img", 100), ("flat", 100)] + [("flat", 150)] * starts
    if not starts:
        assert refused.value.renter_sentence == FLATTEN_NO_DISK_RENTER_SENTENCE
        assert refused.value.short_bytes == (None if short_gb is None else short_gb * 1024**3)


@contextlib.asynccontextmanager
async def _another_create_live(pod_id: str, live: bool):
    """Hold a second, separate create for the pod (its own task) while the body runs."""
    registered, release = asyncio.Event(), asyncio.Event()

    async def other_create():
        with docker_service_module.inflight_creates.track(pod_id, ("miner", "exec")):
            registered.set()
            await release.wait()

    other = asyncio.create_task(other_create()) if live else None
    if other:
        await registered.wait()
    try:
        yield
    finally:
        release.set()
        if other:
            await other


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "conflict_name, live_creates, status, expected_events, resumed",
    [
        # 26 Oct 2026: a re-sent create met its earlier attempt's container under the pod's own name
        ("pod_test", 1, "created", ["run", "rm pod_test force=False", "run"], False),
        ("pod_test", 1, "exited", ["run", "rm pod_test force=False", "run"], False),
        # the earlier attempt already started the pod: a running (or unreadable) container is never removed
        ("pod_test", 1, "running", ["run"], False),
        ("pod_test", 1, "restarting", ["run"], False),
        ("pod_test", 1, RuntimeError("inspect failed"), ["run"], False),
        # the earlier attempt is still live (its start may fail later and clean up by name): touch nothing
        ("pod_test", 2, "created", ["run"], False),
        ("pod_other", 1, "created", ["run"], False),
        # DAH-6992: the re-send of a create a connector restart cut off: that attempt never replied, so its
        # container, started or not, is replaced (forced: it may be running)
        ("pod_test", 1, "running", ["run", "rm pod_test force=True", "run"], True),
        ("pod_test", 1, RuntimeError("inspect failed"), ["run", "rm pod_test force=True", "run"], True),
        # even resumed: a live second attempt, or another name, is never touched
        ("pod_test", 2, "running", ["run"], True),
        ("pod_other", 1, "running", ["run"], True),
    ],
)
async def test_rental_create_removes_only_its_own_leftover_container_on_a_name_conflict(
    docker_service, monkeypatch, conflict_name, live_creates, status, expected_events, resumed,
):
    events: list[str] = []

    class FakeRentalClient:
        async def run_container(self, spec):
            events.append("run")
            if events.count("run") == 1:
                raise Exception(
                    f'409 Client Error: Conflict ("Conflict. The container name "/{conflict_name}" '
                    'is already in use by container "25b3b093".")'
                )
            return "cid"

        async def container_status(self, *, container_name):
            if isinstance(status, Exception):
                raise status
            return status

        async def remove_container(self, *, container_name, force, remove_volumes):
            events.append(f"rm {container_name} force={force}")

    monkeypatch.setattr(docker_service, "stream_log", AsyncMock())
    registry = docker_service_module.inflight_creates
    resumed_token = docker_service_module.resumed_create.set(resumed)
    async with _another_create_live("test", live_creates == 2):
        # production registers one create twice: the job runner, then the miner handler
        with registry.track("test", ("miner", "exec")), registry.track("test", ("miner", "exec")):
            run = docker_service._run_rental_docker_create_with_port_retry(
                docker_client=FakeRentalClient(),
                ssh_client=Mock(),
                run_spec=ContainerRunSpec(image="img", name="pod_test"),
                container_name="pod_test",
                default_extra={},
                pod_id="test",
            )
            if "run" in expected_events[1:]:
                assert await run == "cid"
            else:
                with pytest.raises(Exception, match="already in use"):
                    await run
    docker_service_module.resumed_create.reset(resumed_token)
    assert events == expected_events
    assert not registry.is_running("test")


@pytest.mark.asyncio
@pytest.mark.parametrize("race", ["other_create_registers_during_inspect", "pod_started_before_rm"])
async def test_rental_create_keeps_a_same_name_pod_that_changed_after_its_status_read(
    docker_service, monkeypatch, race,
):
    events: list[str] = []
    registry = docker_service_module.inflight_creates
    async with contextlib.AsyncExitStack() as stack:

        class FakeRentalClient:
            async def run_container(self, spec):
                events.append("run")
                raise Exception(
                    '409 Client Error: Conflict ("Conflict. The container name "/pod_test" '
                    'is already in use by container "25b3b093".")'
                )

            async def container_status(self, *, container_name):
                if race == "other_create_registers_during_inspect":
                    # a separate create (not this task's context, which already holds the pod)
                    registered, release = asyncio.Event(), asyncio.Event()

                    async def other_create():
                        with registry.track("test", ("miner", "exec")):
                            registered.set()
                            await release.wait()

                    other = asyncio.create_task(other_create(), context=contextvars.Context())

                    async def finish_other():
                        release.set()
                        await other

                    stack.push_async_callback(finish_other)
                    await registered.wait()
                return "created"

            async def remove_container(self, *, container_name, force, remove_volumes):
                events.append(f"rm {container_name} force={force}")
                if race == "pod_started_before_rm":
                    raise Exception("409 Conflict: cannot remove a running container")

        monkeypatch.setattr(docker_service, "stream_log", AsyncMock())
        with registry.track("test", ("miner", "exec")):
            with pytest.raises(docker_service_module._SameNameContainerKept):
                await docker_service._run_rental_docker_create_with_port_retry(
                    docker_client=FakeRentalClient(),
                    ssh_client=Mock(),
                    run_spec=ContainerRunSpec(image="img", name="pod_test"),
                    container_name="pod_test",
                    default_extra={},
                    pod_id="test",
                )
    if race == "other_create_registers_during_inspect":
        assert events == ["run"]
    else:
        assert events == ["run", "rm pod_test force=False"]
    assert not registry.is_running("test")


@pytest.mark.asyncio
@pytest.mark.parametrize("resumed", [False, True])
async def test_rental_create_keeps_a_same_name_container_another_create_made(docker_service, monkeypatch, resumed):
    # gateway review at 37f8176: the transport retry finds the pod's name held on the same image and bridge by a
    # container another create labelled; even a resumed create keeps it, never removes it with its volumes
    from services.rental_docker_sdk import ContainerNameHeldByOtherCreate

    events: list[str] = []

    class FakeRentalClient:
        async def run_container(self, spec):
            events.append("run")
            raise ContainerNameHeldByOtherCreate("a container named pod_test already exists, but this create did not make it")

        async def container_status(self, *, container_name):
            return "created"

        async def remove_container(self, *, container_name, force, remove_volumes):
            events.append(f"rm {container_name} force={force}")

    monkeypatch.setattr(docker_service, "stream_log", AsyncMock())
    registry = docker_service_module.inflight_creates
    resumed_token = docker_service_module.resumed_create.set(resumed)
    try:
        with registry.track("test", ("miner", "exec")), registry.track("test", ("miner", "exec")):
            with pytest.raises(docker_service_module._SameNameContainerKept):
                await docker_service._run_rental_docker_create_with_port_retry(
                    docker_client=FakeRentalClient(),
                    ssh_client=Mock(),
                    run_spec=ContainerRunSpec(image="img", name="pod_test"),
                    container_name="pod_test",
                    default_extra={},
                    pod_id="test",
                )
    finally:
        docker_service_module.resumed_create.reset(resumed_token)
    assert events == ["run"]
    assert not registry.is_running("test")


@pytest.mark.asyncio
@pytest.mark.parametrize("live_creates, removed", [(1, True), (2, False)])
async def test_failed_create_without_container_id_removes_by_name_only_when_no_other_create_is_live(
    docker_service, monkeypatch, live_creates, removed,
):
    monkeypatch.setattr(
        docker_service, "capture_failed_container_diagnostics", AsyncMock(return_value=Mock(container_missing=False))
    )
    ssh_commands = AsyncMock()
    monkeypatch.setattr(docker_service_module, "retry_ssh_command", ssh_commands)
    registry = docker_service_module.inflight_creates
    async with _another_create_live("test", live_creates == 2):
        with registry.track("test", ("miner", "exec")), registry.track("test", ("miner", "exec")):
            await docker_service.cleanup_failed_container_creation(
                ssh_client=Mock(), default_extra={}, container_name="pod_test", pod_id="test",
            )
    assert any("rm -fv pod_test" in str(call) for call in ssh_commands.call_args_list) is removed


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["running", RuntimeError("inspect failed")])
@pytest.mark.parametrize("transport_retry", [False, True])
async def test_redelivered_create_leaves_a_running_same_name_pod_untouched(
    docker_service, monkeypatch, status, transport_retry,
):
    _patch_create_container_happy_path(docker_service, monkeypatch)
    ssh_commands = AsyncMock()
    monkeypatch.setattr(docker_service_module, "retry_ssh_command", ssh_commands)
    pod_id = str(uuid4())
    client = docker_service.rental_docker_client_factory.client
    client.run_error = (
        # the SDK's transport retry met the running flattened pod under the original image's name
        ContainerNameTakenOnRetry(
            f"Docker SDK run container refused after a transport retry: a container named pod_{pod_id} "
            f"already exists with image 'lium-flattened:{pod_id}', not 'daturaai/dlph:test'"
        )
        if transport_retry
        else Exception(
            f'409 Client Error: Conflict ("Conflict. The container name "/pod_{pod_id}" '
            'is already in use by container "25b3b093".")'
        )
    )
    client.container_statuses = [status]
    payload = ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=pod_id,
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
    with docker_service_module.inflight_creates.track(pod_id, docker_service_module.executor_key(payload)):
        result = await docker_service.create_container(
            payload=payload, executor_info=executor_info, keypair=Mock(ss58_address="v"), private_key="encrypted",
        )
    assert isinstance(result, FailedContainerRequest)
    assert not any(f"pod_{pod_id}" in str(call) for call in ssh_commands.call_args_list)
    assert client.removed_containers == []


@pytest.mark.asyncio
@pytest.mark.parametrize("live_creates, removed", [(1, True), (2, False)])
async def test_failed_create_removes_the_pods_volume_only_when_no_other_create_is_live(
    docker_service, monkeypatch, live_creates, removed,
):
    # F-78: the volume is named by pod; another live create of the pod may have restored into it
    monkeypatch.setattr(
        docker_service, "capture_failed_container_diagnostics", AsyncMock(return_value=Mock(container_missing=False))
    )
    ssh_commands = AsyncMock()
    monkeypatch.setattr(docker_service_module, "retry_ssh_command", ssh_commands)
    registry = docker_service_module.inflight_creates
    async with _another_create_live("test", live_creates == 2):
        with registry.track("test", ("miner", "exec")):
            await docker_service.cleanup_failed_container_creation(
                ssh_client=AsyncMock(), default_extra={}, container_name="pod_test", volume_name="volume_test",
                remove_volume=True, container_id="cid", pod_id="test",
            )
    assert any("volume rm volume_test" in str(call) for call in ssh_commands.call_args_list) is removed


def test_every_failed_create_cleanup_that_may_remove_a_volume_names_its_pod():
    # F-78 (review): without pod_id the cleanup cannot see another live create of the pod and removes its volume
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(docker_service_module))
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "cleanup_failed_container_creation"
    ]
    removing = [call for call in calls if any(k.arg == "remove_volume" for k in call.keywords)]
    assert removing and all(any(k.arg == "pod_id" for k in call.keywords) for call in removing)


@pytest.mark.asyncio
async def test_create_container_does_not_repair_vloopback_mountpoint_twice(
    docker_service, monkeypatch,
):
    async def always_fail(*, ssh_client, command, log_tag, log_text, log_extra, timeout):
        raise Exception(_VLOOPBACK_STALE_MOUNT_ERR)

    monkeypatch.setattr(docker_service, "execute_and_stream_logs", always_fail)
    repair = AsyncMock(return_value=True)
    monkeypatch.setattr(docker_service, "repair_stale_vloopback_mountpoint", repair)

    ssh_client = Mock()
    ssh_client.run = AsyncMock(return_value=Mock(exit_status=0, stdout="", stderr=""))

    with pytest.raises(Exception) as exc:
        await docker_service._run_docker_create_with_port_retry(
            ssh_client=ssh_client,
            command="/usr/bin/docker run -d -v volume_test:/root --name pod_test img",
            container_name="pod_test",
            log_tag="t",
            default_extra={},
            timeout=120,
            local_volume="volume_test",
        )

    assert _VLOOPBACK_STALE_MOUNT_ERR in str(exc.value)
    repair.assert_awaited_once()


@pytest.mark.asyncio
async def test_create_container_skips_mountpoint_repair_without_local_volume(
    docker_service, monkeypatch,
):
    async def fail_stale_mount(*, ssh_client, command, log_tag, log_text, log_extra, timeout):
        raise Exception(_VLOOPBACK_STALE_MOUNT_ERR)

    monkeypatch.setattr(docker_service, "execute_and_stream_logs", fail_stale_mount)
    repair = AsyncMock(return_value=True)
    monkeypatch.setattr(docker_service, "repair_stale_vloopback_mountpoint", repair)

    with pytest.raises(Exception) as exc:
        await docker_service._run_docker_create_with_port_retry(
            ssh_client=Mock(),
            command="/usr/bin/docker run -d --name pod_test img",
            container_name="pod_test",
            log_tag="t",
            default_extra={},
            timeout=120,
        )

    assert _VLOOPBACK_STALE_MOUNT_ERR in str(exc.value)
    repair.assert_not_awaited()


_VLOOPBACK_REPAIR_INSPECT = _make_ssh_command_result(stdout="vloopback:latest /mnt/volume_test\n")
_VLOOPBACK_REPAIR_PLUGIN_ID = _make_ssh_command_result(stdout="plugin123\n")
_VLOOPBACK_REPAIR_DEFAULT_ROOT = _make_ssh_command_result(stdout="/var/lib/docker\n")


def _asyncssh_timeout_error() -> asyncssh.TimeoutError:
    # what ssh_client.run(timeout=...) raises: it subclasses both asyncssh.Error and OSError, so
    # every caller that treats those two as "transport died" also swallows a plain command timeout.
    return asyncssh.TimeoutError(None, None, None, None, None, None, "", "")


def _vloopback_repair_commands(ssh_client: AsyncMock) -> list[str]:
    return [call.args[0] for call in ssh_client.run.await_args_list]


@pytest.mark.asyncio
async def test_repair_stale_vloopback_mountpoint_uses_rmdir_helper(docker_service):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(
        side_effect=[
            _VLOOPBACK_REPAIR_INSPECT,
            _VLOOPBACK_REPAIR_PLUGIN_ID,
            _VLOOPBACK_REPAIR_DEFAULT_ROOT,
            _make_ssh_command_result(exit_status=1),
            _make_ssh_command_result(exit_status=0),
        ]
    )

    repaired = await docker_service.repair_stale_vloopback_mountpoint(
        ssh_client=ssh_client,
        local_volume="volume_test",
        default_extra={},
    )

    assert repaired is True
    commands = _vloopback_repair_commands(ssh_client)
    assert commands[2] == _docker_root_dir_shell() + "printf '%s\\n' \"$root\""
    assert commands[3] == (
        "/usr/bin/findmnt /var/lib/docker/plugins/plugin123/propagated-mount/volume_test "
        ">/dev/null 2>&1"
    )
    helper_cmd = commands[-1]
    assert "docker.io/library/alpine:3.19" in helper_cmd
    assert "rmdir" in helper_cmd
    assert "rm -rf" not in helper_cmd
    # `--mount type=bind` so a missing propagated-mount dir fails the helper instead of being created
    assert "--mount type=bind,src=/var/lib/docker/plugins/plugin123/propagated-mount,dst=/mnt" in helper_cmd
    assert " -v " not in helper_cmd
    assert "/mnt/volume_test" in helper_cmd
    assert all(
        call.kwargs.get("timeout") == 30
        for call in ssh_client.run.await_args_list
    )


@pytest.mark.asyncio
async def test_repair_stale_vloopback_mountpoint_inspects_the_plugin_of_a_v2_volume(docker_service):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(
        side_effect=[
            _make_ssh_command_result(stdout="vloopback:v2 /mnt/volume_test\n"),
            _make_ssh_command_result(stdout="v2plugin\n"),
            _VLOOPBACK_REPAIR_DEFAULT_ROOT,
            _make_ssh_command_result(exit_status=1),
            _make_ssh_command_result(exit_status=0),
        ]
    )

    await docker_service.repair_stale_vloopback_mountpoint(
        ssh_client=ssh_client, local_volume="volume_test", default_extra={}
    )

    commands = _vloopback_repair_commands(ssh_client)
    assert commands[1] == "/usr/bin/docker plugin inspect vloopback:v2 --format '{{.Id}}'"
    assert "src=/var/lib/docker/plugins/v2plugin/propagated-mount," in commands[-1]


@pytest.mark.parametrize(
    "docker_info_stdout",
    [
        pytest.param("/mnt/lium-xfs/lium-docker\n", id="as_docker_info_prints_it"),
        pytest.param("/mnt/lium-xfs/lium-docker/\n", id="trailing_slash_dropped"),
    ],
)
@pytest.mark.asyncio
async def test_repair_stale_vloopback_mountpoint_uses_the_hosts_docker_root(
    docker_service, docker_info_stdout
):
    # DAH-3217 / ticket-0313: the provider's data-root is /mnt/lium-xfs/lium-docker; with the
    # /var/lib/docker default, findmnt looked at a path that does not exist and rmdir failed
    # with "No such file or directory" on every cycle. The bind-mount source and the findmnt
    # target both follow `docker info`; the default appears in no command.
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(
        side_effect=[
            _VLOOPBACK_REPAIR_INSPECT,
            _VLOOPBACK_REPAIR_PLUGIN_ID,
            _make_ssh_command_result(stdout=docker_info_stdout),
            _make_ssh_command_result(exit_status=1),
            _make_ssh_command_result(exit_status=0),
        ]
    )

    repaired = await docker_service.repair_stale_vloopback_mountpoint(
        ssh_client=ssh_client,
        local_volume="volume_test",
        default_extra={},
    )

    assert repaired is True
    commands = _vloopback_repair_commands(ssh_client)
    assert commands[3] == (
        "/usr/bin/findmnt /mnt/lium-xfs/lium-docker/plugins/plugin123/propagated-mount/volume_test "
        ">/dev/null 2>&1"
    )
    assert (
        "--mount type=bind,src=/mnt/lium-xfs/lium-docker/plugins/plugin123/propagated-mount,dst=/mnt "
        "docker.io/library/alpine:3.19 rmdir /mnt/volume_test"
    ) in commands[4]
    assert not any("/var/lib/docker" in command for command in commands)


@pytest.mark.parametrize(
    "docker_info_outcome",
    [
        pytest.param(
            _make_ssh_command_result(exit_status=1, stdout=""), id="docker_info_fails_with_no_output"
        ),
        pytest.param(_make_ssh_command_result(stdout="overlay2\n"), id="docker_info_answers_with_no_path"),
        pytest.param(_asyncssh_timeout_error(), id="docker_info_times_out"),
    ],
)
@pytest.mark.asyncio
async def test_repair_stale_vloopback_mountpoint_falls_back_to_the_default_root_when_the_lookup_fails(
    docker_service, caplog, docker_info_outcome
):
    # a root the repair cannot read is not a reason to stop: the repair runs against the default
    # root as it always did, and the fallback is logged with the cause rather than raised
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(
        side_effect=[
            _VLOOPBACK_REPAIR_INSPECT,
            _VLOOPBACK_REPAIR_PLUGIN_ID,
            docker_info_outcome,
            _make_ssh_command_result(exit_status=1),
            _make_ssh_command_result(exit_status=0),
        ]
    )

    with caplog.at_level(logging.WARNING, logger="services.docker_service"):
        repaired = await docker_service.repair_stale_vloopback_mountpoint(
            ssh_client=ssh_client,
            local_volume="volume_test",
            default_extra={"executor_id": "executor-1"},
        )

    assert repaired is True
    commands = _vloopback_repair_commands(ssh_client)
    assert "/usr/bin/findmnt /var/lib/docker/plugins/plugin123/propagated-mount/volume_test" in commands[3]
    assert "--mount type=bind,src=/var/lib/docker/plugins/plugin123/propagated-mount,dst=/mnt" in commands[4]
    fallback_extra = next(
        record.msg.extra
        for record in caplog.records
        if str(record.msg) == "VLOOPBACK_REPAIR_DOCKER_ROOT_FALLBACK"
    )
    assert fallback_extra["fallback"] == "/var/lib/docker"
    assert fallback_extra["executor_id"] == "executor-1"
    assert fallback_extra["local_volume"] == "volume_test"
    if isinstance(docker_info_outcome, Exception):
        # asyncssh's TimeoutError has an empty str(); the log still has to name the cause
        assert fallback_extra["error"].startswith("TimeoutError")
    else:
        assert fallback_extra["error"] == "docker info returned no absolute path"


@pytest.mark.asyncio
async def test_repair_stale_vloopback_mountpoint_refuses_active_mount(docker_service):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(
        side_effect=[
            _VLOOPBACK_REPAIR_INSPECT,
            _VLOOPBACK_REPAIR_PLUGIN_ID,
            _VLOOPBACK_REPAIR_DEFAULT_ROOT,
            _make_ssh_command_result(exit_status=0),
        ]
    )

    repaired = await docker_service.repair_stale_vloopback_mountpoint(
        ssh_client=ssh_client,
        local_volume="volume_test",
        default_extra={},
    )

    assert repaired is False
    assert ssh_client.run.await_count == 4


@pytest.mark.asyncio
async def test_repair_stale_vloopback_mountpoint_refuses_unsafe_volume_name(docker_service):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock()

    for local_volume in ("../volume_test", ".", "volume test"):
        repaired = await docker_service.repair_stale_vloopback_mountpoint(
            ssh_client=ssh_client,
            local_volume=local_volume,
            default_extra={},
        )
        assert repaired is False

    ssh_client.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_repair_stale_vloopback_mountpoint_refuses_non_vloopback_driver(docker_service):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(
        side_effect=[
            _make_ssh_command_result(stdout="local /mnt/volume_test\n"),
        ]
    )

    repaired = await docker_service.repair_stale_vloopback_mountpoint(
        ssh_client=ssh_client,
        local_volume="volume_test",
        default_extra={},
    )

    assert repaired is False
    ssh_client.run.assert_awaited_once()


@pytest.mark.asyncio
async def test_repair_stale_vloopback_mountpoint_refuses_unexpected_mountpoint(docker_service):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(
        side_effect=[
            _make_ssh_command_result(stdout="vloopback:latest /tmp/volume_test\n"),
        ]
    )

    repaired = await docker_service.repair_stale_vloopback_mountpoint(
        ssh_client=ssh_client,
        local_volume="volume_test",
        default_extra={},
    )

    assert repaired is False
    ssh_client.run.assert_awaited_once()


@pytest.mark.parametrize(
    "rmdir_result, absence_check_result",
    [
        pytest.param(
            _make_ssh_command_result(exit_status=12, stderr="not empty"),
            _make_ssh_command_result(exit_status=0),
            id="target_still_present",
        ),
        pytest.param(
            # the propagated-mount dir itself is missing (a guessed docker root): with
            # `--mount type=bind` docker refuses both helpers instead of creating the dir
            _make_ssh_command_result(exit_status=125, stderr="bind source path does not exist"),
            _make_ssh_command_result(exit_status=125, stderr="bind source path does not exist"),
            id="propagated_mount_dir_missing_helper_did_not_run",
        ),
    ],
)
@pytest.mark.asyncio
async def test_repair_stale_vloopback_mountpoint_refuses_non_empty_target(
    docker_service, caplog, rmdir_result, absence_check_result
):
    # a failed rmdir counts as repaired only when the target is proven gone (`test -e` exit 1);
    # a target that is still there, or a helper that could not answer, keeps the repair skipped
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(
        side_effect=[
            _VLOOPBACK_REPAIR_INSPECT,
            _VLOOPBACK_REPAIR_PLUGIN_ID,
            _make_ssh_command_result(stdout="/mnt/lium-xfs/lium-docker\n"),
            _make_ssh_command_result(exit_status=1),
            rmdir_result,
            absence_check_result,
        ]
    )

    with caplog.at_level(logging.INFO, logger="services.docker_service"):
        repaired = await docker_service.repair_stale_vloopback_mountpoint(
            ssh_client=ssh_client,
            local_volume="volume_test",
            default_extra={},
        )

    assert repaired is False
    commands = _vloopback_repair_commands(ssh_client)
    assert len(commands) == 6
    assert commands[5] == (
        "/usr/bin/docker run --rm "
        "--mount type=bind,src=/mnt/lium-xfs/lium-docker/plugins/plugin123/propagated-mount,dst=/mnt "
        "docker.io/library/alpine:3.19 test -e /mnt/volume_test"
    )
    assert not any(
        str(record.msg) == "VLOOPBACK_STALE_MOUNTPOINT_ALREADY_ABSENT" for record in caplog.records
    )
    # the skipped-repair line names the path it tried, so the next wrong-root host is readable
    # from the log alone
    skipped_extra = next(
        record.msg.extra
        for record in caplog.records
        if str(record.msg) == "VLOOPBACK_STALE_MOUNTPOINT_REPAIR_SKIPPED"
    )
    assert skipped_extra["target"] == (
        "/mnt/lium-xfs/lium-docker/plugins/plugin123/propagated-mount/volume_test"
    )
    assert skipped_extra["exit_status"] == rmdir_result.exit_status
    assert skipped_extra["stderr"] == rmdir_result.stderr


@pytest.mark.asyncio
async def test_repair_stale_vloopback_mountpoint_counts_a_hand_removed_target_as_repaired(
    docker_service, caplog
):
    # DAH-3398 / ticket-0313: the provider removed the stale propagated-mount dir by hand, as our
    # ticket replies ask. rmdir then fails on every cycle, and before this the failed rmdir was a
    # failed repair, so recovery never reached `start_existing_container` (24 h of POD_NOT_RUNNING
    # after the directory was gone). A target that is proven absent is already repaired.
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(
        side_effect=[
            _VLOOPBACK_REPAIR_INSPECT,
            _VLOOPBACK_REPAIR_PLUGIN_ID,
            _make_ssh_command_result(stdout="/mnt/lium-xfs/lium-docker\n"),
            _make_ssh_command_result(exit_status=1),
            _make_ssh_command_result(
                exit_status=1,
                stderr="rmdir: '/mnt/volume_test': No such file or directory",
            ),
            _make_ssh_command_result(exit_status=1),
        ]
    )

    with caplog.at_level(logging.INFO, logger="services.docker_service"):
        repaired = await docker_service.repair_stale_vloopback_mountpoint(
            ssh_client=ssh_client,
            local_volume="volume_test",
            default_extra={"executor_id": "executor-1"},
        )

    assert repaired is True
    commands = _vloopback_repair_commands(ssh_client)
    assert len(commands) == 6
    # the absence check reads the same bind-mounted dir the rmdir used, from the same helper image
    assert commands[5] == (
        "/usr/bin/docker run --rm "
        "--mount type=bind,src=/mnt/lium-xfs/lium-docker/plugins/plugin123/propagated-mount,dst=/mnt "
        "docker.io/library/alpine:3.19 test -e /mnt/volume_test"
    )
    assert all(call.kwargs.get("timeout") == 30 for call in ssh_client.run.await_args_list)
    events = [str(record.msg) for record in caplog.records]
    assert "VLOOPBACK_STALE_MOUNTPOINT_REPAIR_SKIPPED" not in events
    assert "VLOOPBACK_STALE_MOUNTPOINT_REPAIRED" not in events
    absent_extra = next(
        record.msg.extra
        for record in caplog.records
        if str(record.msg) == "VLOOPBACK_STALE_MOUNTPOINT_ALREADY_ABSENT"
    )
    assert absent_extra["executor_id"] == "executor-1"
    assert absent_extra["target"] == (
        "/mnt/lium-xfs/lium-docker/plugins/plugin123/propagated-mount/volume_test"
    )


@pytest.mark.asyncio
async def test_wait_for_port_check_filter_includes_health_check(docker_service):
    """wait_for_port_check_containers must OR-filter container_{hotkey}_* AND health_check_*.

    DAH-1991: backend-created health_check_* probes (hotkey-agnostic) compete
    for the same port range as user rentals. Without this filter, the wait
    guard would proceed while a probe holds port 9101, causing `docker run` to
    fail with "port is already allocated".
    """
    from unittest.mock import patch

    seen_commands: list[str] = []

    class FakeSSHClient:
        async def run(self, cmd):
            seen_commands.append(cmd)
            return MagicMock(stdout="", stderr="", exit_status=0)

    class FakeConnect:
        async def __aenter__(self_inner):
            return FakeSSHClient()

        async def __aexit__(self_inner, *_):
            return None

    # Mock asyncssh.connect to return our fake client and bypass pkey decoding
    with patch("services.docker_service.asyncssh.connect", return_value=FakeConnect()), \
         patch("services.docker_service.asyncssh.import_private_key", return_value=MagicMock()):
        docker_service.ssh_service.decrypt_payload = Mock(return_value="---BEGIN---\n---END---")
        executor_info = ExecutorSSHInfo(
            uuid=str(uuid4()),
            address="127.0.0.1",
            port=10001,
            ssh_username="root",
            ssh_port=2201,
            python_path="/usr/bin/python",
            root_dir="/root",
            port_range="9100-9130",
            port_mappings=None,
            price_per_gpu=0.17,
            ssh_host_key=None,
            tdx_quote=None,
        )
        keypair_mock = MagicMock()
        keypair_mock.ss58_address = "5Test"

        removed, message = await docker_service.wait_for_port_check_containers(
            executor_info=executor_info,
            miner_hotkey="5TestMiner",
            keypair=keypair_mock,
            private_key="encrypted-private-key",
        )

    assert removed is False
    assert message == "No port check containers found"
    # Inspect the docker ps command
    ps_cmd = next((c for c in seen_commands if "docker ps" in c), "")
    assert ps_cmd, f"No docker ps command issued. Commands seen: {seen_commands}"
    # Both filters must be present
    assert "name=^container_5TestMiner_" in ps_cmd
    assert "name=^health_check_" in ps_cmd
    # the port verifier's host-network container holds the range's host ports
    assert "name=^port_test_" in ps_cmd


@pytest.mark.asyncio
@pytest.mark.parametrize("filler", [True, False])
async def test_wait_for_port_check_filler_leaves_backend_health_check_running(docker_service, filler):
    """DAH-6756: a filler create force-removed the backend's running health_check_* probe, which
    then failed ('sshd binary not found', SSH auth) and failed the node. A filler removes no probe;
    a customer rental still does (DAH-2272)."""
    commands: list[str] = []

    class FakeSSHClient:
        async def run(self, cmd):
            commands.append(cmd)
            return MagicMock(stdout="health_check_abc\n", stderr="", exit_status=0)

    removed, message = await docker_service.wait_for_port_check_containers(
        executor_info=MagicMock(),
        miner_hotkey="5TestMiner",
        keypair=MagicMock(),
        private_key="encrypted-private-key",
        ssh_client=FakeSSHClient(),
        probed_container_names=("health_check_abc",),
        is_filler_create=filler,
    )

    removes = [c for c in commands if "docker rm" in c]
    if filler:
        assert (removed, message) == (False, "Filler create leaves probe containers running")
        assert commands == []
    else:
        assert removed is True
        assert len(removes) == 1 and "name=^health_check_" in removes[0]



@pytest.mark.asyncio
async def test_filler_create_container_removes_no_probe_and_has_no_live_re_removal(docker_service, monkeypatch):
    """DAH-6756 (review): through `create_container`, a filler issues no probe `docker rm`, and the
    bind-refusal retry gets no live re-removal to run."""
    commands: list[str] = []

    async def run(cmd, *args, **kwargs):
        commands.append(cmd)
        return _make_ssh_command_result(stdout="health_check_abc\n")

    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(side_effect=run)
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
        docker_service, "generate_portMappings", AsyncMock(return_value=([(20000, 20020, 20020)], None))
    )
    # nothing removed, so the probe's port-check listing reaches the pre-run step
    for name in ("clean_existing_containers", "clean_stale_vloopback_volumes"):
        monkeypatch.setattr(docker_service, name, AsyncMock(return_value=[]))
    monkeypatch.setattr(docker_service, "create_local_volume", AsyncMock())
    monkeypatch.setattr(docker_service, "check_container_running", AsyncMock(return_value=True))
    for name in ("execute_and_stream_logs", "stream_log", "finish_stream_logs", "handle_stream_logs"):
        monkeypatch.setattr(docker_service, name, AsyncMock())
    # every other section None: its consumer runs its own command
    probe = PrerunHostProbe(
        **{f.name: None for f in dataclasses.fields(PrerunHostProbe) if f.name != "container_ids"}
    )
    probe = dataclasses.replace(probe, port_check_container_names=("health_check_abc",))
    monkeypatch.setattr(docker_service, "probe_prerun_host", AsyncMock(return_value=probe))
    retry_kwargs: dict = {}

    async def create_with_retry(**kwargs):
        retry_kwargs.update(kwargs)
        return "container-id"

    monkeypatch.setattr(docker_service, "_run_rental_docker_create_with_port_retry", create_with_retry)

    payload = ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.FILLER,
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

    await docker_service.create_container(
        payload=payload, executor_info=executor_info, keypair=Mock(ss58_address="v"), private_key="encrypted"
    )

    docker_service.probe_prerun_host.assert_awaited()
    assert "remove_port_checks_listed_live" in retry_kwargs
    assert retry_kwargs["remove_port_checks_listed_live"] is None
    assert not [c for c in commands if "docker rm" in c and "health_check" in c]

@pytest.mark.asyncio
async def test_wait_for_port_check_does_not_block_other_miner(docker_service):
    """A container_<other_hotkey>_* container on a shared host does NOT block us.

    Regression guard for Scenario 3 in the DAH-1991 pre-mortem: the hotkey
    scope on `container_*` must be preserved; adding health_check_* must NOT
    accidentally collapse the cross-miner isolation.
    """
    from unittest.mock import patch

    class FakeSSHClient:
        def __init__(self, stdout):
            self._stdout = stdout

        async def run(self, cmd):
            # Return empty — neither our prefix nor health_check_ matches
            return MagicMock(stdout="", stderr="", exit_status=0)

    class FakeConnect:
        async def __aenter__(self_inner):
            # stdout empty means nothing matches; simulating OTHER-miner container is
            # invisible under filter name=^container_{our_hotkey}_
            return FakeSSHClient(stdout="")

        async def __aexit__(self_inner, *_):
            return None

    with patch("services.docker_service.asyncssh.connect", return_value=FakeConnect()), \
         patch("services.docker_service.asyncssh.import_private_key", return_value=MagicMock()):
        docker_service.ssh_service.decrypt_payload = Mock(return_value="x")
        executor_info = ExecutorSSHInfo(
            uuid=str(uuid4()),
            address="127.0.0.1",
            port=10001,
            ssh_username="root",
            ssh_port=2201,
            python_path="/usr/bin/python",
            root_dir="/root",
            port_range="9100-9130",
            port_mappings=None,
            price_per_gpu=0.17,
            ssh_host_key=None,
            tdx_quote=None,
        )
        keypair_mock = MagicMock()
        keypair_mock.ss58_address = "5Test"

        removed, message = await docker_service.wait_for_port_check_containers(
            executor_info=executor_info,
            miner_hotkey="5OurHotkey",
            keypair=keypair_mock,
            private_key="x",
        )

    assert removed is False
    assert message == "No port check containers found"


# ---------------------------------------------------------------------------
# DAH-2018: container-name conflict — between port-allocated retries we
# `docker rm -fv <container_name>` to release the name Docker reserved during
# the prior `docker run` parse. Cleanup runs AFTER the backoff sleep so the
# rm→run window stays tight; cleanup failures warn-log but never abort.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_create_container_removes_stale_container_between_port_retries(
    docker_service, monkeypatch,
):
    """Between port-allocated retries: sleep first, then docker rm -fv, then re-run.

    Pins both the rm command itself and the ordering vs the backoff sleep, so
    the rm→run window stays as tight as possible.
    """
    events: list[tuple] = []
    calls = {"n": 0}

    async def fake_execute(*, ssh_client, command, log_tag, log_text, log_extra, timeout):
        calls["n"] += 1
        events.append(("execute", calls["n"]))
        if calls["n"] == 1:
            raise Exception(_PORT_ALLOCATED_ERR)

    monkeypatch.setattr(docker_service, "execute_and_stream_logs", fake_execute)

    async def fake_sleep(s):
        events.append(("sleep", s))

    monkeypatch.setattr("services.docker_service.asyncio.sleep", fake_sleep)

    ssh_client = Mock()

    async def fake_ssh_run(cmd):
        events.append(("ssh_run", cmd))
        return Mock(exit_status=0, stdout="", stderr="")

    ssh_client.run = fake_ssh_run

    await docker_service._run_docker_create_with_port_retry(
        ssh_client=ssh_client,
        command="/usr/bin/docker run -d -p 9101:9101 --name pod_test img",
        container_name="pod_test",
        log_tag="t",
        default_extra={},
        timeout=120,
    )

    assert calls["n"] == 2
    assert events == [
        ("execute", 1),
        ("sleep", 5),
        ("ssh_run", "/usr/bin/docker rm -fv pod_test"),
        ("execute", 2),
    ]


@pytest.mark.asyncio
async def test_port_retry_continues_when_rm_cleanup_fails(
    docker_service, monkeypatch,
):
    """A failing `docker rm -fv` must warning-log but not abort the retry loop."""
    calls = {"n": 0}

    async def fake_execute(*, ssh_client, command, log_tag, log_text, log_extra, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            raise Exception(_PORT_ALLOCATED_ERR)

    monkeypatch.setattr(docker_service, "execute_and_stream_logs", fake_execute)

    async def fake_sleep(s):
        pass

    monkeypatch.setattr("services.docker_service.asyncio.sleep", fake_sleep)

    rm_calls: list[str] = []
    ssh_client = Mock()

    async def fake_ssh_run(cmd):
        # Raise only on docker rm to avoid masking unrelated future ssh calls.
        if "docker rm" in cmd:
            rm_calls.append(cmd)
            raise Exception("rm failed")
        return Mock(exit_status=0, stdout="", stderr="")

    ssh_client.run = fake_ssh_run

    warning_msgs: list[str] = []

    def capture_warning(msg, *args, **kwargs):
        warning_msgs.append(str(msg))

    monkeypatch.setattr("services.docker_service.logger.warning", capture_warning)

    # Should NOT raise — second attempt succeeds after the rm failure.
    await docker_service._run_docker_create_with_port_retry(
        ssh_client=ssh_client,
        command="/usr/bin/docker run -d -p 9101:9101 --name pod_test img",
        container_name="pod_test",
        log_tag="t",
        default_extra={},
        timeout=120,
    )

    assert calls["n"] == 2
    # rm was attempted exactly once (between the two execute attempts).
    assert rm_calls == ["/usr/bin/docker rm -fv pod_test"]
    # And the failure was warning-logged with the documented tag.
    assert any("PORT_RETRY_STALE_RM_FAILED" in m for m in warning_msgs)


@pytest.mark.asyncio
async def test_remove_failed_rental_container_for_retry_removes_anonymous_volumes(
    docker_service,
):
    """DAH-2375: SDK failed-create cleanup passes remove_volumes=True so anonymous
    volumes (dind images declare VOLUME /var/lib/docker) don't leak; named volumes
    are never removed by it."""
    docker_client = _FakeRentalDockerClient()

    await docker_service._remove_failed_rental_container_for_retry(
        docker_client=docker_client,
        container_name="pod_test",
        default_extra={},
        warning_event="PORT_RETRY_STALE_RM_FAILED",
    )

    assert docker_client.removed_containers == [
        {
            "container_name": "pod_test",
            "force": True,
            "remove_volumes": True,
        }
    ]


@pytest.mark.asyncio
async def test_other_docker_errors_skip_rm_cleanup(
    docker_service, monkeypatch,
):
    """Non-port-allocated errors must propagate immediately and never trigger rm."""
    async def fail_other(*, ssh_client, command, log_tag, log_text, log_extra, timeout):
        raise Exception("docker: Error response from daemon: No such image: bogus:latest")

    monkeypatch.setattr(docker_service, "execute_and_stream_logs", fail_other)

    ssh_client = Mock()
    ssh_client.run = AsyncMock()

    with pytest.raises(Exception, match="No such image"):
        await docker_service._run_docker_create_with_port_retry(
            ssh_client=ssh_client,
            command="/usr/bin/docker run -d --name pod_test bogus:latest",
            container_name="pod_test",
            log_tag="t",
            default_extra={},
            timeout=120,
        )

    # Non-port-allocated path must NOT issue any rm.
    ssh_client.run.assert_not_called()


# ---------------------------------------------------------------------------
# DAH-2018: late re-check of port_check containers right before `docker run`
# (after the image pull) reuses the open ssh_client instead of dialing again.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wait_for_port_check_reuses_provided_ssh_client(docker_service):
    """When ssh_client is passed, the wait must reuse it — no asyncssh.connect.

    The early call in miner_service runs before image pull; the late call
    inside create_container runs after image pull, on the already-open
    rental session. Opening a second SSH connection here would be wasteful
    and would widen the TOCTOU gap. The function must skip both
    decrypt_payload and asyncssh.connect when ssh_client is supplied.
    """
    from unittest.mock import patch

    seen_commands: list[str] = []

    class FakeSSHClient:
        async def run(self, cmd):
            seen_commands.append(cmd)
            return MagicMock(stdout="", stderr="", exit_status=0)

    ssh_client = FakeSSHClient()

    decrypt_called = {"n": 0}
    docker_service.ssh_service.decrypt_payload = Mock(
        side_effect=lambda *a, **k: (_inc(decrypt_called) or "x")
    )

    with patch("services.docker_service.asyncssh.connect") as connect_mock, \
         patch("services.docker_service.asyncssh.import_private_key") as pkey_mock:
        removed, message = await docker_service.wait_for_port_check_containers(
            executor_info=MagicMock(),
            miner_hotkey="5TestMiner",
            keypair=MagicMock(),
            private_key="ignored",
            ssh_client=ssh_client,
        )

    assert removed is False
    assert message == "No port check containers found"
    # The reused-session path must skip the connect dance entirely.
    connect_mock.assert_not_called()
    pkey_mock.assert_not_called()
    assert decrypt_called["n"] == 0
    # And the docker ps probe must still run on the supplied client.
    assert any("docker ps" in c for c in seen_commands)


def _inc(d):
    d["n"] += 1


@pytest.mark.asyncio
async def test_wait_for_port_check_late_call_force_cleans_stale_health_check(
    docker_service,
):
    """If a health_check_* probe is still up at the late re-check, force-clean it.

    Reproduces the May-1 incident: backend HC bound the same host port the
    rental allocated, image pull (~3min) elapsed, and the early check result
    was stale by `docker run` time. DAH-2272: the late call must force-remove
    the lingering health_check_* container IMMEDIATELY (no wait) before the
    rental's docker run.
    """

    class FakeSSHClient:
        seen: list[str] = []

        async def run(self_inner, cmd):
            FakeSSHClient.seen.append(cmd)
            if "docker ps --format" in cmd:
                return MagicMock(
                    stdout="health_check_1777635787\n",
                    stderr="", exit_status=0,
                )
            # The xargs force-rm command — docker rm prints the removed container's ID.
            return MagicMock(stdout="3f2a9c1d7e4b\n", stderr="", exit_status=0)

    removed, message = await docker_service.wait_for_port_check_containers(
        executor_info=MagicMock(),
        miner_hotkey="5TestMiner",
        keypair=MagicMock(),
        private_key="ignored",
        ssh_client=FakeSSHClient(),
    )

    assert removed is True
    assert "forcefully removed" in message
    # Must have issued the force-rm xargs command targeting both prefixes.
    assert any(
        "docker rm -f" in c and "health_check_" in c and "container_5TestMiner_" in c
        for c in FakeSSHClient.seen
    ), f"force-rm xargs missing. Seen: {FakeSSHClient.seen}"
    # Exactly one docker-ps check — no polling loop.
    ps_checks = [c for c in FakeSSHClient.seen if "docker ps --format" in c]
    assert len(ps_checks) == 1, f"expected 1 docker ps check, saw: {ps_checks}"


# ---------------------------------------------------------------------------
# DAH-2272: rentals never wait — a lingering probe is force-removed on sight.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wait_for_port_check_forces_immediately_when_present(docker_service):
    """A probe present on the first (only) check is force-removed immediately,
    with NO sleep and exactly one docker-ps — the rental never waits (DAH-2272)."""
    class FakeSSHClient:
        seen: list[str] = []

        async def run(self_inner, cmd):
            FakeSSHClient.seen.append(cmd)
            if "docker ps --format" in cmd:
                return MagicMock(stdout="container_5TestMiner_9101\n", stderr="", exit_status=0)
            return MagicMock(stdout="3f2a9c1d7e4b\n", stderr="", exit_status=0)

    sleep_calls = {"n": 0}

    async def counting_sleep(_):
        sleep_calls["n"] += 1

    import services.docker_service as svc_mod
    real_sleep = svc_mod.asyncio.sleep
    svc_mod.asyncio.sleep = counting_sleep
    try:
        removed, message = await docker_service.wait_for_port_check_containers(
            executor_info=MagicMock(),
            miner_hotkey="5TestMiner",
            keypair=MagicMock(),
            private_key="ignored",
            ssh_client=FakeSSHClient(),
        )
    finally:
        svc_mod.asyncio.sleep = real_sleep

    assert removed is True
    assert "forcefully removed" in message
    assert sleep_calls["n"] == 0, "the rental path must never sleep waiting on a probe"
    ps_checks = [c for c in FakeSSHClient.seen if "docker ps --format" in c]
    assert len(ps_checks) == 1, f"expected exactly 1 docker ps check, saw: {ps_checks}"
    # Force-rm targets BOTH prefixes.
    assert any(
        "docker rm -f" in c and "health_check_" in c and "container_5TestMiner_" in c
        for c in FakeSSHClient.seen
    ), f"force-rm xargs missing. Seen: {FakeSSHClient.seen}"


# ---------------------------------------------------------------------------
# DAH-2183: validator-side fresh vloopback sizing
# ---------------------------------------------------------------------------

_SIZING_GB = 1024 ** 3


def _make_sizing_payload(**overrides) -> ContainerCreateRequest:
    defaults = dict(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        docker_image="daturaai/pytorch:test",
        user_public_keys=["ssh-ed25519 test-key"],
        gpu_uuids=["GPU-test"],
    )
    defaults.update(overrides)
    return ContainerCreateRequest(**defaults)


def _make_sizing_ssh_client(
    df_avail_bytes: int,
    volume_ls_stdout: str = "",
    volume_inspect_stdout: str = "",
    df_error: bool = False,
) -> Mock:
    def run(command, **kwargs):
        if "docker info" in command:
            return Mock(stdout="/var/lib/docker\n", exit_status=0)
        if "df -P -B1 /hostfs" in command:
            if df_error:
                raise Exception("df boom")
            return Mock(
                stdout=(
                    "Filesystem           1-blocks       Used Available Capacity Mounted on\n"
                    f"/dev/vda1            1000 500 {df_avail_bytes}  80% /hostfs\n"
                ),
                exit_status=0,
            )
        if "volume ls" in command:
            return Mock(stdout=volume_ls_stdout, exit_status=0)
        if "volume inspect" in command:
            return Mock(stdout=volume_inspect_stdout, exit_status=0)
        raise AssertionError(f"unexpected ssh command: {command}")

    ssh_client = Mock()
    ssh_client.run = AsyncMock(side_effect=run)
    return ssh_client


@pytest.mark.asyncio
async def test_get_fs_available_bytes_happy_parse(docker_service):
    # Arrange: df runs via helper container; POSIX -P output, Available = 4th column.
    ssh_client = Mock()
    ssh_client.run = AsyncMock(
        return_value=Mock(
            stdout=(
                "Filesystem           1-blocks       Used Available Capacity Mounted on\n"
                "/dev/vda1            103865303040 83581857792 20266668032  80% /hostfs\n"
            ),
            exit_status=0,
        )
    )

    # Act
    avail = await docker_service._get_fs_available_bytes(ssh_client, "/var/lib/docker")

    # Assert
    assert avail == 20266668032
    command = ssh_client.run.call_args.args[0]
    assert command == (
        "/usr/bin/docker run --rm -v /var/lib/docker:/hostfs:ro "
        "docker.io/library/alpine:3.19 df -P -B1 /hostfs"
    )


@pytest.mark.asyncio
async def test_get_fs_available_bytes_nonzero_exit_raises(docker_service):
    # Arrange
    ssh_client = Mock()
    ssh_client.run = AsyncMock(
        return_value=Mock(stdout="", stderr="docker: boom", exit_status=125)
    )

    # Act / Assert
    with pytest.raises(Exception, match="docker: boom"):
        await docker_service._get_fs_available_bytes(ssh_client, "/var/lib/docker")


@pytest.mark.asyncio
async def test_get_fs_available_bytes_garbage_output_raises(docker_service):
    # Arrange: data line lacks a numeric 4th column.
    ssh_client = Mock()
    ssh_client.run = AsyncMock(
        return_value=Mock(stdout="Filesystem\ngarbage line\n", exit_status=0)
    )

    # Act / Assert
    with pytest.raises(Exception, match="Unexpected df output"):
        await docker_service._get_fs_available_bytes(ssh_client, "/var/lib/docker")


@pytest.mark.asyncio
async def test_resolve_volume_sizing_legacy_passthrough(docker_service):
    # Arrange
    payload = _make_sizing_payload(volume_limit_gb=40, storage_limit_gb=20)
    ssh_client = Mock()
    ssh_client.run = AsyncMock()

    # Act
    result = await docker_service.resolve_volume_sizing(ssh_client, payload, "tag", {})

    # Assert
    assert result.path == "legacy"
    assert result.volume_limit_gb == 40
    assert result.storage_limit_gb == 20
    assert result.capped_by is None
    ssh_client.run.assert_not_called()


@pytest.mark.asyncio
async def test_resolve_volume_sizing_fresh_pool_bound(docker_service):
    # Arrange: df_avail=900GB, existing volumes=300GB, overhead 20 -> pool 1180GB,
    # disk_share 0.5 -> the volume takes 590GB of it (DAH-6187: the storage is a quota) -> storage 295GB.
    payload = _make_sizing_payload(disk_share=0.5, storage_limit_gb=1)
    ssh_client = _make_sizing_ssh_client(
        df_avail_bytes=900 * _SIZING_GB,
        volume_ls_stdout="volume_abc vloopback:latest\nother_volume local\n",
        volume_inspect_stdout=f"{300 * _SIZING_GB}|<no value>\n",
    )

    # Act
    result = await docker_service.resolve_volume_sizing(ssh_client, payload, "tag", {})

    # Assert
    assert result.path == "fresh"
    assert result.capped_by == "pool"
    assert result.volume_limit_gb == 590
    assert result.storage_limit_gb == 295
    assert result.df_avail_bytes == 900 * _SIZING_GB
    assert result.existing_volumes_bytes == 300 * _SIZING_GB


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stderr", "path", "existing_gb"),
    [
        ("Error response from daemon: get volume_gone: no such volume\n", "fresh", 300),
        ("Cannot connect to the Docker daemon\n", "fresh_fallback", None),
    ],
)
async def test_resolve_volume_sizing_skips_a_volume_removed_before_the_inspect(
    docker_service, stderr, path, existing_gb
):
    # The renter deleted one pod while creating the next: the listed volume_gone is gone by the inspect.
    # Only that error sizes from the volumes still there; any other inspect error still falls back.
    payload = _make_sizing_payload(disk_share=0.5, storage_limit_gb=1, volume_limit_gb=447)
    ssh_client = _make_sizing_ssh_client(
        df_avail_bytes=900 * _SIZING_GB,
        volume_ls_stdout="volume_gone vloopback:latest\nvolume_kept vloopback:latest\n",
    )
    run = ssh_client.run.side_effect

    def inspect(command, **kwargs):
        if "volume inspect" not in command:
            return run(command, **kwargs)
        if "volume_gone" in command:
            return Mock(stdout="", stderr=stderr, exit_status=1)
        return Mock(stdout=f"{300 * _SIZING_GB}|<no value>\n", stderr="", exit_status=0)

    ssh_client.run = AsyncMock(side_effect=inspect)

    result = await docker_service.resolve_volume_sizing(ssh_client, payload, "tag", {})

    assert result.path == path
    if existing_gb is not None:
        assert result.existing_volumes_bytes == existing_gb * _SIZING_GB


@pytest.mark.asyncio
@pytest.mark.parametrize("with_probe", [True, False])
async def test_resolve_volume_sizing_takes_the_free_disk_measured_under_the_flatten_lock(docker_service, with_probe):
    # an earlier probe (or a df outside the lock) may predate an image copy; the locked measure wins
    payload = _make_sizing_payload(disk_share=0.5, storage_limit_gb=1)
    ssh_client = _make_sizing_ssh_client(df_avail_bytes=900 * _SIZING_GB, volume_ls_stdout="", volume_inspect_stdout="")
    probe = VolumeHostProbe("/var/lib/docker", 900 * _SIZING_GB, [], True) if with_probe else None

    result = await docker_service.resolve_volume_sizing(
        ssh_client, payload, "tag", {}, host_probe=probe, locked_df_avail_bytes=600 * _SIZING_GB
    )

    assert result.path == "fresh"
    assert result.df_avail_bytes == 600 * _SIZING_GB


@pytest.mark.asyncio
async def test_resolve_volume_sizing_fresh_caps_volume_at_ext4_file_limit(docker_service):
    # Arrange: ~28 TiB free, whole node -> 2/3 slice is ~18 TiB, above the 16 TiB ext4 file cap.
    payload = _make_sizing_payload(disk_share=1.0, storage_limit_gb=1)
    ssh_client = _make_sizing_ssh_client(
        df_avail_bytes=28 * 1024 * _SIZING_GB,
        volume_ls_stdout="other_volume local\n",
    )

    # Act
    result = await docker_service.resolve_volume_sizing(ssh_client, payload, "tag", {})

    # Assert
    assert result.path == "fresh"
    assert result.capped_by == "max_file_size"
    assert result.volume_limit_gb == 16 * 1024 - 1


@pytest.mark.asyncio
async def test_resolve_volume_sizing_storage_opt_unsupported_short_circuits(docker_service):
    # Arrange: backend signals the host can't enforce --storage-opt by sending
    # storage_limit_gb=None (mirrors calc_volume_storage_limit's (None, None)
    # return when executor.is_storage_limit_supported is False). The validator
    # must skip fresh re-derivation regardless of disk_share and pass the
    # payload's limits through untouched, so create_container omits
    # --storage-opt; otherwise dockerd rejects the run with "supported only
    # for overlay over xfs with 'pquota'".
    payload = _make_sizing_payload(disk_share=0.5, volume_limit_gb=100, storage_limit_gb=None)
    ssh_client = Mock()
    ssh_client.run = AsyncMock()
    probe = VolumeHostProbe(
        "/var/lib/docker", None, [], True, docker_root_fs_type="ext2/ext3", docker_root_free_bytes=500 * 1024**3
    )

    # Act
    result = await docker_service.resolve_volume_sizing(ssh_client, payload, "tag", {}, host_probe=probe)

    # Assert
    assert result.path == "storage_opt_unsupported"
    assert result.volume_limit_gb == 100
    assert result.storage_limit_gb is None
    ssh_client.run.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fs_type", "with_probe", "free_gb", "flatten_copy_gb", "expected_volume_gb", "expected_path"),
    [
        ("ext2/ext3", True, 500, None, 100, "storage_opt_unsupported"),
        ("xfs", True, 500, None, 100, "storage_opt_unsupported"),
        # DAH-7683: btrfs shuts down the volume's filesystem on a full host disk, ZFS refuses its direct I/O
        ("btrfs", True, 500, None, None, "storage_opt_unsupported_folder_volume"),
        ("zfs", True, 500, None, None, "storage_opt_unsupported_folder_volume"),
        ("", True, 500, None, None, "storage_opt_unsupported_folder_volume"),
        ("ext2/ext3", False, 500, None, None, "storage_opt_unsupported_folder_volume"),
        # the whole volume file is written at the create: it must fit beside the system reserve after the pull
        ("ext2/ext3", True, 120, None, 100, "storage_opt_unsupported"),
        ("ext2/ext3", True, 119, None, None, "storage_opt_unsupported_folder_volume"),
        ("ext2/ext3", True, None, None, None, "storage_opt_unsupported_folder_volume"),  # the free disk is not read
        # and beside the one-layer copy of a many-layer image on Sysbox
        ("ext2/ext3", True, 160, 40, 100, "storage_opt_unsupported"),
        ("ext2/ext3", True, 159, 40, None, "storage_opt_unsupported_folder_volume"),
    ],
)
async def test_a_sized_volume_beside_an_uncapped_container_needs_an_ext4_or_xfs_docker_disk_with_room(
    docker_service, fs_type, with_probe, free_gb, flatten_copy_gb, expected_volume_gb, expected_path
):
    payload = _make_sizing_payload(disk_share=1.0, volume_limit_gb=100, storage_limit_gb=None)
    free_bytes = None if free_gb is None else free_gb * 1024**3
    probe = (
        VolumeHostProbe("/var/lib/docker", None, [], True, docker_root_fs_type=fs_type, docker_root_free_bytes=free_bytes)
        if with_probe
        else None
    )

    result = await docker_service.resolve_volume_sizing(
        Mock(),
        payload,
        "tag",
        {},
        host_probe=probe,
        flatten_copy_bytes=None if flatten_copy_gb is None else flatten_copy_gb * 1024**3,
    )

    assert (result.volume_limit_gb, result.storage_limit_gb, result.path) == (expected_volume_gb, None, expected_path)


@pytest.mark.asyncio
async def test_a_legacy_payload_with_a_capped_container_keeps_its_volume_on_any_docker_disk(docker_service):
    payload = _make_sizing_payload(volume_limit_gb=100, storage_limit_gb=50)
    probe = VolumeHostProbe("/var/lib/docker", None, [], True, docker_root_fs_type="btrfs")

    result = await docker_service.resolve_volume_sizing(Mock(), payload, "tag", {}, host_probe=probe)

    assert (result.volume_limit_gb, result.storage_limit_gb, result.path) == (100, 50, "legacy")


@pytest.mark.asyncio
async def test_resolve_volume_sizing_fresh_request_cap_bound(docker_service):
    # Arrange: pool slice would be 590GB but request cap is 100GB * 1.5 = 150GB.
    payload = _make_sizing_payload(disk_share=0.5, volume_limit_gb=100, storage_limit_gb=50)
    ssh_client = _make_sizing_ssh_client(
        df_avail_bytes=900 * _SIZING_GB,
        volume_ls_stdout="volume_abc vloopback\n",
        volume_inspect_stdout=f"{300 * _SIZING_GB}|<no value>\n",
    )

    # Act
    result = await docker_service.resolve_volume_sizing(ssh_client, payload, "tag", {})

    # Assert
    assert result.path == "fresh"
    assert result.capped_by == "request_cap"
    assert result.volume_limit_gb == 100
    assert result.storage_limit_gb == 50


@pytest.mark.asyncio
async def test_resolve_volume_sizing_fresh_df_guard_bound(docker_service):
    # Arrange: df_avail=50GB, existing=1000GB, share=0.9 -> pool slice 927GB,
    # df guard (50-10)*1.5 = 60GB wins -> volume 40GB, storage 20GB.
    payload = _make_sizing_payload(disk_share=0.9, storage_limit_gb=1)
    ssh_client = _make_sizing_ssh_client(
        df_avail_bytes=50 * _SIZING_GB,
        volume_ls_stdout="volume_abc vloopback\n",
        volume_inspect_stdout="<no value>|1000g\n",
    )

    # Act
    result = await docker_service.resolve_volume_sizing(ssh_client, payload, "tag", {})

    # Assert
    assert result.path == "fresh"
    assert result.capped_by == "df_guard"
    assert result.volume_limit_gb == 40
    assert result.storage_limit_gb == 20


@pytest.mark.asyncio
async def test_a_rental_with_a_volume_keeps_its_s3fs_cache_reserve_out_of_the_pod_volume(docker_service):
    # DAH-7320: same node as the df_guard case; the Volume's s3fs cache may take 20 GB of it, so
    # df_guard is (50-20-10)*1.5 = 30GB -> volume 20GB
    payload = _make_sizing_payload(
        disk_share=0.9,
        storage_limit_gb=1,
        external_volume_info=ExternalVolumeInfo(
            name="celium-volume", plugin="s3fs", iam_user_access_key="k", iam_user_secret_key="s"
        ),
    )
    ssh_client = _make_sizing_ssh_client(
        df_avail_bytes=50 * _SIZING_GB,
        volume_ls_stdout="volume_abc vloopback\n",
        volume_inspect_stdout="<no value>|1000g\n",
    )

    result = await docker_service.resolve_volume_sizing(ssh_client, payload, "tag", {})

    assert (result.capped_by, result.volume_limit_gb) == ("df_guard", 20)


@pytest.mark.asyncio
async def test_resolve_volume_sizing_below_min_raises(docker_service):
    # Arrange: df_avail=30GB, no volumes, share=0.5 -> pool 10GB, slice 5GB,
    # volume 3GB < min_volume_gb=10.
    payload = _make_sizing_payload(disk_share=0.5, min_volume_gb=10, storage_limit_gb=1)
    ssh_client = _make_sizing_ssh_client(df_avail_bytes=30 * _SIZING_GB)

    # Act / Assert
    with pytest.raises(VolumeMinSizeError):
        await docker_service.resolve_volume_sizing(ssh_client, payload, "tag", {})


@pytest.mark.asyncio
async def test_resolve_volume_sizing_failed_locked_measure_falls_back_not_on_the_probe(docker_service):
    payload = _make_sizing_payload(disk_share=0.5, volume_limit_gb=40, storage_limit_gb=20)
    ssh_client = _make_sizing_ssh_client(df_avail_bytes=900 * _SIZING_GB)

    result = await docker_service.resolve_volume_sizing(
        ssh_client, payload, "tag", {}, locked_df_error=RuntimeError("measure failed")
    )

    assert (result.path, result.volume_limit_gb, result.storage_limit_gb) == ("fresh_fallback", 40, 20)


@pytest.mark.asyncio
async def test_resolve_volume_sizing_measurement_failure_falls_back(docker_service):
    # Arrange
    payload = _make_sizing_payload(disk_share=0.5, volume_limit_gb=40, storage_limit_gb=20)
    ssh_client = _make_sizing_ssh_client(df_avail_bytes=0, df_error=True)

    # Act
    with patch("services.docker_service.logger") as mock_logger:
        result = await docker_service.resolve_volume_sizing(ssh_client, payload, "tag", {})

    # Assert
    assert result.path == "fresh_fallback"
    assert result.volume_limit_gb == 40
    assert result.storage_limit_gb == 20
    warning_keys = [call.args[0].message for call in mock_logger.warning.call_args_list]
    assert "vloopback_fresh_sizing_fallback" in warning_keys


def test_parse_volume_size_to_bytes_handles_bytes_and_size_strings():
    # Arrange / Act / Assert
    assert _parse_volume_size_to_bytes("20401094656") == 20401094656
    assert _parse_volume_size_to_bytes("19g") == 19 * 1024 ** 3
    assert _parse_volume_size_to_bytes("1t") == 1024 ** 4
    assert _parse_volume_size_to_bytes("<no value>") is None
    assert _parse_volume_size_to_bytes("") is None
    assert _parse_volume_size_to_bytes(None) is None


@pytest.mark.asyncio
async def test_resolve_volume_sizing_low_free_space_clamps_to_floor(docker_service):
    # Arrange: df_avail=5GB is below both overhead (20GB) and headroom (10GB);
    # pool and df_guard candidates must clamp to 0, not go negative.
    payload = _make_sizing_payload(disk_share=1.0, storage_limit_gb=1)
    ssh_client = _make_sizing_ssh_client(df_avail_bytes=5 * _SIZING_GB)

    # Act
    result = await docker_service.resolve_volume_sizing(ssh_client, payload, "tag", {})

    # Assert
    assert result.path == "fresh"
    assert result.volume_limit_gb == 1
    assert result.storage_limit_gb == 1


@pytest.mark.asyncio
async def test_resolve_volume_sizing_low_free_space_below_min_raises(docker_service):
    # Arrange: same nearly-full disk, but a min floor is set -> reject.
    payload = _make_sizing_payload(disk_share=1.0, min_volume_gb=10, storage_limit_gb=1)
    ssh_client = _make_sizing_ssh_client(df_avail_bytes=5 * _SIZING_GB)

    # Act / Assert
    with pytest.raises(VolumeMinSizeError):
        await docker_service.resolve_volume_sizing(ssh_client, payload, "tag", {})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("local_volume", "model_files", "beside_model_gb", "limit_gb", "mounted", "files_go"),
    [
        (None, 0, None, 295, 0, False),
        (None, 1, 200, 200, 1, False),  # the container disk gives way to the cache its mounts keep on the node
        (None, 1, 200, 295, 0, True),  # the files went before the start, so their disk is the pod's again
        (None, 1, 295, 295, 1, False),  # all of it fits beside the files, so nothing has to be given back
        (None, 1, None, 295, 0, False),  # too little beside it: the pod downloads the model
        ("volume_x", 1, 250, 250, 1, False),
        ("volume_x", 1, 250, 250, 0, True),
        ("volume_x", 1, 200, 250, 0, False),  # an edit keeps the pod's limit: a smaller one would stay for good
    ],
)
async def test_create_container_fresh_sizing_uses_effective_values(
    docker_service, monkeypatch, local_volume, model_files, beside_model_gb, limit_gb, mounted, files_go
):
    """disk_share set: effective fresh values (not payload echoes) must flow into
    create_local_volume, the docker run --storage-opt flag, and ContainerCreated."""
    # Arrange: df_avail=900GB, existing vloopback=300GB, share=0.5 -> pool 1180GB,
    # the volume takes 590GB (request cap 700GB does not bind; DAH-6187) -> volume 590, storage 295.
    def ssh_run(command, **kwargs):
        if "docker info" in command and "flock" not in command:
            return _make_ssh_command_result(stdout="/var/lib/docker\n")
        if "df -P -B1 /hostfs" in command:  # also the measure under the flatten lock
            return _make_ssh_command_result(
                stdout=(
                    "Filesystem           1-blocks       Used Available Capacity Mounted on\n"
                    f"/dev/vda1            1000 500 {900 * _SIZING_GB}  80% /hostfs\n"
                )
            )
        if "volume ls" in command:
            return _make_ssh_command_result(stdout="volume_other vloopback\n")
        if "volume inspect" in command:
            return _make_ssh_command_result(stdout=f"{300 * _SIZING_GB}|<no value>\n")
        return _make_ssh_command_result()

    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(side_effect=ssh_run)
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
        AsyncMock(return_value=([(22, 20001, 20001)], None)),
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
    monkeypatch.setattr(docker_service, "check_container_running", AsyncMock(return_value=True))
    monkeypatch.setattr(docker_service, "stream_log", AsyncMock())
    monkeypatch.setattr(docker_service, "finish_stream_logs", AsyncMock())
    monkeypatch.setattr(docker_service, "handle_stream_logs", AsyncMock())

    payload = ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        docker_image="daturaai/pytorch:test",
        user_public_keys=["ssh-ed25519 test-key"],
        gpu_uuids=["GPU-test"],
        cpu_count=1,
        memory_gb=1,
        volume_limit_gb=700,
        storage_limit_gb=250,
        local_volume=local_volume,
        disk_share=0.5,
        available_ports=[PayloadPortMapping(internal_port=20001, external_port=20001)],
        pod_mapping=[],
        active_container_names=[],
        active_volume_names=[],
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
    keypair = Mock(ss58_address="validator-hotkey")

    monkeypatch.setattr(
        docker_service,
        "find_cached_model",
        AsyncMock(return_value=(VolumeFileMount("dphn_cache_hf_x", "/lium/model/a", "blobs/a"),) * model_files),
    )
    monkeypatch.setattr(docker_service, "_disk_limit_beside_cached_model", AsyncMock(return_value=beside_model_gb))
    monkeypatch.setattr(docker_service, "_driver_of_reused_volume", AsyncMock(return_value="vloopback"))
    monkeypatch.setattr(docker_service, "_attached_s3fs_volume", AsyncMock(return_value=None))
    monkeypatch.setattr("services.docker_service._EditSwap.park", AsyncMock(return_value=None))
    client = docker_service.rental_docker_client_factory.client
    start = client.run_container

    async def run_container(spec):
        await start(spec)
        if files_go and spec.cached_model:
            raise Exception("cannot access path /var/lib/docker/volumes/dphn_cache_hf_x/_data/blobs/a: no such file")

    monkeypatch.setattr(client, "run_container", run_container)
    create = AsyncMock(wraps=docker_service._run_rental_docker_create_with_port_retry)
    monkeypatch.setattr(docker_service, "_run_rental_docker_create_with_port_retry", create)

    # Act
    result = await docker_service.create_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted",
    )

    # only a disk that gave way is given back (and checked again) when the files go
    assert bool(create.await_args.kwargs["without_model"]) is (not local_volume and beside_model_gb == 200)
    # Assert: fresh-computed volume limit reaches local volume creation; an edit keeps its volume and both limits
    volume_limit_gb = 700 if local_volume else 590
    if local_volume:
        docker_service.create_local_volume.assert_not_awaited()
    else:
        assert docker_service.create_local_volume.await_args.kwargs["limit"] == volume_limit_gb
    # Assert: fresh-computed storage limit reaches Docker SDK host config data
    run_spec = docker_service.rental_docker_client_factory.client.run_specs[-1]
    assert run_spec.storage_limit_gb == limit_gb
    assert len(run_spec.cached_model) == mounted
    assert result.cached_model_mounted is bool(mounted)
    # Assert: ContainerCreated carries effective values, not payload echoes
    assert result.volume_limit_gb == volume_limit_gb
    assert result.storage_limit_gb == limit_gb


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
async def test_image_has_encrypted_volume_label(docker_service):
    ssh_client = AsyncMock()

    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result(stdout="1\n"))
    assert await docker_service._image_has_encrypted_volume_label(ssh_client, "any/image:tag")

    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result(stdout="\n"))
    assert not await docker_service._image_has_encrypted_volume_label(ssh_client, "any/image:tag")

    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result(stdout="0\n"))
    assert not await docker_service._image_has_encrypted_volume_label(ssh_client, "any/image:tag")

    ssh_client.run = AsyncMock(
        return_value=_make_ssh_command_result(exit_status=1, stdout="1\n", stderr="inspect failed")
    )
    with pytest.raises(RuntimeError, match="docker image inspect failed"):
        await docker_service._image_has_encrypted_volume_label(ssh_client, "any/image:tag")


@pytest.mark.asyncio
async def test_an_image_with_no_config_refuses_the_create_and_never_reads_as_unlabelled(docker_service):
    # DAH-7272: a half-finished pull left an image record with a null Config; "label absent" would mean unencrypted
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result(stdout=f"{IMAGE_CONFIG_MISSING}\n"))
    with pytest.raises(RuntimeError, match="no image config"):
        await docker_service._image_has_encrypted_volume_label(ssh_client, "any/image:tag")


@pytest.mark.asyncio
async def test_a_probe_that_saw_no_image_config_is_read_again_once(docker_service):
    # the probe may run before the pull ends: the live read decides
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result(stdout="1\n"))
    probe = SimpleNamespace(image_label_value=IMAGE_CONFIG_MISSING)
    assert await docker_service._image_has_encrypted_volume_label(ssh_client, "any/image:tag", host_probe=probe)
    ssh_client.run.assert_awaited_once()

    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result(stdout=f"{IMAGE_CONFIG_MISSING}\n"))
    with pytest.raises(RuntimeError, match="no image config"):
        await docker_service._image_has_encrypted_volume_label(ssh_client, "any/image:tag", host_probe=probe)


def _bootstrap_restore_spec() -> BootstrapRestoreSpec:
    return BootstrapRestoreSpec(
        restore_log_id=str(uuid4()),
        backup_engine="restic",
        repository_pod_id=str(uuid4()),
        repository_password="repo-password",
        backup_volume_info=ExternalVolumeInfo(
            name="backup-bucket",
            plugin="s3",
            iam_user_access_key="ak",
            iam_user_secret_key="sk",
        ),
        snapshot_id="a" * 64,
        auth_token="token",
        restore_path="",
    )


def _create_payload(pod_id: str, *, encrypted: bool) -> ContainerCreateRequest:
    return ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=pod_id,
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        docker_image="daturaai/dlph:test",
        user_public_keys=["ssh-ed25519 test-key"],
        gpu_uuids=["GPU-test"],
        cpu_count=1,
        memory_gb=1,
        volume_limit_gb=2,
        storage_limit_gb=1,
        is_sysbox=encrypted,
        enable_volume_encryption=encrypted,
        bootstrap_restore=_bootstrap_restore_spec(),
        available_ports=[PayloadPortMapping(internal_port=20020, external_port=20020)],
        pod_mapping=[],
        active_container_names=[],
        active_volume_names=[],
    )


def _lift_encrypted_bootstrap_restore_hold(monkeypatch) -> None:
    # The tests below pin the create-time path the hold keeps back, so the follow-up that lifts
    # it (workload held stopped for the whole restore) inherits them unchanged.
    monkeypatch.setattr(docker_service_module, "_ENCRYPTED_BOOTSTRAP_RESTORE_ON_HOLD", False)


@pytest.mark.asyncio
async def test_create_container_refuses_an_encrypted_restore_while_the_hold_is_on(
    docker_service,
    monkeypatch,
):
    # DAH-3274 (review, 14 Sep): the image's entrypoint runs while a create-time restore writes
    # under /root through the pod's mount; until the workload can be held stopped, the create
    # refuses before the probes, the volume and the pod. A plain volume is not affected.
    monkeypatch.setattr(
        docker_service_module.settings, "VOLUME_MASTER_SECRET", "test-master-secret-32-chars-long!!"
    )
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "_image_has_encrypted_volume_label", AsyncMock(return_value=True))
    assert docker_service_module._ENCRYPTED_BOOTSTRAP_RESTORE_ON_HOLD is True
    probe = AsyncMock(return_value=True)
    monkeypatch.setattr(docker_service_module, "supports_bootstrap_restore", probe)
    docker_run = AsyncMock()
    monkeypatch.setattr(docker_service, "_run_rental_docker_create_with_port_retry", docker_run)
    restore_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "_run_bootstrap_restore", restore_spy)
    volume_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "create_local_volume", volume_spy)

    payload = _create_payload(str(uuid4()), encrypted=True)
    result = await docker_service.create_container(
        payload=payload,
        executor_info=_executor_info_for(payload, tdx_quote=None),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest), result
    assert result.failure_step == "bootstrap_restore_hold"
    assert "lium bk restore" in result.detail
    probe.assert_not_awaited()
    volume_spy.assert_not_awaited()
    docker_run.assert_not_awaited()
    restore_spy.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("encrypted", [True, False], ids=["encrypted", "plain"])
async def test_create_container_bootstrap_restore_order_follows_the_volume_kind(
    docker_service,
    monkeypatch,
    encrypted,
):
    # DAH-3274: a plain volume is restored before `docker run` (data present at entrypoint);
    # an encrypted one only after its gocryptfs mount exists inside the running pod, through
    # that pod — so the executor is never handed the passphrase.
    _lift_encrypted_bootstrap_restore_hold(monkeypatch)
    monkeypatch.setattr(
        docker_service_module.settings,
        "VOLUME_MASTER_SECRET",
        "test-master-secret-32-chars-long!!",
    )
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "_image_has_encrypted_volume_label", AsyncMock(return_value=True))
    order: list[str] = []

    async def _setup(**kwargs):
        order.append("mount")

    async def _restore(**kwargs):
        order.append("restore")
        return None

    async def _docker_run(*args, **kwargs):
        order.append("docker_run")

    async def _probe(*args, **kwargs):
        order.append("probe")
        return True

    monkeypatch.setattr(
        docker_service_module, "supports_bootstrap_restore", AsyncMock(side_effect=_probe)
    )
    monkeypatch.setattr(docker_service, "setup_encrypted_local_volume", _setup)
    restore_spy = AsyncMock(side_effect=_restore)
    monkeypatch.setattr(docker_service, "_run_bootstrap_restore", restore_spy)
    monkeypatch.setattr(
        docker_service, "_run_rental_docker_create_with_port_retry", AsyncMock(side_effect=_docker_run)
    )
    async def _keys(*args, **kwargs):
        order.append("keys")

    keys_spy = AsyncMock(side_effect=_keys)
    monkeypatch.setattr(docker_service, "add_ssh_public_keys_with_rental_docker", keys_spy)

    pod_id = str(uuid4())
    payload = _create_payload(pod_id, encrypted=encrypted)
    result = await docker_service.create_container(
        payload=payload,
        executor_info=_executor_info_for(payload, tdx_quote=None),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, ContainerCreated), getattr(result, "detail", result)
    restore_spy.assert_awaited_once()
    kwargs = restore_spy.await_args.kwargs
    if encrypted:
        # the customer's keys land in /root/.ssh only after the restore has written /root
        # the executor is asked for `workspace.bootstrap` before the pod exists
        assert order == ["probe", "docker_run", "mount", "restore", "keys"]
        assert kwargs["encrypted"] is True
        assert kwargs["container_name"] == docker_service.get_container_name(payload)
    else:
        assert order == ["restore", "docker_run", "keys"]
        assert kwargs["encrypted"] is False
        assert "container_name" not in kwargs


@pytest.mark.asyncio
async def test_create_container_ends_the_log_stream_when_attestation_fails(docker_service, monkeypatch):
    # Arrange: the attestation fails before the stream task ever ran
    _patch_create_container_happy_path(docker_service, monkeypatch)
    for streamed in ("stream_log", "handle_stream_logs", "finish_stream_logs"):
        monkeypatch.delattr(docker_service, streamed)
    docker_service.redis_service.publish = AsyncMock()
    monkeypatch.setattr(
        docker_service, "generate_portMappings", AsyncMock(return_value=([(22, 20020, 40022)], None))
    )
    monkeypatch.setattr(
        docker_service, "_prepare_known_hosts_policy", AsyncMock(side_effect=AttestationError("bad quote"))
    )
    payload = _create_payload(str(uuid4()), encrypted=False).model_copy(update={"bootstrap_restore": None})

    # Act
    result = await asyncio.wait_for(
        docker_service.create_container(
            payload=payload,
            executor_info=_executor_info_for(payload, tdx_quote=None),
            keypair=Mock(ss58_address="validator-hotkey"),
            private_key="encrypted",
        ),
        timeout=2,
    )

    # Assert
    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "attestation"
    assert docker_service.log_task.done()
    published_logs = docker_service.redis_service.publish.await_args.args[1]["logs"]
    assert [log["log_text"] for log in published_logs] == ["Port mappings ready: 22->40022"]


@pytest.mark.asyncio
async def test_create_container_encrypted_keys_ride_in_the_volume_setup_exec(docker_service, monkeypatch):
    # without a restore between mount and keys, the keys go in with the mount: no second exec
    monkeypatch.setattr(
        docker_service_module.settings, "VOLUME_MASTER_SECRET", "test-master-secret-32-chars-long!!"
    )
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "_image_has_encrypted_volume_label", AsyncMock(return_value=True))
    monkeypatch.setattr(docker_service, "_run_rental_docker_create_with_port_retry", AsyncMock(return_value="cid"))
    setup_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "setup_encrypted_local_volume", setup_spy)
    keys_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "add_ssh_public_keys_with_rental_docker", keys_spy)
    payload = _create_payload(str(uuid4()), encrypted=True).model_copy(update={"bootstrap_restore": None})

    result = await docker_service.create_container(
        payload=payload,
        executor_info=_executor_info_for(payload, tdx_quote=None),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, ContainerCreated), getattr(result, "detail", result)
    assert setup_spy.await_args.kwargs["authorized_keys"] == ["ssh-ed25519 test-key"]
    keys_spy.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_container_records_its_start_once_the_volume_is_mounted(docker_service, monkeypatch):
    # the image's entrypoint files written before the first mount are the only ones a later edit may drop
    monkeypatch.setattr(
        docker_service_module.settings, "VOLUME_MASTER_SECRET", "test-master-secret-32-chars-long!!"
    )
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "_image_has_encrypted_volume_label", AsyncMock(return_value=True))
    monkeypatch.setattr(docker_service, "_run_rental_docker_create_with_port_retry", AsyncMock(return_value="cid"))
    order = []
    monkeypatch.setattr(docker_service, "setup_encrypted_local_volume", AsyncMock(side_effect=lambda **_: order.append("mount")))
    monkeypatch.setattr(
        docker_service_module, "_record_validator_start", AsyncMock(side_effect=lambda _ssh, name: order.append(name))
    )
    payload = _create_payload(str(uuid4()), encrypted=True).model_copy(update={"bootstrap_restore": None})

    result = await docker_service.create_container(
        payload=payload,
        executor_info=_executor_info_for(payload, tdx_quote=None),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, ContainerCreated), getattr(result, "detail", result)
    assert order == ["mount", DockerService.get_container_name(payload)]


@pytest.mark.parametrize("local_volume, allow_init", [(None, True), ("volume_reused", False)])
@pytest.mark.asyncio
async def test_create_container_initialises_only_a_volume_it_created(
    docker_service, monkeypatch, local_volume, allow_init
):
    # a reboot re-runs create with the pod's volume: a missing gocryptfs.conf there must fail, not start empty
    monkeypatch.setattr(
        docker_service_module.settings, "VOLUME_MASTER_SECRET", "test-master-secret-32-chars-long!!"
    )
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "_image_has_encrypted_volume_label", AsyncMock(return_value=True))
    monkeypatch.setattr(docker_service, "_run_rental_docker_create_with_port_retry", AsyncMock(return_value="cid"))
    setup_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "setup_encrypted_local_volume", setup_spy)
    payload = _create_payload(str(uuid4()), encrypted=True).model_copy(
        update={"bootstrap_restore": None, "local_volume": local_volume}
    )

    result = await docker_service.create_container(
        payload=payload,
        executor_info=_executor_info_for(payload, tdx_quote=None),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, ContainerCreated), getattr(result, "detail", result)
    assert setup_spy.await_args.kwargs["allow_init"] is allow_init
    # an existing volume keeps its caches as they are: only creation may add the plain cache
    assert setup_spy.await_args.kwargs["setup_model_cache"] is allow_init


@pytest.mark.asyncio
async def test_create_container_encrypted_restore_stops_before_docker_run_on_an_old_executor(
    docker_service,
    monkeypatch,
):
    # DAH-3274 (review): an executor image without `workspace.bootstrap` would ignore the key and
    # refuse the non-empty target after the pod is up; the create fails before `docker run` instead.
    _lift_encrypted_bootstrap_restore_hold(monkeypatch)
    monkeypatch.setattr(
        docker_service_module.settings, "VOLUME_MASTER_SECRET", "test-master-secret-32-chars-long!!"
    )
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "_image_has_encrypted_volume_label", AsyncMock(return_value=True))
    monkeypatch.setattr(
        docker_service_module, "supports_bootstrap_restore", AsyncMock(return_value=False)
    )
    docker_run = AsyncMock()
    monkeypatch.setattr(docker_service, "_run_rental_docker_create_with_port_retry", docker_run)
    restore_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "_run_bootstrap_restore", restore_spy)
    volume_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "create_local_volume", volume_spy)

    payload = _create_payload(str(uuid4()), encrypted=True)
    result = await docker_service.create_container(
        payload=payload,
        executor_info=_executor_info_for(payload, tdx_quote=None),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest), result
    assert result.failure_step == "bootstrap_restore_probe"
    assert "workspace.bootstrap" in result.detail
    # nothing to orphan: the probe runs before the volume, the pod and the restore
    volume_spy.assert_not_awaited()
    docker_run.assert_not_awaited()
    restore_spy.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_container_encrypted_restore_stops_before_docker_run_without_the_engine(
    docker_service,
    monkeypatch,
):
    # DAH-3274 (review): new models but no restic binary used to fail inside _run_bootstrap_restore,
    # with the pod already built; the engine check now runs next to the models probe.
    _lift_encrypted_bootstrap_restore_hold(monkeypatch)
    monkeypatch.setattr(
        docker_service_module.settings, "VOLUME_MASTER_SECRET", "test-master-secret-32-chars-long!!"
    )
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(
        docker_service, "_image_has_encrypted_volume_label", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(
        docker_service_module, "supports_bootstrap_restore", AsyncMock(return_value=True)
    )
    engine_probe = AsyncMock(return_value=False)
    monkeypatch.setattr(docker_service_module, "supports_storage_operation", engine_probe)
    docker_run = AsyncMock()
    monkeypatch.setattr(docker_service, "_run_rental_docker_create_with_port_retry", docker_run)
    restore_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "_run_bootstrap_restore", restore_spy)
    volume_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "create_local_volume", volume_spy)

    payload = _create_payload(str(uuid4()), encrypted=True)
    result = await docker_service.create_container(
        payload=payload,
        executor_info=_executor_info_for(payload, tdx_quote=None),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest), result
    assert result.failure_step == "bootstrap_restore_probe"
    assert payload.bootstrap_restore.backup_engine in result.detail
    engine_probe.assert_awaited_once()
    volume_spy.assert_not_awaited()
    docker_run.assert_not_awaited()
    restore_spy.assert_not_awaited()


@pytest.mark.parametrize("is_sysbox", [True, False])
@pytest.mark.parametrize("storage_limit_gb", [40, None])
@pytest.mark.parametrize(
    ("inspected", "failure_step"),
    [
        ("vloopback:v2", None),
        # the backend's REBOOT_FAILED retry reads the step: a gone disk is not retried every hour
        (docker_service_module.WorkspaceVolumeMissingError("volume_existing gone"), "workspace_volume_missing"),
        (RuntimeError("volume_existing could not be inspected"), "docker_data_volume_driver"),
    ],
)
@pytest.mark.asyncio
async def test_a_restart_inspects_its_kept_volume_before_binding_it(
    docker_service,
    monkeypatch,
    is_sysbox,
    storage_limit_gb,
    inspected,
    failure_step,
):
    # restart/edit reuses the workspace volume: a missing one would be bound as a new empty one by docker run
    _patch_create_container_happy_path(docker_service, monkeypatch)
    driver_of = AsyncMock(**({"return_value": inspected} if failure_step is None else {"side_effect": inspected}))
    monkeypatch.setattr(docker_service, "_driver_of_reused_volume", driver_of)
    payload = ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        docker_image="daturaai/dind:test",
        user_public_keys=["ssh-ed25519 test-key"],
        gpu_uuids=["GPU-test"],
        cpu_count=1,
        memory_gb=1,
        volume_limit_gb=80,
        storage_limit_gb=storage_limit_gb,
        is_sysbox=is_sysbox,
        local_volume="volume_existing",
        available_ports=[PayloadPortMapping(internal_port=20020, external_port=20020)],
        pod_mapping=[],
        active_container_names=[],
        active_volume_names=[],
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
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert driver_of.await_args.args[1] == "volume_existing"
    if failure_step is not None:
        assert isinstance(result, FailedContainerRequest), result
        assert result.failure_step == failure_step
        return
    run_spec = docker_service.rental_docker_client_factory.client.run_specs[-1]
    if is_sysbox and storage_limit_gb:
        [dind] = run_spec.driver_volumes
        assert (dind.target, dind.driver, dind.driver_opts["size"]) == ("/var/lib/docker", "vloopback:v2", "20g")
        assert run_spec.storage_limit_gb == 20
    else:
        assert not run_spec.driver_volumes


@pytest.mark.asyncio
async def test_create_container_encrypted_local_volume_docker_run_flags(
    docker_service,
    monkeypatch,
):
    monkeypatch.setattr(
        docker_service_module.settings,
        "VOLUME_MASTER_SECRET",
        "test-master-secret-32-chars-long!!",
    )
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "_image_has_encrypted_volume_label", AsyncMock(return_value=True))
    setup_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "setup_encrypted_local_volume", setup_spy)

    pod_id = str(uuid4())
    payload = ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=pod_id,
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        docker_image="daturaai/dlph:test",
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
    keypair = Mock(ss58_address="validator-hotkey")

    result = await docker_service.create_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted",
    )

    run_spec = docker_service.rental_docker_client_factory.client.run_specs[-1]
    volume_name = f"volume_{pod_id}"
    assert run_spec.runtime == "sysbox-runc"
    assert any(device.path_on_host == "/dev/fuse" for device in run_spec.devices)
    assert any(volume.source == volume_name and volume.target == _LIUM_CIPHER_MOUNT for volume in run_spec.volumes)
    assert not any(volume.source == volume_name and volume.target == "/root" for volume in run_spec.volumes)
    setup_spy.assert_awaited_once()
    encrypted_volume_step = next(
        p for p in result.profilers if p.name == ProfilerStepName.ENCRYPTED_VOLUME_SETUP
    )
    assert encrypted_volume_step.skipped is False
    assert result.volume_encryption_status == VolumeEncryptionStatus.ENABLED


@pytest.mark.parametrize("on_volume", [True, False])
def test_a_start_command_on_the_encrypted_volume_waits_for_the_mount(tmp_path, on_volume):
    volume, mounts = tmp_path / "root", tmp_path / "mounts"
    volume.mkdir()
    mounts.write_text("")
    script = volume / "launch.sh"
    if not on_volume:  # the image ships it: the mount would hide it, so it starts at once
        script.write_text("echo started")
    argv = ["sh", str(script)]
    wait = docker_service_module._start_after_mount(str(volume), " ".join(argv), str(mounts))
    started = subprocess.Popen([*wait, *argv], stdout=subprocess.PIPE, text=True)
    if on_volume:
        with pytest.raises(subprocess.TimeoutExpired):
            started.wait(timeout=0.5)
        script.write_text("echo started")
        mounts.write_text(f"{_LIUM_CIPHER_MOUNT} {volume} fuse.gocryptfs rw 0 0\n")
    assert started.communicate(timeout=10)[0] == "started\n"


def test_a_start_command_waits_90_seconds_for_a_mount_that_never_comes(tmp_path):
    slept = tmp_path / "slept"
    sleep = tmp_path / "sleep"  # takes whole seconds only, as in some images
    sleep.write_text(f'#!/bin/sh\ncase "$1" in *[!0-9]*) exit 1 ;; esac\necho "$1" >> {slept}\n')
    sleep.chmod(0o755)
    wait = docker_service_module._start_after_mount("/no-volume", "sh /no-volume/launch.sh", "/dev/null")

    started = subprocess.run(
        [*wait, "echo", "started"],
        env={"PATH": f"{tmp_path}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert started.stdout == "started\n"
    assert sum(map(int, slept.read_text().split())) == 90


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("startup_commands", "entrypoint", "environment", "wrapped", "inspect_error", "runs_shell"),
    [
        ("bash /root/app/launch.sh", None, {}, ("/entry.sh",), None, True),
        ("/root/app/launch.sh", "bash", {}, ("bash",), None, True),
        # CustomOptions.sanitize keeps the first word of a custom entrypoint
        ("/root/app/launch.sh", "bash -e", {}, ("bash",), None, True),
        ("bash /root/app/launch.sh", None, {}, ("/entry.sh",), None, False),
        ("bash /root/app/launch.sh", None, {"discovery.type": "single-node"}, None, None, True),
        ("bash /opt/launch.sh", None, {}, None, None, True),
        ("bash /root/app/launch.sh", None, {}, None, RentalDockerOperationError("Docker SDK inspect image failed"), True),
    ],
)
async def test_create_container_holds_only_a_start_command_on_the_encrypted_volume(
    docker_service, monkeypatch, startup_commands, entrypoint, environment, wrapped, inspect_error, runs_shell
):
    monkeypatch.setattr(docker_service_module.settings, "VOLUME_MASTER_SECRET", "test-master-secret-32-chars-long!!")
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "_image_has_encrypted_volume_label", AsyncMock(return_value=True))
    monkeypatch.setattr(docker_service, "setup_encrypted_local_volume", AsyncMock())
    client = docker_service.rental_docker_client_factory.client
    client.image_default_command = AsyncMock(return_value=(("/entry.sh",), ("bash",)), side_effect=inspect_error)
    client.image_runs_shell = AsyncMock(return_value=runs_shell)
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
        is_sysbox=True,
        enable_volume_encryption=True,
        custom_options=CustomOptions(
            startup_commands=startup_commands, entrypoint=entrypoint, environment=environment
        ),
        available_ports=[PayloadPortMapping(internal_port=20020, external_port=20020)],
        pod_mapping=[],
        active_container_names=[],
        active_volume_names=[],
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
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    if inspect_error:  # its own step: under the step before it, the node was blamed for its GPU settings
        assert result.failure_step == "encrypted_volume_image_inspect"
        return
    run_spec = client.run_specs[-1]
    command = tuple(startup_commands.split())
    if environment:  # `sh` would drop the variable: neither the keep-alive wrapper nor the wait
        assert (run_spec.entrypoint, run_spec.command) == (entrypoint, command)
    elif not runs_shell:  # the wait without the keep-alive wrapper
        assert run_spec.entrypoint[:2] == ("sh", "-c")
        assert "-ge 90" in run_spec.entrypoint[2]
        assert (run_spec.entrypoint[3:], run_spec.command) == (("sh", *wrapped), command)
    else:
        assert run_spec.entrypoint == START_COMMAND_WRAPPER_ENTRYPOINT
        if wrapped is None:
            assert run_spec.command == ("/entry.sh", *command)
        else:
            # inside the wrapper, which clears the last run's exit code before the wait
            assert run_spec.command[:2] == ("sh", "-c")
            assert "-ge" not in run_spec.command[2]  # no limit: the wrapper runs the command only once
            assert run_spec.command[3:] == ("sh", *wrapped, *command)


@pytest.mark.asyncio
async def test_create_container_uses_plain_volume_when_encrypted_label_missing(
    docker_service,
    monkeypatch,
):
    monkeypatch.setattr(
        docker_service_module.settings,
        "VOLUME_MASTER_SECRET",
        "test-master-secret-32-chars-long!!",
    )
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "_image_has_encrypted_volume_label", AsyncMock(return_value=False))
    setup_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "setup_encrypted_local_volume", setup_spy)

    pod_id = str(uuid4())
    payload = ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=pod_id,
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        docker_image="daturaai/pytorch:stale-cache",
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
    keypair = Mock(ss58_address="validator-hotkey")

    result = await docker_service.create_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted",
    )

    run_spec = docker_service.rental_docker_client_factory.client.run_specs[-1]
    volume_name = f"volume_{pod_id}"
    assert any(volume.source == volume_name and volume.target == "/root" for volume in run_spec.volumes)
    assert not any(volume.source == volume_name and volume.target == _LIUM_CIPHER_MOUNT for volume in run_spec.volumes)
    assert not any(device.path_on_host == "/dev/fuse" for device in run_spec.devices)
    setup_spy.assert_not_awaited()
    assert not any(p.name == ProfilerStepName.ENCRYPTED_VOLUME_SETUP for p in result.profilers)
    assert result.volume_encryption_status == VolumeEncryptionStatus.UNSUPPORTED_IMAGE


@pytest.mark.parametrize(
    "is_sysbox, label, step",
    [
        (True, False, "encrypted_volume_image_unsupported"),
        (False, True, "encrypted_volume_node_unsupported"),
    ],
)
@pytest.mark.asyncio
async def test_a_recreate_that_cannot_open_its_encrypted_volume_is_refused_never_mounted_plain(
    docker_service, monkeypatch, is_sysbox, label, step
):
    monkeypatch.setattr(docker_service_module.settings, "VOLUME_MASTER_SECRET", "test-master-secret-32-chars-long!!")
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "_image_has_encrypted_volume_label", AsyncMock(return_value=label))
    monkeypatch.setattr(docker_service, "_volume_holds_gocryptfs", AsyncMock(return_value=True))
    payload = _create_payload(str(uuid4()), encrypted=True).model_copy(
        update={"bootstrap_restore": None, "local_volume": "volume_reused", "is_sysbox": is_sysbox}
    )

    result = await docker_service.create_container(
        payload=payload,
        executor_info=_executor_info_for(payload, tdx_quote=None),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == step
    assert docker_service.rental_docker_client_factory.client.run_specs == []


@pytest.mark.asyncio
async def test_a_recreate_of_a_plain_kept_volume_still_falls_back_to_plain_on_an_unlabelled_image(
    docker_service, monkeypatch
):
    monkeypatch.setattr(docker_service_module.settings, "VOLUME_MASTER_SECRET", "test-master-secret-32-chars-long!!")
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "_image_has_encrypted_volume_label", AsyncMock(return_value=False))
    monkeypatch.setattr(docker_service, "_volume_holds_gocryptfs", AsyncMock(return_value=False))
    monkeypatch.setattr(docker_service, "_run_rental_docker_create_with_port_retry", AsyncMock(return_value="cid"))
    payload = _create_payload(str(uuid4()), encrypted=True).model_copy(
        update={"bootstrap_restore": None, "local_volume": "volume_reused"}
    )

    result = await docker_service.create_container(
        payload=payload,
        executor_info=_executor_info_for(payload, tdx_quote=None),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, ContainerCreated), getattr(result, "detail", result)
    assert result.volume_encryption_status == VolumeEncryptionStatus.UNSUPPORTED_IMAGE


@pytest.mark.asyncio
async def test_volume_holds_gocryptfs_reads_the_helper_exit_and_never_guesses_plain(docker_service):
    ssh_client = AsyncMock()

    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result(exit_status=0))
    assert await docker_service._volume_holds_gocryptfs(ssh_client, "volume_reused")

    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result(exit_status=1))
    assert not await docker_service._volume_holds_gocryptfs(ssh_client, "volume_reused")

    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result(exit_status=125, stderr="plugin timed out"))
    with pytest.raises(RuntimeError, match="could not read whether"):
        await docker_service._volume_holds_gocryptfs(ssh_client, "volume_reused")


@pytest.mark.asyncio
async def test_volume_holds_gocryptfs_reports_a_kept_volume_docker_no_longer_has_as_missing(docker_service):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(
        return_value=_make_ssh_command_result(
            exit_status=3, stderr="Error response from daemon: get volume_reused: no such volume"
        )
    )

    with pytest.raises(docker_service_module.WorkspaceVolumeMissingError):
        await docker_service._volume_holds_gocryptfs(ssh_client, "volume_reused")


@pytest.mark.asyncio
@pytest.mark.parametrize("encrypted", [True, False])
async def test_volume_holds_gocryptfs_repairs_a_stale_vloopback_mountpoint_and_reads_again(
    docker_service, monkeypatch, encrypted
):
    # a kept vloopback volume whose empty plugin mountpoint dir was left behind: the helper's mount
    # fails with "file exists" exactly as the pod's own launch would, so the same repair runs first
    stale = _make_ssh_command_result(
        exit_status=125,
        stderr="docker: Error response from daemon: VolumeDriver.Mount: cannot create mount point dir: file exists",
    )
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(side_effect=[stale, _make_ssh_command_result(exit_status=0 if encrypted else 1)])
    repair = AsyncMock(return_value=True)
    monkeypatch.setattr(docker_service, "repair_stale_vloopback_mountpoint", repair)

    assert await docker_service._volume_holds_gocryptfs(ssh_client, "volume_reused") is encrypted
    repair.assert_awaited_once()
    assert ssh_client.run.await_count == 2


@pytest.mark.asyncio
async def test_volume_holds_gocryptfs_still_refuses_when_the_stale_mountpoint_cannot_be_repaired(
    docker_service, monkeypatch
):
    stale = _make_ssh_command_result(
        exit_status=125,
        stderr="docker: Error response from daemon: VolumeDriver.Mount: cannot create mount point dir: file exists",
    )
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=stale)
    monkeypatch.setattr(docker_service, "repair_stale_vloopback_mountpoint", AsyncMock(return_value=False))

    with pytest.raises(RuntimeError, match="could not read whether"):
        await docker_service._volume_holds_gocryptfs(ssh_client, "volume_reused")
    assert ssh_client.run.await_count == 1


@pytest.mark.asyncio
async def test_a_recreate_whose_kept_encrypted_volume_is_gone_fails_as_workspace_volume_missing(
    docker_service, monkeypatch
):
    monkeypatch.setattr(docker_service_module.settings, "VOLUME_MASTER_SECRET", "test-master-secret-32-chars-long!!")
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "_image_has_encrypted_volume_label", AsyncMock(return_value=False))
    monkeypatch.setattr(
        docker_service,
        "_volume_holds_gocryptfs",
        AsyncMock(side_effect=docker_service_module.WorkspaceVolumeMissingError("volume_reused gone")),
    )
    payload = _create_payload(str(uuid4()), encrypted=True).model_copy(
        update={"bootstrap_restore": None, "local_volume": "volume_reused"}
    )

    result = await docker_service.create_container(
        payload=payload,
        executor_info=_executor_info_for(payload, tdx_quote=None),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "workspace_volume_missing"
    assert docker_service.rental_docker_client_factory.client.run_specs == []


@pytest.mark.asyncio
async def test_create_container_volume_encryption_opt_out_skips_image_inspect(
    docker_service,
    monkeypatch,
):
    _patch_create_container_happy_path(docker_service, monkeypatch)
    inspect_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "_image_has_encrypted_volume_label", inspect_spy)
    setup_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "setup_encrypted_local_volume", setup_spy)

    pod_id = str(uuid4())
    payload = ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=pod_id,
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        docker_image="daturaai/pytorch:encrypted",
        user_public_keys=["ssh-ed25519 test-key"],
        gpu_uuids=["GPU-test"],
        cpu_count=1,
        memory_gb=1,
        volume_limit_gb=2,
        storage_limit_gb=1,
        is_sysbox=True,
        enable_volume_encryption=False,
        available_ports=[PayloadPortMapping(internal_port=20020, external_port=20020)],
        pod_mapping=[],
        active_container_names=[],
        active_volume_names=[],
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
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    run_spec = docker_service.rental_docker_client_factory.client.run_specs[-1]
    volume_name = f"volume_{pod_id}"
    assert any(volume.source == volume_name and volume.target == "/root" for volume in run_spec.volumes)
    assert not any(volume.source == volume_name and volume.target == _LIUM_CIPHER_MOUNT for volume in run_spec.volumes)
    assert not any(device.path_on_host == "/dev/fuse" for device in run_spec.devices)
    inspect_spy.assert_not_awaited()
    setup_spy.assert_not_awaited()
    assert not any(p.name == ProfilerStepName.ENCRYPTED_VOLUME_SETUP for p in result.profilers)
    assert result.volume_encryption_status == VolumeEncryptionStatus.DISABLED


@pytest.mark.asyncio
async def test_create_container_fails_when_encrypted_label_inspect_raises(
    docker_service,
    monkeypatch,
):
    monkeypatch.setattr(
        docker_service_module.settings,
        "VOLUME_MASTER_SECRET",
        "test-master-secret-32-chars-long!!",
    )
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(
        docker_service,
        "_image_has_encrypted_volume_label",
        AsyncMock(side_effect=RuntimeError("docker image inspect failed")),
    )
    setup_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "setup_encrypted_local_volume", setup_spy)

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
        is_sysbox=True,
        enable_volume_encryption=True,
        available_ports=[PayloadPortMapping(internal_port=20020, external_port=20020)],
        pod_mapping=[],
        active_container_names=[],
        active_volume_names=[],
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
    keypair = Mock(ss58_address="validator-hotkey")

    result = await docker_service.create_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.error_type == FailedContainerErrorTypes.ContainerCreationFailed
    assert result.failure_step == "encrypted_volume_image_inspect"
    assert result.volume_encryption_status == VolumeEncryptionStatus.FAILED
    setup_spy.assert_not_awaited()
    assert docker_service.rental_docker_client_factory.client.run_specs == []


@pytest.mark.asyncio
async def test_create_container_encrypted_setup_runs_before_ssh_bootstrap(
    docker_service,
    monkeypatch,
):
    monkeypatch.setattr(
        docker_service_module.settings,
        "VOLUME_MASTER_SECRET",
        "test-master-secret-32-chars-long!!",
    )
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "_image_has_encrypted_volume_label", AsyncMock(return_value=True))
    call_order: list[str] = []

    async def track_setup(**kwargs):
        call_order.append("setup")

    async def track_ssh(**kwargs):
        call_order.append("ssh")
        return True

    monkeypatch.setattr(docker_service, "setup_encrypted_local_volume", track_setup)
    monkeypatch.setattr(
        docker_service,
        "install_open_ssh_server_and_start_ssh_service_with_rental_docker",
        track_ssh,
    )

    payload = ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        docker_image="custom/with-label:1",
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
    keypair = Mock(ss58_address="validator-hotkey")

    await docker_service.create_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted",
    )

    assert call_order == ["setup", "ssh"]


@pytest.mark.asyncio
async def test_create_container_encrypted_setup_failure_cleans_up(
    docker_service,
    monkeypatch,
):
    monkeypatch.setattr(
        docker_service_module.settings,
        "VOLUME_MASTER_SECRET",
        "test-master-secret-32-chars-long!!",
    )
    ssh_client = _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "_image_has_encrypted_volume_label", AsyncMock(return_value=True))
    setup_spy = AsyncMock(side_effect=RuntimeError("mount failed"))
    monkeypatch.setattr(
        docker_service,
        "setup_encrypted_local_volume",
        setup_spy,
    )
    cleanup_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "cleanup_failed_container_creation", cleanup_spy)

    pod_id = str(uuid4())
    payload = ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=pod_id,
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        docker_image="custom/with-label:1",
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
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    setup_spy.assert_awaited_once()
    cleanup_spy.assert_awaited_once()
    cleanup_kwargs = cleanup_spy.await_args.kwargs
    assert cleanup_kwargs["ssh_client"] is ssh_client
    assert cleanup_kwargs["container_name"] == f"pod_{pod_id}"
    assert cleanup_kwargs["volume_name"] == f"volume_{pod_id}"
    assert cleanup_kwargs["remove_volume"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(("local_volume", "removed"), [(None, True), ("volume_kept", False)], ids=["fresh", "edit"])
async def test_create_container_a_clock_reset_refusal_runs_the_failed_create_cleanup(
    docker_service, monkeypatch, local_volume, removed
):
    # DAH-4663 (review): refused after the volume was made; the cleanup removes a fresh create's volume only
    ssh_client = _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(
        docker_service,
        "_reset_leftover_clock_locks_before_create",
        AsyncMock(side_effect=RuntimeError("GPU clocks a previous rental locked could not be reset: GPU-test")),
    )
    cleanup_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "cleanup_failed_container_creation", cleanup_spy)
    docker_run = AsyncMock()
    monkeypatch.setattr(docker_service, "_run_rental_docker_create_with_port_retry", docker_run)
    pod_id = str(uuid4())
    payload = ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=pod_id,
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        docker_image="custom/with-label:1",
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
        local_volume=local_volume,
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
        payload=payload,
        executor_info=executor_info,
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    cleanup_spy.assert_awaited_once()
    assert cleanup_spy.await_args.kwargs["ssh_client"] is ssh_client
    assert cleanup_spy.await_args.kwargs["remove_volume"] is removed
    docker_run.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_container_s3fs_external_volume_keeps_encrypted_local_mount(
    docker_service,
    monkeypatch,
):
    monkeypatch.setattr(
        docker_service_module.settings,
        "VOLUME_MASTER_SECRET",
        "test-master-secret-32-chars-long!!",
    )
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(
        docker_service,
        "create_s3fs_volume",
        AsyncMock(return_value=(True, "ok")),
    )
    # a single-slice sysbox uid range, so the Volume owner aligns and the pod keeps sysbox
    monkeypatch.setattr(docker_service, "resolve_sysbox_subuid_base", AsyncMock(return_value=231072))
    monkeypatch.setattr(docker_service, "_image_has_encrypted_volume_label", AsyncMock(return_value=True))
    setup_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "setup_encrypted_local_volume", setup_spy)

    pod_id = str(uuid4())
    payload = ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=pod_id,
        workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        docker_image="daturaai/dlph:test",
        user_public_keys=["ssh-ed25519 test-key"],
        gpu_uuids=["GPU-test"],
        cpu_count=1,
        memory_gb=1,
        volume_limit_gb=2,
        storage_limit_gb=1,
        is_sysbox=True,
        enable_volume_encryption=True,
        external_volume_info=ExternalVolumeInfo(
            name="s3-external",
            plugin="s3fs",
            iam_user_access_key="access",
            iam_user_secret_key="secret",
        ),
        available_ports=[PayloadPortMapping(internal_port=20020, external_port=20020)],
        pod_mapping=[],
        active_container_names=[],
        active_volume_names=[],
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
    keypair = Mock(ss58_address="validator-hotkey")

    result = await docker_service.create_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted",
    )

    run_spec = docker_service.rental_docker_client_factory.client.run_specs[-1]
    volume_name = f"volume_{pod_id}"
    assert any(volume.source == volume_name and volume.target == _LIUM_CIPHER_MOUNT for volume in run_spec.volumes)
    assert not any(volume.source == volume_name and volume.target == "/root" for volume in run_spec.volumes)
    assert any(volume.source == "s3-external" and volume.target == "/mnt" for volume in run_spec.volumes)
    assert any(device.path_on_host == "/dev/fuse" for device in run_spec.devices)
    setup_spy.assert_awaited_once()
    assert result.volume_encryption_status == VolumeEncryptionStatus.ENABLED


@pytest.mark.asyncio
async def test_create_container_filler_skips_encrypted_volume_setup(
    docker_service,
    monkeypatch,
):
    monkeypatch.setattr(
        docker_service_module.settings,
        "VOLUME_MASTER_SECRET",
        "test-master-secret-32-chars-long!!",
    )
    _patch_create_container_happy_path(docker_service, monkeypatch)
    setup_spy = AsyncMock()
    monkeypatch.setattr(docker_service, "setup_encrypted_local_volume", setup_spy)

    pod_id = str(uuid4())
    payload = ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=pod_id,
        workload_kind=WorkloadKind.FILLER,
        docker_image="daturaai/dlph:test",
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
    keypair = Mock(ss58_address="validator-hotkey")

    await docker_service.create_container(
        payload=payload,
        executor_info=executor_info,
        keypair=keypair,
        private_key="encrypted",
    )

    run_spec = docker_service.rental_docker_client_factory.client.run_specs[-1]
    assert not any(volume.target == _LIUM_CIPHER_MOUNT for volume in run_spec.volumes)
    assert not any(device.path_on_host == "/dev/fuse" for device in run_spec.devices)
    setup_spy.assert_not_awaited()


@pytest.mark.asyncio
async def test_run_jupyter_fails_when_the_launch_exceeds_the_output_limit(docker_service):
    docker_service.execute_and_stream_logs = AsyncMock(
        side_effect=[(True, ""), (True, ""), (False, "Command output over the limit")]
    )
    with pytest.raises(Exception, match="Command output over the limit"):
        await docker_service.run_jupyter(
            ssh_client=AsyncMock(), container_name="pod_test", jupyter_token="token",
            jupyter_port=8888, log_tag="test", log_extra={}, local_volume=None,
        )


@pytest.mark.asyncio
async def test_run_jupyter_with_encrypted_volume_installs_into_plaintext_mount(
    docker_service,
):
    ssh_client = AsyncMock()
    docker_service.execute_and_stream_logs = AsyncMock(
        side_effect=[(True, ""), (True, ""), (True, "")]
    )

    await docker_service.run_jupyter(
        ssh_client=ssh_client,
        container_name="pod_test",
        jupyter_token="token",
        jupyter_port=8888,
        log_tag="test",
        log_extra={},
        local_volume="volume_test",
        local_volume_path="/root",
        encrypted_local_volume=True,
    )

    calls = docker_service.execute_and_stream_logs.await_args_list
    commands = [call.kwargs["command"] for call in calls]
    # DAH-3639: docker cp cannot resolve the container's destination here, so the
    # script is piped in from the host through docker exec instead.
    assert all("docker cp" not in command for command in commands)
    assert any("mkdir -p /root" in command for command in commands)
    install = [call for call in calls if "cat > /root/run_jupyter.sh" in call.kwargs["command"]]
    assert install, commands
    install_command = install[0].kwargs["command"]
    assert install_command.startswith("sed ") and "| /usr/bin/docker exec" in install_command
    assert "docker exec -i -u 0 pod_test" in install_command
    # the validator feeds its own script; the node's copy is never read
    assert "/root/app/run_jupyter.sh" not in install_command and install[0].kwargs["stdin_data"]
    assert any(
        "/root/run_jupyter.sh --password=$JUPYTER_PASSWORD" in command
        for command in commands
    )
    assert all("volume_test:/mnt" not in command for command in commands)
    assert all(_LIUM_CIPHER_MOUNT not in command for command in commands)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setup_opens_second", "inspect_error", "raised", "commands_run"),
    [
        # an sshd with MaxSessions=1 refuses whichever channel opens second: it runs again alone
        (False, None, contextlib.nullcontext(), ["setup", "inspect"]),
        (True, None, contextlib.nullcontext(), ["inspect", "setup"]),
        (False, asyncssh.ConnectionLost("lost"), pytest.raises(asyncssh.ConnectionLost), ["setup"]),
        # the inspect failed: the create fails, the refused setup never runs
        (True, 1, pytest.raises(asyncssh.ChannelOpenError), ["inspect"]),
    ],
    ids=["one_session_host_inspect_refused", "one_session_host_setup_refused", "inspect_failed", "inspect_exited_1"],
)
async def test_the_volume_setup_and_the_inspect_settle_together(
    docker_service, setup_opens_second, inspect_error, raised, commands_run
):
    # the setup exec and `docker inspect` run side by side on a host that opens one channel at a time;
    # the create's failure cleanup may start only after the setup has settled
    session_in_use, setup_states, commands = False, [], []

    async def one_session_host(cmd, *args, **kwargs):
        nonlocal session_in_use
        command = "setup" if kwargs.get("input") is not None else "inspect"
        if command == "setup" and setup_opens_second and not commands:
            await asyncio.sleep(0)
        if command == "inspect" and isinstance(inspect_error, Exception):
            raise inspect_error
        if session_in_use:
            raise asyncssh.ChannelOpenError(asyncssh.OPEN_ADMINISTRATIVELY_PROHIBITED, "open failed")
        session_in_use = True
        setup_states.extend(["started"] if command == "setup" else [])
        await asyncio.sleep(0.05)
        setup_states.extend(["completed"] if command == "setup" else [])
        commands.append(command)
        session_in_use = False
        return _make_ssh_command_result(exit_status=inspect_error if command == "inspect" and inspect_error else 0)

    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(side_effect=one_session_host)
    ssh_client.create_process = create_process_answering_through(ssh_client.run)

    with patch.object(docker_service_module.settings, "VOLUME_MASTER_SECRET", "test-master-secret-32-chars-long!!"), raised:
        await docker_service.setup_encrypted_local_volume(
            ssh_client=ssh_client,
            container_name="pod_test",
            plaintext_path="/root",
            volume_name="volume_test",
            pod_id="pod-id",
            log_tag="test",
            log_extra={},
            authorized_keys=["ssh-ed25519 AAAA renter"],
        )

    assert setup_states == ["started", "completed"] * ("setup" in commands_run)
    assert commands == commands_run


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mount_error", "put_exit", "commands_run", "raised"),
    [
        ("fusermount3: fuse device not found", 0, ["setup", "put", "setup"], contextlib.nullcontext()),
        (
            "fusermount3: fuse device not found",
            1,
            ["setup", "put"],
            pytest.raises(RuntimeError, match="back failed: not permitted .step=restore_fuse_device, exit_status=91, stderr=fusermount3"),
        ),
        (
            "fusermount3: fuse device not found",
            TimeoutError(),
            ["setup", "put"],
            pytest.raises(RuntimeError, match="back did not finish in time .step=restore_fuse_device, exit_status=91, stderr=fusermount3"),
        ),
        (
            "fusermount3: fuse device not found",
            124,
            ["setup", "put"],
            pytest.raises(RuntimeError, match="back did not finish in time .step=restore_fuse_device, exit_status=91, stderr=fusermount3"),
        ),
        (
            "fusermount3: fuse device not found",
            137,
            ["setup", "put"],
            pytest.raises(RuntimeError, match="back did not finish in time .step=restore_fuse_device, exit_status=91, stderr=fusermount3"),
        ),
        ("Password incorrect.", 0, ["setup"], pytest.raises(RuntimeError, match="incorrect")),
    ],
    ids=["device_put_back", "host_has_none", "host_never_answers", "host_ends_it", "host_kills_it", "other_failure"],
)
async def test_a_pod_that_lost_dev_fuse_gets_it_back_and_mounts(
    docker_service, caplog, monkeypatch, mount_error, put_exit, commands_run, raised
):
    caplog.set_level(logging.WARNING, logger="services.docker_service")
    stream_log = AsyncMock()
    monkeypatch.setattr(docker_service, "stream_log", stream_log)
    commands = []

    async def host(cmd, *args, **kwargs):
        if kwargs.get("input") is not None:
            commands.append("setup")
            failed = commands.count("setup") == 1
            return _make_ssh_command_result(exit_status=91 if failed else 0, stderr=mount_error if failed else "")
        if "/dev/fuse" in cmd:
            commands.append("put")
            if isinstance(put_exit, TimeoutError):
                raise put_exit
            return _make_ssh_command_result(exit_status=put_exit, stderr="not permitted" if put_exit == 1 else "")
        return _make_ssh_command_result(exit_status=0)

    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(side_effect=host)
    ssh_client.create_process = create_process_answering_through(ssh_client.run)

    with patch.object(docker_service_module.settings, "VOLUME_MASTER_SECRET", "test-master-secret-32-chars-long!!"), raised:
        await docker_service.setup_encrypted_local_volume(
            ssh_client=ssh_client,
            container_name="pod_test",
            plaintext_path="/root",
            volume_name="volume_test",
            pod_id="pod-id",
            log_tag="test",
            log_extra={},
            allow_init=False,
        )

    assert commands == commands_run
    # "put it back" only when it was; a failure names its step to the renter's log too
    messages = [str(record.msg) for record in caplog.records]
    assert ("Pod had no /dev/fuse, put it back" in messages) == (commands_run == ["setup", "put", "setup"])
    streamed = [call.args[0] for call in stream_log.await_args_list]
    assert ("Encrypted volume setup failed (restore_fuse_device)" in streamed) == (commands_run == ["setup", "put"])


@pytest.mark.asyncio
async def test_setup_encrypted_local_volume_sets_the_model_cache_only_when_asked(
    docker_service, monkeypatch
):
    monkeypatch.setattr(
        docker_service_module.settings, "VOLUME_MASTER_SECRET", "test-master-secret-32-chars-long!!"
    )
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result())
    ssh_client.create_process = create_process_answering_through(ssh_client.run)
    cache_setup = AsyncMock()
    monkeypatch.setattr(docker_service, "_setup_model_cache_passthrough", cache_setup)

    async def mount(**kwargs):
        await docker_service.setup_encrypted_local_volume(
            ssh_client=ssh_client,
            container_name="pod_test",
            plaintext_path="/root",
            volume_name="volume_test",
            pod_id="pod-id",
            log_tag="test",
            log_extra={},
            **kwargs,
        )

    await mount(allow_init=False)
    cache_setup.assert_not_awaited()
    await mount(allow_init=True, setup_model_cache=True)
    cache_setup.assert_awaited_once()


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


@pytest.mark.asyncio
async def test_a_stuck_volume_setup_exec_ends_and_frees_its_channel(docker_service, monkeypatch):
    # a wedged dockerd or FUSE mount never answers the gocryptfs exec: the start, and the pod's start lock it holds
    # (a GPU reset's restart included), must not wait on it forever
    monkeypatch.setattr(docker_service_module, "_VOLUME_SETUP_COMMAND_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(docker_service_module, "_HOST_TIMEOUT_VALIDATOR_MARGIN_SECONDS", 0)
    monkeypatch.setattr(docker_service_module.settings, "VOLUME_MASTER_SECRET", "test-master-secret-32-chars-long!!")

    async def never_answers():
        await asyncio.Event().wait()

    stuck = Mock(wait=AsyncMock(side_effect=never_answers), close=Mock(), wait_closed=AsyncMock())
    answered = Mock(wait=AsyncMock(return_value=_make_ssh_command_result()), close=Mock(), wait_closed=AsyncMock())
    ssh_client = AsyncMock()
    ssh_client.create_process = AsyncMock(side_effect=lambda command, **kwargs: stuck if "input" in kwargs else answered)

    started = time.monotonic()
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(5):
            await docker_service.setup_encrypted_local_volume(
                ssh_client=ssh_client,
                container_name="pod_test",
                plaintext_path="/root",
                volume_name="volume_test",
                pod_id="pod-id",
                log_tag="test",
                log_extra={},
            )

    assert time.monotonic() - started < 1
    stuck.close.assert_called_once()  # ended by the bound, not the test's own timeout
    setup_command = next(c.args[0] for c in ssh_client.create_process.await_args_list if "input" in c.kwargs)
    assert setup_command.startswith("timeout -k 5 0.05 sh -c ")  # the host ends the exec too


@pytest.mark.asyncio
async def test_setup_encrypted_local_volume_counts_the_utf8_bytes_of_a_unicode_path(docker_service):
    # a template volume path such as /workspace/данные; asyncssh sends a str input as UTF-8,
    # so `dd` must take the script's UTF-8 bytes, or it cuts into the keys behind it
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result())
    ssh_client.create_process = create_process_answering_through(ssh_client.run)

    with patch.object(
        docker_service_module.settings, "VOLUME_MASTER_SECRET", "test-master-secret-32-chars-long!!"
    ):
        await docker_service.setup_encrypted_local_volume(
            ssh_client=ssh_client,
            container_name="pod_test",
            plaintext_path="/workspace/\u0434\u0430\u043d\u043d\u044b\u0435",
            volume_name="volume_test",
            pod_id="pod-id",
            log_tag="test",
            log_extra={},
            authorized_keys=["ssh-ed25519 AAAA renter"],
        )

    upload_call = next(
        call for call in ssh_client.run.await_args_list if call.kwargs.get("input") is not None
    )
    setup_script, renter_keys = upload_call.kwargs["input"].split("ssh-ed25519", 1)
    assert "/workspace/\u0434\u0430\u043d\u043d\u044b\u0435" in setup_script
    assert f"dd bs=1 count={len(setup_script.encode('utf-8'))} of=" in upload_call.args[0]
    assert renter_keys == " AAAA renter\n"


def test_volume_setup_exec_upload_leaves_every_byte_after_the_script_on_stdin(tmp_path):
    # a stdio `head -c` (busybox, BSD) reads a whole buffer from the pipe and swallows the keys
    setup_script = "# gocryptfs setup and mount\n" * 200
    renter_keys = "ssh-ed25519 AAAA renter\n"
    setup_script_path = tmp_path / "setup"
    program = docker_service_module._build_volume_setup_exec_script(
        "/root",
        setup_script_path=str(setup_script_path),
        passfile_path=str(tmp_path / "passfile"),
        setup_script_size=len(setup_script.encode("utf-8")),
        with_authorized_keys=True,
    )
    upload_line = next(line for line in program.splitlines() if line.endswith("exit 90"))

    completed = subprocess.run(
        ["sh", "-c", f"{upload_line}\ncat"],
        input=(setup_script + renter_keys).encode("utf-8"),
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert setup_script_path.read_text() == setup_script
    assert completed.stdout.decode("utf-8") == renter_keys


def test_volume_setup_exec_runs_the_setup_script_under_the_exec_default_umask(tmp_path):
    # only the upload is 0077; the script's mkdir -p of a volume path's missing parents keeps 0022
    setup_script = "umask\n"
    program = docker_service_module._build_volume_setup_exec_script(
        "/root",
        setup_script_path=str(tmp_path / "setup"),
        passfile_path=str(tmp_path / "passfile"),
        setup_script_size=len(setup_script.encode("utf-8")),
        with_authorized_keys=False,
    )
    upload_and_run_lines = [line for line in program.splitlines() if not line.endswith("exit 92; }")]

    completed = subprocess.run(
        ["sh", "-c", "umask 022\n" + "\n".join(upload_and_run_lines)],
        input=setup_script.encode("utf-8"),
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.decode("utf-8").strip() in ("0022", "022")


@pytest.mark.parametrize(
    ("mounts", "answers", "mounted"),
    [
        ("", True, False),  # missing
        ("/lium-cipher {ws} fuse.gocryptfs rw 0 0\n", True, True),  # the rental's own
        ("/lium-cipher {ws} fuse.gocryptfs rw 0 0\n", False, False),  # listed, daemon dead (ENOTCONN)
        ("/another-cipher {ws} fuse.gocryptfs rw 0 0\n", True, False),  # foreign source at the path
        ("/lium-cipher /elsewhere fuse.gocryptfs rw 0 0\n", True, False),  # own source, wrong destination
        ("/lium-cipher {ws} ext4 rw 0 0\n", True, False),  # not gocryptfs
    ],
)
def test_gocryptfs_mount_check_counts_only_the_rentals_own_live_mount(tmp_path, mounts, answers, mounted):
    # both the setup script and the setup exec skip/accept the mount on this check
    workspace = tmp_path / "workspace"
    if answers:  # a dead FUSE mount fails every stat of its path, as a missing directory does
        workspace.mkdir()
    mounts_file = tmp_path / "mounts"
    mounts_file.write_text(mounts.format(ws=workspace))
    check = docker_service_module._gocryptfs_mount_check(str(workspace), str(mounts_file))
    assert (subprocess.run(["sh", "-c", check], check=False).returncode == 0) is mounted
    for script in (
        _build_gocryptfs_setup_and_mount_script(
            "/workspace", pad_hex="00", wrapped_hex="00", pad_var="a", wrapped_var="b", passfile_path="/p"
        ),
        docker_service_module._build_volume_setup_exec_script(
            "/workspace", setup_script_path="/s", passfile_path="/p", setup_script_size=1, with_authorized_keys=False
        ),
    ):
        assert docker_service_module._gocryptfs_mount_check("/workspace") in script


def test_gocryptfs_setup_script_releases_a_dead_mount_before_touching_the_path():
    # mkdir -p of a dead FUSE path fails on ENOTCONN under set -e, so the release must come first
    script = _build_gocryptfs_setup_and_mount_script(
        "/root", pad_hex="00", wrapped_hex="00", pad_var="a", wrapped_var="b", passfile_path="/p", allow_init=False
    )
    release = docker_service_module._gocryptfs_dead_mount_release("/root")
    assert "fusermount -u -z /root" in release and "umount -l /root" in release
    assert script.index(release) < script.index("mkdir -p /lium-cipher /root")


def _run_gocryptfs_setup_script_in_sandbox(script: str) -> tuple[int, str, str]:
    workdir = tempfile.mkdtemp()
    stub_bin = os.path.join(workdir, "stub_bin")
    os.makedirs(stub_bin)
    gocryptfs_stub = os.path.join(stub_bin, "gocryptfs")
    with open(gocryptfs_stub, "w") as handle:
        handle.write(
            "#!/bin/sh\n"
            '[ "$1" != "-init" ] || touch "$2/gocryptfs.diriv" "$2/gocryptfs.conf" || exit 1\n'
            'for arg in "$@"; do\n'
            '  [ "$arg" = "-passfile" ] && exit 0\n'
            "done\n"
            "exit 1\n"
        )
    os.chmod(gocryptfs_stub, os.stat(gocryptfs_stub).st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    sandbox_script_path = f"/tmp/.x{uuid4().hex[:8]}"
    host_script = os.path.join(workdir, "setup.sh")
    with open(host_script, "w") as handle:
        handle.write(script)

    bootstrap = f"cp /seed/setup.sh {sandbox_script_path} && exec /bin/sh {sandbox_script_path}"
    bwrap_cmd = [
        "bwrap",
        "--ro-bind", "/usr", "/usr",
        "--ro-bind", "/bin", "/bin",
        "--ro-bind", "/lib", "/lib",
    ]
    if os.path.exists("/lib64"):
        bwrap_cmd += ["--ro-bind", "/lib64", "/lib64"]
    bwrap_cmd += [
        "--ro-bind", stub_bin, "/usr/local/bin",
        "--ro-bind", workdir, "/seed",
        "--tmpfs", "/tmp",
        "--tmpfs", _LIUM_CIPHER_MOUNT,
        "--tmpfs", "/root",
        "--tmpfs", "/etc",
        "--proc", "/proc",
        "--dev", "/dev",
        "--", "/bin/sh", "-c", bootstrap,
    ]
    result = subprocess.run(bwrap_cmd, capture_output=True, text=True)
    return result.returncode, result.stdout, result.stderr


def test_xor_wrap_roundtrip_in_sh():
    from services.docker_service import _xor_wrap_passphrase

    passphrase = "derived-pass"
    pad_hex, wrapped_hex = _xor_wrap_passphrase(passphrase)
    assert passphrase.encode("ascii").hex() not in (pad_hex, wrapped_hex)
    recover = """
set -e
_a=PAD
_b=WRAP
_esc=
while [ -n "$_a" ]; do
  _x=${_a%${_a#??}}
  _y=${_b%${_b#??}}
  _a=${_a#??}
  _b=${_b#??}
  _esc=$_esc$(printf '\\\\%03o' $((0x$_x ^ 0x$_y)))
done
printf '%b' "$_esc"
""".replace("PAD", pad_hex).replace("WRAP", wrapped_hex)
    result = subprocess.run(["sh", "-c", recover], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout == passphrase


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bwrap required to sandbox the real setup script")
def test_gocryptfs_setup_script_xor_material_no_stdin():
    from services.docker_service import _xor_wrap_passphrase

    passphrase = "derived-pass"
    pad_hex, wrapped_hex = _xor_wrap_passphrase(passphrase)
    script = _build_gocryptfs_setup_and_mount_script(
        "/root",
        pad_hex=pad_hex,
        wrapped_hex=wrapped_hex,
        pad_var="_a9f2",
        wrapped_var="_c0e7",
        passfile_path=f"/tmp/.x{uuid4().hex[:8]}",
    )
    assert "LIUM_VOL_KEY" not in script
    assert "read -r" not in script
    assert passphrase not in script
    assert pad_hex in script
    assert wrapped_hex in script
    assert "-passfile" in script
    rc, stdout, stderr = _run_gocryptfs_setup_script_in_sandbox(script)
    assert rc == 0, f"stdout={stdout!r} stderr={stderr!r}"


_STALE_MOUNT_ERROR = (
    "error while mounting volume '': VolumeDriver.Mount: cannot create mount point dir "
    "'/mnt/volume_pod-1': mkdir /mnt/volume_pod-1: file exists"
)


def _recovery_ssh_client(
    volume_names: str = "volume_pod-1\n",
    mount_destinations: str = "/root\n",
) -> AsyncMock:
    # the recovery path inspects the container for where its volumes are mounted (an encrypted pod
    # shows /lium-cipher) and for their names.
    async def run(command, *_args, **_kwargs):
        if ".Destination" in command:
            stdout = mount_destinations
        else:
            stdout = volume_names
        return _make_ssh_command_result(stdout=stdout)

    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(side_effect=run)
    return ssh_client


async def _attempt_stale_mount_recovery(
    docker_service: DockerService,
    container_error: str | None,
    ssh_client: AsyncMock | None = None,
    local_volume_path: str | None = None,
) -> bool:
    return await docker_service.recover_pod_after_stale_vloopback_mount(
        ssh_client=ssh_client if ssh_client is not None else _recovery_ssh_client(),
        executor_info=_executor_without_host_key("executor-1"),
        miner_hotkey="miner-1",
        private_key="key",
        container_name="pod_pod-1",
        pod_id="pod-1",
        container_error=container_error,
        local_volume_path=local_volume_path,
        default_extra={},
    )


@pytest.mark.parametrize(
    "container_error",
    [
        pytest.param(None, id="stopped_on_purpose_leaves_no_error"),
        pytest.param("OCI runtime create failed: exec: no such file", id="unrelated_error"),
    ],
)
@pytest.mark.asyncio
async def test_recover_pod_declines_without_stale_mount_signature(
    docker_service, monkeypatch, container_error
):
    repair_mountpoint = AsyncMock(return_value=True)
    monkeypatch.setattr(docker_service, "repair_stale_vloopback_mountpoint", repair_mountpoint)

    recovered = await _attempt_stale_mount_recovery(docker_service, container_error)

    assert recovered is False
    repair_mountpoint.assert_not_awaited()


@pytest.mark.asyncio
async def test_recover_pod_does_not_start_when_repair_fails(docker_service, monkeypatch):
    monkeypatch.setattr(
        docker_service, "repair_stale_vloopback_mountpoint", AsyncMock(return_value=False)
    )
    start_existing_container = AsyncMock()
    monkeypatch.setattr(docker_service, "start_existing_container", start_existing_container)

    recovered = await _attempt_stale_mount_recovery(docker_service, _STALE_MOUNT_ERROR)

    assert recovered is False
    start_existing_container.assert_not_awaited()


def _hand_cleaned_host_ssh_client(absence_check_exit_status: int) -> AsyncMock:
    # ticket-0313's host after the provider's cleanup: data-root under /mnt/lium-xfs, the container
    # still carries its vloopback volume, nothing is mounted, and rmdir finds no directory. The last
    # answer is the absence check: exit 1 = the directory is gone, exit 0 = it is still there.
    async def run(command, *_args, **_kwargs):
        if ".Destination" in command:
            return _make_ssh_command_result(stdout="/root\n")
        if "/usr/bin/docker inspect pod_pod-1" in command:
            return _make_ssh_command_result(stdout="volume_pod-1\n")
        if "/usr/bin/docker volume inspect volume_pod-1" in command:
            return _make_ssh_command_result(stdout="vloopback:latest /mnt/volume_pod-1\n")
        if "/usr/bin/docker plugin inspect" in command:
            return _make_ssh_command_result(stdout="plugin123\n")
        if "/usr/bin/docker info" in command:
            return _make_ssh_command_result(stdout="/mnt/lium-xfs/lium-docker\n")
        if command.startswith("/usr/bin/findmnt "):
            return _make_ssh_command_result(exit_status=1)
        if command.endswith(" rmdir /mnt/volume_pod-1"):
            return _make_ssh_command_result(
                exit_status=1, stderr="rmdir: '/mnt/volume_pod-1': No such file or directory"
            )
        if command.endswith(" test -e /mnt/volume_pod-1"):
            return _make_ssh_command_result(exit_status=absence_check_exit_status)
        raise AssertionError(f"unexpected command on the hand-cleaned host: {command}")

    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(side_effect=run)
    return ssh_client


@pytest.mark.parametrize(
    "absence_check_exit_status, expected_recovered",
    [
        pytest.param(1, True, id="mountpoint_dir_gone_starts_the_container"),
        pytest.param(0, False, id="mountpoint_dir_still_there_stays_failed"),
    ],
)
@pytest.mark.asyncio
async def test_recover_pod_starts_when_the_provider_already_removed_the_stale_dir(
    docker_service, monkeypatch, caplog, absence_check_exit_status, expected_recovered
):
    # DAH-3398 / ticket-0313, through the real repair: a reboot-stranded pod whose stale dir the
    # provider removed by hand reaches `start_existing_container`; the same host with the dir still
    # in place (rmdir failed for another reason) keeps POD_STALE_MOUNT_RECOVERY_REPAIR_FAILED.
    start_existing_container = AsyncMock()
    monkeypatch.setattr(docker_service, "start_existing_container", start_existing_container)
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr("services.docker_service.require_rental_docker_ssh_host_key", Mock())

    with caplog.at_level(logging.INFO, logger="services.docker_service"):
        recovered = await _attempt_stale_mount_recovery(
            docker_service,
            _STALE_MOUNT_ERROR,
            _hand_cleaned_host_ssh_client(absence_check_exit_status),
        )

    assert recovered is expected_recovered
    events = [str(record.msg) for record in caplog.records]
    if expected_recovered:
        start_kwargs = start_existing_container.await_args.kwargs
        assert start_kwargs["container_name"] == "pod_pod-1"
        assert start_kwargs["default_extra"]["local_volume"] == "volume_pod-1"
        assert "VLOOPBACK_STALE_MOUNTPOINT_ALREADY_ABSENT" in events
        assert "POD_STALE_MOUNT_RECOVERED" in events
        assert "POD_STALE_MOUNT_RECOVERY_REPAIR_FAILED" not in events
    else:
        start_existing_container.assert_not_awaited()
        assert "VLOOPBACK_STALE_MOUNTPOINT_REPAIR_SKIPPED" in events
        assert "POD_STALE_MOUNT_RECOVERY_REPAIR_FAILED" in events


@pytest.mark.asyncio
async def test_recover_pod_of_a_recorded_container_goes_by_its_id(docker_service, monkeypatch):
    # a container that takes the pod's name between the steps is never inspected, repaired or started
    recorded_id = "a" * 64
    commands: list[str] = []

    async def run(command, *_args, **_kwargs):
        commands.append(command)
        return _make_ssh_command_result(stdout="/root\n" if ".Destination" in command else "volume_pod-1\n")

    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(side_effect=run)
    monkeypatch.setattr(docker_service, "repair_stale_vloopback_mountpoint", AsyncMock(return_value=True))
    start = AsyncMock()
    monkeypatch.setattr(docker_service, "start_existing_container", start)
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr("services.docker_service.require_rental_docker_ssh_host_key", Mock())

    await docker_service.recover_pod_after_stale_vloopback_mount(
        ssh_client=ssh_client,
        executor_info=_executor_without_host_key("executor-1"),
        miner_hotkey="miner-1",
        private_key="key",
        container_name="pod_pod-1",
        pod_id="pod-1",
        container_error=_STALE_MOUNT_ERROR,
        local_volume_path=None,
        default_extra={},
        recorded_id=recorded_id,
    )

    assert recorded_id in commands[0]
    assert not any("pod_pod-1" in command for command in commands)
    assert (start.await_args.kwargs["container_name"], start.await_args.kwargs["expected_id"]) == ("pod_pod-1", recorded_id)


@pytest.mark.parametrize("expected_id, refused", [(None, False), ("a" * 64, False), ("b" * 64, True)])
@pytest.mark.asyncio
async def test_a_start_by_name_refuses_a_container_other_than_the_expected_one(expected_id, refused):
    client = Mock(container_identity=AsyncMock(return_value=f"{'a' * 64}@2026-12-05T00:00:00Z"))
    resolve = docker_service_module._container_id_to_start(client, "pod_pod-1", expected_id)
    if refused:
        with pytest.raises(docker_service_module.RentalDockerOperationError):
            await resolve
    else:
        assert await resolve == "a" * 64


def _parked_recovery(docker_service, monkeypatch, listed, *, mounts="/workspace\n", start=None, policy=None):
    """recover_parked_pod_container over a host whose `docker ps -a` answers ``listed`` and whose
    parked container mounts ``mounts``; returns (kwargs, ssh_client, start, stop, repair)."""

    async def run(command, *_args, **_kwargs):
        if "docker ps" in command:
            return _make_ssh_command_result(stdout=listed)
        if "docker inspect" in command:
            return _make_ssh_command_result(stdout=mounts)
        return _make_ssh_command_result()

    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(side_effect=run)
    start = start or AsyncMock()
    monkeypatch.setattr(docker_service, "start_existing_container", start)
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", policy or AsyncMock(return_value=None))
    monkeypatch.setattr("services.docker_service.require_rental_docker_ssh_host_key", Mock())
    repair = AsyncMock(return_value=None)
    monkeypatch.setattr(docker_service, "_repair_stale_mountpoint_of_container_volume", repair)
    stop = AsyncMock(return_value=True)
    monkeypatch.setattr(docker_service, "_stop_half_recovered_container", stop)
    marks: dict[str, str] = {}
    docker_service.redis_service.set = AsyncMock(side_effect=lambda key, value, ex=None: marks.__setitem__(key, value))
    docker_service.redis_service.delete = AsyncMock(side_effect=lambda key: marks.pop(key, None))
    docker_service.redis_service.get = AsyncMock(side_effect=lambda key: marks.get(key))
    docker_service.redis_service.marks = marks
    kwargs = dict(
        ssh_client=ssh_client,
        executor_info=_executor_without_host_key("executor-1"),
        miner_hotkey="miner-1",
        private_key="key",
        container_name="pod_pod-1",
        pod_id="pod-1",
        local_volume_path="/workspace",
        default_extra={},
    )
    return kwargs, ssh_client, start, stop, repair


def _renames(ssh_client) -> list[str]:
    return [c.args[0] for c in ssh_client.run.await_args_list if "docker rename" in c.args[0]]


@pytest.mark.parametrize(
    "listed, recorded_id, expected_recovered",
    [
        pytest.param("c0ffee pod_pod-1__prev\n", None, True, id="lone_parked_is_renamed_back_and_started"),
        pytest.param("c0ffee pod_pod-1__prev\n", "c0ffee", True, id="the_recorded_container_parked"),
        pytest.param("b0b pod_pod-1__prev\n", "c0ffee", False, id="another_container_parked"),
        pytest.param("a1 pod_pod-1\nc0ffee pod_pod-1__prev\n", None, False, id="pod_exists_parked_left_alone"),
        pytest.param("", None, False, id="nothing_parked"),
    ],
)
@pytest.mark.asyncio
async def test_recover_parked_pod_container(docker_service, monkeypatch, listed, recorded_id, expected_recovered):
    # 22 Oct: a failed reboot left the pod's only container as pod_<id>__prev and nothing renamed it back
    kwargs, ssh_client, start, _stop, repair = _parked_recovery(docker_service, monkeypatch, listed)

    recovered = await docker_service.recover_parked_pod_container(**kwargs, recorded_id=recorded_id)

    assert recovered is expected_recovered
    commands = [call.args[0] for call in ssh_client.run.await_args_list]
    assert not any("docker rm " in c for c in commands)
    # full ids, compared with the recorded one at the selection
    assert "--no-trunc" in commands[0]
    if expected_recovered:
        # renamed by the parked container's own id
        assert _renames(ssh_client) == ["/usr/bin/docker rename c0ffee pod_pod-1"]
        assert (start.await_args.kwargs["container_name"], start.await_args.kwargs["local_volume_path"]) == (
            "pod_pod-1",
            "/workspace",
        )
        # the start refuses any other container that took the name since the rename
        assert start.await_args.kwargs["expected_id"] == "c0ffee"
        # the unclean stop's leftover mountpoint dir is cleared before the start, not a cycle later, by the id
        assert repair.await_args.args[1] == "c0ffee"
    else:
        # zero renames, starts or remounts
        assert _renames(ssh_client) == []
        start.assert_not_awaited()
        repair.assert_not_awaited()


@pytest.mark.parametrize("local_volume_path", [None, ""])
@pytest.mark.asyncio
async def test_recover_parked_leaves_an_encrypted_pod_parked_without_its_plaintext_path(
    docker_service, monkeypatch, local_volume_path
):
    kwargs, ssh_client, start, _stop, _repair = _parked_recovery(
        docker_service, monkeypatch, "c0ffee pod_pod-1__prev\n", mounts="/lium-cipher\n"
    )

    assert await docker_service.recover_parked_pod_container(**{**kwargs, "local_volume_path": local_volume_path}) is False
    assert _renames(ssh_client) == []
    start.assert_not_awaited()


@pytest.mark.asyncio
async def test_recover_parked_retries_after_a_policy_failure_before_the_rename(docker_service, monkeypatch):
    policy = AsyncMock(side_effect=[RuntimeError("temporary policy failure"), None])
    kwargs, ssh_client, start, _stop, _repair = _parked_recovery(
        docker_service, monkeypatch, "c0ffee pod_pod-1__prev\n", policy=policy
    )

    with pytest.raises(RuntimeError):
        await docker_service.recover_parked_pod_container(**kwargs)
    assert _renames(ssh_client) == []  # still parked, so the next cycle finds it

    assert await docker_service.recover_parked_pod_container(**kwargs) is True
    assert policy.await_count == 2
    start.assert_awaited_once()


@pytest.mark.parametrize(
    "start_error, expected_parked_again, listed",
    [
        pytest.param(RuntimeError("gocryptfs remount failed"), True, "pod_pod-1__prev", id="remount_failure_parks_again"),
        # its exit time is now after the host's boot: only the parked name lets the next cycle find it
        pytest.param(RuntimeError("gocryptfs remount failed"), True, "pod_pod-1", id="own_start_failed_parks"),
        pytest.param(
            RuntimeError("VolumeDriver.Mount: cannot create mount point dir /mnt/vloopback/v: file exists"),
            False,
            "pod_pod-1__prev",
            id="stale_mount_error_keeps_the_name",
        ),
        pytest.param(
            RuntimeError(
                "OCI runtime create failed: write /sys/fs/cgroup/system.slice/docker-c0ffee.scope/cgroup.procs: "
                "device or resource busy"
            ),
            False,
            "pod_pod-1__prev",
            id="stale_cgroup_error_keeps_the_name",
        ),
    ],
)
@pytest.mark.asyncio
async def test_recover_parked_stops_and_parks_again_when_the_start_fails(
    docker_service, monkeypatch, start_error, expected_parked_again, listed
):
    async def start(**kwargs):
        if kwargs.get("own_start_ran") is not None:
            kwargs["own_start_ran"].set()
        raise start_error

    kwargs, ssh_client, _start, stop, _repair = _parked_recovery(
        docker_service, monkeypatch, f"c0ffee {listed}\n", start=AsyncMock(side_effect=start)
    )

    assert await docker_service.recover_parked_pod_container(**kwargs, start_stopped=True) is False

    stop.assert_awaited_once()
    expected = ["/usr/bin/docker rename c0ffee pod_pod-1"] if listed != "pod_pod-1" else []
    if expected_parked_again:
        expected.append("/usr/bin/docker rename c0ffee pod_pod-1__prev")
    assert _renames(ssh_client) == expected


def _refusal(*, pod_running: bool) -> docker_service_module.RentalEgressGuardRefused:
    refused = docker_service_module.RentalEgressGuardRefused("refused")
    refused.pod_running = pod_running
    return refused


@pytest.mark.parametrize(
    "listed, start_error",
    [
        pytest.param("c0ffee pod_pod-1\n", _refusal(pod_running=True), id="refused_on_a_running_pod"),
        pytest.param("c0ffee pod_pod-1\n", _refusal(pod_running=False), id="refused_so_nothing_of_ours_ran"),
        pytest.param("c0ffee pod_pod-1__prev\n", _refusal(pod_running=True), id="refused_on_a_running_parked_pod"),
        pytest.param("c0ffee pod_pod-1\n", OSError("ssh refused"), id="failed_before_a_start_of_ours"),
        pytest.param("c0ffee pod_pod-1\n", asyncio.CancelledError(), id="cancelled_before_a_start_of_ours"),
    ],
)
@pytest.mark.asyncio
async def test_recover_parked_never_stops_a_pod_it_did_not_start(docker_service, monkeypatch, listed, start_error):
    # Docker can start the pod after the check read it as exited
    kwargs, ssh_client, _start, stop, _repair = _parked_recovery(
        docker_service, monkeypatch, listed, start=AsyncMock(side_effect=start_error)
    )

    recovery = docker_service.recover_parked_pod_container(**kwargs, start_stopped=True)
    if isinstance(start_error, asyncio.CancelledError):
        with pytest.raises(asyncio.CancelledError):
            await recovery
    else:
        assert await recovery is False

    stop.assert_not_awaited()
    assert not any(command.endswith("__prev") for command in _renames(ssh_client))


@pytest.mark.asyncio
async def test_recover_parked_keeps_the_stop_mark_while_the_renter_breaks_every_start(docker_service, monkeypatch):
    # the validator stopped the pod (its mount could not be restored); each later start fails and parks it
    # again: the stop's mark must survive, or the check would fail the host for a pod we keep down
    kwargs, ssh_client, start, _stop, _repair = _parked_recovery(
        docker_service, monkeypatch, "c0ffee pod_pod-1__prev\n", start=AsyncMock(side_effect=RuntimeError("broken"))
    )
    marks = docker_service.redis_service.marks
    marks["stopped_by_recovery:pod-1"] = "stopped"

    for _ in range(2):
        assert await docker_service.recover_parked_pod_container(**kwargs, start_stopped=True) is False
        assert marks == {"stopped_by_recovery:pod-1": "stopped"}
    assert start.await_count == 2

    # an unmarked parked pod still gets the rename's mark
    marks.clear()
    assert await docker_service.recover_parked_pod_container(**kwargs) is False
    assert marks == {"stopped_by_recovery:pod-1": "renaming"}


@pytest.mark.asyncio
async def test_recover_parked_carries_the_stopped_anchor_into_the_stop_mark(docker_service, monkeypatch):
    # review 5785846085: a stop whose mark failed parks as <name>__stopped; the rename-back writes the stop's mark
    # first, so a start the renter breaks parks it again still attributed to the validator (never "renaming")
    kwargs, ssh_client, start, _stop, _repair = _parked_recovery(
        docker_service, monkeypatch, "c0ffee pod_pod-1__stopped\n", start=AsyncMock(side_effect=RuntimeError("broken"))
    )
    marks = docker_service.redis_service.marks
    monkeypatch.setattr(docker_service_module, "_UNMARKED_RECOVERY_STOPS", {"pod-1"})

    assert await docker_service.recover_parked_pod_container(**kwargs) is False

    assert marks == {"stopped_by_recovery:pod-1": "stopped"}
    assert docker_service_module._UNMARKED_RECOVERY_STOPS == set()  # carried into the mark
    assert _renames(ssh_client) == ["/usr/bin/docker rename c0ffee pod_pod-1", "/usr/bin/docker rename c0ffee pod_pod-1__prev"]
    start.assert_awaited_once()

    # Redis still down: the anchor keeps its name, the only attribution left
    ssh_client.run.reset_mock()
    docker_service.redis_service.set = AsyncMock(side_effect=ConnectionError("Redis down"))
    assert await docker_service.recover_parked_pod_container(**kwargs) is False
    assert _renames(ssh_client) == []


@pytest.mark.asyncio
async def test_recover_parked_never_trusts_an_anchor_it_did_not_park(docker_service, monkeypatch):
    # lio#1827 review: a provider can create a failing <name>__stopped itself; with no record of our own park it is
    # renamed back like any parked pod, and never becomes a stop mark that would exempt it from POD_NOT_RUNNING
    kwargs, ssh_client, start, _stop, _repair = _parked_recovery(
        docker_service, monkeypatch, "c0ffee pod_pod-1__stopped\n", start=AsyncMock(side_effect=RuntimeError("broken"))
    )
    monkeypatch.setattr(docker_service_module, "_UNMARKED_RECOVERY_STOPS", set())

    assert await docker_service.recover_parked_pod_container(**kwargs) is False

    assert docker_service.redis_service.marks == {"stopped_by_recovery:pod-1": "renaming"}
    assert not await docker_service.unmarked_stop_parked(ssh_client, "pod_pod-1", "pod-1")


@pytest.mark.asyncio
async def test_recover_parked_trusts_an_anchor_whose_stop_mark_landed_after_a_restart(docker_service, monkeypatch):
    # lio#1827 review: the park's in-process record is gone after a validator restart, but the stop's mark, retried
    # in the background until Redis took it, still attributes the anchor: a start the renter breaks keeps it ours
    kwargs, ssh_client, start, _stop, _repair = _parked_recovery(
        docker_service, monkeypatch, "c0ffee pod_pod-1__stopped\n", start=AsyncMock(side_effect=RuntimeError("broken"))
    )
    monkeypatch.setattr(docker_service_module, "_UNMARKED_RECOVERY_STOPS", set())
    docker_service.redis_service.marks["stopped_by_recovery:pod-1"] = "stopped"

    assert await docker_service.recover_parked_pod_container(**kwargs) is False

    assert docker_service.redis_service.marks == {"stopped_by_recovery:pod-1": "stopped"}
    start.assert_awaited_once()


@pytest.mark.asyncio
async def test_recover_parked_stops_the_container_when_cancelled_mid_start(docker_service, monkeypatch):
    kwargs, ssh_client, _start, stop, _repair = _parked_recovery(
        docker_service, monkeypatch, "c0ffee pod_pod-1__prev\n", start=AsyncMock(side_effect=asyncio.CancelledError)
    )

    with pytest.raises(asyncio.CancelledError):
        await docker_service.recover_parked_pod_container(**kwargs)

    stop.assert_awaited_once()
    assert _renames(ssh_client)[-1] == "/usr/bin/docker rename c0ffee pod_pod-1__prev"


@pytest.mark.asyncio
async def test_recover_parked_finishes_parking_again_when_cancelled_during_the_cleanup(docker_service, monkeypatch):
    # the recovery deadline firing while the failed start's stop is still running must not leave
    # the pod up under its name
    kwargs, ssh_client, _start, _stop, _repair = _parked_recovery(
        docker_service, monkeypatch, "c0ffee pod_pod-1__prev\n", start=AsyncMock(side_effect=RuntimeError("remount"))
    )
    stop_entered, allow_stop_to_finish = asyncio.Event(), asyncio.Event()

    async def slow_stop(*_args):
        stop_entered.set()
        await allow_stop_to_finish.wait()
        return True

    monkeypatch.setattr(docker_service, "_stop_half_recovered_container", slow_stop)
    task = asyncio.create_task(docker_service.recover_parked_pod_container(**kwargs))
    await stop_entered.wait()
    task.cancel()
    allow_stop_to_finish.set()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert _renames(ssh_client)[-1] == "/usr/bin/docker rename c0ffee pod_pod-1__prev"


@pytest.mark.parametrize(
    "rename_error",
    [
        pytest.param(TimeoutError(), id="rename_applied_reply_timed_out"),
        pytest.param(asyncio.CancelledError(), id="rename_applied_then_cancelled"),
    ],
)
@pytest.mark.asyncio
async def test_recover_parked_keeps_the_container_parked_when_the_rename_reply_is_lost(
    docker_service, monkeypatch, rename_error
):
    kwargs, ssh_client, start, _stop, _repair = _parked_recovery(
        docker_service, monkeypatch, "c0ffee pod_pod-1__prev\n"
    )
    host = {"name": "pod_pod-1__prev", "fail_rename": True}

    async def run(command, *_args, **_kwargs):
        if "docker ps" in command:
            return _make_ssh_command_result(stdout=f"c0ffee {host['name']}\n")
        if "docker inspect" in command:
            return _make_ssh_command_result(stdout="/workspace\n")
        if command.startswith("/usr/bin/docker rename c0ffee "):
            host["name"] = command.rsplit(" ", 1)[1]  # docker applies it, the reply never comes back
            if host.pop("fail_rename", False):
                raise rename_error
        return _make_ssh_command_result()

    ssh_client.run.side_effect = run

    if isinstance(rename_error, asyncio.CancelledError):
        with pytest.raises(asyncio.CancelledError):
            await docker_service.recover_parked_pod_container(**kwargs)
    else:
        assert await docker_service.recover_parked_pod_container(**kwargs) is False
    assert host["name"] == "pod_pod-1__prev"
    start.assert_not_awaited()

    # the next cycle finds it parked and recovers it
    assert await docker_service.recover_parked_pod_container(**kwargs) is True
    assert host["name"] == "pod_pod-1"


@pytest.mark.asyncio
async def test_a_failed_rename_back_is_still_judged_down(docker_service, monkeypatch):
    # the mark written before the rename makes the pod restartable, but stopped nothing: the absent
    # pod is still a failure, on this cycle and on the next one
    from helpers import build_services, make_context
    from services.task.checks.rented_machine import TenantEnforcementCheck
    from services.task.messages import TenantEnforcementMessages as Msg

    kwargs, ssh_client, start, stop, _ = _parked_recovery(docker_service, monkeypatch, "c0ffee pod_pod-1__prev\n")

    async def run(command, *_args, **_kwargs):
        if "docker ps" in command:
            return _make_ssh_command_result(stdout="c0ffee pod_pod-1__prev\n")
        if "docker inspect" in command:
            return _make_ssh_command_result(stdout="/workspace\n")
        if "docker rename" in command:
            return _make_ssh_command_result(exit_status=1, stderr="rename failed")
        return _make_ssh_command_result()

    ssh_client.run.side_effect = run
    redis = docker_service.redis_service
    redis.get = AsyncMock(side_effect=lambda key: redis.marks.get(key))
    for _cycle in range(2):
        assert not await docker_service.recover_parked_pod_container(**kwargs)
        start.assert_not_awaited()
        stop.assert_not_awaited()
        ctx = make_context(services=build_services(redis=redis))
        outcome = await TenantEnforcementCheck(recover_stale_pods=False)._recover_downed_pod(
            ctx=ctx,
            container_name="pod_pod-1",
            pod_id="pod-1",
            pod_status=None,
            diagnostics={"container_missing": True},
            local_volume_path="/workspace",
            extra={},
        )
        assert outcome.failure is not None
        assert outcome.failure.event.reason_code == Msg.POD_NOT_RUNNING.reason


@pytest.mark.asyncio
async def test_recover_parked_starts_next_cycle_a_pod_whose_rename_reply_and_cleanup_were_lost(
    docker_service, monkeypatch
):
    # the rename applied, then the SSH transport died: its reply and the park-again are both lost,
    # leaving the pod stopped under its own name
    kwargs, ssh_client, start, _stop, _repair = _parked_recovery(docker_service, monkeypatch, "")
    marks = docker_service.redis_service.marks
    host = {"name": "pod_pod-1__prev", "dead": False}

    async def run(command, *_args, **_kwargs):
        if host["dead"]:
            raise asyncssh.ConnectionLost("connection lost")
        if "docker ps" in command:
            return _make_ssh_command_result(stdout=f"c0ffee {host['name']}\n")
        if "docker inspect" in command:
            return _make_ssh_command_result(stdout="/workspace\n")
        if command.startswith("/usr/bin/docker rename c0ffee "):
            host["name"] = command.rsplit(" ", 1)[1]
            host["dead"] = True
            raise asyncssh.ConnectionLost("connection lost")
        return _make_ssh_command_result()

    ssh_client.run.side_effect = run

    with pytest.raises(asyncssh.ConnectionLost):
        await docker_service.recover_parked_pod_container(**kwargs)
    assert host["name"] == "pod_pod-1"
    assert marks == {"stopped_by_recovery:pod-1": "renaming"}  # written before the rename
    start.assert_not_awaited()

    # next cycle, new connection: the mark makes the stopped pod_<id> ours to start
    host["dead"] = False
    renames_before = len(_renames(ssh_client))
    assert await docker_service.recover_parked_pod_container(**kwargs, start_stopped=True) is True
    assert len(_renames(ssh_client)) == renames_before  # already under its name
    assert host["name"] == "pod_pod-1"
    start.assert_awaited_once()
    assert marks == {}

    # unmarked, a stopped pod_<id> is someone else's: never started
    assert await docker_service.recover_parked_pod_container(**kwargs) is False
    start.assert_awaited_once()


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


@pytest.mark.parametrize(
    "mark_error, stop_reply_error, expected_name",
    [
        pytest.param(None, None, "pod_pod-1", id="marked_keeps_its_name"),
        pytest.param(ConnectionError("temporary Redis failure"), None, "pod_pod-1__stopped", id="failed_mark_parks_it"),
        pytest.param("hang", None, "pod_pod-1__stopped", id="stalled_mark_parks_it"),
        pytest.param(
            ConnectionError("temporary Redis failure"),
            ConnectionError("SSH lost after the stop"),
            "pod_pod-1__stopped",
            id="failed_mark_and_stop_reply_lost_still_parked",
        ),
        pytest.param(None, ConnectionError("SSH lost after the stop"), "pod_pod-1", id="stop_applied_reply_lost"),
        pytest.param(None, TimeoutError(), "pod_pod-1", id="stop_applied_reply_timed_out"),
        pytest.param(None, "nonzero", "pod_pod-1", id="docker_refused_the_stop"),
        pytest.param(None, "signalled", "pod_pod-1", id="nonzero_exit_but_stopped"),
        pytest.param(None, "signalled_inspect_fails", "pod_pod-1", id="nonzero_exit_inspect_fails"),
        pytest.param(None, "signalled_still_stopping", "pod_pod-1", id="signalled_cli_shutdown_pending"),
    ],
)
@pytest.mark.asyncio
async def test_mark_and_stop_unmounted_pod_leaves_a_retry_anchor(
    docker_service, monkeypatch, mark_error, stop_reply_error, expected_name
):
    # marked before the stop, so a stop whose reply is lost still leaves the mark; without a written
    # mark the pod is parked, which the next cycle's rename-back finds by itself
    host = {"name": "pod_pod-1", "running": True}
    marks: dict[str, str] = {}

    async def run(command, *_args, **_kwargs):
        if command == f"/usr/bin/docker stop {host['name']}":
            if stop_reply_error == "nonzero":
                return _make_ssh_command_result(exit_status=1)
            if stop_reply_error == "signalled_still_stopping":
                return _make_ssh_command_result(exit_status=-1)
            host["running"] = False
            if stop_reply_error in ("signalled", "signalled_inspect_fails"):
                return _make_ssh_command_result(exit_status=137)  # the CLI was killed after the stop applied
            if stop_reply_error:
                raise stop_reply_error
        elif command == f"/usr/bin/docker inspect -f '{{{{.State.Running}}}}' {host['name']}":
            if stop_reply_error == "signalled_inspect_fails":
                raise ConnectionError("SSH lost")
            return _make_ssh_command_result(stdout=f"{str(host['running']).lower()}\n")
        elif command.startswith("/usr/bin/docker rename pod_pod-1 "):
            assert host["running"]  # parked before the stop, never after
            host["name"] = command.rsplit(" ", 1)[1]
        else:
            return _make_ssh_command_result(exit_status=1)
        return _make_ssh_command_result()

    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(side_effect=run)

    async def set_mark(key, value, ex=None):
        assert ex is None  # no expiry: the only evidence the stop was ours
        if mark_error == "hang":
            await asyncio.Event().wait()
        if mark_error:
            raise mark_error
        marks[key] = value

    docker_service.redis_service.set = AsyncMock(side_effect=set_mark)
    docker_service.redis_service.delete = AsyncMock(side_effect=lambda key: marks.pop(key, None))
    monkeypatch.setattr(docker_service_module, "_STOPPED_BY_RECOVERY_MARK_TIMEOUT_SEC", 0.01)

    assert await docker_service._mark_and_stop_unmounted_pod(ssh_client, "pod_pod-1", "pod-1") is (
        stop_reply_error in (None, "signalled")
    )
    if stop_reply_error == "signalled_still_stopping":
        host["running"] = False  # the shutdown completes after the recovery returned

    # only a container verifiably still running is a refused stop
    refused = stop_reply_error == "nonzero"
    assert host["running"] is refused
    assert host["name"] == expected_name
    # a refused stop leaves the pod running, so its mark goes: a later provider stop is never ours to undo
    assert marks == ({} if mark_error or refused else {"stopped_by_recovery:pod-1": "stopped"})
    # the park without a mark is recorded in this process: the name alone attributes nothing
    assert ("pod-1" in docker_service_module._UNMARKED_RECOVERY_STOPS) is (expected_name == "pod_pod-1__stopped")
    docker_service_module._UNMARKED_RECOVERY_STOPS.discard("pod-1")
    # the check reads the stop's outcome: only a confirmed stop is deferred as ours
    expected_outcome = "stopped" if stop_reply_error in (None, "signalled") else "failed" if refused else "unknown"
    assert await docker_service.unmounted_stop_outcome("pod-1") == expected_outcome
    # a mark that could not be written is retried in the background, so the attribution outlives a restart
    retry = docker_service_module._RECOVERY_MARK_CLEANUPS.pop("pod-1", None)
    assert (retry is not None) is bool(mark_error)
    if retry:
        retry.cancel()


@pytest.mark.asyncio
async def test_a_failed_stop_mark_is_written_in_the_background_once_redis_is_back(docker_service, monkeypatch):
    marks: dict[str, str] = {}
    redis_up = False

    async def set_mark(key, value, ex=None):
        if not redis_up:
            raise ConnectionError("Redis down")
        marks[key] = value

    docker_service.redis_service.set = AsyncMock(side_effect=set_mark)
    monkeypatch.setattr(docker_service_module, "_STOPPED_BY_RECOVERY_WRITE_RETRY_SEC", 0)
    monkeypatch.setattr(docker_service, "_park_by_id", AsyncMock(return_value=True))
    monkeypatch.setattr(docker_service, "_stop_outcome", AsyncMock(return_value="stopped"))

    assert await docker_service._mark_and_stop_unmounted_pod(AsyncMock(), "pod_pod-1", "pod-1") is True
    redis_up = True
    await asyncio.gather(*docker_service_module._RECOVERY_MARK_CLEANUPS.values())
    assert marks == {"stopped_by_recovery:pod-1": "stopped"}
    docker_service_module._UNMARKED_RECOVERY_STOPS.discard("pod-1")
    docker_service_module._UNMOUNTED_STOP_OUTCOMES.pop("pod-1", None)


@pytest.mark.asyncio
async def test_a_pod_seen_running_drops_a_pending_stop_mark_write(docker_service, monkeypatch):
    # lio#1827 review: a stop mark landing after the provider restored the pod would excuse a later provider stop
    marks: dict[str, str] = {}
    redis_up = False

    async def set_mark(key, value, ex=None):
        if not redis_up:
            raise ConnectionError("Redis down")
        marks[key] = value

    docker_service.redis_service.set = AsyncMock(side_effect=set_mark)
    monkeypatch.setattr(docker_service_module, "_STOPPED_BY_RECOVERY_WRITE_RETRY_SEC", 0.05)
    monkeypatch.setattr(docker_service, "_park_by_id", AsyncMock(return_value=True))
    monkeypatch.setattr(docker_service, "_stop_outcome", AsyncMock(return_value="stopped"))
    assert await docker_service._mark_and_stop_unmounted_pod(AsyncMock(), "pod_pod-1", "pod-1") is True
    task = docker_service_module._RECOVERY_MARK_CLEANUPS["pod-1"]

    await docker_service.forget_recovery_stop("pod-1")
    redis_up = True
    with contextlib.suppress(asyncio.CancelledError):
        await task

    assert marks == {}
    assert "pod-1" not in docker_service_module._UNMARKED_RECOVERY_STOPS
    docker_service_module._UNMOUNTED_STOP_OUTCOMES.pop("pod-1", None)


@pytest.mark.asyncio
async def test_an_unmarked_park_survives_a_validator_restart_while_redis_is_down(
    docker_service, monkeypatch, unmarked_recovery_stop_db
):
    # lio#1827 review 4483463076 (F-26): the park record is written to the validator DB, so a restart before Redis
    # is back still attributes the stopped anchor to the validator; a pod seen running drops it there too
    docker_service.redis_service.set = AsyncMock(side_effect=ConnectionError("Redis down"))
    monkeypatch.setattr(docker_service_module, "_STOPPED_BY_RECOVERY_WRITE_RETRY_SEC", 60)
    monkeypatch.setattr(docker_service_module, "_UNMARKED_RECOVERY_STOPS", set())
    monkeypatch.setattr(docker_service, "_park_by_id", AsyncMock(return_value=True))
    monkeypatch.setattr(docker_service, "_stop_outcome", AsyncMock(return_value="stopped"))
    assert await docker_service._mark_and_stop_unmounted_pod(AsyncMock(), "pod_pod-1", "pod-1") is True
    docker_service_module._RECOVERY_MARK_CLEANUPS.pop("pod-1").cancel()
    docker_service_module._UNMOUNTED_STOP_OUTCOMES.pop("pod-1", None)
    assert unmarked_recovery_stop_db.pod_ids == {"pod-1"}

    # restart: the process's record and retry are gone, the DB row is not
    monkeypatch.setattr(docker_service_module, "_UNMARKED_RECOVERY_STOPS", set())
    monkeypatch.setattr(docker_service_module, "_UNMARKED_RECOVERY_STOPS_LOADED", False)
    ssh_client = AsyncMock()
    ssh_client.run.return_value = Mock(exit_status=0, stdout="false\n")
    assert await docker_service.unmarked_stop_parked(ssh_client, "pod_pod-1", "pod-1")
    assert await docker_service.recovery_stop_pending("pod-1")

    await docker_service.forget_recovery_stop("pod-1")
    assert unmarked_recovery_stop_db.pod_ids == set()
    assert not await docker_service.unmarked_stop_parked(ssh_client, "pod_pod-1", "pod-1")


@pytest.mark.asyncio
async def test_an_unmarked_park_by_container_id_keeps_its_record_after_the_stop(
    docker_service, monkeypatch, unmarked_recovery_stop_db
):
    # the recovery caller passes the recorded id: a successful park then stops by that id, and the record that
    # attributes the stop to the validator stays until the mark's retry lands
    docker_service.redis_service.set = AsyncMock(side_effect=ConnectionError("Redis down"))
    monkeypatch.setattr(docker_service_module, "_STOPPED_BY_RECOVERY_WRITE_RETRY_SEC", 60)
    monkeypatch.setattr(docker_service_module, "_UNMARKED_RECOVERY_STOPS", set())
    park = AsyncMock(return_value=True)
    stop = AsyncMock(return_value="stopped")
    monkeypatch.setattr(docker_service, "_park_by_id", park)
    monkeypatch.setattr(docker_service, "_stop_outcome", stop)

    assert await docker_service._mark_and_stop_unmounted_pod(
        AsyncMock(), "pod_pod-1", "pod-1", container_id="c0ffee"
    ) is True

    assert park.await_args.args[1] == "c0ffee"
    assert stop.await_args.args[1] == "c0ffee"
    assert "pod-1" in docker_service_module._UNMARKED_RECOVERY_STOPS
    assert unmarked_recovery_stop_db.pod_ids == {"pod-1"}
    assert "pod-1" in docker_service_module._RECOVERY_MARK_CLEANUPS
    await docker_service_module._cancel_recovery_mark_cleanup_and_wait("pod-1")
    docker_service_module._UNMOUNTED_STOP_OUTCOMES.pop("pod-1", None)


@pytest.mark.asyncio
async def test_an_unmarked_stop_with_both_stores_down_still_parks_and_stops(
    docker_service, monkeypatch, unmarked_recovery_stop_db
):
    # lio#1827 review 4484821331: never left taking the renter's writes unencrypted; with Redis and the validator DB
    # both down the park record is kept in this process and the mark is retried until Redis is back
    docker_service.redis_service.set = AsyncMock(side_effect=ConnectionError("Redis down"))
    monkeypatch.setattr(unmarked_recovery_stop_db, "add", AsyncMock(side_effect=ConnectionError("DB down")))
    monkeypatch.setattr(docker_service_module, "_UNMARKED_RECOVERY_STOPS", set())
    park = AsyncMock(return_value=True)
    stop = AsyncMock(return_value="stopped")
    monkeypatch.setattr(docker_service, "_park_by_id", park)
    monkeypatch.setattr(docker_service, "_stop_outcome", stop)

    assert await docker_service._mark_and_stop_unmounted_pod(AsyncMock(), "pod_pod-1", "pod-1") is True

    park.assert_awaited_once()
    assert stop.await_args.args[1] == "pod_pod-1__stopped"
    assert "pod-1" in docker_service_module._UNMARKED_RECOVERY_STOPS
    assert "pod-1" in docker_service_module._RECOVERY_MARK_CLEANUPS
    await docker_service_module._cancel_recovery_mark_cleanup_and_wait("pod-1")
    docker_service_module._UNMOUNTED_STOP_OUTCOMES.pop("pod-1", None)


@pytest.mark.asyncio
async def test_a_failed_record_delete_stays_pending_until_it_lands(docker_service, monkeypatch, unmarked_recovery_stop_db):
    # lio#1827 review 4484261750: the record leaves memory only with its DB row, so the next healthy check retries
    monkeypatch.setattr(docker_service_module, "_UNMARKED_RECOVERY_STOPS", set())
    assert await docker_service_module._record_unmarked_recovery_stop("pod-1")
    remove = unmarked_recovery_stop_db.remove
    monkeypatch.setattr(unmarked_recovery_stop_db, "remove", AsyncMock(side_effect=ConnectionError("DB down")))

    await docker_service.forget_recovery_stop("pod-1")
    assert await docker_service.recovery_stop_pending("pod-1")

    monkeypatch.setattr(unmarked_recovery_stop_db, "remove", remove)
    await docker_service.forget_recovery_stop("pod-1")
    assert not await docker_service.recovery_stop_pending("pod-1")
    assert unmarked_recovery_stop_db.pod_ids == set()


@pytest.mark.asyncio
async def test_a_late_first_load_never_brings_back_a_dropped_record(docker_service, monkeypatch, unmarked_recovery_stop_db):
    # lio#1827 review 4484261739: load A reads {pod-1} and stalls; load B lands, pod-1 is dropped; A's old read is
    # then ignored
    unmarked_recovery_stop_db.pod_ids = {"pod-1"}
    monkeypatch.setattr(docker_service_module, "_UNMARKED_RECOVERY_STOPS", set())
    read_once = unmarked_recovery_stop_db.all_pod_ids
    a_read, a_may_return = asyncio.Event(), asyncio.Event()

    async def stalled_read() -> set[str]:
        snapshot = await read_once()
        a_read.set()
        await a_may_return.wait()
        return snapshot

    monkeypatch.setattr(unmarked_recovery_stop_db, "all_pod_ids", stalled_read)
    load_a = asyncio.create_task(docker_service_module._load_unmarked_recovery_stops())
    await a_read.wait()
    monkeypatch.setattr(unmarked_recovery_stop_db, "all_pod_ids", read_once)
    await docker_service_module._load_unmarked_recovery_stops()
    await docker_service.forget_recovery_stop("pod-1")
    a_may_return.set()
    await load_a

    assert not await docker_service.recovery_stop_pending("pod-1")

    # the same when the drop lands before any load did
    unmarked_recovery_stop_db.pod_ids = {"pod-2"}
    monkeypatch.setattr(docker_service_module, "_UNMARKED_RECOVERY_STOPS_LOADED", False)
    a_read.clear()
    a_may_return.clear()
    monkeypatch.setattr(unmarked_recovery_stop_db, "all_pod_ids", stalled_read)
    load_a = asyncio.create_task(docker_service_module._load_unmarked_recovery_stops())
    await a_read.wait()
    monkeypatch.setattr(unmarked_recovery_stop_db, "all_pod_ids", AsyncMock(side_effect=ConnectionError("DB down")))
    await docker_service_module._drop_unmarked_recovery_stop("pod-2")
    a_may_return.set()
    await load_a

    assert "pod-2" not in docker_service_module._UNMARKED_RECOVERY_STOPS
    assert unmarked_recovery_stop_db.pod_ids == set()


@pytest.mark.asyncio
async def test_forgetting_a_recovery_stop_waits_out_a_mark_write_under_way(docker_service, monkeypatch):
    # lio#1827 review (F-28): the cancelled retry is awaited, so a SET already sent ends before the caller's delete
    write_started, write_may_finish = asyncio.Event(), asyncio.Event()
    finished: list[str] = []

    async def write() -> bool:
        write_started.set()
        try:
            await write_may_finish.wait()
        finally:
            finished.append("write")
        return True

    monkeypatch.setattr(docker_service_module, "_STOPPED_BY_RECOVERY_CLEAR_RETRY_SEC", 0)
    docker_service_module._retry_recovery_mark_in_background("pod-1", write, "POD_RECOVERY_MARK_WRITE_FAILED")
    await write_started.wait()

    await docker_service.forget_recovery_stop("pod-1")

    assert finished == ["write"]
    assert "pod-1" not in docker_service_module._RECOVERY_MARK_CLEANUPS


@pytest.mark.asyncio
async def test_a_failed_mark_delete_is_retried_in_the_background(docker_service, monkeypatch):
    marks = {"stopped_by_recovery:pod-1": "1"}
    attempts = []

    async def delete(key):
        attempts.append(key)
        if len(attempts) < 3:
            raise ConnectionError("temporary Redis failure")
        marks.pop(key, None)

    docker_service.redis_service.delete = AsyncMock(side_effect=delete)
    monkeypatch.setattr(docker_service_module, "_STOPPED_BY_RECOVERY_CLEAR_RETRY_SEC", 0)

    await docker_service._clear_stopped_by_recovery("pod-1")
    assert marks  # the first delete failed; the caller is not held up
    await asyncio.gather(*docker_service_module._RECOVERY_MARK_CLEANUPS.values())
    assert marks == {} and len(attempts) == 3


@pytest.mark.asyncio
async def test_a_pending_mark_delete_retry_never_deletes_a_later_mark(docker_service, monkeypatch):
    # a remount's cleanup still retrying when a later recovery marks the same pod must not delete that mark
    marks = {"stopped_by_recovery:pod-1": "1"}
    redis_up = asyncio.Event()

    async def delete(key):
        if not redis_up.is_set():
            raise ConnectionError("Redis down")
        marks.pop(key, None)

    async def set_mark(key, value, ex=None):
        marks[key] = value

    docker_service.redis_service.delete = AsyncMock(side_effect=delete)
    docker_service.redis_service.set = AsyncMock(side_effect=set_mark)
    monkeypatch.setattr(docker_service_module, "_STOPPED_BY_RECOVERY_CLEAR_RETRY_SEC", 0)

    await docker_service._clear_stopped_by_recovery("pod-1")
    task = docker_service_module._RECOVERY_MARK_CLEANUPS["pod-1"]
    redis_up.set()
    await docker_service._mark_stopped_by_recovery("pod-1", "stopped")
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert marks == {"stopped_by_recovery:pod-1": "stopped"}
    assert "pod-1" not in docker_service_module._RECOVERY_MARK_CLEANUPS


@pytest.mark.asyncio
async def test_a_failed_mark_delete_is_retried_without_a_cap_until_a_restart_drops_it(docker_service, monkeypatch):
    # Redis stays down past any fixed attempt count: the retry backs off to its cap and keeps going; only a validator
    # restart (the task cancelled) leaves the mark, which the rented-machine check clears on a running pod
    marks = {"stopped_by_recovery:pod-1": "1"}
    docker_service.redis_service.delete = AsyncMock(side_effect=ConnectionError("Redis down"))
    delays = []
    twenty_retries = asyncio.Event()
    real_sleep = asyncio.sleep

    async def sleep(delay):
        delays.append(delay)
        if len(delays) == 20:
            twenty_retries.set()
        await real_sleep(0)

    monkeypatch.setattr(docker_service_module.asyncio, "sleep", sleep)

    await docker_service._clear_stopped_by_recovery("pod-1")
    await twenty_retries.wait()
    (task,) = docker_service_module._RECOVERY_MARK_CLEANUPS.values()
    task.cancel()  # the validator restarts
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert delays[:5] == [30, 60, 120, 240, 300] and set(delays[4:]) == {300}
    assert marks == {"stopped_by_recovery:pod-1": "1"}


_GOCRYPTFS_MOUNT = "/lium-cipher /workspace fuse.gocryptfs rw,nosuid,nodev 0 0\n"


@pytest.mark.parametrize(
    "stdout, exit_status, expected_missing",
    [
        pytest.param("/lium-cipher\n\n----\noverlay / overlay rw 0 0\n", 0, True, id="encrypted_unmounted"),
        pytest.param("/lium-cipher\n\n----\n" + _GOCRYPTFS_MOUNT, 0, False, id="encrypted_mounted"),
        pytest.param("/workspace\n\n----\noverlay / overlay rw 0 0\n", 0, False, id="plain_volume"),
        pytest.param("", 1, False, id="probe_failed"),
        pytest.param(
            "/lium-cipher\n\n----\n/backup/cipher /backup/plain fuse.gocryptfs rw 0 0\n",
            0,
            True,
            id="unrelated_mount_does_not_cover_workspace",
        ),
        pytest.param(
            "/lium-cipher\n\n----\n/lium-cipher /wrong fuse.gocryptfs rw 0 0\n", 0, True, id="wrong_plaintext_destination"
        ),
    ],
)
@pytest.mark.asyncio
async def test_encrypted_volume_mount_missing(docker_service, stdout, exit_status, expected_missing):
    # ticket-0729: a hand `docker start` brought the pod up with /lium-cipher but no gocryptfs mount
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result(stdout=stdout, exit_status=exit_status))

    assert await docker_service.encrypted_volume_mount_missing(ssh_client, "pod_pod-1", "/workspace") is expected_missing
    # with the rental's path unknown, only a mount of its own cipher dir counts, at any destination
    assert await docker_service.encrypted_volume_mount_missing(ssh_client, "pod_pod-1", None) is (
        expected_missing and "/lium-cipher /wrong" not in stdout
    )


@pytest.mark.parametrize(
    "stat_result, expected_missing",
    [
        pytest.param(("", "stat: can't stat '/workspace': Transport endpoint is not connected", 1), True, id="dead"),
        pytest.param(("42\n", "", 0), False, id="live"),
        pytest.param(("", "Error response from daemon: timeout", 1), False, id="cannot_tell"),
    ],
)
@pytest.mark.asyncio
async def test_encrypted_volume_mount_missing_sees_a_listed_mount_whose_daemon_died(
    docker_service, stat_result, expected_missing
):
    # a dead daemon: /proc/mounts still lists the gocryptfs mount while the path answers ENOTCONN
    stdout, stderr, exit_status = stat_result
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(
        side_effect=[
            _make_ssh_command_result(stdout="/lium-cipher\n\n----\n" + _GOCRYPTFS_MOUNT, exit_status=0),
            SimpleNamespace(stdout=stdout, stderr=stderr, exit_status=exit_status),
        ]
    )
    assert await docker_service.encrypted_volume_mount_missing(ssh_client, "pod_pod-1", "/workspace") is expected_missing


@pytest.mark.parametrize(
    "running, pid, path, host_pids, expected_missing",
    [
        pytest.param("true", "0", "/root", True, True, id="restart_backoff"),
        pytest.param("true", "self", "/no/such/mount", True, True, id="up_unmounted"),
        pytest.param("true", "self", "/proc", True, False, id="up_mounted"),
        # DAH-9149: Docker still says running, so nothing else would ever bring this pod back
        pytest.param("true", "999999999", "/root", True, True, id="process_gone"),
        pytest.param("true", "exited", "/root", True, True, id="process_exited"),
        # without the host's pid namespace every pod's process looks gone
        pytest.param("true", "999999999", "/root", False, False, id="process_not_visible"),
        pytest.param("false", "0", "/root", True, False, id="stopped_meanwhile"),
    ],
)
@pytest.mark.asyncio
async def test_encrypted_volume_mount_missing_when_docker_refuses_the_exec(
    docker_service, tmp_path, request, running, pid, path, host_pids, expected_missing
):
    # a restarting container takes no exec, so its lost mount went unseen for days: the host's own view decides
    if pid == "exited":
        exited = subprocess.Popen(["true"])
        os.waitid(os.P_PID, exited.pid, os.WEXITED | os.WNOWAIT)  # it stays a zombie until the test ends
        request.addfinalizer(exited.wait)
        pid = str(exited.pid)
    docker = tmp_path / "docker"
    docker.write_text(
        "#!/bin/sh\ncase \"$*\" in\n"
        "exec*) echo 'Error response from daemon: Container is restarting' >&2; exit 1 ;;\n"
        f"*State.Running*) echo {running} ;;\n*State.Pid*) echo {pid} ;;\n*) printf '/lium-cipher\\n\\n' ;;\nesac\n"
    )
    docker.chmod(0o755)

    async def run(command, **_):
        done = subprocess.run(
            ["sh", "-c", command.replace("/usr/bin/docker", str(docker)).replace("pgrep -x dockerd", str(host_pids).lower())],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return _make_ssh_command_result(done.returncode, done.stdout, done.stderr)

    missing = await docker_service.encrypted_volume_mount_missing(SimpleNamespace(run=run), "pod_pod-1", path)
    assert missing is expected_missing


@pytest.mark.asyncio
async def test_an_unreadable_mount_of_a_running_process_is_unknown_and_logged(monkeypatch):
    # DAH-9149: never "unmounted", or an edit would bring a mounted pod back without its volume
    logged = Mock()
    monkeypatch.setattr(docker_service_module.logger, "warning", logged)
    swap = docker_service_module._EditSwap(Mock(), "pod_pod-1", {})
    swap.plaintext_path = "/root"
    host = f"docker() {{ echo {os.getpid()}; }}; pgrep() {{ :; }}; cat() {{ echo 'read failed' >&2; return 1; }}; "

    async def run(command, **_):
        done = subprocess.run(
            ["sh", "-c", host + command.replace("/usr/bin/docker", "docker")], capture_output=True, text=True, timeout=10
        )
        return _make_ssh_command_result(done.returncode, done.stdout, done.stderr)

    swap._run = run

    assert await swap._plaintext_mounted("pod_pod-1") is None
    extra = logged.call_args.args[0].extra
    assert extra["exit_status"] == 1 and "read failed" in extra["stderr"]


@pytest.mark.asyncio
async def test_recover_pod_repairs_then_starts_through_the_full_start_path(
    docker_service, monkeypatch
):
    repair_mountpoint = AsyncMock(return_value=True)
    monkeypatch.setattr(docker_service, "repair_stale_vloopback_mountpoint", repair_mountpoint)
    start_existing_container = AsyncMock()
    monkeypatch.setattr(docker_service, "start_existing_container", start_existing_container)
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr("services.docker_service.require_rental_docker_ssh_host_key", Mock())

    recovered = await _attempt_stale_mount_recovery(docker_service, _STALE_MOUNT_ERROR)

    assert recovered is True
    assert repair_mountpoint.await_args.args[1] == "volume_pod-1"
    start_kwargs = start_existing_container.await_args.kwargs
    assert start_kwargs["container_name"] == "pod_pod-1"
    assert start_kwargs["pod_id"] == "pod-1"
    # recovery does not know the pod's plaintext path, and an unencrypted pod does not need one
    assert start_kwargs["local_volume_path"] is None


@pytest.mark.parametrize(
    "status, expected_recovered",
    [
        # restarting keeps True so the caller's `docker ps` re-read decides the verdict as before
        pytest.param("restarting", True, id="crash_loop_keeps_todays_verdict"),
        pytest.param("exited", False, id="start_did_not_stick"),
    ],
)
@pytest.mark.asyncio
async def test_recover_pod_logs_a_start_that_did_not_stick_with_its_exit_code(
    docker_service, monkeypatch, caplog, status, expected_recovered
):
    # pod da05c116 (30 Oct): the repaired container came back restarting with exit 126, yet the
    # recovery logged POD_STALE_MOUNT_RECOVERED and no exit code anywhere
    state = {"Status": status, "ExitCode": 126, "OOMKilled": False, "Error": ""}
    ssh_client = _recovery_ssh_client()
    plain_run = ssh_client.run.side_effect

    async def run(command, *args, **kwargs):
        if "{{json .State}}" in command:
            return _make_ssh_command_result(stdout=json.dumps(state))
        if "docker logs" in command:
            return _make_ssh_command_result(stdout="exec /entrypoint.sh: permission denied\n")
        return await plain_run(command, *args, **kwargs)

    ssh_client.run = AsyncMock(side_effect=run)
    monkeypatch.setattr(docker_service, "repair_stale_vloopback_mountpoint", AsyncMock(return_value=True))
    monkeypatch.setattr(docker_service, "start_existing_container", AsyncMock())
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr("services.docker_service.require_rental_docker_ssh_host_key", Mock())

    with caplog.at_level(logging.INFO, logger="services.docker_service"):
        recovered = await _attempt_stale_mount_recovery(docker_service, _STALE_MOUNT_ERROR, ssh_client)

    assert recovered is expected_recovered
    events = [str(record.msg) for record in caplog.records]
    assert "POD_STALE_MOUNT_RECOVERED" not in events
    [record] = [r for r in caplog.records if str(r.msg) == "POD_STALE_MOUNT_RECOVERY_NOT_RUNNING"]
    assert record.msg.extra["container_status"] == status
    assert record.msg.extra["container_exit_code"] == 126
    assert "permission denied" in record.msg.extra["container_logs_tail"]


@pytest.mark.parametrize(
    "local_volume_path",
    [
        pytest.param(None, id="path_absent"),
        pytest.param("", id="path_empty_string"),
    ],
)
@pytest.mark.asyncio
async def test_recover_pod_declines_an_encrypted_volume_without_a_plaintext_path(
    docker_service, monkeypatch, local_volume_path
):
    # the plaintext path of an encrypted volume is recorded nowhere on the host, and remounting
    # gocryptfs at the /root default would write a custom path out in the clear
    repair_mountpoint = AsyncMock(return_value=True)
    monkeypatch.setattr(docker_service, "repair_stale_vloopback_mountpoint", repair_mountpoint)
    start_existing_container = AsyncMock()
    monkeypatch.setattr(docker_service, "start_existing_container", start_existing_container)
    ssh_client = _recovery_ssh_client(mount_destinations="/lium-cipher\n/mnt\n")

    recovered = await _attempt_stale_mount_recovery(
        docker_service, _STALE_MOUNT_ERROR, ssh_client, local_volume_path
    )

    assert recovered is False
    repair_mountpoint.assert_not_awaited()
    start_existing_container.assert_not_awaited()


@pytest.mark.asyncio
async def test_recover_pod_declines_an_encrypted_volume_without_the_master_secret(
    docker_service, monkeypatch
):
    # the passphrase is derived from VOLUME_MASTER_SECRET; without it the remount can only fail
    # after the container is already up, leaving the pod flapping once a cycle
    monkeypatch.setattr(docker_service_module.settings, "VOLUME_MASTER_SECRET", None)
    repair_mountpoint = AsyncMock(return_value=True)
    monkeypatch.setattr(docker_service, "repair_stale_vloopback_mountpoint", repair_mountpoint)
    start_existing_container = AsyncMock()
    monkeypatch.setattr(docker_service, "start_existing_container", start_existing_container)
    ssh_client = _recovery_ssh_client(mount_destinations="/lium-cipher\n/mnt\n")

    recovered = await _attempt_stale_mount_recovery(
        docker_service, _STALE_MOUNT_ERROR, ssh_client, "/workspace"
    )

    assert recovered is False
    repair_mountpoint.assert_not_awaited()
    start_existing_container.assert_not_awaited()


@pytest.mark.asyncio
async def test_recover_pod_remounts_an_encrypted_volume_at_the_path_the_backend_supplied(
    docker_service, monkeypatch
):
    # DAH-2545: with the plaintext path in hand the encrypted pod is recoverable, and the path is
    # handed on untouched — a guessed one would write the customer's data out in the clear
    monkeypatch.setattr(
        docker_service_module.settings,
        "VOLUME_MASTER_SECRET",
        "test-master-secret-32-chars-long!!",
    )
    repair_mountpoint = AsyncMock(return_value=True)
    monkeypatch.setattr(docker_service, "repair_stale_vloopback_mountpoint", repair_mountpoint)
    ssh_client = _recovery_ssh_client(mount_destinations="/lium-cipher\n/mnt\n")
    start_existing_container = AsyncMock()
    monkeypatch.setattr(docker_service, "start_existing_container", start_existing_container)
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr("services.docker_service.require_rental_docker_ssh_host_key", Mock())

    recovered = await _attempt_stale_mount_recovery(
        docker_service, _STALE_MOUNT_ERROR, ssh_client, "/workspace"
    )

    assert recovered is True
    assert start_existing_container.await_args.kwargs["local_volume_path"] == "/workspace"


@pytest.mark.asyncio
async def test_recover_pod_keeps_the_exit_code_when_the_encrypted_remount_hits_a_crash_loop(
    docker_service, monkeypatch, caplog
):
    # review on #1973: an encrypted pod whose entrypoint exits 126 at once fails the remount's
    # `docker exec` (container restarting), and the stop in the failure branch used to run before
    # anything read the exit code. Drives the real start_existing_container and remount.
    monkeypatch.setattr(
        docker_service_module.settings,
        "VOLUME_MASTER_SECRET",
        "test-master-secret-32-chars-long!!",
    )
    state = {"Status": "restarting", "ExitCode": 126, "OOMKilled": False, "Error": ""}
    ssh_client = _recovery_ssh_client(mount_destinations="/lium-cipher\n/mnt\n")
    plain_run = ssh_client.run.side_effect
    commands: list[str] = []

    async def run(command, *args, **kwargs):
        commands.append(command)
        if "docker exec" in command:
            return _make_ssh_command_result(
                exit_status=1,
                stderr="Error response from daemon: Container abc is restarting, wait until the container is running",
            )
        if "{{json .State}}" in command:
            return _make_ssh_command_result(stdout=json.dumps(state))
        if "docker logs" in command:
            return _make_ssh_command_result(stdout="exec /entrypoint.sh: permission denied\n")
        return await plain_run(command, *args, **kwargs)

    ssh_client.run = AsyncMock(side_effect=run)
    ssh_client.create_process = create_process_answering_through(ssh_client.run)  # the host-bounded volume setup
    monkeypatch.setattr(docker_service, "repair_stale_vloopback_mountpoint", AsyncMock(return_value=True))
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr(docker_service, "stream_log", AsyncMock())
    monkeypatch.setattr("services.docker_service.require_rental_docker_ssh_host_key", Mock())
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(return_value=DummySSHConnectionManager(ssh_client)),
    )
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock())
    monkeypatch.setattr("services.node_host.public_host_sock", AsyncMock(return_value={}))
    docker_service.rental_docker_client_factory.client.mount_source_for_destination = AsyncMock(
        return_value="volume_pod-1"
    )

    with caplog.at_level(logging.INFO, logger="services.docker_service"):
        recovered = await _attempt_stale_mount_recovery(
            docker_service, _STALE_MOUNT_ERROR, ssh_client, "/workspace"
        )

    assert recovered is False
    [record] = [r for r in caplog.records if str(r.msg) == "POD_STALE_MOUNT_RECOVERY_START_FAILED"]
    assert record.msg.extra["container_exit_code"] == 126
    assert record.msg.extra["container_status"] == "restarting"
    assert "permission denied" in record.msg.extra["container_logs_tail"]
    assert "is restarting" in record.msg.extra["error"]
    assert record.msg.extra["container_stopped"] is True
    state_read = next(i for i, c in enumerate(commands) if "{{json .State}}" in c)
    stop = next(i for i, c in enumerate(commands) if "docker stop pod_pod-1" in c)
    assert state_read < stop


@pytest.mark.asyncio
async def test_recover_pod_keeps_the_crash_state_when_the_log_read_hangs(
    docker_service, monkeypatch, caplog
):
    # review F-4 on #1973: inspect answered "exited 126", then `docker logs` hung; the timeout used
    # to discard the state and the recovery logged POD_STALE_MOUNT_RECOVERED and returned True
    monkeypatch.setattr(docker_service_module, "_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC", 0.05)
    state = {"Status": "exited", "ExitCode": 126, "OOMKilled": False, "Error": ""}
    ssh_client = _recovery_ssh_client()
    plain_run = ssh_client.run.side_effect

    async def run(command, *args, **kwargs):
        if "{{json .State}}" in command:
            return _make_ssh_command_result(stdout=json.dumps(state))
        if "docker logs" in command:
            await asyncio.sleep(10)
        return await plain_run(command, *args, **kwargs)

    ssh_client.run = AsyncMock(side_effect=run)
    monkeypatch.setattr(docker_service, "repair_stale_vloopback_mountpoint", AsyncMock(return_value=True))
    monkeypatch.setattr(docker_service, "start_existing_container", AsyncMock())
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr("services.docker_service.require_rental_docker_ssh_host_key", Mock())

    with caplog.at_level(logging.INFO, logger="services.docker_service"):
        recovered = await _attempt_stale_mount_recovery(docker_service, _STALE_MOUNT_ERROR, ssh_client)

    assert recovered is False
    assert "POD_STALE_MOUNT_RECOVERED" not in [str(r.msg) for r in caplog.records]
    [record] = [r for r in caplog.records if str(r.msg) == "POD_STALE_MOUNT_RECOVERY_NOT_RUNNING"]
    assert record.msg.extra["container_status"] == "exited"
    assert record.msg.extra["container_exit_code"] == 126
    assert record.msg.extra["diagnostics_capture_error"] == "diagnostics timed out"


@pytest.mark.asyncio
async def test_recover_pod_still_stops_the_container_when_diagnostics_hang(
    docker_service, monkeypatch, caplog
):
    monkeypatch.setattr(docker_service_module, "_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC", 0.01)
    ssh_client = _recovery_ssh_client()
    plain_run = ssh_client.run.side_effect

    async def run(command, *args, **kwargs):
        if "{{json .State}}" in command:
            await asyncio.sleep(10)
        return await plain_run(command, *args, **kwargs)

    ssh_client.run = AsyncMock(side_effect=run)
    monkeypatch.setattr(docker_service, "repair_stale_vloopback_mountpoint", AsyncMock(return_value=True))
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr("services.docker_service.require_rental_docker_ssh_host_key", Mock())
    monkeypatch.setattr(
        docker_service, "start_existing_container", AsyncMock(side_effect=RuntimeError("remount failed"))
    )

    with caplog.at_level(logging.INFO, logger="services.docker_service"):
        recovered = await _attempt_stale_mount_recovery(docker_service, _STALE_MOUNT_ERROR, ssh_client)

    assert recovered is False
    assert "docker stop pod_pod-1" in ssh_client.run.await_args.args[0]
    [record] = [r for r in caplog.records if str(r.msg) == "POD_STALE_MOUNT_RECOVERY_START_FAILED"]
    assert record.msg.extra["diagnostics_capture_error"] == "diagnostics timed out"


@pytest.mark.parametrize(
    "local_volume_path",
    [
        pytest.param("/lium-cipher", id="the_ciphertext_mount_itself"),
        pytest.param("/lium-cipher/data", id="inside_the_ciphertext_mount"),
        pytest.param("/workspace/../../etc", id="path_escaping_upwards"),
        pytest.param("/..", id="nothing_but_a_parent_segment"),
        pytest.param("/workspace/./data", id="unnormalised"),
        pytest.param("relative/path", id="not_absolute"),
        pytest.param("/", id="root"),
        pytest.param("/work space", id="whitespace"),
    ],
)
@pytest.mark.asyncio
async def test_recover_pod_declines_an_unusable_plaintext_path(
    docker_service, monkeypatch, local_volume_path
):
    # the path is a customer-authored template field and the backend accepts anything with a
    # leading slash, so this gate is the only thing keeping a traversal out of the mount command.
    # Asserted on the gate directly as well as on the outcome: the outcome alone would stay green
    # for any of the other reasons recovery can decline.
    monkeypatch.setattr(
        docker_service_module.settings,
        "VOLUME_MASTER_SECRET",
        "test-master-secret-32-chars-long!!",
    )
    start_existing_container = AsyncMock()
    monkeypatch.setattr(docker_service, "start_existing_container", start_existing_container)
    ssh_client = _recovery_ssh_client(mount_destinations="/lium-cipher\n/mnt\n")

    assert docker_service_module._can_remount_encrypted_volume(local_volume_path) is False

    recovered = await _attempt_stale_mount_recovery(
        docker_service, _STALE_MOUNT_ERROR, ssh_client, local_volume_path
    )

    assert recovered is False
    start_existing_container.assert_not_awaited()


@pytest.mark.parametrize(
    "local_volume_path",
    [
        pytest.param("/root", id="the_default"),
        pytest.param("/workspace/data", id="nested"),
        pytest.param("/data.v2/my-vol_1", id="punctuation_that_is_still_a_plain_name"),
    ],
)
def test_a_plain_absolute_plaintext_path_is_accepted(monkeypatch, local_volume_path):
    monkeypatch.setattr(
        docker_service_module.settings,
        "VOLUME_MASTER_SECRET",
        "test-master-secret-32-chars-long!!",
    )

    assert docker_service_module._can_remount_encrypted_volume(local_volume_path) is True


@pytest.mark.asyncio
async def test_recover_pod_declines_when_the_volume_state_cannot_be_read(
    docker_service, monkeypatch
):
    # an inspect that does not answer leaves us unable to tell an encrypted pod from a plain one:
    # starting it on the strength of a path we cannot match to a volume is not safe
    monkeypatch.setattr(
        docker_service_module.settings,
        "VOLUME_MASTER_SECRET",
        "test-master-secret-32-chars-long!!",
    )
    start_existing_container = AsyncMock()
    monkeypatch.setattr(docker_service, "start_existing_container", start_existing_container)
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result(stdout="", exit_status=1))

    recovered = await _attempt_stale_mount_recovery(
        docker_service, _STALE_MOUNT_ERROR, ssh_client, "/workspace"
    )

    assert recovered is False
    start_existing_container.assert_not_awaited()


@pytest.mark.asyncio
async def test_recover_pod_stops_the_container_when_the_start_is_cancelled(
    docker_service, monkeypatch
):
    # the check runs under an outer timeout, so cancellation can land after `docker start` but
    # before gocryptfs is remounted, leaving the customer a running pod whose plaintext path is an
    # ordinary container dir writing to the miner's disk. The stop has to survive the cancellation.
    monkeypatch.setattr(
        docker_service_module.settings,
        "VOLUME_MASTER_SECRET",
        "test-master-secret-32-chars-long!!",
    )
    monkeypatch.setattr(
        docker_service, "repair_stale_vloopback_mountpoint", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr("services.docker_service.require_rental_docker_ssh_host_key", Mock())
    monkeypatch.setattr(
        docker_service,
        "start_existing_container",
        AsyncMock(side_effect=asyncio.CancelledError()),
    )
    ssh_client = _recovery_ssh_client(mount_destinations="/lium-cipher\n/mnt\n")

    with pytest.raises(asyncio.CancelledError):
        await _attempt_stale_mount_recovery(
            docker_service, _STALE_MOUNT_ERROR, ssh_client, "/workspace"
        )

    assert any(
        call.args[0] == "/usr/bin/docker stop pod_pod-1"
        for call in ssh_client.run.await_args_list
    )


def test_gocryptfs_script_refuses_to_reinitialise_on_recovery():
    # a missing gocryptfs.conf on an existing rental means the ciphertext is gone; re-initialising
    # would hand the customer an empty volume and log the recovery as a success
    script = docker_service_module._build_gocryptfs_setup_and_mount_script(
        "/workspace",
        pad_hex="00",
        wrapped_hex="00",
        pad_var="_a",
        wrapped_var="_b",
        passfile_path="/tmp/pf",
        allow_init=False,
    )

    assert "gocryptfs -init" not in script
    assert "exit 1" in script


def test_gocryptfs_script_still_initialises_at_create_time():
    script = docker_service_module._build_gocryptfs_setup_and_mount_script(
        "/workspace",
        pad_hex="00",
        wrapped_hex="00",
        pad_var="_a",
        wrapped_var="_b",
        passfile_path="/tmp/pf",
    )

    assert 'gocryptfs -init "$_i" -scryptn 10 ' in script


def test_a_new_volume_is_initialised_beside_files_the_start_command_already_wrote(tmp_path):
    # -init on the volume itself failed the create: "Invalid cipherdir: directory /lium-cipher not empty"
    volume, bin_dir = tmp_path / "cipher", tmp_path / "bin"
    volume.mkdir()
    bin_dir.mkdir()
    (volume / "engine").write_text("the start command's")
    gocryptfs = bin_dir / "gocryptfs"  # as the real -init: only an empty folder, and both files into it
    gocryptfs.write_text(
        '#!/bin/sh\n[ -z "$(ls -A "$2")" ] || { echo "Invalid cipherdir: directory $2 not empty" >&2; exit 6; }\n'
        'touch "$2/gocryptfs.diriv" "$2/gocryptfs.conf"\n'
    )
    gocryptfs.chmod(0o755)
    init = docker_service_module._shell_branch_when_gocryptfs_config_missing(allow_init=True)

    result = subprocess.run(
        ["sh", "-ec", init.replace("/lium-cipher", str(volume))],
        env={"PATH": f"{bin_dir}:{os.environ['PATH']}", "_pf": "/dev/null"},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert sorted(os.listdir(volume)) == ["engine", "gocryptfs.conf", "gocryptfs.diriv"]


def test_gocryptfs_mount_keeps_the_page_cache_on_open():
    # without -kernel_cache each open() invalidates the file's page cache; on 6.8 that livelocked a host mid-backup
    script = docker_service_module._build_gocryptfs_setup_and_mount_script(
        "/workspace", pad_hex="00", wrapped_hex="00", pad_var="_a", wrapped_var="_b", passfile_path="/tmp/pf"
    )

    assert "-kernel_cache" in script


def test_gocryptfs_setup_script_creates_the_plain_model_cache_dir():
    script = _build_gocryptfs_setup_and_mount_script(
        "/workspace", pad_hex="00", wrapped_hex="00", pad_var="_a", wrapped_var="_b", passfile_path="/tmp/pf"
    )

    assert f"mkdir -p {_MODEL_CACHE_ROOT}" in script


def test_gocryptfs_setup_script_skips_the_plain_model_cache_dir_when_it_is_off():
    script = _build_gocryptfs_setup_and_mount_script(
        "/workspace",
        pad_hex="00",
        wrapped_hex="00",
        pad_var="_a",
        wrapped_var="_b",
        passfile_path="/tmp/pf",
        create_model_cache=False,
    )

    assert _MODEL_CACHE_ROOT not in script


def test_model_cache_targets_for_a_root_volume():
    assert _resolve_model_cache_targets("/root", home="/root") == [
        ("/root/.ollama/models/blobs", "ollama-blobs"),
        ("/root/.cache/huggingface/hub", "hf-hub"),
        ("/root/.cache/huggingface/xet", "hf-xet"),
    ]


def test_model_cache_targets_follow_the_lium1_hf_home_on_a_workspace_volume():
    assert _resolve_model_cache_targets(
        "/workspace", home="/root", hf_home="/workspace/hf"
    ) == [
        ("/workspace/hf/hub", "hf-hub"),
        ("/workspace/hf/xet", "hf-xet"),
    ]


def test_model_cache_targets_skip_a_cache_outside_the_encrypted_workspace():
    assert _resolve_model_cache_targets("/root", home="/root", hf_home="/workspace/hf") == [
        ("/root/.ollama/models/blobs", "ollama-blobs"),
    ]


def test_model_cache_targets_honour_custom_tool_paths_and_deduplicate():
    assert _resolve_model_cache_targets(
        "/root",
        home="/root",
        ollama_models="/root/models",
        hf_home="/root/hf",
        hf_hub_cache="/root/hf/cache",
        hf_xet_cache="/root/hf/cache",
    ) == [
        ("/root/models/blobs", "ollama-blobs"),
        ("/root/hf/cache", "hf-hub"),
    ]


def test_model_cache_targets_reject_relative_and_escaping_paths():
    assert _resolve_model_cache_targets(
        "/root",
        home="/root",
        ollama_models="models",
        hf_home="/tmp/hf",
        hf_hub_cache="/root/../etc/hub",
    ) == []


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


def test_model_cache_targets_skip_a_parent_holding_the_hf_home_and_token():
    assert _resolve_model_cache_targets(
        "/root",
        home="/root",
        hf_home="/root/data/hf",
        hf_hub_cache="/root/data",
        hf_token_path="/root/data/hf/token",
    ) == [
        ("/root/.ollama/models/blobs", "ollama-blobs"),
        ("/root/data/hf/xet", "hf-xet"),
    ]


def test_model_cache_targets_skip_a_cache_holding_a_custom_token_path():
    assert _resolve_model_cache_targets(
        "/root",
        home="/root",
        hf_hub_cache="/root/.cache/huggingface/hub",
        hf_token_path="/root/.cache/huggingface/hub/token",
    ) == [
        ("/root/.ollama/models/blobs", "ollama-blobs"),
        ("/root/.cache/huggingface/xet", "hf-xet"),
    ]


def test_model_cache_targets_cleanup_can_ignore_the_credential_guard():
    assert _resolve_model_cache_targets(
        "/root",
        home="/root",
        hf_hub_cache="/root/.cache/huggingface",
        protect_credentials=False,
    ) == [
        ("/root/.ollama/models/blobs", "ollama-blobs"),
        ("/root/.cache/huggingface", "hf-hub"),
        ("/root/.cache/huggingface/xet", "hf-xet"),
    ]


def test_model_cache_passthrough_links_new_and_empty_paths_and_skips_non_empty(tmp_path):
    plaintext = tmp_path / "root"
    cipher = tmp_path / "cipher"
    cache_root = cipher / "cache"
    (plaintext / ".cache/huggingface/xet").mkdir(parents=True)
    (plaintext / ".cache/huggingface/xet/keep").write_text("upload staging")
    targets = [
        (str(plaintext / ".ollama/models/blobs"), "ollama-blobs"),
        (str(plaintext / ".cache/huggingface/hub"), "hf-hub"),
        (str(plaintext / ".cache/huggingface/xet"), "hf-xet"),
    ]
    script = _build_model_cache_passthrough_script(
        str(plaintext), targets, image_user=f"{os.getuid()}:{os.getgid()}", cache_root=str(cache_root)
    )

    completed = subprocess.run(["sh", "-c", script], capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr

    blobs = plaintext / ".ollama/models/blobs"
    hub = plaintext / ".cache/huggingface/hub"
    xet = plaintext / ".cache/huggingface/xet"
    assert blobs.is_symlink() and os.readlink(blobs) == str(cache_root / "ollama-blobs")
    assert hub.is_symlink() and os.readlink(hub) == str(cache_root / "hf-hub")
    assert not xet.is_symlink() and (xet / "keep").read_text() == "upload staging"
    assert (cache_root / "ollama-blobs").is_dir()
    assert (cache_root / "hf-hub").is_dir()

    second = subprocess.run(["sh", "-c", script], capture_output=True, text=True, check=False)
    assert second.returncode == 0, second.stderr
    assert blobs.is_symlink() and os.readlink(blobs) == str(cache_root / "ollama-blobs")
    assert hub.is_symlink() and os.readlink(hub) == str(cache_root / "hf-hub")
    assert "kept" in second.stdout


def test_model_cache_passthrough_leaves_a_foreign_symlink_alone(tmp_path):
    plaintext = tmp_path / "root"
    target = plaintext / ".ollama/models/blobs"
    target.parent.mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    target.symlink_to(elsewhere)
    script = _build_model_cache_passthrough_script(
        str(plaintext),
        [(str(target), "ollama-blobs")],
        image_user=f"{os.getuid()}:{os.getgid()}",
        cache_root=str(tmp_path / "cipher/cache"),
    )

    completed = subprocess.run(["sh", "-c", script], capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
    assert target.is_symlink() and os.readlink(target) == str(elsewhere)
    assert "existing-link" in completed.stdout


def test_model_cache_passthrough_refuses_a_symlinked_parent(tmp_path):
    plaintext = tmp_path / "root"
    plaintext.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (plaintext / ".ollama").symlink_to(outside)
    target = plaintext / ".ollama/models/blobs"
    script = _build_model_cache_passthrough_script(
        str(plaintext),
        [(str(target), "ollama-blobs")],
        image_user=f"{os.getuid()}:{os.getgid()}",
        cache_root=str(tmp_path / "cipher/cache"),
    )

    completed = subprocess.run(["sh", "-c", script], capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
    assert not (outside / "models").exists()
    assert "symlink-parent" in completed.stdout


@pytest.mark.asyncio
async def test_setup_model_cache_passthrough_uses_the_image_users_paths(docker_service):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(
        side_effect=[
            _make_ssh_command_result(stdout="/root\n\n\n\n\n\n"),
            _make_ssh_command_result(
                stdout=(
                    "created /root/.ollama/models/blobs\n"
                    "created /root/.cache/huggingface/hub\n"
                    "created /root/.cache/huggingface/xet\n"
                )
            ),
        ]
    )

    await docker_service._setup_model_cache_passthrough(
        ssh_client=ssh_client,
        container_q="pod_test",
        plaintext_path="/root",
        image_user="root",
        log_tag="test",
        log_extra={},
    )

    commands = [call.args[0] for call in ssh_client.run.await_args_list]
    assert len(commands) == 2
    assert "printf" in commands[0]
    assert "HF_TOKEN_PATH" in commands[0]
    assert "link_cache" in commands[1]
    assert "/root/.ollama/models/blobs" in commands[1]
    assert "/root/.cache/huggingface/hub" in commands[1]
    assert "/root/.cache/huggingface/xet" in commands[1]
    assert all(
        call.kwargs["timeout"] == _MODEL_CACHE_COMMAND_TIMEOUT_SECONDS
        for call in ssh_client.run.await_args_list
    )


@pytest.mark.asyncio
async def test_setup_model_cache_passthrough_never_links_the_hf_home(docker_service):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(
        side_effect=[
            _make_ssh_command_result(
                stdout=(
                    "/root\n"
                    "/root/.ollama/models\n"
                    "/root/.cache/huggingface\n"
                    "/root/.cache/huggingface\n"
                    "/root/.cache/huggingface/xet\n"
                    "/root/.cache/huggingface/token\n"
                )
            ),
            _make_ssh_command_result(stdout="created /root/.ollama/models/blobs\n"),
        ]
    )

    await docker_service._setup_model_cache_passthrough(
        ssh_client=ssh_client,
        container_q="pod_test",
        plaintext_path="/root",
        image_user="root",
        log_tag="test",
        log_extra={},
    )

    script = ssh_client.run.await_args_list[1].args[0]
    assert "link_cache /root/.ollama/models/blobs /lium-cipher/" in script
    assert "link_cache /root/.cache/huggingface/xet /lium-cipher/" in script
    assert "link_cache /root/.cache/huggingface /lium-cipher/" not in script


@pytest.mark.asyncio
async def test_setup_model_cache_passthrough_probes_and_keeps_nonroot_links(docker_service):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(
        side_effect=[
            _make_ssh_command_result(stdout="/root\n\n\n\n\n"),
            _make_ssh_command_result(stdout="created /root/.ollama/models/blobs\n"),
            _make_ssh_command_result(exit_status=0),
        ]
    )

    await docker_service._setup_model_cache_passthrough(
        ssh_client=ssh_client,
        container_q="pod_test",
        plaintext_path="/root",
        image_user="1000:1000",
        log_tag="test",
        log_extra={},
    )

    commands = [call.args[0] for call in ssh_client.run.await_args_list]
    assert len(commands) == 3
    assert "/usr/bin/docker exec -u 1000:1000" in commands[2]
    assert "touch" in commands[2]
    assert all(
        call.kwargs["timeout"] == _MODEL_CACHE_COMMAND_TIMEOUT_SECONDS
        for call in ssh_client.run.await_args_list
    )


@pytest.mark.asyncio
async def test_setup_model_cache_passthrough_rolls_back_a_failed_nonroot_probe(docker_service):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(
        side_effect=[
            _make_ssh_command_result(stdout="/root\n\n\n\n\n"),
            _make_ssh_command_result(stdout="created /root/.ollama/models/blobs\n"),
            _make_ssh_command_result(exit_status=1),
            _make_ssh_command_result(exit_status=0),
        ]
    )

    await docker_service._setup_model_cache_passthrough(
        ssh_client=ssh_client,
        container_q="pod_test",
        plaintext_path="/root",
        image_user="1000:1000",
        log_tag="test",
        log_extra={},
    )

    commands = [call.args[0] for call in ssh_client.run.await_args_list]
    assert len(commands) == 4
    assert "rm -f /root/.ollama/models/blobs" in commands[3]
    assert all(
        call.kwargs["timeout"] == _MODEL_CACHE_COMMAND_TIMEOUT_SECONDS
        for call in ssh_client.run.await_args_list
    )


@pytest.mark.asyncio
async def test_setup_model_cache_passthrough_reads_the_image_user_when_not_given(docker_service):
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(
        side_effect=[
            _make_ssh_command_result(stdout="1000:1000\n"),
            _make_ssh_command_result(stdout="/root\n\n\n\n\n"),
            _make_ssh_command_result(stdout="created /root/.ollama/models/blobs\n"),
            _make_ssh_command_result(exit_status=0),
        ]
    )

    await docker_service._setup_model_cache_passthrough(
        ssh_client=ssh_client,
        container_q="pod_test",
        plaintext_path="/root",
        log_tag="test",
        log_extra={},
    )

    commands = [call.args[0] for call in ssh_client.run.await_args_list]
    assert "Config.User" in commands[0]
    assert "printf" in commands[1]
    assert "/usr/bin/docker exec -u 1000:1000" in commands[3]
    assert all(
        call.kwargs["timeout"] == _MODEL_CACHE_COMMAND_TIMEOUT_SECONDS
        for call in ssh_client.run.await_args_list
    )


@pytest.mark.asyncio
async def test_setup_model_cache_passthrough_is_a_noop_when_the_feature_is_off(
    docker_service, monkeypatch
):
    monkeypatch.setattr(
        docker_service_module.settings, "ENABLE_MODEL_CACHE_PASSTHROUGH", False
    )
    ssh_client = AsyncMock()

    await docker_service._setup_model_cache_passthrough(
        ssh_client=ssh_client,
        container_q="pod_test",
        plaintext_path="/root",
        log_tag="test",
        log_extra={},
    )

    ssh_client.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_remove_model_cache_links_is_a_noop_when_the_feature_is_off(docker_service, monkeypatch):
    monkeypatch.setattr(
        docker_service_module.settings, "ENABLE_MODEL_CACHE_PASSTHROUGH", False
    )
    ssh_client = AsyncMock()

    await docker_service._remove_model_cache_links(
        ssh_client=ssh_client,
        container_q="pod_test",
        plaintext_path="/root",
        log_tag="test",
        log_extra={},
    )

    ssh_client.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_remove_model_cache_links_reads_the_image_user_and_swallows_a_transport_failure(
    docker_service, monkeypatch
):
    monkeypatch.setattr(
        docker_service_module.settings, "ENABLE_MODEL_CACHE_PASSTHROUGH", True
    )
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(side_effect=asyncssh.ConnectionLost("lost"))

    await docker_service._remove_model_cache_links(
        ssh_client=ssh_client,
        container_q="pod_test",
        plaintext_path="/root",
        log_tag="test",
        log_extra={},
    )

    assert "Config.User" in ssh_client.run.await_args.args[0]
    assert ssh_client.run.await_args.kwargs["timeout"] == _MODEL_CACHE_COMMAND_TIMEOUT_SECONDS


@pytest.mark.asyncio
async def test_recover_pod_declines_when_the_container_inspect_fails(docker_service, monkeypatch):
    # an inspect that does not answer cannot rule out an encrypted volume, so recovery stands down
    repair_mountpoint = AsyncMock(return_value=True)
    monkeypatch.setattr(docker_service, "repair_stale_vloopback_mountpoint", repair_mountpoint)
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result(stdout="", exit_status=1))

    recovered = await _attempt_stale_mount_recovery(
        docker_service, _STALE_MOUNT_ERROR, ssh_client
    )

    assert recovered is False
    repair_mountpoint.assert_not_awaited()


@pytest.mark.asyncio
async def test_recover_pod_declines_when_a_repair_command_times_out(docker_service, monkeypatch):
    # a timed-out command must not surface as a dead SSH transport: the check has to keep its
    # POD_NOT_RUNNING verdict instead of turning it into EXECUTOR_TRANSPORT_UNREACHABLE
    monkeypatch.setattr(
        docker_service,
        "repair_stale_vloopback_mountpoint",
        AsyncMock(side_effect=_asyncssh_timeout_error()),
    )
    start_existing_container = AsyncMock()
    monkeypatch.setattr(docker_service, "start_existing_container", start_existing_container)

    recovered = await _attempt_stale_mount_recovery(docker_service, _STALE_MOUNT_ERROR)

    assert recovered is False
    start_existing_container.assert_not_awaited()


@pytest.mark.asyncio
async def test_recover_pod_repairs_the_volume_the_container_actually_mounts(
    docker_service, monkeypatch
):
    # an edit-path pod carries a backend-supplied volume name that pod_id does not derive
    repair_mountpoint = AsyncMock(side_effect=lambda _ssh, volume, _extra: volume == "custom-vol")
    monkeypatch.setattr(docker_service, "repair_stale_vloopback_mountpoint", repair_mountpoint)
    monkeypatch.setattr(docker_service, "start_existing_container", AsyncMock())
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr("services.docker_service.require_rental_docker_ssh_host_key", Mock())
    ssh_client = _recovery_ssh_client("some-other-vol\ncustom-vol\n")

    recovered = await _attempt_stale_mount_recovery(
        docker_service, _STALE_MOUNT_ERROR, ssh_client
    )

    assert recovered is True
    assert [call.args[1] for call in repair_mountpoint.await_args_list] == [
        "some-other-vol",
        "custom-vol",
    ]


@pytest.mark.asyncio
async def test_recover_pod_reports_failure_when_start_raises(docker_service, monkeypatch):
    monkeypatch.setattr(
        docker_service, "repair_stale_vloopback_mountpoint", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr("services.docker_service.require_rental_docker_ssh_host_key", Mock())
    monkeypatch.setattr(
        docker_service,
        "start_existing_container",
        AsyncMock(side_effect=RuntimeError("start failed")),
    )
    ssh_client = _recovery_ssh_client()

    recovered = await _attempt_stale_mount_recovery(
        docker_service, _STALE_MOUNT_ERROR, ssh_client
    )

    assert recovered is False
    # the container may already be up with no plaintext mount, and no later cycle revisits a
    # running pod — put it back down so POD_NOT_RUNNING keeps matching what the customer sees
    assert "docker stop pod_pod-1" in ssh_client.run.await_args.args[0]


_ORPHANED_TASK_ID = "fb6f342621aa2a7ec0c5b657557740e930cf8f064639c2401ed34950446a4edc"
# ticket-0729 (pod 1169acd1, 22 Oct): State.Error after the host's dockerd/containerd restart
_ORPHANED_TASK_ERROR = (
    f"failed to create task for container: AlreadyExists: task {_ORPHANED_TASK_ID}: already exists"
)


def _orphaned_shim_ssh_client(
    container_id: str, status: str = "exited", kill_stdout: str = "killed shim=4141 init=4242\n"
) -> AsyncMock:
    async def run(command, *_args, **_kwargs):
        if ".Destination" in command:
            return _make_ssh_command_result(stdout="/root\n")
        if "{{.Id}} {{.State.Status}}" in command:
            return _make_ssh_command_result(stdout=f"{container_id} {status}\n")
        if "containerd-shim" in command:
            return _make_ssh_command_result(stdout=kill_stdout)
        return _make_ssh_command_result(stdout="volume_pod-1\n")

    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(side_effect=run)
    return ssh_client


@pytest.mark.parametrize(
    "container_id, status, expected_recovered",
    [
        pytest.param(_ORPHANED_TASK_ID, "exited", True, id="own_task_kills_shim_repairs_and_starts"),
        pytest.param("c" * 64, "exited", False, id="task_of_another_container_untouched"),
        pytest.param(_ORPHANED_TASK_ID, "running", False, id="running_container_untouched"),
    ],
)
@pytest.mark.asyncio
async def test_recover_pod_clears_its_own_orphaned_shim_then_starts(
    docker_service, monkeypatch, container_id, status, expected_recovered
):
    repair_mountpoint = AsyncMock(return_value=True)
    monkeypatch.setattr(docker_service, "repair_stale_vloopback_mountpoint", repair_mountpoint)
    start_existing_container = AsyncMock()
    monkeypatch.setattr(docker_service, "start_existing_container", start_existing_container)
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr("services.docker_service.require_rental_docker_ssh_host_key", Mock())
    ssh_client = _orphaned_shim_ssh_client(container_id, status)

    recovered = await _attempt_stale_mount_recovery(docker_service, _ORPHANED_TASK_ERROR, ssh_client)

    assert recovered is expected_recovered
    commands = [call.args[0] for call in ssh_client.run.await_args_list]
    killed = [c for c in commands if "containerd-shim" in c]
    if expected_recovered:
        assert killed == [DockerCommand.kill_orphaned_task_shim(_ORPHANED_TASK_ID)]
        assert repair_mountpoint.await_args.args[1] == "volume_pod-1"
        start_existing_container.assert_awaited_once()
    else:
        assert killed == []
        repair_mountpoint.assert_not_awaited()
        start_existing_container.assert_not_awaited()


@pytest.mark.asyncio
async def test_recover_pod_starts_an_orphaned_shim_pod_without_a_stale_mountpoint(
    docker_service, monkeypatch
):
    # the shim was the only blocker: no mountpoint to repair is not a reason to leave the pod down
    monkeypatch.setattr(
        docker_service, "repair_stale_vloopback_mountpoint", AsyncMock(return_value=False)
    )
    start_existing_container = AsyncMock()
    monkeypatch.setattr(docker_service, "start_existing_container", start_existing_container)
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr("services.docker_service.require_rental_docker_ssh_host_key", Mock())

    recovered = await _attempt_stale_mount_recovery(
        docker_service, _ORPHANED_TASK_ERROR, _orphaned_shim_ssh_client(_ORPHANED_TASK_ID)
    )

    assert recovered is True
    start_existing_container.assert_awaited_once()


@pytest.mark.asyncio
async def test_recover_pod_stops_when_the_host_side_recheck_skips_the_kill(
    docker_service, monkeypatch
):
    # the pod came back between the inspect and the kill: no repair, no second start
    repair_mountpoint = AsyncMock(return_value=True)
    monkeypatch.setattr(docker_service, "repair_stale_vloopback_mountpoint", repair_mountpoint)
    start_existing_container = AsyncMock()
    monkeypatch.setattr(docker_service, "start_existing_container", start_existing_container)
    ssh_client = _orphaned_shim_ssh_client(
        _ORPHANED_TASK_ID, kill_stdout="skipped state=running\n"
    )

    recovered = await _attempt_stale_mount_recovery(
        docker_service, _ORPHANED_TASK_ERROR, ssh_client
    )

    assert recovered is False
    repair_mountpoint.assert_not_awaited()
    start_existing_container.assert_not_awaited()


def _start_fake_shim(container_id: str) -> subprocess.Popen:
    # argv0 and `-id <id>` exactly as dockerd starts containerd-shim-runc-v2
    return subprocess.Popen(
        ["containerd-shim-runc-v2", "-c", "import time; time.sleep(60)", "-id", container_id, "-a"],
        executable=sys.executable,
        # a relocatable (uv-managed) python finds its stdlib from argv0, which is the shim name here
        env={**os.environ, "PYTHONHOME": sys.base_prefix},
    )


def _run_shim_kill_on_this_host(tmp_path, fake_docker_body: str) -> str:
    fake_docker = tmp_path / "docker"
    fake_docker.write_text(f"#!/bin/bash\n{fake_docker_body}\n")
    fake_docker.chmod(0o755)
    command = DockerCommand.kill_orphaned_task_shim(_ORPHANED_TASK_ID).replace(
        "/usr/bin/docker", str(fake_docker)
    )
    return subprocess.run(
        ["sh", "-c", command.replace("sleep 3", "true")],
        capture_output=True,
        text=True,
        timeout=60,
        # the replacement shim a test starts in fake_docker_body needs its stdlib too
        env={**os.environ, "PYTHONHOME": sys.base_prefix},
    ).stdout


@pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="needs /proc")
@pytest.mark.parametrize(
    "status, killed", [("exited", True), ("created", True), ("running", False)]
)
def test_orphaned_shim_kill_rechecks_the_state_on_the_host(tmp_path, status, killed):
    shim = _start_fake_shim(_ORPHANED_TASK_ID)
    try:
        time.sleep(0.3)
        out = _run_shim_kill_on_this_host(tmp_path, f"echo {status}")
        assert (shim.wait(timeout=5) == -9 if killed else shim.poll() is None), out
    finally:
        shim.kill()
        shim.wait()


@pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="needs /proc")
def test_orphaned_shim_kill_spares_a_replacement_shim_started_in_between(tmp_path):
    # another actor (the provider, or a second check cycle) clears the orphan and starts the same
    # container between the scan and the kill; dockerd's answer is stale. The new shim must live.
    old_shim = _start_fake_shim(_ORPHANED_TASK_ID)
    pid_file = tmp_path / "replacement.pid"
    try:
        time.sleep(0.3)
        _run_shim_kill_on_this_host(
            tmp_path,
            f"kill -9 {old_shim.pid}; "
            f"(exec -a containerd-shim-runc-v2 {sys.executable} -c 'import time; time.sleep(60)' "
            f"-id {_ORPHANED_TASK_ID} -a) >/dev/null 2>&1 & echo $! > {pid_file}; "
            "sleep 0.3; echo exited",
        )
        replacement = int(pid_file.read_text())
        os.kill(replacement, 0)  # raises if the replacement shim was killed
    finally:
        old_shim.kill()
        old_shim.wait()
        if pid_file.exists():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(pid_file.read_text()), 9)


_CGROUP_BUSY_ERROR = (
    "OCI runtime create failed: runc create failed: unable to start container process: "
    "write /sys/fs/cgroup/system.slice/docker-x.scope/cgroup.procs: device or resource busy"
)


@pytest.mark.parametrize(
    "cgroup_result, expected_recovered, starts",
    [
        pytest.param("removed", True, 2, id="leftover_cgroup_removed_then_started"),
        pytest.param("busy", False, 1, id="cgroup_still_holds_a_process"),
    ],
)
@pytest.mark.asyncio
async def test_recover_pod_clears_a_leftover_cgroup_and_starts_once_more(
    docker_service, monkeypatch, cgroup_result, expected_recovered, starts
):
    monkeypatch.setattr(docker_service, "repair_stale_vloopback_mountpoint", AsyncMock(return_value=True))
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr("services.docker_service.require_rental_docker_ssh_host_key", Mock())
    start_existing_container = AsyncMock(side_effect=[RuntimeError(_CGROUP_BUSY_ERROR), None])
    monkeypatch.setattr(docker_service, "start_existing_container", start_existing_container)

    async def run(command, *_args, **_kwargs):
        if "--format '{{.Id}}'" in command:
            return _make_ssh_command_result(stdout=f"{_ORPHANED_TASK_ID}\n")
        if "cgroup.procs" not in command and "/sys/fs/cgroup" in command:
            return _make_ssh_command_result(stdout=f"{cgroup_result}\n")
        if ".Destination" in command:
            return _make_ssh_command_result(stdout="/root\n")
        return _make_ssh_command_result(stdout="volume_pod-1\n")

    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(side_effect=run)

    recovered = await _attempt_stale_mount_recovery(docker_service, _STALE_MOUNT_ERROR, ssh_client)

    assert recovered is expected_recovered
    assert start_existing_container.await_count == starts
    commands = [call.args[0] for call in ssh_client.run.await_args_list]
    assert DockerCommand.remove_stale_container_cgroup(_ORPHANED_TASK_ID) in commands


@pytest.mark.asyncio
async def test_recover_pod_starts_a_pod_whose_gpu_links_the_reboot_removed(docker_service, monkeypatch):
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr("services.docker_service.require_rental_docker_ssh_host_key", Mock())
    start_existing_container = AsyncMock()
    monkeypatch.setattr(docker_service, "start_existing_container", start_existing_container)
    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(return_value=_make_ssh_command_result(stdout=""))

    assert await _attempt_stale_mount_recovery(docker_service, _MISSING_GPU_LINK_ERROR, ssh_client) is True

    start_existing_container.assert_awaited_once()


@pytest.mark.parametrize(
    "cgroup_result, expected_recovered, starts",
    [
        pytest.param("removed", True, 2, id="recorded_cgroup_error_cleared_then_started"),
        pytest.param("busy", False, 1, id="still_busy_left_for_the_next_cycle"),
    ],
)
@pytest.mark.asyncio
async def test_recover_pod_whose_recorded_error_is_the_leftover_cgroup(
    docker_service, monkeypatch, cgroup_result, expected_recovered, starts
):
    # the failed start saved the cgroup error as State.Error and there is no stale mountpoint to repair:
    # recovery still runs, so a busy cleanup this cycle is retried on the next one
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr("services.docker_service.require_rental_docker_ssh_host_key", Mock())
    start_existing_container = AsyncMock(side_effect=[RuntimeError(_CGROUP_BUSY_ERROR), None])
    monkeypatch.setattr(docker_service, "start_existing_container", start_existing_container)

    async def run(command, *_args, **_kwargs):
        if "--format '{{.Id}}'" in command:
            return _make_ssh_command_result(stdout=f"{_ORPHANED_TASK_ID}\n")
        if "cgroup.procs" not in command and "/sys/fs/cgroup" in command:
            return _make_ssh_command_result(stdout=f"{cgroup_result}\n")
        return _make_ssh_command_result(stdout="")

    ssh_client = AsyncMock()
    ssh_client.run = AsyncMock(side_effect=run)

    recovered = await _attempt_stale_mount_recovery(docker_service, _CGROUP_BUSY_ERROR, ssh_client)

    assert recovered is expected_recovered
    assert start_existing_container.await_count == starts


@pytest.mark.parametrize(
    "status, holds_process, expected",
    [
        ("exited", False, "removed"),
        ("exited", True, "busy"),
        ("running", False, "skipped state=running"),
    ],
)
def test_remove_stale_container_cgroup_removes_only_empty_cgroups(tmp_path, status, holds_process, expected):
    scope = tmp_path / "system.slice" / f"docker-{_ORPHANED_TASK_ID}.scope"
    (scope / "init.scope").mkdir(parents=True)
    (scope / "docker" / "inner").mkdir(parents=True)
    if holds_process:  # a plain file stands in for a process: rmdir of a non-empty dir fails like EBUSY
        (scope / "docker" / "inner" / "pid").write_text("1")
    fake_docker = tmp_path / "docker"
    fake_docker.write_text(f"#!/bin/sh\necho {status}\n")
    fake_docker.chmod(0o755)
    command = (
        DockerCommand.remove_stale_container_cgroup(_ORPHANED_TASK_ID)
        .replace("[ /proc/1/root/ -ef / ]", "false")
        .replace("/proc/1/root/sys/fs/cgroup", str(tmp_path))
        .replace("/usr/bin/docker", str(fake_docker))
    )

    out = subprocess.run(["sh", "-c", command], capture_output=True, text=True, timeout=30).stdout.strip()

    assert out == expected
    assert scope.exists() is (expected != "removed")


@pytest.mark.asyncio
async def test_recover_pod_runs_once_at_a_time_per_pod(docker_service, monkeypatch):
    # two overlapping check cycles on the same stale verdict: only the first one recovers
    release = asyncio.Event()

    async def slow_start(**_kwargs):
        await release.wait()

    monkeypatch.setattr(
        docker_service, "repair_stale_vloopback_mountpoint", AsyncMock(return_value=True)
    )
    monkeypatch.setattr(
        docker_service, "start_existing_container", AsyncMock(side_effect=slow_start)
    )
    monkeypatch.setattr(docker_service, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr("services.docker_service.require_rental_docker_ssh_host_key", Mock())
    first_ssh = _orphaned_shim_ssh_client(_ORPHANED_TASK_ID)
    second_ssh = _orphaned_shim_ssh_client(_ORPHANED_TASK_ID)

    first = asyncio.create_task(
        _attempt_stale_mount_recovery(docker_service, _ORPHANED_TASK_ERROR, first_ssh)
    )
    while not docker_service.start_existing_container.await_count:
        await asyncio.sleep(0)
    second_task = asyncio.create_task(
        _attempt_stale_mount_recovery(docker_service, _ORPHANED_TASK_ERROR, second_ssh)
    )
    await asyncio.sleep(0.05)
    release.set()
    second = await second_task

    assert await first is True
    assert second is False
    second_ssh.run.assert_not_awaited()
    # released afterwards: a later cycle may recover the pod again
    assert docker_service._pods_in_recovery == set()


def test_orphaned_shim_kill_refuses_anything_but_a_full_container_id():
    with pytest.raises(ValueError):
        DockerCommand.kill_orphaned_task_shim("fb6f; reboot")
    cmd = DockerCommand.kill_orphaned_task_shim(_ORPHANED_TASK_ID)
    assert f"' -id {_ORPHANED_TASK_ID} '" in cmd
    assert "restart" not in cmd  # never the daemon: other tenants live on the node


# DAH-2703: a create that fails because the container was removed from the host mid-creation is
# reported with its own error code, so the backend can count host kills separately from ordinary
# create failures.


def _filler_create_payload() -> ContainerCreateRequest:
    return ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        workload_kind=WorkloadKind.FILLER,
        docker_image="daturaai/pearl-miner:test",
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
    )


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


@pytest.mark.parametrize(
    "container_was_removed,expected_error_code",
    [
        (True, FailedContainerErrorCodes.ContainerVanished),
        (False, FailedContainerErrorCodes.UnknownError),
    ],
)
@pytest.mark.asyncio
async def test_create_failure_reports_a_container_removed_by_the_host(
    docker_service, monkeypatch, container_was_removed, expected_error_code
):
    _patch_create_container_happy_path(docker_service, monkeypatch)
    # The container is created, then the next step finds it gone.
    monkeypatch.setattr(
        docker_service,
        "add_ssh_public_keys_with_rental_docker",
        AsyncMock(side_effect=RuntimeError("404 No such container")),
    )
    monkeypatch.setattr(
        docker_service,
        "cleanup_failed_container_creation",
        AsyncMock(return_value=container_was_removed),
    )
    payload = _filler_create_payload()

    result = await docker_service.create_container(
        payload=payload,
        executor_info=_filler_executor_info(payload),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.error_code == expected_error_code


@pytest.mark.asyncio
async def test_create_failure_before_the_container_exists_is_not_a_host_kill(
    docker_service, monkeypatch
):
    """`docker run` itself failed: there was never a container, so "gone" proves nothing."""
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(
        docker_service,
        "_run_rental_docker_create_with_port_retry",
        AsyncMock(side_effect=RuntimeError("no such image")),
    )
    cleanup = AsyncMock(return_value=True)
    monkeypatch.setattr(docker_service, "cleanup_failed_container_creation", cleanup)
    payload = _filler_create_payload()

    result = await docker_service.create_container(
        payload=payload,
        executor_info=_filler_executor_info(payload),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.error_code == FailedContainerErrorCodes.UnknownError
    # The verdict must never cost us the cleanup itself — volumes and leftovers still go.
    cleanup.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refusal",
    [
        docker_service_module.RentalEgressGuardRefused("rental network guard not applied on this node: timeout"),
        docker_service_module._RentalEgressRulesMissing("the node's rental network isolation is not in place"),
    ],
)
async def test_a_pre_start_guard_refusal_never_removes_a_container_by_the_pods_name(docker_service, monkeypatch, refusal):
    # stand 2544-28: the guard refuses before this create made any container, so one by the pod's name is a re-sent
    # create's running pod
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(
        docker_service, "_run_rental_docker_create_with_port_retry", AsyncMock(side_effect=refusal)
    )
    cleanup = AsyncMock(return_value=False)
    monkeypatch.setattr(docker_service, "cleanup_failed_container_creation", cleanup)
    payload = _filler_create_payload()

    result = await docker_service.create_container(
        payload=payload,
        executor_info=_filler_executor_info(payload),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert cleanup.await_args.kwargs["keep_container"] is True


# DAH-3678: the backend turns an `add_public_keys` failure into the DAH-2624 renter text ("the image's
# default command exits right after start … restarting while the SSH keys were being installed") only
# when the validator's failure text carries one of its markers (`is not running`, `is restarting`,
# `status='exited'`, `status='restarting'`). Whatever form the exec failure took, the validator now
# looks at the container and names the exiting image when it has exited or restarted.

_CUDA_IMAGE = "nvidia/cuda:12.8.0-cudnn-runtime-ubuntu24.04"
# what the exec returns when the container's CMD exits underneath it: no Docker 409, no marker
_EXEC_KILLED_BY_EXIT = RuntimeError("Failed to add SSH public keys: exit_status=137; stderr=; stdout=")


def _state(**overrides) -> ContainerStateSnapshot:
    base = dict(
        status="running", running=True, restarting=False, exit_code=0, restart_count=0, error=None, oom_killed=False
    )
    return ContainerStateSnapshot(**{**base, **overrides})


async def _create_failing_at_add_public_keys(
    docker_service,
    monkeypatch,
    *,
    state,
    exec_error,
    failure_step="add_public_keys",
    container_missing=False,
    workload_kind=WorkloadKind.FILLER,
):
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(
        docker_service, "add_ssh_public_keys_with_rental_docker", AsyncMock(side_effect=exec_error)
    )
    inspect = AsyncMock(side_effect=state) if isinstance(state, Exception) else AsyncMock(return_value=state)
    docker_service.rental_docker_client_factory.client.inspect_container_state = inspect
    cleanup = AsyncMock(return_value=container_missing)
    monkeypatch.setattr(docker_service, "cleanup_failed_container_creation", cleanup)
    payload = _filler_create_payload()
    payload.docker_image = _CUDA_IMAGE
    payload.workload_kind = workload_kind

    result = await docker_service.create_container(
        payload=payload,
        executor_info=_filler_executor_info(payload),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )
    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == failure_step, "dashboards key on the step"
    if failure_step in ("killed_during_bootstrap", "oom_during_bootstrap"):
        # a kill's msg is its renter-safe cause sentence; the diagnosis stays in detail
        assert result.msg.startswith(
            ("the container was stopped by the node", "the container stopped before", "the container was killed for lack of memory")
        )
        assert "cause=" not in result.msg
    else:
        assert result.msg == "Failed create_container", "the renter-safe headline is unchanged"
    # the container was still there to inspect: the explanation is read before cleanup removes it
    assert inspect.await_args.kwargs == {"container_name": docker_service.get_container_name(payload)}
    cleanup.assert_awaited_once()
    return result


@pytest.mark.asyncio
async def test_a_create_the_egress_guard_refused_replies_the_host_fault_code(
    docker_service, monkeypatch, pod_bridge_guarded_on_fake_hosts
):
    # F-9: refused before `docker run`, nothing of the pod started: a reboot's recreate is not billed (ExecutorUnreachable)
    _patch_create_container_happy_path(docker_service, monkeypatch)
    pod_bridge_guarded_on_fake_hosts.side_effect = docker_service_module.RentalEgressGuardRefused("not applied")
    monkeypatch.setattr(docker_service, "cleanup_failed_container_creation", AsyncMock(return_value=False))
    payload = _filler_create_payload()

    result = await docker_service.create_container(
        payload=payload,
        executor_info=_filler_executor_info(payload),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.error_code == FailedContainerErrorCodes.ExecutorUnreachable


def _failure_error_field(result: FailedContainerRequest) -> str:
    """The `error` the backend reads from `detail` (headline >>> json extra)."""
    return json.loads(result.detail.split(" >>> ", 1)[1])["error"]


@pytest.mark.parametrize(
    "state,expected_backend_marker",
    [
        pytest.param(
            _state(status="exited", running=False, exit_code=0, restart_count=3),
            "is not running",
            id="exited",
        ),
        pytest.param(
            _state(status="restarting", running=True, restarting=True, restart_count=2),
            "is restarting",
            id="restarting",
        ),
        # Docker restarts only a command that ended on its own: a SIGTERM-handling CMD's 143 is its own exit
        pytest.param(
            _state(status="restarting", running=False, restarting=True, exit_code=143, restart_count=1),
            "status='restarting'",
            id="restarting-exit-143",
        ),
        pytest.param(
            _state(status="restarting", running=False, restarting=True, exit_code=137, restart_count=1),
            "status='restarting'",
            id="restarting-exit-137",
        ),
        pytest.param(
            _state(status="running", running=True, restart_count=1),
            "is restarting",
            id="running-again-after-a-restart",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_key_injection_that_fails_on_an_exiting_image_names_the_image(
    docker_service, monkeypatch, state, expected_backend_marker
):
    delays = docker_service_module.EXIT_LOG_TAIL_REREAD_DELAYS_S
    monkeypatch.setattr(docker_service_module, "EXIT_LOG_TAIL_REREAD_DELAYS_S", (0,) * len(delays))

    result = await _create_failing_at_add_public_keys(
        docker_service, monkeypatch, state=state, exec_error=_EXEC_KILLED_BY_EXIT
    )

    error = _failure_error_field(result)
    assert expected_backend_marker in error, error
    assert f"status={state.status!r}" in error
    assert f"image {_CUDA_IMAGE!r} has no long-running command" in error
    assert f"exit_code={state.exit_code!r}" in error
    assert "sleep infinity" in error
    # the exec's own text is kept for ops
    assert error.endswith(f"Exec error: {_EXEC_KILLED_BY_EXIT}")


@pytest.mark.asyncio
async def test_a_filler_that_exits_at_start_sends_its_log_tail_as_its_own_detail_field(
    docker_service, monkeypatch
) -> None:
    docker_service.rental_docker_client_factory.client.container_log_tail = AsyncMock(
        return_value="error: missing --pool\n"
    )

    result = await _create_failing_at_add_public_keys(
        docker_service,
        monkeypatch,
        state=_state(status="exited", running=False, exit_code=1),
        exec_error=_EXEC_KILLED_BY_EXIT,
    )

    detail_fields = json.loads(result.detail.split(" >>> ", 1)[1])
    assert detail_fields["container_logs_tail"] == "error: missing --pool"
    assert result.container_output is None
    assert "missing --pool" not in detail_fields["error"]


@pytest.mark.asyncio
async def test_a_renters_container_output_travels_in_its_own_field_alone(docker_service, monkeypatch, caplog) -> None:
    """DAH-8874: the output can hold the renter's secrets: not in the detail, the headline, the repr or a log line of
    the create itself. The cleanup, mocked here, logs a failed container's last output in its diagnostics as before."""
    build_run_spec = docker_service._build_rental_container_run_spec

    def with_a_group_key(**kwargs):  # what only the run spec adds, as the keys of a group rental
        run_spec = build_run_spec(**kwargs)
        run_spec.environment["GROUP_KEY"] = "group-key-123"
        return run_spec

    monkeypatch.setattr(docker_service, "_build_rental_container_run_spec", with_a_group_key)
    docker_service.rental_docker_client_factory.client.container_log_tail = AsyncMock(
        return_value="Traceback\ngroup-key-123\nKeyError: 'renter output'\n"
    )

    with caplog.at_level(logging.DEBUG):
        result = await _create_failing_at_add_public_keys(
            docker_service,
            monkeypatch,
            state=_state(status="exited", running=False, exit_code=1),
            exec_error=_EXEC_KILLED_BY_EXIT,
            workload_kind=WorkloadKind.CUSTOMER_RENTAL,
        )

    assert result.container_output == "Traceback\n***\nKeyError: 'renter output'"
    assert result.build_log_tail is None  # an older backend puts that one into the error text
    logged = [f"{record.getMessage()} {getattr(record.msg, 'extra', '')}" for record in caplog.records]
    assert not [text for text in [result.msg, result.detail, str(result), *logged] if "renter output" in text]


@pytest.mark.asyncio
async def test_a_renters_container_that_exits_after_the_key_step_still_sends_its_output(
    docker_service, monkeypatch
) -> None:
    """DAH-8874: the last State read before "created" finds it stopped; no exec failed before that."""
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service_module, "EXIT_LOG_TAIL_REREAD_DELAYS_S", (0,))
    client = docker_service.rental_docker_client_factory.client
    client.running = False
    calls: list[str] = []

    async def log_tail(**_kwargs) -> str:
        calls.append("log")
        return "KeyError: 'renter output'\n"

    async def cleanup(**_kwargs) -> bool:
        calls.append("cleanup")
        return False

    client.container_log_tail = log_tail
    monkeypatch.setattr(docker_service, "cleanup_failed_container_creation", cleanup)
    payload = _filler_create_payload()
    payload.workload_kind = WorkloadKind.CUSTOMER_RENTAL

    result = await docker_service.create_container(
        payload=payload,
        executor_info=_filler_executor_info(payload),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "finalize"
    assert calls == ["log", "cleanup"]
    assert result.container_output == "KeyError: 'renter output'"
    assert "renter output" not in result.detail


@pytest.mark.asyncio
@pytest.mark.parametrize("failing_step", ["jupyter_setup", "set_environment"])
@pytest.mark.parametrize(
    ("state", "sent"),
    [
        pytest.param({"status": "restarting", "restarting": True, "exit_code": 1, "restart_count": 2}, True, id="crash-loop"),
        pytest.param({"status": "running", "exit_code": 1, "restart_count": 2}, True, id="crash-loop-between-restarts"),
        pytest.param({"status": "exited", "running": False, "exit_code": 1}, True, id="exited"),
        pytest.param({"status": "exited", "running": False, "exit_code": 137}, False, id="killed"),
        pytest.param({"status": "running"}, False, id="still-running"),
    ],
)
async def test_a_step_that_fails_with_a_plain_error_sends_the_output_only_when_the_image_exited(
    docker_service, monkeypatch, failing_step, state, sent
) -> None:
    """DAH-8874: the error of these steps does not say that the container exited; its State does."""
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service_module, "EXIT_LOG_TAIL_REREAD_DELAYS_S", (0,))
    client = docker_service.rental_docker_client_factory.client
    client.inspect_container_state = AsyncMock(return_value=_state(**state))
    client.container_log_tail = AsyncMock(return_value="KeyError: 'renter output'\n")
    monkeypatch.setattr(docker_service, "cleanup_failed_container_creation", AsyncMock(return_value=False))
    monkeypatch.setattr(
        docker_service,
        "generate_portMappings",
        AsyncMock(return_value=([(22, 20010, 20010), (8888, 20020, 20020)], (8888, 20020))),
    )
    failing = {
        "jupyter_setup": ("run_jupyter", AsyncMock(side_effect=RuntimeError("docker exec failed"))),
        "set_environment": ("add_environment_variables_with_rental_docker", AsyncMock(return_value="exec refused")),
    }
    monkeypatch.setattr(docker_service, *failing[failing_step])
    payload = _filler_create_payload()
    payload.workload_kind = WorkloadKind.CUSTOMER_RENTAL
    payload.enable_jupyter = failing_step == "jupyter_setup"

    result = await docker_service.create_container(
        payload=payload,
        executor_info=_filler_executor_info(payload),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    if failing_step == "jupyter_setup" and state == {"status": "running"}:
        assert isinstance(result, ContainerCreated)  # the pod works without Jupyter (DAH-8993)
        return
    assert isinstance(result, FailedContainerRequest)
    assert failing[failing_step][1].await_count == 1
    assert result.container_output == ("KeyError: 'renter output'" if sent else None)
    assert client.container_log_tail.await_count == (1 if sent else 0)
    assert "renter output" not in result.detail


@pytest.mark.asyncio
async def test_a_restarting_filler_whose_first_log_read_is_empty_is_read_again_before_cleanup(
    docker_service, monkeypatch
) -> None:
    """Docker's restart can print the image's output only after the first read (prod 9 Nov)."""
    log_tail = AsyncMock(side_effect=["", "", "miner v2 starting\n"])
    docker_service.rental_docker_client_factory.client.container_log_tail = log_tail
    sleep_calls: list[float] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(delay_seconds: float) -> None:
        # patching asyncio.sleep reaches every coroutine: still yield, or a polling loop never lets the test run
        sleep_calls.append(delay_seconds)
        await real_sleep(0)

    monkeypatch.setattr("services.docker_service.asyncio.sleep", fake_sleep)
    # other tasks in the loop sleep through the same stub (CI saw their 15 s waits): give the re-reads
    # delays nothing else uses and count only those
    reread_delays = (0.101, 0.102, 0.103)
    monkeypatch.setattr("services.docker_service.EXIT_LOG_TAIL_REREAD_DELAYS_S", reread_delays)

    result = await _create_failing_at_add_public_keys(
        docker_service,
        monkeypatch,
        state=_state(status="running", running=True, restart_count=1),
        exec_error=_EXEC_KILLED_BY_EXIT,
    )

    assert json.loads(result.detail.split(" >>> ", 1)[1])["container_logs_tail"] == "miner v2 starting"
    assert log_tail.await_count == 3
    # every re-read waits for the restarting image first
    assert [d for d in sleep_calls if d in reread_delays] == [0.101, 0.102]


@pytest.mark.asyncio
async def test_a_key_injection_that_fails_in_a_running_container_keeps_the_exec_error(
    docker_service, monkeypatch
):
    exec_error = RuntimeError("Failed to add SSH public keys: exit_status=1; stderr=read-only file system")

    result = await _create_failing_at_add_public_keys(
        docker_service, monkeypatch, state=_state(), exec_error=exec_error
    )

    assert _failure_error_field(result) == str(exec_error)


@pytest.mark.parametrize(
    "state, failure_step",
    [
        pytest.param(
            _state(status="exited", running=False, exit_code=137, oom_killed=True), "oom_during_bootstrap", id="oom-killed"
        ),
        pytest.param(_state(status="exited", running=False, exit_code=137), "killed_during_bootstrap", id="sigkill"),
        # `dead` is a removal the daemon could not finish, not the image's exit, whatever the code
        pytest.param(
            _state(status="dead", running=False, exit_code=1, restart_count=0), "killed_during_bootstrap", id="dead"
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_key_injection_that_fails_after_a_host_kill_is_killed_during_bootstrap(
    docker_service, monkeypatch, state, failure_step
):
    """An OOM or SIGKILL is not the image's fault: the renter must not read "add `sleep infinity`"."""
    result = await _create_failing_at_add_public_keys(
        docker_service,
        monkeypatch,
        state=state,
        exec_error=_EXEC_KILLED_BY_EXIT,
        failure_step=failure_step,
    )

    error = _failure_error_field(result)
    assert "has no long-running command" not in error
    assert str(_EXEC_KILLED_BY_EXIT) in error


@pytest.mark.asyncio
async def test_a_key_injection_failure_whose_inspect_fails_keeps_the_exec_error(
    docker_service, monkeypatch
):
    """The explanation is best effort: a host that cannot be inspected still reports the exec failure."""
    result = await _create_failing_at_add_public_keys(
        docker_service,
        monkeypatch,
        state=RentalDockerOperationError("Docker SDK inspect container failed: connection reset"),
        exec_error=_EXEC_KILLED_BY_EXIT,
    )

    assert _failure_error_field(result) == str(_EXEC_KILLED_BY_EXIT)


# DAH-3980: on the encrypted path the keys ride at the end of the one volume setup exec; its exit
# status says which part failed (90 upload, 91 init/mount, 92 mount check, 93 keys).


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


@pytest.mark.asyncio
async def test_a_key_write_that_fails_in_the_volume_setup_exec_names_the_exiting_image(
    docker_service, monkeypatch
):
    result, _ = await _create_with_volume_setup_exit(
        docker_service,
        monkeypatch,
        exit_status=93,
        state=_state(status="exited", running=False, exit_code=0, restart_count=1),
    )

    assert result.failure_step == "add_public_keys"
    # the mount was up: the encryption itself did not fail
    assert result.volume_encryption_status is None
    error = _failure_error_field(result)
    assert "is not running" in error, error
    assert f"image {_CUDA_IMAGE!r} has no long-running command" in error
    assert "exit_status=93" in error


@pytest.mark.asyncio
async def test_a_key_write_that_fails_in_a_running_container_keeps_the_exec_error(
    docker_service, monkeypatch
):
    result, _ = await _create_with_volume_setup_exit(
        docker_service, monkeypatch, exit_status=93, state=_state()
    )

    assert result.failure_step == "add_public_keys"
    assert result.volume_encryption_status is None
    assert _failure_error_field(result).startswith("Failed to add SSH public keys inside container")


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
    inspect.assert_awaited_once()  # whether the image exited, for its output (DAH-8874); the setup's answer needs no State


# prod 3 Nov: a renter image exiting at start ("workspace mount required") failed the setup exec itself
# with "OCI runtime exec failed" (exit 127/128), and the renter read only "Failed create_container".
@pytest.mark.parametrize("exit_status", [1, 127, 128])
@pytest.mark.asyncio
async def test_a_setup_exec_docker_could_not_run_in_a_running_container_fails_the_encryption(
    docker_service, monkeypatch, exit_status
):
    result, inspect = await _create_with_volume_setup_exit(
        docker_service, monkeypatch, exit_status=exit_status, state=_state()
    )

    assert result.failure_step == "encrypted_volume_setup"
    assert result.volume_encryption_status == VolumeEncryptionStatus.FAILED
    inspect.assert_awaited()


@pytest.mark.parametrize("exit_status", [127, 128])
@pytest.mark.asyncio
async def test_a_setup_exec_that_fails_on_an_exiting_image_names_the_image(
    docker_service, monkeypatch, exit_status
):
    result, _ = await _create_with_volume_setup_exit(
        docker_service,
        monkeypatch,
        exit_status=exit_status,
        state=_state(status="restarting", running=True, restarting=True, exit_code=1, restart_count=1),
    )

    # the step lium-platform reads the image-exit markers at, so the renter gets the start-command hint
    assert result.failure_step == "add_public_keys"
    assert result.volume_encryption_status is None
    error = _failure_error_field(result)
    assert "is restarting" in error, error
    assert f"image {_CUDA_IMAGE!r} has no long-running command" in error
    assert f"exit_status={exit_status}" in error


_OOM_STATES = {
    "removing": _state(status="removing", running=False, exit_code=137, oom_killed=True),
    "exited": _state(status="exited", running=False, exit_code=137, oom_killed=True),
    "restarting": _state(status="restarting", running=True, restarting=True, exit_code=137, oom_killed=True),
}


@pytest.mark.parametrize("swept", [False, True], ids=["unswept", "swept"])
@pytest.mark.parametrize("container_missing", [False, True], ids=["cleanup-found-it", "cleanup-404"])
@pytest.mark.parametrize("status", list(_OOM_STATES))
@pytest.mark.asyncio
async def test_an_oom_never_goes_out_as_container_vanished(docker_service, monkeypatch, status, container_missing, swept):
    """The backend's filler streak reads ContainerVanished apart from the failure step: an OOM must not carry it."""
    monkeypatch.setattr(docker_service_module.own_sweep_removals, "sent_rm_for", lambda _id: swept)
    result = await _create_failing_at_add_public_keys(
        docker_service,
        monkeypatch,
        state=_OOM_STATES[status],
        exec_error=_EXEC_KILLED_BY_EXIT,
        # a container still restarting fails the key injection itself, before any kill is read
        failure_step="add_public_keys" if status == "restarting" else "oom_during_bootstrap",
        container_missing=container_missing,
    )
    assert result.error_code == FailedContainerErrorCodes.UnknownError


@pytest.mark.parametrize("container_missing, error_code", [(False, "UnknownError"), (True, "ContainerVanished")])
@pytest.mark.asyncio
async def test_a_sigkill_whose_container_is_gone_still_goes_out_as_container_vanished(
    docker_service, monkeypatch, container_missing, error_code
):
    result = await _create_failing_at_add_public_keys(
        docker_service,
        monkeypatch,
        state=_state(status="removing", running=False, exit_code=137),
        exec_error=_EXEC_KILLED_BY_EXIT,
        failure_step="killed_during_bootstrap",
        container_missing=container_missing,
    )
    assert result.error_code == getattr(FailedContainerErrorCodes, error_code)


_SYSBOX_OCI_PREFIX = (
    "Docker SDK run container failed: 400 Client Error for http+docker://ssh/v1.56/containers/pod_x/start: "
    'Bad Request ("failed to create task for container: failed to create shim task: OCI runtime create failed: '
    "container_linux.go:439: starting container process caused: process_linux.go:608: container init caused: "
    "process_linux.go:579: handleReqOp caused: rootfs_init_linux.go:410: setting up ID-mapped mount on path "
)


@pytest.mark.parametrize(
    "path, expected",
    [
        # classic overlay2 store, Sysbox 0.7.1 (prod, 25 Oct 2026, lmsysorg/sglang:dev-muse-spark-open, 79 layers)
        ("l/RK22RUSOMIWEQLFK45ZMFTQT2M", docker_service_module.SYSBOX_MANY_LAYERS_RENTER_SENTENCE),
        # containerd store, Sysbox 0.6.6
        ("206/fs", docker_service_module.SYSBOX_MANY_LAYERS_RENTER_SENTENCE),
        # an absolute path is the data-root filesystem, not the layer count
        ("/var/lib/docker/overlay2/abc/diff", None),
    ],
)
def test_sysbox_many_layers_sentence(path, expected):
    error = RuntimeError(
        f"{_SYSBOX_OCI_PREFIX}{path} (likely means idmapped mounts are not supported on the filesystem at this "
        'path ()) caused: Failed to eval symlink on : lstat l: no such file or directory")'
    )
    assert docker_service_module.sysbox_many_layers_sentence(error) == expected


def test_sysbox_many_layers_sentence_reads_the_last_retry_attempt():
    future = Future(attempt_number=1)
    future.set_exception(RuntimeError(f"{_SYSBOX_OCI_PREFIX}l/QS7XCQKF3WO5WR6E7QMWSSPGKM (likely means ..."))
    assert (
        docker_service_module.sysbox_many_layers_sentence(RetryError(future))
        == docker_service_module.SYSBOX_MANY_LAYERS_RENTER_SENTENCE
    )
    assert docker_service_module.sysbox_many_layers_sentence(RuntimeError("port is already allocated")) is None


_SYSBOX_MANY_LAYERS_ERR = f"{_SYSBOX_OCI_PREFIX}l/RK22RUSOMIWEQLFK45ZMFTQT2M (likely means idmapped mounts ..."


class _SysboxFailingRentalClient:
    def __init__(self, fail_images):
        self.fail_images = fail_images
        self.events: list[str] = []

    async def run_container(self, spec):
        self.events.append(f"run {spec.image}")
        if spec.image in self.fail_images:
            raise Exception(_SYSBOX_MANY_LAYERS_ERR)
        return "cid"

    async def remove_container(self, *, container_name, force, remove_volumes):
        self.events.append(f"rm {container_name}")


def _node_ssh(writable_layers="", states=None):
    # cases are written "name size written [inner]"; the listing adds the full ID ("id_" + the name), whether it runs
    # and its restart policy (`states` by name, else a running unless-stopped container)
    states = states or {}
    stdout = "".join(
        f"{name} id_{name.lstrip('/')} {states.get(name, 'true unless-stopped')} {rest}" if rest else line
        for line in writable_layers.splitlines(keepends=True)
        for name, _, rest in [line.partition(" ")]
    )
    return Mock(run=AsyncMock(return_value=Mock(stdout=stdout)))


async def _create_with_flatten(
    docker_service, client, flatten, *, reserved_bytes=0, before_retry=None, ssh=None, beside_other_create=None
):
    docker_service.stream_log = AsyncMock()
    with patch.object(docker_service_module, "flatten_image_on_host", flatten):
        return await docker_service._run_rental_docker_create_with_port_retry(
            docker_client=client,
            ssh_client=ssh or _node_ssh(),
            run_spec=ContainerRunSpec(image="sglang", name="pod_x"),
            container_name="pod_x",
            default_extra={},
            flatten_reserved_bytes=reserved_bytes,
            before_flatten_retry=before_retry,
            flatten_beside_other_create=beside_other_create,
        )


@pytest.mark.asyncio
async def test_no_flatten_without_a_reservation_so_fillers_keep_the_sysbox_error(docker_service):
    client = _SysboxFailingRentalClient({"sglang"})
    flatten = AsyncMock(return_value="lium-flattened:abc")
    with pytest.raises(Exception, match="ID-mapped mount"):
        await _create_with_flatten(docker_service, client, flatten, reserved_bytes=None)
    flatten.assert_not_awaited()
    assert client.events == ["run sglang"]


@pytest.mark.asyncio
async def test_a_delete_during_the_flatten_stops_the_create_before_the_retry(docker_service):
    client = _SysboxFailingRentalClient({"sglang"})
    flatten = AsyncMock(return_value="lium-flattened:abc")
    cancelled = AsyncMock(side_effect=docker_service_module._CreateCancelledByDelete("deleted"))
    with pytest.raises(docker_service_module._CreateCancelledByDelete):
        await _create_with_flatten(docker_service, client, flatten, reserved_bytes=7, before_retry=cancelled)
    assert flatten.await_args.kwargs["reserved_bytes"] == 7
    assert client.events == ["run sglang"]  # no create or start after the delete


@pytest.mark.asyncio
async def test_a_delete_during_the_flatten_retry_rm_stops_the_create_before_the_run(docker_service):
    client = _SysboxFailingRentalClient({"sglang"})
    flatten = AsyncMock(return_value="lium-flattened:abc")
    # first check passes; the delete lands while the failed container is removed
    cancelled = AsyncMock(side_effect=[None, docker_service_module._CreateCancelledByDelete("deleted")])
    with pytest.raises(docker_service_module._CreateCancelledByDelete):
        await _create_with_flatten(docker_service, client, flatten, before_retry=cancelled)
    assert client.events == ["run sglang", "rm pod_x"]  # no run from the flattened copy


@pytest.mark.asyncio
async def test_a_many_layer_sysbox_image_is_wrapped_on_its_one_layer_copy(docker_service, monkeypatch):
    # review lio#3081: the shell probe of such an image dies on the mount error the create meets, so the copy is asked
    monkeypatch.setattr(docker_service_module.settings, "VOLUME_MASTER_SECRET", "test-master-secret-32-chars-long!!")
    _patch_create_container_happy_path(docker_service, monkeypatch)
    monkeypatch.setattr(docker_service, "_image_has_encrypted_volume_label", AsyncMock(return_value=True))
    monkeypatch.setattr(docker_service, "setup_encrypted_local_volume", AsyncMock())
    monkeypatch.setattr(docker_service_module, "_flatten_reserved_bytes", Mock(return_value=0))
    image, digest = "daturaai/dlph:test", "3081" * 16
    flat_image = f"lium-flattened:{digest}"
    monkeypatch.setattr(docker_service, "_flatten_rental_image", AsyncMock(return_value=flat_image))

    def start(name):
        if name == image:
            raise RuntimeError(_SYSBOX_MANY_LAYERS_ERR)

    api_client = Mock()
    api_client.inspect_image.side_effect = lambda name: {"Id": f"sha256:{digest if name == image else 'copy-3081'}"}
    api_client.info.return_value = {"InitCommit": {"ID": "de40ad0"}}
    api_client.containers.return_value = []
    api_client.create_container.side_effect = lambda **kwargs: {"Id": kwargs["image"]}
    api_client.start.side_effect = start
    api_client.wait.return_value = {"StatusCode": 0}
    client = docker_service.rental_docker_client_factory.client
    client.image_default_command = AsyncMock(return_value=(("/entry.sh",), ("bash",)))
    client.image_runs_shell = RentalDockerSdkClient(api_client).image_runs_shell
    run_specs = []

    async def run_container(spec):
        run_specs.append(spec)
        start(spec.image)

    client.run_container = run_container
    payload = _cvm_socket_payload().model_copy(
        update={
            "is_sysbox": True,
            "enable_volume_encryption": True,
            "custom_options": CustomOptions(startup_commands="bash /root/app/launch.sh"),
        }
    )
    await _create(docker_service, payload, tdx_quote=None)

    assert [(spec.image, spec.init) for spec in run_specs] == [(image, False), (flat_image, True)]
    assert run_specs[1].entrypoint == START_COMMAND_WRAPPER_ENTRYPOINT
    assert "-ge" not in run_specs[1].command[2]  # waits for the encrypted volume inside the wrapper, without a limit
    assert run_specs[1].command[3:] == ("sh", "/entry.sh", "bash", "/root/app/launch.sh")
    # the copy's answer is its source's too: the next create starts no probe
    probes = api_client.create_container.call_count
    assert await client.image_runs_shell(image=image, runtime="sysbox-runc") is True
    assert api_client.create_container.call_count == probes == 2


_GIB = 1024**3


def _flatten_on_disk(avail_bytes, image_bytes):
    # the node-side check of flatten_image_on_host: image + margin + reserve must fit in df's free bytes
    async def flatten(ssh_client, image, *, lease, reserved_bytes, sized_mark):
        if avail_bytes < image_bytes + image_flatten_module.FLATTEN_DISK_MARGIN_BYTES + reserved_bytes:
            raise ImageFlattenNoDisk(FLATTEN_NO_DISK_RENTER_SENTENCE)
        return "lium-flattened:abc"

    return AsyncMock(side_effect=flatten)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "storage_gb, volume_gb, disk_share, avail_gb, writable_layers, beside_other_create, outcome",
    [
        # review: 100 GiB free, two disk_share=0.5 rentals of 26 GiB preallocated volume + 13 GiB layer each;
        # 48 GiB left: the copy keeps both unwritten layers free, 24 + 10 + 13 + 13 = 60, so it is refused
        (13, 26, 0.5, 48, "/pod_a 13g 0\n/pod_x 13g 0\n", False, "no_disk"),
        # a split pod's volume is preallocated: only the layers are kept free
        (13, 26, 0.5, 60, "/pod_a 13g 0\n/pod_x 13g 0\n", False, "flattened"),
        (None, 26, 0.5, 1000, "/pod_x  0\n", False, "sysbox_error"),  # no layer quota: the layer is unbounded
        # a Sysbox neighbour's sparse inner-Docker volume (the 4th field) is kept free in full, as its layer cap
        (13, 26, 0.5, 72, "/pod_a 13g 0 innervol\n/pod_x 13g 0 \n", False, "no_disk"),
        (13, 26, 0.5, 73, "/pod_a 13g 0 innervol\n/pod_x 13g 0 \n", False, "flattened"),
        # a neighbour rental with no layer cap can write without bound: no flatten beside it
        (13, 26, 0.5, 1000, "/pod_a  0\n/pod_x 13g 0\n", False, "sysbox_error"),
        # an edit or reboot parks the pod's old container; its allowance is the pod's own, already in the reserve
        (None, None, 1.0, 1000, "/pod_x__prev  0\n/pod_x  0\n", False, "flattened"),  # node with no quota
        (13, 26, 0.5, 48, "/pod_x__prev 13g 0 innervol\n/pod_x 13g 0\n", False, "flattened"),  # not counted twice
        (13, 26, 0.5, 1000, "/pod_x 13g 0\n", True, "no_disk"),  # a sibling create still sizing
        (13, 26, None, 100, "/pod_x 13g 0\n", False, "sysbox_error"),  # legacy contract: split unknown
        # full node: own layer + sparse volume; 24 + 10 + 26 + 53 = 113
        (26, 53, 1.0, 113, "/pod_x 26g 0\n", False, "flattened"),
        (26, 53, 1.0, 112, "/pod_x 26g 0\n", False, "no_disk"),
        # a container left on the node keeps its unwritten layer: 113 + 5
        (26, 53, 1.0, 117, "/pod_old 5g 0\n/pod_x 26g 0\n", False, "no_disk"),
        (26, 53, 1.0, 118, "/pod_old 5g 0\n/pod_x 26g 0\n", False, "flattened"),
        # another customer create still sizing on the node: its grant is not on disk yet
        (26, 53, 1.0, 1000, "/pod_x 26g 0\n", True, "no_disk"),
    ],
    ids=[
        "review_split",
        "split_fits",
        "split_no_quota",
        "neighbour_inner_docker_short",
        "neighbour_inner_docker_fits",
        "neighbour_no_quota",
        "parked_no_quota_reboot",
        "parked_split_not_twice",
        "split_in_flight",
        "legacy",
        "full_node_fits",
        "full_node_short",
        "leftover_short",
        "leftover_fits",
        "in_flight",
    ],
)
async def test_the_flatten_keeps_every_granted_allowance_free(
    docker_service, storage_gb, volume_gb, disk_share, avail_gb, writable_layers, beside_other_create, outcome
):
    client = _SysboxFailingRentalClient({"sglang"})
    flatten = _flatten_on_disk(avail_gb * _GIB, 24 * _GIB)
    create = _create_with_flatten(
        docker_service,
        client,
        flatten,
        reserved_bytes=docker_service_module._flatten_reserved_bytes(storage_gb, volume_gb, disk_share),
        ssh=_node_ssh(writable_layers),
        beside_other_create=lambda: beside_other_create,
    )
    if outcome == "flattened":
        assert await create == "cid"
        assert client.events[-1] == "run lium-flattened:abc"
        return
    if outcome == "no_disk":
        with pytest.raises(ImageFlattenNoDisk):
            await create
    else:
        with pytest.raises(Exception, match="ID-mapped mount"):
            await create
        flatten.assert_not_awaited()
    assert client.events == ["run sglang"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "killed, state, outcome",
    [
        (True, "false no", "flattened"),
        (False, "false no", "sysbox_error"),
        # running again (a restart policy or a start brought it back): it writes without bound, so it still counts
        (True, "true unless-stopped", "sysbox_error"),
        # stopped, but a policy Docker could restart it by is still set: not kept down through the copy
        (True, "false unless-stopped", "sysbox_error"),
    ],
    ids=["killed", "live", "killed_restarted", "killed_restart_policy_left"],
)
async def test_a_filler_this_create_killed_does_not_stop_the_flatten(docker_service, killed, state, outcome):
    # prod 13 Dec: the create's rm of an unsized filler timed out, every process of it was killed and exiting, and
    # the create went on (DAH-5012); the flatten then counted it as a neighbour that writes without bound
    client = _SysboxFailingRentalClient({"sglang"})
    flatten = _flatten_on_disk(1000 * _GIB, 24 * _GIB)
    exiting = {"id_filler_old"} if killed else set()
    ssh = _node_ssh("/filler_old  0\n/pod_x 26g 0\n", states={"/filler_old": state})
    with patch.object(docker_service_module, "fillers_exiting_after_kill", exiting):
        create = _create_with_flatten(
            docker_service,
            client,
            flatten,
            reserved_bytes=docker_service_module._flatten_reserved_bytes(26, 53, 1.0),
            ssh=ssh,
        )
        if outcome == "flattened":
            assert await create == "cid"
            assert client.events[-1] == "run lium-flattened:abc"
        else:
            with pytest.raises(Exception, match="ID-mapped mount"):
                await create
            flatten.assert_not_awaited()
    # the listing first turns off the killed filler's restart policy, so nothing brings it back during the copy
    listing = next(call.args[0] for call in ssh.run.await_args_list if "inspect --size" in call.args[0])
    assert listing.startswith("/usr/bin/docker update --restart=no id_filler_old ") == killed


def test_the_writable_layers_listing_uses_only_typed_container_fields():
    # the CLI runs an inspect template on its typed container first; a JSON-only key such as `.Id` sends the whole
    # template to the raw-JSON fallback, where `index` of a null StorageOpt fails and SizeRw prints as a float
    fields = set(re.findall(r"\{\{(?:index )?\.(\w+)", docker_service_module._WRITABLE_LAYERS_COMMAND))
    assert fields == {"Name", "ID", "State", "HostConfig", "SizeRw"}


_COPY = 24 * _GIB + image_flatten_module.FLATTEN_DISK_MARGIN_BYTES


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "avail_gb, volume_limit_gb, min_volume_gb, copy_bytes, reused, capped_by, outcome",
    [
        # review: 200 GiB free gave 120 + 60 and the copy then needed 214; the copy is budgeted first
        (200, None, None, _COPY, False, "flatten_copy", "flattened"),
        (200, None, None, None, False, "pool", "no_disk"),  # no budget (few layers): the flatten guard refuses
        # an ordered volume is never cut for the copy (5 Nov: 233 GB ordered, 157 granted); no room: refused
        (200, 500, None, _COPY, False, "pool", "no_disk"),
        (200, 115, None, _COPY, False, "request_cap", "no_disk"),
        (200, 40, None, _COPY, False, "request_cap", "flattened"),  # binding request cap
        # the minimum volume stays granted; a disk too small for it and the copy refuses the flatten
        (100, None, 50, _COPY, False, "flatten_copy", "no_disk"),
        (120, None, 50, _COPY, False, "flatten_copy", "flattened"),
        # a reused or restored volume keeps the backend's limits as its reservation
        (200, 120, None, _COPY, True, None, "no_disk"),
        (220, 120, None, _COPY, True, None, "flattened"),
    ],
    ids=[
        "review_full_node",
        "unbudgeted",
        "order_over_pool",
        "order_kept",
        "cap_binding",
        "min_volume_short",
        "min_volume_fits",
        "reused_short",
        "reused_fits",
    ],
)
async def test_fresh_sizing_leaves_room_for_the_flatten_it_admits(
    docker_service, avail_gb, volume_limit_gb, min_volume_gb, copy_bytes, reused, capped_by, outcome
):
    if reused:
        volume_gb, storage_gb = volume_limit_gb, volume_limit_gb // 2
    else:
        payload = _make_sizing_payload(
            disk_share=1.0, storage_limit_gb=1, volume_limit_gb=volume_limit_gb, min_volume_gb=min_volume_gb
        )
        sizing = await docker_service.resolve_volume_sizing(
            _make_sizing_ssh_client(df_avail_bytes=avail_gb * _GIB),
            payload,
            "tag",
            {},
            locked_df_avail_bytes=avail_gb * _GIB,
            flatten_copy_bytes=copy_bytes,
        )
        assert sizing.capped_by == capped_by
        assert capped_by != "request_cap" or sizing.volume_limit_gb == volume_limit_gb
        assert min_volume_gb is None or sizing.volume_limit_gb >= min_volume_gb
        volume_gb, storage_gb = sizing.volume_limit_gb, sizing.storage_limit_gb
    client = _SysboxFailingRentalClient({"sglang"})
    create = _create_with_flatten(
        docker_service,
        client,
        _flatten_on_disk(avail_gb * _GIB, 24 * _GIB),
        reserved_bytes=docker_service_module._flatten_reserved_bytes(storage_gb, volume_gb, 1.0),
    )
    if outcome == "flattened":
        assert await create == "cid"
        assert client.events[-1] == "run lium-flattened:abc"
    else:
        with pytest.raises(ImageFlattenNoDisk):
            await create


@pytest.mark.asyncio
async def test_fresh_sizing_leaves_the_flatten_room_for_what_the_create_writes_before_it(docker_service):
    """Regression (4 Nov, a 16 TiB node): the grant's GiB floors left the flatten ~65 MB, and what the create wrote
    before the flatten's disk check (its container, its volumes) used that up: the copy was refused."""
    avail = 200 * _GIB
    sizing = await docker_service.resolve_volume_sizing(
        _make_sizing_ssh_client(df_avail_bytes=avail),
        _make_sizing_payload(disk_share=1.0, storage_limit_gb=1, volume_limit_gb=None, min_volume_gb=None),
        "tag",
        {},
        locked_df_avail_bytes=avail,
        flatten_copy_bytes=_COPY,
    )
    client = _SysboxFailingRentalClient({"sglang"})
    create = _create_with_flatten(
        docker_service,
        client,
        _flatten_on_disk(avail - 2 * _GIB, 24 * _GIB),  # 2 GiB written between the sizing and the copy
        reserved_bytes=docker_service_module._flatten_reserved_bytes(
            sizing.storage_limit_gb, sizing.volume_limit_gb, 1.0
        ),
    )

    assert await create == "cid"
    assert client.events[-1] == "run lium-flattened:abc"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "copy, layers, expected",
    [
        (None, "/pod_old 5g 0\n", None),  # no copy to budget: nothing read
        (_COPY, "", _COPY),
        # the flatten's check keeps a neighbour's unwritten layer free: the sizing budgets it too
        (_COPY, "/pod_old 5g 1073741824\n/filler 2g 0\n", _COPY + 6 * _GIB),
        (_COPY, "/pod_old 5g 1073741824 innervol\n", _COPY + 9 * _GIB),  # + its inner-Docker volume in full
        (_COPY, "garbled", _COPY),  # unreadable: the copy alone, the flatten's own check still guards
    ],
    ids=["no_copy", "no_neighbours", "neighbours", "inner_docker", "unreadable"],
)
async def test_flatten_sizing_budget_adds_the_neighbours_unwritten_layers(copy, layers, expected):
    ssh = _node_ssh(layers)
    with patch.object(docker_service_module, "flatten_copy_bytes", AsyncMock(return_value=copy)):
        assert await docker_service_module._flatten_sizing_budget(ssh, "sglang", "pod_x") == expected
    assert ssh.run.await_count == (0 if copy is None else 1)


@pytest.mark.asyncio
async def test_an_unreadable_image_size_stops_the_sizing_before_the_volume():
    # never read as "no copy needed": the grant would take the room the flatten later needs
    ssh = _node_ssh("")
    unreadable = AsyncMock(side_effect=image_flatten_module.FlattenSizeUnreadable("size"))
    with patch.object(docker_service_module, "flatten_copy_bytes", unreadable):
        with pytest.raises(image_flatten_module.FlattenSizeUnreadable):
            await docker_service_module._flatten_sizing_budget(ssh, "sglang", "pod_x")
    ssh.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_sizing_hands_the_create_the_images_layers_and_size_for_its_reply():
    # the create sends these back on success and on a refusal, so the backend can size the image's next placement
    async def read(ssh_client, image, facts):
        facts.layers, facts.size_bytes = 42, 7 * _GIB
        return None

    facts = image_flatten_module.ImageDiskFacts()
    with patch.object(docker_service_module, "flatten_copy_bytes", read):
        await docker_service_module._flatten_sizing_budget(_node_ssh(""), "sglang", "pod_x", facts)
    assert (facts.layers, facts.size_bytes) == (42, 7 * _GIB)


@pytest.mark.asyncio
async def test_custom_build_reserves_the_copy_without_reporting_a_shared_image_size():
    facts = image_flatten_module.ImageDiskFacts()
    ssh = _node_ssh("")
    with patch.object(docker_service_module, "flatten_copy_bytes", AsyncMock(return_value=7 * _GIB)) as size:
        budget = await docker_service_module._flatten_sizing_budget(
            ssh, "built", "pod_x", facts, is_custom_build=True
        )
    size.assert_awaited_once_with(ssh, "built", None)
    assert budget == 7 * _GIB
    assert facts.layers is None and facts.size_bytes is None


def test_others_running_counts_only_the_other_customer_creates_on_the_executor():
    registry = docker_service_module._CustomerCreateRegistry()
    own, other = (Mock(miner_hotkey="hk", executor_id="ex", workload_kind=WorkloadKind.CUSTOMER_RENTAL) for _ in range(2))
    with registry.track(own):
        assert not registry.others_running(own)
        with registry.track(other):
            assert registry.others_running(own)
        assert not registry.others_running(own)


def test_flatten_keeps_free_a_full_nodes_layer_and_sparse_volume_and_a_split_pods_layer():
    gib = 1024**3
    assert docker_service_module._flatten_reserved_bytes(26, 53, 1.0) == 79 * gib
    assert docker_service_module._flatten_reserved_bytes(26, 53, 0.5) == 26 * gib  # preallocated volume: layer only
    assert docker_service_module._flatten_reserved_bytes(None, 53, 0.5) is None  # no layer quota
    assert docker_service_module._flatten_reserved_bytes(26, 53, None) is None
    assert docker_service_module._flatten_reserved_bytes(None, None, 1.0) == 0
    # DAH-7683: beside an uncapped container the volume is preallocated, so it is no longer in the free disk
    assert docker_service_module._flatten_reserved_bytes(None, 53, 1.0) == 0


@pytest.mark.asyncio
async def test_sysbox_many_layers_create_retries_once_from_a_flattened_copy_on_the_same_node(docker_service):
    client = _SysboxFailingRentalClient({"sglang"})
    flatten = AsyncMock(return_value="lium-flattened:abc")
    assert await _create_with_flatten(docker_service, client, flatten) == "cid"
    assert client.events == ["run sglang", "rm pod_x", "run lium-flattened:abc"]
    flatten.assert_awaited_once()


def _released_leases(flatten, ssh) -> list[str]:
    lease = flatten.await_args.kwargs["lease"]
    return [c.args[0] for c in ssh.run.await_args_list if c.args[0].endswith(f"*.{lease}")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fail_images, before_retry, flatten_error",
    [
        ({"sglang"}, None, None),  # created: from here the container keeps the copy
        ({"sglang", "lium-flattened:abc"}, None, None),  # the create from the copy failed
        ({"sglang"}, AsyncMock(side_effect=docker_service_module._CreateCancelledByDelete("deleted")), None),
        ({"sglang"}, None, RuntimeError("flatten failed: export=1 import=0")),
    ],
    ids=["created", "create_failed", "cancelled", "flatten_failed"],
)
async def test_the_flatten_lease_is_released_however_the_create_ends(
    docker_service, fail_images, before_retry, flatten_error
):
    ssh = _node_ssh()
    flatten = AsyncMock(return_value="lium-flattened:abc", side_effect=flatten_error)
    with contextlib.suppress(Exception):
        await _create_with_flatten(docker_service, _SysboxFailingRentalClient(fail_images), flatten, before_retry=before_retry, ssh=ssh)
    assert len(_released_leases(flatten, ssh)) == 1


@pytest.mark.asyncio
async def test_no_flatten_no_lease_release(docker_service):
    ssh = _node_ssh()
    assert await _create_with_flatten(docker_service, _SysboxFailingRentalClient(set()), AsyncMock(), ssh=ssh) == "cid"
    # only the host memory guard ran on the node
    assert [c for c in ssh.run.await_args_list if "MemoryMin" not in c.args[0]] == []


@pytest.mark.asyncio
async def test_sysbox_many_layers_create_flattens_at_most_once(docker_service):
    client = _SysboxFailingRentalClient({"sglang", "lium-flattened:abc"})
    flatten = AsyncMock(return_value="lium-flattened:abc")
    with pytest.raises(Exception, match="ID-mapped mount"):
        await _create_with_flatten(docker_service, client, flatten)
    flatten.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_failed_flatten_fails_the_create_with_the_sysbox_error(docker_service):
    client = _SysboxFailingRentalClient({"sglang"})
    flatten = AsyncMock(side_effect=RuntimeError("flatten failed: export=1 import=0"))
    with pytest.raises(Exception) as exc:
        await _create_with_flatten(docker_service, client, flatten)
    assert docker_service_module.sysbox_many_layers_sentence(exc.value)
    assert client.events == ["run sglang"]


@pytest.mark.asyncio
async def test_no_disk_for_the_flattened_copy_fails_with_the_renter_sentence(docker_service):
    client = _SysboxFailingRentalClient({"sglang"})
    flatten = AsyncMock(side_effect=ImageFlattenNoDisk(FLATTEN_NO_DISK_RENTER_SENTENCE))
    with pytest.raises(ImageFlattenNoDisk) as exc:
        await _create_with_flatten(docker_service, client, flatten)
    assert exc.value.renter_sentence.startswith("not enough free disk on this node")


@pytest.mark.asyncio
async def test_a_refused_image_volume_path_fails_with_the_renter_sentence(docker_service):
    client = _SysboxFailingRentalClient({"sglang"})
    flatten = AsyncMock(side_effect=ImageFlattenRefused(IMAGE_VOLUME_PATH_RENTER_SENTENCE))
    with pytest.raises(ImageFlattenRefused) as exc:
        await _create_with_flatten(docker_service, client, flatten)
    assert exc.value.renter_sentence == IMAGE_VOLUME_PATH_RENTER_SENTENCE


@pytest.mark.asyncio
@pytest.mark.parametrize("docker_run_fails", [False, True])
async def test_edit_keeps_the_existing_local_volume_on_the_plugin_that_owns_it(monkeypatch, docker_run_fails):
    # an edit mounts the pod's volume by name and Docker routes it to the plugin that made it
    # (`vloopback:latest` for every rental before v2): no plugin command, no volume create or rm
    svc = DockerService(ssh_service=Mock(), redis_service=Mock(mget=AsyncMock(side_effect=lambda keys: [None] * len(keys)), set=AsyncMock(), write_atomically=AsyncMock(), get_rented_machine=AsyncMock(return_value=None), rented_machines_synced=AsyncMock(return_value=True)), attestation_service=Mock())
    svc._read_host_pid_max = AsyncMock(return_value=4_194_304)
    payload = _edit_payload()
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.delattr(svc, "create_local_volume")  # the real one, should anything reach it
    if docker_run_fails:
        monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock())
        monkeypatch.setattr(svc, "_run_rental_docker_create_with_port_retry", AsyncMock(side_effect=RuntimeError("x")))

    result = await _run_edit(svc, payload)

    assert isinstance(result, FailedContainerRequest if docker_run_fails else ContainerCreated)
    assert not any(word in command for command in ssh.commands for word in ("docker plugin", "volume create", "volume rm"))
    if not docker_run_fails:
        run_spec = svc._run_rental_docker_create_with_port_retry.await_args.kwargs["run_spec"]
        assert [volume.source for volume in run_spec.volumes] == [payload.local_volume]


def test_no_usable_loopback_plugin_error_preserves_the_disabled_classification():
    # the stats classifier files any error with "plugin vloopback" + "disabled" as
    # volume.plugin_disabled; the message names the plugin the rent used
    message = str(NoUsableLoopbackPluginError("verified plugin remains disabled", "vloopback:v3", {"vloopback:v2": "absent", "vloopback": "false"}))

    assert "plugin vloopback" in message and "disabled" in message


@pytest.mark.parametrize(
    ("volumes", "existing_volume", "expected"),
    [
        # DAH-5426: a new volume goes where the template says, bare or host:container
        (["/workspace"], False, "/workspace"),
        (["/data/rental:/workspace"], False, "/workspace"),
        (None, False, "/root"),
        # a reboot/edit keeps the volume where it is: a bare template path was dropped before DAH-5426,
        # so the /workspace-template pods made then sit at /root and must stay there
        (["/workspace"], True, "/root"),
        # the backend names an existing volume's own path as "<volume>:<path>"
        (["volume_pod:/workspace"], True, "/workspace"),
        (["volume_pod:/root"], True, "/root"),
        (None, True, "/root"),
    ],
)
def test_pod_volume_path(volumes, existing_volume, expected):
    assert _pod_volume_path(volumes, existing_volume=existing_volume) == expected


@pytest.mark.parametrize("template_volume", ["/workspace", "/workspace/", " /workspace/ "])
@pytest.mark.parametrize(("existing_volume", "expected"), [(False, "/workspace"), (True, "/root")])
def test_a_trailing_slash_on_the_template_path_selects_the_same_mount(template_volume, existing_volume, expected):
    volumes = CustomOptions.sanitize(CustomOptions(volumes=[template_volume])).volumes

    assert _pod_volume_path(volumes, existing_volume=existing_volume) == expected


@pytest.mark.asyncio
async def test_start_container_success_replies_container_started(docker_service, monkeypatch):
    # a sender of ContainerStartRequest must learn the start succeeded (review 4579627719)
    from payload_models.payloads import ContainerStarted, ContainerStartRequest

    docker_service.ssh_service.decrypt_payload.return_value = "private-key"
    docker_service._prepare_known_hosts_policy = AsyncMock(return_value=None)
    docker_service.start_existing_container = AsyncMock(return_value=None)
    payload = ContainerStartRequest(
        miner_hotkey="miner-hotkey",
        executor_id=str(uuid4()),
        pod_id="pod-id",
        container_name="pod_test",
        local_volume_path="/data/pod_test",
    )
    executor_info = ExecutorSSHInfo(
        uuid=str(uuid4()), address="127.0.0.1", port=8001, ssh_username="root", ssh_port=2200,
        python_path="/usr/bin/python3", root_dir="/root/app", ssh_host_key=FAKE_SSH_HOST_KEY,
    )

    result = await docker_service.start_container(payload, executor_info, Mock(ss58_address="v"), "encrypted")

    assert isinstance(result, ContainerStarted) and result.container_name == "pod_test"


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


@pytest.mark.parametrize("volume", ["/workspace", "/data/mnt", "/mntx", "volume_pod:/workspace", "/mnt/x:/data"])
def test_a_path_outside_mnt_and_lium_cipher_is_not_reserved(volume):
    assert CustomOptions.reserved_volume_paths([volume]) == []


@pytest.mark.asyncio
async def test_stop_container_success_replies_container_stopped(docker_service, monkeypatch):
    # DAH-5510: the backend's stop of a moved pod's old container waits for this reply
    from payload_models.payloads import ContainerStopped

    docker_service.ssh_service.decrypt_payload.return_value = "private-key"
    docker_service._prepare_known_hosts_policy = AsyncMock(return_value=None)
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock(return_value="pkey"))
    payload = ContainerStopRequest(
        miner_hotkey="miner-hotkey", executor_id=str(uuid4()), pod_id="pod-id", container_name="pod_test"
    )
    executor_info = ExecutorSSHInfo(
        uuid=str(uuid4()), address="127.0.0.1", port=8001, ssh_username="root", ssh_port=2200,
        python_path="/usr/bin/python3", root_dir="/root/app", ssh_host_key=FAKE_SSH_HOST_KEY,
    )

    result = await docker_service.stop_container(payload, executor_info, Mock(ss58_address="v"), "encrypted")

    assert isinstance(result, ContainerStopped) and result.container_name == "pod_test"
    assert docker_service.rental_docker_client_factory.client.stopped_containers == ["pod_test"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("internal_ports", "available", "mapped_count"),
    [
        (None, [20000, 20001], 1),
        # a pod kept whole above the 256 bound (a reboot of one that already holds 300)
        (list(range(40000, 40300)), list(range(20000, 20400)), 301),
    ],
)
async def test_generate_portMappings_skips_ports_a_port_check_holds_and_records_its_own(
    docker_service, test_executor_id, test_miner_hotkey, internal_ports, available, mapped_count
):
    """DAH-6376 (4d077631): the batch port test held host port 20000 on the host network while a pod was given it.
    A pod skips the ports a running check holds, and its own ports are recorded for the next check."""
    docker_service.redis_service.probe_held_ports = AsyncMock(return_value={20000})
    docker_service.redis_service.record_pending_pod_ports = AsyncMock()
    available_raw = [PayloadPortMapping(internal_port=p, external_port=p, docker_port=None) for p in available]

    result, _ = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, uuid4(), internal_ports, 1,
        available_ports_raw=available_raw, pod_mapping_raw=[],
    )

    external_ports = [mapping[2] for mapping in result]
    assert len(external_ports) == mapped_count
    assert 20000 not in external_ports
    docker_service.redis_service.record_pending_pod_ports.assert_awaited_once()
    recorded_executor, recorded_ports = docker_service.redis_service.record_pending_pod_ports.await_args.args[:2]
    assert recorded_executor == test_executor_id
    assert sorted(recorded_ports) == sorted(external_ports)


@pytest.mark.asyncio
async def test_two_creates_on_one_node_from_the_same_offer_never_share_a_host_port(
    docker_service, test_executor_id, test_miner_hotkey
):
    """Prod 14 Dec 2026: two renters' creates on one split node 6 s apart got the same backend offer (a pod's ports
    are listed busy only once its create reports), so both were given the same SSH host port and the second failed."""
    from fakeredis.aioredis import FakeRedis

    from services.redis_service import RedisService

    store = RedisService.__new__(RedisService)
    store.redis = FakeRedis()
    docker_service.redis_service.probe_held_ports = AsyncMock(return_value=set())
    docker_service.redis_service.record_pending_pod_ports = store.record_pending_pod_ports
    docker_service.redis_service.pending_pod_port_claims = store.pending_pod_port_claims
    offer = [PayloadPortMapping(internal_port=p, external_port=p, docker_port=None) for p in range(20000, 20008)]

    first_id = uuid4()
    first, _ = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, first_id, None, 2, available_ports_raw=list(offer), pod_mapping_raw=[]
    )
    import time

    queued = uuid4()
    # Rent finished reaches the validator while the sibling still holds its original offer.
    store._update_pending_pods = AsyncMock()
    store._remove_unacked_container_created_unless = AsyncMock()
    await store.remove_pending_pod(test_miner_hotkey, test_executor_id, str(first_id), command_id="first", created=True)
    # The stale offer arrives after the receipt.
    await store.accept_create_dispatch(str(queued), "queued", time.time_ns())
    second, _ = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, queued, None, 2, available_ports_raw=list(offer), pod_mapping_raw=[]
    )

    assert first and second
    assert not {m[2] for m in first} & {m[2] for m in second}
    assert not {m[1] for m in first} & {m[1] for m in second}

    # On deletion the backend can offer the first three ports again, with no others left.
    await store.release_pending_pod_ports(test_executor_id, str(first_id))
    fresh = uuid4()
    await store.accept_create_dispatch(str(fresh), "fresh", time.time_ns())
    offered = [p for p in offer if p.external_port in {m[2] for m in first}]
    reused, _ = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, fresh, None, 2, available_ports_raw=offered, pod_mapping_raw=[]
    )
    assert {m[2] for m in reused} == {m[2] for m in first}


@pytest.mark.asyncio
@pytest.mark.parametrize("ended", [True, False])
async def test_a_create_gets_the_ports_of_a_pod_whose_rental_is_closed(
    docker_service, test_executor_id, test_miner_hotkey, ended
):
    """Prod 22 Dec 2026: a rent ended a Spot pod created 86 s earlier; the Spot pod's claim on all 10 ports still
    stood, so the rent failed with "No port mappings found" and both renters lost the node."""
    from fakeredis.aioredis import FakeRedis

    from services.redis_service import RedisService

    store = RedisService.__new__(RedisService)
    store.redis = FakeRedis()
    docker_service.redis_service.probe_held_ports = AsyncMock(return_value=set())
    docker_service.redis_service.record_pending_pod_ports = store.record_pending_pod_ports
    docker_service.redis_service.pending_pod_port_claims = store.pending_pod_port_claims
    lock = docker_service.redis_service.acquire_executor_lock.return_value

    async def rental_active(pod_id):
        # the backend can take seconds, and another create waits 10 s for the lock
        assert lock.__aenter__.await_count == lock.__aexit__.await_count
        return SimpleNamespace(allows_container_cleanup=lambda: ended)

    docker_service.backend_client = SimpleNamespace(get_pod_rental_active=AsyncMock(side_effect=rental_active))
    offer = [PayloadPortMapping(internal_port=p, external_port=p, docker_port=None) for p in range(20000, 20010)]
    spot_id = uuid4()

    spot, _ = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, spot_id, None, 20, available_ports_raw=list(offer), pod_mapping_raw=[]
    )
    secure, _ = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, uuid4(), None, 20, available_ports_raw=list(offer), pod_mapping_raw=[]
    )

    assert len(spot) == 10
    assert len(secure) == (10 if ended else 0)
    docker_service.backend_client.get_pod_rental_active.assert_awaited_once_with(str(spot_id))


@pytest.mark.asyncio
async def test_a_create_takes_the_ports_and_the_container_of_our_own_rental_probe(
    docker_service, test_executor_id, test_miner_hotkey
):
    """Prod 24 Dec 2026: the rental probe held all 4 ports of a node; the backend does not know its pod, so the
    renter's create that had waited for the probe failed with "No port mappings found"."""
    from services.redis_service import RENTAL_PROBE_PODS_PREFIX, _parse_pending_port_member

    probe_id, unknown_id = str(uuid4()), str(uuid4())
    docker_service.backend_client = SimpleNamespace(get_pod_rental_active=AsyncMock(return_value=None))
    docker_service.redis_service.hgetall = AsyncMock(return_value={probe_id.encode(): b"hotkey"})
    docker_service.redis_service.probe_held_ports = AsyncMock(return_value=set())
    docker_service.redis_service.record_pending_pod_ports = AsyncMock()
    docker_service.redis_service.pending_pod_port_claims = AsyncMock(
        return_value=[
            _parse_pending_port_member(member)
            for member in (f"20000:{probe_id}", f"20001:{probe_id}", f"20002:{unknown_id}")
        ]
    )
    offer = [PayloadPortMapping(internal_port=p, external_port=p, docker_port=None) for p in range(20000, 20003)]

    result, _ = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, uuid4(), None, 3, available_ports_raw=offer, pod_mapping_raw=[]
    )

    assert {mapping[2] for mapping in result} == {20000, 20001}
    docker_service.redis_service.hgetall.assert_awaited_with(f"{RENTAL_PROBE_PODS_PREFIX}{test_executor_id}")
    names = [f"pod_{probe_id}", f"pod_{unknown_id}"]
    assert await docker_service._rental_probe_pods(names, {"executor_uuid": test_executor_id}) == {names[0]}


@pytest.mark.asyncio
async def test_a_slow_rental_answer_keeps_only_its_own_pods_ports(
    docker_service, test_executor_id, test_miner_hotkey, monkeypatch
):
    """Review of #2918: one answer past the deadline must not discard the rental already confirmed closed."""
    from services import docker_service as ds_module

    monkeypatch.setattr(ds_module, "_POD_RENTAL_ACTIVE_TIMEOUT_SECONDS", 0.05)
    closed_id, slow_id = str(uuid4()), str(uuid4())

    async def rental_active(pod_id):
        if pod_id == slow_id:
            await asyncio.sleep(30)
        return SimpleNamespace(allows_container_cleanup=lambda: True)

    docker_service.backend_client = SimpleNamespace(get_pod_rental_active=rental_active)
    docker_service.redis_service.probe_held_ports = AsyncMock(return_value=set())
    docker_service.redis_service.record_pending_pod_ports = AsyncMock()
    docker_service.redis_service.pending_pod_port_claims = AsyncMock(
        return_value=[(20000, closed_id), (20001, slow_id)]
    )
    offer = [PayloadPortMapping(internal_port=p, external_port=p, docker_port=None) for p in range(20000, 20003)]

    result, _ = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, uuid4(), None, 1, True, available_ports_raw=offer, pod_mapping_raw=[]
    )

    assert {mapping[2] for mapping in result} == {20000, 20002}


@pytest.mark.asyncio
async def test_a_reboot_keeps_its_own_pending_ports(docker_service, test_executor_id, test_miner_hotkey):
    from fakeredis.aioredis import FakeRedis

    from services.redis_service import RedisService

    store = RedisService.__new__(RedisService)
    store.redis = FakeRedis()
    docker_service.redis_service.probe_held_ports = AsyncMock(return_value=set())
    docker_service.redis_service.record_pending_pod_ports = store.record_pending_pod_ports
    docker_service.redis_service.pending_pod_port_claims = store.pending_pod_port_claims
    pod_id = uuid4()
    offer = [PayloadPortMapping(internal_port=p, external_port=p, docker_port=None) for p in range(20000, 20004)]

    first, _ = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, pod_id, None, 1, available_ports_raw=list(offer), pod_mapping_raw=[]
    )
    own = [PayloadPortMapping(internal_port=m[1], external_port=m[2], docker_port=m[0]) for m in first]
    again, _ = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, pod_id, None, 1, available_ports_raw=list(offer), pod_mapping_raw=own
    )

    assert {m[2] for m in again} == {m[2] for m in first}


@pytest.mark.asyncio
async def test_generate_portMappings_keeps_held_ports_when_no_other_port_is_free(
    docker_service, test_executor_id, test_miner_hotkey
):
    docker_service.redis_service.probe_held_ports = AsyncMock(return_value={20000})
    available_raw = [PayloadPortMapping(internal_port=20000, external_port=20000, docker_port=None)]

    result, _ = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, uuid4(), None, 1, available_ports_raw=available_raw, pod_mapping_raw=[]
    )

    assert {mapping[2] for mapping in result} == {20000}


async def _create_with_ports(docker_service, monkeypatch, custom_options, enable_jupyter=False, pod_mapping=()):
    ssh_client = _patch_create_container_happy_path(docker_service, monkeypatch)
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
        pod_mapping=list(pod_mapping),
        active_container_names=[],
        active_volume_names=[],
        enable_jupyter=enable_jupyter,
        custom_options=custom_options,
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
    return result, ssh_client


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "custom_options",
    [CustomOptions(internal_ports=list(range(40000, 40257))), CustomOptions(initial_port_count=257)],
)
async def test_create_refuses_more_than_256_ports_and_leaves_nothing_behind(docker_service, monkeypatch, custom_options):
    result, ssh_client = await _create_with_ports(docker_service, monkeypatch, custom_options)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "port_count"
    assert "asks for 257 ports besides SSH and Jupyter; a pod can have at most 256" in str(result.msg)
    # refused before any port is taken or the host is reached: no ports held, no container
    docker_service.generate_portMappings.assert_not_awaited()
    docker_service._run_docker_create_with_port_retry.assert_not_awaited()
    ssh_client.run.assert_not_awaited()
    docker_service.redis_service.remove_pending_pod.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("custom_options", "enable_jupyter"),
    [
        (CustomOptions(internal_ports=list(range(40000, 40256))), False),
        (CustomOptions(initial_port_count=256), False),
        # SSH and Jupyter do not count against the 256
        (CustomOptions(internal_ports=[22, 8888, *range(40000, 40256)]), True),
    ],
)
async def test_create_with_256_ports_goes_on_to_map_them(docker_service, monkeypatch, custom_options, enable_jupyter):
    result, _ = await _create_with_ports(docker_service, monkeypatch, custom_options, enable_jupyter=enable_jupyter)

    assert getattr(result, "failure_step", None) != "port_count"
    docker_service.generate_portMappings.assert_awaited_once()


def _held_mappings(docker_ports) -> list[PayloadPortMapping]:
    return [PayloadPortMapping(docker_port=p, internal_port=p - 10000, external_port=p - 10000) for p in docker_ports]


@pytest.mark.asyncio
async def test_a_reboot_of_a_pod_already_holding_300_ports_keeps_them_all(docker_service, monkeypatch):
    internal_ports = list(range(40000, 40300))

    result, _ = await _create_with_ports(
        docker_service, monkeypatch, CustomOptions(internal_ports=internal_ports),
        pod_mapping=_held_mappings([22, *internal_ports]),
    )

    assert getattr(result, "failure_step", None) != "port_count"
    docker_service.generate_portMappings.assert_awaited_once()
    assert docker_service.generate_portMappings.await_args.args[3] == internal_ports
    assert len(docker_service.generate_portMappings.await_args.args[7]) == 301


@pytest.mark.asyncio
async def test_a_reboot_keeps_a_pods_mappings_when_one_was_moved_to_jupyter(docker_service, monkeypatch):
    # lium-platform's prepare_ports_data gives Jupyter one of the pod's own user mappings when no fresh port is left
    internal_ports = list(range(40000, 40300))

    result, _ = await _create_with_ports(
        docker_service, monkeypatch, CustomOptions(internal_ports=internal_ports), enable_jupyter=True,
        pod_mapping=_held_mappings([22, 8888, *internal_ports[:-1]]),
    )

    assert getattr(result, "failure_step", None) != "port_count"
    docker_service.generate_portMappings.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_reboot_cannot_grow_past_the_ports_its_pod_already_holds(docker_service, monkeypatch):
    result, _ = await _create_with_ports(
        docker_service, monkeypatch, CustomOptions(internal_ports=list(range(40000, 40301))),
        pod_mapping=_held_mappings([22, *range(40000, 40300)]),
    )

    assert isinstance(result, FailedContainerRequest)
    assert "asks for 301 ports besides SSH and Jupyter; a pod can have at most 300" in str(result.msg)
    docker_service.generate_portMappings.assert_not_awaited()


@pytest.mark.asyncio
async def test_generate_portMappings_maps_all_256_ports_besides_ssh_and_jupyter(
    docker_service, test_executor_id, test_miner_hotkey
):
    available_raw = [PayloadPortMapping(internal_port=p, external_port=p, docker_port=None) for p in range(30000, 30300)]

    result, jupyter_map = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, uuid4(), list(range(40000, 40256)), enable_jupyter=True,
        available_ports_raw=available_raw, pod_mapping_raw=[],
    )

    assert [mapping[0] for mapping in result[:2]] == [22, 8888]
    assert {mapping[0] for mapping in result[2:]} == set(range(40000, 40256))
    assert jupyter_map is not None


@pytest.mark.asyncio
async def test_generate_portMappings_maps_a_repeated_container_port_once(docker_service, test_executor_id, test_miner_hotkey):
    # repeated entries count toward the mapping limit once, so they are mapped once
    available_raw = [PayloadPortMapping(internal_port=p, external_port=p, docker_port=None) for p in range(30000, 30010)]

    result, _ = await docker_service.generate_portMappings(
        test_miner_hotkey, test_executor_id, uuid4(), [22, 22, 8888, 8888, 40000, 40000], enable_jupyter=True,
        available_ports_raw=available_raw, pod_mapping_raw=[],
    )

    assert [mapping[0] for mapping in result] == [22, 8888, 40000]
    assert CustomOptions.user_port_count(CustomOptions(internal_ports=[22, 22, 8888, 8888, 40000, 40000]), True) == 1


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

        async def start(self, *, container_name, network=None, network_id=None, timeout=None):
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


@pytest.mark.real_egress_guard
@pytest.mark.asyncio
@pytest.mark.parametrize("own_session", [True, False])
@pytest.mark.parametrize(
    "answer", ["", "gpu_page_pool_set emptied", "gpu_page_pool_failed write_denied", OSError("lost"), TimeoutError()]
)
async def test_every_pod_start_empties_the_gpu_page_pool_first(docker_service, monkeypatch, caplog, own_session, answer):
    # a create and an edit's undo lend their session, a start of an existing pod opens its own: all pass this guard
    events = []

    async def guard(ssh, attempts=None, required_network_id=None):
        events.append("rules")
        return {}, None

    async def run(ssh, command, timeout, input=None):
        events.append(command)
        if isinstance(answer, TimeoutError):
            await asyncio.sleep(3 * timeout)  # the longest the helper takes
        if isinstance(answer, Exception):
            raise answer
        return _make_ssh_command_result(stdout=answer)

    monkeypatch.setattr(docker_service_module, "PRE_START_GUARD_SECONDS", 2)

    @contextlib.asynccontextmanager
    async def connect():
        yield Mock()

    monkeypatch.setattr("services.task.checks.rental_egress_guard.apply_rental_egress_guard", guard)
    monkeypatch.setattr(docker_service_module, "_run_closing_channel_on_timeout", run)

    network_id = await docker_service._guard_pod_network_before_start(
        docker_client=Mock(ensure_network=AsyncMock(return_value="guarded-id")),
        ssh_client=None if own_session else Mock(),
        connect=connect if own_session else None,
        network=rental_network_for("pod_a"),
        default_extra={},
    )

    assert network_id == "guarded-id"  # a failed emptying never refuses the start
    assert events == ["rules", docker_service_module.EMPTY_GPU_PAGE_POOL]
    logged = "GPU_PAGE_POOL_NOT_EMPTIED" in caplog.text
    assert logged is (isinstance(answer, Exception) or "failed" in answer)


@pytest.mark.real_egress_guard
@pytest.mark.asyncio
@pytest.mark.parametrize("own_session", [True, False])
async def test_a_stuck_emptying_refuses_the_start_only_on_the_callers_session(docker_service, monkeypatch, own_session):
    ssh = Mock()

    @contextlib.asynccontextmanager
    async def connect():
        yield ssh

    monkeypatch.setattr(
        "services.task.checks.rental_egress_guard.apply_rental_egress_guard", AsyncMock(return_value=({}, None))
    )
    stuck = AsyncMock(side_effect=docker_service_module.SshSessionMayStillBeTakenError("x"))
    monkeypatch.setattr(docker_service_module, "_run_closing_channel_on_timeout", stuck)
    guarded = docker_service._guard_pod_network_before_start(
        docker_client=Mock(ensure_network=AsyncMock(return_value="guarded-id")),
        ssh_client=None if own_session else ssh,
        connect=connect if own_session else None,
        network=rental_network_for("pod_a"),
        default_extra={},
    )

    if own_session:
        assert await guarded == "guarded-id"
        ssh.abort.assert_called_once_with()  # its close waits on nothing
    else:
        with pytest.raises(docker_service_module.RentalEgressGuardRefused):
            await guarded


@pytest.mark.real_egress_guard
@pytest.mark.asyncio
async def test_a_reboot_the_guard_refused_holds_the_node_where_it_refused(docker_service, monkeypatch):
    # F-11: start_existing_container has no create failure handler, so it passes executor_uuid and the guard stamps
    async def guard(ssh, attempts=None, required_network_id=None):
        return {}, "DOCKER-USER chain not found"

    monkeypatch.setattr("services.task.checks.rental_egress_guard.apply_rental_egress_guard", guard)
    client = Mock(ensure_network=AsyncMock(return_value="guarded-id"))

    with pytest.raises(docker_service_module.RentalEgressGuardRefused):
        await docker_service._guard_pod_network_before_start(
            docker_client=client,
            ssh_client=Mock(),
            network=rental_network_for("pod_a"),
            default_extra={},
            executor_uuid="exec-1",
        )
    docker_service.redis_service.set.assert_any_await(f"{RENTAL_PROBE_FAILED_PREFIX}:exec-1", ANY)


@pytest.mark.real_egress_guard
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reads",
    [[None], ["rental egress rules missing on br-pod", None], ["rental egress rules missing on br-pod"] * 2],
)
async def test_a_create_on_an_executor_that_writes_its_rules_only_reads_them_back(docker_service, monkeypatch, reads):
    # DAH-6855: the executor writes the rules, the new bridge included; the validator writes none before the start
    events = []
    read_errors = list(reads)

    async def validator_apply(ssh, attempts=None, required_network_id=None):
        events.append(("validator_apply", required_network_id))
        return {}, None

    async def read_back(ssh, required_network_id):
        events.append(("read_back", required_network_id))
        return {}, read_errors.pop(0)

    async def executor_apply():
        events.append(("executor_apply",))
        return False  # its answer is not trusted: the read-back decides

    monkeypatch.setattr("services.task.checks.rental_egress_guard.apply_rental_egress_guard", validator_apply)
    monkeypatch.setattr("services.task.checks.rental_egress_guard.read_back_rental_egress", read_back)
    client = Mock(ensure_network=AsyncMock(return_value="guarded-id"))
    guard = docker_service._guard_pod_network_before_start(
        docker_client=client,
        ssh_client=Mock(),
        network=rental_network_for("pod_a"),
        default_extra={},
        executor_uuid="exec-1",
        executor_apply=executor_apply,
    )

    # 7 Dec 2026: rules read back missing fall back to the validator's apply, which is read back in turn: the pod
    # starts only on a passing read, a second miss refuses it
    fallback = [] if len(reads) == 1 else [("validator_apply", "guarded-id"), ("read_back", "guarded-id")]
    if reads[-1] is None:
        assert await guard == "guarded-id"
    else:
        with pytest.raises(docker_service_module.RentalEgressGuardRefused):
            await guard
    assert events == [("executor_apply",), ("read_back", "guarded-id"), *fallback]


@pytest.mark.real_egress_guard
@pytest.mark.asyncio
@pytest.mark.parametrize("capable", [True, False])
async def test_a_restart_learns_whether_the_executor_writes_its_rules(docker_service, monkeypatch, capable):
    # DAH-6855: a restart, an edit's undo, a parked pod's recovery or a GPU reset has no apply of its own; the guard
    # asks the executor, so a capable one writes its rules and the validator only reads them back
    events = []

    async def validator_apply(ssh, attempts=None, required_network_id=None):
        events.append(("validator_apply", required_network_id))
        return {}, None

    async def read_back(ssh, required_network_id):
        events.append(("read_back", required_network_id))
        return {}, None

    async def advertised(client, executor_info):
        return capable

    async def executor_apply(self, executor_info, miner_hotkey):
        events.append(("executor_apply", executor_info.uuid, miner_hotkey))
        return True

    monkeypatch.setattr("services.task.checks.rental_egress_guard.apply_rental_egress_guard", validator_apply)
    monkeypatch.setattr("services.task.checks.rental_egress_guard.read_back_rental_egress", read_back)
    monkeypatch.setattr(docker_service_module, "applies_rental_egress", advertised)
    monkeypatch.setattr(docker_service_module.ExecutorApiClient, "apply_rental_egress", executor_apply)
    monkeypatch.setattr(type(docker_service_module.settings), "get_bittensor_wallet", lambda self: Mock())
    client = Mock(ensure_network=AsyncMock(return_value="guarded-id"))

    assert (
        await docker_service._guard_pod_network_before_start(
            docker_client=client,
            ssh_client=Mock(),
            network=rental_network_for("pod_a"),
            default_extra={},
            executor_uuid="exec-1",
            executor_info=Mock(uuid="exec-1"),
            miner_hotkey="miner-hotkey",
        )
        == "guarded-id"
    )
    if capable:
        assert events == [("executor_apply", "exec-1", "miner-hotkey"), ("read_back", "guarded-id")]
    else:
        # the validator's write is read back before the start too
        assert events == [("validator_apply", "guarded-id"), ("read_back", "guarded-id")]


@pytest.mark.real_egress_guard
@pytest.mark.asyncio
@pytest.mark.parametrize("rules_read", ["present", "missing"])
async def test_an_older_executors_own_version_answer_puts_it_on_the_validators_write_and_read_back(
    docker_service, monkeypatch, rules_read
):
    # lio#2759 review: an executor from before the rental egress capability answers /version with its local verify
    # capability only (its exact body before #2544). It is never asked to apply: the validator writes the rules over
    # SSH and reads them back itself, so the pod starts where they took; where they stay missing the start is refused
    # with the guard's own refusal, the node is held for its probe, and nothing else on the node is touched
    from services import executor_api_client
    from datura.requests.validator_requests import LOCAL_VERIFY_CAPABILITY

    old_body = json.dumps(
        {"version": "1.211.0", "capabilities": [LOCAL_VERIFY_CAPABILITY], "local_verify_port": 8001}
    ).encode()

    class Response:
        status = 200

        class content:
            @staticmethod
            async def iter_chunked(size):
                yield old_body

    class Session:
        @contextlib.asynccontextmanager
        async def get(self, url, allow_redirects):
            assert url.endswith("/version")
            yield Response()

        def post(self, *args, **kwargs):
            raise AssertionError("an older executor is never asked to apply")

    @contextlib.asynccontextmanager
    async def node_session(timeout=None):
        yield Session()

    events = []

    async def validator_apply(ssh, attempts=None, required_network_id=None):
        events.append(("validator_apply", required_network_id))
        return {}, None

    async def read_back(ssh, required_network_id):
        events.append(("read_back", required_network_id))
        return ({}, None) if rules_read == "present" else ({"missing": ["br-guarded-id"]}, "rental egress rules missing")

    monkeypatch.setattr(executor_api_client, "node_session", node_session)
    monkeypatch.setattr(executor_api_client, "_APPLIES_RENTAL_EGRESS", set())
    monkeypatch.setattr("services.task.checks.rental_egress_guard.apply_rental_egress_guard", validator_apply)
    monkeypatch.setattr("services.task.checks.rental_egress_guard.read_back_rental_egress", read_back)
    held = AsyncMock()
    monkeypatch.setattr(docker_service, "hold_node_until_probe_passes", held)
    client = Mock(ensure_network=AsyncMock(return_value="guarded-id"))
    guard = docker_service._guard_pod_network_before_start(
        docker_client=client,
        ssh_client=Mock(),
        network=rental_network_for("pod_a"),
        default_extra={},
        executor_uuid="exec-1",
        executor_info=Mock(uuid="exec-1", address="203.0.113.7", port=8080),
        miner_hotkey="miner-hotkey",
    )

    if rules_read == "present":
        assert await guard == "guarded-id"
        held.assert_not_awaited()
    else:
        with pytest.raises(docker_service_module.RentalEgressGuardRefused):
            await guard
        held.assert_awaited_once()
    assert events[:2] == [("validator_apply", "guarded-id"), ("read_back", "guarded-id")]
    assert [c[0] for c in client.method_calls] == ["ensure_network"]


@pytest.mark.real_egress_guard
@pytest.mark.asyncio
async def test_a_stalled_executor_apply_still_leaves_the_read_back_its_time(docker_service, monkeypatch):
    # stand 2544-29: an executor that never answers its apply does not use up the guard's deadline; rules already in
    # place are read back and the pod starts
    monkeypatch.setattr(docker_service_module, "PRE_START_GUARD_SECONDS", 0.4)
    monkeypatch.setattr(docker_service_module, "HELPER_TIMEOUT_SECONDS", 0.2)
    read = []

    async def read_back(ssh, required_network_id):
        read.append(required_network_id)
        return {}, None

    async def stalled_apply():
        await asyncio.sleep(5)

    monkeypatch.setattr("services.task.checks.rental_egress_guard.read_back_rental_egress", read_back)
    client = Mock(ensure_network=AsyncMock(return_value="guarded-id"))

    assert (
        await docker_service._guard_pod_network_before_start(
            docker_client=client,
            ssh_client=Mock(),
            network=rental_network_for("pod_a"),
            default_extra={},
            executor_apply=stalled_apply,
        )
        == "guarded-id"
    )
    assert read == ["guarded-id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("answered", [True, False])
async def test_a_command_that_answered_keeps_its_answer_when_the_close_stalls(monkeypatch, answered):
    # stand 2544-22: a read that already returned is not lost to a close that stalls (the preflight acts on it); a
    # command that never answered still times out
    monkeypatch.setattr(docker_service_module, "_OWN_SSH_CONNECTION_MARGIN_SEC", 0)
    listing = Mock(name="listing")
    conn = Mock()

    async def run(command):
        if not answered:
            await asyncio.sleep(5)
        return listing

    conn.run = run

    @contextlib.asynccontextmanager
    async def connect():
        yield conn
        await asyncio.sleep(5)  # the close never ends

    if answered:
        assert await docker_service_module._run_on_own_ssh_connection(connect, "true", 0.1) is listing
    else:
        with pytest.raises(TimeoutError):
            await docker_service_module._run_on_own_ssh_connection(connect, "true", 0.1)
    conn.abort.assert_called()


@pytest.mark.real_egress_guard
@pytest.mark.asyncio
async def test_a_bridge_reservation_that_stalls_is_the_guards_refusal(docker_service, monkeypatch):
    # gateway review at 98b4318: one deadline covers the whole guard, the reservation included, so a stall there is
    # a guard refusal the edit's undo records, not its own outer timeout
    monkeypatch.setattr(docker_service_module, "PRE_START_GUARD_SECONDS", 0.05)

    async def stalled_reserve(ssh, network, token):
        await asyncio.sleep(5)

    monkeypatch.setattr("services.task.checks.rental_egress_guard.reserve_pod_bridge", stalled_reserve)
    client = Mock(ensure_network=AsyncMock(return_value="guarded-id"))

    with pytest.raises(docker_service_module.RentalEgressGuardRefused):
        await docker_service._guard_pod_network_before_start(
            docker_client=client,
            ssh_client=Mock(),
            network=rental_network_for("pod_a"),
            default_extra={},
            hold=docker_service_module._PodBridgeHold(rental_network_for("pod_a")),
        )
    client.ensure_network.assert_not_awaited()


class _OneSessionSSH:
    """A connection with MaxSessions=1: a command opened while another runs on it is refused."""

    def __init__(self):
        self.busy = False

    @contextlib.asynccontextmanager
    async def session(self):
        if self.busy:
            raise RuntimeError("open failed: administratively prohibited")
        self.busy = True
        try:
            yield
        finally:
            self.busy = False


@pytest.mark.real_egress_guard
@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["create", "start"])
async def test_a_bridge_renewal_never_takes_the_session_the_guards_inventory_needs(docker_service, monkeypatch, path):
    # gateway review at 3b3c86b on lium-io#2352: on a node with MaxSessions=1, ensure_network returns while a renewal
    # would be in flight. Nothing is renewed before the guard passed (the reservation is 10 min, the guard at most 3),
    # so the guard's inventory gets the session and the pod starts once
    monkeypatch.setattr("services.task.checks.rental_egress_guard.BRIDGE_RESERVATION_RENEW_SECONDS", 0.01)
    borrowed = _OneSessionSSH()
    events: list = []

    async def renew(ssh, network, token):
        async with ssh.session():
            events.append("renew")
            await asyncio.sleep(0.2)

    async def guard(ssh, attempts=None, required_network_id=None):
        async with ssh.session():
            events.append("inventory")
        return {}, None

    monkeypatch.setattr("services.task.checks.rental_egress_guard.renew_pod_bridge", renew)
    monkeypatch.setattr("services.task.checks.rental_egress_guard.apply_rental_egress_guard", guard)

    class Client:
        async def ensure_network(self, name):
            await asyncio.sleep(0.05)  # several renewal periods
            return "guarded-id"

        async def run_container(self, spec):
            events.append("start")
            return "cid"

        async def start(self, *, container_name, network=None, network_id=None, timeout=None):
            events.append("start")

        async def container_identity(self, *, container_name):
            return "cid@2026-11-21T00:00:00Z"

        async def inspect_container_state(self, *, container_name):
            return SimpleNamespace(running=False, restarting=False)

    docker_service._restore_mount_and_sshd_after_start = AsyncMock()
    docker_service._pod_start_exclusion = lambda *args: contextlib.nullcontext()
    if path == "create":
        await docker_service._run_rental_docker_create_with_port_retry(
            docker_client=Client(),
            ssh_client=borrowed,
            run_spec=ContainerRunSpec(name="pod_a", image="img", network=rental_network_for("pod_a")),
            container_name="pod_a",
            default_extra={},
        )
    else:
        await docker_service._bring_up_existing_container(
            executor_info=Mock(uuid="exec-1"),
            private_key="private-key",
            docker_client=Client(),
            ssh_client=borrowed,
            container_name="pod_a",
            local_volume_path=None,
            pod_id="p",
            default_extra={},
        )

    assert [e for e in events if e != "renew"] == ["inventory", "start"]


@pytest.mark.real_egress_guard
@pytest.mark.asyncio
async def test_a_guarded_bridge_is_renewed_and_released_on_connections_of_its_own(docker_service, monkeypatch):
    # gateway review at 3b3c86b: once the guard passed, renewals and the release dial their own pinned connection,
    # each bounded and aborted at its deadline, never a session of the connection the create runs on
    monkeypatch.setattr("services.task.checks.rental_egress_guard.BRIDGE_RESERVATION_RENEW_SECONDS", 0.01)
    monkeypatch.setattr(docker_service_module, "BRIDGE_HOLD_COMMAND_SECONDS", 0.05)
    borrowed, own_sessions, on = Mock(), [], []

    @contextlib.asynccontextmanager
    async def own_ssh():
        own_sessions.append(Mock())
        yield own_sessions[-1]

    async def renew(ssh, network, token):
        on.append(("renew", ssh))
        await asyncio.Event().wait()  # a host that stopped answering

    async def release(ssh, network, token):
        on.append(("release", ssh))
        await asyncio.Event().wait()

    async def guard(ssh, attempts=None, required_network_id=None):
        on.append(("inventory", ssh))
        return {}, None

    monkeypatch.setattr("services.task.checks.rental_egress_guard.renew_pod_bridge", renew)
    monkeypatch.setattr("services.task.checks.rental_egress_guard.release_pod_bridge", release)
    monkeypatch.setattr("services.task.checks.rental_egress_guard.apply_rental_egress_guard", guard)

    class Client:
        async def ensure_network(self, name):
            return "guarded-id"

        async def run_container(self, spec):
            await asyncio.sleep(0.1)  # a renewal stalls meanwhile
            return "cid"

    await asyncio.wait_for(
        docker_service._run_rental_docker_create_with_port_retry(
            docker_client=Client(),
            ssh_client=borrowed,
            run_spec=ContainerRunSpec(name="pod_a", image="img", network=rental_network_for("pod_a")),
            container_name="pod_a",
            default_extra={},
            connect_own_ssh=own_ssh,
        ),
        2,
    )

    kinds = [kind for kind, _ in on]
    assert kinds[0] == "inventory" and "renew" in kinds and kinds[-1] == "release"
    assert all(ssh is not borrowed for _, ssh in on)
    # the guard's connection closed normally; every stalled renewal and the release were aborted at their deadline
    assert [ssh for _, ssh in on] == own_sessions
    assert not own_sessions[0].abort.called and all(own.abort.called for own in own_sessions[1:])


@pytest.mark.asyncio
async def test_a_held_bridge_reservation_is_renewed_until_its_release(monkeypatch):
    # gateway review at 98b4318: a reservation expires unless its live holder renews it
    monkeypatch.setattr("services.task.checks.rental_egress_guard.BRIDGE_RESERVATION_RENEW_SECONDS", 0.01)
    calls: list = []

    async def renew(ssh, network, token):
        calls.append("renew")

    async def release(ssh, network, token):
        calls.append("release")

    monkeypatch.setattr("services.task.checks.rental_egress_guard.renew_pod_bridge", renew)
    monkeypatch.setattr("services.task.checks.rental_egress_guard.release_pod_bridge", release)
    async with docker_service_module._pod_bridge_held(
        rental_network_for("pod_a"), lambda: contextlib.nullcontext(Mock())
    ) as hold:
        hold.guarded = True
        await asyncio.sleep(0.05)
    renewed = len(calls) - 1
    await asyncio.sleep(0.03)

    assert renewed >= 2 and calls[-1] == "release" and len(calls) == renewed + 1  # none after the release


@pytest.mark.asyncio
async def test_a_hold_with_no_time_left_before_its_callers_deadline_is_left_to_expire(monkeypatch):
    # gateway review at 2b4ddb8 on lium-io#2352: no release is dialed once the caller's deadline is within the margin
    calls: list = []

    async def release(ssh, network, token):
        calls.append("release")

    monkeypatch.setattr("services.task.checks.rental_egress_guard.release_pod_bridge", release)
    deadline = asyncio.get_running_loop().time() + docker_service_module._PRE_START_GUARD_DEADLINE_MARGIN_SECONDS
    async with docker_service_module._pod_bridge_held(
        rental_network_for("pod_a"), lambda: contextlib.nullcontext(Mock()), deadline
    ) as hold:
        hold.guarded = True

    assert calls == []


@pytest.mark.real_egress_guard
@pytest.mark.asyncio
async def test_a_slow_guard_never_uses_up_the_port_retry_budget(docker_service, monkeypatch):
    # the port retries' budget starts after the guard: a guard as slow as the budget still leaves its retry
    monkeypatch.setattr(docker_service_module, "_PORT_ALLOCATED_RETRY_BUDGET_SEC", 0.2)
    monkeypatch.setattr(docker_service_module, "_PORT_ALLOCATED_RETRY_SLEEP_SEC", 0)
    real_sleep = asyncio.sleep

    async def slow_guard(**kwargs):
        await real_sleep(0.3)

    monkeypatch.setattr(docker_service, "_guard_pod_network_before_start", slow_guard)
    runs: list = []

    class Client:
        async def run_container(self, spec):
            runs.append(spec.network)
            if len(runs) == 1:
                raise Exception(_PORT_ALLOCATED_ERR)
            return "cid"

    container_id = await docker_service._run_rental_docker_create_attempts(
        docker_client=Client(),
        ssh_client=Mock(),
        run_spec=ContainerRunSpec(name="pod_a", image="img", network=rental_network_for("pod_a")),
        container_name="pod_a",
        default_extra={},
        flatten_lease=None,
    )

    assert container_id == "cid" and len(runs) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("inspect_error", "expected"),
    [
        (RentalDockerTransportNotReopened("transport could not be re-opened"), RentalDockerTransportNotReopened),
        (Exception("read timed out"), RuntimeError),
    ],
)
async def test_final_state_inspect_keeps_a_refused_ssh_reopen_as_the_diagnosis(monkeypatch, inspect_error, expected):
    from services import docker_service as module

    monkeypatch.setattr(module, "FINAL_STATE_INSPECT_RETRY_DELAY_S", 0)
    client = Mock(inspect_container_state=AsyncMock(side_effect=inspect_error))

    with pytest.raises(expected) as raised:
        await module._raise_unless_running_before_created(client, container_name="pod_x", container_id="abc")

    assert module.is_transport_not_reopened(raised.value) is (expected is RentalDockerTransportNotReopened)


_FAKE_DOCKER = """#!/bin/sh
# a host Docker CLI over files: running, started_at, paused; every call is logged
s={state}
echo "$*" >> "$s/calls"
case "$1" in
  pause) [ "$(cat "$s/running")" = true ] || exit 1; echo true > "$s/paused" ;;
  unpause) echo false > "$s/paused" ;;
  kill) echo false > "$s/running" ;;
  inspect) case "$3" in
    *Running*) cat "$s/running" ;;
    *StartedAt*) cat "$s/started_at" ;;
    *Pid*) echo {pid} ;;
  esac ;;
esac
"""


def _run_fence(tmp_path, *, expected_mount, started_at="T1", running="true"):
    state = tmp_path / "state"
    state.mkdir(parents=True)
    (state / "running").write_text(running + "\n")
    (state / "started_at").write_text("T1\n")
    (state / "paused").write_text("false\n")
    docker = tmp_path / "docker"
    docker.write_text(_FAKE_DOCKER.format(state=state, pid=os.getpid()))  # this process: no /lium-cipher mount (2)
    docker.chmod(0o755)
    command = docker_service_module._fenced_stop_command("pod-id", "cid", started_at, "/workspace", expected_mount)
    command = command.replace("/usr/bin/docker", str(docker)).replace("/proc/1/root/run/lock/", f"{tmp_path.parent}/")
    exit_code = subprocess.run(["sh", "-c", command], timeout=30).returncode
    calls = (state / "calls").read_text().splitlines() if (state / "calls").exists() else []
    return exit_code, calls, (state / "paused").read_text().strip(), (state / "running").read_text().strip()


def test_the_fenced_stop_kills_only_the_same_paused_run_and_otherwise_leaves_it_running(tmp_path):
    # same run, same mount class: paused, re-read, killed
    code, calls, _, running = _run_fence(tmp_path / "same", expected_mount=2)
    assert code == 0 and calls[0] == "pause cid" and "kill cid" in calls and running == "false"

    # a start landed after the retry's read (lock lapsed or never taken): StartedAt differs, nothing killed, unpaused
    code, calls, paused, running = _run_fence(tmp_path / "restarted", expected_mount=2, started_at="T0")
    assert code == 4 and "kill cid" not in calls and paused == "false" and running == "true"

    # the mount table no longer matches what the retry read: not proven, nothing killed, unpaused
    code, calls, paused, running = _run_fence(tmp_path / "changed", expected_mount=1)
    assert code == 3 and "kill cid" not in calls and paused == "false" and running == "true"

    # already stopped: nothing to do
    code, calls, _, _ = _run_fence(tmp_path / "stopped", expected_mount=2, running="false")
    assert code == 0 and "kill cid" not in calls


def test_a_start_holding_the_host_start_lock_fails_the_fence_whatever_the_redis_lock_did(tmp_path):
    # (c)/(d): the start could not take the Redis lock (or its lease lapsed) and went ahead; it still holds the pod's
    # host start lock from before its `docker start` to its remount, so the fence stops nothing until it is done
    hold = docker_service_module._pod_start_fence_hold_command("pod-id")
    hold = hold.replace("/proc/1/root/run/lock/", f"{tmp_path}/")
    holder = subprocess.Popen(["sh", "-c", hold], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        code, calls, paused, running = _run_fence(tmp_path / "during", expected_mount=2)
        assert code == 4 and calls == [] and running == "true"  # not even paused
    finally:
        holder.stdin.close()  # the start's SSH session closes (done, or its validator died)
        holder.wait(timeout=10)

    code, calls, _, running = _run_fence(tmp_path / "after", expected_mount=2)
    assert code == 0 and "kill cid" in calls and running == "false"


@pytest.mark.real_egress_guard
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stall", "capable", "synthetic_probe", "marked"),
    [
        ("read_back", True, True, True),  # PR review 2544-33: a cut inside the executor's read-back
        ("executor_apply", True, True, True),  # stand 1201n 33-b: a cut inside the executor's signed apply
        ("run_container", True, True, False),  # stand 1201n 33-d: the guard returned; the start's own stall
        ("read_back", True, False, False),  # a customer create is no probe
        ("ensure_network", True, True, False),  # 2544-39: the bridge set-up fails the probe as on main
        ("validator_write", False, True, False),  # 2544-39: an older executor's validator-side write, as on main
        ("read_back", False, True, True),  # the read-back after an older executor's validator-side write
    ],
)
async def test_only_a_probe_cut_inside_the_executors_pre_start_guard_is_marked_as_in_rental_egress(
    docker_service, monkeypatch, stall, capable, synthetic_probe, marked
):
    from services import docker_service as module

    async def hang(*args, **kwargs):
        await asyncio.sleep(3600)

    async def read_back(ssh, network_id):
        if stall == "read_back":
            await hang()
        return {}, None

    async def validator_write(ssh, attempts=None, required_network_id=None):
        if stall == "validator_write":
            await hang()
        return {}, None

    async def executor_apply():
        if stall == "executor_apply":
            await hang()
        return True

    monkeypatch.setattr("services.task.checks.rental_egress_guard.read_back_rental_egress", read_back)
    monkeypatch.setattr("services.task.checks.rental_egress_guard.apply_rental_egress_guard", validator_write)

    class Client:
        async def ensure_network(self, name, host_networks=None):
            if stall == "ensure_network":
                await hang()
            return "guarded-id"

        async def run_container(self, spec):
            if stall == "run_container":
                await hang()
            return "cid"

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            docker_service._run_rental_docker_create_attempts(
                docker_client=Client(),
                ssh_client=Mock(),
                run_spec=ContainerRunSpec(name="pod_cut", image="img", network=rental_network_for("pod_cut")),
                container_name="pod_cut",
                default_extra={},
                flatten_lease=[],
                pod_id="cut",
                synthetic_probe=synthetic_probe,
                executor_apply=executor_apply if capable else None,
            ),
            timeout=0.05,
        )
    assert module.probe_create_was_in_rental_egress("cut") is marked
    assert module._PROBE_CREATES_IN_RENTAL_EGRESS == set()


@pytest.mark.real_egress_guard
@pytest.mark.asyncio
async def test_a_probe_cut_while_the_guards_own_connection_closes_is_marked_as_in_rental_egress(
    docker_service, monkeypatch
):
    """stand 1201n 33-c: the read-back returned, then the guard's own SSH connection's close stalls."""
    from services import docker_service as module

    async def read_back(ssh, network_id):
        return {}, None

    monkeypatch.setattr("services.task.checks.rental_egress_guard.read_back_rental_egress", read_back)

    class SlowClose:
        async def __aenter__(self):
            return Mock()

        async def __aexit__(self, *exc):
            await asyncio.sleep(3600)

    class Client:
        async def ensure_network(self, name, host_networks=None):
            return "guarded-id"

    async def executor_apply():
        return True

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            docker_service._guard_pod_network_before_start(
                docker_client=Client(),
                ssh_client=None,
                network=rental_network_for("pod_cut"),
                default_extra={},
                connect=SlowClose,
                executor_apply=executor_apply,
                probe_pod_id="cut",
            ),
            timeout=0.05,
        )
    assert module.probe_create_was_in_rental_egress("cut") is True
    assert module._PROBE_CREATES_IN_RENTAL_EGRESS == set()


@pytest.mark.skip(reason="7 Dec 2026: a missed read falls back to the validator's apply; restore with the fail-closed read")
@pytest.mark.real_egress_guard
@pytest.mark.asyncio
async def test_a_probe_whose_read_back_returns_rules_missing_stays_marked_through_the_failed_create_cleanup(
    docker_service, monkeypatch
):
    """stand 2544-33 variant e: a read-back that returns (not raises) rules-missing refuses the start; a cut in the
    failed-create cleanup after that refusal is still the guard's verdict, so the mark outlives the guard's return"""
    from services import docker_service as module

    async def read_back(ssh, network_id):
        return {}, "rules missing on br-pod"

    monkeypatch.setattr("services.task.checks.rental_egress_guard.read_back_rental_egress", read_back)

    class Client:
        async def ensure_network(self, name, host_networks=None):
            return "guarded-id"

    async def executor_apply():
        return True

    with pytest.raises(module._RentalEgressRulesMissing):
        await docker_service._guard_pod_network_before_start(
            docker_client=Client(),
            ssh_client=Mock(),
            network=rental_network_for("pod_cut"),
            default_extra={},
            executor_apply=executor_apply,
            probe_pod_id="cut",
        )
    assert module.probe_create_was_in_rental_egress("cut") is True
    assert module._PROBE_CREATES_IN_RENTAL_EGRESS == set()


@pytest.mark.real_egress_guard
@pytest.mark.asyncio
async def test_a_pod_bridge_with_docker_pools_used_up_is_retried_with_the_hosts_own_routes(docker_service, monkeypatch):
    events: list = []

    async def guard(ssh, attempts=None, required_network_id=None):
        return {}, None

    async def host_routes(ssh):
        events.append("host_routes")
        return ["10.200.0.0/24"]

    monkeypatch.setattr("services.task.checks.rental_egress_guard.apply_rental_egress_guard", guard)
    monkeypatch.setattr("services.task.checks.rental_egress_guard.read_host_ipv4_networks", host_routes)

    class Client:
        async def ensure_network(self, name, host_networks=None):
            events.append(("ensure_network", host_networks))
            if host_networks is None:
                raise RentalDockerOperationError("all predefined address pools have been fully subnetted")
            return "guarded-id"

        async def run_container(self, spec):
            events.append(("run_container", spec.network_id))
            return "cid"

    spec = ContainerRunSpec(name="pod_a", image="img", network=rental_network_for("pod_a"))
    await docker_service._run_rental_docker_create_attempts(
        docker_client=Client(),
        ssh_client=Mock(),
        run_spec=spec,
        container_name="pod_a",
        default_extra={},
        flatten_lease=None,
    )

    assert events == [
        ("ensure_network", None),
        "host_routes",
        ("ensure_network", ["10.200.0.0/24"]),
        ("run_container", "guarded-id"),
    ]
