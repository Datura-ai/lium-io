"""DAH-1524 — deploy-time optimizations for cached-template pods.

Covers (from the plan's Test Plan):
- Pull-skip (#1): skip when image present, pull when absent, fail-open on probe
  error, and `check=False` on the inspect probe.
- SSH bootstrap (#2): run the idempotent bootstrap for the default rental path
  (`ships_sshd` None/False), and SKIP it for templates that set `ships_sshd`
  (DAH-2265) — the image ships+starts sshd itself, so the validator only
  re-ensures ~/.ssh for key injection. Includes the DEFAULT-PATH REGRESSION
  GUARD. When `ships_sshd` is set with `enable_jupyter`, the validator forwards
  JUPYTER_PASSWORD as a docker-run env var instead of running run_jupyter — that
  is the only Jupyter variable the image's start.sh reads — and falls back to
  run_jupyter if the mapped docker port is not the 8888 the image hardcodes.
- Profile summary log (#3): emitted once on success, survives the mixed-shape
  profilers list, and NOT emitted on the failure path.
- Backward compat: payloads omitting `ships_sshd` deserialize with None.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from datura.requests.miner_requests import ExecutorSSHInfo
from payload_models.payloads import (
    ContainerCreated,
    ContainerCreateRequest,
    CustomOptions,
    FailedContainerRequest,
    PayloadPortMapping,
)
from services.docker_service import DockerService
from services.rental_docker_sdk import ContainerExecResult, ContainerStateSnapshot, build_gpu_docker_config
from ssh_channel_double import create_process_answering_through

# ------------------------------------------------------------------
# Fixtures / helpers
# ------------------------------------------------------------------


@pytest.fixture
def svc():
    return DockerService(
        ssh_service=Mock(),
        redis_service=Mock(mget=AsyncMock(side_effect=lambda keys: [None] * len(keys)), set=AsyncMock(), write_atomically=AsyncMock(), get_rented_machine=AsyncMock(return_value=None), rented_machines_synced=AsyncMock(return_value=True)),
        attestation_service=Mock(),
    )


class _ConnCtx:
    def __init__(self, ssh):
        self.ssh = ssh

    async def __aenter__(self):
        return self.ssh

    async def __aexit__(self, *exc):
        return None


def _ssh_result(exit_status: int = 0, stdout: str = "", stderr: str = ""):
    r = Mock()
    r.exit_status = exit_status
    r.stdout = stdout
    r.stderr = stderr
    return r


def _ssh_client(*, inspect_exit: int = 0, inspect_raises: bool = False):
    """AsyncMock ssh connection plus SDK image-probe controls.

    The image presence probe moved from host-side `docker image inspect` to
    Docker SDK data calls; keep the old test inputs so the test intent stays
    readable while `_patch_happy` maps them onto the fake SDK client.
    """
    client = AsyncMock()
    client.image_exists_result = inspect_exit == 0
    client.image_exists_error = RuntimeError("probe boom") if inspect_raises else None

    def _side(cmd, *args, **kwargs):
        if cmd == "cat /proc/sys/kernel/pid_max":
            return _ssh_result(exit_status=0, stdout="4194304\n")
        return _ssh_result(exit_status=0)

    client.run = AsyncMock(side_effect=_side)

    # a bounded command opens its channel with create_process; route it through run so it is recorded
    async def _create_process(command: str):
        return Mock(wait=lambda: client.run(command), wait_closed=AsyncMock())

    client.create_process = _create_process
    return client


class _FakeRentalDockerClient:
    def __init__(self, *, image_exists_result: bool, image_exists_error=None):
        self.image_exists_result = image_exists_result
        self.image_exists_error = image_exists_error
        self.image_exists_calls = []
        self.repo_digests = ("image@sha256:current",)
        self.pulled_images = []
        self.run_specs = []
        self.exec_specs = []
        self.login_calls = []
        self.login_error = None
        self.pull_error = None

    async def login(self, *, username: str, password: str, image: str) -> None:
        self.login_calls.append({"username": username, "password": password, "image": image})
        if self.login_error is not None:
            raise self.login_error

    async def image_exists(self, *, image: str) -> bool:
        self.image_exists_calls.append(image)
        if self.image_exists_error is not None:
            raise self.image_exists_error
        return self.image_exists_result

    async def image_runs_shell(self, *, image: str, runtime: str | None = None) -> bool:
        return True

    async def local_image_repo_digests(self, *, image: str) -> tuple[str, ...] | None:
        return self.repo_digests if await self.image_exists(image=image) else None

    async def registry_digest(self, *, image: str, auth_config: dict[str, str] | None = None) -> str:
        return "sha256:current"

    async def pull(self, *, image: str) -> None:
        self.pulled_images.append(image)
        if self.pull_error is not None:
            raise self.pull_error

    async def run_container(self, spec) -> None:
        self.run_specs.append(spec)

    async def exec_in_container(self, spec) -> ContainerExecResult:
        self.exec_specs.append(spec)
        return ContainerExecResult(exit_status=0)

    async def inspect_container_state(self, *, container_name: str) -> ContainerStateSnapshot:
        return ContainerStateSnapshot(
            status="running", running=True, restarting=False, exit_code=0, restart_count=0, error=None,
            oom_killed=False,
        )

    async def container_identity(self, *, container_name: str) -> str | None:
        return "cid@2026-11-16T14:03:00Z"


class _FakeRentalDockerFactory:
    def __init__(self, client):
        self.client = client

    def connect(self, *, executor_info: ExecutorSSHInfo, private_key: str):
        return self

    async def __aenter__(self):
        return self.client

    async def __aexit__(self, *exc):
        return None


def _payload(**over) -> ContainerCreateRequest:
    base = dict(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        docker_image="daturaai/pytorch:1.0.0",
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
    base.update(over)
    return ContainerCreateRequest(**base)


def _executor_info(payload: ContainerCreateRequest) -> ExecutorSSHInfo:
    return ExecutorSSHInfo(
        uuid=payload.executor_id,
        address="127.0.0.1",
        port=8080,
        ssh_username="root",
        ssh_port=2200,
        python_path="/usr/bin/python",
        root_dir="/root/app",
        ssh_host_key="ssh-ed25519 AAAATESTKEY",
    )


def _patch_happy(svc, monkeypatch, ssh_client):
    """Stub the whole deploy flow so only the new branch logic is exercised and
    create_container reaches a real ContainerCreated."""
    docker_client = _FakeRentalDockerClient(
        image_exists_result=ssh_client.image_exists_result,
        image_exists_error=ssh_client.image_exists_error,
    )
    svc.rental_docker_client_factory = _FakeRentalDockerFactory(docker_client)
    monkeypatch.setattr(
        "services.docker_service.asyncssh.connect",
        Mock(return_value=_ConnCtx(ssh_client)),
    )
    monkeypatch.setattr("services.docker_service.asyncssh.import_private_key", Mock())
    monkeypatch.setattr(
        "services.docker_service.build_gpu_docker_config_for_executor",
        AsyncMock(return_value=build_gpu_docker_config(["GPU-test"])),
    )
    svc.ssh_service.decrypt_payload = Mock(return_value="private-key")
    svc.redis_service.add_pending_pod = AsyncMock()
    svc.redis_service.remove_pending_pod = AsyncMock()
    svc.redis_service.add_rented_pod = AsyncMock()
    lock = AsyncMock()
    lock.__aenter__ = AsyncMock(return_value=lock)
    lock.__aexit__ = AsyncMock(return_value=None)
    svc.redis_service.acquire_executor_lock = Mock(return_value=lock)
    monkeypatch.setattr(svc, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr(
        svc, "generate_portMappings",
        AsyncMock(return_value=([(22, 20001, 20001)], None)),
    )
    monkeypatch.setattr(svc, "clean_existing_containers", AsyncMock(return_value=[]))
    monkeypatch.setattr(svc, "clean_stale_vloopback_volumes", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        svc, "resolve_volume_sizing",
        AsyncMock(return_value=Mock(volume_limit_gb=10, storage_limit_gb=20)),
    )
    monkeypatch.setattr(svc, "create_local_volume", AsyncMock())
    monkeypatch.setattr(
        svc, "wait_for_port_check_containers",
        AsyncMock(return_value=(True, "ok")),
    )
    monkeypatch.setattr(svc, "_run_rental_docker_create_with_port_retry", AsyncMock(return_value="cid"))
    monkeypatch.setattr(svc, "check_container_running", AsyncMock(return_value=True))
    monkeypatch.setattr(
        svc,
        "install_open_ssh_server_and_start_ssh_service_with_rental_docker",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(svc, "run_jupyter", AsyncMock())
    monkeypatch.setattr(svc, "execute_and_stream_logs", AsyncMock(return_value=(True, "")))
    monkeypatch.setattr(svc, "stream_log", AsyncMock())
    monkeypatch.setattr(svc, "finish_stream_logs", AsyncMock())
    monkeypatch.setattr(svc, "handle_stream_logs", AsyncMock())


async def _run(svc, payload):
    return await svc.create_container(
        payload=payload,
        executor_info=_executor_info(payload),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )


def _docker_client(svc):
    return svc.rental_docker_client_factory.client


def _created_run_spec(svc):
    """The ContainerRunSpec handed to _run_rental_docker_create_with_port_retry
    (carries the create-time `docker run` environment)."""
    return svc._run_rental_docker_create_with_port_retry.await_args.kwargs["run_spec"]


@pytest.mark.parametrize(
    ("image_default", "probes"),
    [(((), ("/sbin/init",)), 0), ((("/lib/systemd/systemd",), ()), 0), (None, 0), (((), ("python", "app.py")), 1)],
    ids=["init", "systemd", "image_not_read", "wrapped"],
)
@pytest.mark.parametrize("is_sysbox", [False, True])
@pytest.mark.asyncio
async def test_the_shell_probe_runs_only_for_a_command_that_gets_wrapped(
    svc, monkeypatch, image_default, probes, is_sysbox
):
    # review lio#2768, #3081: the probe costs a container start in the create path, on Sysbox (every listed node) too
    _patch_happy(svc, monkeypatch, _ssh_client())
    client = _docker_client(svc)
    client.image_default_command = AsyncMock(
        return_value=image_default, side_effect=None if image_default else RuntimeError("inspect failed")
    )
    client.image_runs_shell = AsyncMock(return_value=True)

    await _run(svc, _payload(is_sysbox=is_sysbox))

    assert client.image_runs_shell.await_count == probes
    if probes:
        assert client.image_runs_shell.await_args.kwargs["runtime"] == ("sysbox-runc" if is_sysbox else None)
    assert _created_run_spec(svc).init is bool(probes)


# ------------------------------------------------------------------
# #1 — pull-skip
# ------------------------------------------------------------------


def test_a_rental_sent_without_a_memory_limit_is_capped_below_host_ram():
    """A legacy pod row (ram_total 0) arrives as memory_gb 0; the limit becomes host RAM less the 8 GiB host
    reserve, so the renter cannot starve the executor of memory. 64 GiB host - 8 GiB = 56 GiB."""
    assert DockerService._rental_memory_gb(0, 64 * 1024 * 1024) == 56


def test_the_host_reserve_is_max_8_gib_or_10_percent_of_host_ram():
    """The reserve covers what the host uses outside the pod's cgroup: an idle 376.5 GiB 8-GPU host used 14.2 GiB,
    more than the old 3 % (11.3 GiB). Now 10 %, 37.65 GiB, leaves the pod 338 GiB; a 64 GiB host keeps the 8 GiB
    floor, as the backend (POD_RAM_RESERVE_GB 8). The backend lists the same figures (models.executor.pod_ram_total_kib), so a pod at the listed RAM is
    never cut below it: the backend's 338 GiB for the 376.5 GiB host passes unclamped."""
    host_kib = int(376.5 * 1024 * 1024)
    assert DockerService._rental_memory_gb(0, host_kib) == 338
    assert DockerService._rental_memory_gb(338, host_kib) == 338
    assert DockerService._rental_memory_gb(0, 64 * 1024 * 1024) == 64 - 8
    assert DockerService._rental_memory_gb(0, 16 * 1024 * 1024) == 16 - 8


def test_the_host_reserve_is_at_most_128_gib():
    # 10 % of a 4,012 GiB host would keep back 401 GiB
    host_kib = 4012 * 1024 * 1024
    assert DockerService._rental_memory_gb(0, host_kib) == 4012 - 128
    assert DockerService._rental_memory_gb(0, host_kib, 0.5) == (4012 - 128) // 2
    # the same limit on either side of the size where 10 % is 128 GiB
    assert DockerService._rental_memory_gb(0, 1280 * 1024 * 1024) == 1280 - 128
    assert DockerService._rental_memory_gb(0, 1290 * 1024 * 1024) == 1290 - 128


def test_a_rental_with_a_memory_limit_keeps_the_backend_value():
    assert DockerService._rental_memory_gb(8, 64 * 1024 * 1024) == 8
    # unreadable host RAM keeps the backend's limit, as before
    assert DockerService._rental_memory_gb(64, None) == 64


def test_a_backend_memory_limit_at_or_above_host_ram_is_clamped_below_it():
    """ticket-0903: a pod limit of 64 GiB on a host with 65290844 KiB (~62.3 GiB) let the renter push the host into
    a global OOM. The limit is clamped to host RAM less the reserve: 62.3 - 8 = 54 GiB."""
    assert DockerService._rental_memory_gb(64, 65290844) == 54
    assert DockerService._rental_memory_gb(62, 65290844) == 54


def test_a_split_host_backend_memory_limit_is_clamped_to_its_gpu_share():
    """Review 5713873335: two 4-of-8-GPU pods sized on 68 GiB saved specs get 32 GiB each; on a 62.3 GiB host
    they sum above its RAM. Each is clamped to its share: (62.3 - 8) * 4/8 = 27 GiB."""
    assert DockerService._rental_memory_gb(32, 65290844, 0.5) == 27
    # a limit already under its share is kept
    assert DockerService._rental_memory_gb(16, 65290844, 0.5) == 16


def test_an_unreadable_host_ram_leaves_a_limitless_rental_as_it_was():
    # host RAM unreadable -> the backend's falsy value is kept, so the rental stays limitless as before
    assert not DockerService._rental_memory_gb(0, None)
    assert DockerService._rental_memory_gb(None, None) is None


def test_a_split_host_legacy_rental_gets_its_gpu_share_of_host_ram():
    """Review finding #1534: on a split host the fallback follows the backend's (host - reserve) * share
    (models.executor.pod_ram_total_kib). A 4-of-8 rental on a 64 GiB host gets (64 - 8) * 0.5 = 28 GiB, so
    two such legacy pods sum to 56 GiB — the whole host less the reserve — and cannot together exceed it
    and OOM the executor, as they would if each were capped near the full host RAM."""
    half = DockerService._rental_memory_gb(0, 64 * 1024 * 1024, 0.5)
    assert half == 28
    assert half * 2 <= DockerService._rental_memory_gb(0, 64 * 1024 * 1024, 1.0)


def test_the_gpu_share_is_clamped_into_range():
    # a share over 1 (never expected) cannot exceed the whole-host cap; a non-positive share floors at 1 GiB
    assert DockerService._rental_memory_gb(0, 64 * 1024 * 1024, 2.0) == 56
    assert DockerService._rental_memory_gb(0, 64 * 1024 * 1024, 0.0) == 1


@pytest.mark.asyncio
async def test_read_host_gpu_count_counts_device_nodes(svc):
    ssh_client = AsyncMock()
    ssh_client.create_process = create_process_answering_through(lambda command: ssh_client.run(command))
    ssh_client.run = AsyncMock(return_value=_ssh_result(stdout="8\n"))
    assert await svc._read_host_gpu_count(ssh_client) == 8


@pytest.mark.asyncio
async def test_read_host_gpu_count_returns_none_when_zero_or_unreadable(svc):
    ssh_client = AsyncMock()
    ssh_client.create_process = create_process_answering_through(lambda command: ssh_client.run(command))
    ssh_client.run = AsyncMock(return_value=_ssh_result(stdout="0\n"))
    assert await svc._read_host_gpu_count(ssh_client) is None
    ssh_client.run = AsyncMock(return_value=_ssh_result(exit_status=1))
    assert await svc._read_host_gpu_count(ssh_client) is None


@pytest.mark.asyncio
async def test_read_host_ram_kib_parses_memtotal(svc):
    ssh_client = AsyncMock()
    ssh_client.create_process = create_process_answering_through(lambda command: ssh_client.run(command))
    ssh_client.run = AsyncMock(return_value=_ssh_result(stdout="MemTotal:       67108864 kB\nMemFree: 1 kB\n"))
    assert await svc._read_host_ram_kib(ssh_client) == 67108864


@pytest.mark.asyncio
async def test_read_host_ram_kib_returns_none_when_the_read_fails(svc):
    ssh_client = AsyncMock()
    ssh_client.create_process = create_process_answering_through(lambda command: ssh_client.run(command))
    ssh_client.run = AsyncMock(return_value=_ssh_result(exit_status=1))
    assert await svc._read_host_ram_kib(ssh_client) is None


@pytest.mark.asyncio
async def test_rental_is_refused_when_the_host_pid_max_cannot_be_read(svc, monkeypatch):
    """An unreadable kernel.pid_max fails closed, and before any host side-effect.

    Review finding on #1531: the refusal must sit ahead of local-volume creation and the filler
    GPU power cap, or a refusal leaks a volume / leaves GPUs capped with no container. Only the
    pid_max read fails here (every other command succeeds) so the flow reaches the read, and we
    assert create_local_volume was never awaited — it runs before the volume (and the later
    power cap), so neither is reached.
    """
    ssh_client = _ssh_client(inspect_exit=0)
    _patch_happy(svc, monkeypatch, ssh_client)
    monkeypatch.setattr("services.docker_service.settings.RENTAL_PIDS_LIMIT_PER_CPU", 4096)

    def _only_pid_max_fails(cmd, *a, **k):
        if cmd == "cat /proc/sys/kernel/pid_max":
            return _ssh_result(exit_status=1)
        return _ssh_result(exit_status=0)
    ssh_client.run = AsyncMock(side_effect=_only_pid_max_fails)

    result = await _run(svc, _payload())

    assert not isinstance(result, ContainerCreated)
    assert _docker_client(svc).run_specs == []
    svc.create_local_volume.assert_not_awaited()


@pytest.mark.asyncio
async def test_rental_is_refused_when_the_host_pid_max_is_too_low_for_the_margin(svc, monkeypatch):
    """A readable but tiny kernel.pid_max also fails closed before any host side-effect.

    Review finding on #1531: a host whose pid_max cannot reserve RENTAL_PIDS_LIMIT_HOST_MARGIN
    (here 512 with the 4096 default margin) would otherwise hand the container every PID.
    """
    ssh_client = _ssh_client(inspect_exit=0)
    _patch_happy(svc, monkeypatch, ssh_client)
    monkeypatch.setattr("services.docker_service.settings.RENTAL_PIDS_LIMIT_PER_CPU", 4096)

    def _tiny_pid_max(cmd, *a, **k):
        if cmd == "cat /proc/sys/kernel/pid_max":
            return _ssh_result(exit_status=0, stdout="512\n")
        return _ssh_result(exit_status=0)
    ssh_client.run = AsyncMock(side_effect=_tiny_pid_max)

    result = await _run(svc, _payload())

    assert not isinstance(result, ContainerCreated)
    assert _docker_client(svc).run_specs == []
    svc.create_local_volume.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_legacy_rental_is_refused_when_the_host_ram_cannot_be_read(svc, monkeypatch):
    """Review finding #1534: a legacy ram_total 0 pod (memory_gb 0) whose host MemTotal is unreadable
    fails closed BEFORE any host side-effect, like host_pid_max. Falling through to no mem_limit is the
    exact fail-open the limit exists to close, and the host contention that delays this SSH probe is when
    a limitless renter can OOM the executor. Only the meminfo read fails here, so the flow reaches it and
    no volume or container is created."""
    ssh_client = _ssh_client(inspect_exit=0)
    _patch_happy(svc, monkeypatch, ssh_client)

    def _only_meminfo_fails(cmd, *a, **k):
        if cmd == "cat /proc/sys/kernel/pid_max":
            return _ssh_result(exit_status=0, stdout="4194304\n")
        if cmd == "cat /proc/meminfo":
            return _ssh_result(exit_status=1)
        return _ssh_result(exit_status=0)
    ssh_client.run = AsyncMock(side_effect=_only_meminfo_fails)

    result = await _run(svc, _payload(memory_gb=0))

    assert not isinstance(result, ContainerCreated)
    assert _docker_client(svc).run_specs == []
    svc.create_local_volume.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_legacy_rental_probe_failure_leaves_the_filler_in_place(svc, monkeypatch):
    """Review finding #1534 (round 2): the host-limit probes must run BEFORE the stale-container
    cleanup, not after. clean_existing_containers force-removes a co-tenant filler (an irreversible
    `docker rm`); if the probe failed after that, the host would be left with neither the filler nor
    the new rental. Only the meminfo read fails here, so the refusal must happen with
    clean_existing_containers never awaited — the filler is still running."""
    ssh_client = _ssh_client(inspect_exit=0)
    _patch_happy(svc, monkeypatch, ssh_client)

    def _only_meminfo_fails(cmd, *a, **k):
        if cmd == "cat /proc/sys/kernel/pid_max":
            return _ssh_result(exit_status=0, stdout="4194304\n")
        if cmd == "cat /proc/meminfo":
            return _ssh_result(exit_status=1)
        return _ssh_result(exit_status=0)
    ssh_client.run = AsyncMock(side_effect=_only_meminfo_fails)

    result = await _run(svc, _payload(memory_gb=0))

    assert not isinstance(result, ContainerCreated)
    svc.clean_existing_containers.assert_not_awaited()
    svc.create_local_volume.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_split_legacy_rental_is_refused_when_the_host_gpu_count_cannot_be_read(svc, monkeypatch):
    """Review finding #1534: a legacy split rental whose host GPU count is unreadable fails closed too —
    without it the GPU share is unknown, so sizing to the whole host (less reserve) would hand each of two
    co-tenant legacy pods near all of host RAM. Only the GPU-count read fails here."""
    ssh_client = _ssh_client(inspect_exit=0)
    _patch_happy(svc, monkeypatch, ssh_client)

    def _only_gpu_count_fails(cmd, *a, **k):
        if cmd == "cat /proc/sys/kernel/pid_max":
            return _ssh_result(exit_status=0, stdout="4194304\n")
        if cmd == "cat /proc/meminfo":
            return _ssh_result(exit_status=0, stdout="MemTotal:       67108864 kB\n")
        if cmd == "ls -1d /dev/nvidia[0-9]* 2>/dev/null | wc -l":
            return _ssh_result(exit_status=1)
        return _ssh_result(exit_status=0)
    ssh_client.run = AsyncMock(side_effect=_only_gpu_count_fails)

    result = await _run(svc, _payload(memory_gb=0, gpu_uuids=["GPU-a", "GPU-b"]))

    assert not isinstance(result, ContainerCreated)
    svc.create_local_volume.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_split_legacy_rental_is_sized_to_its_gpu_share(svc, monkeypatch):
    """The create flow reads host RAM and host GPU count for a legacy ram_total 0 split rental and sizes
    the mem_limit to the rented GPUs' share: 4 of 8 GPUs on a 64 GiB host -> (64 - 8) * 4/8 = 28 GiB."""
    ssh_client = _ssh_client(inspect_exit=0)
    _patch_happy(svc, monkeypatch, ssh_client)

    def _host_reads(cmd, *a, **k):
        if cmd == "cat /proc/sys/kernel/pid_max":
            return _ssh_result(exit_status=0, stdout="4194304\n")
        if cmd == "cat /proc/meminfo":
            return _ssh_result(exit_status=0, stdout="MemTotal:       67108864 kB\n")
        if cmd == "ls -1d /dev/nvidia[0-9]* 2>/dev/null | wc -l":
            return _ssh_result(exit_status=0, stdout="8\n")
        return _ssh_result(exit_status=0)
    ssh_client.run = AsyncMock(side_effect=_host_reads)

    result = await _run(svc, _payload(memory_gb=0, gpu_uuids=["GPU-a", "GPU-b", "GPU-c", "GPU-d"]))

    assert isinstance(result, ContainerCreated)
    assert _created_run_spec(svc).memory_gb == 28


@pytest.mark.asyncio
async def test_a_sent_split_memory_limit_above_its_share_of_host_ram_is_clamped_in_the_run_spec(svc, monkeypatch):
    """Review 5713873335: the create flow reads host RAM and GPU count for a rental sent WITH a limit too, and
    the run spec carries the clamped value: 32 GiB sent for 4 of 8 GPUs on a 62.3 GiB host -> 27 GiB."""
    ssh_client = _ssh_client(inspect_exit=0)
    _patch_happy(svc, monkeypatch, ssh_client)

    def _host_reads(cmd, *a, **k):
        if cmd == "cat /proc/sys/kernel/pid_max":
            return _ssh_result(exit_status=0, stdout="4194304\n")
        if cmd == "cat /proc/meminfo":
            return _ssh_result(exit_status=0, stdout="MemTotal:       65290844 kB\n")
        if cmd == "ls -1d /dev/nvidia[0-9]* 2>/dev/null | wc -l":
            return _ssh_result(exit_status=0, stdout="8\n")
        return _ssh_result(exit_status=0)
    ssh_client.run = AsyncMock(side_effect=_host_reads)

    result = await _run(svc, _payload(memory_gb=32, gpu_uuids=["GPU-a", "GPU-b", "GPU-c", "GPU-d"]))

    assert isinstance(result, ContainerCreated)
    assert _created_run_spec(svc).memory_gb == 27


@pytest.mark.asyncio
async def test_a_sent_whole_host_memory_limit_above_host_ram_is_clamped_in_the_run_spec(svc, monkeypatch):
    """ticket-0903 wiring: 64 GiB sent on a 62.3 GiB host -> the run spec carries 54 GiB."""
    ssh_client = _ssh_client(inspect_exit=0)
    _patch_happy(svc, monkeypatch, ssh_client)

    def _host_reads(cmd, *a, **k):
        if cmd == "cat /proc/sys/kernel/pid_max":
            return _ssh_result(exit_status=0, stdout="4194304\n")
        if cmd == "cat /proc/meminfo":
            return _ssh_result(exit_status=0, stdout="MemTotal:       65290844 kB\n")
        return _ssh_result(exit_status=0)
    ssh_client.run = AsyncMock(side_effect=_host_reads)

    result = await _run(svc, _payload(memory_gb=64))

    assert isinstance(result, ContainerCreated)
    assert _created_run_spec(svc).memory_gb == 54


# ------------------------------------------------------------------
# #2 — SSH bootstrap
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# #3 — profile summary log
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# Backward compatibility
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# DAH-1524 — cleanup step no longer blocks the critical path on a 10s sleep
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# DAH-1524 — ProfilerStep schema: typed `name` enum + wire-shape preservation
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# #4 — docker login only when a pull follows (DAH-3246)
# ------------------------------------------------------------------




@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("result", "why"),
    [
        (_ssh_result(exit_status=1), "exit status 1"),
        (_ssh_result(stdout="not a number"), "unparsable output"),
    ],
)
async def test_read_host_pid_max_logs_why_it_missed(svc, caplog, result, why):
    ssh_client = AsyncMock()
    ssh_client.create_process = create_process_answering_through(lambda command: ssh_client.run(command))
    ssh_client.run = AsyncMock(return_value=result)
    with caplog.at_level("WARNING", logger="services.docker_service"):
        assert await svc._read_host_pid_max(ssh_client) is None
    assert why in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(("volumes", "path"), [(None, "/root"), (["/workspace"], "/workspace")])
async def test_a_rental_is_told_where_the_pod_volume_is(svc, monkeypatch, volumes, path):
    """DAH-6522: start.sh opens Jupyter in LIUM_VOLUME_PATH, so a template's /workspace volume is where
    notebooks land, not a /root a reboot wipes."""
    from payload_models.payloads import CustomOptions

    _patch_happy(svc, monkeypatch, _ssh_client(inspect_exit=0))

    result = await _run(svc, _payload(ships_sshd=True, custom_options=CustomOptions(volumes=volumes)))

    assert isinstance(result, ContainerCreated)
    assert _created_run_spec(svc).environment["LIUM_VOLUME_PATH"] == path


@pytest.mark.asyncio
async def test_a_renter_startup_command_that_runs_start_sh_still_gets_the_volume_path(svc, monkeypatch):
    """A renter's startup command replaces the image CMD but may call start.sh itself, which reads the path."""
    from payload_models.payloads import CustomOptions

    _patch_happy(svc, monkeypatch, _ssh_client(inspect_exit=0))

    await _run(svc, _payload(ships_sshd=True, custom_options=CustomOptions(
        volumes=["/workspace"], startup_commands="/start.sh")))

    assert _created_run_spec(svc).environment["LIUM_VOLUME_PATH"] == "/workspace"


@pytest.mark.asyncio
@pytest.mark.parametrize("read", ["_read_host_pid_max", "_read_host_ram_kib", "_read_host_gpu_count"])
async def test_a_timed_out_host_read_closes_its_channel_before_it_returns(svc, monkeypatch, read):
    """Review on lium-io#2364: asyncssh's run(timeout=) does not free the channel when it fires, so on an sshd with
    MaxSessions=1 the next command (a cancelled filler's cleanup) got no session. The read returns its miss only once
    its channel is closed."""
    monkeypatch.setattr("services.docker_service._HOST_READ_TIMEOUT_SECONDS", 0.05)
    hung = Mock(wait=Mock(side_effect=lambda *a, **k: asyncio.Event().wait()), close=Mock(), wait_closed=AsyncMock())
    ssh_client = AsyncMock()
    ssh_client.create_process = AsyncMock(return_value=hung)

    assert await getattr(svc, read)(ssh_client) is None

    hung.close.assert_called_once()
    hung.wait_closed.assert_awaited_once()



# ------------------------------------------------------------------
# DAH-6634: an Engy filler gets no key of ours and no sshd of ours
# ------------------------------------------------------------------

ENGY_IMAGE = "ghcr.io/hanlinai/engy-golden-serve:2026-12-02"


def _wrote_authorized_keys(svc) -> bool:
    return any("authorized_keys" in " ".join(spec.argv) for spec in _docker_client(svc).exec_specs)


async def _create_container_and_spy_on_the_host_key_step(svc, monkeypatch, **payload_fields) -> None:
    _patch_happy(svc, monkeypatch, _ssh_client(inspect_exit=0))
    monkeypatch.setattr(svc, "install_pod_ssh_host_key", AsyncMock())
    assert isinstance(await _run(svc, _payload(**payload_fields)), ContainerCreated)


@pytest.mark.asyncio
async def test_an_engy_filler_gets_no_key_no_sshd_bootstrap_and_no_host_key(svc, monkeypatch):
    from payload_models.payloads import WorkloadKind

    monkeypatch.setattr("services.docker_service.settings.ENGY_FILLER_NO_KEYS_NO_SSHD_ENABLED", True)
    await _create_container_and_spy_on_the_host_key_step(svc, monkeypatch, docker_image=ENGY_IMAGE, workload_kind=WorkloadKind.FILLER)

    assert not _wrote_authorized_keys(svc)
    svc.install_open_ssh_server_and_start_ssh_service_with_rental_docker.assert_not_awaited()
    svc.install_pod_ssh_host_key.assert_not_awaited()


@pytest.mark.asyncio
async def test_another_filler_keeps_its_keys_and_sshd_bootstrap(svc, monkeypatch):
    monkeypatch.setattr("services.docker_service.settings.ENGY_FILLER_NO_KEYS_NO_SSHD_ENABLED", True)
    from payload_models.payloads import WorkloadKind

    await _create_container_and_spy_on_the_host_key_step(svc, monkeypatch, docker_image="daturaai/dolphin:latest", workload_kind=WorkloadKind.FILLER)

    assert _wrote_authorized_keys(svc)
    svc.install_open_ssh_server_and_start_ssh_service_with_rental_docker.assert_awaited_once()
    svc.install_pod_ssh_host_key.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_renter_of_the_engy_image_keeps_the_keys_and_sshd_bootstrap(svc, monkeypatch):
    monkeypatch.setattr("services.docker_service.settings.ENGY_FILLER_NO_KEYS_NO_SSHD_ENABLED", True)
    await _create_container_and_spy_on_the_host_key_step(svc, monkeypatch, docker_image=ENGY_IMAGE)

    assert _wrote_authorized_keys(svc)
    svc.install_open_ssh_server_and_start_ssh_service_with_rental_docker.assert_awaited_once()
    svc.install_pod_ssh_host_key.assert_awaited_once()


@pytest.mark.asyncio
async def test_an_engy_filler_keeps_the_keys_and_sshd_bootstrap_while_the_flag_is_off(svc, monkeypatch):
    from payload_models.payloads import WorkloadKind

    monkeypatch.setattr("services.docker_service.settings.ENGY_FILLER_NO_KEYS_NO_SSHD_ENABLED", False)
    await _create_container_and_spy_on_the_host_key_step(
        svc, monkeypatch, docker_image=ENGY_IMAGE, workload_kind=WorkloadKind.FILLER
    )

    assert _wrote_authorized_keys(svc)
    svc.install_open_ssh_server_and_start_ssh_service_with_rental_docker.assert_awaited_once()
    svc.install_pod_ssh_host_key.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "keys, ssh_started, startup_commands, kept",
    [
        (["ssh-ed25519 test-key"], True, None, True),
        (["ssh-ed25519 test-key"], False, None, False),
        (["ssh-ed25519 test-key"], False, "vllm serve some/model", True),
        ([], True, "vllm serve some/model", True),
        ([], True, None, False),
    ],
    ids=["reached over SSH", "SSH failed too", "SSH failed, serves by itself", "serves by itself", "no key"],
)
async def test_a_failed_jupyter_install_ends_only_a_pod_nobody_can_reach(
    svc, monkeypatch, keys, ssh_started, startup_commands, kept
):
    _patch_happy(svc, monkeypatch, _ssh_client(inspect_exit=0))
    svc.install_open_ssh_server_and_start_ssh_service_with_rental_docker.return_value = ssh_started
    monkeypatch.setattr(svc, "install_pod_ssh_host_key", AsyncMock())
    monkeypatch.setattr(
        svc, "generate_portMappings", AsyncMock(return_value=([(22, 20001, 20001), (8888, 20002, 20002)], (8888, 20002)))
    )
    svc.run_jupyter.side_effect = Exception("Could not install packages: pypi.org read timed out")

    result = await _run(
        svc,
        _payload(
            user_public_keys=keys, enable_jupyter=True, custom_options=CustomOptions(startup_commands=startup_commands)
        ),
    )

    if kept:
        assert isinstance(result, ContainerCreated) and result.jupyter_url is None
    else:
        assert isinstance(result, FailedContainerRequest) and result.failure_step == "jupyter_setup"
