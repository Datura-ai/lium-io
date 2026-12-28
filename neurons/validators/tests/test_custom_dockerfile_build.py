"""DAH-2211 — validator-owned subset of §3.A and §3.B tests for
custom-dockerfile pod deployment.

Covers (from the plan + DAH-2211 isolated-build flow):
- A.1 Golden-snapshot regression — image-pull JSON byte-identical
- A.2 Build success path
- A.4 Build failure (bad RUN)
- A.5 Unreachable base image (network ON → generic docker_build)
- A.6 Hard timeout
- A.9 Build runs in a sysbox DinD container WITH network (no --network=none)
- A.11 Empty dockerfile_content guard (validator-level, no SSH issued)
- A.12 sysbox-runc unavailable → build_sysbox_unavailable (never builds)
- A.13 egress firewall failure → build_egress_setup (never builds)
- A.14 DinD container always torn down (finally)
- A.15 image export (save|load) failure → build_export
- A.20–A.26 (DAH-3521) the egress block lets the DinD's own DNS through;
  every setup command before the build is bounded, the firewall helpers
  included (named, bounded on the executor, force-removed before the DinD)
- B.1 SSE latency p95 ≤ 2000 ms (stubbed redis consumer)
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import shlex
import subprocess
from unittest.mock import AsyncMock, Mock

from ssh_channel_double import create_process_answering_through
from uuid import uuid4

import asyncssh
import pytest
import pytest_asyncio
from datura.requests.miner_requests import ExecutorSSHInfo
from payload_models.payloads import (
    ContainerCreateRequest,
    FailedContainerRequest,
    PayloadPortMapping,
)
from services import docker_service
from services.docker_service import DockerService, custom_build_export_timeout
from services.rental_docker_sdk import (
    ContainerExecResult,
    ContainerStateSnapshot,
    build_gpu_docker_config,
)

# free disk at which every build volume keeps its ordered size (a quarter of it passes the 16 TiB volume cap)
_ROOMY_DISK_BYTES = 128 * 1024**4
# where the doubles' loopback plugin keeps its volume files: not the data root, so a sizing that measures the data root shows
_PLUGIN_STORE = "/mnt/plugin-store/vloopback"

# ------------------------------------------------------------------
# Shared fixtures / helpers
# ------------------------------------------------------------------


@pytest.fixture
def deps():
    ssh_service = Mock()
    redis_service = Mock()
    attestation_service = Mock()
    lock = AsyncMock()
    lock.__aenter__ = AsyncMock(return_value=lock)
    lock.__aexit__ = AsyncMock(return_value=None)
    redis_service.acquire_executor_lock = Mock(return_value=lock)
    return ssh_service, redis_service, attestation_service


@pytest_asyncio.fixture
async def svc(deps):
    ssh_service, redis_service, attestation_service = deps
    service = DockerService(
        ssh_service=ssh_service,
        redis_service=redis_service,
        attestation_service=attestation_service,
        rental_docker_client_factory=_FakeRentalDockerFactory(),
    )
    # the pre-run kernel.pid_max read is mandatory and the SSH doubles here do not model /proc
    service._read_host_pid_max = AsyncMock(return_value=4_194_304)
    # the build container's sized /var/lib/docker volume picks a loopback plugin; the doubles here do not model one
    service._pick_loopback_driver_for_new_volume = AsyncMock(return_value="vloopback:v2")
    # the build volume is sized from the free disk of the plugin's store (none measured refuses the build); a roomy
    # disk keeps the ordered size here, the sizing tests set their own
    service.get_docker_root_dir = AsyncMock(return_value="/var/lib/docker")
    service._loopback_store_dir = AsyncMock(return_value=_PLUGIN_STORE)
    service._get_fs_available_bytes = AsyncMock(return_value=_ROOMY_DISK_BYTES)
    return service


class _FakeRentalDockerClient:
    def __init__(self):
        self.login_calls = []
        self.pulled_images = []
        self.run_specs = []
        self.exec_specs = []
        self.created_volumes = []
        self.removed_volumes = []
        self.pull_error = None
        self.run_error = None

    async def login(self, *, username: str, password: str, image: str) -> None:
        self.login_calls.append({"username": username, "password": password, "image": image})

    async def pull(self, *, image: str) -> None:
        self.pulled_images.append(image)
        if self.pull_error is not None:
            raise self.pull_error

    async def image_volume_targets(self, *, image: str) -> tuple[str, tuple[str, ...]]:
        return image, ()

    async def run_container(self, spec) -> None:
        self.run_specs.append(spec)
        if self.run_error is not None:
            raise self.run_error

    async def exec_in_container(self, spec) -> ContainerExecResult:
        self.exec_specs.append(spec)
        return ContainerExecResult(exit_status=0)

    async def inspect_container_state(self, *, container_name: str) -> ContainerStateSnapshot:
        return ContainerStateSnapshot(
            status="running", running=True, restarting=False, exit_code=0, restart_count=0, error=None,
            oom_killed=False,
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


class _ConnCtx:
    def __init__(self, ssh):
        self.ssh = ssh

    async def __aenter__(self):
        return self.ssh

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return None


def _ssh_result(exit_status: int = 0, stdout: str = "", stderr: str = ""):
    r = Mock()
    r.exit_status = exit_status
    r.stdout = stdout
    r.stderr = stderr
    return r


def _is_probe(command: str) -> bool:
    return "docker exec" in command and command.rstrip().endswith("docker info")


class _FakeProbeProcess:
    """What `ssh_client.create_process` hands the readiness loop: an async
    context manager whose `wait(check, timeout)` does what asyncssh's does.
    It returns the completed process, or raises `TimeoutError` when the wait
    outlives `timeout` and leaves the channel OPEN (asyncssh's `run()` drops
    the process right there). `closed` records the `async with` exit (`close`
    then `wait_closed`), which is what frees the sshd session slot.

    `hangs`: a hung dockerd. With the executor-side `timeout -k 2 N` prefix
    the probe returns exit 124 after N s (the remote `docker exec` is killed);
    without it the wait runs to asyncssh's `timeout=` and raises, and with no
    bound at all it blocks for the hour. `backstop`: a host where even
    `timeout(1)` did not return, so only asyncssh's bound ends the wait; the
    fake raises at once and records the bound it was given (`wait_timeout`),
    the timing is asyncssh's.
    """

    def __init__(self, command: str, *, exit_status: int = 0, hangs: bool = False,
                 backstop: bool = False, on_wait=None, on_close=None):
        self.command = command
        self._exit_status = exit_status
        self._hangs, self._backstop = hangs, backstop
        self._on_wait, self._on_close = on_wait, on_close
        self.wait_timeout = None
        self.closed = False
        self.close_awaited = False

    async def wait(self, check: bool = False, timeout=None):
        self.wait_timeout = timeout
        if self._on_wait:
            self._on_wait(self.command, {"timeout": timeout})
        if self._backstop:
            if timeout is None:
                await asyncio.sleep(3600)
            raise asyncio.TimeoutError()
        if self._hangs:
            bound = re.match(r"timeout -k \d+ (\d+) ", self.command)
            if bound:
                await asyncio.sleep(int(bound.group(1)))
                return _ssh_result(exit_status=124)
            await asyncio.sleep(timeout if timeout else 3600)
            if timeout:
                raise asyncio.TimeoutError()
        return _ssh_result(exit_status=self._exit_status)

    def close(self):
        self.closed = True

    async def wait_closed(self):
        self.close_awaited = True
        if self._on_close:
            self._on_close(self)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        self.close()
        await self.wait_closed()
        return False


def _make_dind_ssh(
    *,
    sysbox: bool = True,
    dind_start_exit: int = 0,
    dind_start_hangs: bool = False,
    ready_exit: int = 0,
    ready_hangs: bool = False,
    ready_hangs_first: int = 0,
    ready_backstop_first: int = 0,
    dind_ip: str = "172.20.0.2",
    resolv_conf: str = "nameserver 8.8.8.8\n",
    resolv_exit: int = 0,
    remove_helper_exit: int = 0,
    host_driver: str = "overlay2",
):
    """An ssh client emulating the DAH-2211 DinD build control commands.

    `run` routes by command substring: sysbox preflight, DinD `run -d`, IP
    inspect, the DinD `cat /etc/resolv.conf` read, and everything else
    (Dockerfile write, teardown) → exit 0. `create_process` serves the
    readiness `docker exec ... docker info` probe with a `_FakeProbeProcess`
    (each one on `ssh.probe_processes`; its open/close order on
    `ssh.probe_events`); the probe's command and `wait` bound are recorded on
    `ssh.calls` / `ssh.call_kwargs` with the `run` commands. The build / egress
    / export steps go through `execute_and_stream_logs`, stubbed by
    `_make_esl`. `dind_start_hangs` makes the `run -d` raise
    `asyncio.TimeoutError`, what asyncssh raises when the command outlives its
    `timeout=`; `ready_hangs` makes every readiness probe hang (a hung host
    dockerd); `ready_hangs_first=n` makes only the first n probes hang (a
    dockerd still starting), the rest answer `ready_exit`;
    `ready_backstop_first=n` makes the first n probes outlive even the
    executor-side bound, so asyncssh's own `timeout=` ends them.
    `remove_helper_exit` is the teardown's firewall remove helper's exit status
    (124 = the executor's `timeout(1)` killed it).
    """
    calls: list[str] = []
    call_kwargs: list[dict] = []
    probe_processes: list[_FakeProbeProcess] = []
    probe_events: list[tuple[str, int]] = []

    async def _run(cmd, **kw):
        calls.append(cmd)
        call_kwargs.append(kw)
        if "info --format" in cmd and "Runtimes" in cmd:
            runtimes = '{"runc":{"path":"runc"}'
            if sysbox:
                runtimes += ',"sysbox-runc":{"path":"/usr/bin/sysbox-runc"}'
            runtimes += "}"
            return _ssh_result(stdout=runtimes)
        if cmd == "/usr/bin/docker info --format '{{.Driver}}'":  # the host's image store, read before the export
            return _ssh_result(stdout=host_driver)
        if "run -d --runtime=sysbox-runc" in cmd:
            if dind_start_hangs:
                raise asyncio.TimeoutError()
            return _ssh_result(exit_status=dind_start_exit, stdout="dind-cid")
        if "docker inspect -f" in cmd:
            return _ssh_result(stdout=dind_ip)
        if "docker image inspect -f" in cmd:  # the built image's size, read before the export
            return _ssh_result(stdout=str(1024**3))
        if "docker exec" in cmd and cmd.rstrip().endswith("cat /etc/resolv.conf"):
            return _ssh_result(exit_status=resolv_exit, stdout=resolv_conf)
        if "--network=host" in cmd and "-D DOCKER-USER" in cmd:  # the firewall remove helper
            return _ssh_result(exit_status=remove_helper_exit)
        return _ssh_result(exit_status=0)

    def _record(cmd, kw):
        calls.append(cmd)
        call_kwargs.append(kw)

    def _probe_process(command: str) -> _FakeProbeProcess:
        n = len(probe_processes) + 1
        proc = _FakeProbeProcess(
            command,
            exit_status=ready_exit,
            hangs=ready_hangs or n <= ready_hangs_first,
            backstop=n <= ready_backstop_first,
            on_wait=_record,
            on_close=lambda p: probe_events.append(("closed", n)),
        )
        probe_processes.append(proc)
        probe_events.append(("open", n))
        return proc

    def _create_process(command: str):
        if _is_probe(command):
            return _probe_process(command)
        if command.startswith(("cat /proc/", "ls -1d /dev/nvidia")):  # the bounded host reads
            return create_process_answering_through(_run)(command)
        raise AssertionError(
            f"unexpected create_process (the streamed steps are stubbed here): {command}"
        )

    ssh = AsyncMock()
    ssh.run = _run
    ssh.create_process = _create_process
    ssh.probe_process = _probe_process
    ssh.probe_processes = probe_processes
    ssh.probe_events = probe_events
    ssh.calls = calls
    ssh.call_kwargs = call_kwargs
    return ssh


def _make_esl(*, egress=(True, ""), build=(True, ""), export=(True, "")):
    """Stub `execute_and_stream_logs`, routing by the step it serves."""
    seen: list[str] = []

    async def _esl(**kwargs):
        cmd = kwargs.get("command", "")
        seen.append(cmd)
        if "--network=host" in cmd:  # egress firewall helper
            return egress
        if "docker save" in cmd:  # export (save | load)
            return export
        if "docker build" in cmd:  # the build itself
            return build
        return (True, "")

    _esl.seen = seen
    return _esl


def _base_payload(*, dockerfile_content: str | None = None, docker_image: str = "daturaai/pytorch:test") -> ContainerCreateRequest:
    return ContainerCreateRequest(
        miner_hotkey="miner",
        executor_id=str(uuid4()),
        pod_id=str(uuid4()),
        docker_image=docker_image,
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
        dockerfile_content=dockerfile_content,
    )


def _executor_info_for(payload: ContainerCreateRequest) -> ExecutorSSHInfo:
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


def _patch_create_container_happy(svc, monkeypatch, ssh_client):
    """Stub everything around the pull/build site so the test only exercises
    the new branch logic."""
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
    monkeypatch.setattr(svc, "_prepare_known_hosts_policy", AsyncMock(return_value=None))
    monkeypatch.setattr(
        svc, "generate_portMappings",
        AsyncMock(return_value=([(22, 20001, 20001)], None)),
    )
    monkeypatch.setattr(svc, "clean_existing_containers", AsyncMock())
    monkeypatch.setattr(svc, "clean_stale_vloopback_volumes", AsyncMock())
    monkeypatch.setattr(svc, "create_local_volume", AsyncMock())
    monkeypatch.setattr(
        svc, "wait_for_port_check_containers",
        AsyncMock(return_value=(True, "ok")),
    )
    monkeypatch.setattr(svc, "check_container_running", AsyncMock(return_value=True))
    monkeypatch.setattr(
        svc,
        "install_open_ssh_server_and_start_ssh_service_with_rental_docker",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(svc, "stream_log", AsyncMock())
    monkeypatch.setattr(svc, "finish_stream_logs", AsyncMock())
    monkeypatch.setattr(svc, "handle_stream_logs", AsyncMock())


# ------------------------------------------------------------------
# A.1 — Golden snapshot regression
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# A.11 — Empty Dockerfile guard (validator-level, no SSH command)
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# A.2 — Build success path
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# A.4 — Build failure (bad RUN) routes through CCF UnknownError
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# A.5 — Unreachable base image. Network is ON now, so a resolve failure is a
#       genuine build error (no dedicated network-blocked step).
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# A.6 — Hard timeout → CCF with failure_step="build_timeout"
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# A.9 — Build runs inside a sysbox DinD container WITH network (no
#       --network=none), then the image is exported to the host.
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# A.12 — sysbox-runc unavailable → build_sysbox_unavailable, NO build attempted
# ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_A12_sysbox_unavailable_aborts_before_build(svc, monkeypatch):
    ssh_client = _make_dind_ssh(sysbox=False)
    esl = _make_esl()
    monkeypatch.setattr(svc, "execute_and_stream_logs", esl)
    monkeypatch.setattr(svc, "stream_log", AsyncMock())

    payload = _base_payload(dockerfile_content="FROM alpine\nRUN echo hi\n")
    ok, step, _tail = await svc._custom_build_image(
        ssh_client=ssh_client,
        payload=payload,
        log_tag="t",
        default_extra={"pod_id": payload.pod_id},
    )
    assert ok is False
    assert step == "build_sysbox_unavailable"
    # Never started a DinD container, never built (no runc fallback).
    assert not any("run -d --runtime=sysbox-runc" in c for c in ssh_client.calls)
    assert not any("docker build" in c for c in esl.seen)


@pytest.mark.asyncio
@pytest.mark.parametrize("per_cpu", [512, 0])
async def test_the_build_container_has_the_pods_pids_and_log_caps(svc, monkeypatch, per_cpu):
    """The renter's RUN steps run in the build container: a fork bomb or a flood on stdout there meets the pod's
    own pids cap (clamped below the host's kernel.pid_max) and json-file log bounds. RENTAL_PIDS_LIMIT_PER_CPU=0
    turns the pids cap off for the build as for the pod."""
    from core.config import settings

    ssh_client = _make_dind_ssh()
    monkeypatch.setattr(svc, "execute_and_stream_logs", _make_esl())
    monkeypatch.setattr(svc, "stream_log", AsyncMock())
    monkeypatch.setattr(settings, "RENTAL_PIDS_LIMIT_PER_CPU", per_cpu)
    payload = _base_payload(dockerfile_content="FROM alpine\nRUN echo hi\n").model_copy(update={"cpu_count": 2})

    await svc._custom_build_image(
        ssh_client=ssh_client, payload=payload, log_tag="t", default_extra={"pod_id": payload.pod_id}, host_pid_max=5000
    )

    run_dind = next(c for c in ssh_client.calls if "run -d --runtime=sysbox-runc" in c)
    want = DockerService._rental_pids_limit(2, 5000)
    if per_cpu:
        assert want and want <= 5000 and f"--pids-limit={want} " in run_dind
    else:
        assert want is None and "--pids-limit" not in run_dind
    assert (
        f"--log-opt max-size={settings.RENTAL_LOG_MAX_SIZE} --log-opt max-file={settings.RENTAL_LOG_MAX_FILE} "
        in run_dind
    )
    assert "--log-driver json-file --log-opt max-size=" in run_dind


@pytest.mark.parametrize("raw", ["", "10.0.0.0/8,not-a-cidr", "169.254.0.0/16,168.63.129.16/32,100.100.100.200/32"])
def test_the_build_block_list_always_holds_every_cloud_metadata_range(raw):
    """Azure's wire server and Alibaba's metadata sit outside link-local: a build is kept off them as a rental is,
    whatever CUSTOM_DOCKERFILE_EGRESS_BLOCK_CIDRS says, and none is listed twice."""
    cidrs = DockerService._parse_egress_block_cidrs(raw)
    assert {"169.254.0.0/16", "168.63.129.16/32", "100.100.100.200/32"} <= set(cidrs)
    assert len(cidrs) == len(set(cidrs))
    assert ("10.0.0.0/8" in cidrs) == ("10.0.0.0/8" in raw)


@pytest.mark.parametrize("failed_insert", [0, 1, 2, 3, 4, 5])
def test_build_setup_stops_at_the_first_failed_insert(tmp_path, failed_insert):
    rules = DockerService._parse_egress_block_cidrs("")
    script = DockerService._egress_filter_script("192.0.2.5", rules, True, ["192.0.2.1"])
    # Only the fixture is on PATH. Every check misses, so each rule needs an insert.
    stub = tmp_path / "iptables-nft"
    stub.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        '  -C) exit 1 ;;\n'
        '  -I) echo inserted >> calls; [ "$(wc -l < calls)" != "$FAIL" ] ;;\n'
        'esac\n'
    )
    stub.chmod(0o700)
    (tmp_path / "wc").symlink_to("/usr/bin/wc")
    result = subprocess.run(
        ["/bin/sh", "-c", script], cwd=tmp_path, env={"PATH": str(tmp_path), "FAIL": str(failed_insert)},
    )
    assert (result.returncode != 0) == bool(failed_insert)
    assert len((tmp_path / "calls").read_text().splitlines()) == (failed_insert or len(rules) + 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("pod_cpus, expected", [(1, "--cpus=1 "), (2, "--cpus=2 "), (16, "--cpus=4 "), (None, "--cpus=4 ")])
async def test_the_build_container_never_asks_for_more_cpus_than_the_pod_has(svc, monkeypatch, pod_cpus, expected):
    """29 Nov 2026, node a168469a (2 CPUs): a fixed --cpus=4 was refused at start ("range of CPUs is from
    0.01 to 2.00"), so every custom-Dockerfile rent there failed at build_dind_start. The build runs inside the
    pod's own cores, with CUSTOM_DOCKERFILE_DIND_CPUS (4) as the upper bound."""
    ssh_client = _make_dind_ssh()
    monkeypatch.setattr(svc, "execute_and_stream_logs", _make_esl())
    monkeypatch.setattr(svc, "stream_log", AsyncMock())
    monkeypatch.setattr("core.config.settings.CUSTOM_DOCKERFILE_DIND_CPUS", "4")

    payload = _base_payload(dockerfile_content="FROM alpine\nRUN echo hi\n").model_copy(update={"cpu_count": pod_cpus})
    await svc._custom_build_image(
        ssh_client=ssh_client, payload=payload, log_tag="t", default_extra={"pod_id": payload.pod_id}
    )
    run_dind = next(c for c in ssh_client.calls if "run -d --runtime=sysbox-runc" in c)
    assert expected in run_dind


@pytest.mark.asyncio
async def test_A6_build_timeout_carries_the_step_that_was_running(svc, monkeypatch):
    """A timed-out build ships no tail itself; the renter still gets the last lines from the build
    log in the DinD container, then the timeout line."""
    ssh_client = _make_dind_ssh()
    base_run = ssh_client.run

    async def _run(cmd, **kw):
        if "tail -n" in cmd and docker_service.CUSTOM_BUILD_LOG_FILE in cmd:
            ssh_client.calls.append(cmd)
            return _ssh_result(stdout="#5 [2/3] RUN pip install flash-attn\n#5 12.3 Building wheel\n")
        return await base_run(cmd, **kw)

    ssh_client.run = _run
    monkeypatch.setattr(svc, "execute_and_stream_logs", _make_esl(build=(False, "Process timed out")))
    monkeypatch.setattr(svc, "stream_log", AsyncMock())

    payload = _base_payload(dockerfile_content="FROM alpine\nRUN pip install flash-attn\n")
    ok, step, tail = await svc._custom_build_image(
        ssh_client=ssh_client, payload=payload, log_tag="t", default_extra={"pod_id": payload.pod_id}
    )
    assert ok is False
    assert step == "build_timeout"
    assert tail.startswith("#5 [2/3] RUN pip install flash-attn")
    assert tail.endswith("docker build exceeded 1200 s")


@pytest.mark.asyncio
@pytest.mark.parametrize("only_create", [True, False])
async def test_A27_a_resumed_build_replaces_the_build_container_its_cut_off_attempt_left(svc, monkeypatch, only_create):
    """DAH-5437: a create run again after a connector restart meets the DinD (and helpers) of the
    attempt the restart cut off; it removes them first, but never while another create of the pod runs."""
    from services.docker_service import executor_key, inflight_creates

    ssh_client = _make_dind_ssh()
    monkeypatch.setattr(svc, "execute_and_stream_logs", _make_esl(build=(False, "Process timed out")))
    monkeypatch.setattr(svc, "stream_log", AsyncMock())
    payload = _base_payload(dockerfile_content="FROM alpine\n")
    dind = svc._dind_container_name(payload.pod_id)

    with inflight_creates.track(payload.pod_id, executor_key(payload)):
        if not only_create:
            inflight_creates._creates[payload.pod_id, executor_key(payload)].running += 1  # a second live create
        await svc._custom_build_image(
            ssh_client=ssh_client, payload=payload, log_tag="t", default_extra={"pod_id": payload.pod_id}
        )
        inflight_creates._creates[payload.pod_id, executor_key(payload)].running = 1

    run_at = next(i for i, c in enumerate(ssh_client.calls) if "run -d --runtime=sysbox-runc" in c)
    before = ssh_client.calls[:run_at]
    # the full teardown: the old DinD's egress rules (by its IP) go too, not only the container
    assert any("--network=host" in c and "-D DOCKER-USER" in c and "172.20.0.2" in c for c in before) is only_create
    assert any(c.startswith(f"/usr/bin/docker rm -fv {dind} ") for c in before) is only_create


@pytest.mark.asyncio
async def test_A27e_a_resumed_build_whose_old_build_container_cannot_be_stopped_stops_early(svc, monkeypatch):
    """DAH-5666: the old DinD still holds the name, so the create stops before `docker run --name` fails on it."""
    from services.docker_service import executor_key, inflight_creates

    ssh_client = _make_dind_ssh()
    inner = ssh_client.run

    async def _run(cmd, **kw):
        if cmd.startswith("/usr/bin/docker pause "):
            ssh_client.calls.append(cmd)
            return _ssh_result(exit_status=1)
        return await inner(cmd, **kw)

    ssh_client.run = _run
    monkeypatch.setattr(svc, "execute_and_stream_logs", _make_esl(build=(False, "Process timed out")))
    monkeypatch.setattr(svc, "stream_log", AsyncMock())
    payload = _base_payload(dockerfile_content="FROM alpine\n")

    with inflight_creates.track(payload.pod_id, executor_key(payload)):
        ok, step, _ = await svc._custom_build_image(
            ssh_client=ssh_client, payload=payload, log_tag="t", default_extra={"pod_id": payload.pod_id}
        )

    assert (ok, step) == (False, "build_dind_start")
    assert not any("run -d --runtime=sysbox-runc" in c for c in ssh_client.calls)
    # neither stop (the resumed one nor the finally's retry) confirmed it, so its rules and container stay
    assert not any("-D DOCKER-USER" in c or c.startswith("/usr/bin/docker rm -fv") for c in ssh_client.calls)


@pytest.mark.asyncio
async def test_A27b_the_teardown_freezes_the_build_container_before_its_egress_rules_go(svc):
    """DAH-5437: a cut-off attempt's build may still run in its DinD; it must never run without the rules."""
    ssh_client = _make_dind_ssh()
    await svc._teardown_dind_build(
        ssh_client=ssh_client,
        dind_name="dind_x",
        dind_image="img",
        dind_ip="172.20.0.2",
        cidrs=["10.0.0.0/8"],
        default_extra={},
    )

    def first(pred):
        return next(i for i, c in enumerate(ssh_client.calls) if pred(c))

    paused = first(lambda c: c.startswith("/usr/bin/docker pause dind_x "))
    _, remove_helper = svc._dind_firewall_helper_names("dind_x")
    assert paused < first(lambda c: f"--name {remove_helper} " in c)
    assert paused < first(lambda c: c.startswith("/usr/bin/docker rm -fv dind_x "))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "before_kill, after_kill, ps, killed, confirmed",
    [
        ("truetrue", "", "printf abc", False, True),  # paused
        ("falsefalse", "", "printf abc", False, True),  # stopped
        ("Error: No such object: dind_x", "", "exit 0", False, True),  # gone
        ("error: no such object: dind_x", "", "exit 0", False, True),  # gone, another docker's wording
        ("Error response from daemon: No such container: dind_x", "", "exit 0", False, True),  # gone, daemon text
        ("", "", "exit 0", False, True),  # gone, inspect printed nothing
        ("[]", "", "exit 0", False, True),  # gone, inspect printed an empty list
        ("unexpected state", "", "printf abc", False, False),  # unknown wording but ps still lists it
        ("truefalse", "falsefalse", "printf abc", True, True),  # the pause did not freeze it: killed
        ("truefalse", "truefalse", "printf abc", True, False),  # the kill did not stop it either
        ("Cannot connect to the Docker daemon", "", "exit 1", False, False),  # state unknown
    ],
)
async def test_A27c_a_build_container_the_pause_did_not_freeze_is_killed_before_its_rules_go(
    svc, tmp_path, before_kill, after_kill, ps, killed, confirmed
):
    """DAH-5437: the pause command, run by a shell against a fake docker, kills a DinD it left running
    and exits 0 only once the DinD is confirmed paused, stopped or gone (DAH-5666)."""
    ssh_client = _make_dind_ssh()
    await svc._teardown_dind_build(
        ssh_client=ssh_client, dind_name="dind_x", dind_image="img", dind_ip=None, cidrs=[], default_extra={}
    )
    cmd = next(c for c in ssh_client.calls if c.startswith("/usr/bin/docker pause dind_x "))
    log = tmp_path / "log"
    docker = tmp_path / "docker"
    docker.write_text(
        f'#!/bin/sh\necho "$@" >> {log}\n[ "$1" = pause ] && exit 1\n'
        f'[ "$1" = inspect ] && {{ grep -q "^kill" {log} && printf "{after_kill}" || printf "{before_kill}"; }}\n'
        f'[ "$1" = ps ] && {{ {ps}; }}\n'
        "exit 0\n"
    )
    docker.chmod(0o755)
    res = subprocess.run(["sh", "-c", cmd.replace("/usr/bin/docker", str(docker))], capture_output=True)
    assert (res.returncode == 0) is confirmed
    assert ("kill dind_x" in log.read_text()) is killed


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "exit"])
async def test_A27d_the_rules_stay_while_the_build_container_is_not_confirmed_stopped(svc, failure):
    """DAH-5666: a pause/kill that times out (or cannot confirm the DinD stopped) is retried; until it
    succeeds neither the remove helper nor the helper/DinD rm runs, so the build keeps its rules."""
    ssh_client = _make_dind_ssh()
    inner = ssh_client.run

    async def _run(cmd, **kw):
        if cmd.startswith("/usr/bin/docker pause dind_x "):
            ssh_client.calls.append(cmd)
            if failure == "timeout":
                raise asyncio.TimeoutError()
            return _ssh_result(exit_status=1)
        return await inner(cmd, **kw)

    ssh_client.run = _run
    confirmed = await svc._teardown_dind_build(
        ssh_client=ssh_client,
        dind_name="dind_x",
        dind_image="img",
        dind_ip="172.20.0.2",
        cidrs=["10.0.0.0/8"],
        default_extra={},
    )

    assert confirmed is False
    assert len(ssh_client.calls) == 3
    assert all(c.startswith("/usr/bin/docker pause dind_x ") for c in ssh_client.calls)


@pytest.mark.asyncio
async def test_A6b_a_lost_node_connection_mid_build_says_so(svc, monkeypatch):
    """The SSH connection dropping during the build is not the renter's Dockerfile failing."""
    import asyncssh

    async def _esl(**kwargs):
        if "docker build" in kwargs.get("command", ""):
            raise asyncssh.ConnectionLost("Connection lost")
        return (True, "")

    monkeypatch.setattr(svc, "execute_and_stream_logs", _esl)
    monkeypatch.setattr(svc, "stream_log", AsyncMock())

    payload = _base_payload(dockerfile_content="FROM alpine\n")
    ok, step, tail = await svc._custom_build_image(
        ssh_client=_make_dind_ssh(), payload=payload, log_tag="t", default_extra={"pod_id": payload.pod_id}
    )
    assert (ok, step, tail) == (False, "build_ssh_lost", "the connection to the node was lost during the build; please retry")


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (OSError("exec failed"), (False, "build_exec", "build command could not be run on the executor")),
        (
            asyncssh.ProtocolError("'utf-8' codec can't decode byte 0xff in position 0: invalid start byte"),
            (False, "docker_build", "the build printed output that is not valid UTF-8"),
        ),
        (
            asyncssh.ProtocolError("Channel not open"),
            (False, "build_ssh_lost", "the connection to the node was lost during the build; please retry"),
        ),
        (
            ConnectionResetError(104, "Connection reset by peer"),
            (False, "build_ssh_lost", "the connection to the node was lost during the build; please retry"),
        ),
    ],
    ids=["never_started", "ran_with_undecodable_output", "connection_broke", "tcp_reset"],
)
@pytest.mark.asyncio
async def test_A6c_only_a_build_that_never_ran_is_not_the_dockerfile(svc, monkeypatch, error, expected):
    """A build the node could not start gets its own step; one that ran stays the renter's docker_build."""

    async def _esl(**kwargs):
        if "docker build" in kwargs.get("command", ""):
            raise error
        return (True, "")

    monkeypatch.setattr(svc, "execute_and_stream_logs", _esl)
    monkeypatch.setattr(svc, "stream_log", AsyncMock())

    payload = _base_payload(dockerfile_content="FROM alpine\n")
    ok, step, tail = await svc._custom_build_image(
        ssh_client=_make_dind_ssh(), payload=payload, log_tag="t", default_extra={"pod_id": payload.pod_id}
    )
    assert (ok, step, tail) == expected


# ------------------------------------------------------------------
# A.13 — egress firewall failure → build_egress_setup, NO build attempted
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# A.14 — DinD container is always torn down (finally), even on success
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# A.15 — image export (save | load) failure → build_export
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# A.16–A.19 — a failed build says WHY (its last output lines), not only WHERE.
# ------------------------------------------------------------------


def _log_record_texts(caplog) -> list[str]:
    """Everything a log handler could format from each record: the message, the structured extra
    (`_StructuredMessage.to_full_string`) and the exception text — what Loki would receive."""
    texts = []
    for record in caplog.records:
        parts = [record.getMessage()]
        if hasattr(record.msg, "to_full_string"):
            parts.append(record.msg.to_full_string())
        if record.exc_info:
            parts.append(repr(record.exc_info[1]))
        texts.append("\n".join(parts))
    return texts


@pytest.mark.asyncio
async def test_a_node_with_no_usable_loopback_plugin_fails_the_build_as_a_host_volume_fault(svc, monkeypatch):
    # F-65: filed at volume_creation with the plugin's own diagnostic, as the pod's own volume create files it
    ssh_client = _make_dind_ssh()
    _patch_create_container_happy(svc, monkeypatch, ssh_client)
    monkeypatch.setattr(svc, "_cleanup_custom_build_artifacts", AsyncMock())
    no_plugin = docker_service.NoUsableLoopbackPluginError("setup failed", "vloopback:v3", {"vloopback": "disabled"})
    monkeypatch.setattr(svc, "_custom_build_image", AsyncMock(side_effect=no_plugin))
    payload = _base_payload(dockerfile_content="FROM ubuntu:24.04\n")

    result = await svc.create_container(
        payload=payload,
        executor_info=_executor_info_for(payload),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "volume_creation" and result.build_log_tail is None
    assert result.step_detail.startswith("no usable vloopback plugin on host")


@pytest.mark.asyncio
async def test_A16d_a_credential_in_the_build_tail_never_reaches_a_log_record(svc, monkeypatch, caplog):
    """BuildKit's `--progress=plain` echoes `ARG HF_TOKEN=…` and `user:TOKEN@host` lines as the renter
    wrote them. The tail goes to the renter (the secret's owner) in `build_log_tail`; the validator's
    own log line (`Custom build failed`, Loki) carries the step and the tail's size, never its text."""
    ssh_client = _make_dind_ssh()
    _patch_create_container_happy(svc, monkeypatch, ssh_client)
    monkeypatch.setattr(svc, "_cleanup_custom_build_artifacts", AsyncMock())
    # the values are resolved at build time (`--build-arg`, an `.env` in the context): they are in
    # the build output, not in the Dockerfile text the payload carries
    leaked = (
        "#3 [2/4] ARG HF_TOKEN=abc\n"
        "#4 [3/4] RUN pip install --extra-index-url https://user:abc@pypi.example.invalid/simple torch\n"
        "#4 1.201 ERROR: Could not find a version that satisfies the requirement torch\n"
        '#4 ERROR: process "/bin/sh -c pip install …" did not complete successfully: exit code: 1\n'
        "BUILD_FAILED_RC=1\n"
    )
    monkeypatch.setattr(svc, "execute_and_stream_logs", _make_esl(build=(False, leaked)))

    payload = _base_payload(
        dockerfile_content=(
            "FROM python:3.11\nARG HF_TOKEN\nARG PYPI_TOKEN\n"
            "RUN pip install --extra-index-url https://user:${PYPI_TOKEN}@pypi.example.invalid/simple torch\n"
        )
    )
    with caplog.at_level(logging.DEBUG):
        result = await svc.create_container(
            payload=payload,
            executor_info=_executor_info_for(payload),
            keypair=Mock(ss58_address="validator-hotkey"),
            private_key="encrypted",
        )

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "docker_build"
    # the renter gets their own output back
    assert "HF_TOKEN=abc" in result.build_log_tail and "user:abc@" in result.build_log_tail
    # no log record anywhere carries a byte of the tail
    texts = _log_record_texts(caplog)
    for text in texts:
        assert "HF_TOKEN=abc" not in text
        assert "user:abc@" not in text
        assert "Could not find a version" not in text
    # the ops log line exists and says how much was sent, not what
    failed_lines = [t for t in texts if t.startswith("Custom build failed")]
    assert len(failed_lines) == 1
    assert '"failure_step": "docker_build"' in failed_lines[0]
    assert '"build_log_tail_lines": 4' in failed_lines[0]
    assert f'"build_log_tail_chars": {len(result.build_log_tail)}' in failed_lines[0]


# ------------------------------------------------------------------
# A.20–A.24 — the egress block must not eat the DinD's own DNS (DAH-2211
# docker_build class: 18 of 23 prod failures were `FROM` failing on a DNS
# timeout because the host resolver sits in a blocked range), and every
# setup command before the build is bounded.
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# B.1 — SSE latency: stub the redis publish path and measure p95
# ------------------------------------------------------------------


def test_A16e_a_buildx_stack_trace_does_not_push_the_error_out_of_the_tail():
    # Arrange: the error line followed by more stack frames than the tail holds
    frames = [
        "sync.(*Once).Do",
        "/usr/local/go/src/sync/once.go:67",
        "runtime.goexit",
        "runtime/asm_amd64.s:1700",
        "711 v0.21.0 /usr/local/lib/docker/cli-plugins/docker-buildx buildx build --progress=plain --pull -t x /build",
        "github.com/moby/buildkit/client.(*Client).solve.func2",
        "github.com/moby/buildkit@v0.20.0/client/solve.go:285",
        "143 /usr/local/bin/dockerd",
    ]
    output = "\n".join(
        [
            "#5 [2/3] RUN pip install nope",
            'ERROR: failed to solve: process "/bin/sh -c pip install nope" did not complete',
        ]
        + frames * 10
    )

    # Act
    from services.docker_service import custom_build_log_tail

    tail = custom_build_log_tail(output)

    # Assert
    assert tail.splitlines() == [
        "#5 [2/3] RUN pip install nope",
        'ERROR: failed to solve: process "/bin/sh -c pip install nope" did not complete',
    ]


def test_A17e_a_stack_trace_longer_than_the_tail_still_reaches_the_renter_with_its_error(tmp_path, monkeypatch):
    # Arrange: buildx prints the ERROR line, then 40 Go stack lines, and fails
    import subprocess

    from services import docker_service
    from services.docker_service import custom_build_inner_command, custom_build_log_tail

    bindir = tmp_path / "bin"
    bindir.mkdir()
    stub = bindir / "docker"
    stub.write_text(
        "#!/bin/sh\n"
        'echo "#5 [2/3] RUN pip install nope"\n'
        'echo "ERROR: failed to solve: pip install nope did not complete"\n'
        'i=1; while [ $i -le 20 ]; do echo "runtime.goexit"; echo "runtime/asm_amd64.s:1700"; i=$((i + 1)); done\n'
        "exit 1\n"
    )
    stub.chmod(0o755)
    monkeypatch.setattr(docker_service, "CUSTOM_BUILD_LOG_FILE", str(tmp_path / "lium-build.log"))
    monkeypatch.setattr(docker_service, "CUSTOM_BUILD_RC_FILE", str(tmp_path / "lium-build.rc"))

    # Act
    run = subprocess.run(
        ["sh", "-c", custom_build_inner_command("lium-custom-test:latest", "/var/lib/docker/lium-build-context")],
        capture_output=True,
        text=True,
        env={"PATH": f"{bindir}:/usr/bin:/bin"},
    )
    tail = custom_build_log_tail(run.stderr)

    # Assert
    assert tail.splitlines() == [
        "#5 [2/3] RUN pip install nope",
        "ERROR: failed to solve: pip install nope did not complete",
    ]


# ------------------------------------------------------------------
# The build exec ends with its exit status: a DinD removed mid-build kills the
# exec silently (exit 137, nothing on stderr), which is no success.
# ------------------------------------------------------------------


def _make_exit_status_esl(*, build_exit: int, build_stderr: str = ""):
    """Like `_make_esl`, but the build step answers as the real streamer does: stderr fails it, and
    a non-zero exit fails it only when the caller asked for `check_exit_status`."""

    async def _esl(**kwargs):
        cmd = kwargs.get("command", "")
        if "docker build" not in cmd:
            return (True, "")
        err = build_stderr
        if build_exit != 0 and kwargs.get("check_exit_status"):
            err += f"Process exited with status {build_exit}\n"
        return (not err, err)

    return _esl


async def _build(svc, monkeypatch, esl):
    monkeypatch.setattr(svc, "execute_and_stream_logs", esl)
    monkeypatch.setattr(svc, "stream_log", AsyncMock())
    payload = _base_payload(dockerfile_content="FROM alpine\nRUN echo hi\n")
    return await svc._custom_build_image(
        ssh_client=_make_dind_ssh(),
        payload=payload,
        log_tag="t",
        default_extra={"pod_id": payload.pod_id},
    )


@pytest.mark.asyncio
async def test_a_build_exec_killed_with_its_dind_is_an_interrupted_build(
    svc, monkeypatch
):
    from services.docker_service import CUSTOM_BUILD_INTERRUPTED_REASON

    ok, step, reason = await _build(
        svc, monkeypatch, _make_exit_status_esl(build_exit=137)
    )

    assert ok is False
    assert step == "docker_build"
    assert reason == CUSTOM_BUILD_INTERRUPTED_REASON


@pytest.mark.asyncio
async def test_a_failed_build_tail_carries_no_streamer_exit_status_line(
    svc, monkeypatch
):
    esl = _make_exit_status_esl(
        build_exit=1,
        build_stderr="ERROR: failed to solve: bad RUN\nBUILD_FAILED_RC=1\n",
    )

    ok, step, reason = await _build(svc, monkeypatch, esl)

    assert ok is False
    assert step == "docker_build"
    assert reason == "ERROR: failed to solve: bad RUN"


# ------------------------------------------------------------------
# A.20 — the image export's timeout follows the built image's size
# ------------------------------------------------------------------


def test_A20_export_timeout_scales_with_image_size_within_the_pending_budget():
    gib = 1024**3
    # unknown or small image: the build timeout, as before
    assert custom_build_export_timeout(None, 1200, 950, 10 * 1024**2, 3300) == 1200
    assert custom_build_export_timeout(2 * gib, 1200, 950, 10 * 1024**2, 3300) == 1200
    # a 20 GiB image at 10 MiB/s needs 2048 s, more than the build timeout
    assert custom_build_export_timeout(20 * gib, 1200, 950, 10 * 1024**2, 3300) == 2048
    # never past what is left of the budget, even when that is below the build timeout
    assert custom_build_export_timeout(40 * gib, 1200, 950, 10 * 1024**2, 3300) == 2350
    assert custom_build_export_timeout(40 * gib, 1200, 3000, 10 * 1024**2, 3300) == 300
    assert custom_build_export_timeout(None, 1200, 3000, 10 * 1024**2, 3300) == 300
    # budget spent: 1 s, never 0 (the streamer reads 0 as no timeout)
    assert custom_build_export_timeout(None, 1200, 3400, 10 * 1024**2, 3300) == 1


@pytest.mark.asyncio
async def test_A20b_a_large_image_gets_a_size_scaled_export_timeout(svc, monkeypatch):
    ssh_client = _make_dind_ssh()
    inner_run = ssh_client.run

    async def _run(cmd, **kw):
        if "docker image inspect -f" in cmd:
            ssh_client.calls.append(cmd)
            return _ssh_result(stdout=str(20 * 1024**3))
        return await inner_run(cmd, **kw)

    ssh_client.run = _run
    timeouts = {}
    esl = _make_esl()

    async def _esl(**kwargs):
        if "docker save" in kwargs["command"]:
            timeouts["export"] = kwargs["timeout"]
        return await esl(**kwargs)

    monkeypatch.setattr(svc, "execute_and_stream_logs", _esl)
    monkeypatch.setattr(svc, "stream_log", AsyncMock())

    payload = _base_payload(dockerfile_content="FROM alpine\nRUN echo hi\n")
    ok, step, _tail = await svc._custom_build_image(
        ssh_client=ssh_client, payload=payload, log_tag="t", default_extra={"pod_id": payload.pod_id}
    )
    assert ok is True and step is None
    assert any("docker image inspect -f" in c for c in ssh_client.calls)
    assert timeouts["export"] == 2048  # 20 GiB at the default 10 MiB/s, not the 1200 s build timeout


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "size_answer, grants_answer, step",
    [
        ("", "", "build_export"),
        ("not-a-size", "", "build_export"),
        # pod grants unreadable: no build volume can be sized, so the build refuses before it starts
        (str(1024**3), "/a-pod aaa true no bogus-size 0 \n", "build_volume_unmeasured"),
    ],
)
async def test_an_image_of_unknown_size_is_never_loaded_onto_the_host(
    svc, monkeypatch, size_answer, grants_answer, step
):
    ssh_client = _make_dind_ssh()
    inner_run = ssh_client.run

    async def _run(cmd, **kw):
        if "docker image inspect -f" in cmd:
            return _ssh_result(stdout=size_answer)
        if "inspect --size" in cmd:
            return _ssh_result(stdout=grants_answer)
        return await inner_run(cmd, **kw)

    ssh_client.run = _run
    esl = _make_esl()
    monkeypatch.setattr(svc, "execute_and_stream_logs", esl)
    monkeypatch.setattr(svc, "stream_log", AsyncMock())
    payload = _base_payload(dockerfile_content="FROM alpine\nRUN echo hi\n")

    ok, got_step, _reason = await svc._custom_build_image(
        ssh_client=ssh_client, payload=payload, log_tag="t", default_extra={"pod_id": payload.pod_id}
    )

    assert (ok, got_step) == (False, step)
    assert not any("docker load" in command for command in esl.seen + ssh_client.calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("storage_limit_gb, loaded", [(None, True), (1, False)])
async def test_a_build_beside_uncapped_pods_loads_only_on_a_node_that_cannot_cap(
    svc, monkeypatch, storage_limit_gb, loaded
):
    """A node the backend sends no storage limit for cannot cap pod layers, so its pods and fillers carry no cap and
    there is no grant to keep free; on a capping node an uncapped rental container is unreadable and refuses."""
    ssh_client = _make_dind_ssh()
    inner_run = ssh_client.run

    async def _run(cmd, **kw):
        if "lium-flatten-sized" in cmd:
            return _ssh_result(stdout="2026-12-04 10:00:00.000000000 +0000\n")
        if "inspect --size" in cmd:
            return _ssh_result(stdout="/pod_a aaa true no  0 \n/filler_b bbb true always  0 \n")
        return await inner_run(cmd, **kw)

    ssh_client.run = _run
    esl = _make_esl()
    monkeypatch.setattr(svc, "execute_and_stream_logs", esl)
    monkeypatch.setattr(svc, "stream_log", AsyncMock())
    payload = _base_payload(dockerfile_content="FROM alpine\nRUN echo hi\n")
    payload.storage_limit_gb = storage_limit_gb

    ok, step, _reason = await svc._custom_build_image(
        ssh_client=ssh_client, payload=payload, log_tag="t", default_extra={"pod_id": payload.pod_id}
    )

    exports = [c for c in esl.seen if "docker save" in c]
    assert (ok, len(exports)) == ((True, 1) if loaded else (False, 0))
    if loaded:  # the mark read before the grants is what the export compares under the lock
        assert "= '2026-12-04 10:00:00.000000000 +0000' ]" in shlex.split(exports[0])[-1]
    else:  # refused before the build container exists: no build volume is ever sized on an unreadable node
        assert step == "build_volume_unmeasured"
        assert not any("--runtime=sysbox-runc" in c for c in esl.seen + ssh_client.calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["visible-builder", "leftover-volume", "empty-host-listing", "same-pod", "same-pod-uncapped"])
async def test_a_capped_build_is_admitted_only_once_the_last_build_and_its_volumes_are_gone(svc, monkeypatch, case):
    """Each capped build is sized to all of the spare it measures, so a second build on the same executor is refused
    (never given a build container or volume) while the first one counts, and the next is admitted once it is gone:
    visible-builder: the first build's container is on the host's list while it runs;
    leftover-volume: `docker rm -fv` exits 0 though a plugin volume's remove failed, leaving the labelled volume;
    empty-host-listing: the host's list shows nothing, and the admission held until the first teardown still refuses."""
    first, second, third = (_base_payload(dockerfile_content="FROM alpine\nRUN echo hi\n") for _ in range(3))
    second.executor_id = third.executor_id = first.executor_id
    containers: set[str] = set()
    volumes: set[str] = set()
    started: list[str] = []
    ssh_client = _make_dind_ssh()
    inner_run = ssh_client.run

    async def _run(cmd, **kw):
        if "run -d --runtime=sysbox-runc" in cmd:
            name = cmd.split("--name ", 1)[1].split()[0]
            containers.add(name)
            started.append(name)
            if case == "leftover-volume":
                volumes.add(f"vol-{name}")  # its build volume, whatever the mount says
        elif "docker rm -fv" in cmd:
            containers.discard(cmd.split("docker rm -fv ", 1)[1].split()[0])  # a volume left stays
        elif cmd.startswith("/usr/bin/docker ps -aq --filter"):  # the admission's read of the host
            if case == "empty-host-listing":
                return _ssh_result(stdout="")
            prefix = cmd.split("name=^/", 1)[1].split("'")[0]
            listed = [f"id-{n}" for n in containers if n.startswith(prefix)]
            if "docker volume ls -q --filter label=" in cmd:
                listed += sorted(volumes)
            return _ssh_result(stdout="".join(f"{line}\n" for line in listed))
        return await inner_run(cmd, **kw)

    ssh_client.run = _run
    building, release = asyncio.Event(), asyncio.Event()
    esl = _make_esl()

    async def _esl(**kwargs):
        # the first build stays in its build step until released, except where it must finish to leave its volume
        if (
            case != "leftover-volume"
            and "docker build" in kwargs["command"]
            and svc._dind_container_name(first.pod_id) in kwargs["command"]
        ):
            building.set()
            await release.wait()
        return await esl(**kwargs)

    monkeypatch.setattr(svc, "execute_and_stream_logs", _esl)
    monkeypatch.setattr(svc, "stream_log", AsyncMock())

    def build(payload):
        return svc._custom_build_image(
            ssh_client=ssh_client, payload=payload, log_tag="t", default_extra={"pod_id": payload.pod_id}
        )

    if case == "same-pod-uncapped":
        first.storage_limit_gb = second.storage_limit_gb = None
    running = asyncio.create_task(build(first))
    if case == "leftover-volume":
        assert (await asyncio.wait_for(running, 5))[0] is True
        assert not containers and volumes  # container gone, its volume left
    else:
        await asyncio.wait_for(building.wait(), 5)
    if case.startswith("same-pod"):
        second.pod_id = first.pod_id
    ok, step, _reason = await asyncio.wait_for(build(second), 5)
    assert (ok, step) == (False, "build_node_busy")
    assert started == [svc._dind_container_name(first.pod_id)]
    if case.startswith("same-pod"):
        assert containers == set(started)  # the refused retry must leave the first builder alone

    release.set()
    volumes.clear()  # the leftover volume removed
    if case != "leftover-volume":
        assert (await asyncio.wait_for(running, 5))[0] is True
    assert not containers  # the first build's container went with its volumes
    assert (await asyncio.wait_for(build(third), 5))[0] is True


@pytest.mark.asyncio
async def test_a_rebuild_keeps_only_the_neighbours_grants_free_not_the_pods_own(svc, monkeypatch):
    """A reboot or edit of a custom-build pod builds while the pod's own container (or the one it parked) is still on
    the node, and replaces it after the load: that container's allowance passes to the replacement, so the export
    keeps free only what the other containers may write, as the flatten's check does."""
    from services.const import EDIT_PARKED_SUFFIX
    from services.docker_service import FLATTEN_DISK_MARGIN_BYTES

    payload = _base_payload(dockerfile_content="FROM alpine\nRUN echo hi\n")
    payload.storage_limit_gb = 40
    own = svc.get_container_name(payload)
    ssh_client = _make_dind_ssh()
    inner_run = ssh_client.run

    async def _run(cmd, **kw):
        if "lium-flatten-sized" in cmd:
            return _ssh_result(stdout="2026-12-04 10:00:00.000000000 +0000\n")
        if "inspect --size" in cmd:
            return _ssh_result(stdout=(
                f"/{own} aaa true no 40G 0 volume_dind\n/{own}{EDIT_PARKED_SUFFIX} bbb false no 40G 0 volume_dind_old\n"
                "/pod_neighbour ccc true no 10G 0 \n"
            ))
        return await inner_run(cmd, **kw)

    ssh_client.run = _run
    esl = _make_esl()
    monkeypatch.setattr(svc, "execute_and_stream_logs", esl)
    monkeypatch.setattr(svc, "stream_log", AsyncMock())

    outcome = await svc._custom_build_image(
        ssh_client=ssh_client, payload=payload, log_tag="t", default_extra={"pod_id": payload.pod_id}
    )

    assert outcome.ok
    [export] = [c for c in esl.seen if "docker save" in c]
    size = 1024**3  # the built image, as _make_dind_ssh reads it
    assert f"nr={size + FLATTEN_DISK_MARGIN_BYTES + 10 * 1024**3};" in export


@pytest.mark.asyncio
async def test_a_filler_a_customer_create_killed_holds_no_grant_against_the_build(svc, monkeypatch):
    """The build's grant read turns off the restart policy of each filler a customer create killed, as the flatten's
    does, so such a filler, listed stopped with no policy, keeps nothing free and the capped build goes ahead."""
    import services.docker_service as ds_module
    from services.docker_service import FLATTEN_DISK_MARGIN_BYTES

    payload = _base_payload(dockerfile_content="FROM alpine\nRUN echo hi\n")
    payload.storage_limit_gb = 40
    ssh_client = _make_dind_ssh()
    inner_run = ssh_client.run
    reads = []

    async def _run(cmd, **kw):
        if "lium-flatten-sized" in cmd:
            return _ssh_result(stdout="2026-12-04 10:00:00.000000000 +0000\n")
        if "inspect --size" in cmd:
            reads.append(cmd)
            return _ssh_result(stdout="/filler_killed fid false no 30G 0 \n/pod_neighbour ccc true no 10G 0 \n")
        return await inner_run(cmd, **kw)

    ssh_client.run = _run
    esl = _make_esl()
    monkeypatch.setattr(svc, "execute_and_stream_logs", esl)
    monkeypatch.setattr(svc, "stream_log", AsyncMock())
    monkeypatch.setattr(ds_module, "fillers_exiting_after_kill", {"fid"})

    outcome = await svc._custom_build_image(
        ssh_client=ssh_client, payload=payload, log_tag="t", default_extra={"pod_id": payload.pod_id}
    )

    assert outcome.ok
    assert reads and all(r.startswith("/usr/bin/docker update --restart=no fid ") for r in reads)
    [export] = [c for c in esl.seen if "docker save" in c]
    assert f"nr={1024**3 + FLATTEN_DISK_MARGIN_BYTES + 10 * 1024**3};" in export


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("other_kind", "same_executor", "other_reached", "expected_to_load"),
    [
        (None, False, False, True),  # the build's create alone
        ("CUSTOMER_RENTAL", False, True, True),  # a create inside another executor
        ("CUSTOMER_RENTAL", True, False, True),  # queued for this executor's create lock, nothing sized yet
        ("CUSTOMER_RENTAL", True, True, False),  # inside create_container on this executor
        ("FILLER", True, False, True),
        ("FILLER", True, True, False),
    ],
)
async def test_a_build_loads_unless_another_create_is_inside_create_container_on_its_node(
    svc, monkeypatch, other_kind, same_executor, other_reached, expected_to_load
):
    """A create inside create_container on the node may have sized its disk before the mark was read and not yet
    hold its container, so its grant is in neither read: the export refuses before anything is loaded. A create
    still queued for the node's create lock, or on another executor, has sized nothing here and does not."""
    from payload_models.payloads import WorkloadKind
    from services.docker_service import customer_creates

    esl = _make_esl()
    monkeypatch.setattr(svc, "execute_and_stream_logs", esl)
    monkeypatch.setattr(svc, "stream_log", AsyncMock())
    payload = _base_payload(dockerfile_content="FROM alpine\nRUN echo hi\n")

    with contextlib.ExitStack() as stack:
        stack.enter_context(customer_creates.track(payload))
        customer_creates.reached_create_container(payload)
        if other_kind is not None:
            other = payload.model_copy(update={
                "pod_id": "another-pod",
                "workload_kind": WorkloadKind(other_kind),
                "executor_id": payload.executor_id if same_executor else "another-executor",
            })
            stack.enter_context(customer_creates.track(other))
            if other_reached:
                customer_creates.reached_create_container(other)
        outcome = await svc._custom_build_image(
            ssh_client=_make_dind_ssh(), payload=payload, log_tag="t", default_extra={"pod_id": payload.pod_id}
        )

    assert outcome.ok is expected_to_load
    assert any("docker save" in command for command in esl.seen) is expected_to_load
    if not expected_to_load:
        assert outcome.failure_step == "build_node_busy"
        assert not any("docker build" in command for command in esl.seen)


@pytest.mark.asyncio
async def test_the_export_checks_host_room_before_loading_and_names_a_short_disk(svc, monkeypatch):
    from services.docker_service import (
        CUSTOM_BUILD_EXPORT_NO_ROOM_MARKER,
        CUSTOM_BUILD_EXPORT_NO_ROOM_REASON,
        FLATTEN_DISK_MARGIN_BYTES,
        FLATTEN_LOCK_PATH,
    )

    no_room = (False, f"{CUSTOM_BUILD_EXPORT_NO_ROOM_MARKER} avail=1 need=2\n")
    esl = _make_esl(export=no_room)
    monkeypatch.setattr(svc, "execute_and_stream_logs", esl)
    monkeypatch.setattr(svc, "stream_log", AsyncMock())
    payload = _base_payload(dockerfile_content="FROM alpine\nRUN echo hi\n")

    ok, step, reason = await svc._custom_build_image(
        ssh_client=_make_dind_ssh(), payload=payload, log_tag="t", default_extra={"pod_id": payload.pod_id}
    )

    assert (ok, step, reason) == (False, "build_export", CUSTOM_BUILD_EXPORT_NO_ROOM_REASON)
    [export] = [c for c in esl.seen if "docker save" in c]
    assert export.startswith("timeout -k 5 ")  # the host ends it too, and with it the hold on the lock
    # the node disk lock and the room for the staged archive plus the loaded layers come before the load; each
    # staged copy reserves its staging volume's size (storage 1 + volume 2 GiB), not the image's
    layers = 1024**3 + FLATTEN_DISK_MARGIN_BYTES
    assert export.index(FLATTEN_LOCK_PATH) < export.index(f"nr={layers}; ns={3 * 1024**3}; nb={3 * 1024**3};")
    assert export.index(f"nr={layers};") < export.index('[ "$4" -ge "$nr" ]') < export.index("docker load")


@pytest.mark.asyncio
@pytest.mark.parametrize("status, failed_step", [(96, "build_export"), (124, "build_timeout")])
async def test_an_export_that_never_got_the_node_disk_lock_is_no_built_image(svc, monkeypatch, status, failed_step):
    from services.docker_service import CUSTOM_BUILD_EXPORT_FAILED_REASON

    async def esl(**kwargs):
        # the lock wait ends silently (exit 96, nothing on stderr); the streamer fails it only on check_exit_status
        if "docker save" in kwargs.get("command", "") and kwargs.get("check_exit_status"):
            return (False, f"Process exited with status {status}\n")
        return (True, "")

    monkeypatch.setattr(svc, "execute_and_stream_logs", esl)
    monkeypatch.setattr(svc, "stream_log", AsyncMock())
    payload = _base_payload(dockerfile_content="FROM alpine\nRUN echo hi\n")

    ok, step, reason = await svc._custom_build_image(
        ssh_client=_make_dind_ssh(), payload=payload, log_tag="t", default_extra={"pod_id": payload.pod_id}
    )

    assert (ok, step) == (False, failed_step)
    # 124: the host's own `timeout` ended the export
    assert reason.startswith("image export exceeded" if status == 124 else CUSTOM_BUILD_EXPORT_FAILED_REASON)


@pytest.mark.asyncio
async def test_the_renter_never_reads_what_the_host_printed_during_the_export(svc, monkeypatch, caplog):
    from services.docker_service import CUSTOM_BUILD_EXPORT_NO_ROOM_MARKER, CUSTOM_BUILD_EXPORT_NO_ROOM_REASON

    async def lines(*texts):
        for text in texts:
            yield text

    printed = f"{CUSTOM_BUILD_EXPORT_NO_ROOM_MARKER} avail=123456 /var/lib/docker"
    process = AsyncMock(stdout=lines("Loaded /var/lib/docker\n"), stderr=lines(printed + "\n"), exit_status=97)
    real = svc.execute_and_stream_logs

    @contextlib.asynccontextmanager
    async def opened(command):
        yield process

    async def esl(**kwargs):
        if "docker save" not in kwargs["command"]:
            return (True, "")
        return await real(**{**kwargs, "ssh_client": Mock(create_process=opened)})

    streamed = AsyncMock()
    monkeypatch.setattr(svc, "execute_and_stream_logs", esl)
    monkeypatch.setattr(svc, "stream_log", streamed)
    payload = _base_payload(dockerfile_content="FROM alpine\nRUN echo hi\n")

    with caplog.at_level("ERROR"):
        outcome = await svc._custom_build_image(
            ssh_client=_make_dind_ssh(), payload=payload, log_tag="t", default_extra={"pod_id": payload.pod_id}
        )

    assert tuple(outcome) == (False, "build_export", CUSTOM_BUILD_EXPORT_NO_ROOM_REASON)
    texts = [call.args[0] for call in streamed.await_args_list]
    assert texts[-1] == CUSTOM_BUILD_EXPORT_NO_ROOM_REASON
    assert not [text for text in texts if "/var/lib/docker" in text or "status 97" in text]
    assert [text for text in _log_record_texts(caplog) if printed in text]  # ops still read it


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "host_driver, containerd_refusal, loaded",
    [
        ("overlayfs", "containerd root /data/containerd is not on Docker's data-root filesystem", False),
        ("overlayfs", None, True),
        ("zfs", None, False),
        ("overlay2", "never asked", True),
    ],
)
async def test_the_export_loads_only_onto_an_image_store_the_room_check_measures(
    svc, monkeypatch, host_driver, containerd_refusal, loaded
):
    import services.image_flatten as image_flatten
    from services.docker_service import CUSTOM_BUILD_EXPORT_FAILED_REASON

    monkeypatch.setattr(image_flatten, "containerd_store_refusal", AsyncMock(return_value=containerd_refusal))
    esl = _make_esl()
    monkeypatch.setattr(svc, "execute_and_stream_logs", esl)
    monkeypatch.setattr(svc, "stream_log", AsyncMock())
    payload = _base_payload(dockerfile_content="FROM alpine\nRUN echo hi\n")

    outcome = await svc._custom_build_image(
        ssh_client=_make_dind_ssh(host_driver=host_driver),
        payload=payload,
        log_tag="t",
        default_extra={"pod_id": payload.pod_id},
    )

    assert any("docker save" in c for c in esl.seen) is loaded
    assert tuple(outcome) == ((True, None, None) if loaded else (False, "build_export", CUSTOM_BUILD_EXPORT_FAILED_REASON))


_GIB = 1024**3


@pytest.mark.parametrize(
    "devices, root_free, stage_free, build_free, granted, tmpdir, sized_meanwhile, loaded",
    [
        # dockerd stages an 8 GiB import on a separate filesystem with 2 GiB free; the data root has 64 GiB
        ((1, 2, 1), 64 * _GIB, 2 * _GIB, 64 * _GIB, 0, "/stage", False, False),
        # one filesystem: 44 GiB free, 24 GiB of the build's staged copy, the host's staged copy and the layers,
        # 21 GiB already granted to pods
        ((1, 1, 1), 44 * _GIB, 44 * _GIB, 44 * _GIB, 21 * _GIB, None, False, False),
        ((1, 2, 1), 64 * _GIB, 8 * _GIB, 64 * _GIB, 0, "/stage", False, True),
        ((1, 1, 1), 45 * _GIB, 45 * _GIB, 45 * _GIB, 21 * _GIB, None, False, True),
        # the build's volume store on its own filesystem must hold its staged copy
        ((1, 1, 3), 64 * _GIB, 64 * _GIB, 7 * _GIB, 0, None, False, False),
        ((1, 1, 3), 64 * _GIB, 64 * _GIB, 8 * _GIB, 0, None, False, True),
        # the build's volume store shares the host stage's filesystem: it holds both copies
        ((1, 2, 2), 64 * _GIB, 15 * _GIB, 15 * _GIB, 0, "/stage", False, False),
        ((1, 2, 2), 64 * _GIB, 16 * _GIB, 16 * _GIB, 0, "/stage", False, True),
        # room enough, but a create sized its disk after the grants were read: they are stale
        ((1, 1, 1), 45 * _GIB, 45 * _GIB, 45 * _GIB, 21 * _GIB, None, True, False),
    ],
)
def test_the_export_command_loads_only_when_the_staging_and_layer_filesystems_hold_it(
    tmp_path, monkeypatch, devices, root_free, stage_free, build_free, granted, tmpdir, sized_meanwhile, loaded
):
    """The generated command, run by a shell against a fake docker and /proc: the host dockerd (the one in PID 1's
    mount namespace, not a DinD one) decides where the import stages, the build volume's plugin where the build's
    own staged copy grows, and every filesystem is checked."""
    import services.docker_service as ds

    monkeypatch.setattr(ds, "FLATTEN_DISK_MARGIN_BYTES", 0)
    proc = tmp_path / "proc"
    for pid, comm, ns, env in (
        ("1", "systemd", "mnt:[1]", ""),
        ("77", "dockerd", "mnt:[1]", f"PATH=/bin\0DOCKER_TMPDIR={tmpdir}\0" if tmpdir else "PATH=/bin\0"),
        ("88", "dockerd", "mnt:[2]", "DOCKER_TMPDIR=/dind-huge\0"),  # a DinD daemon, never the host's
    ):
        (proc / pid / "ns").mkdir(parents=True)
        (proc / pid / "comm").write_text(comm + "\n")
        (proc / pid / "environ").write_text(env)
        (proc / pid / "ns" / "mnt").symlink_to(ns)
    log = tmp_path / "log"
    docker = tmp_path / "docker"
    docker.write_text(
        f'#!/bin/sh\necho "$@" >> {log}\n'
        '[ "$1" = info ] && echo /var/lib/docker\n'
        f'[ "$1" = run ] && echo {" ".join(map(str, devices))} {root_free} {stage_free} {build_free}\n'
        "[ \"$1\" = plugin ] && printf 'p3\\nenv\\tPATH=/bin\\nenv\\tDATA_DIR=/srv/var/lib/docker/vloopback-v3\\n"
        "mount\\t/srv\\t/\\n'\n"
        '[ "$1" = load ] && echo load-invoked\n'
        "exit 0\n"
    )
    docker.chmod(0o755)
    sized = tmp_path / "sized"
    sized.touch()
    os.utime(sized, (1, 1))
    mark = subprocess.run(["stat", "-c", "%y", str(sized)], capture_output=True, text=True).stdout.strip()
    if sized_meanwhile:
        os.utime(sized, (2, 2))
    cmd = ds.custom_build_export_command(
        "dind_x", "img:1", 8 * _GIB, 5, granted, mark, "vloopback:v3", 8 * _GIB, image_store_driver="overlay2"
    )
    cmd = cmd.replace(ds.FLATTEN_LOCK_PATH, str(tmp_path / "lock")).replace("/usr/bin/docker", str(docker))
    cmd = cmd.replace(ds.FLATTEN_SIZED_PATH, str(sized))
    result = subprocess.run(["sh", "-c", cmd.replace("/proc", str(proc))], capture_output=True, text=True)

    assert (result.returncode, "load-invoked" in result.stdout) == ((0, True) if loaded else (95, False))
    if not sized_meanwhile:
        assert f"src={tmpdir or '/var/lib/docker/tmp'},dst=/s" in log.read_text()
        assert "src=/var/lib/docker/vloopback-v3,dst=/b" in log.read_text()


def _run_export_with_plugin(
    tmp_path, plugin_answer, free, volume_bytes, image_bytes=_GIB, granted=0, image_store_driver="overlay2"
):
    """The export command against a fake docker whose plugin inspect prints `plugin_answer` (the command's template
    output), every path on one filesystem with `free` bytes; returns (exit status, docker's argument log)."""
    import services.docker_service as ds

    proc = tmp_path / "proc"
    for pid, comm in (("1", "systemd"), ("77", "dockerd")):
        (proc / pid / "ns").mkdir(parents=True)
        (proc / pid / "comm").write_text(comm + "\n")
        (proc / pid / "environ").write_text("PATH=/bin\0")
        (proc / pid / "ns" / "mnt").symlink_to("mnt:[1]")
    log = tmp_path / "log"
    answer = tmp_path / "plugin_answer"
    answer.write_text(plugin_answer)
    docker = tmp_path / "docker"
    docker.write_text(
        f'#!/bin/sh\necho "$@" >> {log}\n'
        '[ "$1" = info ] && echo /var/lib/docker\n'
        f'[ "$1" = run ] && echo 1 1 1 {free} {free} {free}\n'
        f'[ "$1" = plugin ] && cat {answer}\n'
        f'[ -e /dev/fd/9 ] && echo lock-inherited >> {log}\n'
        f'flock -n {tmp_path / "lock"} true && echo lock-free >> {log}\n'
        '[ "$1" = load ] && echo load-invoked\n'
        "exit 0\n"
    )
    docker.chmod(0o755)
    cmd = ds.custom_build_export_command(
        "dind_x", "img:1", image_bytes, 5, granted, "", "vloopback", volume_bytes, image_store_driver=image_store_driver
    )
    cmd = cmd.replace(ds.FLATTEN_LOCK_PATH, str(tmp_path / "lock")).replace("/usr/bin/docker", str(docker))
    cmd = cmd.replace(ds.FLATTEN_SIZED_PATH, str(tmp_path / "sized"))
    result = subprocess.run(["sh", "-c", cmd.replace("/proc", str(proc))], capture_output=True, text=True)
    return result.returncode, log.read_text()


@pytest.mark.parametrize(
    "plugin_answer, store",
    [
        # the legacy plugin: an absolute DATA_DIR under no mount, kept in the plugin's own rootfs
        ("abc\nenv\tDATA_DIR=/var/lib/docker/loopback\n", "/var/lib/docker/plugins/abc/rootfs/var/lib/docker/loopback"),
        (
            "abc\npm\t/mnt\nenv\tDATA_DIR=/var/lib/docker/loopback\n",
            "/var/lib/docker/plugins/abc/rootfs/var/lib/docker/loopback",
        ),
        # a DATA_DIR under the plugin's PropagatedMount is in the host's propagated-mount dir, not its rootfs
        ("abc\npm\t/mnt\nenv\tDATA_DIR=/mnt/loopback\n", "/var/lib/docker/plugins/abc/propagated-mount/loopback"),
        # the deepest mount holding DATA_DIR wins; a mount with no source is skipped
        (
            "abc\nenv\tDATA_DIR=/srv/data/lb\nmount\t/srv\t/\nmount\t/srv/data/\t/mnt/big/\nmount\t/srv/data/lb\t<nil>\n",
            "/mnt/big/lb",
        ),
    ],
)
def test_the_export_measures_the_build_volume_store_wherever_the_plugin_keeps_it(tmp_path, plugin_answer, store):
    status, log = _run_export_with_plugin(tmp_path, plugin_answer, 64 * _GIB, 2 * _GIB)

    assert status == 0
    assert f"src={store},dst=/b" in log
    # the shell holds the lock through every docker call, and no child of it does
    assert "lock-free" not in log and "lock-inherited" not in log


def test_a_plugin_with_no_absolute_data_dir_refuses_the_export(tmp_path):
    status, log = _run_export_with_plugin(tmp_path, "abc\nenv\tDATA_DIR=loopback\nmount\t/srv\t/\n", 64 * _GIB, 2 * _GIB)

    assert status == 94
    assert " load" not in log


@pytest.mark.parametrize("short_by, loaded", [(1, False), (0, True)])
def test_the_staged_copies_reserve_the_build_volume_size_not_the_image_size(tmp_path, short_by, loaded):
    # a 1 GiB image whose archive can grow to its 8 GiB staging volume: the build's staged copy and the host's
    # unpacked one each reserve 8 GiB beside the 1 GiB of layers and the margin, on the one filesystem
    import services.docker_service as ds

    need = 17 * _GIB + ds.FLATTEN_DISK_MARGIN_BYTES
    status, _log = _run_export_with_plugin(
        tmp_path, "abc\nenv\tDATA_DIR=/srv/x\nmount\t/srv\t/\n", need - short_by, 8 * _GIB
    )

    assert status == (0 if loaded else 95)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "free, neighbours, granted",
    [
        (100 * _GIB, "", 0),
        (1024 * _GIB, "", 0),
        # a neighbour pod granted 20 GiB it has not written: the export's check keeps it free, so sizing must too
        (100 * _GIB, "/neighbour aaa true no 20G 0 \n", 20 * _GIB),
    ],
)
async def test_a_whole_node_build_volume_is_sized_from_free_disk_so_its_export_fits(
    svc, tmp_path, monkeypatch, free, neighbours, granted
):
    # a whole-node rent orders more than the disk has free: sized from the order, the export's two staged copies
    # alone outgrew the disk. Both mounts can grow during the build, before the export checks free space.
    import services.docker_service as ds

    payload = _base_payload(dockerfile_content="FROM alpine\n")
    payload.storage_limit_gb, payload.volume_limit_gb = 2000, 2000
    monkeypatch.setattr(svc, "get_docker_root_dir", AsyncMock(return_value="/var/lib/docker"))
    monkeypatch.setattr(svc, "_get_fs_available_bytes", AsyncMock(return_value=free))
    ssh = Mock()
    ssh.run = AsyncMock(return_value=Mock(stdout=neighbours))

    data_gb, scratch_gb = await svc._custom_build_volume_gb(ssh, payload, 5, {}, "vloopback:v2")

    spare = free - granted - ds.FLATTEN_DISK_MARGIN_BYTES - ds._FRESH_SIZING_HEADROOM_GB * ds._FRESH_SIZING_GB_BYTES
    assert scratch_gb == spare // (4 * _GIB)
    assert data_gb + scratch_gb == spare // _GIB
    mount = ds.custom_build_storage_mount("vloopback:v2", data_gb, scratch_gb, "lium-build-x")
    assert f"dst=/var/lib/docker,volume-driver=vloopback:v2,volume-opt=size={ds.docker_size(data_gb)}," in mount
    assert f"dst=/var/lib/docker/tmp,volume-driver=vloopback:v2,volume-opt=size={ds.docker_size(scratch_gb)}," in mount
    assert mount.count(f"volume-label={ds.CUSTOM_BUILD_VOLUME_LABEL}=lium-build-x") == 2
    scratch = scratch_gb * _GIB
    for image in (_GIB, scratch):  # a small image, and the largest the scratch volume can stage
        status, _log = _run_export_with_plugin(
            tmp_path / str(image), "abc\nenv\tDATA_DIR=/srv/x\nmount\t/srv\t/\n", free - scratch, scratch, image, granted
        )
        assert status == 0
    # nothing measured is never the ordered size: the build writes its volume before the export's check can refuse,
    # so a failed df, an inspect error or a neighbour pod with no storage cap (unbounded writes) gives no size at all
    monkeypatch.setattr(svc, "_get_fs_available_bytes", AsyncMock(side_effect=Exception("df failed")))
    assert await svc._custom_build_volume_gb(ssh, payload, 5, {}, "vloopback:v2") is None
    monkeypatch.setattr(svc, "_get_fs_available_bytes", AsyncMock(return_value=free))
    for grants_read in (
        AsyncMock(side_effect=Exception("grants unreadable")),
        AsyncMock(return_value=Mock(stdout="/pod_x aaa true no  0 \n")),
    ):
        ssh.run = grants_read
        assert await svc._custom_build_volume_gb(ssh, payload, 5, {}, "vloopback:v2") is None


async def _capped_build(svc, monkeypatch, free_at, host_driver="overlay2", fs_read=None):
    """A capped build whose free-disk read answers `free_at(path)` (or is `fs_read`); returns (outcome, every command
    it ran)."""
    ssh_client = _make_dind_ssh(host_driver=host_driver)
    esl = _make_esl()
    monkeypatch.setattr(svc, "execute_and_stream_logs", esl)
    monkeypatch.setattr(svc, "stream_log", AsyncMock())
    fs_read = fs_read or AsyncMock(side_effect=lambda _ssh, path: free_at(path))
    monkeypatch.setattr(svc, "_get_fs_available_bytes", fs_read)
    payload = _base_payload(dockerfile_content="FROM alpine\nRUN echo hi\n")
    outcome = await svc._custom_build_image(
        ssh_client=ssh_client, payload=payload, log_tag="t", default_extra={"pod_id": payload.pod_id}
    )
    return outcome, esl.seen + ssh_client.calls


@pytest.mark.asyncio
async def test_the_build_volumes_are_sized_from_the_disk_the_plugin_keeps_them_on(svc, monkeypatch):
    # the plugin's store has room for the order while the data root is nearly full: the volumes grow on the store
    import services.docker_service as ds

    outcome, commands = await _capped_build(
        svc, monkeypatch, lambda path: 200 * _GIB if path == _PLUGIN_STORE else _GIB
    )

    assert outcome[0] is True
    run = next(c for c in commands if "run -d --runtime=sysbox-runc" in c)
    ordered = 1 + 2  # the payload's storage and volume limits
    assert f"dst=/var/lib/docker,volume-driver=vloopback:v2,volume-opt=size={ds.docker_size(ordered)}," in run


@pytest.mark.asyncio
@pytest.mark.parametrize("free_gib", [1, 22])  # no spare at all; 2 GiB of spare, under the scratch volume's 1 GiB quarter
async def test_a_build_is_refused_when_the_spare_cannot_hold_the_smallest_build_volumes(svc, monkeypatch, free_gib):
    outcome, commands = await _capped_build(svc, monkeypatch, lambda _path: free_gib * _GIB)

    assert (outcome[0], outcome[1]) == (False, "build_no_room")
    assert not any("--runtime=sysbox-runc" in c for c in commands)  # never given a build container or volume


@pytest.mark.asyncio
async def test_a_stalled_free_disk_read_is_refused_within_the_setup_bound_and_frees_the_node(svc, monkeypatch):
    # the free-disk read runs inside the node's build admission lock: a hung one must not hold it past the setup bound
    import services.docker_service as ds

    monkeypatch.setattr("core.config.settings.CUSTOM_DOCKERFILE_SETUP_STEP_TIMEOUT_SECONDS", 1)

    async def _hangs(*_a):
        await asyncio.Event().wait()

    build = asyncio.ensure_future(_capped_build(svc, monkeypatch, None, fs_read=_hangs))
    done, _ = await asyncio.wait({build}, timeout=5)
    if not done:
        build.cancel()
    assert done, "the stalled read held the build admission past the setup bound"
    outcome, commands = build.result()
    assert (outcome[0], outcome[1]) == (False, "build_volume_unmeasured")
    assert not any("--runtime=sysbox-runc" in c for c in commands)
    assert not any(lock.locked() for lock in ds._capped_build_admission.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("host_driver, copies", [("overlay2", 1), ("overlayfs", 2)])
async def test_the_export_reserves_blobs_and_snapshots_on_the_containerd_store(svc, monkeypatch, host_driver, copies):
    # on the containerd store the load keeps the content blobs beside the unpacked snapshots: twice the 1 GiB image
    import services.docker_service as ds

    monkeypatch.setattr(ds, "image_store_refusal", AsyncMock(return_value=None))
    outcome, commands = await _capped_build(svc, monkeypatch, lambda _path: _ROOMY_DISK_BYTES, host_driver)

    assert outcome[0] is True
    export = next(c for c in commands if "docker save" in c)
    assert f"nr={copies * _GIB + ds.FLATTEN_DISK_MARGIN_BYTES}; " in export


@pytest.mark.asyncio
async def test_the_plugin_store_read_resolves_the_plugins_data_dir_on_the_host(tmp_path):
    import services.docker_service as ds

    docker = tmp_path / "docker"
    docker.write_text(
        "#!/bin/sh\n"
        '[ "$1" = info ] && echo /var/lib/docker\n'
        "[ \"$1\" = plugin ] && printf 'p3\\nenv\\tDATA_DIR=/srv/var/lib/docker/vloopback-v3\\nmount\\t/srv\\t/\\n'\n"
        "exit 0\n"
    )
    docker.chmod(0o755)

    async def _run(cmd, **_kw):
        done = subprocess.run(["sh", "-c", cmd.replace("/usr/bin/docker", str(docker))], capture_output=True, text=True)
        assert done.returncode == 0
        return Mock(stdout=done.stdout)

    store = await ds.DockerService._loopback_store_dir(Mock(), Mock(run=_run), "vloopback:v3", 5)

    assert store == "/var/lib/docker/vloopback-v3"


def test_without_a_build_volume_the_build_staged_copy_counts_on_the_data_root(tmp_path):
    # the build container's anonymous volume grows under the data root: one filesystem holds all three needs
    import services.docker_service as ds

    cmd = ds.custom_build_export_command("dind_x", "img:1", 8 * _GIB, 5, 0, "", image_store_driver="overlay2")
    assert 'b="$root"; ' in cmd and "plugin inspect" not in cmd


def test_the_export_command_refuses_when_the_host_dockerd_cannot_be_found(tmp_path):
    import services.docker_service as ds

    proc = tmp_path / "proc"
    (proc / "1" / "ns").mkdir(parents=True)
    (proc / "1" / "ns" / "mnt").symlink_to("mnt:[1]")
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\n[ "$1" = info ] && echo /var/lib/docker\n[ "$1" = load ] && echo load-invoked\nexit 0\n')
    docker.chmod(0o755)
    cmd = ds.custom_build_export_command("dind_x", "img:1", _GIB, 5, 0, "", image_store_driver="overlay2")
    cmd = cmd.replace(ds.FLATTEN_LOCK_PATH, str(tmp_path / "lock")).replace("/usr/bin/docker", str(docker))
    cmd = cmd.replace(ds.FLATTEN_SIZED_PATH, str(tmp_path / "sized"))  # never sized: an empty mark
    result = subprocess.run(["sh", "-c", cmd.replace("/proc", str(proc))], capture_output=True, text=True)

    assert result.returncode == 94
    assert "load-invoked" not in result.stdout


@pytest.mark.asyncio
async def test_the_build_context_is_written_inside_the_capped_build_volume(svc, monkeypatch):
    ssh_client = _make_dind_ssh()
    esl = _make_esl()
    monkeypatch.setattr(svc, "execute_and_stream_logs", esl)
    monkeypatch.setattr(svc, "stream_log", AsyncMock())
    payload = _base_payload(dockerfile_content="FROM alpine\nRUN echo hi\n")

    await svc._custom_build_image(
        ssh_client=ssh_client, payload=payload, log_tag="t", default_extra={"pod_id": payload.pod_id}
    )

    commands = esl.seen + ssh_client.calls
    assert any("cat > /var/lib/docker/lium-build-context/Dockerfile" in c for c in commands)
    assert not any(" /build" in c for c in commands)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind,step,code", [
    ("CUSTOMER_RENTAL", "build_node_busy", "UnknownError"),
    ("FILLER", "customer_create_in_flight", "RentingInProgress"),
])
async def test_create_refused_while_capped_build_holds_disk(svc, monkeypatch, kind, step, code):
    from payload_models.payloads import WorkloadKind
    from services.docker_service import _capped_build_admission, executor_key

    payload = _base_payload().model_copy(update={"workload_kind": WorkloadKind(kind)})
    ssh = _make_dind_ssh()
    _patch_create_container_happy(svc, monkeypatch, ssh)
    async with _capped_build_admission[executor_key(payload)]:
        result = await svc.create_container(payload, _executor_info_for(payload), Mock(), "key")
    assert result.failure_step == step
    assert result.error_code == docker_service.FailedContainerErrorCodes[code]
    svc.redis_service.remove_pending_pod.assert_awaited_once_with(
        payload.miner_hotkey, payload.executor_id, payload.pod_id, command_id=payload.command_id
    )
    assert not ssh.calls


@pytest.mark.asyncio
async def test_busy_retry_does_not_remove_the_active_builds_artifacts(svc, monkeypatch):
    ssh = _make_dind_ssh()
    _patch_create_container_happy(svc, monkeypatch, ssh)
    cleanup = AsyncMock()
    monkeypatch.setattr(svc, "_cleanup_custom_build_artifacts", cleanup)
    payload = _base_payload(dockerfile_content="FROM ubuntu:24.04\n").model_copy(update={"storage_limit_gb": None})
    builder = (docker_service.executor_key(payload), svc._dind_container_name(payload.pod_id))
    monkeypatch.setattr(docker_service, "_active_builders", {builder})

    result = await svc.create_container(payload, _executor_info_for(payload), Mock(ss58_address="validator"), "key")

    assert result.failure_step == "build_node_busy"
    cleanup.assert_not_awaited()


@pytest.mark.asyncio
async def test_artifact_cleanup_retries_host_timeouts(svc, monkeypatch, caplog):
    run = AsyncMock(return_value=Mock(exit_status=124, stderr=""))
    monkeypatch.setattr(docker_service, "_run_with_host_timeout", run)
    await svc._cleanup_custom_build_artifacts(None, "test", {})
    for cmd in ("image rm", "rm -rf"):
        assert sum(cmd in call.args[1] for call in run.await_args_list) == 2
    assert "124" in caplog.text
