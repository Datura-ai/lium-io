"""DAH-2740 — an edit keeps the pod's current container until the replacement runs, and can undo itself.

The edit path force-removed the pod's own container in the stale sweep (it is never among the
backend's `active_container_names`) and only then created the new one; when `docker rm -fv`
wedged ("did not receive an exit event") or anything after it failed, the customer had neither
pod. Now the container is renamed aside and stopped, the replacement is built under the original
name, and a failure renames the old one back and starts it.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import shlex
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
from payload_models.payloads import ContainerCreated, ContainerWarningCode, FailedContainerRequest
from test_deploy_optimizations import _executor_info, _patch_happy, _payload, _ssh_result

from datura import rental_egress

from core.docker_utils import DockerCommand
from core.utils import retry_ssh_command
from services import docker_service
from services.docker_service import (
    EDIT_PARKED_SUFFIX,
    DockerService,
    _layer_data_check,
    create_steps_after_reply,
    executor_key,
    inflight_creates,
)
from services.gpu_reset import RECENT_RENTER_GPU_RESET_SECONDS, STOPPED_UNITS_READ_COMMAND
from services.host_memory_guard import host_memory_guard_script
from services.hung_gpu_reset import HUNG_GPU_QUERY_COMMAND, HungGpuResult
from services.nvidia_devices import HOST_PROC_GPU_INFO_CMD, SERVER_GPU_INFO_CMD
from services.pod_layer_keep import journal_check_command
from services.redis_service import GPU_RESET_PENDING_KIND
from services.rental_docker_sdk import build_gpu_docker_config
from services.prerun_host_probe import prerun_host_probe_command
from helpers import no_host_start_lock, shared_pod_start_stop_lock


@pytest.fixture
def svc():
    # the same service test_deploy_optimizations builds; a local fixture rather than an import, which
    # pyflakes reads as a name every `svc` parameter below redefines (F811)
    service = DockerService(ssh_service=Mock(), redis_service=Mock(mget=AsyncMock(side_effect=lambda keys: [None] * len(keys)), set=AsyncMock(), write_atomically=AsyncMock(), get_rented_machine=AsyncMock(return_value=None), rented_machines_synced=AsyncMock(return_value=True)), attestation_service=Mock())
    service.redis_service.pod_start_stop_lock = shared_pod_start_stop_lock({})
    service._hold_pod_start_host_lock = no_host_start_lock
    # the pre-run kernel.pid_max read is mandatory and the SSH doubles here do not model /proc
    service._read_host_pid_max = AsyncMock(return_value=4_194_304)
    service._read_host_ram_kib = AsyncMock(return_value=None)
    return service


def _edit_payload(**over):
    return _payload(local_volume="volume_" + "x" * 8, active_container_names=["pod_someone_else"], **over)


def _pod_name(payload) -> str:
    return DockerService.get_container_name(payload)


_PARKED_AT = 1700000123


@pytest.fixture(autouse=True)
def _parked_at(monkeypatch):
    # every edit parks under kept_unmounted_<pod id>_<time>: one fixed time names it
    monkeypatch.setattr("services.docker_service.time", SimpleNamespace(time=lambda: _PARKED_AT, monotonic=time.monotonic))


@pytest.fixture(autouse=True)
def _rules_in_place_before_the_park(monkeypatch):
    # the create's first rules check runs on its own connection before the park; test_rental_egress_guard.py covers it
    monkeypatch.setattr("services.docker_service.require_rental_egress_rules", AsyncMock(return_value=None))


def _kept(payload) -> str:
    return f"kept_unmounted_{payload.pod_id}_{_PARKED_AT}"


def _ssh_recording(*, container_present: bool = True, stop_exit: int = 0, rename_back_exit: int = 0, listed_with_ids: bool = True, kill_stops: bool = False, after_undo: str = "running", restored_status: str = "running", restored_pid: str = "4242"):
    """An ssh mock that answers docker like a host with (or without) the pod's container, recording every command."""
    client = AsyncMock()
    client.image_exists_result = True
    client.image_exists_error = None
    client.commands: list[str] = []

    client.parked_present = False
    # names of kept_unmounted_<pod id>_* containers on the host
    client.kept: list[str] = []
    # the pre-stop volume check's answer: a pod without an encrypted volume unless a test says otherwise
    client.volume_files = _ssh_result(stdout="plain\n")

    def _side(cmd, *args, **kwargs):
        client.commands.append(cmd)
        if "gocryptfs.diriv" in cmd:
            return client.volume_files
        if "docker ps -a" in cmd and "--filter name=" in cmd:
            names = [part.split()[0].rstrip("$").strip("'") for part in cmd.split("--filter name=^")[1:]]
            kept = [k for n in names if n.startswith("kept_unmounted_") for k in client.kept if k.startswith(n)]
            names = [n for n in names if not n.startswith("kept_unmounted_")]
            present = kept + [n for n in names if (n.endswith(EDIT_PARKED_SUFFIX) and client.parked_present) or (not n.endswith(EDIT_PARKED_SUFFIX) and container_present)]
            return _ssh_result(stdout="".join(f"{n} id-{n}\n" if listed_with_ids else f"{n}\n" for n in present))
        if "docker ps --format" in cmd and "--filter status=running" in cmd:  # what runs of the pod after a failed edit
            if after_undo == "unreadable":
                return _ssh_result(exit_status=1, stderr="Cannot connect to the Docker daemon")
            # Docker ORs filters on one key; a paused container is listed only under status=paused
            listed = after_undo == "running" or (after_undo == "paused" and "--filter status=paused" in cmd)
            return _ssh_result(stdout="pod\n" if listed else "")
        if "/usr/bin/docker diff" in cmd:  # the park's layer read: no renter files under the volume path
            return _ssh_result(stdout="drop\n")
        if "/proc/$p/mountinfo" in cmd:  # the park's mount read: the plaintext path is not mounted
            return _ssh_result(stdout="unmounted\n")
        if " -rgc " in cmd:  # DAH-4663: the clock reset answers for the pod's GPU
            return _ssh_result(stdout="GPU-test 0\nGPU-test -rac 0\nGPU-test -rmc 0\n")
        if cmd == HUNG_GPU_QUERY_COMMAND:  # DAH-5301: the pod's GPU is healthy
            return _ssh_result(stdout="GPU-test, 0, 0\n--compute-apps--\n")
        if "docker stop" in cmd:
            return _ssh_result(exit_status=stop_exit, stderr="tried to kill container, but did not receive an exit event")
        if "docker inspect -f '{{.State.Running}}'" in cmd:
            return _ssh_result(stdout="false\n" if kill_stops else "true\n")
        if "{{.Id}} {{.Name}} {{.State.Status}} {{.State.Pid}}" in cmd:  # DAH-8371: the original container, read after the undo
            parked_id = shlex.split(cmd)[-1]
            return _ssh_result(stdout=f"{parked_id} /{parked_id.removeprefix('id-')} {restored_status} {restored_pid}\n")
        if "docker inspect -f '{{.State.Status}}'" in cmd:
            return _ssh_result(stdout="running\n")
        if "docker rename" in cmd and cmd.split()[-2].endswith(EDIT_PARKED_SUFFIX) or cmd.startswith("/usr/bin/docker rename kept_unmounted_"):  # parked -> original name
            return _ssh_result(exit_status=rename_back_exit, stderr="rename back failed")
        return _ssh_result(exit_status=0)

    client.run = AsyncMock(side_effect=_side)

    # the swap's commands are host-bounded (`timeout ... sh -c '<cmd>'`) and open with create_process;
    # hand the inner command to run so it is recorded and answered as written
    async def _create_process(command: str):
        inner = shlex.split(command)[-1] if command.startswith("timeout ") else command
        return Mock(wait=lambda: client.run(inner), wait_closed=AsyncMock())

    client.create_process = _create_process
    return client


async def _run(svc, payload):
    result = await svc.create_container(
        payload=payload,
        executor_info=_executor_info(payload),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )
    # a successful edit removes the parked container after its reply, with the create's session close
    await create_steps_after_reply.wait_until_done(payload.pod_id, executor_key(payload), timeout=10)
    return result


_POWER_READ = (
    "nvidia-smi --query-gpu=uuid,power.limit,power.default_limit,power.min_limit,power.max_limit"
    " --format=csv,noheader,nounits"
)


def _docker(commands: list[str], verb: str) -> list[str]:
    return [c for c in commands if f"/usr/bin/docker {verb}" in c]


@pytest.mark.asyncio
async def test_edit_parks_the_current_container_before_the_sweep_and_removes_it_after_success(svc, monkeypatch):
    payload = _edit_payload()
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    name, parked = _pod_name(payload), _kept(payload)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    assert _docker(ssh.commands, "rename") == [f"/usr/bin/docker rename {name} {parked}"]
    assert _docker(ssh.commands, "stop") == [f"/usr/bin/docker stop -t 10 {parked}"]
    # parked and stopped before the replacement was created
    create_index = ssh.commands.index(f"/usr/bin/docker stop -t 10 {parked}")
    assert svc._run_rental_docker_create_with_port_retry.await_count == 1
    assert create_index < len(ssh.commands)
    # the sweep was told the parked name is not stale
    protected = svc.clean_existing_containers.await_args.kwargs["active_container_names"]
    assert protected == ["pod_someone_else", parked]
    # only after the replacement is up is the old container removed, by its ID: a later edit may park
    # another container under the same name before a late rm lands; the new one is never removed
    assert _docker(ssh.commands, "rm -fv")[-1] == f"/usr/bin/docker rm -fv id-{name}"
    assert f"/usr/bin/docker rm -fv {name} 2>/dev/null || true" not in ssh.commands


@pytest.mark.asyncio
async def test_a_successful_edit_runs_the_same_host_commands(svc, monkeypatch):
    from services import gpu_clocks

    payload = _edit_payload()
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    # the real clock-lock safety net (conftest stubs it): its -rgc is one of the host commands
    monkeypatch.setattr("services.docker_service.reset_leftover_clock_locks", gpu_clocks.reset_leftover_clock_locks)
    monkeypatch.setattr(svc.redis_service, "get", AsyncMock(return_value=None), raising=False)  # no lock records
    monkeypatch.setattr(gpu_clocks.secrets, "token_hex", lambda _n: "t")  # the reset's results file name

    name, parked = _pod_name(payload), _kept(payload)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    host_key = next(cmd for cmd in ssh.commands if "pod_ssh_host_key" in cmd)
    mount_read = next(cmd for cmd in ssh.commands if "/proc/$p/mountinfo" in cmd and "docker diff" not in cmd)
    # DAH-5301: the one hung-GPU query while the old container is parked (a healthy GPU adds nothing), first
    # reading which host services an earlier GPU reset left stopped (DAH-6741). Both race the early power-floor
    # read (a create_task), so only their place against the sequential steps is pinned.
    assert ssh.commands.count(HUNG_GPU_QUERY_COMMAND) == ssh.commands.count(STOPPED_UNITS_READ_COMMAND) == 1
    hung_query = ssh.commands.index(HUNG_GPU_QUERY_COMMAND)
    stopped_read = ssh.commands.index(STOPPED_UNITS_READ_COMMAND)
    assert ssh.commands.index('/usr/bin/docker volume ls --format "{{.Name}}"') < stopped_read < hung_query
    assert hung_query < len(ssh.commands) - 1 - ssh.commands[::-1].index(_POWER_READ)  # before the last power read
    # the NVENC library's read of the server's cards runs beside the last steps
    unordered = (HUNG_GPU_QUERY_COMMAND, STOPPED_UNITS_READ_COMMAND, SERVER_GPU_INFO_CMD)
    assert [cmd for cmd in ssh.commands if cmd not in unordered] == [
        # with the host reads, before anything else on the session and before any container starts
        host_memory_guard_script(),
        # the Volume the old container has mounted: this restart names none, so it leaves the node afterwards
        "/usr/bin/docker inspect --format '{{range .Mounts}}{{println .Driver .Name}}{{end}}' " + name,
        # the pre-run host probe (DAH-3257); no image-label section, the volume is not encrypted; before the park, so
        # a probe that stops the create leaves the current container as it was
        prerun_host_probe_command(
            docker_image=payload.docker_image, image_label=None, with_power=True, miner_hotkey=payload.miner_hotkey
        ),
        # it first says whether a kept-layer recreate of the pod was cut off (DAH-8672): none here
        f"{journal_check_command(payload.pod_id)}; "
        f'/usr/bin/docker ps -a --no-trunc --format "{{{{.Names}}}} {{{{.ID}}}}" --filter name=^{name}$ --filter name=^{name}{EDIT_PARKED_SUFFIX}$ '
        f"--filter name=^kept_unmounted_{payload.pod_id}_",
        # the layer read: renter files under the volume path keep it after the edit
        _layer_data_check(name, "/root"),
        # the mount read: a failed edit brings it back mounted as it was
        mount_read,
        f"/usr/bin/docker rename {name} {parked}",
        f"/usr/bin/docker stop -t 10 {parked}",
        # the layer read again on the stopped container, before the replacement exists
        _layer_data_check(f"id-{name}", "/root"),
        '/usr/bin/docker volume ls --format "{{.Name}}"',
        # the live power floor read twice: beside the volume create, and again right before docker run
        "nvidia-smi --query-gpu=uuid,power.limit,power.default_limit,power.min_limit,power.max_limit"
        " --format=csv,noheader,nounits",
        # no parsed probe here: one inspect asks whether the pod (or its parked copy) is on the host
        f"/usr/bin/docker container inspect {name} >/dev/null 2>&1"
        f" || /usr/bin/docker container inspect {name}{EDIT_PARKED_SUFFIX} >/dev/null 2>&1"
        # or a container an edit kept under its stamped name (where this edit parked it)
        f" || /usr/bin/docker ps -a --filter name=kept_unmounted_{payload.pod_id}_ --format '{{{{.Names}}}}'"
        f" | grep -q '^kept_unmounted_{payload.pod_id}_'",
        "nvidia-smi --query-gpu=uuid,power.limit,power.default_limit,power.min_limit,power.max_limit"
        " --format=csv,noheader,nounits",
        # the kept workspace is read before the run spec binds its name (a missing one would be created empty)
        f"/usr/bin/docker volume inspect {payload.local_volume} --format '{{{{.Driver}}}}'",
        # DAH-4663: the clock-lock safety net resets the pod's GPUs, inside the failed-create cleanup, before docker run
        # with application and memory clocks, every GPU in parallel, each reset under its own SIGKILL timeout
        "sh -c '( timeout -s KILL 15 nvidia-smi -i GPU-test -rgc >/dev/null 2>&1; "
        "echo GPU-test $? | tee -a /tmp/lium-gpu-clock-reset-t 2>/dev/null; "
        "timeout -s KILL 15 nvidia-smi -i GPU-test -rac >/dev/null 2>&1; "
        "echo GPU-test -rac $? | tee -a /tmp/lium-gpu-clock-reset-t 2>/dev/null; "
        "timeout -s KILL 15 nvidia-smi -i GPU-test -rmc >/dev/null 2>&1; "
        "echo GPU-test -rmc $? | tee -a /tmp/lium-gpu-clock-reset-t 2>/dev/null ) & "
        "wait; rm -f /tmp/lium-gpu-clock-reset-t'",
        host_key,
        # the validator's own collector starter (services.executor_payload), not the executor's reported paths
        DockerService._build_inspector_collector_command(_executor_info(payload), "start"),
        f"/usr/bin/docker rm -fv id-{name}",
    ]


@pytest.mark.asyncio
async def test_a_cancelled_step_after_the_reply_keeps_the_edit(svc, monkeypatch):
    """After the reply the edit is a success: a delete's wait timing out, or a shutdown, cancels the
    steps after it, and that removes the parked container instead of undoing the edit."""
    payload = _edit_payload()
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)

    async def inspector_start_that_hangs(**kwargs) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(svc, "_run_inspector_collector_lifecycle", inspector_start_that_hangs)
    name, parked = _pod_name(payload), _kept(payload)

    result = await svc.create_container(
        payload=payload,
        executor_info=_executor_info(payload),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )
    await asyncio.sleep(0)
    steps_finished = await create_steps_after_reply.wait_until_done(payload.pod_id, executor_key(payload), timeout=0.01)

    assert isinstance(result, ContainerCreated)
    assert steps_finished is False
    assert _docker(ssh.commands, "rm -fv")[-1] == f"/usr/bin/docker rm -fv id-{name}"
    assert f"/usr/bin/docker rename {parked} {name}" not in ssh.commands


@pytest.mark.asyncio
async def test_a_second_edit_parks_only_after_the_first_edits_steps_after_reply(svc, monkeypatch):
    """The first edit's steps after its reply (its inspector start, its parked container's removal by ID) finish
    before a second edit of the same pod parks."""
    payload = _edit_payload()
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    inspector_may_start = asyncio.Event()

    async def inspector_start_held(**kwargs) -> None:
        await inspector_may_start.wait()

    monkeypatch.setattr(svc, "_run_inspector_collector_lifecycle", inspector_start_held)
    name, parked = _pod_name(payload), _kept(payload)
    create = dict(
        payload=payload,
        executor_info=_executor_info(payload),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    first_edit = await svc.create_container(**create)
    second_edit = asyncio.create_task(svc.create_container(**create))
    await asyncio.sleep(0.1)
    inspector_may_start.set()
    second_edit_result = await asyncio.wait_for(second_edit, 10)
    await create_steps_after_reply.wait_until_done(payload.pod_id, executor_key(payload), timeout=10)

    assert isinstance(first_edit, ContainerCreated)
    assert isinstance(second_edit_result, ContainerCreated)
    parks = [i for i, command in enumerate(ssh.commands) if command == f"/usr/bin/docker rename {name} {parked}"]
    first_parked_removal = ssh.commands.index(f"/usr/bin/docker rm -fv id-{name}")
    assert len(parks) == 2
    assert first_parked_removal < parks[1]


@pytest.mark.asyncio
async def test_a_second_edit_cancelled_by_a_delete_while_it_waits_never_parks(svc, monkeypatch):
    payload = _edit_payload()
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    inspector_may_start = asyncio.Event()

    async def inspector_start_held(**kwargs) -> None:
        await inspector_may_start.wait()

    monkeypatch.setattr(svc, "_run_inspector_collector_lifecycle", inspector_start_held)
    name, parked = _pod_name(payload), _kept(payload)
    create = dict(
        payload=payload,
        executor_info=_executor_info(payload),
        keypair=Mock(ss58_address="validator-hotkey"),
        private_key="encrypted",
    )

    async def tracked_edit():
        with inflight_creates.track(payload.pod_id, executor_key(payload)):
            return await svc.create_container(**create)

    await svc.create_container(**create)
    second_edit = asyncio.create_task(tracked_edit())
    await asyncio.sleep(0.1)
    inflight_creates.cancel(payload.pod_id, executor_key(payload))
    inspector_may_start.set()
    second_edit_result = await asyncio.wait_for(second_edit, 10)
    await create_steps_after_reply.wait_until_done(payload.pod_id, executor_key(payload), timeout=10)

    assert isinstance(second_edit_result, FailedContainerRequest)
    assert ssh.commands.count(f"/usr/bin/docker rename {name} {parked}") == 1


@pytest.mark.asyncio
async def test_a_failed_edit_restores_the_previous_container(svc, monkeypatch):
    payload = _edit_payload()
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock())
    monkeypatch.setattr(svc, "_run_rental_docker_create_with_port_retry", AsyncMock(side_effect=RuntimeError("gocryptfs: EPERM")))
    name, parked = _pod_name(payload), _kept(payload)

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "docker_run" and "gocryptfs: EPERM" in result.detail
    tail = ssh.commands[-2:]
    assert tail == [
        f"/usr/bin/docker rm -fv {name} 2>/dev/null || true",
        f"/usr/bin/docker rename {parked} {name}",
    ]
    # park stopped the container, so the restore goes through start + gocryptfs remount + sshd — the
    # start_existing_container steps — at the pod's volume path, never a bare `docker start`
    assert f"/usr/bin/docker start {name}" not in ssh.commands
    bring_up = svc._bring_up_existing_container
    bring_up.assert_awaited_once()
    kwargs = bring_up.await_args.kwargs
    assert kwargs["container_name"] == name and kwargs["pod_id"] == payload.pod_id
    assert kwargs["local_volume_path"] == "/root" and kwargs["ssh_client"] is ssh


@pytest.mark.asyncio
@pytest.mark.parametrize("sysbox, step", [
    (False, "container_cleanup"), (False, "encrypted_volume_check"), (True, "encrypted_volume_image_inspect")
])
async def test_a_stalled_volume_read_leaves_the_edit_free_to_restore_the_pod(svc, monkeypatch, sysbox, step):
    payload = _edit_payload(is_sysbox=sysbox, enable_volume_encryption=True)
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.setattr(svc, "probe_prerun_host", AsyncMock(return_value=None))
    monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock())
    monkeypatch.setattr(docker_service, "VOLUME_SIZING_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(docker_service, "CACHE_RECLAIM_TIMEOUT_SECONDS", 0.05)
    if step != "container_cleanup":
        monkeypatch.setattr(svc, "reclaim_dphn_cache_for_rental", AsyncMock(return_value=False))

    read = Mock(side_effect=lambda *a, **kw: asyncio.Event().wait())

    def own_ssh(*args, **kwargs):
        return contextlib.nullcontext(Mock(is_closed=lambda: False, run=read))

    monkeypatch.setattr(docker_service, "_connect_own_ssh", own_ssh)
    result = await asyncio.wait_for(_run(svc, payload), 5)

    read.assert_called_once()
    assert result.failure_step == step
    assert f"/usr/bin/docker rename {_kept(payload)} {_pod_name(payload)}" in ssh.commands
    assert svc._bring_up_existing_container.await_args.kwargs["ssh_client"] is ssh


@pytest.mark.asyncio
@pytest.mark.parametrize("sysbox, step, command", [
    (False, "encrypted_volume_check", "/v/gocryptfs.conf"),
    (True, "encrypted_volume_image_inspect", docker_service._ENCRYPTED_VOLUME_IMAGE_LABEL),
])
@pytest.mark.parametrize("stalls", [False, True])
async def test_a_host_that_takes_four_connections_keeps_the_two_an_undo_needs(svc, monkeypatch, sysbox, step, command, stalls):
    payload = _edit_payload(is_sysbox=sysbox, enable_volume_encryption=True)
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.setattr(svc, "probe_prerun_host", AsyncMock(return_value=None))
    monkeypatch.setattr(svc, "reclaim_dphn_cache_for_rental", AsyncMock(return_value=False))
    monkeypatch.setattr(docker_service, "VOLUME_SIZING_TIMEOUT_SECONDS", 0.05 if stalls else 5)
    answer, reads = ssh.run.side_effect, []

    async def run(cmd, *args, **kwargs):
        if command in cmd:
            reads.append(cmd)
            if stalls:
                await asyncio.Event().wait()
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = run
    dials, opened = [], []

    @contextlib.asynccontextmanager
    async def own_ssh(*args, **kwargs):
        # beside the create's session and Docker's; the first two are slow, so one dialled too early takes their place
        dials.append(len(dials))
        if (mine := dials[-1]) < 2:
            await asyncio.sleep(0.02)
        if len(opened) == 2:  # also later: the uploaded key may be gone by then
            raise ConnectionRefusedError("a fifth connection")
        opened.append((mine, Mock(is_closed=lambda: False)))
        yield opened[-1][1]

    async def bring_up(**kwargs):
        assert kwargs["ssh_client"] is ssh
        async with kwargs["connect_own_ssh"]() as guard, kwargs["start_lock_ssh"]() as lock:
            assert [(0, guard), (1, lock)] == opened
            assert not guard.abort.called and not lock.abort.called

    monkeypatch.setattr(docker_service, "_connect_own_ssh", own_ssh)
    monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock(side_effect=bring_up))
    result = await asyncio.wait_for(_run(svc, payload), 10)

    assert len(reads) == 1 and [mine for mine, _ in opened] == [0, 1]
    if stalls:
        assert result.failure_step == step
        svc._bring_up_existing_container.assert_awaited_once()
        assert f"/usr/bin/docker rename {_kept(payload)} {_pod_name(payload)}" in ssh.commands
    else:
        assert getattr(result, "failure_step", None) != step


@pytest.mark.asyncio
async def test_a_failed_edit_never_removes_a_same_name_container_its_run_kept(svc, monkeypatch):
    # gateway review at 37f8176: the run kept a container under the pod's name that this edit did not make; the undo
    # has no replacement id, and must not remove that container by the pod's name
    payload = _edit_payload()
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock())
    kept = docker_service._SameNameContainerKept("a container named the pod already exists, but this create did not make it")
    monkeypatch.setattr(svc, "_run_rental_docker_create_with_port_retry", AsyncMock(side_effect=kept))
    name = _pod_name(payload)

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert not [c for c in _docker(ssh.commands, "rm") if c.split()[-1] == name or f" {name} " in c]


@pytest.mark.parametrize(
    ("present", "error", "restore_fails", "after_undo", "code"),
    [
        (False, "guard", False, "down", "ExecutorUnreachable"),  # nothing of the pod on the node: no host-fault charge
        (True, "guard", False, "running", "UnknownError"),  # the original pod was brought back running: still billed
        (True, "guard", True, "down", "ExecutorUnreachable"),  # the undo failed too and Docker reports it down
        (True, "guard", True, "running", "UnknownError"),  # the undo failed but the pod may still run: still billed
        (True, "guard", False, "down", "ExecutorUnreachable"),  # brought back, then it exited: not billed
        (True, "guard", True, "unreadable", "UnknownError"),  # an unread state is never taken as down
        # a recovery check's fenced stop froze it and may unpause it: it can resume without a start, still billed
        (True, "guard", True, "paused", "UnknownError"),
        (True, "ordinary", False, "running", "UnknownError"),
        # an edit that failed on anything, whose undo's own guard was refused: down is down, not billed, and our
        # undo's refusal is not the host's fault
        (True, "ordinary", "guard", "down", "PodDownNotHostFault"),
        # finding 3: a replacement that failed on the node's link, then the undo's guard refused: neutral, and the
        # neutral reply goes with no hold (the failure handler decides it, after the code)
        (True, "drop", "guard", "down", "PodDownNotHostFault"),
        (True, "drop", False, "running", "UnknownError"),  # restored: the node's link failure still holds it
        (True, "ordinary", "guard", "running", "UnknownError"),
        # review on lium-platform#3246: the pod's guarded bridge removed on the host (our reaper keeps it) is the host's
        # fault, never the neutral code a provider could trigger by deleting it
        (False, "bridge", False, "down", "ExecutorUnreachable"),  # a balance-stopped pod's reboot: nothing runs
        (True, "bridge", False, "down", "ExecutorUnreachable"),
        (True, "bridge", False, "running", "UnknownError"),  # the original came back: still billed
        (True, "bridge", False, "unreadable", "UnknownError"),
        # the undo's move of the stopped original onto its bridge refused by the host's Docker: the host's
        (True, "ordinary", "move", "down", "ExecutorUnreachable"),
        (True, "ordinary", "move", "running", "UnknownError"),
        # gateway review at 27ac820: the replacement's rules read back missing before its start leave the pod down as
        # the guard's refusal does: Docker's state is read, never UnknownError for a pod the reboot left down
        (False, "readback", False, "down", "ExecutorUnreachable"),
        (True, "readback", False, "running", "UnknownError"),
        # stand 2544-31: the undo's own guard refused too and the pod is down: neutral, as after any other failure
        (True, "readback", "guard", "down", "PodDownNotHostFault"),
        # an edit that failed on anything, whose undo read the rules back missing: the undo's guard refusal as above
        (True, "ordinary", "readback", "down", "PodDownNotHostFault"),
        (True, "ordinary", "readback", "running", "UnknownError"),
    ],
    ids=[
        "absent_guard",
        "restored_guard",
        "restore_failed_guard",
        "restore_failed_still_running",
        "restored_then_exited",
        "state_unreadable",
        "paused_during_fenced_stop",
        "restored_ordinary",
        "ordinary_undo_guard_refused_down",
        "host_fault_undo_guard_refused_down",
        "host_fault_restored",
        "ordinary_undo_guard_refused_running",
        "bridge_gone_absent",
        "bridge_gone_down",
        "bridge_gone_restored",
        "bridge_gone_unreadable",
        "undo_move_refused_down",
        "undo_move_refused_running",
        "readback_refused_absent",
        "readback_refused_restored",
        "readback_refused_undo_guard_refused_down",
        "ordinary_undo_readback_missing_down",
        "ordinary_undo_readback_missing_running",
    ],
)
@pytest.mark.asyncio
async def test_a_reboot_the_guard_refused_is_a_host_fault_only_while_no_container_of_the_pod_runs(
    svc, monkeypatch, present, error, restore_fails, after_undo, code
):
    # DAH-6737 review: the code follows what Docker reports for the pod after the undo, never the undo's own steps
    from payload_models.payloads import FailedContainerErrorCodes
    from services.docker_service import RentalEgressGuardRefused, _RentalEgressRulesMissing

    payload = _edit_payload()
    ssh = _ssh_recording(container_present=present, after_undo=after_undo)
    _patch_happy(svc, monkeypatch, ssh)
    from services.rental_docker_sdk import RentalPodNetworkMoveFailed

    restore_error = {
        "guard": RentalEgressGuardRefused("undo not applied"),
        "move": RentalPodNetworkMoveFailed("Docker SDK move of pod_x onto network lium-rentals-pod_x failed"),
        "readback": _RentalEgressRulesMissing("undo rules missing"),
    }.get(restore_fails, RuntimeError("sshd"))
    monkeypatch.setattr(
        svc, "_bring_up_existing_container", AsyncMock(side_effect=restore_error if restore_fails else None)
    )
    from services.rental_docker_sdk import RentalDockerTransportDropped, RentalPodBridgeGone

    exc = {
        "guard": RentalEgressGuardRefused("not applied"),
        "bridge": RentalPodBridgeGone("Docker network lium-rentals-pod_x is gone since its egress drop was applied"),
        "drop": RentalDockerTransportDropped("ssh channel closed"),
        "readback": _RentalEgressRulesMissing("rules missing"),
    }.get(error, RuntimeError("gocryptfs: EPERM"))
    monkeypatch.setattr(svc, "_run_rental_docker_create_with_port_retry", AsyncMock(side_effect=exc))

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert result.error_code == getattr(FailedContainerErrorCodes, code)
    from services.redis_service import RENTAL_PROBE_FAILED_PREFIX

    held = [c for c in svc.redis_service.set.await_args_list if str(c.args[0]).startswith(RENTAL_PROBE_FAILED_PREFIX)]
    # the node is held only for its own fault, never with the neutral code (no hold, no provider penalty)
    # rules read back missing stop new rentals only: no hold on the node (stand 2544-25), whatever the code
    if code == "PodDownNotHostFault" or error == "readback":
        assert held == []
    elif error in ("guard", "drop") or code == "ExecutorUnreachable":
        assert held


@pytest.mark.real_egress_guard
@pytest.mark.parametrize("stall", ["within_the_guard", "past_the_undos_deadline"])
@pytest.mark.parametrize(("after_undo", "code"), [("down", "PodDownNotHostFault"), ("running", "UnknownError")])
@pytest.mark.asyncio
async def test_an_undo_whose_bridge_reservation_and_release_stall_is_its_guards_refusal(
    svc, monkeypatch, stall, after_undo, code
):
    # gateway review at 3b3c86b on lium-io#2352 (F-80 and the stalled-reservation billing rows): the replacement fails
    # on an ordinary error; the undo's bridge reservation stalls, and so would its release. The refusal is the undo
    # guard's, never the undo's own timeout: a pod left down is not billed, one still running is. The guard runs on a
    # connection of its own, aborted at its deadline, so the stalled command never keeps the session the read of
    # Docker's state needs, and a refused guard's reservation is left to expire, never released over the stall
    from payload_models.payloads import FailedContainerErrorCodes
    from services.rental_docker_sdk import ContainerStateSnapshot

    payload = _edit_payload()
    ssh = _ssh_recording(after_undo=after_undo)
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.setattr(
        svc, "_run_rental_docker_create_with_port_retry", AsyncMock(side_effect=RuntimeError("gocryptfs: EPERM"))
    )
    own_sessions: list = []

    @contextlib.asynccontextmanager
    async def own_ssh(*args, **kwargs):
        own_sessions.append(Mock(is_closed=lambda: False))
        yield own_sessions[-1]

    monkeypatch.setattr(docker_service, "_connect_own_ssh", own_ssh)
    stalled_on: list = []

    async def stalls(on_ssh, network, token):
        stalled_on.append(on_ssh)
        await asyncio.Event().wait()

    monkeypatch.setattr("services.task.checks.rental_egress_guard.reserve_pod_bridge", stalls)
    monkeypatch.setattr("services.task.checks.rental_egress_guard.release_pod_bridge", stalls)
    client = svc.rental_docker_client_factory.client
    client.ensure_network = AsyncMock(return_value="guarded-id")
    client.start = AsyncMock()
    stopped = ContainerStateSnapshot(
        status="exited", running=False, restarting=False, exit_code=0, restart_count=0, error=None, oom_killed=False
    )
    monkeypatch.setattr(docker_service, "_PRE_START_GUARD_DEADLINE_MARGIN_SECONDS", 0.05, raising=False)
    if stall == "within_the_guard":
        monkeypatch.setattr(docker_service, "PRE_START_GUARD_SECONDS", 0.05)
        monkeypatch.setattr(docker_service, "_RESTORE_BRING_UP_TIMEOUT_SECONDS", 2)
        client.inspect_container_state = AsyncMock(return_value=stopped)
    else:
        # the undo's steps before the guard use up most of its deadline; the guard's own 180 s lies far past it
        monkeypatch.setattr(docker_service, "_RESTORE_BRING_UP_TIMEOUT_SECONDS", 0.5)

        async def slow_inspect(**kwargs):
            await asyncio.sleep(0.35)
            return stopped

        client.inspect_container_state = slow_inspect

    result = await asyncio.wait_for(_run(svc, payload), 10)

    assert isinstance(result, FailedContainerRequest)
    assert result.error_code == getattr(FailedContainerErrorCodes, code)
    client.start.assert_not_awaited()
    # the reservation only, on the guard's own connection, aborted when the guard gave up: never released
    assert len(stalled_on) == 1 and stalled_on[0] in own_sessions
    assert stalled_on[0].abort.call_count == 2  # the guard's deadline, then the end of the edit


@pytest.mark.real_egress_guard
@pytest.mark.parametrize(("start", "after_undo", "code"), [
    ("ok", "running", "UnknownError"),
    ("bridge_gone", "down", "ExecutorUnreachable"),
], ids=["restored", "bridge_gone"])
@pytest.mark.asyncio
async def test_a_release_that_stalls_near_the_undos_deadline_keeps_the_undos_result(
    svc, monkeypatch, start, after_undo, code
):
    # gateway review at 2b4ddb8 on lium-io#2352: the guard passed and the undo ran most of its deadline; the
    # reservation's release then dials a host that stopped answering. The release ends before the undo's deadline,
    # so a restored original is never stopped again and a lost bridge is still the host's, never the undo's timeout
    from payload_models.payloads import FailedContainerErrorCodes
    from services.rental_docker_sdk import ContainerStateSnapshot, RentalPodBridgeGone

    payload = _edit_payload()
    ssh = _ssh_recording(after_undo=after_undo)
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.setattr(
        svc, "_run_rental_docker_create_with_port_retry", AsyncMock(side_effect=RuntimeError("gocryptfs: EPERM"))
    )

    @contextlib.asynccontextmanager
    async def own_ssh(*args, **kwargs):
        yield Mock(is_closed=lambda: False)

    monkeypatch.setattr(docker_service, "_connect_own_ssh", own_ssh)
    released: list = []

    async def reserve(on_ssh, network, token):
        return None

    async def guard(on_ssh, attempts=None, required_network_id=None):
        return {}, None

    async def stalls(on_ssh, network, token):
        released.append(network)
        await asyncio.Event().wait()

    monkeypatch.setattr("services.task.checks.rental_egress_guard.reserve_pod_bridge", reserve)
    monkeypatch.setattr("services.task.checks.rental_egress_guard.apply_rental_egress_guard", guard)
    monkeypatch.setattr("services.task.checks.rental_egress_guard.release_pod_bridge", stalls)
    monkeypatch.setattr(docker_service, "_PRE_START_GUARD_DEADLINE_MARGIN_SECONDS", 0.05, raising=False)
    monkeypatch.setattr(docker_service, "_RESTORE_BRING_UP_TIMEOUT_SECONDS", 0.6)
    client = svc.rental_docker_client_factory.client
    client.ensure_network = AsyncMock(return_value="guarded-id")
    client.inspect_container_state = AsyncMock(return_value=ContainerStateSnapshot(
        status="exited", running=False, restarting=False, exit_code=0, restart_count=0, error=None, oom_killed=False
    ))
    if start == "bridge_gone":
        client.start = AsyncMock(side_effect=RentalPodBridgeGone("Docker network of the pod is gone"))
    else:
        client.start = AsyncMock()

    async def remount(**kwargs):
        await asyncio.sleep(0.4)  # the remount uses most of the undo's deadline before the release

    svc._restore_mount_and_sshd_after_start = remount
    # a kept copy: the undo starts it under its kept name and renames it only once it runs, stopping it on any error
    monkeypatch.setattr(docker_service._EditSwap, "_layer_safe_to_remove", AsyncMock(return_value=False))

    result = await asyncio.wait_for(_run(svc, payload), 10)

    assert isinstance(result, FailedContainerRequest)
    assert result.error_code == getattr(FailedContainerErrorCodes, code)
    assert released  # the release was tried, inside the undo's deadline
    # the undo opens by removing the replacement; the park's own stop of the kept copy comes before it
    undo = ssh.commands[next(i for i, c in enumerate(ssh.commands) if c.startswith("/usr/bin/docker rm -fv")):]
    if start == "ok":
        # the restored original keeps running and gets the pod's name back
        assert any(c.startswith("/usr/bin/docker rename kept_unmounted_") for c in undo)
        assert not any(c.startswith("/usr/bin/docker stop") for c in undo)


@pytest.mark.real_egress_guard
@pytest.mark.asyncio
async def test_a_failed_edit_outliving_its_ssh_key_still_restores_the_pod_under_its_start_lock(svc, monkeypatch):
    # 8 Dec (5e0e8399; review on lium-io#2689): the executor purges the validator's key 15 min after its upload. An
    # edit whose replacement fails after that undoes itself: its bridge guard and the pod's host start lock each run on
    # a connection of their own, and one dialled by then is refused ("Permission denied"), leaving the pod down. Both
    # are opened while the key is there.
    import asyncssh
    from services.rental_docker_sdk import ContainerStateSnapshot

    payload = _edit_payload()
    ssh = _ssh_recording(after_undo="running")
    _patch_happy(svc, monkeypatch, ssh)
    key = {"purged": False}

    async def replacement_fails_after_the_purge(*args, **kwargs):
        key["purged"] = True
        raise RuntimeError("gocryptfs: EPERM")

    monkeypatch.setattr(svc, "_run_rental_docker_create_with_port_retry", replacement_fails_after_the_purge)
    dials, holds, holders = [], [], []

    def connection():
        process = Mock(stdout=Mock(readline=AsyncMock(return_value="held\n")))
        holders.append(process)
        conn = Mock(create_process=AsyncMock(side_effect=lambda command: holds.append(command) or process))
        conn.is_closed = Mock(return_value=False)
        return conn

    @contextlib.asynccontextmanager
    async def own_ssh(*args, **kwargs):
        dials.append(key["purged"])
        if key["purged"]:
            raise asyncssh.PermissionDenied("Permission denied for user root on host")
        yield connection()

    async def reserve(on_ssh, network, token):
        return None

    async def guard(on_ssh, attempts=None, required_network_id=None):
        return {}, None

    monkeypatch.setattr(docker_service, "_connect_own_ssh", own_ssh)
    monkeypatch.setattr("services.task.checks.rental_egress_guard.reserve_pod_bridge", reserve)
    monkeypatch.setattr("services.task.checks.rental_egress_guard.apply_rental_egress_guard", guard)
    monkeypatch.setattr("services.task.checks.rental_egress_guard.release_pod_bridge", AsyncMock())
    svc._hold_pod_start_host_lock = DockerService._hold_pod_start_host_lock.__get__(svc)
    svc._prepare_known_hosts_policy = AsyncMock(return_value=object())
    svc._restore_mount_and_sshd_after_start = AsyncMock()
    client = svc.rental_docker_client_factory.client
    client.ensure_network = AsyncMock(return_value="guarded-id")
    client.inspect_container_state = AsyncMock(return_value=ContainerStateSnapshot(
        status="exited", running=False, restarting=False, exit_code=0, restart_count=0, error=None, oom_killed=False
    ))
    client.start = AsyncMock()
    monkeypatch.setattr(docker_service._EditSwap, "_layer_safe_to_remove", AsyncMock(return_value=False))

    result = await asyncio.wait_for(_run(svc, payload), 10)

    assert isinstance(result, FailedContainerRequest)
    assert key["purged"]
    client.start.assert_awaited_once()  # the original pod was started again
    # under the pod's host start lock, a GB10's GPU page pool emptied before the start
    assert holds == [docker_service._pod_start_fence_hold_command(payload.pod_id), docker_service.EMPTY_GPU_PAGE_POOL]
    assert True not in dials  # nothing authenticated after the purge
    assert len(dials) == 3  # the guard, the start lock and cache reclaim
    assert all(p.close.called for p in holders if p.stdout.readline.await_count)  # the lock went with its hold


@pytest.mark.parametrize(("undo", "after_undo", "code"), [
    ("guard", "down", "PodDownNotHostFault"),
    ("guard", "running", "ContainerVanished"),
    ("ok", "down", "ContainerVanished"),
], ids=["vanished_undo_guard_refused_down", "vanished_undo_guard_refused_running", "vanished_undo_ok"])
@pytest.mark.asyncio
async def test_a_vanished_replacement_never_masks_an_undo_guard_refusal_that_left_the_pod_down(
    svc, monkeypatch, undo, after_undo, code
):
    # F-26 (DAH-6737 review): the replacement starts and is gone during bootstrap; the undo's guard is refused and
    # Docker reports nothing of the pod running: not billed (PodDownNotHostFault), never ContainerVanished
    from payload_models.payloads import FailedContainerErrorCodes
    from services.docker_service import RentalEgressGuardRefused

    payload = _edit_payload()
    ssh = _ssh_recording(after_undo=after_undo)
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.setattr(
        svc,
        "_bring_up_existing_container",
        AsyncMock(side_effect=RentalEgressGuardRefused("undo not applied") if undo == "guard" else None),
    )
    monkeypatch.setattr(
        svc, "install_open_ssh_server_and_start_ssh_service_with_rental_docker", AsyncMock(side_effect=RuntimeError("sshd"))
    )
    monkeypatch.setattr(svc, "_run_rental_docker_create_with_port_retry", AsyncMock(return_value="replacement-id"))
    monkeypatch.setattr(svc, "cleanup_failed_container_creation", AsyncMock(return_value=True))  # it was gone

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert result.error_code == getattr(FailedContainerErrorCodes, code)


_OLD_CARDS = [f"GPU-old-{i}" for i in range(1, 9)]


def _gpu_request(uuids: list[str]) -> list[dict]:
    return [{"Driver": "", "Count": 0, "DeviceIDs": uuids, "Capabilities": [["gpu"]], "Options": {}}]


def _reads_gpu_list(cmd: str) -> bool:
    # the undo's counted read; the pre-run probe reads the same directory without counting it
    return "/proc/driver/nvidia/gpus" in cmd and "wc -l" in cmd


def _answer_parked_gpus(
    ssh, device_requests, entries: int = 0, host_rows: list[str] = (), container_rows: list[str] = (), list_exit: int = 0
):
    # the undo's reads: the parked container's device request, then the node's kernel GPU list (entry count, host rows)
    answer = ssh.run.side_effect

    def _side(cmd, *args, **kwargs):
        if ".HostConfig.DeviceRequests" in cmd:
            ssh.commands.append(cmd)
            return _ssh_result(stdout=json.dumps(device_requests) + "\n")
        if _reads_gpu_list(cmd):
            ssh.commands.append(cmd)
            # the container's own view answers only a command that falls back to it
            rows = list(host_rows) or (list(container_rows) if HOST_PROC_GPU_INFO_CMD in cmd else [])
            listing = f"{entries}\n" + "".join(f"{uuid}, {minor}\n" for minor, uuid in enumerate(rows))
            return _ssh_result(exit_status=list_exit, stdout="" if list_exit else listing)
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side


@pytest.mark.parametrize(
    ("entries", "host_rows", "container_rows", "fails_at_gpu", "starts"),
    [
        (8, [f"GPU-new-{i}" for i in range(1, 9)], [], True, False),
        (8, [*_OLD_CARDS[:7], "GPU-new-8"], [], True, False),
        (8, _OLD_CARDS, [], False, True),
        (0, [], [], False, True),
        (8, _OLD_CARDS[:7], [], False, True),  # one entry could not be read: it may be the pod's
        (8, [], [*_OLD_CARDS[:7], "GPU-new-8"], False, True),  # binds stale after a GPU reset name a card set that is gone
    ],
    ids=["card_set_swapped", "one_of_eight_missing", "all_present", "list_empty", "list_incomplete", "host_view_empty"],
)
@pytest.mark.asyncio
async def test_a_failed_edit_skips_the_restore_start_when_any_pod_gpu_left_the_node(
    svc, monkeypatch, caplog, entries, host_rows, container_rows, fails_at_gpu, starts
):
    # Docker refuses the start with `unknown device` when any one card of the device request is gone, so the old
    # container gets its name back, stopped; a list that is not read completely keeps the start
    from services.nvidia_devices import MissingRentedGpuError

    payload = _edit_payload()
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    _answer_parked_gpus(ssh, _gpu_request(_OLD_CARDS), entries, host_rows, container_rows)
    monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock())
    if fails_at_gpu:
        missing = [u for u in _OLD_CARDS if u not in host_rows]
        error = MissingRentedGpuError(requested_uuids=_OLD_CARDS, visible_uuids=host_rows, missing_uuids=missing)
        monkeypatch.setattr("services.docker_service.build_gpu_docker_config_for_executor", AsyncMock(side_effect=error))
    else:
        monkeypatch.setattr(svc, "_run_rental_docker_create_with_port_retry", AsyncMock(side_effect=RuntimeError("sshd install failed")))
    name, parked = _pod_name(payload), _kept(payload)

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert ssh.commands.count(f"/usr/bin/docker rename {parked} {name}") == 1
    assert f"/usr/bin/docker start {name}" not in ssh.commands
    if starts:
        svc._bring_up_existing_container.assert_awaited_once()
    else:
        svc._bring_up_existing_container.assert_not_awaited()
        assert "restore skipped: pod GPUs no longer on node" in caplog.text
        assert "unknown device" not in caplog.text


@pytest.mark.asyncio
async def test_an_edit_failed_at_the_kept_copy_never_starts_a_container_whose_card_left(svc, monkeypatch, caplog):
    # the edit failed before the GPU step, so no GPU error tells the undo: it reads the node itself
    payload = _edit_payload()
    ssh = _ssh_recording()
    ssh.kept = [f"kept_unmounted_{payload.pod_id}_1700000000"]
    _report_unmounted(ssh)
    _answer_parked_gpus(ssh, _gpu_request(_OLD_CARDS), 8, [*_OLD_CARDS[:7], "GPU-new-8"])
    answer = ssh.run.side_effect

    def _side(cmd, *args, **kwargs):
        if "/usr/bin/docker cp" in cmd:
            ssh.commands.append(cmd)
            return _ssh_result(exit_status=1, stderr="no space left on device")
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock())

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "park_current_container"
    svc._bring_up_existing_container.assert_not_awaited()
    assert _docker(ssh.commands, "start") == []
    assert "restore skipped: pod GPUs no longer on node" in caplog.text
    assert "unknown device" not in caplog.text


@pytest.mark.asyncio
async def test_a_gpu_list_read_that_times_out_keeps_the_restore_start_and_the_edits_own_failure(svc, monkeypatch):
    payload = _edit_payload()
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    _answer_parked_gpus(ssh, _gpu_request(_OLD_CARDS), list_exit=124)
    monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock())
    monkeypatch.setattr(svc, "_run_rental_docker_create_with_port_retry", AsyncMock(side_effect=RuntimeError("gocryptfs: EPERM")))

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "docker_run"
    assert any(_reads_gpu_list(c) for c in ssh.commands)
    svc._bring_up_existing_container.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_container_that_requests_all_gpus_is_started_without_reading_the_gpu_list(svc, monkeypatch):
    payload = _edit_payload()
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    _answer_parked_gpus(ssh, [{"Driver": "", "Count": -1, "DeviceIDs": None, "Capabilities": [["gpu"]]}])
    monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock())
    monkeypatch.setattr(svc, "_run_rental_docker_create_with_port_retry", AsyncMock(side_effect=RuntimeError("gocryptfs: EPERM")))

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert any(".HostConfig.DeviceRequests" in c for c in ssh.commands)
    assert not any(_reads_gpu_list(c) for c in ssh.commands)
    svc._bring_up_existing_container.assert_awaited_once()


@pytest.mark.parametrize(
    ("stop_exit", "listed_with_ids", "details", "renamed", "restored_status", "state"),
    [
        (1, True, ("could not be stopped", "did not receive an exit event"), True, "running", "running"),
        (1, True, ("could not be stopped", "did not receive an exit event"), True, "exited", "down"),
        (0, False, ("without its container ID",), False, "running", None),
    ],
    ids=["unstoppable", "unstoppable_then_exited", "listed_without_its_id"],  # the removal after the reply could only go by name, which a later edit reuses
)
@pytest.mark.asyncio
async def test_an_unstoppable_container_fails_the_edit_before_anything_is_destroyed(svc, monkeypatch, stop_exit, listed_with_ids, details, renamed, restored_status, state):
    payload = _edit_payload()
    monkeypatch.setattr("services.docker_service._PARK_KILL_SETTLE_SECONDS", 0)
    ssh = _ssh_recording(stop_exit=stop_exit, listed_with_ids=listed_with_ids, restored_status=restored_status)
    _patch_happy(svc, monkeypatch, ssh)
    name, parked = _pod_name(payload), _kept(payload)

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "park_current_container"
    assert all(detail in result.detail for detail in details)
    if stop_exit:
        assert "the pod was left as it was" not in result.detail
        assert f'"pod_state_after_undo": "{state}"' in result.detail
    assert _docker(ssh.commands, "rename") == [
        f"/usr/bin/docker rename {name} {parked}",
        f"/usr/bin/docker rename {parked} {name}",
    ] * renamed
    # the only rm is the best-effort sweep of a leftover parked name from an earlier edit
    destructive = [c for c in _docker(ssh.commands, "rm -fv") if not c.endswith("2>/dev/null || true")]
    assert destructive == []
    svc._run_rental_docker_create_with_port_retry.assert_not_awaited()
    svc.clean_existing_containers.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_failed_stop_that_docker_kill_ends_still_parks_and_edits(svc, monkeypatch):
    # DinD pods: the first `docker stop` misses its exit event, a kill seconds later works
    monkeypatch.setattr("services.docker_service._PARK_KILL_SETTLE_SECONDS", 0)
    payload = _edit_payload()
    ssh = _ssh_recording(stop_exit=1, kill_stops=True)
    _patch_happy(svc, monkeypatch, ssh)
    parked = _kept(payload)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    assert _docker(ssh.commands, "kill") == [f"/usr/bin/docker kill {parked}"]
    assert _docker(ssh.commands, "rename") == [f"/usr/bin/docker rename {_pod_name(payload)} {parked}"]


@pytest.mark.parametrize("direct_kill_stops", [True, False], ids=["direct_kill_works", "host_fault"])
@pytest.mark.asyncio
async def test_a_kill_without_an_exit_event_falls_back_to_killing_the_processes(svc, monkeypatch, direct_kill_stops):
    # F-1633: `docker kill` got no exit event; kill init + shim like the delete path, else report the host's fault
    monkeypatch.setattr("services.docker_service._PARK_KILL_SETTLE_SECONDS", 0)
    monkeypatch.setattr("services.docker_service._PARK_KILL_WAIT_SECONDS", 1)
    payload = _edit_payload()
    ssh = _ssh_recording(stop_exit=1)
    inner = ssh.run
    killed_directly = []

    async def unkillable(cmd, *args, **kwargs):
        if cmd.startswith("/usr/bin/docker kill"):
            ssh.commands.append(cmd)
            return _ssh_result(exit_status=1, stderr="cannot kill container: tried to kill container, but did not receive an exit event")
        if "{{.State.Pid}}" in cmd and "echo \"killed pid=" in cmd:  # the direct kill, not the layer or mount read
            killed_directly.append(cmd)
        if "docker inspect -f '{{.State.Running}}'" in cmd and killed_directly:
            return _ssh_result(stdout="false\n" if direct_kill_stops else "true\n")
        return await inner(cmd, *args, **kwargs)

    ssh.run = unkillable
    _patch_happy(svc, monkeypatch, ssh)
    parked = _kept(payload)

    result = await _run(svc, payload)

    assert killed_directly == [DockerCommand.kill_container_processes(parked)]
    if direct_kill_stops:
        assert isinstance(result, ContainerCreated)
    else:
        assert isinstance(result, FailedContainerRequest)
        assert result.failure_step == "container_cleanup"
        svc._run_rental_docker_create_with_port_retry.assert_not_awaited()


@pytest.mark.parametrize(
    ("init", "docker_catches_up_after", "step", "others"),
    [
        ("gone", 3, None, "killed"),  # a big sysbox pod's teardown: init is dead, dockerd reports the exit a few reads later
        ("gone", None, "park_current_container", "killed"),  # init is dead but dockerd never catches up: not the host's fault
        ("alive", 2, None, "killed"),  # a pid-namespace init still reaping its children reads alive, then the container stops
        ("alive", None, "container_cleanup", "killed"),  # init outlived SIGKILL (F-1633) and it never stops: the host's fault
        ("unknown", None, "container_cleanup", "killed"),  # init unreadable and the container never stops
        # Docker reports it stopped, but processes of the container outlived the direct kill, or no id was verified
        ("gone", 1, "park_current_container", "failed"),
        ("gone", 1, "park_current_container", "skipped"),
    ],
    ids=["slow_teardown_parks", "dockerd_lags", "reaping_init_parks", "init_survives", "unreadable_and_running",
         "processes_left_fail_the_park", "unverified_id_fails_the_park"],
)
@pytest.mark.asyncio
async def test_only_an_init_that_outlives_sigkill_is_unkillable(
    svc, monkeypatch, init, docker_catches_up_after, step, others
):
    # DAH-7025: one State.Running read 3 s after the direct kill called a slow DinD teardown "unkillable"
    monkeypatch.setattr("services.docker_service._PARK_KILL_SETTLE_SECONDS", 0)
    monkeypatch.setattr("services.docker_service._PARK_KILL_WAIT_SECONDS", 10)
    payload = _edit_payload()
    # once Docker reports the stop, the undo starts the container again with a new init
    ssh = _ssh_recording(stop_exit=1, restored_pid="4242" if docker_catches_up_after is None else "5151")
    inner = ssh.run
    reads_after_direct_kill = []

    async def slow(cmd, *args, **kwargs):
        if cmd.startswith("/usr/bin/docker kill"):
            ssh.commands.append(cmd)
            return _ssh_result(exit_status=1, stderr="cannot kill container: tried to kill container, but did not receive an exit event")
        if cmd == DockerCommand.kill_container_processes(_kept(payload)):
            ssh.commands.append(cmd)
            reads_after_direct_kill.append(0)
            return _ssh_result(stdout=f"killed pid=4242 shim=4241 others={others} init={init}\n")
        if "docker inspect -f '{{.State.Running}}'" in cmd and reads_after_direct_kill:
            reads_after_direct_kill[0] += 1
            caught_up = docker_catches_up_after is not None and reads_after_direct_kill[0] >= docker_catches_up_after
            return _ssh_result(stdout="false\n" if caught_up else "true\n")
        return await inner(cmd, *args, **kwargs)

    ssh.run = slow
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    if step is None:
        assert isinstance(result, ContainerCreated)
    else:
        assert isinstance(result, FailedContainerRequest)
        assert result.failure_step == step
        # DAH-8371: Docker's "running" proves nothing while it still names the dead init
        state = "unknown" if init == "gone" and docker_catches_up_after is None else "running"
        assert f'"pod_state_after_undo": "{state}"' in result.detail
        svc._run_rental_docker_create_with_port_retry.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_slow_dockerd_keeps_the_park_within_one_wait(svc, monkeypatch):
    # DAH-7025 review: each State.Running read answered 36 s late, so a delete waiting for the edit it cancelled gave up first
    clock = [0.0]
    monkeypatch.setattr("services.docker_service.time", SimpleNamespace(time=lambda: _PARKED_AT, monotonic=lambda: clock[0]))
    monkeypatch.setattr("services.docker_service._PARK_KILL_SETTLE_SECONDS", 0)
    payload = _edit_payload()
    ssh = _ssh_recording(stop_exit=1)
    inner_run, inner_open = ssh.run, ssh.create_process
    direct_kill = DockerCommand.kill_container_processes(_kept(payload))
    host_timeouts, rename_back_timeouts = [], []

    async def no_exit_event(cmd, *args, **kwargs):
        if cmd.startswith("/usr/bin/docker kill"):
            ssh.commands.append(cmd)
            return _ssh_result(exit_status=1, stderr="cannot kill container: tried to kill container, but did not receive an exit event")
        if cmd == direct_kill:
            ssh.commands.append(cmd)
            return _ssh_result(stdout="killed pid=4242 shim=4241 init=gone\n")
        return await inner_run(cmd, *args, **kwargs)

    async def opened(command: str):
        inner = shlex.split(command)[-1] if command.startswith("timeout ") else command
        if inner == direct_kill or "{{.State.Running}}" in inner:
            host_timeouts.append(int(shlex.split(command)[3]))
        if "{{.State.Running}}" in inner:
            clock[0] += 12  # dockerd answers each read late, still "running"
        if inner.startswith("/usr/bin/docker rename kept_unmounted_"):
            rename_back_timeouts.append(int(shlex.split(command)[3]))
        return await inner_open(command)

    ssh.run = no_exit_event
    ssh.create_process = opened
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    # the direct kill comes first, then reads that each end by the one 30 s budget; none starts past it, and the
    # park makes no read of its own: the wait's last read ("running") decides the rename back
    assert host_timeouts == [30, 30, 18, 6]
    # the rename back is a write: cut short after dockerd applied it, the restore would remove the renter's pod
    assert rename_back_timeouts == [60]
    assert isinstance(result, FailedContainerRequest) and result.failure_step == "park_current_container"


@pytest.mark.asyncio
async def test_a_delete_during_the_wait_after_the_kill_ends_the_edit_inside_its_wait(svc, monkeypatch):
    # DAH-7025 review: a delete arrived during the first post-kill read, which dockerd answered 36 s late; the delete
    # gave up waiting and tore down while the edit still worked. The edit now gives way and leaves the parked
    # container to the delete, which removes the pod's kept containers.
    payload = _edit_payload()
    ssh = _ssh_recording(stop_exit=1)
    inner = ssh.run
    first_read_started, never = asyncio.Event(), asyncio.Event()

    async def dockerd_hangs_after_the_kill(cmd, *args, **kwargs):
        if cmd.startswith("/usr/bin/docker kill"):
            ssh.commands.append(cmd)
            return _ssh_result(exit_status=1, stderr="cannot kill container: tried to kill container, but did not receive an exit event")
        if cmd == DockerCommand.kill_container_processes(_kept(payload)):
            ssh.commands.append(cmd)
            return _ssh_result(stdout="killed pid=4242 shim=4241 init=gone\n")
        if "docker inspect -f '{{.State.Running}}'" in cmd:
            ssh.commands.append(cmd)
            first_read_started.set()
            await never.wait()
        return await inner(cmd, *args, **kwargs)

    ssh.run = dockerd_hangs_after_the_kill
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock())

    async def tracked_edit():
        with inflight_creates.track(payload.pod_id, executor_key(payload)):
            return await _run(svc, payload)

    edit = asyncio.create_task(tracked_edit())
    await asyncio.wait_for(first_read_started.wait(), 10)
    assert inflight_creates.cancel(payload.pod_id, executor_key(payload))

    assert await inflight_creates.wait_until_done(payload.pod_id, 5, executor_key(payload))
    result = await edit
    assert isinstance(result, FailedContainerRequest) and result.failure_step == "cancelled_by_delete"
    # nothing after the hung read: no rename back, no restore, no removal of the parked container
    assert ssh.commands[-1].startswith("/usr/bin/docker inspect -f '{{.State.Running}}'")
    svc._bring_up_existing_container.assert_not_awaited()


@pytest.mark.parametrize(("init_exits_on_read", "step"), [(2, "park_current_container"), (None, "container_cleanup")],
                         ids=["init_exits_before_the_deadline", "init_survives_to_the_deadline"])
@pytest.mark.asyncio
async def test_an_init_that_exits_after_the_first_reading_is_not_unkillable(svc, monkeypatch, init_exits_on_read, step):
    # DAH-7025 review: init read alive once at 3 s, exited at 10 s, Docker said Running=true to the deadline
    monkeypatch.setattr("services.docker_service._PARK_KILL_SETTLE_SECONDS", 0)
    monkeypatch.setattr("services.docker_service._PARK_KILL_WAIT_SECONDS", 10)
    payload = _edit_payload()
    ssh = _ssh_recording(stop_exit=1)
    inner = ssh.run
    direct = "killed pid=4242 started=777 shim=4241 init=alive\n"
    probe = DockerCommand.init_state(direct)
    init_reads = []

    async def slow(cmd, *args, **kwargs):
        if cmd.startswith("/usr/bin/docker kill"):
            ssh.commands.append(cmd)
            return _ssh_result(exit_status=1, stderr="cannot kill container: tried to kill container, but did not receive an exit event")
        if cmd == DockerCommand.kill_container_processes(_kept(payload)):
            ssh.commands.append(cmd)
            return _ssh_result(stdout=direct)
        if cmd == probe:
            init_reads.append(cmd)
            gone = init_exits_on_read is not None and len(init_reads) >= init_exits_on_read
            return _ssh_result(stdout="init=gone\n" if gone else "init=alive\n")
        if "docker inspect -f '{{.State.Running}}'" in cmd:
            return _ssh_result(stdout="true\n")
        return await inner(cmd, *args, **kwargs)

    ssh.run = slow
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == step
    state = "unknown" if init_exits_on_read else "running"
    assert f'"pod_state_after_undo": "{state}"' in result.detail
    assert init_reads, "init was never re-read"
    svc._run_rental_docker_create_with_port_retry.assert_not_awaited()


def test_the_init_reread_tells_a_live_init_from_an_exited_one():
    import subprocess

    assert DockerCommand.init_state("killed pid=42 started=9 shim=none init=gone") is None
    child = subprocess.Popen(["sleep", "60"])
    try:
        started = open(f"/proc/{child.pid}/stat").read().rsplit(") ", 1)[1].split()[19]
        alive = DockerCommand.init_state(f"killed pid={child.pid} started={started} shim=none init=alive")
        assert subprocess.run(["sh", "-c", alive], capture_output=True, text=True).stdout.strip() == "init=alive"
    finally:
        child.kill()
    child.wait()
    assert subprocess.run(["sh", "-c", alive], capture_output=True, text=True).stdout.strip() == "init=gone"


CID = "ab" * 32


def _cgroup_kill(tmp_path, cid, dirs, pid=None, files=None, init_cgroup=f"0::/system.slice/docker-{CID}.scope\n",
                 scan=None, reap=False):
    """Run the direct kill on a real child (the init), its id lookup answering `cid`, against a fake host cgroup tree
    (tmp_path/<dir>, with a cgroup.kill file where dirs[dir] is True, and each files[path] written as given); the
    init's cgroup reads as `init_cgroup`, and `scan` (a format string given the init's pid) stands in for the FUSE
    abort. Every shell `kill` is logged to tmp_path/kills. Returns (stdout, {dir: cgroup.kill text})."""
    import subprocess
    import threading

    from core.docker_utils import _FUSE_ABORT_SCRIPT

    for d, has_kill in dirs.items():
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
        if has_kill:
            (tmp_path / d / "cgroup.kill").write_text("")
    for path, text in (files or {}).items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        if text is None:
            (tmp_path / path).mkdir()   # a file the script can never write
        else:
            (tmp_path / path).write_text(text)
    init = subprocess.Popen(["sleep", "60"])
    try:
        script = DockerCommand.kill_container_processes("pod_x")
        id_lookup = "$(/usr/bin/docker inspect -f '{{.Id}}' pod_x 2>/dev/null)"
        pid_lookup = "$(/usr/bin/docker inspect -f '{{.State.Pid}}' \"$cid\" 2>/dev/null)"
        host = "nsenter -t 1 -m -C -- "
        assert pid_lookup in script and id_lookup in script and host in script and "/sys/fs/cgroup" in script
        if reap:   # the init is reaped the moment it dies, so its pid is free for reuse
            threading.Thread(target=init.wait, daemon=True).start()
        (tmp_path / "init.cgroup").write_text(init_cgroup)
        if scan is not None:
            script = script.replace(shlex.quote(_FUSE_ABORT_SCRIPT), shlex.quote(scan.format(pid=init.pid)))
        script = (script.replace(pid_lookup, str(init.pid) if pid is None else pid).replace(id_lookup, f"'{cid}'")
                  .replace(host, "").replace("/sys/fs/cgroup", str(tmp_path))
                  .replace("/proc/{pid}/cgroup", str(tmp_path / "init.cgroup")))
        # A pidfd reports exit without reaping the zombie that the script must still inspect.
        wait_for_exit = """
import os, select, sys
try:
    pidfd = os.pidfd_open(int(sys.argv[1]))
except ProcessLookupError:
    sys.exit(0)
exits = select.poll()
exits.register(pidfd, select.POLLIN)
exits.poll(3000)
"""
        script = script.replace("sleep 3; now=", f'python3 -c {shlex.quote(wait_for_exit)} "$pid" || exit 1; now=')
        log = tmp_path / "kills"
        script = f'kill() {{ echo "$*" >> {log}; command kill "$@"; }}; ' + script
        ran = subprocess.run(["sh", "-c", script], capture_output=True, text=True, timeout=20)
    finally:
        init.kill()
        init.wait()
    return ran.stdout, {d: (tmp_path / d / "cgroup.kill").read_text() for d, has in dirs.items() if has}


def test_the_direct_kill_reads_a_killed_init_as_gone(tmp_path):
    # the killed child stays a zombie until wait(): the same pid and start time, state Z, so it reads as gone
    import re

    out, _ = _cgroup_kill(tmp_path, CID, {})
    assert re.fullmatch(r"killed pid=\d+ started=\d+ shim=none fuse_aborted=none others=none init=gone", out.strip()), out


def test_the_direct_kill_reads_an_init_reaped_before_the_lookup_as_gone(tmp_path):
    # Docker can still return the pid of an init that already exited and was reaped: no /proc entry is gone, not unknown
    import subprocess

    child = subprocess.Popen(["true"])
    child.wait()
    out, _ = _cgroup_kill(tmp_path, CID, {}, pid=str(child.pid))
    assert out.strip().endswith("init=gone"), out


def test_an_init_that_dies_during_the_fuse_scan_is_never_signalled_by_its_pid_number(tmp_path):
    # the init dies and is reaped while the scan runs, so its pid may name another host process by the end of it: the
    # init was bound (pidfd, start time) before the scan, and no signal goes to the bare number
    scan = "kill -9 {pid}; i=0; while [ -e /proc/{pid} ] && [ $i -lt 50 ]; do sleep 0.1; i=$((i+1)); done; echo none"
    out, _ = _cgroup_kill(tmp_path, CID, {}, scan=scan, reap=True)
    pid = re.search(r"pid=(\d+)", out).group(1)
    assert re.fullmatch(rf"killed pid={pid} started=\d+ shim=none fuse_aborted=none others=none init=gone", out.strip()), out
    kills = (tmp_path / "kills").read_text() if (tmp_path / "kills").exists() else ""
    assert pid not in kills.split(), kills


def test_a_pid_whose_cgroup_does_not_name_the_container_is_never_signalled(tmp_path):
    # Docker's pid already names another process (the init exited and the pid was reused before the bind)
    out, _ = _cgroup_kill(tmp_path, CID, {}, init_cgroup="0::/system.slice/cron.service\n")
    assert re.fullmatch(r"killed pid=\d+ started= shim=none fuse_aborted=none others=none init=unknown", out.strip()), out
    assert not (tmp_path / "kills").exists() or not (tmp_path / "kills").read_text().strip()


def test_the_direct_kill_reads_the_container_by_its_id_after_one_name_lookup():
    # a new container given the same name during the teardown is never read or killed: only the id lookup names it
    script = DockerCommand.kill_container_processes("pod_x")
    assert script.count("pod_x") == 1 and "inspect -f '{{.Id}}' pod_x" in script, script


def test_the_direct_kill_kills_the_containers_whole_cgroup(tmp_path):
    out, kills = _cgroup_kill(tmp_path, CID, {
        f"system.slice/docker-{CID}.scope": True,
        f"system.slice/docker-{'cd' * 32}.scope": True,
    })
    assert kills == {f"system.slice/docker-{CID}.scope": "1\n", f"system.slice/docker-{'cd' * 32}.scope": ""}, out
    assert "others=killed " in out and out.strip().endswith("init=gone"), out


def test_the_direct_kill_kills_the_cgroupfs_drivers_cgroup(tmp_path):
    out, kills = _cgroup_kill(tmp_path, CID, {f"docker/{CID}": True})
    assert kills == {f"docker/{CID}": "1\n"} and "others=killed " in out, out


@pytest.mark.parametrize("name", [
    f"evil-{CID}.scope", f"docker-{CID}.scope.bak", f"x{CID}", f"{CID}x", f"docker-{CID}-x.scope", f"cri-{CID}.scope",
])
def test_the_direct_kill_spares_a_cgroup_whose_name_only_contains_the_id(tmp_path, name):
    # another workload's cgroup carrying the id inside its name is never the container's: its processes must live
    out, kills = _cgroup_kill(tmp_path, CID, {f"system.slice/{name}": True, f"system.slice/docker-{CID}.scope": True})
    assert kills == {f"system.slice/{name}": "", f"system.slice/docker-{CID}.scope": "1\n"}, out


_SAME_NAME_ELSEWHERE = [
    f"user.slice/user-1000.slice/docker-{CID}.scope", f"other.slice/{CID}", f"system.slice/other.service/{CID}",
    f"system.slice/docker-{'cd' * 32}.scope/{CID}",
]


@pytest.mark.parametrize("own", [True, False])
def test_the_direct_kill_spares_a_cgroup_with_the_containers_name_elsewhere_in_the_tree(tmp_path, own):
    # only docker's own place for the container is its cgroup; the same name anywhere else is another workload's
    dirs = {d: True for d in _SAME_NAME_ELSEWHERE}
    if own:
        dirs[f"system.slice/docker-{CID}.scope"] = True
    out, kills = _cgroup_kill(tmp_path, CID, dirs)
    assert all(kills[d] == "" for d in _SAME_NAME_ELSEWHERE), kills
    assert (f"others={'killed' if own else 'none'} " in out), out
    if own:
        assert kills[f"system.slice/docker-{CID}.scope"] == "1\n", kills


@pytest.mark.parametrize("pid", ["0", "''"])
def test_the_cgroup_kill_runs_when_docker_reports_no_init_pid(tmp_path, pid):
    # init already gone (pid 0) does not mean the container's other processes are: its cgroup is still killed
    out, kills = _cgroup_kill(tmp_path, CID, {f"system.slice/docker-{CID}.scope": True}, pid=pid)
    assert kills == {f"system.slice/docker-{CID}.scope": "1\n"}, out
    assert out.strip() == "killed pid=none fuse_aborted=none others=killed", out
    assert DockerCommand.init_state(out) is None


@pytest.mark.parametrize("cgroup, freeze, thawed", [
    # cgroup v1: the freezer tree's own cgroup for the container
    (f"freezer/docker/{CID}", "freezer.state", "THAWED\n"),
    (f"freezer/system.slice/docker-{CID}.scope", "freezer.state", "THAWED\n"),
    # cgroup v2 on a kernel before 5.14: no cgroup.kill
    (f"docker/{CID}", "cgroup.freeze", "0\n"),
])
def test_a_cgroup_without_cgroup_kill_signals_no_listed_pid_and_thaws(tmp_path, cgroup, freeze, thawed):
    # a pid listed in the cgroup may name another's process by the time a signal lands (the pod can thaw its cgroup or
    # move a task out), so none is signalled: the init's death kills the pod's pid namespace, the thaw lets those kills
    # land, and a listed process still running reads failed
    import subprocess

    member, child = subprocess.Popen(["sleep", "60"]), subprocess.Popen(["sleep", "60"])
    try:
        frozen = "FROZEN\n" if thawed == "THAWED\n" else "1\n"
        files = {
            f"{cgroup}/cgroup.procs": f"{member.pid}\n", f"{cgroup}/{freeze}": frozen,
            f"{cgroup}/sub/cgroup.procs": f"{child.pid}\n", f"{cgroup}/sub/{freeze}": frozen,   # the renter froze it
        }
        out, _ = _cgroup_kill(tmp_path, CID, {}, files=files)
        assert "others=failed " in out and DockerCommand.processes_left(out), out
        assert member.poll() is None and child.poll() is None
        assert (tmp_path / cgroup / freeze).read_text() == thawed
        assert (tmp_path / cgroup / "sub" / freeze).read_text() == thawed
    finally:
        for p in (member, child):
            p.kill()
            p.wait()


@pytest.mark.parametrize("cgroup", [f"freezer/docker/{CID}", f"docker/{CID}"])
def test_a_cgroup_without_cgroup_kill_whose_members_died_with_the_init_reads_killed(tmp_path, cgroup):
    import subprocess

    member = subprocess.Popen(["true"])
    member.wait()   # gone with the pod's pid namespace
    out, _ = _cgroup_kill(tmp_path, CID, {}, files={f"{cgroup}/cgroup.procs": f"{member.pid}\n"})
    assert "others=killed " in out, out


def test_a_process_that_outlives_the_kill_reads_as_failed(tmp_path):
    # pid 1 ignores the SIGKILL (the kernel never delivers it to an init): it stands in for a task stuck in
    # uninterruptible I/O, which no kill ends. `killed` would let the caller confirm a removal while it still runs
    out, kills = _cgroup_kill(
        tmp_path, CID, {f"docker/{CID}": True}, files={f"docker/{CID}/sub/cgroup.procs": "1\n"}
    )
    assert kills == {f"docker/{CID}": "1\n"}
    assert "others=failed " in out and DockerCommand.processes_left(out), out


def test_no_cgroup_left_reads_as_none(tmp_path):
    out, _ = _cgroup_kill(tmp_path, CID, {"system.slice": False})
    assert "others=none " in out, out


_ROOT_MOUNT = "22 1 259:1 / / rw,relatime shared:1 - ext4 /dev/root rw\n"


def _fuse(dev, at):
    return f"36 25 {dev} / {at} rw,nosuid,nodev - fuse.sshfs h:/ rw,user_id=0,group_id=0\n"


def _fuse_abort(tmp_path, tasks, threads, conns=(50, 51, 314572805), unreadable=()):
    """Run _FUSE_ABORT_SCRIPT for CID against a fake host: tasks maps "pid/tid" to (namespace name, cgroup text,
    mountinfo text or None for a table that does not read); threads are the container cgroup's thread ids.
    Returns (stdout, {connection id: abort file text})."""
    import subprocess

    from core.docker_utils import _FUSE_ABORT_SCRIPT

    (tmp_path / "ns").mkdir()
    for key, (ns, cgroup, mounts) in tasks.items():
        pid, tid = key.split("/")
        task = tmp_path / "proc" / pid / "task" / tid
        (task / "ns").mkdir(parents=True)
        (tmp_path / "ns" / ns).touch()
        (task / "ns" / "mnt").symlink_to(tmp_path / "ns" / ns)   # one inode per namespace, as nsfs gives
        (task / "cgroup").write_text(cgroup)
        if mounts is not None:
            (task / "mountinfo").write_text(mounts)
    for key in unreadable:   # a task whose namespace cannot be stat'ed, though it has not exited (a symlink loop)
        pid, tid = key.split("/")
        task = tmp_path / "proc" / pid / "task" / tid
        (task / "ns").mkdir(parents=True)
        (task / "ns" / "mnt").symlink_to(task / "ns" / "mnt")
    scope = tmp_path / "cg" / "system.slice" / f"docker-{CID}.scope"
    scope.mkdir(parents=True)
    (scope / "cgroup.threads").write_text("".join(f"{t}\n" for t in threads))
    for c in conns:
        (tmp_path / "conn" / str(c)).mkdir(parents=True)
        (tmp_path / "conn" / str(c) / "abort").write_text("")
    script = (_FUSE_ABORT_SCRIPT.replace("/sys/fs/cgroup", str(tmp_path / "cg"))
              .replace("/sys/fs/fuse/connections", str(tmp_path / "conn")).replace("/proc/", f"{tmp_path}/proc/"))
    ran = subprocess.run(["sh", "-c", script, "sh", CID], capture_output=True, text=True, timeout=20)
    return ran.stdout.strip(), {c: (tmp_path / "conn" / str(c) / "abort").read_text() for c in conns}


_POD_CGROUP = f"0::/system.slice/docker-{CID}.scope\n"
_POD_MOUNTS = _ROOT_MOUNT + _fuse("0:50", "/mnt/own") + _fuse("0:51", "/mnt/hosts") + _fuse("300:5", "/mnt/big")


def test_the_fuse_abort_aborts_only_the_pods_own_connections(tmp_path):
    # 0:51 is also in the host's table: never aborted; 300:5 is major 300 (300<<20|5), printed whole
    out, aborts = _fuse_abort(tmp_path, {
        "1/1": ("host", "0::/init.scope\n", _ROOT_MOUNT + _fuse("0:51", "/srv/shared")),
        "100/100": ("pod", _POD_CGROUP, _POD_MOUNTS),
        "100/101": ("pod", _POD_CGROUP, _POD_MOUNTS),
    }, threads=[100, 101])
    assert sorted(out.split(",")) == ["314572805", "50"], out
    assert aborts == {50: "1\n", 51: "", 314572805: "1\n"}


def test_the_fuse_abort_leaves_a_namespace_another_task_has_joined(tmp_path):
    # a host process that entered the pod's namespace (nsenter) shares every connection in it
    out, aborts = _fuse_abort(tmp_path, {
        "1/1": ("host", "0::/init.scope\n", _ROOT_MOUNT),
        "7/7": ("pod", "0::/system.slice/ssh.service\n", _POD_MOUNTS),
        "100/100": ("pod", _POD_CGROUP, _POD_MOUNTS),
    }, threads=[100])
    assert out == "none" and set(aborts.values()) == {""}, out


@pytest.mark.parametrize(("host_mounts", "unreadable"), [
    (None, ()),                 # another namespace's table does not read
    (_ROOT_MOUNT, ["7/7"]),     # a task that could not be stat'ed may be the one member of another's sharing namespace
])
def test_the_fuse_abort_aborts_nothing_unless_every_other_namespace_is_read(tmp_path, host_mounts, unreadable):
    out, aborts = _fuse_abort(tmp_path, {
        "1/1": ("host", "0::/init.scope\n", host_mounts),
        "100/100": ("pod", _POD_CGROUP, _POD_MOUNTS),
    }, threads=[100], unreadable=unreadable)
    assert out == "none" and set(aborts.values()) == {""}, out


def test_the_fuse_abort_ignores_a_task_whose_cgroup_no_longer_names_the_container(tmp_path):
    # the thread id was read from the pod's cgroup, but the task now behind it is another's
    out, aborts = _fuse_abort(tmp_path, {
        "1/1": ("host", "0::/init.scope\n", _ROOT_MOUNT),
        "100/100": ("other", "0::/system.slice/cron.service\n", _POD_MOUNTS),
    }, threads=[100])
    assert out == "none" and set(aborts.values()) == {""}, out


def test_the_fuse_abort_aborts_nothing_when_any_task_of_a_pod_only_namespace_is_no_longer_the_pods(tmp_path):
    # thread 102 was read from the pod's cgroup, but the task now behind it is another's: its namespace is shared
    out, aborts = _fuse_abort(tmp_path, {
        "1/1": ("host", "0::/init.scope\n", _ROOT_MOUNT),
        "100/100": ("pod", _POD_CGROUP, _POD_MOUNTS),
        "100/102": ("pod", "0::/system.slice/cron.service\n", _POD_MOUNTS),
    }, threads=[100, 102])
    assert out == "none" and set(aborts.values()) == {""}, out


def test_the_fuse_abort_runs_before_any_kill_whatever_docker_says_of_the_init():
    from core.docker_utils import _FUSE_ABORT_SCRIPT
    from core.docker_utils import _INIT_BIND_SCAN_KILL_CODE as code

    script = DockerCommand.kill_container_processes("pod_x")
    abort = script.index(shlex.quote(_FUSE_ABORT_SCRIPT))
    assert abort < script.index("cgroup.kill") and abort < script.index("if [ -n \"$live\" ]")
    assert "kill -9 $pid" not in script   # the init and shim only through the pidfds bound before the scan
    assert code.index("os.pidfd_open") < code.index("subprocess.run(scan") < code.index("signal.SIGKILL")


@pytest.mark.parametrize("cid", ["", "ab", CID[:-1], CID.upper(), "x" * 64, f"{CID[:-1]}*"])
def test_the_direct_kill_touches_nothing_without_a_full_container_id(tmp_path, cid):
    out, kills = _cgroup_kill(tmp_path, cid, {f"docker/{CID}": True, "docker": False})
    assert kills == {f"docker/{CID}": ""}, out
    assert out.strip() == "killed pid=none fuse_aborted=skipped others=skipped", out
    assert DockerCommand.processes_left(out)   # nothing verified was killed: never counted as removed


@pytest.mark.asyncio
async def test_an_edit_without_a_container_on_the_host_behaves_like_a_create(svc, monkeypatch):
    payload = _edit_payload()
    ssh = _ssh_recording(container_present=False)
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    assert _docker(ssh.commands, "rename") == [] and _docker(ssh.commands, "stop") == []
    assert svc.clean_existing_containers.await_args.kwargs["active_container_names"] == ["pod_someone_else"]


@pytest.mark.asyncio
async def test_a_fresh_create_never_parks_anything(svc, monkeypatch):
    payload = _payload(active_container_names=["pod_someone_else"])
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    assert _docker(ssh.commands, "rename") == [] and _docker(ssh.commands, "stop") == []
    assert svc.clean_existing_containers.await_args.kwargs["active_container_names"] == ["pod_someone_else"]


def _hung_reset(outcome, calls: list | None = None):
    """Stands in for reset_hung_pod_gpus the way it uses `resetting`: a hung find holds the caller's mark
    and hands it the result before letting go; an exception escapes like an SSH error would."""

    async def fake(runner, pod_gpu_uuids, *, resetting):
        if calls is not None:
            calls.append(pod_gpu_uuids)
        if isinstance(outcome, Exception):
            raise outcome
        async with resetting() as held:
            held.append(outcome)
        return outcome

    return fake


@pytest.mark.parametrize(
    ("outcome", "warnings"),
    [
        (HungGpuResult(["GPU-test"], ContainerWarningCode.HungGpuReset), [ContainerWarningCode.HungGpuReset]),
        (RuntimeError("ssh dropped"), []),  # best-effort: the reboot goes on
    ],
)
@pytest.mark.asyncio
async def test_a_reboot_resets_a_hung_gpu_while_the_old_container_is_parked(svc, monkeypatch, outcome, warnings):
    payload = _edit_payload()
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    calls: list = []
    monkeypatch.setattr("services.docker_service.reset_hung_pod_gpus", _hung_reset(outcome, calls))
    svc.redis_service.mark_gpu_reset_recent = AsyncMock()

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated) and result.warnings == warnings
    assert calls == [["GPU-test"]]
    # a reset GPU drops out for a moment: the checks after the reboot must not blame the provider
    if warnings:
        svc.redis_service.mark_gpu_reset_recent.assert_awaited_once_with(
            payload.miner_hotkey, payload.executor_id, payload.pod_id, ["GPU-test"], RECENT_RENTER_GPU_RESET_SECONDS
        )
    else:
        svc.redis_service.mark_gpu_reset_recent.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_hung_gpu_reset_holds_the_gpu_reset_pending_mark(svc, monkeypatch):
    payload = _edit_payload()
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    svc.redis_service.mark_gpu_reset_recent = AsyncMock()
    held = []

    async def fake_reset(runner, pod_gpu_uuids, *, resetting):
        async with resetting():
            # the rented checks skip the node while the GPUs reset
            held.append(svc.redis_service.add_pending_pod.await_args)
            svc.redis_service.remove_pending_pod.assert_not_awaited()
        return HungGpuResult(pod_gpu_uuids, ContainerWarningCode.HungGpuNotResetMig)

    monkeypatch.setattr("services.docker_service.reset_hung_pod_gpus", fake_reset)
    svc.redis_service.remove_pending_pod.reset_mock()

    assert isinstance(await _run(svc, payload), ContainerCreated)
    assert held[0].kwargs == {"kind": GPU_RESET_PENDING_KIND, "gpu_uuids": ["GPU-test"]}
    # only the gpu_reset mark is dropped: the create's own pending mark for the pod stays until its own removal
    assert call(payload.miner_hotkey, payload.executor_id, payload.pod_id, kind=GPU_RESET_PENDING_KIND) in (
        svc.redis_service.remove_pending_pod.await_args_list
    )


@pytest.mark.asyncio
async def test_the_recent_reset_mark_is_written_before_the_pending_mark_goes(svc, monkeypatch):
    # a check between the two would otherwise see neither mark and blame the provider for the reset
    payload = _edit_payload()
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    order = Mock()
    for name in ("mark_gpu_reset_recent", "remove_pending_pod"):
        setattr(svc.redis_service, name, AsyncMock())
        order.attach_mock(getattr(svc.redis_service, name), name)
    monkeypatch.setattr(
        "services.docker_service.reset_hung_pod_gpus",
        _hung_reset(HungGpuResult(["GPU-test"], ContainerWarningCode.HungGpuReset)),
    )

    assert isinstance(await _run(svc, payload), ContainerCreated)
    names = [name for name, _, kwargs in order.mock_calls if name == "mark_gpu_reset_recent" or kwargs.get("kind")]
    assert names == ["mark_gpu_reset_recent", "remove_pending_pod"]


@pytest.mark.parametrize(
    "warning", [ContainerWarningCode.HungGpuReset, ContainerWarningCode.HungGpuNotResetMig]
)
@pytest.mark.asyncio
async def test_a_failed_recent_reset_mark_does_not_fail_the_reboot(svc, monkeypatch, warning):
    payload = _edit_payload()
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.setattr("services.docker_service.reset_hung_pod_gpus", _hung_reset(HungGpuResult(["GPU-test"], warning)))
    svc.redis_service.mark_gpu_reset_recent = AsyncMock(side_effect=RuntimeError("redis down"))

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated) and result.warnings == [warning]
    # only a GPU that was actually reset gets the mark
    assert svc.redis_service.mark_gpu_reset_recent.await_count == (warning == ContainerWarningCode.HungGpuReset)


@pytest.mark.parametrize("edit", [True, False])
@pytest.mark.asyncio
async def test_nothing_parked_means_no_hung_gpu_check(svc, monkeypatch, edit):
    # an edit with no container on the host, or a fresh create
    payload = _edit_payload() if edit else _payload(active_container_names=["pod_someone_else"])
    ssh = _ssh_recording(container_present=not edit)
    _patch_happy(svc, monkeypatch, ssh)
    reset = AsyncMock()
    monkeypatch.setattr("services.docker_service.reset_hung_pod_gpus", reset)

    assert isinstance(await _run(svc, payload), ContainerCreated)
    reset.assert_not_awaited()


@pytest.mark.asyncio
async def test_retry_ssh_command_raises_the_last_attempts_error_not_retryerror():
    ssh = AsyncMock()
    ssh.run = AsyncMock(return_value=_ssh_result(exit_status=1, stderr="cannot remove container: did not receive an exit event"))

    with pytest.raises(Exception) as info:
        await retry_ssh_command(ssh, "/usr/bin/docker rm -fv pod_x", "clean_existing_containers", max_attempts=2, wait_seconds=0)

    assert type(info.value) is Exception
    assert "did not receive an exit event" in str(info.value) and "RetryError" not in str(info.value)
    assert ssh.run.await_count == 2


@pytest.mark.asyncio
async def test_a_parked_container_left_by_a_crashed_edit_is_the_pod_and_is_never_removed(svc, monkeypatch):
    """The original name is gone, `__prev` is there: an earlier edit died between park and restore.
    The parked container is the customer's only copy — it gets its name back and is parked again."""
    payload = _edit_payload()
    ssh = _ssh_recording(container_present=False)
    ssh.parked_present = True
    _patch_happy(svc, monkeypatch, ssh)
    name, prev, parked = _pod_name(payload), _pod_name(payload) + EDIT_PARKED_SUFFIX, _kept(payload)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    assert _docker(ssh.commands, "rename") == [
        f"/usr/bin/docker rename {prev} {name}",   # recovered
        f"/usr/bin/docker rename {name} {parked}",   # parked again for this edit
    ]
    assert not any(c.startswith(f"/usr/bin/docker rm -fv {prev} 2>/dev/null") for c in ssh.commands)
    assert _docker(ssh.commands, "rm -fv")[-1] == f"/usr/bin/docker rm -fv id-{prev}"  # only after the replacement is up


@pytest.mark.asyncio
async def test_a_leftover_parked_container_next_to_the_pod_is_removed_before_parking(svc, monkeypatch):
    payload = _edit_payload()
    ssh = _ssh_recording()
    ssh.parked_present = True
    _patch_happy(svc, monkeypatch, ssh)
    name, prev, parked = _pod_name(payload), _pod_name(payload) + EDIT_PARKED_SUFFIX, _kept(payload)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    assert ssh.commands.index(f"/usr/bin/docker rm -fv {prev} 2>/dev/null || true") < ssh.commands.index(f"/usr/bin/docker rename {name} {parked}")


def test_the_cycle_cleanup_protects_the_parked_twin_of_every_rented_pod():
    from services.container_cleanup import listed_container_names
    from types import SimpleNamespace

    from protocol.vc_protocol.compute_requests import RentedPod

    pods = [RentedPod(pod_id=pod_id, container_name=f"pod_{pod_id}") for pod_id in ("aaaa", "bbbb")]
    rented = SimpleNamespace(
        executors={"exec-1": SimpleNamespace(pods=pods)},
        all_filler_containers_by_executor={},
        filler_containers_by_executor={},
        retained_container_names=[],
    )

    # both parked twins: an edit's __prev and a recovery's __stopped (a stop whose mark could not be written)
    assert listed_container_names(rented) == {
        f"pod_{pod_id}{suffix}" for pod_id in ("aaaa", "bbbb") for suffix in ("", EDIT_PARKED_SUFFIX, "__stopped")
    }


@pytest.mark.asyncio
async def test_a_sibling_create_sweep_keeps_the_parked_twin_of_an_active_pod(svc):
    """clean_existing_containers with the backend's active names: pod_x__prev survives while pod_x is active,
    an unrelated __prev leftover does not."""
    listing = "pod_active\npod_active__prev\npod_active__stopped\npod_gone__prev\npod_gone\n"
    ssh = AsyncMock()
    ssh.run = AsyncMock(side_effect=lambda cmd, *a, **k: _ssh_result(stdout=listing) if "docker ps -a" in cmd else _ssh_result())

    await svc.clean_existing_containers(ssh, {}, pod_name="pod_new", clear_volume=False, active_container_names=["pod_active"])

    rm = next(c for c in [call.args[0] for call in ssh.run.await_args_list] if c.startswith("/usr/bin/docker rm -fv"))
    assert "pod_active__prev" not in rm and "pod_active__stopped" not in rm and "pod_active" not in rm.replace("pod_active__prev", "")
    assert "pod_gone__prev" in rm and "pod_gone" in rm


@pytest.mark.asyncio
async def test_an_undo_whose_ssh_session_died_keeps_the_creates_own_error(svc, monkeypatch):
    """The session that failed the edit is the one the undo runs on: a `run` that raises there must not
    replace the create's failure_step/detail with the undo's exception."""
    payload = _edit_payload()
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.setattr(svc, "_run_rental_docker_create_with_port_retry", AsyncMock(side_effect=RuntimeError("gocryptfs: EPERM")))
    monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock())
    inner = ssh.run.side_effect

    def _dies_after_park(cmd, *args, **kwargs):
        if "docker rm -fv" in cmd and cmd.endswith("2>/dev/null || true") and "__prev" not in cmd:
            raise ConnectionResetError("Connection lost")  # the undo's first command on a dead session
        return inner(cmd, *args, **kwargs)

    ssh.run = AsyncMock(side_effect=_dies_after_park)
    # the cleanup's retry_ssh_command retries the dead session 5 times 10 s apart: 40 s of CI per run for nothing
    monkeypatch.setattr(
        "services.docker_service.retry_ssh_command", lambda *a, **k: retry_ssh_command(*a, **{**k, "wait_seconds": 0})
    )

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "docker_run" and "gocryptfs: EPERM" in result.detail
    assert "Connection lost" not in result.detail


@pytest.mark.asyncio
@pytest.mark.parametrize("edit_error", [None, RuntimeError("create failed")], ids=["edit-done", "edit-failed"])
async def test_the_parked_name_is_recorded_while_parked_and_kept_briefly_after_the_edit_ends(edit_error):
    from services.docker_service import _EditSwap
    from services.redis_service import (
        EDIT_PARKED_CONTAINER_AFTER_EDIT_SECONDS,
        EDIT_PARKED_CONTAINER_PREFIX,
        EDIT_PARKED_CONTAINER_TTL_SECONDS,
    )

    redis = AsyncMock()
    swap = _EditSwap(_ssh_recording(), "pod_abc", {}, redis=redis, executor_id="ex-1")

    parked = await swap.park()
    key = f"{EDIT_PARKED_CONTAINER_PREFIX}ex-1:{parked}"
    redis.set.assert_awaited_once_with(key, "1", ex=EDIT_PARKED_CONTAINER_TTL_SECONDS)
    redis.expire.assert_not_awaited()

    await swap.__aexit__(type(edit_error) if edit_error else None, edit_error, None)
    # a GPU check that read the parked container's processes before the end still finds the record
    redis.delete.assert_not_awaited()
    redis.expire.assert_awaited_once_with(key, EDIT_PARKED_CONTAINER_AFTER_EDIT_SECONDS)
    assert EDIT_PARKED_CONTAINER_AFTER_EDIT_SECONDS < EDIT_PARKED_CONTAINER_TTL_SECONDS <= 3600


@pytest.mark.asyncio
async def test_a_recovered_kept_container_is_recorded_again_before_its_stop():
    # its earlier edit's record may have expired: unrecorded, a GPU check during this edit judges it the provider's
    from services.docker_service import _EditSwap
    from services.redis_service import EDIT_PARKED_CONTAINER_PREFIX, EDIT_PARKED_CONTAINER_TTL_SECONDS

    redis = AsyncMock()
    ssh = _ssh_recording(container_present=False)
    old = "kept_unmounted_abc_1700000000"
    ssh.kept = [old]
    swap = _EditSwap(ssh, "pod_abc", {}, redis=redis, executor_id="ex-1")

    parked = await swap.park()

    assert parked == old
    redis.set.assert_awaited_once_with(f"{EDIT_PARKED_CONTAINER_PREFIX}ex-1:{old}", "1", ex=EDIT_PARKED_CONTAINER_TTL_SECONDS)
    assert _docker(ssh.commands, "rename") == []


@pytest.mark.asyncio
async def test_an_edit_whose_parked_record_cannot_be_written_leaves_the_pod_as_it_was():
    from services.docker_service import _EditSwap

    redis = AsyncMock()
    redis.set = AsyncMock(side_effect=ConnectionError("redis down"))
    ssh = _ssh_recording()
    swap = _EditSwap(ssh, "pod_abc", {}, redis=redis, executor_id="ex-1")

    with pytest.raises(Exception, match="could not be recorded"):
        await swap.park()

    assert _docker(ssh.commands, "rename") == []
    assert _docker(ssh.commands, "stop") == []
    assert swap.parked_name is None


def _mounted_pod(volume_files, **host):
    """A host whose pod runs with its plaintext path mounted; ``volume_files`` answers the pre-stop volume check."""
    ssh = _ssh_recording(**host)
    ssh.volume_files = volume_files
    answer = ssh.run.side_effect

    def _side(cmd, *args, **kwargs):
        if "/proc/$p/mountinfo" in cmd and "docker diff" not in cmd:
            ssh.commands.append(cmd)
            return _ssh_result(stdout="mounted\n")
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side
    return ssh


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer", "named", "recovered"),
    [
        ("missing: gocryptfs.conf\n", "gocryptfs.conf", None),
        ("missing: gocryptfs.diriv\n", "gocryptfs.diriv", None),
        # a crashed edit left only its kept copy, running again with the volume mounted: its stop drops that mount too
        ("missing: gocryptfs.conf\n", "gocryptfs.conf", "kept_unmounted_abc_1700000000"),
    ],
    ids=["conf_missing", "diriv_missing", "recovered_kept_copy"],
)
async def test_an_edit_or_reboot_never_stops_a_mounted_pod_whose_encrypted_volume_could_not_be_mounted_again(
    answer, named, recovered
):
    # an edit and a reboot both re-create the pod through this park. gocryptfs reads these files only at mount: the
    # running pod works without them, and the stop would leave neither the replacement nor the undo able to mount it
    from services.docker_service import EncryptedVolumeNotRemountable, _EditSwap

    ssh = _mounted_pod(_ssh_result(stdout=answer), container_present=recovered is None)
    ssh.kept = [recovered] if recovered else []
    swap = _EditSwap(ssh, "pod_abc", {})
    swap.plaintext_path = "/root"

    with pytest.raises(EncryptedVolumeNotRemountable) as refused:
        await swap.park()

    assert named in refused.value.renter_sentence
    assert "your running pod was left untouched" in refused.value.renter_sentence
    assert any("gocryptfs.diriv" in c and (recovered or "pod_abc") in c for c in ssh.commands)
    assert _docker(ssh.commands, "rename") == []
    assert _docker(ssh.commands, "stop") == []
    assert swap.parked_name is None


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["missing:\n", "plain\n"], ids=["both_present", "not_encrypted"])
async def test_a_mounted_pod_whose_volume_can_be_mounted_again_is_parked(answer):
    from services.docker_service import _EditSwap

    ssh = _mounted_pod(_ssh_result(stdout=answer))
    swap = _EditSwap(ssh, "pod_abc", {})
    swap.plaintext_path = "/root"

    assert await swap.park()
    assert _docker(ssh.commands, "stop")


@pytest.mark.asyncio
async def test_a_volume_check_that_cannot_be_read_leaves_the_pod_as_it_was():
    from services.docker_service import EncryptedVolumeNotRemountable, _EditSwap

    ssh = _mounted_pod(_ssh_result(exit_status=124))
    swap = _EditSwap(ssh, "pod_abc", {})
    swap.plaintext_path = "/root"

    with pytest.raises(EncryptedVolumeNotRemountable) as refused:
        await swap.park()

    assert "gocryptfs.conf and gocryptfs.diriv could not be checked" in refused.value.renter_sentence
    assert "your running pod was left untouched" in refused.value.renter_sentence
    assert _docker(ssh.commands, "stop") == []


@pytest.mark.asyncio
async def test_the_refused_edit_tells_the_renter_which_file_is_missing(svc, monkeypatch):
    payload = _edit_payload()
    ssh = _mounted_pod(_ssh_result(stdout="missing: gocryptfs.conf\n"))
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "park_current_container"
    assert result.msg.startswith("This pod's encrypted volume is missing gocryptfs.conf")
    assert _docker(ssh.commands, "stop") == []


_BOTH = {"gocryptfs.conf": "file", "gocryptfs.diriv": "file"}


@pytest.mark.parametrize(
    ("cipher_dir", "pid", "expected"),
    [
        # a sysbox pod with a volume at /var/lib/docker, as on a real host: every `docker cp` from it fails
        (_BOTH, "4242", (0, "missing:")),
        ({"gocryptfs.diriv": "file"}, "4242", (0, "missing: gocryptfs.conf")),
        ({"gocryptfs.conf": "file"}, "4242", (0, "missing: gocryptfs.diriv")),
        # gocryptfs cannot read a directory as its file
        ({**_BOTH, "gocryptfs.conf": "dir"}, "4242", (0, "missing: gocryptfs.conf")),
        # a link would resolve against the host's root, not the pod's: no answer, the park refuses as unchecked
        ({**_BOTH, "gocryptfs.conf": "dangling"}, "4242", (4, "")),
        ({**_BOTH, "gocryptfs.diriv": "dir_link"}, "4242", (4, "")),
        # a stopped pod has no root to read
        (_BOTH, "0", (4, "")),
        # present but its read fails: gocryptfs could not read it at mount either, so the park refuses as unchecked
        ({**_BOTH, "gocryptfs.conf": "unreadable"}, "4242", (4, "")),
        ({**_BOTH, "gocryptfs.diriv": "unreadable"}, "4242", (4, "")),
    ],
    ids=[
        "both_present",
        "conf_missing",
        "diriv_missing",
        "conf_is_directory",
        "dangling_conf_link",
        "diriv_is_link_to_directory",
        "stopped",
        "conf_unreadable",
        "diriv_unreadable",
    ],
)
def test_the_volume_check_reads_the_files_from_the_host_without_starting_anything_in_the_pod(
    tmp_path, cipher_dir, pid, expected
):
    # run against a docker stand-in that answers like dockerd 29 for a sysbox pod with a /var/lib/docker volume, over a
    # real ciphertext dir at the pod's /proc/<pid>/root; `docker exec` fails the way it does on a paused pod
    import os
    import subprocess

    from services.docker_service import _encrypted_volume_files_check

    if "unreadable" in cipher_dir.values() and os.geteuid() == 0:
        pytest.skip("root reads a mode-000 file, so no read error can be made here")
    root = tmp_path / "proc" / pid / "root" / "lium-cipher"
    root.mkdir(parents=True)
    for name, kind in cipher_dir.items():
        if kind == "file":
            (root / name).write_bytes(b"x")
        elif kind == "unreadable":
            (root / name).write_bytes(b"x")
            (root / name).chmod(0)
        elif kind == "dir":
            (root / name).mkdir()
        elif kind == "dir_link":
            (tmp_path / "elsewhere").mkdir()
            (root / name).symlink_to(tmp_path / "elsewhere")
        else:
            (root / name).symlink_to(root / "nowhere")
    fake = tmp_path / "docker"
    fake.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        f'  inspect) case "$3" in *Pid*) echo {pid} ;; *) echo /lium-cipher ;; esac ;;\n'
        '  cp) echo "Error response from daemon: mkdirat var/lib/docker: file exists" >&2; exit 1 ;;\n'
        '  exec) echo "cannot exec in a paused container" >&2; exit 1 ;;\n'
        "esac\n"
    )
    fake.chmod(0o755)
    cmd = _encrypted_volume_files_check("pod_abc").replace("/usr/bin/docker", str(fake))

    done = subprocess.run(
        ["sh", "-c", cmd.replace("/proc/$p/root", f"{tmp_path}/proc/$p/root")],
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert (done.returncode, done.stdout.strip()) == expected


def test_the_volume_check_reads_both_files_only_on_a_pod_with_the_cipher_mount():
    from services.docker_service import _encrypted_volume_files_check

    cmd = _encrypted_volume_files_check("pod_abc")

    assert "grep -qxF /lium-cipher || { echo plain; exit 0; }" in cmd
    assert "docker exec" not in cmd
    assert "docker cp" not in cmd
    assert "d=/proc/$p/root/lium-cipher" in cmd
    assert "gocryptfs.conf gocryptfs.diriv" in cmd


@pytest.mark.asyncio
async def test_the_undo_removes_the_replacement_by_its_id_so_a_sibling_retry_under_the_pod_name_survives():
    from services.docker_service import _EditSwap

    ssh = _ssh_recording()
    swap = _EditSwap(ssh, "pod_abc", {})
    swap.parked_name = "pod_abc" + EDIT_PARKED_SUFFIX
    swap.replacement_id = "a" * 64

    await swap.restore()

    assert _docker(ssh.commands, "rm -fv") == [f"/usr/bin/docker rm -fv {'a' * 64}"]
    assert "/usr/bin/docker rm -fv pod_abc 2>/dev/null || true" not in ssh.commands


@pytest.mark.asyncio
async def test_park_waits_for_a_killed_container_that_exits_late(svc, monkeypatch):
    # prod 22 Oct: the killed DinD pod exits tens of seconds later, not within the first re-read
    monkeypatch.setattr("services.docker_service._PARK_KILL_SETTLE_SECONDS", 0)
    payload = _edit_payload()
    ssh = _ssh_recording(stop_exit=1, kill_stops=False)
    reads = []
    inner = ssh.run

    async def exits_on_the_fourth_read(cmd, *args, **kwargs):
        if "docker inspect -f '{{.State.Running}}'" in cmd:
            reads.append(cmd)
            return _ssh_result(stdout="false\n" if len(reads) >= 4 else "true\n")
        return await inner(cmd, *args, **kwargs)

    ssh.run = exits_on_the_fourth_read
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    assert len(reads) == 4


@pytest.mark.parametrize(
    ("last_read", "park_renames_back"),
    [(_ssh_result(stdout="true\n"), True), (_ssh_result(exit_status=1, stderr="timeout"), False)],
    ids=["still_running", "inconclusive"],
)
@pytest.mark.asyncio
async def test_park_renames_back_only_when_a_last_read_says_it_still_runs(svc, monkeypatch, last_read, park_renames_back):
    # a kill that lands after the wait must not leave the pod stopped under its own name with no
    # replacement: only the wait's last read answering "true" renames back (no read of its own, DAH-7025 review);
    # an earlier "true" does not count, so an unanswered last read keeps it parked and the undo restores it
    monkeypatch.setattr("services.docker_service._PARK_KILL_SETTLE_SECONDS", 0)
    monkeypatch.setattr("services.docker_service._PARK_KILL_WAIT_SECONDS", 2)
    payload = _edit_payload()
    ssh = _ssh_recording(stop_exit=1)
    reads, after_last_read_at = [], []
    inner = ssh.run

    async def running_until_the_last_read(cmd, *args, **kwargs):
        if "docker inspect -f '{{.State.Running}}'" in cmd:
            reads.append(cmd)
            ssh.commands.append(cmd)
            if len(reads) == 2:
                after_last_read_at.append(len(ssh.commands))
                return last_read
            return _ssh_result(stdout="true\n")
        return await inner(cmd, *args, **kwargs)

    ssh.run = running_until_the_last_read
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock())
    name, parked = _pod_name(payload), _kept(payload)

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "park_current_container"
    assert len(reads) == 2
    after_last_read = ssh.commands[after_last_read_at[0] :]
    # The diagnostic read must follow the entire undo. It cannot drive another rename or start.
    assert after_last_read[-1] == (
        "/usr/bin/docker inspect --type container -f '{{.Id}} {{.Name}} {{.State.Status}} {{.State.Pid}}' " + f"id-{name}"
    )
    after_last_read = after_last_read[:-1]
    if park_renames_back:
        assert after_last_read == [f"/usr/bin/docker rename {parked} {name}"]
        svc._bring_up_existing_container.assert_not_awaited()
    else:
        assert after_last_read == [
            f"/usr/bin/docker inspect -f '{{{{json .HostConfig.DeviceRequests}}}}' id-{name}",  # the undo's GPU read
            f"/usr/bin/docker rm -fv {name} 2>/dev/null || true",
            f"/usr/bin/docker rename {parked} {name}",
        ]
        svc._bring_up_existing_container.assert_awaited_once()
    svc._run_rental_docker_create_with_port_retry.assert_not_awaited()


_STALE_MOUNT_START_ERROR = (
    "Docker SDK start failed: 500 Server Error: error while mounting volume '': VolumeDriver.Mount: 01M5: "
    "cannot create mount point dir '/mnt/volume_x': mkdir /mnt/volume_x: file exists"
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "start_error, repaired, starts, raises",
    [
        (_STALE_MOUNT_START_ERROR, "volume_x", 2, False),  # the 22 Oct undo: repair, start again, pod up
        (_STALE_MOUNT_START_ERROR, None, 1, True),  # nothing safe to repair: the start's own error stands
        ("Docker SDK start failed: 500 no such device", None, 1, True),  # another error is never repaired
    ],
)
async def test_the_undo_repairs_a_stale_vloopback_mountpoint_left_by_park_and_starts_again(svc, start_error, repaired, starts, raises):
    docker_client = Mock()
    docker_client.start = AsyncMock(side_effect=[RuntimeError(start_error), None])
    # the parked container reads as stopped, with its id; the put-back-down of a failed start is tested elsewhere
    docker_client.inspect_container_state = AsyncMock(return_value=Mock(running=False, restarting=False))
    docker_client.container_identity = AsyncMock(return_value="cid@2026-11-16T14:03:00Z")
    svc._stop_after_failed_start = AsyncMock()
    svc._repair_stale_mountpoint_of_container_volume = AsyncMock(return_value=repaired)
    svc._restore_mount_and_sshd_after_start = AsyncMock()
    ssh = Mock()

    async def bring_up():
        await svc._bring_up_existing_container(
            executor_info=Mock(uuid="exec-1"),
            private_key="private-key",
            docker_client=docker_client,
            ssh_client=ssh,
            container_name="pod_abc",
            local_volume_path="/root",
            pod_id="abc",
            default_extra={},
        )

    if raises:
        with pytest.raises(Exception, match="start failed"):
            await bring_up()
        svc._restore_mount_and_sshd_after_start.assert_not_awaited()
    else:
        await bring_up()
        svc._restore_mount_and_sshd_after_start.assert_awaited_once()
    assert docker_client.start.await_count == starts
    if "file exists" in start_error:
        svc._repair_stale_mountpoint_of_container_volume.assert_awaited_once_with(ssh, "cid", {})
    else:
        svc._repair_stale_mountpoint_of_container_volume.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_undo_leaves_a_pod_whose_ssh_bootstrap_failed_running(svc):
    # review on lium-io#2352: a failed bootstrap copy does not prove the original unreachable (its workload or its own
    # sshd may serve), so the undo logs it and leaves the pod up; billing follows Docker's state, not this step
    docker_client = Mock()
    docker_client.start = AsyncMock()
    docker_client.inspect_container_state = AsyncMock(return_value=Mock(running=False, restarting=False))
    docker_client.container_identity = AsyncMock(return_value="cid@2026-11-16T14:03:00Z")
    svc._stop_after_failed_start = AsyncMock()
    svc._restore_mount_and_sshd_after_start = AsyncMock(return_value=False)

    await svc._bring_up_existing_container(
        executor_info=Mock(uuid="exec-1"),
        private_key="private-key",
        docker_client=docker_client,
        ssh_client=Mock(),
        container_name="pod_abc",
        local_volume_path="/root",
        pod_id="abc",
        default_extra={},
    )
    docker_client.start.assert_awaited_once()
    svc._stop_after_failed_start.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_docker_stop_that_never_returns_fails_the_edit_in_bounded_time_and_keeps_the_pod(svc, monkeypatch):
    # a reboot hung in park: `docker stop` over SSH never returned and nothing bounded it
    monkeypatch.setattr("services.docker_service._PARK_KILL_SETTLE_SECONDS", 0)
    monkeypatch.setattr("services.docker_service._PARK_KILL_WAIT_SECONDS", 1)
    # bounds every park command, `docker ps` and the renames too: 0.05 s failed them on a loaded CI runner
    monkeypatch.setattr("services.docker_service._PARK_COMMAND_TIMEOUT_SECONDS", 1)
    monkeypatch.setattr("services.docker_service._HOST_TIMEOUT_VALIDATOR_MARGIN_SECONDS", 0)
    payload = _edit_payload()
    ssh = _ssh_recording()
    inner = ssh.run

    async def stop_and_kill_hang(cmd, *args, **kwargs):
        if cmd.startswith(("/usr/bin/docker stop", "/usr/bin/docker kill")):
            ssh.commands.append(cmd)
            await asyncio.Event().wait()
        return await inner(cmd, *args, **kwargs)

    ssh.run = stop_and_kill_hang
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock())
    name, parked = _pod_name(payload), _kept(payload)

    result = await asyncio.wait_for(_run(svc, payload), 10)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "park_current_container"
    # the parked container gets its name back and nothing of the renter's is removed
    assert ssh.commands[-1] == f"/usr/bin/docker rename {parked} {name}"
    assert not any(parked in c for c in _docker(ssh.commands, "rm"))
    svc._run_rental_docker_create_with_port_retry.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_stop_and_kill_the_host_times_out_rename_the_pod_back(svc, monkeypatch):
    # the host's `timeout` ends a wedged stop and kill (exit 124): the pod still runs, so it gets its name back
    monkeypatch.setattr("services.docker_service._PARK_KILL_SETTLE_SECONDS", 0)
    monkeypatch.setattr("services.docker_service._PARK_KILL_WAIT_SECONDS", 1)
    payload = _edit_payload()
    ssh = _ssh_recording()
    inner = ssh.run

    async def host_times_out(cmd, *args, **kwargs):
        if cmd.startswith(("/usr/bin/docker stop", "/usr/bin/docker kill")):
            ssh.commands.append(cmd)
            return _ssh_result(exit_status=124)
        return await inner(cmd, *args, **kwargs)

    ssh.run = host_times_out
    _patch_happy(svc, monkeypatch, ssh)
    name, parked = _pod_name(payload), _kept(payload)

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "park_current_container"
    assert "exit 124" in f"{result.msg} {result.detail}"
    assert _docker(ssh.commands, "kill") == [f"/usr/bin/docker kill {parked}"]
    assert _docker(ssh.commands, "rename")[-1] == f"/usr/bin/docker rename {parked} {name}"
    assert not any(parked in c for c in _docker(ssh.commands, "rm"))


@pytest.mark.asyncio
async def test_a_restore_whose_bring_up_hangs_ends_in_bounded_time_and_keeps_the_pod(svc, monkeypatch):
    # the undo's start/remount/sshd can wedge on the same node: it gives up, the container keeps its name and volume
    monkeypatch.setattr("services.docker_service._RESTORE_BRING_UP_TIMEOUT_SECONDS", 0.05)
    payload = _edit_payload()
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)

    async def hangs(**kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock(side_effect=hangs))
    monkeypatch.setattr(svc, "_run_rental_docker_create_with_port_retry", AsyncMock(side_effect=RuntimeError("docker run failed")))
    name, parked = _pod_name(payload), _kept(payload)

    result = await asyncio.wait_for(_run(svc, payload), 10)

    assert isinstance(result, FailedContainerRequest)
    svc._bring_up_existing_container.assert_awaited_once()
    assert ssh.commands[-1] == f"/usr/bin/docker rename {parked} {name}"
    assert not any(parked in c or "volume rm" in c for c in ssh.commands if "rm " in c)


@pytest.mark.asyncio
async def test_a_docker_ps_the_host_times_out_fails_the_edit_and_keeps_the_pod(svc, monkeypatch):
    # review 5766107783: exit 124 with empty stdout must not read as "no container" (the sweep would remove the pod)
    payload = _edit_payload()
    ssh = _ssh_recording()
    inner = ssh.run

    async def ps_times_out(cmd, *args, **kwargs):
        if "docker ps -a" in cmd and "--filter name=" in cmd:
            ssh.commands.append(cmd)
            return _ssh_result(exit_status=124)
        return await inner(cmd, *args, **kwargs)

    ssh.run = ps_times_out
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "park_current_container"
    assert "docker ps exited 124" in f"{result.msg} {result.detail}"
    assert _docker(ssh.commands, "rename") == []
    svc._run_rental_docker_create_with_port_retry.assert_not_awaited()
    svc.clean_existing_containers.assert_not_awaited()


def _report_unmounted(ssh, unmounted: bool = True):
    answer = ssh.run.side_effect

    def _side(cmd, *args, **kwargs):
        if "/usr/bin/docker diff" in cmd:
            ssh.commands.append(cmd)
            return _ssh_result(stdout="" if unmounted else "drop\n")
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side


@pytest.mark.asyncio
@pytest.mark.parametrize("unmounted", [True, False])
async def test_edit_keeps_a_parked_container_that_ran_without_its_encrypted_volume(svc, monkeypatch, unmounted):
    # dockerd restarted the pod by itself, without the gocryptfs mount: the renter's writes to the volume
    # path are in the old container's layer only, so a successful edit keeps it out of every sweep
    payload = _edit_payload()
    ssh = _ssh_recording()
    _report_unmounted(ssh, unmounted)
    _patch_happy(svc, monkeypatch, ssh)
    name = _pod_name(payload)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    renames = _docker(ssh.commands, "rename")
    assert len(renames) == 1
    if unmounted:
        # parked straight under the kept name, before the stop: no later rename can fail and leave it as __prev
        assert renames[0].split()[:3] == ["/usr/bin/docker", "rename", name]
        assert renames[0].split()[3].startswith(f"kept_unmounted_{payload.pod_id}_")
        assert ssh.commands.index(renames[0]) < ssh.commands.index(_docker(ssh.commands, "stop")[0])
        assert _docker(ssh.commands, "rm -fv id-") == []
    else:
        assert _docker(ssh.commands, "rm -fv")[-1] == f"/usr/bin/docker rm -fv id-{name}"


@pytest.mark.asyncio
async def test_a_write_between_the_layer_read_and_the_stop_keeps_the_parked_container(svc, monkeypatch):
    # park read the layer while the container ran; renter files landed before (or during) the stop:
    # the read on the stopped container, before the replacement exists, keeps it; it was parked under the kept name
    payload = _edit_payload()
    ssh = _ssh_recording()
    answer = ssh.run.side_effect
    name = _pod_name(payload)

    def _side(cmd, *args, **kwargs):
        if "/usr/bin/docker diff" in cmd and f"id-{name}" in cmd:
            ssh.commands.append(cmd)
            return _ssh_result(stdout="")
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    assert _docker(ssh.commands, "rm -fv id-") == []
    # no late rename: it was parked under the kept name before the stop
    assert _docker(ssh.commands, "rename") == [f"/usr/bin/docker rename {name} {_kept(payload)}"]
    stopped_read = ssh.commands.index(next(c for c in ssh.commands if "/usr/bin/docker diff" in c and f"id-{name}" in c))
    assert stopped_read < ssh.commands.index('/usr/bin/docker volume ls --format "{{.Name}}"')  # before the replacement


@pytest.mark.asyncio
async def test_the_stopped_layer_read_reuses_the_upper_dir_the_running_read_found(svc, monkeypatch):
    # the containerd store names the upper dir only in a running container's mounts
    payload = _edit_payload()
    ssh = _ssh_recording()
    answer = ssh.run.side_effect
    name = _pod_name(payload)

    def _side(cmd, *args, **kwargs):
        if cmd == _layer_data_check(name, "/root"):
            ssh.commands.append(cmd)
            return _ssh_result(stdout="upper /var/lib/docker/x/fs\ndrop\n")
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    assert _layer_data_check(f"id-{name}", "/root", "/var/lib/docker/x/fs") in ssh.commands
    assert _docker(ssh.commands, "rm -fv id-") == [f"/usr/bin/docker rm -fv id-{name}"]


@pytest.mark.asyncio
async def test_a_write_during_the_stop_with_a_kept_container_on_the_host_is_copied_onto_it(svc, monkeypatch):
    # DAH-6226: a write seen only on the stopped layer goes onto the pod's one kept copy; the pod reboots
    payload = _edit_payload()
    ssh = _ssh_recording()
    old = f"kept_unmounted_{payload.pod_id}_1700000000"
    ssh.kept = [old]
    answer = ssh.run.side_effect
    name = _pod_name(payload)

    def _side(cmd, *args, **kwargs):
        if "/usr/bin/docker diff" in cmd and f"id-{name}" in cmd:
            ssh.commands.append(cmd)
            return _ssh_result(stdout="")
        if "/usr/bin/docker diff" in cmd and "1700000000" in cmd:
            ssh.commands.append(cmd)
            return _ssh_result(stdout="")  # the earlier kept one holds renter files
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    assert len(_docker(ssh.commands, "cp")) == 1 and f"id-{old}:" in _docker(ssh.commands, "cp")[0]
    assert _docker(ssh.commands, "rm -fv id-") == [f"/usr/bin/docker rm -fv id-{name}"]


@pytest.mark.asyncio
async def test_a_leftover_parked_container_with_renter_files_is_never_removed(svc, monkeypatch):
    payload = _edit_payload()
    ssh = _ssh_recording()
    ssh.parked_present = True
    _report_unmounted(ssh)
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert _docker(ssh.commands, "rm -fv") == [] and _docker(ssh.commands, "rename") == []
    svc._run_rental_docker_create_with_port_retry.assert_not_awaited()


def _kept_not_running(ssh, status):
    answer = ssh.run.side_effect

    def _side(cmd, *args, **kwargs):
        if "docker inspect -f '{{.State.Status}}' kept_unmounted_" in cmd:
            ssh.commands.append(cmd)
            return _ssh_result(stdout=f"{status}\n")
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side


def _kept_rename_fails(ssh):
    answer = ssh.run.side_effect

    def _side(cmd, *args, **kwargs):
        if "docker rename kept_unmounted_" in cmd:
            ssh.commands.append(cmd)
            return _ssh_result(exit_status=1, stderr="name is already in use")
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side


def _kept_stop_wedged(ssh):
    """DinD's lost exit event: `docker stop` and `docker kill` fail; only the direct process kill stops it."""
    answer = ssh.run.side_effect
    killed_directly = []

    def _side(cmd, *args, **kwargs):
        wedged = "did not receive an exit event"
        if cmd.startswith("/usr/bin/docker stop -t 10 kept_unmounted_") or cmd.startswith("/usr/bin/docker kill kept_unmounted_"):
            ssh.commands.append(cmd)
            return _ssh_result(exit_status=1, stderr=f"cannot stop container: tried to kill container, but {wedged}")
        if "{{.State.Pid}}" in cmd and "kept_unmounted_" in cmd and "docker diff" not in cmd:
            killed_directly.append(cmd)
            ssh.commands.append(cmd)
            return _ssh_result()
        if "docker inspect -f '{{.State.Running}}' kept_unmounted_" in cmd:
            ssh.commands.append(cmd)
            return _ssh_result(stdout="false\n" if killed_directly else "true\n")
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side
    return killed_directly


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "start_error, status, renamed_back, stop_wedged",
    [
        (None, "running", True, False),  # up with sshd, no remount, then the pod name
        ("Docker SDK start failed: 500 no such device", "running", False, False),  # start failed: stays kept
        (None, "exited", False, False),  # start returned but the entrypoint already exited: stays kept
        (None, "restarting", False, False),  # restart backoff (.State.Running still true): stays kept
        (None, "running", False, False),  # running, but the rename to the pod name failed: stopped, stays kept
        (None, "running", False, True),  # ... and its stop is wedged: killed via the park path's fallback
    ],
)
async def test_a_failed_edit_brings_a_kept_container_back_unmounted(
    svc, monkeypatch, start_error, status, renamed_back, stop_wedged
):
    # the remount would hide its layer files from the renter
    monkeypatch.setattr("services.docker_service._PARK_KILL_SETTLE_SECONDS", 0)
    monkeypatch.setattr("services.docker_service._PARK_KILL_WAIT_SECONDS", 1)
    payload = _edit_payload()
    ssh = _ssh_recording()
    _report_unmounted(ssh)
    if status != "running":
        _kept_not_running(ssh, status)
    elif not renamed_back and not start_error:
        _kept_rename_fails(ssh)
    killed_directly = _kept_stop_wedged(ssh) if stop_wedged else None
    _patch_happy(svc, monkeypatch, ssh)
    docker_client = svc.rental_docker_client_factory.client
    docker_client.start = AsyncMock(side_effect=RuntimeError(start_error) if start_error else None)
    monkeypatch.setattr(svc, "_encrypted_local_volume_name", AsyncMock(return_value="volume_x"))
    monkeypatch.setattr(svc, "setup_encrypted_local_volume", AsyncMock())
    monkeypatch.setattr(svc, "_run_rental_docker_create_with_port_retry", AsyncMock(side_effect=RuntimeError("port clash")))
    name = _pod_name(payload)

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    kept = _docker(ssh.commands, "rename")[0].split()[3]
    # the real bring-up of the kept container, by the id read before it: start, sshd, never the remount
    assert docker_client.start.await_args.kwargs["container_name"] == "cid"
    # F-39: started by its kept name, but on the pod's own bridge, never one named after the kept name
    from services.rental_docker_sdk import rental_network_for

    assert docker_client.start.await_args.kwargs["network"] == rental_network_for(name)
    svc._encrypted_local_volume_name.assert_not_awaited()
    svc.setup_encrypted_local_volume.assert_not_awaited()
    sshd = svc.install_open_ssh_server_and_start_ssh_service_with_rental_docker
    if start_error:
        sshd.assert_not_awaited()
    else:
        assert sshd.await_args.kwargs["container_name"] == "cid"
    if renamed_back:
        assert ssh.commands[-2:] == [f"/usr/bin/docker inspect -f '{{{{.State.Status}}}}' {kept}", f"/usr/bin/docker rename {kept} {name}"]
        return
    # not running (or not renamed): it is stopped under its kept name, and the next (successful) edit keeps it
    assert _docker(ssh.commands, "rename")[1:] == ([f"/usr/bin/docker rename {kept} {name}"] if status == "running" and not start_error else [])
    if stop_wedged:
        # the park's stop and this one: a lost exit event goes straight to the direct kill, each time
        assert killed_directly == [DockerCommand.kill_container_processes(kept)] * 2
        assert ssh.commands[-1] == f"/usr/bin/docker inspect -f '{{{{.State.Running}}}}' {kept}"
    else:
        assert ssh.commands[-1] == f"/usr/bin/docker stop -t 10 {kept}"
    retry = _ssh_recording(container_present=False)
    retry.kept = [kept]
    _report_unmounted(retry)
    _patch_happy(svc, monkeypatch, retry)

    assert isinstance(await _run(svc, payload), ContainerCreated)
    assert _docker(retry.commands, "rename") == []
    assert _docker(retry.commands, "rm -fv") == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "name_now", "edits"),
    [
        (124, "kept", True),  # the host timed the reply out after Docker renamed it: parked, the edit goes on
        ("lost", "kept", True),  # the reply never came back at all
        (124, "pod", False),  # never renamed: the pod is left as it was
        (124, None, False),  # unreadable: renamed back to the pod name by ID, still running
    ],
)
async def test_a_rename_whose_reply_is_lost_goes_by_the_name_docker_now_has(svc, monkeypatch, reply, name_now, edits):
    payload = _edit_payload()
    ssh = _ssh_recording()
    answer = ssh.run.side_effect
    name, kept = _pod_name(payload), _kept(payload)

    def _side(cmd, *args, **kwargs):
        if cmd == f"/usr/bin/docker rename {name} {kept}":
            ssh.commands.append(cmd)
            if reply == "lost":
                raise TimeoutError
            return _ssh_result(exit_status=reply)
        if cmd == f"/usr/bin/docker inspect -f '{{{{.Name}}}}' id-{name}":
            ssh.commands.append(cmd)
            return _ssh_result(exit_status=1) if name_now is None else _ssh_result(stdout=f"/{kept if name_now == 'kept' else name}\n")
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    if edits:
        assert isinstance(result, ContainerCreated)
        assert _docker(ssh.commands, "stop") == [f"/usr/bin/docker stop -t 10 {kept}"]
        assert _docker(ssh.commands, "rm -fv id-") == [f"/usr/bin/docker rm -fv id-{name}"]  # clean: removed by ID
        return
    assert isinstance(result, FailedContainerRequest)
    assert _docker(ssh.commands, "stop") == [] and _docker(ssh.commands, "rm -fv") == []
    back = [f"/usr/bin/docker rename id-{name} {name}"] if name_now is None else []
    assert _docker(ssh.commands, "rename") == [f"/usr/bin/docker rename {name} {kept}", *back]
    svc._run_rental_docker_create_with_port_retry.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_lost_rename_that_cannot_be_undone_over_ssh_stops_the_pod_by_id(svc, monkeypatch):
    # Docker applied the rename, then the SSH session died: the pod may run under the kept name, out of every
    # delete's reach; the create's own Docker SDK connection stops it by ID, its layer kept
    payload = _edit_payload()
    ssh = _ssh_recording()
    answer = ssh.run.side_effect
    name, kept = _pod_name(payload), _kept(payload)

    def _side(cmd, *args, **kwargs):
        if cmd == f"/usr/bin/docker rename {name} {kept}" or cmd.startswith("/usr/bin/docker inspect -f '{{.Name}}'") or cmd == f"/usr/bin/docker rename id-{name} {name}":
            ssh.commands.append(cmd)
            raise ConnectionError("SSH connection closed")
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side
    _patch_happy(svc, monkeypatch, ssh)
    sdk = svc.rental_docker_client_factory.client
    sdk.stop = AsyncMock()

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert any(c.kwargs["container_name"] == f"id-{name}" for c in sdk.stop.await_args_list)
    assert _docker(ssh.commands, "rm -fv") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mounted", [True, False, None], ids=["mounted", "unmounted", "unreadable"])
@pytest.mark.parametrize("layer_files", [True, False], ids=["layer_files", "clean_layer"])
async def test_a_failed_edit_restores_the_mount_the_pod_had(svc, monkeypatch, mounted, layer_files):
    # keeping older layer files must not take a mounted pod off its encrypted workspace; only a pod that ran
    # unmounted with its files in the layer comes back unmounted
    payload = _edit_payload()
    ssh = _ssh_recording()
    _report_unmounted(ssh, layer_files)
    answer = ssh.run.side_effect

    def _side(cmd, *args, **kwargs):
        if "/proc/$p/mountinfo" in cmd and "docker diff" not in cmd:
            ssh.commands.append(cmd)
            if mounted is None:  # the host timed the read out
                return _ssh_result(exit_status=124)
            return _ssh_result(stdout="mounted\n" if mounted else "unmounted\n")
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side
    _patch_happy(svc, monkeypatch, ssh)
    svc.rental_docker_client_factory.client.start = AsyncMock()
    monkeypatch.setattr(svc, "_encrypted_local_volume_name", AsyncMock(return_value="volume_x"))
    monkeypatch.setattr(svc, "setup_encrypted_local_volume", AsyncMock())
    monkeypatch.setattr(svc, "_run_rental_docker_create_with_port_retry", AsyncMock(side_effect=RuntimeError("port clash")))

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    if mounted is None:
        # an undo could not know whether to remount: the running pod is never parked
        assert _docker(ssh.commands, "rename") == []
        assert _docker(ssh.commands, "stop") == []
        svc.setup_encrypted_local_volume.assert_not_awaited()
        return
    assert svc.setup_encrypted_local_volume.await_count == (mounted or not layer_files)
    assert _docker(ssh.commands, "rename")[-1].endswith(f" {_pod_name(payload)}")  # the pod again, under its name


@pytest.mark.asyncio
async def test_a_second_unmounted_edit_copies_its_files_onto_the_kept_copy_and_reboots_the_pod(svc, monkeypatch):
    # DAH-6226: a one-kept refusal left pod 1625a2bb REBOOT_FAILED while it ran and billed. One rolling copy instead:
    # the new layer's renter files go onto the earlier kept copy, the parked one is removed, the count stays one
    payload = _edit_payload()
    ssh = _ssh_recording()
    old = f"kept_unmounted_{payload.pod_id}_1700000000"
    ssh.kept = [old]
    _report_unmounted(ssh)
    _patch_happy(svc, monkeypatch, ssh)
    name = _pod_name(payload)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    [copy] = _docker(ssh.commands, "cp")
    # newest over older: the parked layer's files are extracted onto the earlier kept copy, not the other way
    assert f"| /usr/bin/docker cp - id-{old}:/root" in copy
    assert "pipefail" in copy
    assert _docker(ssh.commands, "rm -fv id-") == [f"/usr/bin/docker rm -fv id-{name}"]  # the copied parked one only


@pytest.mark.asyncio
async def test_the_kept_copy_takes_only_the_parked_layers_own_files_never_its_image_files(svc, monkeypatch):
    # an archive of the stopped container's merged path carries image files, which would overwrite older renter
    # files of the same name on the kept copy: only the layer's own files, outside the start windows, are copied
    payload = _edit_payload()
    ssh = _ssh_recording()
    old = f"kept_unmounted_{payload.pod_id}_1700000000"
    ssh.kept = [old]
    _report_unmounted(ssh)
    _patch_happy(svc, monkeypatch, ssh)

    await _run(svc, payload)

    [copy] = _docker(ssh.commands, "cp")
    assert f"{_kept(payload)}:" not in copy  # never `docker cp <parked>:<path>`, the merged rootfs
    assert ".Data.UpperDir" in copy and "find . -mindepth 1" in copy and "$w -print0" in copy
    assert "tar --null -T - -cf - | /usr/bin/docker cp - " in copy


@pytest.mark.asyncio
async def test_a_failed_copy_onto_the_kept_copy_fails_the_edit_and_keeps_both(svc, monkeypatch):
    payload = _edit_payload()
    ssh = _ssh_recording()
    ssh.kept = [f"kept_unmounted_{payload.pod_id}_1700000000"]
    _report_unmounted(ssh)
    answer = ssh.run.side_effect

    def _side(cmd, *args, **kwargs):
        if "/usr/bin/docker cp" in cmd:
            ssh.commands.append(cmd)
            return _ssh_result(exit_status=1, stderr="no space left on device")
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "park_current_container"
    svc._run_rental_docker_create_with_port_retry.assert_not_awaited()
    assert _docker(ssh.commands, "rm -fv id-") == []


@pytest.mark.asyncio
async def test_an_unreadable_parked_layer_stays_as_another_kept_copy_and_the_reboot_goes_on(svc, monkeypatch, caplog):
    # the host rebooted with a changed card set: the pod's container was already stopped, so on the containerd store
    # its layer is never readable and its files cannot go onto the earlier kept copy
    payload = _edit_payload(gpu_uuids=["GPU-new-1", "GPU-new-2"])
    ssh = _ssh_recording()
    old = f"kept_unmounted_{payload.pod_id}_1700000000"
    ssh.kept = [old]
    _report_unmounted(ssh)
    _answer_parked_gpus(ssh, _gpu_request(["GPU-old-1", "GPU-old-2"]), 2, ["GPU-new-1", "GPU-new-2"])
    answer = ssh.run.side_effect

    def _side(cmd, *args, **kwargs):
        if "/usr/bin/docker cp" in cmd:
            ssh.commands.append(cmd)
            return _ssh_result(exit_status=86, stderr="the parked layer could not be read")
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side
    _patch_happy(svc, monkeypatch, ssh)
    gpu_config = AsyncMock(return_value=build_gpu_docker_config(["GPU-new-1", "GPU-new-2"]))
    monkeypatch.setattr("services.docker_service.build_gpu_docker_config_for_executor", gpu_config)
    name = _pod_name(payload)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    assert gpu_config.await_args.args[1] == ["GPU-new-1", "GPU-new-2"]
    assert _docker(ssh.commands, "rename") == [f"/usr/bin/docker rename {name} {_kept(payload)}"]
    assert [c for c in _docker(ssh.commands, "rm -fv") if f"id-{name}" in c or f"id-{old}" in c] == []
    [record] = [r for r in caplog.records if "Parked layer unreadable" in str(r.msg)]
    assert record.msg.extra["kept_copies"] == 2


@pytest.mark.asyncio
async def test_a_kept_container_left_by_a_crashed_edit_is_the_pod_and_stays_kept(svc, monkeypatch):
    payload = _edit_payload()
    ssh = _ssh_recording(container_present=False)
    old = f"kept_unmounted_{payload.pod_id}_1700000000"
    ssh.kept = [old]
    _report_unmounted(ssh)  # its layer holds the renter's files
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    # reused under its kept name, never renamed: no rename can fail and leave it unprotected for the next edit
    assert _docker(ssh.commands, "rename") == []
    assert _docker(ssh.commands, "stop") == [f"/usr/bin/docker stop -t 10 {old}"]
    assert _docker(ssh.commands, "rm -fv id-") == []


@pytest.mark.asyncio
async def test_a_recovered_kept_container_is_never_merged_into_an_older_kept_copy(svc, monkeypatch):
    # the recovered copy was judged with the validator start windows counted, the merge leaves them out:
    # merged and removed, the files written in those windows would be lost
    payload = _edit_payload()
    ssh = _ssh_recording(container_present=False)
    older = f"kept_unmounted_{payload.pod_id}_1700000000"
    newest = f"kept_unmounted_{payload.pod_id}_1700000060"
    ssh.kept = [older, newest]
    _report_unmounted(ssh)  # both layers hold renter files
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    assert _docker(ssh.commands, "stop") == [f"/usr/bin/docker stop -t 10 {newest}"]  # recovered, then left as it is
    assert _docker(ssh.commands, "cp") == []
    assert _docker(ssh.commands, "rm -fv id-") == []


@pytest.mark.asyncio
async def test_the_kept_copy_exits_with_its_own_code_when_no_upper_dir_is_readable(tmp_path):
    # a stopped container on the containerd store: no GraphDriver upper dir, no mounts, none passed in
    import subprocess

    from services.docker_service import _PARKED_LAYER_UNREADABLE_EXIT, _EditSwap

    ssh = _ssh_recording()
    swap = _EditSwap(ssh, "pod_x", {})
    swap.plaintext_path = "/root"
    await swap._copy_into_kept("kept_unmounted_x_2", "kept_unmounted_x_1", None)
    [copy] = [c for c in ssh.commands if "/usr/bin/docker cp" in c]
    # stopped: PID 0, Docker 29 names no upper dir, and the host mounts no rootfs under its id
    proc = tmp_path / "proc"
    (proc / "1").mkdir(parents=True)
    (proc / "1" / "mountinfo").write_text("3 1 0:3 / /var/lib/docker/rootfs/overlayfs/othercid rw - overlay overlay rw,upperdir=/other/diff\n")
    docker = tmp_path / "docker"
    docker.write_text(
        "#!/bin/sh\n"
        f'[ "$1" = cp ] && {{ touch {tmp_path}/copied; exit 0; }}\n'
        'case "$3" in *UpperDir*) exit 0;; *State.Pid*) echo "0 cid"; exit 0;; esac\n'
        "exit 2\n"
    )
    docker.chmod(0o755)
    command = copy.replace("/usr/bin/docker", str(docker)).replace("/proc/", f"{proc}/")

    done = subprocess.run(["sh", "-c", command], capture_output=True, text=True)

    assert done.returncode == _PARKED_LAYER_UNREADABLE_EXIT
    assert "the parked layer could not be read" in done.stderr
    assert not (tmp_path / "copied").exists()


@pytest.mark.parametrize(
    ("mounts", "diff", "kept"),
    [
        # written while the volume was unmounted, since remounted: the layer still holds it, whatever is mounted now
        ("/lium-cipher\n", "C /\nA /workspace\nA /workspace/data.bin\n", True),
        ("/lium-cipher\n", "C /root\nC /root/.bashrc\n", False),  # nothing under the volume path
        ("/lium-cipher\n", "A /workspace\nC /etc\nA /workspace2/x\n", False),  # the path itself, a sibling
        ("/lium-cipher\n", "D /workspace/old\n", False),  # a deletion holds no renter data
        ("/lium-cipher\n", None, True),  # docker diff failed: kept
        ("/workspace\n", "A /workspace/data.bin\n", False),  # no encrypted volume: nothing hidden in the layer
        (None, "", True),  # docker inspect failed: kept
    ],
)
def test_the_layer_read_runs_in_a_real_shell(tmp_path, mounts, diff, kept):
    import subprocess

    docker = tmp_path / "docker"
    docker.write_text(
        "#!/bin/sh\n"
        f'[ "$1" = inspect ] && {{ {"exit 1" if mounts is None else "cat " + str(tmp_path / "mounts")}; exit; }}\n'
        f'[ "$1" = diff ] && {{ {"exit 1" if diff is None else "cat " + str(tmp_path / "diff")}; exit; }}\n'
        "exit 2\n"
    )
    docker.chmod(0o755)
    (tmp_path / "mounts").write_text(mounts or "")
    (tmp_path / "diff").write_text(diff or "")
    command = _layer_data_check("pod_x", "/workspace").replace("/usr/bin/docker", str(docker))
    out = subprocess.run(["sh", "-c", command], capture_output=True, text=True).stdout
    assert (out.strip() != "drop") is kept


@pytest.mark.parametrize(
    ("store", "kept", "started_ago", "docker_started_ago"),
    [
        ("overlay2", False, ((0, -60),), 0),  # inside the create's recorded start-to-first-mount window: its entrypoint
        ("overlay2", True, None, None),  # no recorded validator start covers it (an older pod, Docker's own start)
        # created T-90, mounted T-60, Docker restarted it unseen at T-30, the renter wrote at T: never startup data
        ("overlay2", True, ((90, 60),), 30),
        ("overlay2", True, ((3600, 3590),), 0),  # long after the validator's last start: Docker's own restart
        # during an earlier validator start, not the latest: still its entrypoint
        ("overlay2", False, ((0, -60), (-600, -660)), -600),
        # after an earlier start's mount, Docker restarted it unseen before the latest start: the renter's
        ("overlay2", True, ((200, 190), (-100, -110)), -100),
        # Docker restarted it in the same second as the validator's start, after the mount: the renter's
        ("overlay2", True, ((0.5, 0.4),), 0.2),
        ("containerd", False, ((0, -60),), 0),  # no UpperDir in inspect: the running container's root mount names it
        ("containerd", True, None, None),
        # Docker restarted it inside the validator start's window: files since then are the renter's
        ("overlay2", True, ((120, -60),), 60),
        # a sysbox (DinD) pod on the containerd store: its root is a bind mount, the host's mount table names the overlay
        ("sysbox", False, ((0, -60),), 0),
        # the same on Docker 29: its default API omits GraphDriver, so the template naming it exits 1
        ("sysbox-docker29", False, ((0, -60),), 0),
        ("given", False, ((0, -60),), 0),  # stopped on the containerd store: the upper dir the running read used
        ("none", True, ((0, -60),), 0),  # no upper dir anywhere: docker diff decides, and lists the startup file
        ("kept", True, ((0, -60),), 0),  # a copy already kept: a window never releases it, only docker diff decides
    ],
)
def test_the_layer_read_skips_only_files_written_in_a_recorded_validator_start(
    tmp_path, monkeypatch, store, kept, started_ago, docker_started_ago
):
    # the SSH session is the executor's container: the host's files are only under /proc/1/root
    import subprocess
    import time

    # before the file below: the windows are in nanoseconds, like the records; the kernel stamps the file's mtime
    # from its coarse clock, which can lag time_ns() by a tick
    now = time.time_ns() - 10**8
    host_upper = "/var/lib/docker/x/diff"
    proc = tmp_path / "proc"
    upper = proc / "1" / "root" / host_upper.lstrip("/")
    (upper / "root" / ".jupyter").mkdir(parents=True)
    (upper / "root" / ".jupyter" / "lab.json").write_text("{}")
    (proc / "4242").mkdir()
    overlay = f"overlay overlay rw,lowerdir=/l1:/l2,upperdir={host_upper},workdir=/w\n"
    (proc / "4242" / "mountinfo").write_text(
        "1 0 0:1 / /proc rw - proc proc rw\n"
        + ("2 0 0:2 /rootfs / rw - ext4 /dev/root rw\n" if store.startswith("sysbox") else f"2 0 0:2 / / rw,relatime - {overlay}")
    )
    # only a running container's rootfs is mounted on the host
    (proc / "1" / "mountinfo").write_text(
        f"3 1 0:3 / /var/lib/docker/rootfs/overlayfs/othercid rw - overlay overlay rw,upperdir=/other/diff\n"
        + (f"4 1 0:4 / /var/lib/docker/rootfs/overlayfs/cid rw,relatime - {overlay}" if store.startswith("sysbox") else "")
    )
    pid = "4242" if store in ("overlay2", "containerd", "sysbox", "sysbox-docker29") else "0"
    upper_dir_reply = {"overlay2": f"echo {host_upper}", "sysbox-docker29": "exit 1"}.get(store, "echo '<no value>'")
    docker_started = (
        "0001-01-01T00:00:00Z"
        if docker_started_ago is None
        else (lambda ns: f"{time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(ns // 10**9))}.{ns % 10**9:09d}Z")(
            now - int(docker_started_ago * 10**9)
        )
    )
    docker = tmp_path / "docker"
    docker.write_text(
        "#!/bin/sh\n"
        f'case "$3" in *UpperDir*) {upper_dir_reply}; exit;; *State.Pid*) echo "{pid} cid"; exit;; '
        f'*StartedAt*) echo "cid {docker_started}"; exit;; esac\n'
        '[ "$1" = inspect ] && { echo /lium-cipher; exit; }\n'
        # docker diff lists the same file: only the upper-dir read can tell it is startup noise
        f'[ "$1" = diff ] && {{ touch {tmp_path}/diffed; printf "C /root\\nA /root/.jupyter\\nA /root/.jupyter/lab.json\\n"; exit; }}\n'
        "exit 2\n"
    )
    docker.chmod(0o755)
    starts = tmp_path / "starts"
    starts.mkdir()
    if started_ago is not None:
        (starts / "cid").write_text(
            "".join(f"{now - int(start * 10**9)} {now - int(end * 10**9)}\n" for start, end in started_ago)
        )
    monkeypatch.setattr("services.docker_service._VALIDATOR_STARTS_DIR", str(starts))
    command = _layer_data_check("pod_x", "/root", host_upper if store == "given" else None, store != "kept")
    command = command.replace("/usr/bin/docker", str(docker)).replace("/proc/", f"{proc}/")
    out = subprocess.run(["sh", "-c", command], capture_output=True, text=True).stdout.strip().splitlines()
    assert (out[-1:] != ["drop"]) is kept
    assert (f"upper {host_upper}" in out) is (store not in ("none", "kept"))
    # a readable upper dir decides alone: docker diff walks the whole layer and holds the container (a DinD pod's
    # reboot timed out on it every time, 19 Nov)
    assert (tmp_path / "diffed").exists() is (store in ("none", "kept"))


def test_a_readable_upper_dir_without_the_volume_path_drops_without_docker_diff(tmp_path, monkeypatch):
    import subprocess

    host_upper = "/var/lib/docker/x/diff"
    proc = tmp_path / "proc"
    (proc / "1" / "root" / host_upper.lstrip("/") / "etc").mkdir(parents=True)  # the layer changed nothing under /root
    docker = tmp_path / "docker"
    docker.write_text(
        "#!/bin/sh\n"
        f'case "$3" in *UpperDir*) echo "{host_upper}"; exit;; *State.Pid*) echo "4242 cid"; exit;; '
        '*StartedAt*) echo "cid 0001-01-01T00:00:00Z"; exit;; esac\n'
        '[ "$1" = inspect ] && { echo /lium-cipher; exit; }\n'
        f'[ "$1" = diff ] && {{ touch {tmp_path}/diffed; exit; }}\n'
        "exit 2\n"
    )
    docker.chmod(0o755)
    monkeypatch.setattr("services.docker_service._VALIDATOR_STARTS_DIR", str(tmp_path / "starts"))
    command = _layer_data_check("pod_x", "/root").replace("/usr/bin/docker", str(docker)).replace("/proc/", f"{proc}/")
    out = subprocess.run(["sh", "-c", command], capture_output=True, text=True).stdout.strip().splitlines()
    assert out[-1:] == ["drop"]
    assert not (tmp_path / "diffed").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state_before", "remount", "records"),
    [
        (SimpleNamespace(running=False, restarting=False), True, True),  # the validator's own start, then its mount
        (SimpleNamespace(running=True, restarting=False), True, False),  # Docker accepts a start of a running one
        (SimpleNamespace(running=False, restarting=True), True, False),  # Docker is starting it itself
        (RuntimeError("inspect failed"), True, False),  # unknown: no start at all, so no window
        (SimpleNamespace(running=False, restarting=False), False, False),  # no mount, no window
    ],
)
async def test_only_a_start_of_a_stopped_container_records_a_validator_start(svc, state_before, remount, records):
    # a window covers the entrypoint of one start the validator verifiably made, never a renter session
    svc._encrypted_local_volume_name = AsyncMock(return_value="lium-cipher")
    svc.setup_encrypted_local_volume = AsyncMock()
    svc.install_open_ssh_server_and_start_ssh_service_with_rental_docker = AsyncMock(return_value=True)
    docker_client = Mock(start=AsyncMock())
    docker_client.inspect_container_state = AsyncMock(
        **({"side_effect": state_before} if isinstance(state_before, Exception) else {"return_value": state_before})
    )
    docker_client.container_identity = AsyncMock(return_value="cid@2026-11-16T14:03:00Z")
    ssh = Mock(run=AsyncMock())

    bring_up = svc._bring_up_existing_container(
        executor_info=Mock(uuid="exec-1"), private_key="private-key", docker_client=docker_client, ssh_client=ssh,
        container_name="pod_x",
        local_volume_path="/root",
        pod_id="x", default_extra={}, remount=remount,
    )
    if isinstance(state_before, Exception):
        with pytest.raises(RuntimeError):
            await bring_up
        docker_client.start.assert_not_awaited()
    else:
        await bring_up

    recorded = [c for c in ssh.run.await_args_list if docker_service._VALIDATOR_STARTS_DIR in c.args[0]]
    assert len(recorded) == records
    assert docker_service._VALIDATOR_STARTS_DIR.startswith("/proc/1/root/")  # survives an executor recreate


@pytest.mark.asyncio
async def test_a_remount_of_a_running_container_records_no_validator_start(svc):
    # a mount restored on a running container (no start of the validator's) must not mark its session as startup
    svc._encrypted_local_volume_name = AsyncMock(return_value="lium-cipher")
    svc.setup_encrypted_local_volume = AsyncMock()
    svc.install_open_ssh_server_and_start_ssh_service_with_rental_docker = AsyncMock(return_value=True)
    ssh = Mock(run=AsyncMock())

    await svc._restore_mount_and_sshd_after_start(
        docker_client=Mock(), ssh_client=ssh, container_name="pod_x", local_volume_path="/root",
        pod_id="x", default_extra={},
    )

    svc.setup_encrypted_local_volume.assert_awaited_once()
    assert [c for c in ssh.run.await_args_list if docker_service._VALIDATOR_STARTS_DIR in c.args[0]] == []


@pytest.mark.asyncio
async def test_a_killed_bootstrap_logs_why_the_container_died(svc, caplog):
    # pod a5d55eaf (23 Nov): every remount's bootstrap exited 137 because the container kept restarting, and the
    # warning said only "did not complete cleanly": its State and restart count are what prove the cause. The
    # renter's workload is still running, so its output (which may carry its secrets) is never read into our log
    import json
    import logging

    svc._encrypted_local_volume_name = AsyncMock(return_value="lium-cipher")
    svc.setup_encrypted_local_volume = AsyncMock()
    svc.install_open_ssh_server_and_start_ssh_service_with_rental_docker = AsyncMock(return_value=False)
    state = {"Status": "running", "ExitCode": 1, "OOMKilled": False, "Error": "", "StartedAt": "s", "FinishedAt": "f"}

    async def run(command, *args, **kwargs):
        if "{{json .State}}" in command:
            return _ssh_result(stdout=json.dumps(state) + "\n7 unless-stopped\n")
        if "docker logs" in command:
            return _ssh_result(stdout="RENTER_API_TOKEN=renter-secret\n")
        return _ssh_result()

    ssh = Mock(run=AsyncMock(side_effect=run))
    with caplog.at_level(logging.WARNING, logger="services.docker_service"):
        await svc._restore_mount_and_sshd_after_start(
            docker_client=Mock(), ssh_client=ssh, container_name="pod_x", local_volume_path="/root",
            pod_id="x", default_extra={},
        )
        await asyncio.gather(*docker_service._BOOTSTRAP_DIAGNOSTICS)

    [record] = [r for r in caplog.records if "did not complete cleanly" in str(r.msg)]
    extra = record.msg.extra
    assert (extra["container_exit_code"], extra["container_restart_count"], extra["container_restart_policy"]) == (
        1, 7, "unless-stopped"
    )
    assert extra["container_logs_tail"] is None
    assert not [c for c in ssh.run.await_args_list if "docker logs" in c.args[0]]
    assert "renter-secret" not in caplog.text


@pytest.mark.asyncio
async def test_a_slow_bootstrap_diagnostic_read_does_not_hold_back_the_start(svc):
    # the remount already took when the bootstrap failed: a hung diagnostic read must not run the caller into its
    # deadline, which would treat the cut as a failed remount and stop the pod
    svc._encrypted_local_volume_name = AsyncMock(return_value="lium-cipher")
    svc.setup_encrypted_local_volume = AsyncMock()
    svc.install_open_ssh_server_and_start_ssh_service_with_rental_docker = AsyncMock(return_value=False)
    hung = asyncio.Event()

    async def run(command, *args, **kwargs):
        if "{{json .State}}" in command:
            await hung.wait()
        return _ssh_result()

    ssh = Mock(run=AsyncMock(side_effect=run))
    try:
        async with asyncio.timeout(1):
            await svc._restore_mount_and_sshd_after_start(
                docker_client=Mock(), ssh_client=ssh, container_name="pod_x", local_volume_path="/root",
                pod_id="x", default_extra={},
            )
    finally:
        hung.set()
        await asyncio.gather(*getattr(docker_service, "_BOOTSTRAP_DIAGNOSTICS", ()))


@pytest.mark.asyncio
async def test_each_validator_start_is_kept_next_to_the_earlier_ones(svc, tmp_path, monkeypatch):
    # a second start must not erase the first: the first start's entrypoint files are still in the layer
    import subprocess

    starts = tmp_path / "starts"
    monkeypatch.setattr("services.docker_service._VALIDATOR_STARTS_DIR", str(starts))
    svc._encrypted_local_volume_name = AsyncMock(return_value="lium-cipher")
    svc.setup_encrypted_local_volume = AsyncMock()
    svc.install_open_ssh_server_and_start_ssh_service_with_rental_docker = AsyncMock(return_value=True)
    ssh = Mock(run=AsyncMock())
    await svc._restore_mount_and_sshd_after_start(
        docker_client=Mock(), ssh_client=ssh, container_name="pod_x", local_volume_path="/root",
        pod_id="x", default_extra={}, remount=True, record_start=True,
    )
    record = next(c.args[0] for c in ssh.run.await_args_list if str(starts) in c.args[0])

    # the middle start's RestartCount says Docker restarted it during the remount: no window for it
    runs = ((0, "2026-11-06T10:00:00.1Z"), (1, "2026-11-06T10:15:00.1Z"), (0, "2026-11-06T10:30:00.1Z"))
    for restarts, started in runs:
        docker = tmp_path / "docker"
        docker.write_text(f'#!/bin/sh\necho "cid {restarts} {started}"\n')
        docker.chmod(0o755)
        subprocess.run(["sh", "-c", record.replace("/usr/bin/docker", str(docker))])

    lines = [line.split() for line in (starts / "cid").read_text().splitlines()]
    assert [line[0] for line in lines] == ["1793959200100000000", "1793961000100000000"]
    assert all(int(end) > int(start) for start, end in lines)


@pytest.mark.asyncio
async def test_a_remount_within_the_start_second_still_leaves_a_window(svc, tmp_path, monkeypatch):
    # a start at T.010 remounted by T.950: in whole seconds "T T" is an empty window, and padding the end a second
    # would cover a restart of Docker's own later in that second, so both times are nanoseconds
    import subprocess
    import time

    starts = tmp_path / "starts"
    monkeypatch.setattr("services.docker_service._VALIDATOR_STARTS_DIR", str(starts))
    svc._encrypted_local_volume_name = AsyncMock(return_value="lium-cipher")
    svc.setup_encrypted_local_volume = AsyncMock()
    svc.install_open_ssh_server_and_start_ssh_service_with_rental_docker = AsyncMock(return_value=True)
    ssh = Mock(run=AsyncMock())
    await svc._restore_mount_and_sshd_after_start(
        docker_client=Mock(), ssh_client=ssh, container_name="pod_x", local_volume_path="/root",
        pod_id="x", default_extra={}, remount=True, record_start=True,
    )
    record = next(c.args[0] for c in ssh.run.await_args_list if str(starts) in c.args[0])
    now = int(time.time())
    docker = tmp_path / "docker"
    docker.write_text(f'#!/bin/sh\necho "cid 0 {time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(now))}.010Z"\n')
    docker.chmod(0o755)
    await asyncio.sleep(0.02)  # past the .010 of the start, also when `now` has just begun

    subprocess.run(["sh", "-c", record.replace("/usr/bin/docker", str(docker))], check=True)

    start, end = (int(v) for v in (starts / "cid").read_text().split())
    assert start == now * 10**9 + 10_000_000
    assert start < end < (now + 60) * 10**9


@pytest.mark.asyncio
async def test_a_clean_kept_leftover_next_to_the_pod_is_removed_before_parking(svc, monkeypatch):
    # every edit parks under the kept name: a clean one next to the pod is an earlier edit's copy whose removal failed
    payload = _edit_payload()
    ssh = _ssh_recording()
    old = f"kept_unmounted_{payload.pod_id}_1700000000"
    ssh.kept = [old]
    _patch_happy(svc, monkeypatch, ssh)

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    removed = ssh.commands.index(f"nohup /usr/bin/docker rm -fv id-{old} >/dev/null 2>&1 &")
    assert removed < ssh.commands.index(f"/usr/bin/docker rename {_pod_name(payload)} {_kept(payload)}")
    # an already-kept copy is released by docker diff alone, never by the startup-age bound
    assert _layer_data_check(f"id-{old}", "/root", startup_shortcut=False) in ssh.commands


@pytest.mark.asyncio
@pytest.mark.parametrize("synchronous_rm_exit", [124, 1], ids=["host-timeout", "refused"])
async def test_a_clean_kept_leftover_slow_to_remove_never_fails_the_edit(svc, monkeypatch, synchronous_rm_exit):
    # prod 19 Nov: removing an earlier edit's DinD copy outlasted the command timeout (exit 124) and failed every
    # reboot; the removal is detached, so the edit parks under a new kept name and goes on
    payload = _edit_payload()
    ssh = _ssh_recording()
    old = f"kept_unmounted_{payload.pod_id}_1700000000"
    ssh.kept = [old]
    _patch_happy(svc, monkeypatch, ssh)
    side = ssh.run.side_effect

    def _rm_slow(cmd, *args, **kwargs):
        if cmd == f"/usr/bin/docker rm -fv id-{old}":
            ssh.commands.append(cmd)
            return _ssh_result(exit_status=synchronous_rm_exit)
        return side(cmd, *args, **kwargs)

    ssh.run.side_effect = _rm_slow

    result = await _run(svc, payload)

    assert isinstance(result, ContainerCreated)
    assert f"nohup /usr/bin/docker rm -fv id-{old} >/dev/null 2>&1 &" in ssh.commands
    assert any(c.startswith(f"/usr/bin/docker rename {_pod_name(payload)} ") for c in ssh.commands)


@pytest.mark.parametrize(
    ("pid", "path", "host_pids", "out"),
    [
        ("0", "/root", True, "unmounted"),
        ("self", "/proc", True, "mounted"),
        ("self", "/no/such/mount", True, "unmounted"),
        ("999999999", "/root", True, "unmounted"),
        ("999999999", "/root", False, None),
    ],
    ids=["stopped", "mounted", "unmounted", "process_gone", "unreadable"],
)
def test_the_mount_read_runs_in_a_real_shell(pid, path, host_pids, out):
    # a container without a process has no mount; one whose process this shell cannot see is unknown
    import os
    import subprocess

    from services.docker_service import _EditSwap

    swap = _EditSwap(Mock(), "pod_x", {})
    swap.plaintext_path = path
    commands = []

    async def _record(cmd):
        commands.append(cmd)
        return _ssh_result(exit_status=1)

    swap._run = _record
    asyncio.run(swap._plaintext_mounted("pod_x"))
    command = commands[0].replace("/usr/bin/docker inspect -f '{{.State.Pid}}' pod_x", f"echo {os.getpid() if pid == 'self' else pid}")
    command = command.replace("pgrep -x dockerd", str(host_pids).lower())
    done = subprocess.run(["sh", "-c", command], capture_output=True, text=True)

    assert (done.stdout.strip() if done.returncode == 0 else None) == out


@pytest.mark.parametrize(
    ("mountinfo", "out"),
    [
        # the workspace path is a link inside the pod: the kernel lists the encrypted mount at the link's target
        ("40 30 0:50 / /data/ws rw,nosuid shared:9 - fuse.gocryptfs /lium-cipher rw,user_id=0\n", "mounted"),
        ("40 30 0:50 / /workspace rw - fuse.gocryptfs /lium-cipher rw,user_id=0\n", "mounted"),
        # a renter's own gocryptfs mount of another dir is not the pod's encrypted volume
        ("40 30 0:50 / /data/mine rw - fuse.gocryptfs /home/me/cipher rw\n", "unmounted"),
        ("40 30 0:50 / /data rw - ext4 /dev/sda1 rw\n", "unmounted"),
    ],
    ids=["linked_workspace", "workspace", "renters_own_gocryptfs", "no_encrypted_mount"],
)
def test_the_mount_read_finds_the_encrypted_mount_wherever_the_workspace_resolves(tmp_path, mountinfo, out):
    import subprocess

    from services.docker_service import _EditSwap

    (tmp_path / "proc" / "4242").mkdir(parents=True)
    (tmp_path / "proc" / "4242" / "mountinfo").write_text(mountinfo)
    swap = _EditSwap(Mock(), "pod_x", {})
    swap.plaintext_path = "/workspace"
    commands = []

    async def _record(cmd):
        commands.append(cmd)
        return _ssh_result(exit_status=1)

    swap._run = _record
    asyncio.run(swap._plaintext_mounted("pod_x"))
    command = (
        commands[0]
        .replace("/usr/bin/docker inspect -f '{{.State.Pid}}' pod_x", "echo 4242")
        .replace("/proc/$p", f"{tmp_path}/proc/$p")
    )
    done = subprocess.run(["sh", "-c", command], capture_output=True, text=True)

    assert (done.returncode, done.stdout.strip()) == (0, out)


@pytest.mark.asyncio
async def test_a_probe_that_may_still_hold_the_session_stops_the_edit_before_it_parks(svc, monkeypatch):
    """The prerun probe runs before the park: a probe whose channel close is not confirmed (it may still hold the
    host's only session) fails the edit with the renter's container untouched, so no undo needs that session."""
    payload = _edit_payload()
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.setattr(
        svc, "probe_prerun_host", AsyncMock(side_effect=docker_service.SshSessionMayStillBeTakenError("probe"))
    )
    monkeypatch.setattr(svc, "_bring_up_existing_container", AsyncMock())

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    assert result.failure_step == "prerun_host_probe"
    assert _docker(ssh.commands, "rename") == []
    assert _docker(ssh.commands, "stop") == []
    svc._bring_up_existing_container.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("edit", [True, False])
async def test_a_create_refused_by_the_rental_egress_read_has_changed_nothing_on_the_node(svc, monkeypatch, edit):
    # stand check 2544-10: no filler removed, no edited pod parked before the refusal
    payload = _edit_payload() if edit else _payload()
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    remove_fillers = AsyncMock()
    monkeypatch.setattr(svc, "remove_fillers_at_ssh_connect", remove_fillers)
    monkeypatch.setattr(
        docker_service,
        "require_rental_egress_rules",
        AsyncMock(side_effect=docker_service._RentalEgressRulesMissing("isolation not in place")),
    )

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest) and result.failure_step == "rental_egress"
    remove_fillers.assert_not_awaited()
    svc.clean_existing_containers.assert_not_awaited()
    assert _docker(ssh.commands, "rename") == [] and _docker(ssh.commands, "stop") == []
    svc._run_rental_docker_create_with_port_retry.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_rental_egress_read_runs_beside_the_ssh_connect(svc, monkeypatch):
    # 26 Dec 2026: it waited for the connect and the host reads, about 2 s of every start
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    started = asyncio.Event()

    async def refuses(*args, **kwargs):
        started.set()
        raise docker_service._RentalEgressRulesMissing("isolation not in place")

    connect = svc._connect_ssh_and_docker

    async def connects_after_the_read_started(*args, **kwargs):
        await asyncio.wait_for(started.wait(), 1)
        return await connect(*args, **kwargs)

    monkeypatch.setattr(docker_service, "require_rental_egress_rules", refuses)
    monkeypatch.setattr(svc, "_connect_ssh_and_docker", connects_after_the_read_started)

    result = await _run(svc, _payload())

    assert isinstance(result, FailedContainerRequest) and result.failure_step == "rental_egress"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answers, held",
    [
        ([docker_service.RentalEgressGuardRefused("rental egress rules not read"), None], False),
        ([docker_service._RentalEgressRulesMissing("drop-in not loaded"), None], False),
        ([docker_service._RentalEgressRulesMissing("drop-in not loaded")] * 2, True),
        ([
            docker_service._RentalEgressRulesMissing("drop-in not loaded"),
            docker_service.RentalEgressGuardRefused("rental egress rules not read"),
        ], True),
        ([
            docker_service.RentalEgressGuardRefused("rental egress rules not read"),
            docker_service._RentalEgressRulesMissing("drop-in not loaded"),
        ], True),
    ],
    ids=["unread-then-clean", "missing-then-clean", "missing-twice", "missing-then-unread", "unread-then-missing"],
)
async def test_a_refused_early_egress_check_is_run_once_more_and_only_a_second_miss_holds(
    svc, monkeypatch, answers, held
):
    # the check starts beside the connect and the memory guard: it can ask a dockerd that is only just coming back, or
    # read docker.service while the guard's set-property has left it to be reloaded
    from services.task.checks import rental_egress_guard

    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    check = AsyncMock(side_effect=answers)
    hold = AsyncMock()
    monkeypatch.setattr(docker_service, "require_rental_egress_rules", check)
    monkeypatch.setattr(rental_egress_guard, "hold_create_miss", hold)

    result = await _run(svc, _payload())

    assert check.await_count == 2
    assert check.await_args.kwargs["edit"] == isinstance(answers[0], docker_service._RentalEgressRulesMissing)
    assert hold.await_count == int(held)
    assert isinstance(result, FailedContainerRequest) == held
    if held:
        assert result.failure_step == "rental_egress"


@pytest.mark.asyncio
async def test_a_create_cut_off_during_the_second_egress_read_still_holds_the_first_miss(svc, monkeypatch):
    # the rental probe cancels its create at a deadline, which can fall into the retry
    from services.task.checks import rental_egress_guard

    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    retrying = asyncio.Event()

    async def misses_then_hangs(*args, **kwargs):
        if kwargs["edit"]:  # the retry after a confirmed miss
            retrying.set()
            await asyncio.Event().wait()
        raise docker_service._RentalEgressRulesMissing("isolation not in place")

    hold = AsyncMock()
    monkeypatch.setattr(docker_service, "require_rental_egress_rules", misses_then_hangs)
    monkeypatch.setattr(rental_egress_guard, "hold_create_miss", hold)

    create = asyncio.create_task(_run(svc, _payload()))
    await asyncio.wait_for(retrying.wait(), 10)
    create.cancel()
    with pytest.raises(asyncio.CancelledError):
        await create

    hold.assert_awaited_once()


@pytest.mark.asyncio
async def test_an_edit_reads_the_egress_rules_only_after_the_memory_guard(svc, monkeypatch):
    # the guard can leave docker.service to be reloaded: a clean read from before it would get the running pod parked
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    order: list[str] = []
    guard = docker_service.apply_host_memory_guard

    async def guards(*args, **kwargs):
        order.append("memory guard")
        return await guard(*args, **kwargs)

    async def misses(*args, **kwargs):
        order.append("egress read")
        raise docker_service._RentalEgressRulesMissing("docker.service needs a reload")

    monkeypatch.setattr(docker_service, "apply_host_memory_guard", guards)
    monkeypatch.setattr(docker_service, "require_rental_egress_rules", misses)

    result = await _run(svc, _edit_payload())

    assert isinstance(result, FailedContainerRequest) and result.failure_step == "rental_egress"
    assert order == ["memory guard", "egress read", "egress read"]
    assert _docker(ssh.commands, "rename") == [] and _docker(ssh.commands, "stop") == []


@pytest.mark.asyncio
async def test_an_edit_on_a_host_whose_rules_cannot_be_read_leaves_the_running_pod_untouched(svc, monkeypatch):
    # review on lio#2759: the executor answered its write, the read did not run; a parked pod is started again only
    # after a read-back, so the edit is refused before the park
    payload = _edit_payload()
    ssh = _ssh_recording()
    _patch_happy(svc, monkeypatch, ssh)
    monkeypatch.setattr(docker_service, "require_rental_egress_rules", _REAL_FIRST_RULES_CHECK)

    class Executor:
        def __init__(self, *args, **kwargs):
            pass

        async def advertised(self, executor_info):
            return SimpleNamespace(capabilities={rental_egress.RENTAL_EGRESS_CAPABILITY})

        async def apply_rental_egress(self, executor_info, miner_hotkey):
            return True

    @contextlib.asynccontextmanager
    async def unreadable(*args, **kwargs):
        raise OSError("connection refused")
        yield

    monkeypatch.setattr(docker_service, "ExecutorApiClient", Executor)
    monkeypatch.setattr(docker_service, "_connect_own_ssh", unreadable)

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest) and result.failure_step == "rental_egress"
    assert _docker(ssh.commands, "rename") == [] and _docker(ssh.commands, "stop") == []


_REAL_FIRST_RULES_CHECK = docker_service.require_rental_egress_rules


@pytest.mark.asyncio
async def test_a_failed_copy_whose_undo_cannot_start_the_pod_never_reads_as_restored(svc, monkeypatch):
    # 9 Dec: the reason said "the pod was restored" before the undo ran, and the undo's start then failed
    payload = _edit_payload()
    ssh = _ssh_recording()
    ssh.kept = [f"kept_unmounted_{payload.pod_id}_1700000000"]
    _report_unmounted(ssh)
    answer = ssh.run.side_effect

    def _side(cmd, *args, **kwargs):
        if "/usr/bin/docker cp" in cmd:
            ssh.commands.append(cmd)
            return _ssh_result(exit_status=1, stderr="no space left on device")
        return answer(cmd, *args, **kwargs)

    ssh.run.side_effect = _side
    _patch_happy(svc, monkeypatch, ssh)
    started = AsyncMock(side_effect=RuntimeError("unknown device"))
    monkeypatch.setattr(docker_service._EditSwap, "restore", _restore_whose_start_fails(started))

    result = await _run(svc, payload)

    assert isinstance(result, FailedContainerRequest)
    started.assert_awaited()
    assert "the pod was restored" not in result.detail
    assert '"undo_error": "RuntimeError: unknown device"' in result.detail


def _restore_whose_start_fails(failing_start):
    real = docker_service._EditSwap.restore

    async def _restore(self, start: bool = True):
        async def _bring_up(*_args):
            await failing_start()

        self.bring_up = _bring_up
        await real(self, start=start)

    return _restore


@pytest.mark.asyncio
@pytest.mark.parametrize("occupied", [False, True])
async def test_failed_edit_retries_only_its_replacement_before_rename(occupied, monkeypatch):
    from services.docker_service import _EditSwap

    swap = _EditSwap(_ssh_recording(), "pod_abc", {})
    swap.parked_name = "pod_abc" + EDIT_PARKED_SUFFIX
    swap.replacement_id = "a" * 64
    removed = f"/usr/bin/docker rm -fv {swap.replacement_id}"
    attempts = []

    async def run(command):
        attempts.append(command)
        if command.startswith("/usr/bin/docker rm"):
            return _ssh_result(exit_status=int(len(attempts) == 1 or occupied), stderr=f"refusal {len(attempts)}")
        if command.startswith("/usr/bin/docker rename"):
            return _ssh_result(exit_status=int(occupied), stderr="name in use" if occupied else "")
        return _ssh_result()

    swap._run = run
    warning = Mock()
    monkeypatch.setattr("services.docker_service.logger.warning", warning)
    await swap.restore()

    if occupied:
        assert warning.call_args.args[0].extra["first_error"] == "refusal 1"
        assert warning.call_args.args[0].extra["error"] == "refusal 2"
    else:
        assert all("first_error" not in call.args[0].extra for call in warning.call_args_list)
    assert attempts[:3] == [removed, removed, f"/usr/bin/docker rename {swap.parked_name} pod_abc"]
    assert [cmd for cmd in attempts if "docker rm" in cmd] == [removed, removed]
    assert bool(swap.undo_error) == occupied
    assert ("/usr/bin/docker start pod_abc" in attempts) == (not occupied)


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("original /pod running 5151", "running"),
        ("original /pod running 4242", "unknown"),  # the init the direct kill saw gone
        ("original /pod exited 0", "down"),
        ("original /pod restarting 0", "unknown"),
        ("other /pod running 5151", "unknown"),
        ("original /parked running 5151", "unknown"),
        ("", "unknown"),
    ],
)
@pytest.mark.asyncio
async def test_park_restore_observation_requires_original_identity(answer, expected, monkeypatch):
    swap = docker_service._EditSwap(_ssh_recording(), "pod", {}, redis=Mock(), executor_id="ex-1")
    swap.parked_id = "original"
    swap.dead_init_pid = "4242"
    inspect = AsyncMock(return_value=SimpleNamespace(stdout=answer, exit_status=0))
    monkeypatch.setattr(docker_service, "_run_closing_channel_on_timeout", inspect)
    assert await swap._park_restore_observation() == expected
    inspect.assert_awaited_once()
