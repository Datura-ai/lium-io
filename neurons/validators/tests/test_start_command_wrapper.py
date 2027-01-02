"""DAH-7429: a customer pod outlives its start command; the code it ended with is reported, not POD_NOT_RUNNING."""
import asyncio
import ctypes
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from contextlib import suppress
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from neurons.validators.src.services.task.checks.rented_machine import (
    PodRunningAndAuthorizedKeys,
    StartCommandRun,
    TenantEnforcementCheck,
    _read_start_command_run,
)
from payload_models.payloads import ContainerCreateRequest, CustomOptions, WorkloadKind
from services.docker_service import _LIUM_CIPHER_MOUNT, DockerService, _start_after_mount, container_gone_cause
from services.rental_docker_sdk import (
    IMAGE_SHELL_PROBE_LABEL,
    IMAGE_SHELL_PROBE_SECONDS,
    RENTAL_CREATE_TOKEN_LABEL,
    START_COMMAND_EXIT_CODE_FILE,
    START_COMMAND_WRAPPER_ENTRYPOINT,
    START_COMMAND_WRAPPER_ENVIRONMENT,
    START_COMMAND_WRAPPER_SCRIPT,
    ContainerRunSpec,
    GpuDockerConfig,
    RentalDockerSdkClient,
    _build_host_config_kwargs,
    build_authorized_keys_exec_spec,
    wrapped_start_argv,
)

from tests.test_gpu_usage_check import _scored_ctx, _snapshot_with_pod


_WRAPPERS: list[subprocess.Popen] = []


@pytest.fixture(autouse=True)
def _kill_wrapper_process_groups():
    # killing only the wrapper orphans its keep-alive `sleep 86400` (in a pod, docker-init reaps it); kill the group
    yield
    while _WRAPPERS:
        with suppress(ProcessLookupError):
            os.killpg(_WRAPPERS.pop().pid, signal.SIGKILL)


def _wrapper(tmp_path, *command):
    code_file = tmp_path / "code"
    script = START_COMMAND_WRAPPER_SCRIPT.replace(START_COMMAND_EXIT_CODE_FILE, str(code_file))
    entrypoint = shlex.split(START_COMMAND_WRAPPER_ENTRYPOINT)
    proc = subprocess.Popen([*entrypoint[:2], script, *entrypoint[3:], *command], start_new_session=True)
    _WRAPPERS.append(proc)
    return code_file, proc


def _docker_stop(proc):
    # docker-init with TINI_KILL_PROCESS_GROUP=1 sends docker stop's TERM to the wrapper's whole process group
    os.killpg(proc.pid, signal.SIGTERM)


def _wait_for(predicate, seconds=5.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_wrapper_outlives_the_command_and_records_its_exit_code(tmp_path):
    code_file, proc = _wrapper(tmp_path, "sh", "-c", "exit 3")
    try:
        assert _wait_for(code_file.exists)
        assert code_file.read_text().strip() == "3"
        assert proc.poll() is None
    finally:
        proc.kill()
        proc.wait()


def test_a_command_on_the_encrypted_volume_starts_once_when_the_mount_comes_after_90_seconds(tmp_path, monkeypatch):
    # review lio#3081: after a host reboot the mount can come later than 90 s; the wrapper recorded 127 for good
    script, mounts, ran, slept = (tmp_path / name for name in ("launch.sh", "mounts", "ran", "slept"))
    mounts.write_text("")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    sleep = bin_dir / "sleep"  # a second passes at once; the volume is mounted in the 95th
    sleep.write_text(
        f'#!/bin/sh\n[ "$1" = 1 ] || exec {shutil.which("sleep")} "$1"\necho >> {slept}\n'
        f"[ $(wc -l < {slept}) -eq 95 ] || exit 0\necho 'echo ran >> {ran}' > {script}\n"
        f"echo '{_LIUM_CIPHER_MOUNT} {tmp_path} fuse.gocryptfs rw 0 0' > {mounts}\n"
    )
    sleep.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    command = ("sh", str(script))
    wait = _start_after_mount(str(tmp_path), " ".join(command), str(mounts), bounded=False)
    code_file, proc = _wrapper(tmp_path, *wait, *command)
    assert _wait_for(lambda: code_file.exists() and code_file.read_text(), seconds=20)
    assert (code_file.read_text().strip(), ran.read_text(), proc.poll()) == ("0", "ran\n", None)


def test_an_image_without_sleep_waits_quietly_for_its_encrypted_volume(tmp_path, monkeypatch, capfd):
    # review lio#3081: the wait without a limit spun on one CPU core and logged `sleep: not found` until the mount came
    bin_dir, volume, mounts, polls = (tmp_path / name for name in ("bin", "volume", "mounts", "polls"))
    bin_dir.mkdir()
    volume.mkdir()
    mounts.write_text("")
    (bin_dir / "sh").symlink_to(shutil.which("bash"))  # Alpine's sh has `read -t` as bash does, Debian's has not
    (bin_dir / "rm").symlink_to(shutil.which("rm"))
    (bin_dir / "awk").write_text(f'#!/bin/sh\necho >> {polls}\nexec {shutil.which("awk")} "$@"\n')
    (bin_dir / "awk").chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))
    command = ("sh", str(volume / "launch.sh"))
    wait = _start_after_mount(str(volume), " ".join(command), str(mounts), bounded=False)
    code_file, proc = _wrapper(tmp_path, *wait, *command)
    time.sleep(2.5)
    assert not code_file.exists()
    assert 1 <= len(polls.read_text().splitlines()) <= 4
    (tmp_path / "new").write_text(f"echo ran >> {tmp_path / 'ran'}; exit 7")
    (tmp_path / "new").rename(volume / "launch.sh")
    mounts.write_text(f"{_LIUM_CIPHER_MOUNT} {volume} fuse.gocryptfs rw 0 0\n")
    assert _wait_for(lambda: code_file.exists() and code_file.read_text())
    assert (code_file.read_text().strip(), (tmp_path / "ran").read_text(), proc.poll()) == ("7", "ran\n", None)
    assert len(capfd.readouterr().err.splitlines()) <= 2


def test_an_image_without_sleep_idles_after_its_command(tmp_path, monkeypatch, capfd):
    # review lio#2768: `while :; do sleep 86400; done` spun on one CPU core and logged `sleep: not found` for ever
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("sh", "rm"):
        (bin_dir / name).symlink_to(shutil.which(name))
    monkeypatch.setenv("PATH", str(bin_dir))
    code_file, proc = _wrapper(tmp_path, "sh", "-c", "exit 1")
    assert _wait_for(code_file.exists)
    time.sleep(1)
    assert proc.poll() is None
    assert len(capfd.readouterr().err.splitlines()) <= 2
    _docker_stop(proc)
    assert proc.wait(timeout=5) == 0


def test_the_command_keeps_the_default_sigint_handler(tmp_path):
    # review lio#2768: a background job of a non-interactive sh starts with SIGINT ignored, so `kill -INT` stopped
    # interrupting a training run; the command must run as it would without the wrapper
    out = tmp_path / "sigint"
    _, proc = _wrapper(
        tmp_path, sys.executable, "-c",
        f"import signal; open({str(out)!r}, 'w').write(str(signal.getsignal(signal.SIGINT) is signal.default_int_handler))",
    )
    assert _wait_for(lambda: out.exists() and out.read_text())
    assert out.read_text() == "True"


def test_a_wrapped_pod_has_docker_init_stop_its_whole_process_group():
    # docker-init forwards docker stop's TERM to the wrapper only; the foreground command must get it too
    assert _run_spec(startup_commands="python train.py").environment["TINI_KILL_PROCESS_GROUP"] == "1"
    assert "TINI_KILL_PROCESS_GROUP" not in _run_spec(startup_commands="python train.py", image_runs_shell=False).environment


def test_docker_stop_term_ends_the_command_and_the_wrapper_promptly(tmp_path):
    marker, ready = tmp_path / "termed", tmp_path / "ready"
    code_file, proc = _wrapper(
        tmp_path, "sh", "-c", f"trap 'touch {marker}; exit 0' TERM; touch {ready}; sleep 30 & wait"
    )
    assert _wait_for(ready.exists)
    _docker_stop(proc)
    assert proc.wait(timeout=5) == 0
    assert marker.exists()
    assert not code_file.exists()


@pytest.mark.parametrize(
    ("entrypoint", "runtime", "status", "exit_code", "cause"),
    [
        (shlex.split(START_COMMAND_WRAPPER_ENTRYPOINT), "sysbox-runc", "exited", 0, "signaled"),
        (["/start.sh"], "sysbox-runc", "exited", 143, "signaled"),
        (["/start.sh"], "sysbox-runc", "exited", 0, "exited"),
        (shlex.split(START_COMMAND_WRAPPER_ENTRYPOINT), "sysbox-runc", "created", 0, "exited"),  # never started: no stop
        # wrapped before this change too: the same snapshot as before it
        (shlex.split(START_COMMAND_WRAPPER_ENTRYPOINT), "runc", "exited", 0, "exited"),
        (shlex.split(START_COMMAND_WRAPPER_ENTRYPOINT), "runc", "removing", 0, "removed"),
    ],
    ids=["stop_wrapped", "stop_unwrapped", "own_exit", "never_started", "runc_stop", "runc_removing"],
)
@pytest.mark.asyncio
async def test_a_stop_has_the_same_cause_as_before_sysbox_pods_were_wrapped(
    entrypoint, runtime, status, exit_code, cause
):
    # review lio#3081: `docker stop` leaves 0 on a wrapped pod (test above), a Sysbox pod left 143 until now
    api_client = Mock()
    api_client.inspect_container.return_value = {
        "Config": {"Entrypoint": entrypoint},
        "HostConfig": {"Runtime": runtime},
        "State": {"Status": status, "Running": False, "ExitCode": exit_code},
    }
    state = await RentalDockerSdkClient(api_client).inspect_container_state(container_name="pod")
    assert container_gone_cause(state) == cause


def test_term_after_the_command_ended_exits_promptly(tmp_path, monkeypatch):
    # a TERM while the shell still starts its idle `sleep` is lost, so the stop waits until that one runs
    bin_dir, idle = tmp_path / "bin", tmp_path / "idle"
    bin_dir.mkdir()
    (bin_dir / "sleep").write_text(f'#!/bin/sh\ntouch {idle}\nexec {shutil.which("sleep")} "$@"\n')
    (bin_dir / "sleep").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    code_file, proc = _wrapper(tmp_path, "true")
    assert _wait_for(idle.exists)
    assert code_file.exists()
    _docker_stop(proc)
    assert proc.wait(timeout=5) == 0


def test_a_restart_clears_the_previous_exit_code(tmp_path):
    code_file, ready = tmp_path / "code", tmp_path / "ready"
    code_file.write_text("1\n")
    # a TERM while the shell still starts the command is lost, so the stop waits until the command runs
    _, proc = _wrapper(tmp_path, "sh", "-c", f"touch {ready}; exec sleep 30")
    try:
        assert _wait_for(ready.exists)
        assert not code_file.exists()
    finally:
        _docker_stop(proc)
        proc.wait(timeout=5)


@pytest.mark.parametrize(
    ("entrypoint", "command", "image", "expected"),
    [
        (None, (), (("/opt/nvidia/nvidia_entrypoint.sh",), ("python", "app.py")),
         ("/opt/nvidia/nvidia_entrypoint.sh", "python", "app.py")),
        # a given Cmd replaces the image's, its Entrypoint stays
        (None, ("python", "train.py"), (("/start.sh",), ("serve",)), ("/start.sh", "python", "train.py")),
        # a given Entrypoint drops the image's Cmd (Docker's merge)
        ("/run.sh --fast", (), (("/start.sh",), ("serve",)), ("/run.sh", "--fast")),
        ("/run.sh", ("x",), None, ("/run.sh", "x")),
        # image not read: Docker's own merge is unknown, so no wrapper
        (None, ("python", "train.py"), None, ()),
        # an image command that exits at start runs the keep-alive under the wrapper (keep_alive_command_for)
        (None, (), ((), ()), ("sleep", "infinity")),
        (None, (), ((), ("/bin/bash",)), ("sleep", "infinity")),
        (None, (), (("/opt/nvidia/nvidia_entrypoint.sh",), ("/bin/bash",)),
         ("/opt/nvidia/nvidia_entrypoint.sh", "sleep", "infinity")),
        (None, (), (("/opt/nvidia/nvidia_entrypoint.sh",), ()), ("/opt/nvidia/nvidia_entrypoint.sh", "sleep", "infinity")),
        # a renter's own command is never replaced
        (None, ("bash",), ((), ("/bin/bash",)), ("bash",)),
        # these must be PID 1 themselves
        (None, (), ((), ("/sbin/init",)), ()),
        (None, (), (("/lib/systemd/systemd",), ()), ()),
    ],
)
def test_wrapped_start_argv(entrypoint, command, image, expected):
    assert wrapped_start_argv(entrypoint, command, image) == expected


def _run_spec(
    *,
    is_sysbox=None,
    workload_kind=WorkloadKind.CUSTOMER_RENTAL,
    startup_commands=None,
    image_default_command=(("/start.sh",), ("serve",)),
    image_runs_shell=True,
    environment=None,
):
    docker_service = DockerService(
        ssh_service=Mock(), redis_service=Mock(), attestation_service=Mock(), rental_docker_client_factory=Mock()
    )
    return docker_service._build_rental_container_run_spec(
        payload=ContainerCreateRequest(
            miner_hotkey="hk",
            executor_id="ex",
            pod_id="pod",
            docker_image="img:tag",
            gpu_uuids=["g0"],
            is_sysbox=is_sysbox,
            workload_kind=workload_kind,
        ),
        container_name="pod",
        custom_options=CustomOptions(startup_commands=startup_commands, environment=environment),
        port_maps=[],
        local_volume="volume_pod",
        local_volume_path="/root",
        encrypted_local_volume=False,
        external_volume_name=None,
        gpu_devices=GpuDockerConfig(),
        effective_storage_limit_gb=None,
        cpu_count=None,
        image_default_command=image_default_command,
        image_runs_shell=image_runs_shell,
    )


def test_customer_pod_runs_its_command_under_the_wrapper_and_docker_init():
    spec = _run_spec(startup_commands="python train.py")
    assert (spec.entrypoint, spec.command, spec.init) == (
        START_COMMAND_WRAPPER_ENTRYPOINT,
        ("/start.sh", "python", "train.py"),
        True,
    )
    assert _build_host_config_kwargs(spec)["init"] is True


# What `docker run --init` puts at PID 1 (docker-init): run the command, reap every child it inherits.
# shortcut: a model of docker-init's reap loop, since the test host has no docker daemon; a daemon test would use its own
_DOCKER_INIT = (
    "import os, sys\n"
    "if os.fork() == 0:\n"
    "    os.execvp(sys.argv[1], sys.argv[1:])\n"
    "while True:\n"
    "    try:\n"
    "        os.waitpid(-1, 0)\n"
    "    except ChildProcessError:\n"
    "        break\n"
)


def _as_pid1():
    # PR_SET_CHILD_SUBREAPER: orphans in this tree reparent to its root, as they do to PID 1 in a container
    os.setsid()
    assert ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) == 0


def _zombies(sid):
    found = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        with suppress(OSError):
            fields = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
            if fields[0] == "Z" and int(fields[3]) == sid:
                found.append(int(pid))
    return found


@pytest.mark.skipif(not os.path.exists("/proc/self/stat"), reason="needs Linux /proc and prctl")
def test_an_orphan_of_the_customer_command_is_reaped_under_the_pod_spec(tmp_path):
    # DAH-7429: the command leaves a child that outlives its parent; once it exits nothing may stay a zombie
    # base (no wrapper, no init) runs this command as PID 1; it never waits, so the orphan stays a zombie there
    spec = _run_spec(startup_commands="sh -c '(sleep 0.2 &); exec sleep 30'", image_default_command=((), ()))
    entrypoint = shlex.split(spec.entrypoint) if spec.entrypoint else []
    script = START_COMMAND_WRAPPER_SCRIPT.replace(START_COMMAND_EXIT_CODE_FILE, str(tmp_path / "code"))
    argv = [script if arg == START_COMMAND_WRAPPER_SCRIPT else arg for arg in [*entrypoint, *spec.command]]
    if spec.init:
        argv = [sys.executable, "-c", _DOCKER_INIT, *argv]
    proc = subprocess.Popen(argv, preexec_fn=_as_pid1)
    _WRAPPERS.append(proc)
    time.sleep(1.0)
    assert _zombies(proc.pid) == []


@pytest.mark.parametrize("shell", ["/bin/bash", "sh"])
def test_a_bare_shell_image_keeps_the_keep_alive_and_reports_no_exit_code(tmp_path, shell):
    # review lio#2768: pytorch/pytorch, nvidia/cuda (CMD ["/bin/bash"]) must not report exit code 0 on a healthy pod
    spec = _run_spec(image_default_command=((), (shell,)))
    assert (spec.entrypoint, spec.command, spec.init) == (START_COMMAND_WRAPPER_ENTRYPOINT, ("sleep", "infinity"), True)
    code_file, proc = _wrapper(tmp_path, *spec.command)
    try:
        time.sleep(0.5)
        assert proc.poll() is None and not code_file.exists()
    finally:
        _docker_stop(proc)
        assert proc.wait(timeout=5) == 0


def test_the_wrapper_finds_its_shell_on_the_image_path_like_key_setup():
    # review lio#2768 scenario 2: an image with sh only in /usr/local/bin ran before the wrapper; a fixed /bin/sh
    # exited 127 at start. Key setup already runs `sh` from PATH, so every pod that took keys has this shell.
    key_setup = build_authorized_keys_exec_spec(container_name="c", public_keys=["k"])
    assert shlex.split(START_COMMAND_WRAPPER_ENTRYPOINT)[0] == key_setup.argv[0] == "sh"


def test_an_image_without_a_shell_on_its_path_runs_its_own_entrypoint_as_before():
    # review lio#2768 scenario 2: ENTRYPOINT ["/bin/sleep"], CMD ["120"], no usable sh: the pod keeps its own
    # command (no wrapper, no docker-init) and reports no exit code, rather than exiting 127 at start
    spec = _run_spec(image_default_command=(("/bin/sleep",), ("120",)), image_runs_shell=False)
    assert (spec.entrypoint, spec.command, spec.init) == (None, (), False)
    spec = _run_spec(startup_commands="python train.py", image_runs_shell=False)
    assert (spec.entrypoint, spec.command, spec.init) == (None, ("python", "train.py"), False)


@pytest.mark.parametrize(
    ("start", "wait", "expected"),
    [
        (None, {"StatusCode": 0}, True),
        (None, {"StatusCode": 127}, False),
        (RuntimeError('exec: "sh": executable file not found in $PATH'), None, False),
    ],
)
@pytest.mark.asyncio
async def test_the_shell_probe_runs_sh_from_the_image_path_and_removes_its_container(start, wait, expected):
    api_client = Mock()
    api_client.inspect_image.return_value = {}
    api_client.create_container.return_value = {"Id": "probe"}
    api_client.start.side_effect = start
    api_client.wait.return_value = wait
    assert await RentalDockerSdkClient(api_client).image_runs_shell(image="img:tag") is expected
    assert api_client.create_container.call_args.kwargs["entrypoint"] == ["sh", "-c", ":"]
    api_client.remove_container.assert_called_once_with("probe", force=True, v=True)  # anonymous volumes too


@pytest.mark.parametrize(("status", "answer"), [(0, True), (127, False)])
@pytest.mark.asyncio
async def test_only_the_first_create_of_an_image_waits_for_the_shell_probe(status, answer):
    # review lio#3081: remembered by image digest, for every host and tag
    def host(init_commit="de40ad0", exit_code=status):
        api_client = Mock()
        api_client.inspect_image.return_value = {"Id": f"sha256:remembered-{status}"}
        api_client.info.return_value = {"InitCommit": {"ID": init_commit}}
        api_client.containers.return_value = []
        api_client.create_container.return_value = {"Id": "probe"}
        api_client.wait.return_value = {"StatusCode": exit_code}
        return api_client

    # an end that can be the host's (killed) is not remembered
    assert await RentalDockerSdkClient(host(exit_code=137)).image_runs_shell(image="img:tag") is False
    first, second = host(), host()
    assert await RentalDockerSdkClient(first).image_runs_shell(image="img:tag") is answer
    first.create_container.assert_called_once()
    assert await RentalDockerSdkClient(second).image_runs_shell(image="img:other") is answer
    second.create_container.assert_not_called()
    no_init = host(init_commit="N/A")  # the wrapped pod would fail on this host, whatever the image has
    no_init.start.side_effect = RuntimeError("docker-init not found")
    assert await RentalDockerSdkClient(no_init).image_runs_shell(image="img:tag") is False


class NotFound(Exception):
    pass


@pytest.mark.asyncio
async def test_a_vanished_shell_probe_reads_no_and_the_probe_starts_labelled_with_init():
    api_client = Mock()
    api_client.inspect_image.return_value = {}
    api_client.containers.return_value = []
    api_client.create_container.return_value = {"Id": "probe"}
    api_client.wait.side_effect = NotFound("gone")  # its exit code cannot be read: never a yes
    api_client.remove_container.side_effect = NotFound("gone")
    assert await RentalDockerSdkClient(api_client).image_runs_shell(image="img:tag") is False
    # init as the wrapped pod runs (init=bool(start_argv)), so a host with no docker-init answers no, not a failed pod;
    # no auto-remove, so a fast exit's code is still there to read
    api_client.create_host_config.assert_called_once_with(
        network_mode="none", init=True, mem_limit="256m", pids_limit=64, runtime=None
    )
    assert api_client.create_container.call_args.kwargs["labels"] == {IMAGE_SHELL_PROBE_LABEL: "1"}


@pytest.mark.asyncio
async def test_the_shell_probe_runs_the_renters_sh_with_bounded_memory_and_pids():
    # the probe runs the renter's own sh for up to the probe deadline: unbounded, a hostile image could OOM or
    # fork-bomb the pods beside it
    api_client = Mock()
    api_client.inspect_image.return_value = {}
    api_client.containers.return_value = []
    api_client.create_container.return_value = {"Id": "probe"}
    api_client.wait.return_value = {"StatusCode": 0}
    await RentalDockerSdkClient(api_client).image_runs_shell(image="img:tag", runtime="sysbox-runc")
    host_config = api_client.create_host_config.call_args.kwargs
    assert host_config["runtime"] == "sysbox-runc"  # the isolation its pod gets
    assert host_config["mem_limit"] == "256m"
    assert host_config["pids_limit"] == 64


class _FakeDaemon:
    """QA lio#2768: a daemon whose image has a VOLUME, with or without a working docker-init and `sh`. An image
    without `sh` still starts under docker-init, which exits 127 at once; auto-remove takes it before any wait."""

    def __init__(self, *, has_init: bool, has_sh: bool = True):
        self.has_init, self.has_sh, self.containers_, self.volumes = has_init, has_sh, {}, set()

    def inspect_image(self, _):
        return {}

    def create_host_config(self, **kwargs):
        return kwargs

    def containers(self, **_):
        return []

    def create_container(self, *, host_config, **_):
        self.containers_["probe"] = host_config
        self.volumes.add("anon-probe")  # the image's VOLUME
        return {"Id": "probe"}

    def start(self, cid):
        if self.containers_[cid].get("init") and not self.has_init:
            raise RuntimeError("docker-init binary not found")
        if self.containers_[cid].get("auto_remove"):  # the probe ends at once and dockerd removes it
            del self.containers_[cid]
            self.volumes.discard("anon-probe")

    def wait(self, cid, **_):
        if cid not in self.containers_:
            raise NotFound(cid)
        return {"StatusCode": 0 if self.has_sh else 127}

    def remove_container(self, cid, *, force=False, v=False):
        if cid not in self.containers_:
            raise NotFound(cid)
        self.containers_.pop(cid)
        if v:
            self.volumes.discard("anon-probe")


@pytest.mark.parametrize(("has_init", "has_sh"), [(True, True), (False, True), (True, False)])
@pytest.mark.asyncio
async def test_the_shell_probe_on_an_image_with_a_volume_leaves_no_container_or_volume(has_init, has_sh):
    daemon = _FakeDaemon(has_init=has_init, has_sh=has_sh)
    assert await RentalDockerSdkClient(daemon).image_runs_shell(image="vol:tag") is (has_init and has_sh)
    assert (daemon.containers_, daemon.volumes) == ({}, set())


@pytest.mark.parametrize(
    ("wait", "reason"), [({"StatusCode": 127}, "exit code 127"), (NotFound("gone"), "probe not found")]
)
@pytest.mark.asyncio
async def test_a_shell_probe_no_is_logged_with_the_image_and_the_reason(caplog, wait, reason):
    # review lio#2768: a pod that loses the keep-alive says so, never silently
    api_client = Mock()
    api_client.inspect_image.return_value = {}
    api_client.containers.return_value = []
    api_client.create_container.return_value = {"Id": "probe"}
    api_client.wait.side_effect = wait if isinstance(wait, Exception) else None
    api_client.wait.return_value = wait
    with caplog.at_level("WARNING", logger="services.rental_docker_sdk"):
        assert await RentalDockerSdkClient(api_client).image_runs_shell(image="nosh:tag") is False
    [record] = [r for r in caplog.records if "Shell probe answered no" in r.getMessage()]
    assert record.levelname == "WARNING"
    assert (record.msg.extra["image"], record.msg.extra["reason"]) == ("nosh:tag", reason)


@pytest.mark.parametrize(("wait", "answer"), [({"StatusCode": 0}, True), ({"StatusCode": 127}, False)])
@pytest.mark.asyncio
async def test_every_shell_probe_logs_how_long_it_held_the_create(caplog, wait, answer):
    # review lio#2768: the probe runs before every wrapped customer create, so its time on real hosts must be readable
    api_client = Mock()
    api_client.inspect_image.return_value = {}
    api_client.containers.return_value = []
    api_client.create_container.return_value = {"Id": "probe"}
    api_client.wait.return_value = wait
    with caplog.at_level("INFO", logger="services.rental_docker_sdk"):
        assert await RentalDockerSdkClient(api_client).image_runs_shell(image="img:tag") is answer
    [record] = [r for r in caplog.records if "Shell probe took" in r.getMessage()]
    assert (record.msg.extra["image"], record.msg.extra["answer"]) == ("img:tag", answer)
    assert 0 <= record.msg.extra["seconds"] < IMAGE_SHELL_PROBE_SECONDS + 5


@pytest.mark.asyncio
async def test_an_image_without_sh_whose_probe_exits_127_at_once_runs_its_own_command():
    # QA ContainerGoneBeforeExec: docker-init starts, exits 127 at once without sh; the pod must not get the wrapper
    image_runs_shell = await RentalDockerSdkClient(_FakeDaemon(has_init=True, has_sh=False)).image_runs_shell(
        image="nosh:tag"
    )
    spec = _run_spec(image_default_command=(("/bin/sleep",), ("120",)), image_runs_shell=image_runs_shell)
    assert (spec.entrypoint, spec.command, spec.init) == (None, (), False)


@pytest.mark.asyncio
async def test_a_daemon_without_docker_init_still_starts_the_pod_as_on_main():
    # the probe starts like the wrapped pod (init), so it answers no here and the pod keeps its own command, no init
    image_runs_shell = await RentalDockerSdkClient(_FakeDaemon(has_init=False)).image_runs_shell(image="vol:tag")
    spec = _run_spec(startup_commands="python train.py", image_runs_shell=image_runs_shell)
    assert (spec.entrypoint, spec.command, spec.init) == (None, ("python", "train.py"), False)


@pytest.mark.asyncio
async def test_the_next_probe_removes_only_leftover_probes_older_than_the_probe_deadline():
    api_client = Mock()
    api_client.inspect_image.return_value = {}
    now = time.time()
    api_client.containers.return_value = [
        {"Id": "orphan", "Created": int(now) - IMAGE_SHELL_PROBE_SECONDS - 60},
        {"Id": "concurrent", "Created": int(now) - 2},
        # a rental pod whose image carries the probe label
        {"Id": "pod", "Created": int(now) - 3600, "Labels": {RENTAL_CREATE_TOKEN_LABEL: "token"}},
    ]
    api_client.create_container.return_value = {"Id": "probe"}
    api_client.wait.return_value = {"StatusCode": 0}
    assert await RentalDockerSdkClient(api_client).image_runs_shell(image="img:tag") is True
    api_client.containers.assert_called_once_with(all=True, filters={"label": IMAGE_SHELL_PROBE_LABEL})
    removed = [(c.args[0], c.kwargs) for c in api_client.remove_container.call_args_list]
    assert removed == [("orphan", {"force": True, "v": True}), ("probe", {"force": True, "v": True})]


@pytest.mark.asyncio
async def test_the_shell_probe_reads_an_unanswered_docker_as_no_shell():
    api_client = Mock()
    api_client.inspect_image.return_value = {}
    api_client.create_container.side_effect = RuntimeError("daemon gone")
    assert await RentalDockerSdkClient(api_client).image_runs_shell(image="img:tag") is False


@pytest.mark.asyncio
async def test_a_pod_with_an_environment_name_sh_cannot_hold_is_not_wrapped():
    spec = _run_spec(startup_commands="python train.py", environment={"discovery.type": "single-node"})
    assert (spec.entrypoint, spec.command, spec.init) == (None, ("python", "train.py"), False)
    api_client = Mock()  # the same name set by the image
    api_client.inspect_image.return_value = {"Config": {"Env": ["PATH=/bin", "discovery.type=single-node"]}}
    assert await RentalDockerSdkClient(api_client).image_runs_shell(image="img:tag") is False
    api_client.create_container.assert_not_called()


def test_a_sysbox_pod_is_wrapped_too():
    spec = _run_spec(startup_commands="python train.py", is_sysbox=True)
    assert (spec.entrypoint, spec.command, spec.init, spec.runtime) == (
        START_COMMAND_WRAPPER_ENTRYPOINT,
        ("/start.sh", "python", "train.py"),
        True,
        "sysbox-runc",
    )


def test_a_filler_keeps_its_own_command():
    spec = _run_spec(startup_commands="python train.py", workload_kind=WorkloadKind.FILLER)
    assert (spec.entrypoint, spec.command, spec.init) == (None, ("python", "train.py"), False)
    assert "init" not in _build_host_config_kwargs(spec)


def test_plain_spec_sets_no_init():
    assert "init" not in _build_host_config_kwargs(ContainerRunSpec(image="i", name="n"))


RENTED_MACHINE = "neurons.validators.src.services.task.checks.rented_machine"


STARTED = "2026-12-13T09:58:12.123456789Z"
STARTED_AT = datetime(2026, 12, 13, 9, 58, 12, 123456, tzinfo=UTC)


class _CodeSSH:
    def __init__(self, stdout="", status=0, delay=0.0, error=None):
        self.stdout, self.status, self.delay, self.error = stdout, status, delay, error

    async def run(self, command):
        assert START_COMMAND_EXIT_CODE_FILE in command and ".State.StartedAt" in command
        await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return SimpleNamespace(stdout=self.stdout, stderr="", exit_status=self.status)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ssh", "expected"),
    [
        (_CodeSSH(f"{STARTED}\n137\n"), StartCommandRun("cid", STARTED_AT, 137)),
        (_CodeSSH(f"{STARTED}\n0\n"), StartCommandRun("cid", STARTED_AT, 0)),
        # no file yet: the command still runs; the run is still reported, so a restart clears the old code
        (_CodeSSH(f"{STARTED}\n"), StartCommandRun("cid", STARTED_AT, None)),
        (_CodeSSH("2026-12-13T09:58:12Z\n1"), StartCommandRun("cid", datetime(2026, 12, 13, 9, 58, 12, tzinfo=UTC), 1)),
        (_CodeSSH(f"{STARTED}\ngarbage"), StartCommandRun("cid", STARTED_AT, None)),
        # review lio#2768: '²'.isdigit() is True but int('²') raises; a renter-written file must not raise
        (_CodeSSH(f"{STARTED}\n²\n"), StartCommandRun("cid", STARTED_AT, None)),
        (_CodeSSH(f"{STARTED}\n1²"), StartCommandRun("cid", STARTED_AT, None)),
        (_CodeSSH(f"{STARTED}\n99999"), StartCommandRun("cid", STARTED_AT, None)),
        # no run read (container gone, inspect failed, never started): nothing is reported
        (_CodeSSH("", status=1), None),
        (_CodeSSH("0001-01-01T00:00:00Z\n1"), None),
        (_CodeSSH("137\n"), None),
        (_CodeSSH(error=OSError("transport gone")), None),
    ],
)
async def test_start_command_run_read(ssh, expected):
    ctx = SimpleNamespace(ssh=ssh)
    with patch(f"{RENTED_MACHINE}.task_seconds_left", return_value=600.0):
        assert await _read_start_command_run(ctx, "cid") == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exec_body", "expected"),
    [
        ("echo 137", StartCommandRun("cid", STARTED_AT, 137)),
        ("exit 1", StartCommandRun("cid", STARTED_AT, None)),  # no file yet
        ("echo $$ > {pid}; exec sleep 30", None),  # cut off on the host: unknown, not "still running"
    ],
)
async def test_the_run_read_ends_on_the_host_too(tmp_path, exec_body, expected):
    docker, pid = tmp_path / "docker", tmp_path / "pid"
    docker.write_text(f"#!/bin/sh\n[ $1 = inspect ] && echo {STARTED} && exit 0\n{exec_body.format(pid=pid)}\n")
    docker.chmod(0o755)

    async def run(command):
        done = subprocess.run(
            ["/bin/sh", "-c", command.replace("/usr/bin/docker", str(docker))], capture_output=True, text=True, timeout=10
        )
        return SimpleNamespace(stdout=done.stdout, stderr=done.stderr, exit_status=done.returncode)

    with patch(f"{RENTED_MACHINE}.task_seconds_left", return_value=600.0):
        assert await _read_start_command_run(SimpleNamespace(ssh=SimpleNamespace(run=run)), "cid") == expected
    if pid.exists():
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid.read_text()), 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(("pod_env", "code"), [(START_COMMAND_WRAPPER_ENVIRONMENT, 137), ({}, None)])
async def test_an_unwrapped_restart_does_not_report_the_code_kept_from_an_earlier_run(tmp_path, pod_env, code):
    docker, code_file = tmp_path / "docker", tmp_path / "code"
    code_file.write_text("137\n")
    docker.write_text(f'#!/bin/sh\n[ $1 = inspect ] && echo {STARTED} && exit 0\nshift 5; exec "$@"\n')
    docker.chmod(0o755)

    async def run(command):
        command = command.replace("/usr/bin/docker", str(docker)).replace(START_COMMAND_EXIT_CODE_FILE, str(code_file))
        env = {"PATH": os.environ["PATH"], **pod_env}
        done = subprocess.run(["/bin/sh", "-c", command], capture_output=True, text=True, timeout=10, env=env)
        return SimpleNamespace(stdout=done.stdout, stderr=done.stderr, exit_status=done.returncode)

    with patch(f"{RENTED_MACHINE}.task_seconds_left", return_value=600.0):
        found = await _read_start_command_run(SimpleNamespace(ssh=SimpleNamespace(run=run)), "cid")
    assert found == StartCommandRun("cid", STARTED_AT, code)


@pytest.mark.asyncio
async def test_a_slow_exit_code_read_ends_on_its_own_bound_without_raising():
    ctx = SimpleNamespace(ssh=_CodeSSH(f"{STARTED}\n1\n", delay=5.0))
    started = time.monotonic()
    with (
        patch(f"{RENTED_MACHINE}.task_seconds_left", return_value=600.0),
        patch(f"{RENTED_MACHINE}.START_COMMAND_EXIT_CODE_READ_SECONDS", 0.05),
    ):
        assert await _read_start_command_run(ctx, "cid") is None
    assert time.monotonic() - started < 1.0


@pytest.mark.asyncio
async def test_no_budget_left_skips_the_read():
    ctx = SimpleNamespace(ssh=_CodeSSH(f"{STARTED}\n1\n"))
    with patch(f"{RENTED_MACHINE}.task_seconds_left", return_value=10.0):  # under the result's reserve
        assert await _read_start_command_run(ctx, "cid") is None


async def _cycle(context_factory, run_read):
    ctx = _scored_ctx(context_factory, rented_data=_snapshot_with_pod(last_verifyx_download_speed=800.0))
    read = PodRunningAndAuthorizedKeys(running=True, authorized_keys=[], container_id="cid")
    with (
        patch(f"{RENTED_MACHINE}._check_pod_running_and_read_authorized_keys", AsyncMock(return_value=read)),
        patch(f"{RENTED_MACHINE}._restore_missing_volume_mount", AsyncMock(return_value=True)),
        patch(f"{RENTED_MACHINE}._read_start_command_run", run_read),
    ):
        return await TenantEnforcementCheck().run(ctx)


@pytest.mark.asyncio
async def test_a_pod_whose_command_ended_is_running_with_its_exit_code_and_run(context_factory):
    result = await _cycle(context_factory, AsyncMock(return_value=StartCommandRun("cid", STARTED_AT, 1)))
    (state,) = result.updates["state"].pod_states
    assert (state.container_state.value, state.start_command_exit_code) == ("running", 1)
    assert (state.container_id, state.container_started_at) == ("cid", STARTED_AT)
    assert result.updates["rented"] is True


class _SlowExitCodeHost:
    """A healthy pod whose exit-code read hangs (review lio#2768, scenario 3)."""

    read_attempted = False

    async def run(self, command, *args, **kwargs):
        if "docker ps" in command:
            return SimpleNamespace(stdout="cid\n", stderr="", exit_status=0)
        if START_COMMAND_EXIT_CODE_FILE in command:
            self.read_attempted = True
            await asyncio.sleep(3)
        return SimpleNamespace(stdout="", stderr="", exit_status=0)


@pytest.mark.asyncio
async def test_a_hanging_exit_code_read_does_not_make_a_healthy_pod_unreachable(context_factory):
    host = _SlowExitCodeHost()
    ctx = _scored_ctx(
        lambda **kw: context_factory(ssh=host, **kw),
        rented_data=_snapshot_with_pod(last_verifyx_download_speed=800.0),
    )
    # Leave room for the authorized_keys deadline margin so the optional read actually runs.
    with (
        patch(f"{RENTED_MACHINE}.task_seconds_left", return_value=45.0),
        patch(f"{RENTED_MACHINE}._restore_missing_volume_mount", AsyncMock(return_value=True)),
    ):
        result = await TenantEnforcementCheck().run(ctx)
    assert host.read_attempted
    (state,) = result.updates["state"].pod_states
    assert (state.container_state.value, result.updates["rented"]) == ("running", True)


SECOND_POD_ID = "bfc8838d-7967-43b0-90b9-2917ffbffe5a"


class _TwoPodHost:
    """Pod 1's exit-code read hangs, pod 2's answers 0 (DAH-7429 QA, two pods on one node)."""

    async def run(self, command, *args, **kwargs):
        if "docker ps" in command:
            container_id = "fastcid" if SECOND_POD_ID in command else "slowcid"
            return SimpleNamespace(stdout=f"{container_id}\n", stderr="", exit_status=0)
        if START_COMMAND_EXIT_CODE_FILE in command:
            if "slowcid" in command:
                await asyncio.sleep(3)
            return SimpleNamespace(stdout=f"{STARTED}\n0\n", stderr="", exit_status=0)
        return SimpleNamespace(stdout="", stderr="", exit_status=0)


@pytest.mark.asyncio
async def test_a_slow_exit_code_read_on_one_pod_keeps_both_pods_rented_and_reads_the_other(context_factory):
    snapshot = _snapshot_with_pod(last_verifyx_download_speed=800.0)
    (executor,) = snapshot.executors.values()
    first = executor.pods[0]
    executor.pods.append(first.model_copy(update={"pod_id": SECOND_POD_ID, "container_name": f"pod_{SECOND_POD_ID}"}))
    ctx = _scored_ctx(lambda **kw: context_factory(ssh=_TwoPodHost(), **kw), rented_data=snapshot)
    with (
        patch(f"{RENTED_MACHINE}.task_seconds_left", return_value=45.0),
        patch(f"{RENTED_MACHINE}._restore_missing_volume_mount", AsyncMock(return_value=True)),
    ):
        result = await TenantEnforcementCheck().run(ctx)
    states = {s.pod_id: s for s in result.updates["state"].pod_states}
    assert result.updates["rented"] is True
    assert {p: s.container_state.value for p, s in states.items()} == {first.pod_id: "running", SECOND_POD_ID: "running"}
    assert (states[first.pod_id].start_command_exit_code, states[SECOND_POD_ID].start_command_exit_code) == (None, 0)
    assert (states[first.pod_id].container_id, states[SECOND_POD_ID].container_id) == (None, "fastcid")


@pytest.mark.asyncio
async def test_an_unanswered_exit_code_read_keeps_the_running_verdict(context_factory):
    # review lio#2768: a slow optional read must not turn a healthy pod's cycle into an unreachable node
    plain = await _cycle(context_factory, AsyncMock(return_value=None))
    (state,) = plain.updates["state"].pod_states
    assert (state.container_state.value, state.start_command_exit_code, state.container_id) == ("running", None, None)
    assert plain.updates["rented"] is True
