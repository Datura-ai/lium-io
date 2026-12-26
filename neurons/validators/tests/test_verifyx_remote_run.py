"""A never-measured node is judged on its one VerifyX sample, and the remote run behind a sample: its scratch dir,
its cleanup after a cut, and the reaping of a run whose cleanup failed."""

import asyncio
import os
import shutil
import signal
import stat
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from redis.exceptions import TimeoutError as RedisTimeoutError

from neurons.validators.src.services.task.checks import verifyx as verifyx_check
from neurons.validators.src.services.task.checks.verifyx import VerifyXCheck
from neurons.validators.src.services.task.messages import VerifyXMessages as Msg
from neurons.validators.src.services.redis_service import (
    PENDING_PODS_PREFIX,
    VERIFYX_STALE_RUNS_TTL_SECONDS,
    RedisService,
    create_started_at_key,
    verifyx_stale_runs_key,
)
from neurons.validators.src.services import verifyx_validation_service
from neurons.validators.src.services.verifyx_validation_service import (
    VerifyXValidationService,
)
from protocol.vc_protocol.compute_requests import NetworkEMA, RentedExecutorsResponse

from services import executor_payload
from tests.helpers import FakeRedis, build_context_config, build_services, build_state
from tests.test_verifyx_check import MockVerifyXResponse

EXECUTOR = "executor-123"  # tests.helpers.default_executor().uuid


def _probe(download: float | None, *, success: bool = True, upload: float | None = 40.0) -> MockVerifyXResponse:
    network = {} if download is None else {"download_speed": download, "upload_speed": upload}
    return MockVerifyXResponse(
        data={
            "success": success,
            "ram": {"total": 64},
            "hard_disk": {"total": 1000, "utilization": 50.0, "free": 500 * 1024 * 1024},
            "network": network,
        },
    )


class _ProbeSequence:
    """Returns the queued responses in order and counts the calls."""

    def __init__(self, *responses: MockVerifyXResponse):
        self._responses = list(responses)
        self.calls = 0

    async def validate_verifyx_and_process_job(
        self, *, shell, executor_info, default_extra, machine_spec, run_dir=None, deadline_monotonic=None
    ):
        self.calls += 1
        self.run_dir = run_dir
        return self._responses.pop(0)


def _never_measured() -> RentedExecutorsResponse:
    return RentedExecutorsResponse(executors={}, banned_guids=[], network_ema={})


def _known(download: float) -> RentedExecutorsResponse:
    return RentedExecutorsResponse(
        executors={},
        banned_guids=[],
        network_ema={EXECUTOR: NetworkEMA(ema_verifyx_download_speed=download, ema_verifyx_upload_speed=50.0)},
    )


def _ctx(context_factory, service, rented_data):
    return context_factory(
        services=build_services(verifyx=service),
        config=build_context_config(),
        state=build_state(specs={"gpu": {"count": 1}}, rented_data=rented_data),
    )


@pytest.mark.asyncio
async def test_a_never_measured_node_below_the_gate_fails_after_one_run(context_factory):
    service = _ProbeSequence(_probe(59.9), _probe(760.0))

    result = await VerifyXCheck().run(_ctx(context_factory, service, _never_measured()))

    assert service.calls == 1
    assert result.passed is False
    assert result.event.reason_code == Msg.VERIFY_FAILED_NETWORK_SPEED_TOO_SLOW.reason


@pytest.mark.asyncio
async def test_the_next_cycle_without_a_stored_average_passes_on_a_good_sample(context_factory):
    service = _ProbeSequence(_probe(59.9), _probe(760.0))
    ctx = _ctx(context_factory, service, _never_measured())
    assert (await VerifyXCheck().run(ctx)).passed is False

    result = await VerifyXCheck().run(ctx)  # the same node and Redis; the backend still sends no average

    assert service.calls == 2
    assert result.passed is True
    assert result.updates["state"].specs["network"]["ema_verifyx_download_speed"] == pytest.approx(760.0)


class _LocalShell:
    """Runs the 'SSH' commands in a local bash, in `home` (the login dir)."""

    def __init__(self, home):
        self.ssh_client = self
        self.home = home

    async def run(self, command, timeout=None):
        proc = await asyncio.create_subprocess_shell(
            command, cwd=self.home, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        out, err = await asyncio.wait_for(proc.communicate(), timeout)
        return SimpleNamespace(stdout=out.decode(), stderr=err.decode(), exit_status=proc.returncode)


def _fake_python(tmp_path, body: str, monkeypatch):
    # the interpreter the validator names (services.executor_payload), never the executor's python_path
    path = tmp_path / "python"
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(executor_payload, "EXECUTOR_PYTHON", str(path))
    return SimpleNamespace(python_path=str(path), root_dir=str(tmp_path / "app"))


@pytest.mark.asyncio
async def test_a_run_cleans_its_scratch_dir_and_keeps_its_exit_status(tmp_path, monkeypatch):
    executor = _fake_python(tmp_path, "touch temp_1.dat; echo answer; exit 3", monkeypatch)
    service = VerifyXValidationService()
    command = service._verifyx_command(executor, SimpleNamespace(seed=1, cipher_text="c"), "lib", ".vx-run")

    capture = await service._run_ssh_command(_LocalShell(tmp_path), command)

    assert (capture.stdout.strip(), capture.exit_status) == ("answer", 3)
    assert not (tmp_path / ".vx-run").exists()


@pytest.mark.asyncio
async def test_killing_a_cut_off_run_during_the_disk_test_spares_other_processes(tmp_path, monkeypatch):
    # the disk test writes ./temp_<ts>.dat and removes it only when it finishes; SIGKILL skips that
    executor = _fake_python(tmp_path, "touch temp_1.dat; exec sleep 60", monkeypatch)
    service = VerifyXValidationService()
    shell = _LocalShell(tmp_path)
    # the same command line in another container (the executor shares the host PID namespace)
    decoy = await asyncio.create_subprocess_exec(
        executor.python_path, f"{executor.root_dir}/src/verifyx_executor.py", "--seed", "1", cwd=tmp_path
    )
    command = service._verifyx_command(executor, SimpleNamespace(seed=1, cipher_text="c"), "lib", ".vx-run")
    run = asyncio.create_task(service._run_ssh_command(shell, command))
    while not (tmp_path / ".vx-run" / "temp_1.dat").exists() or not (tmp_path / ".vx-run" / "pid").exists():
        await asyncio.sleep(0.05)
    pid = int((tmp_path / ".vx-run" / "pid").read_text())

    await service.kill_remote_verifyx(shell, ".vx-run", {})

    capture = await asyncio.wait_for(run, 10)
    assert capture.exit_status == 137
    assert not (tmp_path / ".vx-run").exists()
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert decoy.returncode is None
    decoy.kill()
    await decoy.wait()


@pytest.mark.asyncio
async def test_a_cleanup_that_lands_before_the_run_recorded_its_pid_still_stops_the_run(tmp_path, monkeypatch):
    # the cut can land while the wrapper is still installing: the cleanup finds no pid, removes the dir and reports
    # the run gone, so the run that starts next must stop itself
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "base64"  # holds the install's last write until the cleanup has run
    stub.write_text(
        f"#!/bin/sh\n[ \"$1\" = -d ] && {{ touch {tmp_path}/installing; "
        f"while [ ! -e {tmp_path}/go ]; do sleep 0.02; done; }}\nexec {shutil.which('base64')} \"$@\"\n"
    )
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    executor = _fake_python(tmp_path, f"echo $$ > {tmp_path}/started; exec sleep 60", monkeypatch)
    service = VerifyXValidationService()
    shell = _LocalShell(tmp_path)
    command = service._verifyx_command(executor, SimpleNamespace(seed=1, cipher_text="c"), "lib", ".vx-run")
    run = asyncio.create_task(service._run_ssh_command(shell, command))
    for _ in range(200):
        if (tmp_path / "installing").exists():
            break
        await asyncio.sleep(0.05)
    else:
        pytest.fail("the run never reached its install")

    assert await service.kill_remote_verifyx(shell, ".vx-run", {}) is True
    (tmp_path / "go").touch()

    capture = await asyncio.wait_for(run, 10)
    assert capture.exit_status == 137
    assert not (tmp_path / ".vx-run").exists()
    if (tmp_path / "started").exists():
        with pytest.raises(ProcessLookupError):
            os.kill(int((tmp_path / "started").read_text()), 0)


def _stub(bin_dir, name: str, body: str) -> None:
    stub = bin_dir / name
    stub.write_text(f"#!/bin/sh\n{body}\n")
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)


@pytest.mark.asyncio
async def test_a_pid_recorded_after_the_cleanup_read_none_still_stops_the_run(tmp_path, monkeypatch):
    # Follow-up of lio#2546: the cleanup reads no pid, the run then records one, and a cleanup that removed the dir
    # after its read left that run going untracked until its remote deadline
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    wait = "i=0; while [ ! -e {f} ] && [ $i -lt 250 ]; do sleep 0.02; i=$((i+1)); done"
    # the install holds until the cleanup has read the pid file; that read then holds until the run recorded its pid
    _stub(bin_dir, "base64", f"[ \"$1\" = -d ] && {{ {wait.format(f=tmp_path / 'read')}; }}\nexec {shutil.which('base64')} \"$@\"")
    _stub(
        bin_dir,
        "cat",
        f"case \"$1\" in */pid) {shutil.which('cat')} \"$@\"; rc=$?; touch {tmp_path}/read; "
        f"{wait.format(f=tmp_path / 'recorded')}; exit $rc;; esac\nexec {shutil.which('cat')} \"$@\"",
    )
    _stub(
        bin_dir,
        "mv",
        f"[ \"$1\" = pid.new ] && {{ {shutil.which('mv')} \"$@\" || exit 1; touch {tmp_path}/recorded; exit 0; }}\n"
        f"exec {shutil.which('mv')} \"$@\"",
    )
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    executor = _fake_python(tmp_path, f"echo $$ > {tmp_path}/started; exec sleep 60", monkeypatch)
    service = VerifyXValidationService()
    shell = _LocalShell(tmp_path)
    command = service._verifyx_command(executor, SimpleNamespace(seed=1, cipher_text="c"), "lib", ".vx-run")
    run = asyncio.create_task(service._run_ssh_command(shell, command))
    while not (tmp_path / ".vx-run").exists():
        await asyncio.sleep(0.02)

    assert await service.kill_remote_verifyx(shell, ".vx-run", {}) is True

    capture = await asyncio.wait_for(run, 10)
    assert (tmp_path / "recorded").exists()
    assert capture.exit_status == 137
    assert not (tmp_path / ".vx-run").exists()
    if (tmp_path / "started").exists():
        with pytest.raises(ProcessLookupError):
            os.kill(int((tmp_path / "started").read_text()), 0)


@pytest.mark.asyncio
async def test_a_cleanup_before_the_run_made_its_dir_keeps_the_run_from_starting(tmp_path, monkeypatch):
    # Follow-up of lio#2546: a cleanup that lands before the wrapper's mkdir used to remove nothing and report the run
    # gone, and the run then started with only its remote deadline as a backstop
    executor = _fake_python(tmp_path, f"touch {tmp_path}/started", monkeypatch)
    service = VerifyXValidationService()
    shell = _LocalShell(tmp_path)
    command = service._verifyx_command(executor, SimpleNamespace(seed=1, cipher_text="c"), "lib", ".vx-run")

    assert await service.kill_remote_verifyx(shell, ".vx-run", {}) is True
    capture = await service._run_ssh_command(shell, command)

    assert capture.exit_status == 1
    assert not (tmp_path / "started").exists()


@pytest.mark.asyncio
async def test_a_gone_mark_no_run_took_is_cleared_after_30_minutes(tmp_path):
    for name, age in ((".verifyx-old", 3600), (".verifyx-new", 60)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "gone").touch()
        then = time.time() - age
        os.utime(tmp_path / name / "gone", (then, then))

    assert await VerifyXValidationService().kill_remote_verifyx(_LocalShell(tmp_path), ".verifyx-cut", {}) is True

    assert not (tmp_path / ".verifyx-old").exists()
    assert (tmp_path / ".verifyx-new" / "gone").exists()


@pytest.mark.asyncio
async def test_a_run_that_cannot_record_its_pid_stops_even_if_its_group_appears_between_the_two_signals(
    tmp_path, monkeypatch
):
    # the record fails (a full disk after the install) before the watchdog made its process group: a group signal
    # first misses, the watchdog then makes the group and starts the run, and a leader-only signal would leave the run
    # going without its deadline. The leader goes first, so it never gets to start one.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "base64"  # the install runs in the run's dir: its pid record cannot be written there
    stub.write_text(f"#!/bin/sh\n[ \"$1\" = -d ] && mkdir -p pid.new\nexec {shutil.which('base64')} \"$@\"\n")
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    child = tmp_path / "child"
    watchdog = (
        "import os, subprocess; os.setpgid(0, 0); "
        "p = subprocess.Popen(['sleep', '60'], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, "
        "stderr=subprocess.DEVNULL); "
        f"open({str(child)!r}, 'w').write(str(p.pid)); p.wait()"
    )
    # stands in for the watchdog: it makes its group and starts the run only once `go` exists
    executor = _fake_python(
        tmp_path,
        f"while [ ! -e {tmp_path}/go ]; do sleep 0.02; done; exec {sys.executable} -c \"{watchdog}\"",
        monkeypatch,
    )
    # the shell's kill, with the group made and the run started between its two signals
    between = (
        "kill() { shift; n=0; for a in \"$@\"; do "
        f"if [ $n = 1 ]; then touch {tmp_path}/go; i=0; "
        f"while [ ! -e {child} ] && [ $i -lt 50 ]; do sleep 0.02; i=$((i+1)); done; fi; "
        "n=1; command kill -KILL $a; done; }; "
    )
    service = VerifyXValidationService()
    command = service._verifyx_command(executor, SimpleNamespace(seed=1, cipher_text="c"), "lib", ".vx-run")

    capture = await asyncio.wait_for(service._run_ssh_command(_LocalShell(tmp_path), between + command), 10)

    assert capture.exit_status == 137
    if child.exists():
        pid = int(child.read_text())
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            pass
        else:
            os.kill(pid, signal.SIGKILL)
            pytest.fail("the run kept going without its watchdog")


class _StalledChannelShell:
    """An SSH channel that never opens: run() ignores its own timeout, as AsyncSSH does before create_process returns."""

    def __init__(self):
        self.ssh_client = self

    async def run(self, command, timeout=None):
        await asyncio.Event().wait()


@pytest.mark.asyncio
async def test_the_cleanup_of_a_cut_off_run_is_bounded_when_the_channel_stalls(monkeypatch):
    monkeypatch.setattr(verifyx_validation_service, "VERIFYX_KILL_TIMEOUT_SECONDS", 0.05)

    assert (
        await asyncio.wait_for(
            VerifyXValidationService().kill_remote_verifyx(_StalledChannelShell(), ".vx-run", {}), 2
        )
        is False
    )


class _FlakyCleanupShell(_LocalShell):
    """A local shell on which the cleanup channel stalls while `stalled` is set."""

    stalled = True

    async def run(self, command, timeout=None):
        if self.stalled and command.startswith("find . -maxdepth 2"):
            await asyncio.Event().wait()
        return await super().run(command, timeout)


class _HungService(VerifyXValidationService):
    """The first call really starts the remote run (which hangs); later ones answer from `then`."""

    def __init__(self, executor, *then):
        super().__init__()
        self.executor, self.then = executor, list(then)
        self.run_dirs = []

    async def validate_verifyx_and_process_job(
        self, *, shell, executor_info, default_extra, machine_spec, run_dir=None, deadline_monotonic=None
    ):
        self.run_dirs.append(run_dir)
        if len(self.run_dirs) > 1:
            return self.then.pop(0)
        challenge = SimpleNamespace(seed=1, cipher_text="c")
        await self._run_ssh_command(shell, self._verifyx_command(self.executor, challenge, "lib", run_dir))


def _budget(monkeypatch, seconds):
    monkeypatch.setattr(verifyx_check, "MIN_RUN_SECONDS", 0)
    monkeypatch.setattr(verifyx_check, "SCORING_MARGIN_SECONDS", 0)
    monkeypatch.setattr(verifyx_check, "task_seconds_left", lambda ctx: seconds)


@pytest.mark.asyncio
async def test_a_cut_off_run_whose_cleanup_timed_out_is_reaped_on_the_next_run(
    context_factory, monkeypatch, tmp_path
):
    # PR review, 3 Nov: a cleanup channel that never opened left the cut-off run alive and forgotten
    _budget(monkeypatch, 1.0)
    monkeypatch.setattr(verifyx_validation_service, "VERIFYX_KILL_TIMEOUT_SECONDS", 0.2)
    executor = _fake_python(tmp_path, "touch temp_1.dat; exec sleep 60", monkeypatch)
    service = _HungService(executor, _probe(900.0))
    shell = _FlakyCleanupShell(tmp_path)
    ctx = context_factory(
        services=build_services(verifyx=service, shell=shell),
        config=build_context_config(),
        state=build_state(specs={"gpu": {"count": 1}}, rented_data=_never_measured()),
    )

    result = await VerifyXCheck().run(ctx)

    assert result.event.reason_code == Msg.NO_TASK_TIME.reason
    run_dir = tmp_path / service.run_dirs[0]
    # the 1 s cut can land before a loaded host got the run to its disk test; it gets there, as nothing kills it
    for _ in range(200):
        if (run_dir / "pid").exists() and (run_dir / "temp_1.dat").exists():
            break
        await asyncio.sleep(0.05)
    pid = int((run_dir / "pid").read_text())
    os.kill(pid, 0)  # the cut-off run lives on: its cleanup never reached the node
    assert (run_dir / "temp_1.dat").exists()

    shell.stalled = False  # the node is reachable again on the next cycle
    _budget(monkeypatch, 900.0)
    await VerifyXCheck().run(ctx)

    for _ in range(100):  # the killed run's wrapper shell exits and is reaped by the local bash
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        await asyncio.sleep(0.05)
    else:
        pytest.fail("the old run is still alive")
    assert not run_dir.exists()
    assert await ctx.services.redis.hgetall(
        verifyx_stale_runs_key(ctx.miner_hotkey, ctx.executor.uuid)
    ) == {}


@pytest.mark.asyncio
async def test_a_stalled_stale_run_save_does_not_cost_the_result(context_factory, monkeypatch):
    # PR review, 3 Nov: HSET/EXPIRE behind a busy Redis lock ran past the cycle margin
    _budget(monkeypatch, 0.05)
    monkeypatch.setattr(verifyx_check, "STALE_RUN_SAVE_TIMEOUT_SECONDS", 0.01)

    async def hang(*_args, **_kwargs):
        await asyncio.Event().wait()

    service = SimpleNamespace(
        validate_verifyx_and_process_job=hang, kill_remote_verifyx=AsyncMock(return_value=False)
    )
    ctx = _ctx(context_factory, service, _never_measured())
    ctx.services.redis.hset = AsyncMock(side_effect=hang)

    result = await asyncio.wait_for(VerifyXCheck().run(ctx), 1.0)

    ctx.services.redis.hset.assert_awaited_once()
    assert result.event.reason_code == Msg.NO_TASK_TIME.reason


@pytest.mark.asyncio
async def test_reaping_stale_runs_is_bounded_per_cycle(context_factory, monkeypatch):
    # PR review, 3 Nov: a node stalling every cleanup must not grow the next cycle's reaping work
    service = _ProbeSequence(_probe(900.0))
    service.kill_remote_verifyx = AsyncMock(return_value=False)
    ctx = _ctx(context_factory, service, _known(900.0))
    key = verifyx_stale_runs_key(ctx.miner_hotkey, ctx.executor.uuid)
    now = time.time()
    for i in range(10):
        await ctx.services.redis.hset(key, f".verifyx-{i}", str(now - i))
    await ctx.services.redis.hset(key, ".verifyx-old", str(now - VERIFYX_STALE_RUNS_TTL_SECONDS - 1))

    await VerifyXCheck().run(ctx)

    tried = [c.args[1] for c in service.kill_remote_verifyx.await_args_list]
    assert tried == [".verifyx-0", ".verifyx-1"]  # newest first, capped
    left = {k.decode() for k in await ctx.services.redis.hgetall(key)}
    assert left == {f".verifyx-{i}" for i in range(verifyx_check.STALE_RUNS_KEPT)}


class _PendingRedis(FakeRedis):
    get_pending_pods = RedisService.get_pending_pods
    add_pending_pod = RedisService.add_pending_pod
    remove_pending_pod = RedisService.remove_pending_pod
    _remove_unacked_container_created_unless = RedisService._remove_unacked_container_created_unless
    renting_in_progress = RedisService.renting_in_progress

    async def release_pending_pod_ports(self, executor_id, pod_id, lead=None):  # no port claims in this fake
        pass


@pytest.mark.asyncio
async def test_a_failed_create_stamp_write_leaves_no_pending_pod_marker():
    # PR review, 3 Nov: the marker and its stamp were two writes; the stamp failing left a gpu_reset marker behind
    redis = _PendingRedis()
    redis.fail_next_set_of.add(create_started_at_key("miner", EXECUTOR))

    with pytest.raises(RedisTimeoutError):
        await redis.add_pending_pod("miner", EXECUTOR, "pod-1")

    assert redis.hashes.get(PENDING_PODS_PREFIX, {}) == {}
    assert await redis.get_pending_pods("miner", EXECUTOR) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["gpu_reset", "gpu_clocks"])
async def test_a_gpu_operation_marker_leaves_no_create_stamp(kind):
    # PR review, 5 Nov: a GPU reset or clock operation is no rental create
    redis = _PendingRedis()
    await redis.add_pending_pod("miner", EXECUTOR, "pod-1", kind=kind)

    assert [p["kind"] for p in await redis.get_pending_pods("miner", EXECUTOR)] == [kind]
    assert await redis.get(create_started_at_key("miner", EXECUTOR)) is None
