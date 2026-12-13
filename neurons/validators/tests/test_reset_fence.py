"""DAH-7508: a kept GPU reset run's host steps are fenced by a per-pod epoch, run here in a real shell with flock."""

import subprocess
import threading
import time
from unittest.mock import AsyncMock, Mock

import pytest
from services import reset_fence
from services.reset_fence import (
    FENCE_REFUSED_EXIT,
    RESET_FENCE,
    FencedSSHConnection,
    ResetFence,
    ResetFenceRefused,
    fenced_command,
    raise_fence_command,
    raise_host_fence,
)

POD = "container_1f2e"


@pytest.fixture(autouse=True)
def host_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(reset_fence, "_EPOCH_DIR", str(tmp_path / "epochs"))
    monkeypatch.setattr(reset_fence, "_LOCK_DIR", str(tmp_path))


def _sh(command: str) -> subprocess.CompletedProcess:
    return subprocess.run(["sh", "-c", command], capture_output=True, text=True, timeout=30)


def _step(epoch: int, command: str) -> subprocess.CompletedProcess:
    return _sh(fenced_command(ResetFence(POD, epoch), command))


def _raise(epoch: int) -> int:
    return _sh(raise_fence_command(ResetFence(POD, epoch))).returncode


def test_a_step_of_the_current_run_runs():
    assert _raise(1) == 0

    step = _step(1, "echo ran")

    assert (step.returncode, step.stdout) == (0, "ran\n")


def test_a_step_of_a_reset_run_is_refused_once_a_newer_epoch_was_raised_on_the_host():
    assert _raise(1) == 0
    assert _raise(2) == 0  # the interrupted-run check

    step = _step(1, "echo ran")

    assert (step.returncode, step.stdout) == (FENCE_REFUSED_EXIT, "")


def test_the_docker_channel_of_a_fenced_out_run_never_reaches_the_daemon():
    assert _raise(1) == 0
    assert _raise(2) == 0

    channel = _step(1, "echo dial-stdio opened")

    assert (channel.returncode, channel.stdout) == (FENCE_REFUSED_EXIT, "")


def test_a_fenced_out_run_cannot_raise_the_host_back_to_its_epoch():
    assert _raise(2) == 0

    assert _raise(1) == FENCE_REFUSED_EXIT
    assert _step(2, "true").returncode == 0


def test_the_check_raises_only_once_a_step_in_flight_has_ended(tmp_path):
    assert _raise(1) == 0
    done = tmp_path / "done"
    step = threading.Thread(target=_step, args=(1, f"sleep 1; touch {done}"))
    step.start()
    time.sleep(0.3)

    assert _raise(2) == 0

    assert done.exists()  # the exclusive take waited for the step's shared lock
    step.join()


def test_a_step_keeps_the_fence_lock_when_the_command_opens_its_own_lock_on_fd_9(tmp_path):
    assert _raise(1) == 0
    done = tmp_path / "done"
    step = threading.Thread(target=_step, args=(1, f"exec 9>>{tmp_path}/other; sleep 1; touch {done}"))
    step.start()
    time.sleep(0.3)

    assert _raise(2) == 0

    assert done.exists()
    step.join()


def test_an_unreadable_host_epoch_refuses_the_step(tmp_path):
    assert _raise(1) == 0
    (tmp_path / "epochs" / POD).write_text("garbage\n")

    assert _step(1, "echo ran").returncode == FENCE_REFUSED_EXIT


@pytest.mark.asyncio
async def test_a_fenced_connection_wraps_every_command_and_refuses_a_channel_without_one():
    conn = Mock(run=AsyncMock(), create_process=Mock())
    fenced = FencedSSHConnection(conn, ResetFence(POD, 3))

    await fenced.run("docker stop c", check=False)
    fenced.create_process(command="cat")

    assert conn.run.await_args.args[0] == fenced_command(ResetFence(POD, 3), "docker stop c")
    assert conn.create_process.call_args.kwargs["command"] == fenced_command(ResetFence(POD, 3), "cat")
    with pytest.raises(ResetFenceRefused):
        fenced.start_sftp_client()
    with pytest.raises(ResetFenceRefused):
        fenced.open_connection("127.0.0.1", 8000)


@pytest.mark.asyncio
async def test_a_run_under_a_fence_refuses_a_connection_that_is_not_fenced():
    token = RESET_FENCE.set(ResetFence(POD, 1))
    try:
        with pytest.raises(ResetFenceRefused):
            await raise_host_fence(Mock())
    finally:
        RESET_FENCE.reset(token)


@pytest.mark.asyncio
async def test_a_raise_the_host_refuses_raises():
    conn = Mock(run=AsyncMock(return_value=Mock(exit_status=FENCE_REFUSED_EXIT)))
    token = RESET_FENCE.set(ResetFence(POD, 1))
    try:
        with pytest.raises(ResetFenceRefused):
            await raise_host_fence(FencedSSHConnection(conn, ResetFence(POD, 1)))
    finally:
        RESET_FENCE.reset(token)

    assert conn.run.await_args.args[0] == raise_fence_command(ResetFence(POD, 1))  # on the bare connection
