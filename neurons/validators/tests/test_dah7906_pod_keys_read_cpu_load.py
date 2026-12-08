"""DAH-7906: a renter's own CPU load slowing the in-pod keys read is keys unknown, not the node unreachable."""
import asyncio
import os
import time
from types import SimpleNamespace

import pytest
from neurons.validators.src.services.task.checks.rented_machine import (
    FOREIGN_POD_KEY_BODIES,
    POD_KEYS_READ_TIMEOUT_SECONDS,
    PodRunningAndAuthorizedKeys,
    _check_pod_running_and_read_authorized_keys,
)

from tests.test_gpu_usage_check import _scored_ctx, _snapshot_with_pod
from tests.test_rented_pod_restarting_verdict import _rented_cycle


class BusyPodSSH:
    """The host answers; the exec inside the pod is held up until the host-side bound ends it (exit 124)."""

    def __init__(self):
        self.commands = []

    async def run(self, command):
        self.commands.append(command)
        if "docker ps" in command:
            return SimpleNamespace(stdout="cid", stderr="", exit_status=0)
        if "docker inspect" in command:
            return SimpleNamespace(stdout="false\n", stderr="", exit_status=0)
        if command.startswith(f"timeout -k 5 {POD_KEYS_READ_TIMEOUT_SECONDS} "):
            return SimpleNamespace(stdout="", stderr="", exit_status=124)
        raise TimeoutError("unbounded in-pod read held up by the pod's CPU load")


@pytest.mark.asyncio
async def test_a_keys_read_the_pods_load_holds_up_is_bounded_on_the_host_and_reads_as_unknown():
    ssh = BusyPodSSH()
    result = await _check_pod_running_and_read_authorized_keys(ssh, "pod_x")
    assert (result.running, result.authorized_keys, result.restarting) == (True, None, False)
    assert any("cat /root/.ssh/authorized_keys" in c and c.startswith("timeout ") for c in ssh.commands)


class HostBoundSSH:
    """Like the review's FIFO: the in-pod read is held until the host's `timeout` ends it after its own bound."""

    def __init__(self, exit_status=124):
        self.commands = []
        self.exit_status = exit_status

    async def run(self, command):
        self.commands.append(command)
        if "docker ps" in command:
            return SimpleNamespace(stdout="cid", stderr="", exit_status=0)
        if command.startswith("timeout -k 5 "):
            await asyncio.sleep(int(command.split()[3]))
            return SimpleNamespace(stdout="", stderr="", exit_status=self.exit_status)
        return SimpleNamespace(stdout="false\n", stderr="", exit_status=0)


@pytest.mark.asyncio
async def test_the_host_bound_ends_before_the_callers_deadline_so_a_held_read_is_never_cancelled():
    # review on #2675: with ~14 s of the caller's bound left, the 20 s host bound lost to the caller's cancel and the
    # node read as unreachable while the SSH session still answered
    ssh = HostBoundSSH()
    deadline = asyncio.get_running_loop().time() + 9.5
    async with asyncio.timeout_at(deadline):
        result = await _check_pod_running_and_read_authorized_keys(ssh, "pod_x", deadline=deadline)
    assert (result.running, result.authorized_keys) == (True, None)
    assert ssh.commands[1].startswith("timeout -k 5 1 ")


@pytest.mark.asyncio
async def test_no_keys_read_starts_when_it_could_not_end_before_the_callers_deadline():
    ssh = HostBoundSSH()
    deadline = asyncio.get_running_loop().time() + 5
    result = await _check_pod_running_and_read_authorized_keys(ssh, "pod_x", deadline=deadline)
    assert (result.running, result.authorized_keys) == (True, None)
    assert not any("authorized_keys" in c for c in ssh.commands)


@pytest.mark.asyncio
async def test_a_read_the_host_bound_had_to_kill_is_unknown_not_missing_keys():
    ssh = HostBoundSSH(exit_status=137)
    deadline = asyncio.get_running_loop().time() + 9.5
    result = await _check_pod_running_and_read_authorized_keys(ssh, "pod_x", deadline=deadline)
    assert result.authorized_keys is None


@pytest.mark.asyncio
async def test_a_rented_node_whose_keys_read_was_unknown_keeps_a_running_pods_verdict(context_factory):
    unknown_ctx = _scored_ctx(context_factory, rented_data=_snapshot_with_pod(last_verifyx_download_speed=800.0))
    plain_ctx = _scored_ctx(context_factory, rented_data=_snapshot_with_pod(last_verifyx_download_speed=800.0))

    unknown = await _rented_cycle(unknown_ctx, PodRunningAndAuthorizedKeys(running=True, authorized_keys=None))
    plain = await _rented_cycle(plain_ctx, PodRunningAndAuthorizedKeys(running=True, authorized_keys=[]))

    assert (unknown.passed, unknown.halt, unknown.updates["rented"]) == (plain.passed, plain.halt, True)
    assert unknown.event.reason_code == plain.event.reason_code
    assert unknown.event.reason_code != "EXECUTOR_TRANSPORT_UNREACHABLE"


FOREIGN = f"ssh-ed25519 {FOREIGN_POD_KEY_BODIES[0]} x"
RENTER = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIrenterkey renter@laptop"


class HeldStripSSH:
    """Review 6235306640: the read answers at once, then the foreign-key strip is held inside the pod."""

    def __init__(self, read_seconds=0.0):
        self.commands = []
        self.read_seconds = read_seconds

    async def run(self, command):
        self.commands.append(command)
        if "docker ps" in command:
            return SimpleNamespace(stdout="cid", stderr="", exit_status=0)
        if "grep -vF" in command:
            if not command.startswith("timeout -k 5 "):
                await asyncio.sleep(3600)  # unbounded: only the caller's cancel would end it
            await asyncio.sleep(int(command.split()[3]))
            return SimpleNamespace(stdout="", stderr="", exit_status=124)
        await asyncio.sleep(self.read_seconds)
        return SimpleNamespace(stdout=f"{RENTER}\n{FOREIGN}", stderr="", exit_status=0)


@pytest.mark.asyncio
async def test_a_held_foreign_key_strip_ends_on_the_host_before_the_callers_deadline():
    ssh = HeldStripSSH()
    deadline = asyncio.get_running_loop().time() + 9.5
    async with asyncio.timeout_at(deadline):
        result = await _check_pod_running_and_read_authorized_keys(ssh, "pod_x", deadline=deadline)
    # the strip failed for now and is retried on the next read; the keys stay as read, no transport error
    assert (result.running, result.authorized_keys) == (True, [RENTER, FOREIGN])
    assert next(c for c in ssh.commands if "grep -vF" in c).startswith("timeout -k 5 1 ")


@pytest.mark.asyncio
async def test_no_strip_starts_when_it_could_not_end_before_the_callers_deadline():
    ssh = HeldStripSSH(read_seconds=0.6)
    deadline = asyncio.get_running_loop().time() + 9.5
    async with asyncio.timeout_at(deadline):
        result = await _check_pod_running_and_read_authorized_keys(ssh, "pod_x", deadline=deadline)
    assert result.authorized_keys == [RENTER, FOREIGN]
    assert not any("grep -vF" in c for c in ssh.commands)


class QuickSSH:
    """Every command answers at once; the pod lists the renter's key and a foreign one."""

    def __init__(self):
        self.commands = []

    async def run(self, command):
        self.commands.append(command)
        if "docker ps" in command:
            return SimpleNamespace(stdout="cid", stderr="", exit_status=0)
        return SimpleNamespace(stdout=f"{RENTER}\n{FOREIGN}", stderr="", exit_status=0)


def _strip_command():
    ssh = QuickSSH()
    asyncio.run(_check_pod_running_and_read_authorized_keys(ssh, "pod_x", deadline=None))
    return next(c for c in ssh.commands if "grep -vF" in c)


def _run_strip_script_locally(tmp_path, write_by_offset):
    """The strip's host command, with docker exec replaced by a local `env` + `sh -c` over a temp keys file."""
    import shlex
    import subprocess

    command = _strip_command()
    script = shlex.split(command)[-1].replace("/root/.ssh", str(tmp_path))
    keys = tmp_path / "authorized_keys"
    keys.write_text(f"{RENTER}\n{FOREIGN}\n")
    env = {**os.environ, "LIUM_KEYS_WRITE_BY": str(int(time.time()) + write_by_offset)}
    subprocess.run(["sh", "-c", script], env=env, timeout=30)
    return keys.read_text()


def test_the_strip_writes_only_before_the_hosts_own_bound_ends(tmp_path):
    """DAH-7906 QA scenario 1: the host's `timeout` ended the exec client while the held filter in the pod later
    rewrote the keys file. The host stamps its own write-by time into the exec; past it the script writes nothing."""
    assert _run_strip_script_locally(tmp_path, write_by_offset=60) == f"{RENTER}\n"
    assert _run_strip_script_locally(tmp_path, write_by_offset=-1) == f"{RENTER}\n{FOREIGN}\n"


def test_the_write_by_time_is_set_by_the_host_shell_before_the_exec():
    command = _strip_command()
    bound = POD_KEYS_READ_TIMEOUT_SECONDS
    assert command.startswith(
        f"timeout -k 5 {bound} /usr/bin/docker exec -u 0 -i -e LIUM_KEYS_WRITE_BY=$(($(date +%s)+{bound}-1)) "
    )
