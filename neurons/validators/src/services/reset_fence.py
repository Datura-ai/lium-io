"""DAH-7508: a kept GPU reset run's host steps are fenced on the host by a per-pod epoch.

Every kept run takes a fresh epoch from Redis while it still holds its claim and the lead, and raises the host's
epoch file to it before its first step. Each later SSH command and each Docker API channel of that run is wrapped:
under the pod's fence lock (held shared for the step's whole life) it is refused once the file shows a newer epoch.
The check of an interrupted run raises the file to its own, newer epoch under the lock taken exclusively, so it waits
for every step still in flight, and no step of the old run can start after it. The epoch counter in Redis is never
deleted or reset: a lower epoch would be refused on that pod for good.
"""

import hashlib
import re
import shlex
from contextvars import ContextVar
from dataclasses import dataclass

FENCE_REFUSED_EXIT = 86
_EPOCH_DIR = "/var/lib/lium-gpu-reset-fence"  # survives a host reboot: a thawed run stays fenced across it
_LOCK_DIR = "/run/lock"
_RAISE_WAIT_SECONDS = 60
_SAFE_KEY = re.compile(r"[A-Za-z0-9_.-]{1,100}")


class ResetFenceRefused(Exception):
    """The host refused a step: a newer reset run (or its check) holds the pod."""


@dataclass(frozen=True)
class ResetFence:
    pod_key: str
    epoch: int


# set for a kept run's task (and the tasks and Docker threads it starts): node_ssh_connect and the Docker SSH adapter
# wrap every command and channel they open under it
RESET_FENCE: ContextVar[ResetFence | None] = ContextVar("reset_fence", default=None)


def fence_epoch_key(miner_hotkey: str, executor_id: str, container_name: str) -> str:
    return f"gpu_reset_fence_epoch:{miner_hotkey}:{executor_id}:{container_name}"


def _paths(pod_key: str) -> tuple[str, str]:
    name = pod_key if _SAFE_KEY.fullmatch(pod_key) else hashlib.sha256(pod_key.encode()).hexdigest()
    return f"{_EPOCH_DIR}/{name}", f"{_LOCK_DIR}/lium-gpu-reset-fence.{name}"


def _check(epoch_file: str, epoch: int) -> str:
    # an unreadable or non-numeric file fails the test, so the step is refused
    return (
        f'e=$(cat {epoch_file} 2>/dev/null || echo 0); '
        f'[ "$e" -le {epoch} ] || {{ echo "a newer GPU reset run holds this pod" >&2; exit {FENCE_REFUSED_EXIT}; }}; '
    )


def fenced_command(fence: ResetFence, command: str) -> str:
    """``command`` run only while no newer epoch than the fence's was seen for the pod, holding the pod's fence lock
    shared until it ends (its own processes inherit the lock)."""
    epoch_file, lock = _paths(fence.pod_key)
    return (
        f"command -v flock >/dev/null 2>&1 || exit {FENCE_REFUSED_EXIT}; "
        # fd 7: the host lock scripts a step may run use 8 and 9, and reopening ours would drop the lock
        f"exec 7>>{lock} && flock -s 7 || exit {FENCE_REFUSED_EXIT}; "
        + _check(epoch_file, fence.epoch)
        + f"exec /bin/sh -c {shlex.quote(command)}"
    )


def raise_fence_command(fence: ResetFence) -> str:
    """Raises the pod's host epoch to the fence's under the lock taken exclusively (after every step in flight has
    ended); exits FENCE_REFUSED_EXIT when a newer epoch is already there or the lock cannot be taken."""
    epoch_file, lock = _paths(fence.pod_key)
    return (
        f"command -v flock >/dev/null 2>&1 || exit {FENCE_REFUSED_EXIT}; "
        f"mkdir -p {_EPOCH_DIR} && exec 7>>{lock} && flock -x -w {_RAISE_WAIT_SECONDS} 7 || exit {FENCE_REFUSED_EXIT}; "
        + _check(epoch_file, fence.epoch)
        + f"echo {fence.epoch} > {epoch_file}.$$ && mv -f {epoch_file}.$$ {epoch_file}"
    )


async def raise_host_fence(conn) -> None:
    """Under a fence: raises the host's epoch first, and refuses a connection that is not fenced."""
    if RESET_FENCE.get() is None:
        return
    if not isinstance(conn, FencedSSHConnection):
        raise ResetFenceRefused("a kept GPU reset run's connection is not fenced")
    await conn.raise_fence()


class FencedSSHConnection:
    """An asyncssh connection whose commands run fenced. A channel that carries no command (SFTP, a forwarded port)
    cannot be fenced on the host, so it is refused."""

    _UNFENCEABLE = frozenset(
        {
            "create_session",
            "open_session",
            "start_sftp_client",
            "create_connection",
            "open_connection",
            "forward_local_port",
            "forward_local_path",
            "forward_remote_port",
            "forward_socks",
        }
    )

    def __init__(self, conn, fence: ResetFence) -> None:
        self._conn, self._fence = conn, fence

    def _fenced(self, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        if "command" in kwargs:
            kwargs = {**kwargs, "command": fenced_command(self._fence, kwargs["command"])}
        elif args:
            args = (fenced_command(self._fence, args[0]), *args[1:])
        else:
            raise ResetFenceRefused("a kept GPU reset run opened an SSH session without a command")
        return args, kwargs

    def run(self, *args, **kwargs):
        args, kwargs = self._fenced(args, kwargs)
        return self._conn.run(*args, **kwargs)

    def create_process(self, *args, **kwargs):
        args, kwargs = self._fenced(args, kwargs)
        return self._conn.create_process(*args, **kwargs)

    def __getattr__(self, name: str):
        if name in self._UNFENCEABLE:
            raise ResetFenceRefused(f"a kept GPU reset run cannot use {name}: the host cannot fence it")
        return getattr(self._conn, name)

    async def raise_fence(self) -> None:
        """The first host step of a fenced run or check, on the bare connection (a wrapped one would hold the lock
        shared against its own exclusive take)."""
        result = await self._conn.run(raise_fence_command(self._fence))
        if result.exit_status != 0:
            raise ResetFenceRefused(f"the host refused GPU reset epoch {self._fence.epoch}: a newer run holds the pod")

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return await self._conn.__aexit__(*exc)
