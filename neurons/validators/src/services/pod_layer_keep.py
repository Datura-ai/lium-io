"""The validator's side of the layer helper (miner_jobs/pod_layer_swap.py): a recreate that keeps the pod's files (DAH-8672)."""

import asyncio
import json
import logging
import shlex
from collections.abc import Callable
from contextlib import AsyncExitStack, suppress
from functools import cache
from typing import Any

import asyncssh

from services.executor_payload import EXECUTOR_PYTHON, MINER_JOBS
from services.rental_docker_sdk import ContainerCreateRefused, RentalDockerOperationError

logger = logging.getLogger(__name__)

# the helper's own limit for a stop or a start is 30 min, then up to 30 min of waiting for Sysbox; it answers by then
LAYER_STEP_TIMEOUT_SECONDS = 3700
# the pod's own start after a failed recreate gets what the helper gives the replacement's (its FILES_TIMEOUT)
LAYER_START_TIMEOUT_SECONDS = 1800
# a start or remount of the pod holds the lock shared and is over by then
LAYER_LOCK_WAIT_SECONDS = 60
SWAP_JOURNALS_DIR = "/proc/1/root/var/lib/lium-pod-layer-swap"


class LayerNotKept(ContainerCreateRefused):
    """The helper refused or failed a step of a recreate that must keep the pod's files. ``retry``: the reason can go
    away by itself."""

    def __init__(self, reason: str, detail: str = "", retry: bool = True):
        super().__init__(f"the pod's files could not be kept: {reason}{f' ({detail})' if detail else ''}")
        self.reason, self.retry = reason, retry


@cache
def _helper_programs() -> tuple[str, str]:
    from services.task.checks.sysbox_layer_reset import PROGRAM_HEREDOC, setup_script  # imports docker_service

    script = setup_script()
    if script is None:
        raise LayerNotKept("owner_repair_missing")
    return (MINER_JOBS / "pod_layer_swap.py").read_text(), PROGRAM_HEREDOC.search(script[0]).group(1)


def journal_check_command(pod_id: str) -> str:
    return f"if [ -e {shlex.quote(f'{SWAP_JOURNALS_DIR}/{pod_id}.json')} ]; then echo unfinished; fi"


def _helper_command(pod_id: str, first: str, lock_wait: float) -> str:
    helper, owner_repair = _helper_programs()
    return shlex.join([EXECUTOR_PYTHON, "-I", "-c", helper, pod_id, str(lock_wait), first, owner_repair])


def _answer(line: str) -> dict[str, Any]:
    try:
        reply = json.loads(line)
    except ValueError:
        raise LayerNotKept("connection_lost") from None
    if not reply.pop("ok"):
        raise LayerNotKept(reply["reason"], reply["detail"], reply["retry"])
    return reply


async def finish_layer_swap(
    ssh: Any, pod_id: str, first: str = "recover", *, lock_wait: float = 0, timeout: float
) -> str | None:
    """Finish what a recreate left on the node, or with ``first="delete"`` remove both of its containers. The id of the
    container that is the pod now; None when nothing was left. A step this call stops waiting for still ends on the node."""
    try:
        journal = await ssh.run(journal_check_command(pod_id), timeout=timeout)
        if "unfinished" not in str(journal.stdout):
            return None
        result = await ssh.run(f"{_helper_command(pod_id, first, lock_wait)} </dev/null", timeout=timeout)
    except TimeoutError as exc:
        raise LayerNotKept("still_working") from exc
    pod = _answer(str(result.stdout or "").partition("\n")[0])["pod"]
    logger.warning("Finished a pod's interrupted layer swap", extra={"pod_id": pod_id, "first": first, "pod": pod})
    return pod


class LayerSession:
    """One helper process on a connection of its own (MaxSessions=1). It holds the pod's start lock until closed."""

    def __init__(self, connect: Callable[[], Any], pod_id: str):
        self._connect, self._pod_id = connect, pod_id
        self._process: asyncssh.SSHClientProcess | None = None
        self._left: asyncio.Future | None = None  # done once the last helper has left its channel
        self._stack = AsyncExitStack()
        # a step whose caller gave up still ends first: the helper answers in order
        self._turn = asyncio.Lock()

    @property
    def still_open(self) -> bool:
        """The last closed helper is still on its channel, now and not when `close` stopped waiting."""
        return self._left is not None and not self._left.done()

    async def open(self) -> str | None:
        """Start the helper; its first step finishes what an earlier recreate left (see ``finish_layer_swap``)."""
        await self.close()
        try:
            ssh = await self._stack.enter_async_context(self._connect())
            self._process = await ssh.create_process(_helper_command(self._pod_id, "recover", LAYER_LOCK_WAIT_SECONDS))
        except (asyncssh.Error, OSError) as exc:
            raise LayerNotKept("connection_lost", type(exc).__name__) from exc
        return (await self._read())["pod"]

    async def _read(self) -> dict[str, Any]:
        try:
            async with asyncio.timeout(LAYER_STEP_TIMEOUT_SECONDS):
                return _answer(await self._process.stdout.readline())
        except (asyncssh.Error, OSError) as exc:  # a TimeoutError too
            raise LayerNotKept("connection_lost", type(exc).__name__) from exc

    async def ask(self, do: str, **arguments: Any) -> dict[str, Any]:
        async with self._turn:
            if self._process is None:
                raise LayerNotKept("connection_lost")
            try:
                self._process.stdin.write(json.dumps({"do": do, **arguments}) + "\n")
            except (asyncssh.Error, OSError) as exc:
                raise LayerNotKept("connection_lost", type(exc).__name__) from exc
            return await self._read()

    async def close(self, wait: float = 10) -> None:
        """The helper ends once its step under way has, and the lock with it."""
        process, self._process = self._process, None
        with suppress(asyncssh.Error, OSError):
            if process is not None:
                self._left = asyncio.gather(process.wait_closed(), return_exceptions=True)
                process.stdin.write_eof()
                await asyncio.wait({self._left}, timeout=wait)
        if process is not None:
            process.close()
        with suppress(Exception):
            await self._stack.aclose()


class KeptLayer:
    """What the run of the replacement asks of the helper, from the Docker thread."""

    def __init__(self, session: LayerSession, park_again: Callable[[], Any]):
        self._session, self._loop = session, asyncio.get_running_loop()
        self.park_again = park_again

    def _ask(self, do: str, **arguments: Any) -> dict[str, Any]:
        try:
            return asyncio.run_coroutine_threadsafe(self._session.ask(do, **arguments), self._loop).result()
        except LayerNotKept as exc:
            if exc.reason != "docker":
                raise
            # Docker's own words, so a taken port or a stale mount is retried like on any other create
            raise RentalDockerOperationError(str(exc)) from exc

    def create(self, version: str, config: dict[str, Any]) -> dict[str, str]:
        container = self._ask("create", version=version, config=config)["container"]
        try:
            self._ask("exchange")
        except Exception as exc:
            exc.container_id = container
            raise
        return {"Id": container}

    def start(self) -> None:
        self._ask("start")
