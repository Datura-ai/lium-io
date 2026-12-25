from __future__ import annotations

import asyncio
import json
import logging
import shlex
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

import aiohttp
import asyncssh
from services.node_host import trusted_session

from services import executor_payload

if TYPE_CHECKING:
    from services.redis_service import RedisService

logger = logging.getLogger(__name__)

REMOTE_OPERATION_DIRECTORY = PurePosixPath("/root/app/storage-operations")
# cancel markers live on the executor's reserve_data volume: the container's own filesystem does not survive an
# executor restart, and a marker lost there lets a dispatch that arrives later run the cancelled operation
CANCEL_MARKER_DIRECTORY = PurePosixPath("/var/lium-reserve/storage-cancels")
# the executor image's own runner: its presence marks an image that supports storage operations. It is never run; the
# validator runs its own copy (executor_payload.STORAGE)
REMOTE_RUNNER_PATH = "/root/app/src/storage_runner.py"
# Helpers with this label run storage_runner.py as their entrypoint: they run restic, retry and report by themselves
# and outlive the executor container, so their docker state is the operation's state.
WRAPPER_LABEL = "lium.storage-wrapper"
KILLED_EXIT = 137

# DAH-6148: an operation runs restic in a `lium-storage-<operation id[:12]>` helper container on
# the node, and reruns it under the same name when it renews credentials or retries an upload.
# The operations this validator started are recorded per executor, and the provider-side load
# check excuses a helper only by its exact name, only while the backend has that operation
# open (never by files on the node, which the provider can write), and only up to the helper
# cap: never a container that only wears the prefix, and never one after its operation ended.
STORAGE_HELPER_PREFIX = "lium-storage-"
STARTED_STORAGE_HELPERS_PREFIX = "started_storage_helpers:"
STORAGE_REPORTER_PREFIX = "storage_reporter:"
# a docker container name cannot hold ":", so no container's name or id ever matches this key
STORAGE_HELPER_KEY_MARK = "helper:"
# the backend fails a backup still open after 4 h (BACKUP_AUTH_TOKEN_EXPIRY_HOURS): no helper
# legitimately outlives that, so no record does either
STARTED_STORAGE_HELPERS_TTL_SECONDS = 4 * 3600
# DAH-6394: the executors that have records, so a check wave reads every record in one round trip
STARTED_STORAGE_HELPER_EXECUTORS_KEY = "started_storage_helper_executors"
_STARTED_STORAGE_HELPERS_REDIS_TIMEOUT_SEC = 2
# a read waits its turn on the bounded pool (REDIS_POOL_WAIT_TIMEOUT_SECONDS 60 s + socket 10 s); it is
# one read per wave, or one fresh read per node over the CPU limit, never one per node per wave
_STARTED_STORAGE_HELPERS_READ_TIMEOUT_SEC = 70
# DAH-7077: one lock per volume between a storage dispatch and the delete's wipe. A dispatch holds it until its
# spec is on the executor (the wipe's own spec check covers the run from there); a wipe that ran keeps it, as
# the volume is going away. The TTL only clears a holder that died.
STORAGE_VOLUME_LOCK_PREFIX = "storage_volume_holders:"
STORAGE_VOLUME_LOCK_TTL_SECONDS = 3600


def storage_helper_name(operation_id: UUID | str) -> str:
    return f"{STORAGE_HELPER_PREFIX}{str(operation_id)[:12]}"


def storage_helper_key(operation_id: UUID | str) -> str:
    return f"{STORAGE_HELPER_KEY_MARK}{storage_helper_name(operation_id)}"


@dataclass(frozen=True)
class StorageHelperRecord:
    """An operation this validator started on the executor, and when."""

    operation_id: str
    started: int

    def format(self) -> str:
        return f"{self.operation_id}|{self.started}"

    @classmethod
    def parse(cls, raw: str) -> StorageHelperRecord | None:
        operation_id, _, started = raw.partition("|")
        try:
            return cls(str(UUID(operation_id)), int(started))
        except ValueError:
            return None


class StorageVolumeBeingWiped(RuntimeError):
    """The volume's pod is being deleted and its files are being unlinked: no storage operation may start on it."""


def _volume_lock_key(volume: str) -> str:
    return f"{STORAGE_VOLUME_LOCK_PREFIX}{volume}"


def new_wipe_token() -> str:
    """One token per delete, passed to both its wipes: the second (before the kill) runs under the hold the first kept."""
    return f"wipe:{uuid4().hex}"


async def take_storage_volume_lock(redis: RedisService, volume: str, token: str, *, exclusive: bool) -> bool:
    """True when `token` now holds the volume. Every acquire brings its own token, so one attempt's release can
    never drop another's hold; a wipe (`exclusive`) holds it only when nothing else does, and refuses every
    dispatch while it does."""
    return await redis.add_volume_hold(_volume_lock_key(volume), token, exclusive, STORAGE_VOLUME_LOCK_TTL_SECONDS)


async def release_storage_volume_lock(redis: RedisService, volume: str, token: str) -> None:
    await redis.remove_volume_hold(_volume_lock_key(volume), token)


@asynccontextmanager
async def storage_dispatch_holds_volume(
    redis: RedisService, volume: str | None, operation_id: UUID | str
) -> AsyncIterator[None]:
    """Holds the volume against the delete's wipe from the dispatch until its marker is on the executor (the block's end)."""
    if not volume:
        yield
        return
    # each attempt its own token: a failed retry releases only itself (review, Pixel)
    token = f"operation:{operation_id}:{uuid4().hex}"
    if not await take_storage_volume_lock(redis, volume, token, exclusive=False):
        raise StorageVolumeBeingWiped(f"the pod is being deleted; volume {volume} is being wiped")
    try:
        yield
    finally:
        try:
            await release_storage_volume_lock(redis, volume, token)
        except Exception as exc:  # noqa: BLE001
            # the operation already started: a lost release only lets the token lapse at its deadline
            logger.warning("Storage volume %s: releasing hold %s failed: %s", volume, token, exc)


def _key(executor_id: str) -> str:
    return f"{STARTED_STORAGE_HELPERS_PREFIX}{executor_id}"


async def _redis_call(
    what: str, call: Callable[[], Awaitable[None]], timeout: float | None = None
) -> bool:
    """Best effort: Redis down or slow leaves the records as they are (an unrecorded helper's
    cores stay on the provider, as before DAH-6148)."""
    try:
        await asyncio.wait_for(call(), timeout=timeout or _STARTED_STORAGE_HELPERS_REDIS_TIMEOUT_SEC)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("Storage helper records: %s failed: %r", what, exc)
        return False


def _texts(members) -> list[str]:
    return [m.decode() if isinstance(m, bytes) else str(m) for m in members or ()]


async def _raw_records(redis: RedisService, executor_id: str) -> list[str]:
    return _texts(await redis.smembers(_key(executor_id)))


async def _all_raw_records(redis: RedisService) -> dict[str, list[str]]:
    executor_ids = _texts(await redis.smembers(STARTED_STORAGE_HELPER_EXECUTORS_KEY))
    sets = await redis.smembers_many([_key(executor_id) for executor_id in executor_ids])
    records = {executor_id: _texts(members) for executor_id, members in zip(executor_ids, sets)}
    expired = [e for e, raw in records.items() if not raw]
    try:
        for executor_id in expired:
            await redis.srem(STARTED_STORAGE_HELPER_EXECUTORS_KEY, executor_id)
    except Exception as exc:  # noqa: BLE001 - a failed cleanup must not lose the records already read
        logger.warning("Storage helper records: dropping expired executors failed: %r", exc)
    return records


@dataclass(frozen=True)
class WaveRead:
    """The wave's one read of every executor's records: the wave's checks share it."""

    wave_id: str
    records: asyncio.Future


_wave_read: WaveRead | None = None


def start_a_new_wave() -> None:
    """A cycle run starts: its checks read the records again even when its id repeats the
    previous run's (an operator-forced cycle in the same BLOCKS_FOR_JOB window)."""
    global _wave_read
    _wave_read = None


def _wave_raw_records(redis: RedisService, wave_id: str) -> Awaitable[dict[str, list[str]]]:
    global _wave_read
    failed = (
        _wave_read is not None
        and _wave_read.records.done()
        and (_wave_read.records.cancelled() or _wave_read.records.exception() is not None)
    )
    # a failed read is not the wave's records: the next check reads again
    if _wave_read is None or _wave_read.wave_id != wave_id or failed:
        _wave_read = WaveRead(wave_id, asyncio.ensure_future(_all_raw_records(redis)))
    # one check timing out must not cancel the read the rest of the wave awaits
    return asyncio.shield(_wave_read.records)


def _reporter_key(operation_id: UUID | str) -> str:
    return f"{STORAGE_REPORTER_PREFIX}{UUID(str(operation_id))}"


async def note_started_storage_helper(
    redis: RedisService,
    executor_id: str,
    operation_id: UUID | str,
    spec: Mapping[str, object] | None = None,
) -> None:
    """Records the operation starting its helper on this executor, and the reporter this validator built
    for it: a later report on the operation (killed helper, cancel) never takes its target from the node."""

    async def note() -> None:
        record = StorageHelperRecord(str(UUID(str(operation_id))), int(time.time()))
        await redis.sadd(_key(executor_id), record.format())
        await redis.expire(_key(executor_id), STARTED_STORAGE_HELPERS_TTL_SECONDS)
        await redis.sadd(STARTED_STORAGE_HELPER_EXECUTORS_KEY, executor_id)
        await redis.expire(STARTED_STORAGE_HELPER_EXECUTORS_KEY, STARTED_STORAGE_HELPERS_TTL_SECONDS)
        if spec and isinstance(spec.get("reporter"), Mapping):
            await redis.set(
                _reporter_key(operation_id),
                json.dumps({"action": spec.get("action"), "reporter": spec["reporter"]}),
                ex=STARTED_STORAGE_HELPERS_TTL_SECONDS,
            )

    await _redis_call(f"record {operation_id} on {executor_id}", note)


async def forget_storage_helper(
    redis: RedisService, executor_id: str, operation_id: UUID | str
) -> None:
    """The operation ended where the validator saw it end (launch failure, cancel, a bootstrap
    restore it waited for): its helper is no longer Lium's."""

    async def forget() -> None:
        for raw in await _raw_records(redis, executor_id):
            record = StorageHelperRecord.parse(raw)
            if record and record.operation_id == str(UUID(str(operation_id))):
                await redis.srem(_key(executor_id), raw)
        await redis.delete(_reporter_key(operation_id))

    await _redis_call(f"forget {operation_id} on {executor_id}", forget)


async def settle_excused_storage_helper_keys(
    redis: RedisService,
    executor_id: str,
    is_open: Callable[[str], Awaitable[bool | None]],
    wave_id: str | None = None,
) -> set[str]:
    """Drops the records whose operation ended and returns the helper keys to excuse.

    `is_open` asks the backend whether the operation is still open (None: no answer, or open but
    its runner went quiet). The node's
    own runner files are never read: the provider can write them (DAH-6148). An open operation's
    helper is excused by its exact name; an ended one, or one past the TTL, loses its record. An
    operation the backend did not answer for keeps its record and excuses nothing this cycle, and
    so does Redis not answering.

    With `wave_id` the records come from the wave's one shared read (DAH-6394); without it, from a
    fresh read of this executor's records.
    """
    raw_records: list[str] = []

    async def read_raw_records() -> None:
        if wave_id:
            raw_records.extend((await _wave_raw_records(redis, wave_id)).get(executor_id, ()))
        else:
            raw_records.extend(await _raw_records(redis, executor_id))

    records_were_read = await _redis_call(
        f"read helpers of {executor_id}", read_raw_records, _STARTED_STORAGE_HELPERS_READ_TIMEOUT_SEC
    )
    if not records_were_read:
        return set()
    now = int(time.time())
    records = {raw: StorageHelperRecord.parse(raw) for raw in raw_records}
    unexpired_records = {
        raw: record
        for raw, record in records.items()
        if record and 0 <= now - record.started <= STARTED_STORAGE_HELPERS_TTL_SECONDS
    }
    ended = list(records.keys() - unexpired_records.keys())
    keys: set[str] = set()
    # outside the Redis timeout: the backend call has its own, longer one
    operation_ids = sorted({r.operation_id for r in unexpired_records.values()})
    answers = dict(zip(operation_ids, await asyncio.gather(*map(is_open, operation_ids))))
    for raw, record in unexpired_records.items():
        if answers[record.operation_id]:
            keys.add(storage_helper_key(record.operation_id))
        elif answers[record.operation_id] is False:
            ended.append(raw)

    async def drop_ended_records() -> None:
        for raw in ended:
            await redis.srem(_key(executor_id), raw)
            if record := records.get(raw):
                await redis.delete(_reporter_key(record.operation_id))

    if ended:
        await _redis_call(f"drop ended helpers of {executor_id}", drop_ended_records)
    return keys


class StorageOperationLaunchError(RuntimeError):
    pass


class StorageOperationCancelled(RuntimeError):
    """The operation's cancel marker is on the node: it ended, or never started, because it was cancelled. Not a
    launch error, so a waiting caller never reports FAILED over the CANCELLED the cancel already reported."""


@dataclass(frozen=True)
class StorageOperationFiles:
    spec: PurePosixPath
    log: PurePosixPath
    pid: PurePosixPath
    status: PurePosixPath
    cancel: PurePosixPath
    # the volume the operation works on, for the delete's wipe (DAH-7077): the spec reaches the
    # runner on stdin and its file is an empty launch marker, so only this file names the volume
    volume: PurePosixPath
    # the operation's helper container: it, not the files above, outlives an executor restart
    helper: str = ""
    # where a validator release before CANCEL_MARKER_DIRECTORY writes its marker: during a rolling release its
    # in-flight cancel must still stop this release's launch
    legacy_cancel: PurePosixPath | None = None

    def cancel_marker_test(self) -> str:
        """Shell test that succeeds when either release's cancel marker is on the node."""
        markers = (self.cancel, self.legacy_cancel) if self.legacy_cancel else (self.cancel,)
        return " || ".join(f"test -e {shlex.quote(str(marker))}" for marker in markers)

    @classmethod
    def for_operation(cls, operation_id: UUID) -> StorageOperationFiles:
        stem = str(operation_id)
        return cls(
            spec=REMOTE_OPERATION_DIRECTORY / f"{stem}.json",
            log=REMOTE_OPERATION_DIRECTORY / f"{stem}.log",
            pid=REMOTE_OPERATION_DIRECTORY / f"{stem}.pid",
            status=REMOTE_OPERATION_DIRECTORY / f"{stem}.status",
            cancel=CANCEL_MARKER_DIRECTORY / f"{stem}.cancel",
            volume=REMOTE_OPERATION_DIRECTORY / f"{stem}.volume",
            helper=helper_container_name(operation_id),
            legacy_cancel=REMOTE_OPERATION_DIRECTORY / f"{stem}.cancel",
        )


def helper_container_name(operation_id: UUID) -> str:
    return f"lium-storage-{str(operation_id)[:12]}"


async def supports_storage_operation(
    ssh_client: asyncssh.SSHClientConnection,
    engine: object,
) -> bool:
    required_binary = "/usr/local/bin/restic" if engine == "restic" else "/usr/bin/aws"
    # the interpreter the validator runs the operation with must start, or the run would end before it could report
    result = await ssh_client.run(
        f"test -r {shlex.quote(REMOTE_RUNNER_PATH)} && test -x {shlex.quote(required_binary)} && "
        f"{shlex.quote(executor_payload.EXECUTOR_PYTHON)} -I -c ''",
        check=False,
    )
    return result.exit_status == 0


# Asks the storage models the operation will run with, the validator's copy staged on the executor and loaded by the
# executor's interpreter, whether `workspace.bootstrap` exists (DAH-3274) or `workspace.exclude_patterns` (DAH-2002).
# Exit 0 = the field exists, exit 3 = the models import but have no such field; any other status is the probe itself
# failing (no python at that path = 127, an import error = 1, …) and is reported as such (review, taiberium).
_WORKSPACE_FIELD_PROBE = (
    "import sys\n"
    "sys.path.insert(0, sys.argv[2])\n"
    "from storage.models import WorkspaceSpec\n"
    "sys.exit(0 if sys.argv[1] in WorkspaceSpec.__dataclass_fields__ else 3)"
)
_BOOTSTRAP_PROBE_FIELD_MISSING = 3


async def supports_bootstrap_restore(
    ssh_client: asyncssh.SSHClientConnection,
    python_path: str,
) -> bool:
    return await supports_workspace_field(ssh_client, python_path, "bootstrap")


async def supports_workspace_field(
    ssh_client: asyncssh.SSHClientConnection,
    python_path: str,
    field: str,
) -> bool:
    """True when the storage models the operation runs with know `workspace.<field>`, False when they do not.

    Raises RuntimeError, with the exit status and the tail of stderr, when the probe could not
    answer — the caller must not take that for a missing field.
    """
    result = await ssh_client.run(
        f"{executor_payload.unpack('storage', cleanup=True)}; "
        # -I: only the standard library and the staged directory the probe adds are importable
        f"{shlex.quote(python_path)} -I -c {shlex.quote(_WORKSPACE_FIELD_PROBE)} {shlex.quote(field)} \"$d\"",
        input=executor_payload.archive(executor_payload.STORAGE).decode(),
        check=False,
    )
    if result.exit_status == 0:
        return True
    if result.exit_status == _BOOTSTRAP_PROBE_FIELD_MISSING:
        return False
    stderr = result.stderr if isinstance(result.stderr, str) else ""
    tail = " ".join(stderr.strip().splitlines()[-3:])[-400:]
    raise RuntimeError(
        f"{field} probe could not run on the executor (exit {result.exit_status}"
        f"{': ' + tail if tail else ''})"
    )


# exit status of a step that found another launch of the same operation holding its lock, or its state changed
_LAUNCH_LOCK_HELD = 75


def _operation_lock(operation_id: UUID) -> str:
    """Shell that takes the operation's lock on fd 9 or exits 75; a lock that cannot be tried exits with its own error,
    never 75. The launched wrapper inherits fd 9 and holds the lock
    until its runner returns, whatever happens to the connection that started it. With "detach" the runner returns
    right after the helper starts (storage_runner.py), so from then on the lock is free and only the launch's state
    re-read (RUNNING, not what the dispatcher saw) refuses a second launch: the re-read is not redundant with the
    lock. The lock file is never unlinked: a second launch could otherwise lock a new inode while the first still holds
    the old one."""
    lock = shlex.quote(str(REMOTE_OPERATION_DIRECTORY / f"{operation_id}.lock"))
    return f"( umask 077; : >> {lock} ) && exec 9>>{lock} || exit 1; flock -n -E {_LAUNCH_LOCK_HELD} 9 || exit $?; "


def _operation_guard(operation_id: UUID, files: StorageOperationFiles, seen_state: str) -> str:
    """The lock, then exit 75 unless the operation's state is still what the dispatcher saw."""
    return (
        f"{_operation_lock(operation_id)}"
        f's=$({_operation_state_command(files)}); [ "$s" = {shlex.quote(seen_state)} ] || exit {_LAUNCH_LOCK_HELD}; '
    )


def _stood_down(operation_id: UUID, seen_state: str) -> None:
    logger.info(
        "Storage operation %s: launch stood down (lock held or state changed from %s)", operation_id, seen_state
    )


async def start_storage_operation(
    ssh_client: asyncssh.SSHClientConnection,
    python_path: str,
    operation_id: UUID,
    spec: Mapping[str, object],
    *,
    retain_terminal_artifacts: bool,
) -> StorageOperationFiles:
    files = StorageOperationFiles.for_operation(operation_id)
    stage_dir = None
    try:
        engine = spec.get("engine")
        if not await supports_storage_operation(ssh_client, engine):
            raise StorageOperationLaunchError(
                f"executor does not support the requested {engine or 'storage'} operation"
            )
        await ssh_client.run(
            f"install -d -m 0700 {shlex.quote(str(REMOTE_OPERATION_DIRECTORY))}",
            check=True,
        )
        if await _cancel_marker_present(ssh_client, files):
            # cancelled before this dispatch reached the node: a cancelled operation never runs
            return files
        existing_state = await _operation_state(ssh_client, files)
        if existing_state == "STARTING" and await _remote_file_exists(ssh_client, files.spec):
            # A repeated backend dispatch can arrive while the first wrapper is between
            # writing its spec and PID. Give that deterministic operation a chance to appear.
            for _ in range(20):
                await asyncio.sleep(0.25)
                existing_state = await _operation_state(ssh_client, files)
                if existing_state != "STARTING":
                    break
        if existing_state == f"STATUS:{KILLED_EXIT}":
            await report_killed_helper(
                operation_id, spec
            )  # a killed helper could not report for itself
        # what this dispatch saw; the cleanup below re-reads it under the operation's lock and stands down if it changed
        observed_state = existing_state
        if existing_state.startswith("STATUS:") and not retain_terminal_artifacts:
            # an online job's finished helper (its files are gone already): a new dispatch runs it again
            existing_state = "STARTING"
        if existing_state == "RUNNING" or existing_state.startswith("STATUS:"):
            return files
        if await _runner_alive(ssh_client, files):
            # an earlier dispatch's runner is still working, even before it wrote its PID or started
            # its helper; a second runner would interrupt it.
            # A helper whose runner died is an orphan: it is removed below and the run relaunched.
            return files
        # before anything below can fail: the leftovers of a dead attempt would hold the pod's volume against its delete
        cleaned = await ssh_client.run(
            f"{_operation_guard(operation_id, files, observed_state)}"
            f"{_remove_operation_artifacts_command(files)}; {_operation_state_command(files)}",
            check=False,
        )
        if cleaned.exit_status == _LAUNCH_LOCK_HELD:
            _stood_down(operation_id, observed_state)
            return files
        if cleaned.exit_status != 0:
            raise StorageOperationLaunchError(
                f"storage launch could not be prepared on the executor (exit {cleaned.exit_status})"
            )
        observed_state = (cleaned.stdout or "").strip()

        workspace = spec.get("workspace")
        volume = workspace.get("volume_name") if isinstance(workspace, Mapping) else None
        # the validator's own runner, staged and checked before the spec (which carries the repository credentials) is
        # written; its imports are tried with the launch's interpreter and flags, so a runner that cannot start fails
        # this dispatch, which still reports, instead of ending before it reads its operation
        staged = await ssh_client.run(
            f"{executor_payload.unpack('storage')}; {executor_payload.verify(executor_payload.STORAGE)}; "
            # -I: the check sees only the standard library and the staged directory it adds, never the working directory
            f"{shlex.quote(python_path)} -I -c {shlex.quote(_RUNNER_IMPORT_PROBE)} \"$d\" || "
            '{ rm -rf -- "$d"; exit 1; }; printf "%s" "$d"',
            input=executor_payload.archive(executor_payload.STORAGE).decode(),
            check=False,
        )
        if staged.exit_status != 0:
            stderr = staged.stderr if isinstance(staged.stderr, str) else ""
            tail = " ".join(stderr.strip().splitlines()[-2:])[-300:]
            raise StorageOperationLaunchError(
                f"storage runner cannot start on the executor (exit {staged.exit_status}{': ' + tail if tail else ''})"
            )
        stage_dir = _staged_directory(staged.stdout)

        # The spec (repository keys, restic password, reporter token) never touches the executor's disk: it reaches
        # the launching shell on stdin and the runner through a pipe from that shell's memory. printf is a builtin
        # and S is never exported, so it is in no argv or environ either. files.spec stays as an empty marker of the
        # launch, which the restart checks above read.
        spec_line = json.dumps({**spec, "detach": True}, separators=(",", ":"), sort_keys=True)
        # -E -s: the runner imports only the staged files and the standard library
        runner = (
            f'printf \'%s\\n\' "$S" | {shlex.quote(python_path)} -E -s "$D"/{executor_payload.STORAGE[0]} '
            f"--spec - --cancel-file {shlex.quote(str(files.cancel))}"
        )
        terminal_cleanup = (
            ""
            if retain_terminal_artifacts
            # a failed run keeps its log: a runner that dies before reporting leaves no other trace
            else f"; rm -f {shlex.quote(str(files.status))}; "
            f'if [ "$result" = 0 ]; then rm -f {shlex.quote(str(files.log))}; '
            f"else echo \"runner exited $result\" >> {shlex.quote(str(files.log))}; fi"
        )
        # Bootstrap callers consume the terminal files; detached online jobs
        # remove them themselves after the runner has finished reporting.
        wrapper = (
            # a cancel that landed after the checks above leaves its marker: the runner never starts, and nothing it
            # would have removed on exit stays (the volume file would hold the pod's volume against the delete's wipe)
            f"rm -f {shlex.quote(str(files.status))}; "
            f"! {{ {files.cancel_marker_test()}; }} || {{ rm -rf -- \"$D\"; "
            f"rm -f {shlex.quote(str(files.spec))} {shlex.quote(str(files.volume))}; exit 0; }}; "
            f"{runner} & child=$!; "
            f"printf '%s\\n' \"$child\" > {shlex.quote(str(files.pid))}; "
            "trap 'kill -TERM \"$child\" 2>/dev/null || true' TERM INT; "
            'wait "$child"; result=$?; '
            f"printf '%s\\n' \"$result\" > {shlex.quote(str(files.status))}; "
            'rm -rf -- "$D"; '
            f"rm -f {shlex.quote(str(files.spec))} {shlex.quote(str(files.pid))} "
            f"{shlex.quote(str(files.volume))}{terminal_cleanup}"
        )
        # the launching shell reads the spec line, marks the launch (and the pod's volume, which the wrapper removes
        # only after the runner exits), then leaves the wrapper running without it; a failed marker write aborts the
        # launch so the restart checks never see a runner with no marker
        volume_marker = f"printf '%s\\n' {shlex.quote(str(volume))} > {shlex.quote(str(files.volume))} || exit 1; " if volume else ""
        launcher = (
            # one step on the node, while no live launch of this operation holds the lock. The wrapper started below
            # holds it until its runner returns (right after the helper starts, with detach); after that the re-read
            # is the guard
            f"{_operation_guard(operation_id, files, observed_state)}"
            "IFS= read -r S || exit 1; "
            f"( umask 077; : > {shlex.quote(str(files.spec))} ) || exit 1; "
            f"{volume_marker}"
            f"( trap '' HUP; {wrapper} ) > {shlex.quote(str(files.log))} 2>&1 < /dev/null &"
        )
        launched = await ssh_client.run(
            f"D={shlex.quote(stage_dir)} /bin/sh -c {shlex.quote(launcher)}",
            check=False,
            input=spec_line + "\n",
        )
        if launched.exit_status == _LAUNCH_LOCK_HELD:
            # another launch of this operation is live or changed its state first: it owns the operation, and this
            # launch stopped before starting anything from its own staging directory
            _stood_down(operation_id, observed_state)
            await ssh_client.run(f"rm -rf -- {shlex.quote(stage_dir)}", check=False)
            return files
        if launched.exit_status is None:
            # unknown, not failed: the wrapper may be running, and the backend drops its result after a FAILED report
            logger.warning("Storage operation %s: the launch's exit status never arrived", operation_id)
        elif launched.exit_status != 0:
            raise StorageOperationLaunchError(f"storage launch failed on the executor (exit {launched.exit_status})")
        return files
    except Exception as error:
        if stage_dir is not None:
            # a launch that answered with an error started nothing; one whose result never arrived may have started the
            # wrapper that runs from this directory, so there only under the lock
            lock = "" if isinstance(error, StorageOperationLaunchError) else _operation_lock(operation_id)
            await ssh_client.run(f"{lock}rm -rf -- {shlex.quote(stage_dir)}", check=False)
        await report_launch_failure(operation_id, spec, error)
        raise


_RUNNER_IMPORT_PROBE = "import sys\nsys.path.insert(0, sys.argv[1])\nimport storage_runner"


def _staged_directory(stdout: object) -> str:
    try:
        return executor_payload.staged_directory("storage", stdout)
    except ValueError as error:
        raise StorageOperationLaunchError(str(error)) from None


async def run_job_with_secrets(
    ssh_client: asyncssh.SSHClientConnection,
    purpose: str,
    files: tuple[str, ...],
    auth_token: str,
    volume_info,
    args: list[str],
    log: str | None = None,
    **run_kwargs,
) -> None:
    """Stage a legacy tar job, then start it with its credentials on stdin (run_job): they never touch the node's disk.
    A failed start removes the staged directory."""
    staged = await ssh_client.run(executor_payload.stage_job(purpose, files), check=True)
    stage_dir = executor_payload.staged_directory(purpose, staged.stdout)
    secrets = json.dumps(
        {
            "auth_token": auth_token,
            "aws_access_key_id": volume_info.iam_user_access_key,
            "aws_secret_access_key": volume_info.iam_user_secret_key,
        }
    )
    try:
        await ssh_client.run(
            executor_payload.run_job(stage_dir, files, args, log=log), check=True, input=secrets + "\n", **run_kwargs
        )
    except BaseException:
        # a cancellation too: the directory goes now, while the session is still open
        await ssh_client.run(f"rm -rf -- {shlex.quote(stage_dir)}", check=False)
        raise


async def wait_for_storage_operation(
    ssh_client: asyncssh.SSHClientConnection,
    files: StorageOperationFiles,
    poll_interval_seconds: float = 5.0,
    launch_grace_polls: int = 6,
) -> None:
    runner_seen = False
    starting_polls = 0
    while True:
        # Healthy large operations have no wall-clock deadline; only terminal
        # status or loss of the supervised runner ends this wait.
        state = await _operation_state(ssh_client, files)
        if state.startswith("STATUS:"):
            try:
                exit_code = int(state.removeprefix("STATUS:").strip())
            except ValueError as error:
                await _remove_operation_artifacts(ssh_client, files)
                raise StorageOperationLaunchError(
                    "storage operation returned an invalid status"
                ) from error
            if exit_code != 0:
                await _raise_if_cancelled(ssh_client, files)
                detail = await _tail_operation_log(ssh_client, files.log, files.helper)
                await _remove_operation_artifacts(ssh_client, files)
                raise StorageOperationLaunchError(
                    f"storage operation failed with exit {exit_code}: {detail}"
                )
            await _remove_operation_artifacts(ssh_client, files)
            return
        if state == "RUNNING":
            runner_seen = True
        elif state in {"EXITED", "INVALID"} or runner_seen:
            await _raise_if_cancelled(ssh_client, files)
            detail = await _tail_operation_log(ssh_client, files.log, files.helper)
            await _remove_operation_artifacts(ssh_client, files)
            raise StorageOperationLaunchError(
                f"storage operation runner disappeared without a terminal status: {detail}"
            )
        else:
            starting_polls += 1
            if starting_polls >= launch_grace_polls:
                # a launch that found the cancel marker returned without starting anything
                await _raise_if_cancelled(ssh_client, files)
                detail = await _tail_operation_log(ssh_client, files.log, files.helper)
                await _remove_operation_artifacts(ssh_client, files)
                raise StorageOperationLaunchError(
                    f"storage operation runner did not start: {detail}"
                )
        await asyncio.sleep(poll_interval_seconds)


async def _raise_if_cancelled(ssh_client: asyncssh.SSHClientConnection, files: StorageOperationFiles) -> None:
    if await _cancel_marker_present(ssh_client, files):
        await _remove_operation_artifacts(ssh_client, files)
        raise StorageOperationCancelled("storage operation was cancelled")


async def _cancel_marker_present(ssh_client: asyncssh.SSHClientConnection, files: StorageOperationFiles) -> bool:
    result = await ssh_client.run(files.cancel_marker_test(), check=False)
    return result.exit_status == 0


async def _operation_state(
    ssh_client: asyncssh.SSHClientConnection,
    files: StorageOperationFiles,
) -> str:
    result = await ssh_client.run(_operation_state_command(files), check=False)
    return (result.stdout or "").strip()


async def report_exited_detached_helper(
    run: Callable[[str], Awaitable[str | None]], redis: RedisService, operation_id: str
) -> bool:
    """The runner reports before it exits, so a helper that exited non-zero while the backend still has its
    job open lost its report (killed whole, crash): the periodic pass reports it, through the reporter this
    validator stored at launch, never one read from the node. True when it did."""
    files = StorageOperationFiles.for_operation(UUID(operation_id))
    state = ((await run(_operation_state_command(files))) or "").strip()
    exit_code = state.removeprefix("STATUS:").strip()
    if not state.startswith("STATUS:") or exit_code in ("0", "130"):
        # 0 and 130 (cancelled): the runner reported for itself, and its report may just not have landed yet
        return False
    spec = await _held_reporter_spec(redis, operation_id)
    if spec is None or not await _report_operation_status(
        UUID(operation_id),
        spec,
        status="FAILED",
        stage="BACKUP" if spec.get("action") == "backup" else "RESTORING",
        message=(
            "Storage helper was killed (often out of memory)"
            if exit_code == str(KILLED_EXIT)
            else f"Storage helper exited with code {exit_code[:20]} without reporting"
        ),
        attempts=3,
    ):
        return False
    await run(_remove_operation_artifacts_command(files))
    return True


def _operation_state_command(files: StorageOperationFiles) -> str:
    status_path = shlex.quote(str(files.status))
    pid_path = shlex.quote(str(files.pid))
    helper = shlex.quote(files.helper)
    inspect_format = (
        f'{{{{index .Config.Labels "{WRAPPER_LABEL}"}}}} {{{{.State.Status}}}} '
        "{{.State.ExitCode}} {{.State.OOMKilled}}"
    )
    return (
        # a helper running storage_runner.py is the operation: it survives an executor restart, the files do not.
        # A killed one cannot report: OOMKilled reads as exit 137.
        f"if state=$(/usr/bin/docker inspect -f {shlex.quote(inspect_format)} {helper} 2>/dev/null) "
        '&& test "${state%% *}" = 1; then set -- $state; '
        'case "$2" in (exited|dead) if test "$4" = true; then echo STATUS:137; else echo "STATUS:$3"; fi;; '
        "(*) echo RUNNING;; esac; "
        f"elif test -s {status_path}; then printf 'STATUS:'; cat {status_path}; "
        # executors before the wrapper helper: their runner is a process in the executor container
        f"elif test -s {pid_path}; then pid=$(cat {pid_path}); "
        "case \"$pid\" in (*[!0-9]*|'') echo INVALID;; "
        '(*) if kill -0 "$pid" 2>/dev/null; then echo RUNNING; else echo EXITED; fi;; esac; '
        "else echo STARTING; fi"
    )


async def cancel_storage_operation(
    ssh_client: asyncssh.SSHClientConnection,
    redis: RedisService,
    operation_id: UUID,
) -> None:
    files = StorageOperationFiles.for_operation(operation_id)
    # the node's files are the provider's to write: the report goes where this validator's own record says
    spec = await _held_reporter_spec(redis, operation_id)
    helper = shlex.quote(files.helper)
    legacy_runner = shlex.quote(_runner_pattern(files))
    # Targets are named, never a stored PID (the executor shares the host's PID namespace, so a stale PID
    # could be an unrelated process). SIGTERM to the helper: its storage_runner.py stops restic and reports CANCELLED.
    command = (
        # the marker stays for good (an empty file per cancelled operation; ids are never reused): nothing bounds how
        # late a dispatch still in flight reaches the node, so no age makes removing it safe
        # a cancel ahead of the launch may find no directory yet; without its marker the cancel has failed
        f"m=0; {{ install -d -m 0700 {shlex.quote(str(CANCEL_MARKER_DIRECTORY))} "
        f"&& touch {shlex.quote(str(files.cancel))}; }} || m=1; "
        f"/usr/bin/docker kill --signal TERM {helper} >/dev/null 2>&1 || true; "
        f'attempt=0; while test "$(/usr/bin/docker inspect -f {{{{.State.Running}}}} {helper} 2>/dev/null)" = true '
        '&& test "$attempt" -lt 120; do sleep 0.25; attempt=$((attempt + 1)); done; '
        # an executor before the wrapper helper: its runner is a process found by its command line
        f"pkill -TERM -f -- {legacy_runner} 2>/dev/null; "
        f'attempt=0; while pgrep -f -- {legacy_runner} >/dev/null && test "$attempt" -lt 100; do '
        "sleep 0.25; attempt=$((attempt + 1)); done; "
        f"pkill -KILL -f -- {legacy_runner} 2>/dev/null; "
        f"/usr/bin/docker stop --time 5 {helper} >/dev/null 2>&1 || true; "
        # the stopped helper still holds the repository credentials; remove it, not just stop it
        f"/usr/bin/docker rm -f -- {helper} >/dev/null 2>&1 || true; "
        f'attempt=0; while pgrep -f -- {legacy_runner} >/dev/null && test "$attempt" -lt 40; do '
        "sleep 0.25; attempt=$((attempt + 1)); done; "
        f'! pgrep -f -- {legacy_runner} >/dev/null && test "$m" = 0'
    )
    result = await ssh_client.run(command, check=False)
    if result.exit_status != 0:
        raise StorageOperationLaunchError("failed to cancel storage operation")
    if spec:
        await _report_cancelled(operation_id, spec)
    await _remove_operation_artifacts(ssh_client, files)


async def _held_reporter_spec(redis: RedisService, operation_id: UUID | str) -> Mapping[str, object] | None:
    """The reporter this validator stored when it launched the operation; None when it holds none."""
    try:
        raw = await asyncio.wait_for(
            redis.get(_reporter_key(operation_id)), timeout=_STARTED_STORAGE_HELPERS_REDIS_TIMEOUT_SEC
        )
        value = json.loads(raw or "")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Storage operation %s: no held reporter: %s", operation_id, exc)
        return None
    return value if isinstance(value, Mapping) else None


async def _remote_file_exists(
    ssh_client: asyncssh.SSHClientConnection,
    path: PurePosixPath,
) -> bool:
    result = await ssh_client.run(f"test -e {shlex.quote(str(path))}", check=False)
    return result.exit_status == 0


def _runner_pattern(files: StorageOperationFiles) -> str:
    """pgrep -f pattern for this operation's runner: its --cancel-file argument, in whatever directory the release
    that launched it kept cancel markers (the file name names the operation), so a runner a previous validator
    release started is still found during a rolling release. "[-]" keeps pgrep from matching its own shell."""
    return f"[-]-cancel-file [^ ]*/{files.cancel.name.replace('.', '[.]')}( |$)"


async def _runner_alive(
    ssh_client: asyncssh.SSHClientConnection,
    files: StorageOperationFiles,
) -> bool:
    runner_pattern = _runner_pattern(files)
    # an executor before the wrapper helper (a running wrapper helper already reads as RUNNING)
    result = await ssh_client.run(
        f"pgrep -f -- {shlex.quote(runner_pattern)} >/dev/null",
        check=False,
    )
    return result.exit_status == 0


async def remove_finished_helpers_mounting(
    ssh_client: asyncssh.SSHClientConnection,
    volume_name: str,
) -> None:
    """An exited plain-volume helper is kept for its exit status, and so keeps the pod volume in use:
    a pod delete removes it first, or the volume (renter data) would stay on the host."""
    listing = (
        f"/usr/bin/docker ps -aq --filter label={WRAPPER_LABEL} --filter status=exited"
        f" --filter volume={shlex.quote(volume_name)}"
    )
    await ssh_client.run(
        f'ids=$({listing}); test -z "$ids" || /usr/bin/docker rm -f $ids >/dev/null 2>&1 || true',
        check=False,
    )


async def _tail_operation_log(
    ssh_client: asyncssh.SSHClientConnection,
    log_path: PurePosixPath,
    helper: str = "",
) -> str:
    # the launcher's log, then the wrapper helper's own (redacted) event log, which outlives an executor restart
    fallback = (
        f" 2>/dev/null; /usr/bin/docker logs --tail 20 {shlex.quote(helper)} 2>&1" if helper else ""
    )
    result = await ssh_client.run(
        f"tail -n 20 {shlex.quote(str(log_path))}{fallback}",
        check=False,
    )
    compact = " ".join((result.stdout or result.stderr or "no operation log").split())
    return compact[-2000:]


async def _remove_operation_artifacts(
    ssh_client: asyncssh.SSHClientConnection,
    files: StorageOperationFiles,
) -> None:
    await ssh_client.run(_remove_operation_artifacts_command(files), check=False)


def _remove_operation_artifacts_command(files: StorageOperationFiles) -> str:
    return (
        "rm -f "
        + " ".join(
            shlex.quote(str(path))
            # never the cancel marker: it is what keeps a later dispatch of a cancelled operation from running it
            for path in (files.status, files.log, files.pid, files.spec, files.volume)
        )
        + (
            f"; /usr/bin/docker rm -f -- {shlex.quote(files.helper)} >/dev/null 2>&1 || true"
            if files.helper
            else ""
        )
    )


async def report_launch_failure(
    operation_id: UUID,
    spec: Mapping[str, object],
    error: Exception,
) -> None:
    await _report_operation_status(
        operation_id,
        spec,
        status="FAILED",
        stage="LAUNCH",
        message=f"Storage runner launch failed: {type(error).__name__}: {error}",
    )


async def report_killed_helper(operation_id: UUID, spec: Mapping[str, object]) -> None:
    await _report_operation_status(
        operation_id,
        spec,
        status="FAILED",
        # the stage the helper was in: the executor reports backups under BACKUP and restores under RESTORING
        stage="BACKUP" if spec.get("action") == "backup" else "RESTORING",
        message="Storage helper was killed (often out of memory)",
        attempts=3,
    )


async def report_storage_operation_failed(
    operation_id: UUID, spec: Mapping[str, object], message: str
) -> None:
    await _report_operation_status(
        operation_id,
        spec,
        status="FAILED",
        stage="BACKUP" if spec.get("action") == "backup" else "RESTORING",
        message=message,
        attempts=3,
    )


async def _report_cancelled(
    operation_id: UUID,
    spec: Mapping[str, object],
) -> bool:
    return await _report_operation_status(
        operation_id,
        spec,
        status="CANCELLED",
        stage="CANCELLED",
        message="Storage operation cancelled by user",
        attempts=3,
    )


async def _report_operation_status(
    operation_id: UUID,
    spec: Mapping[str, object],
    *,
    status: str,
    stage: str,
    message: str,
    attempts: int = 1,
) -> bool:
    reporter = spec.get("reporter")
    if not isinstance(reporter, Mapping):
        return False
    api_url = reporter.get("api_url")
    auth_token = reporter.get("auth_token")
    resource = reporter.get("resource")
    if not isinstance(api_url, str) or not isinstance(auth_token, str):
        return False
    if resource not in ("backup", "restore"):
        return False

    resource_path = "backup-logs" if resource == "backup" else "restore-logs"
    url = f"{api_url.rstrip('/')}/{resource_path}/{operation_id}/progress"
    payload = {
        "operation_id": str(operation_id),
        "progress": 0,
        "status": status,
        "stage": stage,
        "error_message": message[:2000],
        "logs": [message[:2000]],
    }
    for attempt in range(attempts):
        try:
            timeout = aiohttp.ClientTimeout(total=10)
            async with trusted_session(timeout=timeout) as session:
                async with session.put(
                    url,
                    json=payload,
                    headers={"Authorization": f"Bearer {auth_token}"},
                ) as response:
                    await response.read()
                    if getattr(response, "status", 200) < 400:
                        return True
        except Exception:
            pass
        if attempt + 1 < attempts:
            await asyncio.sleep(2**attempt)
    return False


