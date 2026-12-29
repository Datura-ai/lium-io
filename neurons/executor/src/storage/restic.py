from __future__ import annotations

import base64
import io
import json
import os
import queue
import signal
import subprocess
import sys
import tarfile
import threading
import time
from datetime import datetime, timedelta, timezone
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import IO

from storage.models import (
    AWS_S3_ENDPOINT,
    OperationResultQuality,
    StorageAction,
    StorageEngine,
    StorageOperationSpec,
    WorkspaceMode,
)
from storage.reporting import ERRORS_SUMMARY, VANISHED_FILE, StorageEventReporter
from storage.safe_path import NOT_A_DIRECTORY_EXIT, SYMLINK_EXIT, safe_enter_command
from storage.workspace import (
    DockerUserNamespaceWorkspace,
    DockerVolumeWorkspace,
    LocalWorkspace,
    NamespaceWorkspace,
    ResolvedWorkspace,
)

RESTORE_CHECKPOINT_PREFIX = "LIUM_RESTORE_CHECKPOINT_"
TAR_RECORD_SIZE_BYTES = 20 * 512
TAR_CHECKPOINT_RECORDS = 1024
MEBIBYTE = 1024 * 1024
# Holds restic's cache too: about 190 bytes per file for folder lists and index, and restic fails when it is full.
RESTIC_TMPFS_BYTES = 2048 * MEBIBYTE
RESTIC_CACHE_DIR = "/tmp/restic-cache"
# DAH-2002: bound the helper so a backup cannot OOM the rental. Measured restic 0.19.1 peak RSS: 0.41 GiB at
# 2M files, ~125 B per extra file; bytes barely matter (20 GiB file: 0.17 GiB). 4g covers ~30M files.
# restic sizes its worker pools from GOMAXPROCS (~7.5 MiB per CPU); unpinned, 192+ CPU hosts hit 4g in seconds.
RESTIC_HELPER_GOMAXPROCS = "8"
RESTIC_HELPER_MEMORY = "4g"
# restic restore loads the whole repository index before writing a byte, so its memory follows the repository,
# not the restore. Restores that ran uncapped were SIGKILLed under 4g in restic's scan; 16g is unmeasured headroom,
# limited to a quarter of host RAM so small hosts keep room for the rental, never under the 4g backups get.
# oom-score-adj 1000 still makes the helper the first victim. Legacy tar restores load no index and keep 4g.
RESTIC_RESTORE_HELPER_MAX_MIB = 16 * 1024
RESTIC_HELPER_MIN_MIB = 4 * 1024
MEMINFO_PATH = "/proc/meminfo"
# Highest OOM score: the kernel kills the helper before the rental.
RESTIC_HELPER_OOM_SCORE_ADJ = "1000"
RESTIC_HELPER_GOGC = "50"
RESTIC_RESTORE_CONNECTIONS = 16
SIGKILL_EXIT = 137
# restic alone retries unreachable storage for 15 minutes; a pod that is gone does not wait for that
SAVED_SNAPSHOT_LOOKUP_SECONDS = 60
HELPER_LABEL = "lium.backup-helper"
# Set on helpers whose entrypoint is storage_runner.py: they report for themselves and outlive the executor.
WRAPPER_LABEL = "lium.storage-wrapper"
HELPER_VOLUME_ROOT = "/workspace"
# The operation spec, by name only: its value comes from the launching process's environment, never argv.
# DAH-5893 (review, Pixel): the detached helper gets its spec (repository keys, restic password, reporter token)
# through `docker exec` stdin into this tmpfs, never its config: `docker inspect` shows no secret, and the tmpfs
# is discarded when the helper stops, so nothing readable is left on the host once it ends
HELPER_SPEC_DIR = "/run/lium-storage-spec"
HELPER_SPEC_PATH = f"{HELPER_SPEC_DIR}/spec.json"
HELPER_SPEC_WAIT_SECONDS = 60
# written to a .part then renamed, so the helper never reads half a spec
_WRITE_HELPER_SPEC = (
    "import os, sys\n"
    "path = sys.argv[1]\n"
    "fd = os.open(path + '.part', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)\n"
    "os.write(fd, sys.stdin.buffer.read())\n"
    "os.close(fd)\n"
    "os.rename(path + '.part', path)\n"
)
# DAH-7914: restic reads a plain volume the pod can change mid-walk (a directory swapped for a symlink), while its own
# environment holds the repository credentials (/proc/self/environ) and the spec tmpfs held the spec. As rental_exec.py
# does for encrypted pods, restic gets a private mount namespace where tmpfs covers /proc and the spec directory, so no
# path in its view reaches a secret; CAP_SYS_ADMIN leaves the bounding set first, so restic cannot unmount them.
HELPER_HIDDEN_PATHS = ("/proc", HELPER_SPEC_DIR)
_HIDE_HELPER_SECRETS = r"""
import ctypes, os, sys
CLONE_NEWNS, MS_NOSUID, MS_NODEV, MS_NOEXEC, MS_REC, MS_PRIVATE = 0x00020000, 2, 4, 8, 16384, 1 << 18
PR_CAPBSET_DROP, CAP_SYS_ADMIN = 24, 21
libc = ctypes.CDLL(None, use_errno=True)
libc.mount.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_ulong, ctypes.c_void_p]
def check(result, name):
    if result != 0:
        error = ctypes.get_errno()
        os.write(2, ("hide secrets: %s: %s\n" % (name, os.strerror(error))).encode())
        os._exit(1)
paths, command = sys.argv[1].split(":"), sys.argv[2:]
check(libc.unshare(CLONE_NEWNS), "unshare")
check(libc.mount(None, b"/", None, MS_REC | MS_PRIVATE, None), "mount /")
for path in paths:
    check(libc.mount(b"tmpfs", path.encode(), b"tmpfs", MS_NOSUID | MS_NODEV | MS_NOEXEC, b"size=1m,mode=0700"), path)
check(libc.prctl(PR_CAPBSET_DROP, CAP_SYS_ADMIN, 0, 0, 0), "drop CAP_SYS_ADMIN")
os.execvp(command[0], command)
"""
# The helper's image has no copy of a runner the validator staged in a temporary directory: the launching runner
# sends its own files through `docker exec` stdin into the helper's /tmp tmpfs, and the helper's entrypoint waits for
# them. So the helper always runs the code that launched it, wherever that code lives.
HELPER_RUNNER_DIR = "/tmp/lium-storage-runner"
HELPER_RUNNER_WAIT_SECONDS = 60
_AWAIT_HELPER_RUNNER = (
    "import os, signal, sys, time\n"
    # PID 1 ignores a SIGTERM it has no handler for: a cancel that lands during the wait must still end the helper
    "signal.signal(signal.SIGTERM, lambda *_: sys.exit(130))\n"
    f"deadline = time.monotonic() + {HELPER_RUNNER_WAIT_SECONDS}\n"
    "while not os.path.exists(sys.argv[1]):\n"
    "    if time.monotonic() > deadline:\n"
    "        sys.exit('the storage helper never got its runner')\n"
    "    time.sleep(0.1)\n"
    "os.execv(sys.executable, [sys.executable, '-E', '-s', '-B', *sys.argv[1:]])\n"
)
# unpacked beside the target then renamed, so the entrypoint never starts half a runner
_UNPACK_HELPER_RUNNER = (
    "import base64, io, os, sys, tarfile\n"
    "target = sys.argv[1]\n"
    "with tarfile.open(fileobj=io.BytesIO(base64.b64decode(sys.stdin.read()))) as archive:\n"
    "    archive.extractall(target + '.part', filter='data')\n"
    "os.rename(target + '.part', target)\n"
)
CGROUP_MEMORY_EVENTS = "/sys/fs/cgroup/memory.events"
STALE_HELPER_AGE = timedelta(minutes=10)
# Without `|| exit`, a failed cd leaves sh in the helper's own directory and restic backs that up instead.
# sh's own cd error is dropped: StorageEventReporter keeps the first diagnostic, which must be ours.
# Runs the backup inside a helper (docker volume or encrypted namespace). A missing or empty path exits 66 before
# restic starts, so nothing is uploaded (DAH-2002); a path that is not a directory fails.
BACKUP_SOURCE_MISSING_EXIT = 66
# DAH-6447: encrypted backups and restores run restic as a process of the rental (its user, mount and network
# namespaces, not its PID namespace) through this launcher; see storage/rental_exec.py.
with open(os.path.join(os.path.dirname(__file__), "rental_exec.py"), encoding="utf-8") as _launcher:
    RENTAL_EXEC_SOURCE = _launcher.read()
# the rental image may have no CA bundle; Go reads SSL_CERT_FILE
CA_BUNDLE = "/etc/ssl/certs/ca-certificates.crt"

# restic 0.19.1 prints this as the exit_error JSON "message" with --json, else as a plain stderr line
SNAPSHOT_EMPTY_MESSAGE = "Fatal: unable to save snapshot: snapshot is empty"

def remove_stale_model_cache_links(root: Path) -> int:
    """Delete symlinks under root that point into a gocryptfs cipherdir a plain restore cannot see."""
    removed = 0
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for name in (*dirnames, *filenames):
            path = Path(dirpath, name)
            if not path.is_symlink():
                continue
            try:
                target = os.readlink(path)
            except OSError:
                continue
            if target.startswith("/lium-cipher/"):
                try:
                    path.unlink()
                except OSError:
                    continue
                removed += 1
    return removed


def restic_restore_helper_memory(meminfo_path: str = MEMINFO_PATH) -> str:
    try:
        with open(meminfo_path, encoding="ascii") as meminfo:
            total_kib = next(int(line.split()[1]) for line in meminfo if line.startswith("MemTotal:"))
    except (OSError, ValueError, IndexError, StopIteration):
        return RESTIC_HELPER_MEMORY
    quarter_mib = total_kib // 4 // 1024
    return f"{max(RESTIC_HELPER_MIN_MIB, min(RESTIC_RESTORE_HELPER_MAX_MIB, quarter_mib))}m"


class ResticOperationError(RuntimeError):
    def __init__(self, message: str, *, error_code: str | None = None) -> None:
        super().__init__(message)
        self.error_code = error_code


class StorageOperationCancelled(RuntimeError):
    pass


class CredentialsExpired(ResticOperationError):
    pass


# DAH-4945: the backend renews scoped credentials up to 4 sessions' worth after the backup started.
CREDENTIAL_RENEWALS = 3
# one rerun after an S3 network timeout: restic keeps the packs it already uploaded, so the rerun sends only the rest
TRANSIENT_UPLOAD_RERUNS = 1


@dataclass(frozen=True)
class ResticResult:
    status: str
    result_quality: OperationResultQuality | None
    snapshot_id: str | None
    exit_code: int
    error_code: str | None = None


@dataclass(frozen=True)
class RestoreStats:
    total_size: int
    total_file_count: int


class JsonEventWriter:
    def __init__(
        self,
        operation_id: str,
        progress_interval_seconds: float,
        heartbeat_interval_seconds: float = 30.0,
        output: IO[str] = sys.stdout,
        clock: Callable[[], float] = time.monotonic,
        reporter: StorageEventReporter | None = None,
        cancellation_probe: Callable[[], bool] | None = None,
    ) -> None:
        self._operation_id = operation_id
        self._progress_interval_seconds = progress_interval_seconds
        self._heartbeat_interval_seconds = heartbeat_interval_seconds
        self._output = output
        self._clock = clock
        self._last_progress_at: float | None = None
        self._last_heartbeat_at = self._clock()
        self._reporter = reporter
        self._cancellation_probe = cancellation_probe

    def restic_event(self, payload: Mapping[str, object]) -> None:
        message_type = payload.get("message_type")
        if message_type == "status" and not self._progress_due():
            return
        self._write(
            {"event": "restic", "operation_id": self._operation_id, "payload": dict(payload)}
        )

    def diagnostic(self, message: str) -> None:
        self._write({"event": "diagnostic", "operation_id": self._operation_id, "message": message})

    def log(self, message: str) -> None:
        """operation log only; never becomes the stored error"""
        self._write({"event": "log", "operation_id": self._operation_id, "message": message})

    def rerun(self) -> None:
        """the next restic run starts over: its own failure, not this one's, describes the operation"""
        self._write({"event": "rerun", "operation_id": self._operation_id})

    def stage(self, stage: str) -> None:
        self._write({"event": "stage", "operation_id": self._operation_id, "stage": stage})

    def heartbeat_if_due(self) -> None:
        now = self._clock()
        if now - self._last_heartbeat_at < self._heartbeat_interval_seconds:
            return
        self._last_heartbeat_at = now
        self._write({"event": "heartbeat", "operation_id": self._operation_id})

    @property
    def heartbeat_interval_seconds(self) -> float:
        return self._heartbeat_interval_seconds

    @property
    def reporter(self) -> StorageEventReporter | None:
        return self._reporter

    @property
    def cancellation_requested(self) -> bool:
        return bool(
            (self._reporter and self._reporter.cancel_requested)
            or (self._cancellation_probe and self._cancellation_probe())
        )

    def result(self, result: ResticResult) -> None:
        self._write(
            {
                "event": "result",
                "operation_id": self._operation_id,
                "status": result.status,
                "result_quality": result.result_quality.value if result.result_quality else None,
                "snapshot_id": result.snapshot_id,
                "exit_code": result.exit_code,
                "error_code": result.error_code,
            }
        )

    def _progress_due(self) -> bool:
        now = self._clock()
        if (
            self._last_progress_at is None
            or now - self._last_progress_at >= self._progress_interval_seconds
        ):
            self._last_progress_at = now
            return True
        return False

    def _write(self, payload: Mapping[str, object]) -> None:
        self._output.write(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
        self._output.flush()
        if self._reporter:
            self._reporter.send(payload)


def _runner_archive(runner: Path) -> str:
    """The runner script and the storage package beside it, as the base64 tar the helper unpacks."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        archive.add(runner, runner.name)
        for module in sorted((runner.parent / "storage").glob("*.py")):
            archive.add(module, f"storage/{module.name}")
    return base64.b64encode(buffer.getvalue()).decode()


class ResticStorageRunner:
    def __init__(
        self,
        operation: StorageOperationSpec,
        workspace: ResolvedWorkspace,
        restic_binary: str = "/usr/local/bin/restic",
        docker_binary: str = "/usr/bin/docker",
        event_writer: JsonEventWriter | None = None,
    ) -> None:
        self._operation = operation
        self._workspace = workspace
        self._restic_binary = restic_binary
        self._docker_binary = docker_binary
        self._events = event_writer or JsonEventWriter(
            str(operation.operation_id),
            operation.progress_interval_seconds,
            operation.heartbeat_interval_seconds,
        )
        self._environment = self._build_environment()
        self._snapshot_empty = False
        self._deferred_pod_error: ResticOperationError | None = None
        self._last_error_text = ""
        self._restore_errors: list[tuple[str, str]] = []  # (item, message without the item)

    def run(self) -> ResticResult:
        if self._operation.engine is StorageEngine.RESTIC:
            if self._operation.action is StorageAction.BACKUP:
                self._ensure_repository_for_backup()
            else:
                self._require_repository_for_restore()
        if self._operation.action is StorageAction.BACKUP:
            result = self._backup()
        else:
            result = self._restore()
            if isinstance(self._workspace, LocalWorkspace):
                removed = remove_stale_model_cache_links(self._workspace.path)
                if removed:
                    self._events.diagnostic(
                        f"removed {removed} model-cache symlink(s) that point into /lium-cipher"
                    )
        self._events.result(result)
        return result

    def _ensure_repository_for_backup(self) -> None:
        # A newly attached IAM policy can briefly return Access Denied while AWS
        # propagates it. Share one three-minute readiness window across setup.
        repository_readiness_deadline = time.monotonic() + 180.0
        repository_probe = self._run_repository_command_with_retry(
            ["snapshots", "--json"],
            repository_command_name="probe",
            retry_deadline=repository_readiness_deadline,
            accepted_exit_codes=(0, 10),
        )
        if repository_probe.returncode not in (0, 10) and _connection_closed(
            self._redacted_repository_failure_detail(repository_probe)
        ):
            # restic already spent ~15 min retrying, past the readiness window; probe once more on a fresh one.
            repository_probe = self._run_repository_command_with_retry(
                ["snapshots", "--json"],
                repository_command_name="probe",
                retry_deadline=time.monotonic() + 180.0,
                accepted_exit_codes=(0, 10),
            )
        if repository_probe.returncode == 0:
            return
        if repository_probe.returncode != 10:
            failure_detail = self._redacted_repository_failure_detail(repository_probe)
            raise ResticOperationError(
                "restic repository probe failed with exit "
                f"{repository_probe.returncode}: {failure_detail}"
            )

        repository_initialization = self._run_repository_command_with_retry(
            ["init", "--json"],
            repository_command_name="initialization",
            retry_deadline=repository_readiness_deadline,
        )
        if repository_initialization.returncode == 0:
            return

        # Initialization may have succeeded even if its response was lost. Probe
        # again before retrying so we never initialize an existing repository.
        repository_confirmation = self._run_repository_command_with_retry(
            ["snapshots", "--json"],
            repository_command_name="post-initialization probe",
            retry_deadline=repository_readiness_deadline,
            accepted_exit_codes=(0, 10),
        )
        if repository_confirmation.returncode != 0:
            failure_detail = self._redacted_repository_failure_detail(repository_initialization)
            raise ResticOperationError(
                f"restic repository initialization failed: {failure_detail}"
            )

    def _run_repository_command_with_retry(
        self,
        restic_arguments: list[str],
        *,
        repository_command_name: str,
        retry_deadline: float,
        accepted_exit_codes: tuple[int, ...] = (0,),
    ) -> subprocess.CompletedProcess[str]:
        # Start with a short delay so newly propagated permissions recover quickly.
        retry_delay_seconds = 2.0
        while True:
            self._raise_if_cancellation_requested()
            repository_command_result = self._run_repository_command(restic_arguments)
            if repository_command_result.returncode in accepted_exit_codes:
                return repository_command_result

            failure_detail = self._redacted_repository_failure_detail(repository_command_result)
            if not _is_retryable_repository_failure(failure_detail):
                return repository_command_result
            remaining_retry_seconds = retry_deadline - time.monotonic()
            if remaining_retry_seconds <= 0:
                self._log_transient_repository_failure(
                    repository_command_name,
                    failure_detail,
                    retry_delay_seconds=None,
                )
                raise ResticOperationError(
                    "Backup storage was not ready after retrying: "
                    f"{failure_detail}"
                ) from None
            wait_seconds = min(retry_delay_seconds, remaining_retry_seconds)
            self._log_transient_repository_failure(
                repository_command_name,
                failure_detail,
                retry_delay_seconds=wait_seconds,
            )
            self._wait_before_repository_retry(wait_seconds)
            # Avoid hammering S3 while still checking readiness at least every 30 seconds.
            retry_delay_seconds = min(retry_delay_seconds * 2, 30.0)

    def _run_repository_command(self, restic_arguments: list[str]) -> subprocess.CompletedProcess[str]:
        # runs in the helper, on the default bridge: the executor's compose-network DNS is not involved
        return self._supervised_run(self._restic_command(restic_arguments))

    def _supervised_run(self, command: list[str]) -> subprocess.CompletedProcess[str]:
        # restic retries S3 for ~15 min on its own; heartbeat meanwhile so the backend does not mark the run stale.
        # shortcut: on cancellation the read-only restic child is left to exit by itself; use Popen if that matters.
        results: queue.Queue[subprocess.CompletedProcess[str] | BaseException] = queue.Queue()

        def run() -> None:
            try:
                results.put(
                    subprocess.run(command, env=self._environment, capture_output=True, text=True)
                )
            except BaseException as error:  # noqa: BLE001 - re-raised in the caller's thread
                results.put(error)

        threading.Thread(target=run, name="restic-repository-command", daemon=True).start()
        while True:
            try:
                result = results.get(timeout=1.0)
            except queue.Empty:
                self._events.heartbeat_if_due()
                self._raise_if_cancellation_requested()
                continue
            if isinstance(result, BaseException):
                raise result
            return result

    def _redacted_repository_failure_detail(
        self,
        repository_command_result: subprocess.CompletedProcess[str],
    ) -> str:
        command_output = repository_command_result.stderr or repository_command_result.stdout
        return _redact(command_output, self._secret_values())

    def _wait_before_repository_retry(self, delay_seconds: float) -> None:
        deadline = time.monotonic() + delay_seconds
        while True:
            self._raise_if_cancellation_requested()
            self._events.heartbeat_if_due()
            remaining_seconds = deadline - time.monotonic()
            if remaining_seconds <= 0:
                return
            # Wake every second so cancellation and heartbeats remain responsive.
            time.sleep(min(1.0, remaining_seconds))

    def _raise_if_cancellation_requested(self) -> None:
        if self._events.cancellation_requested:
            raise StorageOperationCancelled("storage operation cancellation requested")
        self._raise_if_pod_gone()

    def _raise_if_pod_gone(self, process: subprocess.Popen[str] | None = None) -> None:
        """restic would go on for 15 minutes and more in the network of a pod that is gone"""
        if self._deferred_pod_error or not isinstance(self._workspace, NamespaceWorkspace):
            return
        if process is not None and process.poll() is not None:
            return
        try:
            cgroup = Path("/proc", str(self._workspace.pid), "cgroup").read_text()
        except (FileNotFoundError, ProcessLookupError):
            cgroup = ""
        if self._workspace.container_id not in cgroup:  # the PID can belong to another process by now
            if process is None or process.poll() is None:
                error = ResticOperationError("the pod stopped or was removed before the operation finished")
                if process is None or self._operation.action is not StorageAction.BACKUP:
                    raise error
                self._deferred_pod_error = error
                self._terminate_process(process)

    def _log_transient_repository_failure(
        self,
        repository_command_name: str,
        failure_detail: str,
        *,
        retry_delay_seconds: float | None,
    ) -> None:
        retry_status = (
            f"; retrying in {retry_delay_seconds:g}s"
            if retry_delay_seconds is not None
            else "; retries exhausted"
        )
        print(
            "Transient repository "
            f"{repository_command_name} failure{retry_status}: {failure_detail}",
            file=sys.stderr,
            flush=True,
        )

    def _require_repository_for_restore(self) -> None:
        # Restore is read-only: a missing source must fail instead of creating an
        # empty repository at the requested prefix.
        snapshot_id = self._operation.snapshot_id
        if not snapshot_id:
            raise ResticOperationError("restore requires a snapshot ID")
        probe = self._run_repository_command(["snapshots", "--json", "--", snapshot_id])
        if probe.returncode == 10:
            raise ResticOperationError(
                "backup repository does not exist",
                error_code="RESTIC_REPOSITORY_MISSING",
            )
        if probe.returncode != 0:
            detail = _redact(probe.stderr or probe.stdout, self._secret_values())
            raise ResticOperationError(
                f"backup repository probe failed with exit {probe.returncode}: {detail}"
            )
        try:
            snapshots = json.loads(probe.stdout)
        except json.JSONDecodeError as error:
            raise ResticOperationError("backup repository probe returned invalid JSON") from error
        if not isinstance(snapshots, list) or not any(
            isinstance(snapshot, dict)
            and isinstance(snapshot.get("id"), str)
            and snapshot["id"].startswith(snapshot_id)
            for snapshot in snapshots
        ):
            raise ResticOperationError(
                f"backup snapshot {snapshot_id} does not exist",
                error_code="RESTIC_SNAPSHOT_MISSING",
            )

    def _backup(self) -> ResticResult:
        if self._operation.engine is not StorageEngine.RESTIC:
            raise ResticOperationError("new backups require the restic engine")
        outside_volume = self._operation.workspace.mode is WorkspaceMode.CONTAINER
        command = [
            "backup",
            "--json",
            "--host",
            # a plain volume is /workspace in its helper: a pod's own /workspace must not get its snapshot as parent
            f"lium-pod-{self._operation.pod_id}{'-container' if outside_volume else ''}",
            "--tag",
            f"lium-operation:{self._operation.operation_id}",
            *(f"--exclude={pattern}" for pattern in self._operation.workspace.exclude_patterns),
            # DAH-8883: "/" is the container's own disk, without /proc, the volume and other mounts
            *(["--one-file-system"] if outside_volume else []),
            ".",
        ]
        # DAH-2002/DAH-4693: a missing, empty or fully excluded path is a no-op, not a failed run
        nothing = ResticResult("COMPLETED", OperationResultQuality.EMPTY, None, 0)
        # the missing/empty check is the walker's (exit 66), which never follows a renter symlink
        renewals = reruns = 0
        while True:
            self._last_error_text = ""
            try:
                exit_code, summary = self._stream(command, working_directory=True)
            except CredentialsExpired:
                if renewals >= CREDENTIAL_RENEWALS:
                    raise
                renewals += 1
                # restic resumes from the blobs its repository already indexed
                if not self._renew_credentials():
                    raise ResticOperationError("storage credentials expired and could not be renewed")
                self._events.diagnostic("storage credentials expired; renewed them, restarting the backup")
                continue
            if self._deferred_pod_error and not _snapshot_id(summary):
                summary = self._saved_snapshot(can_renew=renewals < CREDENTIAL_RENEWALS)
                if summary is None:
                    self._events.rerun()  # restic's own shutdown error must not hide the reason
                    raise self._deferred_pod_error
            if (
                exit_code not in (0, 3, SIGKILL_EXIT)
                and not _snapshot_id(summary)
                and reruns < TRANSIENT_UPLOAD_RERUNS
                and _transient_upload_failure(self._last_error_text)
            ):
                reruns += 1
                self._events.rerun()
                continue
            break
        snapshot_id = _snapshot_id(summary)
        # DAH-4693: an empty snapshot is a no-op only when excludes removed every file
        snapshot_empty = self._snapshot_empty and bool(self._operation.workspace.exclude_patterns)
        if (exit_code == BACKUP_SOURCE_MISSING_EXIT or snapshot_empty) and not snapshot_id:
            return nothing
        if exit_code == 0 and snapshot_id:
            return ResticResult("COMPLETED", OperationResultQuality.FULL, snapshot_id, exit_code)
        if (exit_code == 3 or self._deferred_pod_error) and snapshot_id:
            return ResticResult("COMPLETED", OperationResultQuality.PARTIAL, snapshot_id, exit_code)
        if exit_code == SIGKILL_EXIT:
            raise ResticOperationError(self._killed_helper_message("backup"))
        if exit_code == SYMLINK_EXIT and not snapshot_id:
            raise ResticOperationError("the backup path leads through a symlink, which is not followed")
        if exit_code == NOT_A_DIRECTORY_EXIT and not snapshot_id:
            raise ResticOperationError("the backup path is not a directory")
        raise ResticOperationError(
            f"restic backup failed with exit {exit_code}"
            + (" without a snapshot ID" if not snapshot_id else "")
        )

    def _snapshot_listing(self, command: list[str], deadline: float) -> tuple[bytes | None, bool]:
        with subprocess.Popen(command, env=self._environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as lookup:
            try:
                while True:
                    try:
                        printed, errors = lookup.communicate(timeout=min(1.0, deadline - time.monotonic()))
                    except subprocess.TimeoutExpired as late:
                        printed, errors = late.stdout, late.stderr
                    lines = (errors or b"").splitlines() + (printed or b"").splitlines()
                    expired = any(_lookup_expired(line) for line in lines)
                    if lookup.returncode is not None or expired or time.monotonic() >= deadline:
                        return printed, expired
                    self._events.heartbeat_if_due()
                    self._raise_if_cancellation_requested()
            finally:
                if lookup.poll() is None:
                    lookup.kill()

    def _saved_snapshot(self, *, can_renew: bool) -> Mapping[str, object] | None:
        """restic saves the snapshot before it prints the summary: one stopped in between is found by its tag"""
        tag = f"lium-operation:{self._operation.operation_id}"
        command = self._restic_command(["snapshots", "--json", "--tag", tag])
        deadline = time.monotonic() + SAVED_SNAPSHOT_LOOKUP_SECONDS
        while True:
            self._raise_if_cancellation_requested()
            printed, expired = self._snapshot_listing(command, deadline)
            # a printed list counts however restic ended: removing its lock afterwards can fail or hang
            try:
                snapshots = json.loads(printed or "[]")
            except ValueError:
                snapshots = None
            if snapshots and isinstance(snapshots, list):
                break
            if not expired or not can_renew or not self._operation.repository.session_token:
                return None
            if not self._renew_credentials(deadline=deadline) or time.monotonic() >= deadline:
                return None
            can_renew = False
        saved = snapshots[-1]
        summary = {**(saved.get("summary") or {}), "message_type": "summary", "snapshot_id": saved["id"]}
        self._events.restic_event(summary)  # the backend gets the file and byte counts too
        return summary

    def _renew_credentials(self, *, deadline: float | None = None) -> bool:
        reporter = self._events.reporter
        credentials = reporter.renew_credentials(deadline=deadline) if reporter else None
        if not credentials:
            return False
        self._operation = replace(
            self._operation, repository=replace(self._operation.repository, **credentials)
        )
        self._environment = self._build_environment()
        return True

    def _restore(self) -> ResticResult:
        if self._operation.engine is StorageEngine.TAR_AWS_CLI:
            return self._restore_legacy_archive()
        snapshot_id = self._operation.snapshot_id
        if not snapshot_id:
            raise ResticOperationError("restore requires a snapshot ID")
        command, cwd = self._restore_execution_command(snapshot_id)
        exit_code, summary = self._stream_command(command, cwd)
        if exit_code == SIGKILL_EXIT:
            raise ResticOperationError(self._killed_helper_message("restore"))
        if exit_code == SYMLINK_EXIT:
            raise ResticOperationError("the restore target leads through a symlink, which is not followed")
        # restic exits 1 when some files failed (e.g. the live workload removed a dir mid-restore), but also on
        # disk-full and repository errors: only vanished-file errors count as PARTIAL, however many
        # restic counts files it wrote, even ones removed afterwards: the files left are the total less the distinct
        # failed items, and a restore whose whole target vanished has none left
        total_files = (summary or {}).get("total_files")
        failed_items = len({item for item, text in self._restore_errors if not ERRORS_SUMMARY.match(text.strip())})
        if (
            exit_code == 1
            and isinstance(total_files, int)
            and total_files > failed_items
            and _only_vanished_files(self._restore_errors)
        ):
            self._events.stage("FINALIZING")
            return ResticResult("COMPLETED", OperationResultQuality.PARTIAL, snapshot_id, exit_code)
        if exit_code != 0:
            raise ResticOperationError(f"restic restore failed with exit {exit_code}")
        self._events.stage("FINALIZING")
        return ResticResult("COMPLETED", OperationResultQuality.FULL, snapshot_id, exit_code)

    def _restore_legacy_archive(self) -> ResticResult:
        object_key = self._operation.legacy_object_key
        if not object_key:
            raise ResticOperationError("legacy restore requires an object key")
        restore_stats = RestoreStats(
            total_size=self._operation.legacy_object_size_bytes or 0,
            total_file_count=0,
        )
        command, cwd = self._legacy_restore_execution_command(object_key)
        exit_code, _ = self._stream_command(command, cwd, restore_stats=restore_stats)
        if exit_code != 0:
            raise ResticOperationError(f"legacy restore failed with exit {exit_code}")
        self._events.restic_event(
            {
                "message_type": "summary",
                "percent_done": 1,
                "total_files": 0,
                "files_restored": 0,
                "total_bytes": restore_stats.total_size,
                "bytes_restored": restore_stats.total_size,
            }
        )
        self._events.stage("FINALIZING")
        return ResticResult("COMPLETED", OperationResultQuality.FULL, None, exit_code)

    def _stream(
        self,
        restic_arguments: list[str],
        working_directory: bool,
    ) -> tuple[int, Mapping[str, object] | None]:
        command, cwd = self._execution_command(restic_arguments, working_directory)
        return self._stream_command(command, cwd)

    def _stream_command(
        self,
        command: list[str],
        cwd: str | None,
        *,
        restore_stats: RestoreStats | None = None,
    ) -> tuple[int, Mapping[str, object] | None]:
        started_at = time.monotonic()
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=self._environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        summary: Mapping[str, object] | None = None
        if process.stdout is None:
            process.kill()
            raise ResticOperationError("restic output stream was not created")

        output_lines: queue.Queue[str | None] = queue.Queue()

        def read_output() -> None:
            try:
                for raw_line in process.stdout:
                    output_lines.put(raw_line)
            finally:
                output_lines.put(None)

        output_reader = threading.Thread(target=read_output, name="restic-output", daemon=True)
        output_reader.start()

        try:
            while True:
                try:
                    raw_line = output_lines.get(
                        timeout=min(self._events.heartbeat_interval_seconds, 1.0)
                    )
                except queue.Empty:
                    self._events.heartbeat_if_due()
                    self._cancel_if_requested(process)
                    continue
                if raw_line is None:
                    break
                line = raw_line.strip()
                if not line:
                    continue
                # DAH-4693: restic refuses to save an empty snapshot (plain-text form)
                self._snapshot_empty = self._snapshot_empty or line == SNAPSHOT_EMPTY_MESSAGE
                checkpoint = _restore_checkpoint(line)
                if checkpoint is not None and restore_stats is not None:
                    self._events.restic_event(
                        _restore_progress(checkpoint, restore_stats, time.monotonic() - started_at)
                    )
                    self._events.heartbeat_if_due()
                    self._cancel_if_requested(process)
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    if not _snapshot_id(summary):
                        self._raise_if_credentials_expired(line)
                        if line.startswith("Fatal:"):
                            self._last_error_text = line
                    self._events.diagnostic(_redact(line, self._secret_values()))
                    continue
                if not isinstance(payload, dict):
                    self._events.diagnostic("restic emitted a non-object JSON message")
                    continue
                if payload.get("message_type") == "exit_error" and payload.get("message") == SNAPSHOT_EMPTY_MESSAGE:
                    self._snapshot_empty = True
                # an expiry after the summary (restic's lock cleanup) must not rerun a finished backup
                if not _snapshot_id(summary):
                    self._raise_if_credentials_expired(_error_text(payload))
                    self._last_error_text = _error_text(payload) or self._last_error_text
                if payload.get("message_type") in ("error", "exit_error"):
                    item = payload.get("item")
                    text = _error_text(payload)
                    self._restore_errors.append((item if isinstance(item, str) and item else text, text))
                self._events.restic_event(payload)
                self._events.heartbeat_if_due()
                if payload.get("message_type") == "summary":
                    summary = payload
                self._cancel_if_requested(process)

            exit_code = process.wait()
            # a child killed by a signal (inside the helper restic is a direct child): the shell's 128+N form
            return (128 - exit_code if exit_code < 0 else exit_code), summary
        except StorageOperationCancelled:
            if process.poll() is None:  # SIGTERM to the runner, not a cancel that already stopped it
                self._terminate_process(process)
            raise
        except Exception:
            self._terminate_process(process)
            raise
        finally:
            output_reader.join(timeout=1)

    def _raise_if_credentials_expired(self, error_text: str) -> None:
        # restic 0.19 retries an expired session for 15 minutes before failing; stop it now
        if not self._deferred_pod_error and self._operation.repository.session_token and _credentials_expired(error_text):
            raise CredentialsExpired("storage credentials expired")

    def _cancel_if_requested(self, process: subprocess.Popen[str]) -> None:
        if not self._events.cancellation_requested:
            self._raise_if_pod_gone(process)  # the caller stops restic
            return
        self._terminate_process(process)
        raise StorageOperationCancelled("storage operation cancellation requested")

    def _terminate_process(self, process: subprocess.Popen[str]) -> None:
        if process.returncode is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=10)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)

    def _remove_stopped_helpers(self) -> None:
        # A runner killed before cleanup leaves its exited helper (and its credentials) behind. Only long-exited
        # helpers are removed: a created or running one may belong to another operation that is starting now.
        listed = subprocess.run(
            [self._docker_binary, "ps", "--all", "--quiet", "--filter", f"label={HELPER_LABEL}",
             "--filter", "status=exited"],
            capture_output=True,
            text=True,
        )
        container_ids = listed.stdout.split() if listed.returncode == 0 else []
        if not container_ids:
            return
        inspected = subprocess.run(
            [self._docker_binary, "inspect", "--format", "{{.Id}} {{.State.Status}} {{.State.FinishedAt}}",
             *container_ids],
            capture_output=True,
            text=True,
        )
        cutoff = datetime.now(timezone.utc) - STALE_HELPER_AGE
        for line in inspected.stdout.splitlines():
            fields = line.split()
            if len(fields) != 3 or fields[1] != "exited":
                continue
            try:  # FinishedAt has nanoseconds; seconds are enough for a 10-minute cutoff
                finished_at = datetime.strptime(fields[2][:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            if finished_at < cutoff:
                subprocess.run([self._docker_binary, "rm", "--force", fields[0]], capture_output=True, text=True)

    def _killed_helper_message(self, action: str) -> str:
        """Exit 137: restic was this helper's child, and the helper's own cgroup counts the OOM kills."""
        try:
            with open(CGROUP_MEMORY_EVENTS) as events:
                oom_kills = int(dict(line.split() for line in events if line.strip()).get("oom_kill", "0"))
        except (OSError, ValueError):
            oom_kills = 0
        return f"{action} ran out of memory" if oom_kills else f"{action} was killed (often out of memory)"

    def _execution_command(
        self,
        restic_arguments: list[str],
        working_directory: bool,
        mode: str = "backup",
    ) -> tuple[list[str], str | None]:
        restic_command = self._restic_command(restic_arguments)
        if isinstance(self._workspace, NamespaceWorkspace):
            # restic runs inside the rental's own root, where a renter symlink resolves in the renter's view only
            return self._rental_restic_command(restic_command[1:], working_directory), None
        if working_directory:
            # enter the path without following any renter symlink (DAH-6447), then hide every secret from restic
            return self._entered(self._secrets_hidden(restic_command), mode), None
        return restic_command, None

    def _restore_execution_command(self, snapshot_id: str) -> tuple[list[str], str | None]:
        arguments = [
            "restore",
            "--json",
            "--target",
            "." if isinstance(self._workspace, LocalWorkspace) else self._workspace_path(),
            "--sparse",
        ]
        if isinstance(self._workspace, NamespaceWorkspace):
            # User xattrs belong to customer data; only host-managed namespaces
            # that cannot be written from the rental user namespace are skipped.
            arguments.extend(["--exclude-xattr", "security.*", "--exclude-xattr", "trusted.*"])
        arguments.extend(["--", snapshot_id])
        if isinstance(self._workspace, LocalWorkspace):
            return self._execution_command(arguments, working_directory=True, mode="restore")
        return self._execution_command(arguments, working_directory=False)

    def _entered(self, command: list[str], mode: str = "restore") -> list[str]:
        """`command` run with its cwd at the workspace path, reached without following any renter symlink (DAH-6447)."""
        workspace = self._workspace
        if isinstance(workspace, NamespaceWorkspace):
            root = PurePosixPath("/proc", str(workspace.pid), "root")  # the rental's root, seen from the host-PID helper
            return safe_enter_command(root, root / workspace.path.relative_to("/"), mode, command)
        return safe_enter_command(PurePosixPath(self._volume_root()), PurePosixPath(str(workspace.path)), mode, command)

    @staticmethod
    def _secrets_hidden(command: list[str]) -> list[str]:
        """`command` run where tmpfs covers /proc and the spec directory (DAH-7914): see _HIDE_HELPER_SECRETS."""
        hidden = ":".join(HELPER_HIDDEN_PATHS)
        return ["/usr/local/bin/python3", "-I", "-S", "-c", _HIDE_HELPER_SECRETS, hidden, *command]

    def _legacy_restore_execution_command(self, object_key: str) -> tuple[list[str], str | None]:
        pipeline_script = (
            'mkdir -p -- "$4"; '
            # from /: awscli resolves `-` through getcwd, which fails in the rental's tree under an encrypted helper
            '(cd / && exec "$1" s3 cp "s3://$2/$3" - --no-progress) | '
            'tar --extract --gzip --file - --directory "$4" --strip-components=1 '
            "--preserve-permissions --same-owner --numeric-owner --xattrs --acls "
            f"--blocking-factor=20 --checkpoint={TAR_CHECKPOINT_RECORDS} "
            f"--checkpoint-action=echo={RESTORE_CHECKPOINT_PREFIX}%u"
        )
        pipeline_command = [
            "/bin/bash",
            "-o",
            "pipefail",
            "-c",
            pipeline_script,
            "bash",
            "/usr/bin/aws",
            self._operation.repository.bucket,
            object_key,
            # tar writes into ".", the target entered by safe_path (awscli is not static, so the encrypted
            # legacy restore still runs in the helper, never through a path the renter's symlinks can redirect)
            ".",
        ]
        if isinstance(self._workspace, LocalWorkspace):
            return self._entered(pipeline_command), None
        return self._nsenter_command(self._entered(pipeline_command)), None

    def _rental_restic_command(self, restic_arguments: list[str], working_directory: bool) -> list[str]:
        """DAH-6447: restic as a process of the rental (its user, mount and network namespaces), in its own root."""
        assert isinstance(self._workspace, NamespaceWorkspace)
        cwd = str(self._workspace.path) if working_directory else "/"
        return [
            "/usr/local/bin/python3",
            "-I",
            "-S",
            "-c",
            RENTAL_EXEC_SOURCE,
            str(self._workspace.pid),
            self._workspace.container_id,
            cwd,
            cwd if working_directory else "",  # the missing/empty check runs inside the rental, after joining
            self._restic_binary,
            CA_BUNDLE,
            *restic_arguments,
        ]

    def _nsenter_command(self, namespace_command: list[str]) -> list[str]:
        assert isinstance(self._workspace, NamespaceWorkspace)
        return ["/usr/bin/nsenter", "-t", str(self._workspace.pid), "-U", "--", *namespace_command]

    def launch_wrapper_helper(self, python: str, runner: str, spec_json: str) -> None:
        """Start the helper detached with storage_runner.py --in-helper as its entrypoint, and return.

        The helper then runs restic, its retries and all reporting itself, so it outlives the executor.
        """
        workspace = self._workspace
        if isinstance(workspace, DockerUserNamespaceWorkspace):
            access = [*workspace.access]
            arguments = ["--workspace", str(workspace.path), "--namespace-pid", str(workspace.pid),
                         "--container-id", workspace.container_id]
        elif isinstance(workspace, DockerVolumeWorkspace):
            volume_mode = "ro" if workspace.read_only else "rw"
            # mount rights only to cover /proc and the spec for restic (DAH-7914); far less than the encrypted helper's
            access = [
                "--security-opt", "no-new-privileges", "--cap-add", "SYS_ADMIN", "--security-opt", "apparmor=unconfined",
                "-v", f"{workspace.volume_name}:/workspace:{volume_mode}",
            ]
            arguments = ["--workspace", str(workspace.path)]
        else:
            raise ResticOperationError("the storage helper needs a docker volume or a running pod")
        # read before the helper exists: a runner file that cannot be read leaves no container behind
        runner_files = _runner_archive(Path(runner))
        self._remove_stopped_helpers()
        command = [
            *self._docker_helper_base(),
            *access,
            "--detach",
            "--label",
            f"{WRAPPER_LABEL}=1",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "--entrypoint",
            python,
            workspace.image,
            "-I",
            "-c",
            _AWAIT_HELPER_RUNNER,
            f"{HELPER_RUNNER_DIR}/{Path(runner).name}",
            "--in-helper",
            *arguments,
        ]
        started = subprocess.run(command, capture_output=True, text=True)
        if started.returncode != 0 and f'"/{self._helper_container_name()}" is already in use' in (started.stderr or ""):
            # the operation was dispatched twice within seconds: the helper that started first runs it and reports
            return
        if started.returncode == 0:
            started = subprocess.run(
                [self._docker_binary, "exec", "-i", self._helper_container_name(), python, "-I", "-c",
                 _UNPACK_HELPER_RUNNER, HELPER_RUNNER_DIR],
                input=runner_files, capture_output=True, text=True,
            )
        if started.returncode == 0:
            started = subprocess.run(
                [self._docker_binary, "exec", "-i", self._helper_container_name(), python, "-I", "-c",
                 _WRITE_HELPER_SPEC, HELPER_SPEC_PATH],
                input=spec_json, capture_output=True, text=True,
            )
        if started.returncode != 0:
            # docker run can fail after creating the container; a created helper reads as running and is never reaped
            subprocess.run(
                [self._docker_binary, "rm", "--force", self._helper_container_name()], capture_output=True, text=True
            )
            detail = _redact((started.stderr or "").strip(), self._secret_values())
            raise ResticOperationError(f"storage helper did not start: {_bounded_message(detail, 500)}")

    def follow_wrapper_helper(self) -> int:
        """For a validator that did not ask for --detach: stream the helper's events and return its exit code.

        Older validators read the runner's exit as the operation's end, so the runner must not return before the helper.
        """
        name = self._helper_container_name()
        previous = signal.signal(
            signal.SIGTERM,
            lambda *_: subprocess.run([self._docker_binary, "kill", "--signal", "TERM", name], capture_output=True),
        )
        try:
            subprocess.run([self._docker_binary, "logs", "--follow", name], stderr=subprocess.STDOUT)
            waited = subprocess.run([self._docker_binary, "wait", name], capture_output=True, text=True)
        finally:
            signal.signal(signal.SIGTERM, previous)
        subprocess.run([self._docker_binary, "rm", "--force", name], capture_output=True)
        try:
            return int(waited.stdout.strip())
        except ValueError:
            raise ResticOperationError("could not read the storage helper's exit code") from None

    def _docker_helper_base(self) -> list[str]:
        # the spec arrives in this tmpfs after the start (HELPER_SPEC_DIR); the helper keeps only its (redacted)
        # event log and exit code, which hold no secret, so the validator can read why it failed
        secrets = ["--tmpfs", f"{HELPER_SPEC_DIR}:rw,nosuid,nodev,noexec,size=1m,mode=0700"]
        logs = ["--log-driver", "json-file", "--log-opt", "max-size=10m"]
        return [
            self._docker_binary,
            "run",
            "--name",
            self._helper_container_name(),
            "--label",
            f"{HELPER_LABEL}={self._operation.operation_id}",
            *logs,
            "--memory",
            restic_restore_helper_memory()
            if self._operation.action is StorageAction.RESTORE and self._operation.engine is StorageEngine.RESTIC
            else RESTIC_HELPER_MEMORY,
            "--oom-score-adj",
            RESTIC_HELPER_OOM_SCORE_ADJ,
            "-e",
            f"GOGC={RESTIC_HELPER_GOGC}",
            "-e",
            f"GOMAXPROCS={RESTIC_HELPER_GOMAXPROCS}",
            "--read-only",
            "--tmpfs",
            f"/tmp:rw,nosuid,nodev,size={RESTIC_TMPFS_BYTES}",
            *secrets,
        ]

    def _helper_container_name(self) -> str:
        return f"lium-storage-{str(self._operation.operation_id)[:12]}"

    def _restic_command(self, arguments: list[str]) -> list[str]:
        # No --no-cache: a restore reads the folder tree twice and a backup the last one's once, one folder at a time;
        # uncached, each read is its own S3 request.
        # 64 connections gave intermittent S3 transfer tails; restic's default of 5 is slow far from the storage.
        restore = self._operation.action is StorageAction.RESTORE
        options = ["-o", f"s3.connections={RESTIC_RESTORE_CONNECTIONS}"] if restore else []
        if restore and self._operation.repository.endpoint != AWS_S3_ENDPOINT:
            # needs read access only; the backend runs one operation at a time on a repository
            options.append("--no-lock")
        return [self._restic_binary, *options, *arguments]

    def _workspace_path(self) -> str:
        return str(self._workspace.path)

    def _volume_root(self) -> str:
        """The plain volume's root as the helper sees it: safe_path walks the workspace path from here."""
        # a plain volume is mounted at /workspace in the helper
        path = PurePosixPath(str(self._workspace.path))
        return HELPER_VOLUME_ROOT if path.is_relative_to(HELPER_VOLUME_ROOT) else str(path)

    def _build_environment(self) -> dict[str, str]:
        repository = self._operation.repository
        environment = os.environ.copy()
        environment.update(
            {
                "AWS_ACCESS_KEY_ID": repository.access_key_id,
                "AWS_SECRET_ACCESS_KEY": repository.secret_access_key,
                "AWS_DEFAULT_REGION": repository.region,
                "RESTIC_REPOSITORY": repository.url_for_pod(self._operation.repository_pod_id),
                "RESTIC_CACHE_DIR": RESTIC_CACHE_DIR,
            }
        )
        if repository.password:
            environment["RESTIC_PASSWORD"] = repository.password
        else:
            environment.pop("RESTIC_PASSWORD", None)
        if repository.session_token:
            environment["AWS_SESSION_TOKEN"] = repository.session_token
        else:
            environment.pop("AWS_SESSION_TOKEN", None)
        return environment

    def _secret_values(self) -> tuple[str, ...]:
        repository = self._operation.repository
        return (
            repository.access_key_id,
            repository.secret_access_key,
            repository.session_token or "",
            repository.password or "",
        )


def _is_retryable_repository_failure(failure_detail: str) -> bool:
    # Restic treats AccessDenied as permanent and does not retry it, but AWS can
    # return it temporarily while a newly attached IAM policy is propagating.
    retryable_failure_markers = ("accessdenied",)
    # Normalization matches both "Access Denied" and compact "AccessDenied" forms.
    normalized_detail = "".join(failure_detail.casefold().split())
    return any(marker in normalized_detail for marker in retryable_failure_markers)


def _connection_closed(failure_detail: str) -> bool:
    # 28-29 Oct: 7 auto backups failed the probe on S3 "Connection closed by foreign host" in hourly bursts.
    return "connection closed by foreign host" in failure_detail.casefold()


def _transient_upload_failure(error_text: str) -> bool:
    # restic gives up on an S3 upload after its own retries; 24h on 27 Oct: 11 auto backups failed on
    # "Fatal: unable to save snapshot: client.PutObject: Put ...: request timeout", 26 Dec: 16 on other texts
    text = error_text.casefold()
    return "unable to save snapshot" in text and any(
        marker in text
        for marker in ("client.putobject", "request timeout", "i/o timeout", "connection reset", "tls handshake timeout")
    )


def _credentials_expired(error_text: str) -> bool:
    # S3: "ExpiredToken: The provided token has expired."; minio-go often prints only the message.
    # Only the last ": " component counts, so a file name like "open ExpiredToken.java: ..." never matches.
    normalized = "".join(error_text.rsplit(":", 1)[-1].casefold().split()).rstrip(".")
    return normalized in ("expiredtoken", "theprovidedtokenhasexpired")


def _lookup_expired(line: bytes) -> bool:
    try:
        payload = json.loads(line)
    except ValueError:
        return _credentials_expired(line.decode(errors="replace"))
    return isinstance(payload, dict) and _credentials_expired(_error_text(payload))


def _only_vanished_files(errors: list[tuple[str, str]]) -> bool:
    """every error is a file the workload removed mid-restore, or restic's "N errors" summary. No loss bound
    (Pixel, PR #2018): a whole deleted folder can be hundreds of files. Trade-off: a restic bug that loses files
    as "no such file or directory" would also read as PARTIAL."""
    failed = [text for _, text in errors if not ERRORS_SUMMARY.match(text.strip())]
    return bool(failed) and all(VANISHED_FILE.match(text.strip()) for text in failed)


def _error_text(payload: Mapping[str, object]) -> str:
    """the message of a restic error/exit_error event, never its file names (item, current_files)"""
    if payload.get("message_type") not in ("error", "exit_error"):
        return ""
    error = payload.get("error")
    message = error.get("message") if isinstance(error, Mapping) else payload.get("message")
    if not isinstance(message, str):
        return ""
    item = payload.get("item")
    # restic repeats the file name in the message ("open /workspace/ExpiredToken.java: permission denied")
    return message.replace(item, "") if isinstance(item, str) and item else message


def _snapshot_id(summary: Mapping[str, object] | None) -> str | None:
    if not summary:
        return None
    value = summary.get("snapshot_id")
    return value if isinstance(value, str) and value else None


def _restore_checkpoint(line: str) -> int | None:
    marker_index = line.find(RESTORE_CHECKPOINT_PREFIX)
    if marker_index < 0:
        return None
    value = line[marker_index + len(RESTORE_CHECKPOINT_PREFIX) :].strip()
    try:
        checkpoint = int(value)
    except ValueError:
        return None
    return checkpoint if checkpoint >= 0 else None


def _restore_progress(
    checkpoint: int,
    stats: RestoreStats,
    seconds_elapsed: float,
) -> dict[str, object]:
    archive_bytes = checkpoint * TAR_RECORD_SIZE_BYTES
    if stats.total_size == 0:
        percent_done = 0.99
        bytes_restored = 0
    else:
        percent_done = min(archive_bytes / stats.total_size, 0.99)
        bytes_restored = min(archive_bytes, stats.total_size)
    return {
        "message_type": "status",
        "seconds_elapsed": int(seconds_elapsed),
        "percent_done": percent_done,
        "total_files": stats.total_file_count,
        "total_bytes": stats.total_size,
        "bytes_restored": bytes_restored,
    }


def _redact(value: str, secrets: tuple[str, ...]) -> str:
    for secret in secrets:
        if secret:
            value = value.replace(secret, "[REDACTED]")
    return _bounded_message(value)


def _bounded_message(value: str, limit: int = 2000) -> str:
    compact = " ".join(value.split())
    if len(compact) <= limit:
        return compact
    return compact[:limit] + "…"
