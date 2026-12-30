from __future__ import annotations

import bz2
import hashlib
import io
import json
import os
import runpy
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path, PurePosixPath
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID

import pytest
import requests
import storage_runner
from storage import restic
from storage.models import (
    OperationResultQuality,
    OperationSpecError,
    ReporterResource,
    ReporterSpec,
    StorageAction,
    StorageOperationSpec,
)
from storage.reporting import (
    PENDING_LOGS_MAX_BYTES,
    ReportingLeaseExpired,
    StorageEventReporter,
    _newest_within_bytes,
)
from storage.restic import (
    CA_BUNDLE,
    RENTAL_EXEC_SOURCE,
    RESTIC_TMPFS_BYTES,
    JsonEventWriter,
    ResticOperationError,
    ResticResult,
    ResticStorageRunner,
    RestoreStats,
    StorageOperationCancelled,
    remove_stale_model_cache_links,
    restic_restore_helper_memory,
)
from storage.safe_path import SAFE_ENTER_SCRIPT, SYMLINK_EXIT
from storage.workspace import (
    DockerUserNamespaceWorkspace,
    DockerVolumeWorkspace,
    LocalWorkspace,
    NamespaceWorkspace,
    WorkspaceResolutionError,
    WorkspaceResolver,
)

OPERATION_ID = UUID("11111111-1111-4111-8111-111111111111")
POD_ID = UUID("22222222-2222-4222-8222-222222222222")
SNAPSHOT_ID = "a" * 64
CONTAINER_ID = "b" * 64

RUNNER = str(Path(storage_runner.__file__).resolve())


def _operation_payload(
    *,
    action: str = "backup",
    mode: str = "plain_volume",
    requested_path: str = "/root/checkpoints",
    bootstrap: bool | None = None,
) -> dict[str, object]:
    workspace: dict[str, object] = {
        "mode": mode,
        "volume_name": "customer-volume",
        "volume_path": "/root",
        "requested_path": requested_path,
    }
    if mode != "plain_volume":
        workspace["container_name"] = "rental-pod"
    if bootstrap is not None:
        workspace["bootstrap"] = bootstrap
    return {
        "operation_id": str(OPERATION_ID),
        "pod_id": str(POD_ID),
        "action": action,
        "snapshot_id": SNAPSHOT_ID if action == "restore" else None,
        "progress_interval_seconds": 0,
        "repository": {
            "bucket": "backup-bucket",
            "access_key_id": "access-key",
            "secret_access_key": "secret-key",
            "session_token": "session-token",
            "password": "repository-password",
        },
        "workspace": workspace,
    }


def test_operation_derives_repository_from_pod() -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload())

    assert operation.repository.url_for_pod(operation.pod_id) == (
        f"s3:s3.amazonaws.com/backup-bucket/restic/v1/pods/{POD_ID}"
    )


def test_legacy_s3_connection_override_is_ignored() -> None:
    payload = _operation_payload()
    repository = payload["repository"]
    assert isinstance(repository, dict)
    repository["s3_connections"] = 64

    operation = StorageOperationSpec.from_mapping(payload)
    runner = ResticStorageRunner(operation, LocalWorkspace(Path("/workspace")))

    assert "s3.connections=64" not in runner._restic_command("snapshots")


@pytest.mark.parametrize(
    "action, endpoint, no_lock",
    [
        ("restore", "https://s3.example.com", True),
        ("backup", "https://s3.example.com", False),
        ("restore", "s3.amazonaws.com", False),
    ],
)
def test_only_a_restore_from_another_s3_store_runs_without_a_lock(action: str, endpoint: str, no_lock: bool) -> None:
    payload = _operation_payload(action=action)
    payload["repository"] = {**payload["repository"], "endpoint": endpoint}  # type: ignore[dict-item]
    runner = ResticStorageRunner(StorageOperationSpec.from_mapping(payload), LocalWorkspace(Path("/workspace")))

    assert ("--no-lock" in runner._restic_command(["snapshots"])) is no_lock


def test_restore_requires_snapshot_id() -> None:
    payload = _operation_payload(action="restore")
    payload["snapshot_id"] = None

    with pytest.raises(OperationSpecError, match="snapshot_id is required"):
        StorageOperationSpec.from_mapping(payload)


def test_restore_rejects_snapshot_id_options() -> None:
    payload = _operation_payload(action="restore")
    payload["snapshot_id"] = "--password-command=malicious-command"

    with pytest.raises(OperationSpecError, match="hexadecimal restic snapshot ID"):
        StorageOperationSpec.from_mapping(payload)


def test_remove_stale_model_cache_links_removes_only_cipherdir_links(tmp_path: Path) -> None:
    blobs = tmp_path / ".ollama/models/blobs"
    blobs.parent.mkdir(parents=True)
    blobs.symlink_to("/lium-cipher/gocryptfs.longname.abc/ollama-blobs")
    foreign = tmp_path / "foreign"
    foreign.symlink_to("/tmp/not-the-cipherdir")
    real = tmp_path / "real"
    real.mkdir()

    assert remove_stale_model_cache_links(tmp_path) == 1
    assert not blobs.is_symlink()
    assert foreign.is_symlink()
    assert real.is_dir()


def test_restore_missing_repository_never_initializes_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload(action="restore"))
    commands: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> SimpleNamespace:
        commands.append(command)
        return SimpleNamespace(returncode=10, stdout="", stderr="repository does not exist")

    monkeypatch.setattr("storage.restic.subprocess.run", run)

    with pytest.raises(ResticOperationError, match="repository does not exist") as raised:
        ResticStorageRunner(operation, LocalWorkspace(tmp_path)).run()

    assert raised.value.error_code == "RESTIC_REPOSITORY_MISSING"
    assert commands
    assert commands[0][-4:] == ["snapshots", "--json", "--", SNAPSHOT_ID]
    assert all("init" not in command for command in commands)


@pytest.mark.parametrize(("needed", "refused"), [(20 * 1024**3, True), (15 * 1024**3, False), (None, False)])
def test_a_restore_outside_the_volume_is_refused_before_it_fills_the_targets_disk(
    monkeypatch: pytest.MonkeyPatch, needed: int | None, refused: bool
) -> None:
    operation = StorageOperationSpec.from_mapping(
        _operation_payload(action="restore", mode="container", requested_path="/data/new")
    )
    # this process stands in for the pod: /data/new is missing here, so the nearest folder that exists is measured
    workspace = NamespaceWorkspace(os.getpid(), CONTAINER_ID, PurePosixPath("/data/new"))
    runner = ResticStorageRunner(operation, workspace)
    snapshot = {"id": SNAPSHOT_ID, **({"summary": {"total_bytes_processed": needed}} if needed else {})}
    probe = SimpleNamespace(returncode=0, stdout=json.dumps([snapshot]), stderr="")
    monkeypatch.setattr(runner, "_run_repository_command", lambda arguments: probe)
    measured: list[Path] = []
    space = SimpleNamespace(f_bavail=15 * 1024**2, f_frsize=1024)
    monkeypatch.setattr("storage.restic.os.statvfs", lambda path: measured.append(path) or space)

    if refused:
        with pytest.raises(ResticOperationError, match="needs 20.0 GB, but /data/new has only 15.0 GB free"):
            runner._require_repository_for_restore()
    else:
        runner._require_repository_for_restore()

    assert measured[0].is_dir()


class _RetryClock:
    def __init__(self) -> None:
        self.now: float = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _repository_command_result(
    exit_code: int,
    *,
    standard_output: str = "",
    standard_error: str = "",
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=["restic"],
        returncode=exit_code,
        stdout=standard_output,
        stderr=standard_error,
    )


class _RepositoryCommandSequence:
    def __init__(self, responses: list[subprocess.CompletedProcess[str]]) -> None:
        self.commands: list[list[str]] = []
        self._responses: Iterator[subprocess.CompletedProcess[str]] = iter(responses)

    def __call__(
        self,
        command: list[str],
        **_: object,
    ) -> subprocess.CompletedProcess[str]:
        self.commands.append(command)
        return next(self._responses)


def test_backup_repository_probe_retries_transient_access_denied(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload())
    clock = _RetryClock()
    event_output = io.StringIO()
    event_writer = JsonEventWriter(
        str(OPERATION_ID),
        0,
        heartbeat_interval_seconds=1.0,
        output=event_output,
        clock=clock,
    )
    runner = ResticStorageRunner(operation, LocalWorkspace(tmp_path), event_writer=event_writer)
    repository_command_sequence = _RepositoryCommandSequence(
        [
            _repository_command_result(
                1,
                standard_error="Stat(<config/>) failed: Stat: Access Denied",
            ),
            _repository_command_result(10, standard_error="repository does not exist"),
            _repository_command_result(0, standard_output="{}"),
        ]
    )

    monkeypatch.setattr("storage.restic.subprocess.run", repository_command_sequence)
    monkeypatch.setattr("storage.restic.time.monotonic", clock)
    monkeypatch.setattr("storage.restic.time.sleep", clock.sleep)
    runner._ensure_repository_for_backup()

    assert [command[1] for command in repository_command_sequence.commands] == [
        "snapshots",
        "snapshots",
        "init",
    ]
    assert clock.now == 2.0
    assert '"event":"heartbeat"' in event_output.getvalue()


def test_backup_repository_probe_retries_closed_connection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload())
    runner = ResticStorageRunner(operation, LocalWorkspace(tmp_path))
    clock = _RetryClock()
    repository_command_sequence = _RepositoryCommandSequence(
        [
            _repository_command_result(
                1,
                standard_error='Stat: Head "https://bucket/restic/config": Connection closed by foreign host',
            ),
            _repository_command_result(0, standard_output="[]"),
        ]
    )

    def slow_restic(*args: object, **kwargs: object) -> object:
        clock.now += 900.0  # restic's own retries outlast the readiness window
        return repository_command_sequence(*args, **kwargs)

    monkeypatch.setattr("storage.restic.subprocess.run", slow_restic)
    monkeypatch.setattr("storage.restic.time.monotonic", clock)
    monkeypatch.setattr("storage.restic.time.sleep", clock.sleep)
    runner._ensure_repository_for_backup()

    assert [command[1] for command in repository_command_sequence.commands] == [
        "snapshots",
        "snapshots",
    ]


def test_slow_repository_probe_keeps_heartbeating(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload())
    event_output = io.StringIO()
    event_writer = JsonEventWriter(
        str(OPERATION_ID), 0, heartbeat_interval_seconds=0.0, output=event_output
    )
    runner = ResticStorageRunner(operation, LocalWorkspace(tmp_path), event_writer=event_writer)

    def slow_probe(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        time.sleep(1.5)
        return _repository_command_result(0, standard_output="[]")

    monkeypatch.setattr("storage.restic.subprocess.run", slow_probe)
    runner._ensure_repository_for_backup()

    assert '"event":"heartbeat"' in event_output.getvalue()


def test_backup_repository_initialization_retries_transient_access_denied(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload())
    runner = ResticStorageRunner(operation, LocalWorkspace(tmp_path))
    clock = _RetryClock()
    repository_command_sequence = _RepositoryCommandSequence(
        [
            _repository_command_result(10, standard_error="repository does not exist"),
            _repository_command_result(1, standard_error="S3 error: AccessDenied"),
            _repository_command_result(1, standard_error="repository already initialized"),
            _repository_command_result(0, standard_output="[]"),
        ]
    )

    monkeypatch.setattr("storage.restic.subprocess.run", repository_command_sequence)
    monkeypatch.setattr("storage.restic.time.monotonic", clock)
    monkeypatch.setattr("storage.restic.time.sleep", clock.sleep)
    runner._ensure_repository_for_backup()

    assert [command[1] for command in repository_command_sequence.commands] == [
        "snapshots",
        "init",
        "init",
        "snapshots",
    ]
    assert clock.now == 2.0


def test_backup_repository_retry_stops_on_cancellation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload())
    clock = _RetryClock()
    event_writer = JsonEventWriter(
        str(OPERATION_ID),
        0,
        clock=clock,
        cancellation_probe=lambda: clock.now >= 1.0,
    )
    runner = ResticStorageRunner(operation, LocalWorkspace(tmp_path), event_writer=event_writer)

    monkeypatch.setattr(
        "storage.restic.subprocess.run",
        lambda *args, **kwargs: _repository_command_result(
            1,
            standard_error="Stat: Access Denied",
        ),
    )
    monkeypatch.setattr("storage.restic.time.monotonic", clock)
    monkeypatch.setattr("storage.restic.time.sleep", clock.sleep)
    with pytest.raises(StorageOperationCancelled, match="cancellation requested"):
        runner._ensure_repository_for_backup()

    assert clock.now == 1.0


def test_backup_repository_retry_exhaustion_preserves_redacted_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload())
    runner = ResticStorageRunner(operation, LocalWorkspace(tmp_path))
    clock = _RetryClock()
    run_repository_command = MagicMock(
        return_value=_repository_command_result(
            1,
            standard_error=(
                "Stat(<config/>) failed: Stat: Access Denied for secret-key"
            ),
        )
    )

    monkeypatch.setattr("storage.restic.subprocess.run", run_repository_command)
    monkeypatch.setattr("storage.restic.time.monotonic", clock)
    monkeypatch.setattr("storage.restic.time.sleep", clock.sleep)
    with pytest.raises(ResticOperationError, match="Backup storage was not ready") as raised:
        runner._ensure_repository_for_backup()

    assert run_repository_command.call_count == 10
    assert clock.now == 180.0
    expected_error = "Stat(<config/>) failed: Stat: Access Denied for [REDACTED]"
    assert expected_error in str(raised.value)
    assert expected_error in capsys.readouterr().err
    assert "secret-key" not in str(raised.value)


@pytest.mark.parametrize(
    "detail",
    (
        "Fatal: wrong password or no key found",
        "dial tcp: lookup invalid.example: no such host",
        "The AWS Access Key Id you provided does not exist in our records.",
        "503 Service Unavailable",
    ),
)
def test_backup_repository_does_not_retry_other_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    detail: str,
) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload())
    runner = ResticStorageRunner(operation, LocalWorkspace(tmp_path))
    run_repository_command = MagicMock(
        return_value=_repository_command_result(1, standard_error=detail)
    )
    sleep_mock = MagicMock()

    monkeypatch.setattr("storage.restic.subprocess.run", run_repository_command)
    monkeypatch.setattr("storage.restic.time.sleep", sleep_mock)

    with pytest.raises(ResticOperationError, match="repository probe failed"):
        runner._ensure_repository_for_backup()

    run_repository_command.assert_called_once()
    sleep_mock.assert_not_called()


def test_requested_path_must_stay_inside_volume() -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload(requested_path="/etc"))

    with pytest.raises(WorkspaceResolutionError, match="outside volume path"):
        WorkspaceResolver(environ={"LIUM_STORAGE_HELPER_IMAGE": "executor:test"}).resolve(operation)


def test_helper_image_resolves_container_hostname_when_ssh_environment_omits_hostname(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("storage.workspace.socket.gethostname", lambda: "a" * 12)
    monkeypatch.setattr(
        "storage.workspace.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout=f"sha256:{'b' * 64}\n",
            stderr="",
        ),
    )

    image = WorkspaceResolver(docker_binary="docker", environ={})._current_executor_image()

    assert image == f"sha256:{'b' * 64}"


def test_plain_backup_in_the_helper_enters_the_source_without_following_links() -> None:
    # inside the helper a plain volume is a LocalWorkspace under /workspace; safe_path walks to it (DAH-6447)
    runner = ResticStorageRunner(
        StorageOperationSpec.from_mapping(_operation_payload()), LocalWorkspace(Path("/workspace/checkpoints"))
    )

    command, cwd = runner._execution_command(["backup", "--json", "."], working_directory=True)

    assert cwd is None
    script = command.index(SAFE_ENTER_SCRIPT)
    assert command[script + 1 : script + 4] == ["/workspace", "checkpoints", "backup"]
    assert "docker" not in " ".join(command)
    launcher = runpy.run_path(str(Path(storage_runner.__file__).parent / "storage" / "rental_exec.py"))
    assert launcher["TMPFS_BYTES"] == RESTIC_TMPFS_BYTES  # restic's temp packs get the helper's /tmp limit in the rental


@pytest.mark.parametrize("action", ["backup", "restore"])
def test_plain_restic_in_the_helper_sees_no_proc_and_no_spec(action: str) -> None:
    """DAH-7914: the pod can swap a directory of the volume for a symlink while restic walks it. restic's environment
    (/proc/self/environ) holds the repository credentials, so it runs where tmpfs covers /proc and the spec directory."""
    runner = ResticStorageRunner(
        StorageOperationSpec.from_mapping(_operation_payload(action=action)), LocalWorkspace(Path("/workspace/data"))
    )

    if action == "backup":
        command, _ = runner._execution_command(["backup", "--json", "."], working_directory=True)
    else:
        command, _ = runner._restore_execution_command(SNAPSHOT_ID)

    script = command.index(SAFE_ENTER_SCRIPT)
    hide = command.index(restic._HIDE_HELPER_SECRETS)
    assert script < hide < command.index(runner._restic_binary)  # entered first, hidden, then restic
    assert command[hide - 4 : hide] == ["/usr/local/bin/python3", "-I", "-S", "-c"]
    assert command[hide + 1].split(":") == ["/proc", restic.HELPER_SPEC_DIR]
    assert command[hide + 2] == runner._restic_binary


def test_the_hidden_view_has_no_secret_behind_a_swapped_symlink(tmp_path: Path) -> None:
    """The hiding step run for real, in a user namespace standing in for the helper's mount rights: a volume directory
    swapped for a link to /proc/self, or the spec directory itself, leads to an empty tmpfs."""
    if subprocess.run(["unshare", "-Ur", "true"], capture_output=True).returncode != 0:
        pytest.skip("needs unprivileged user namespaces (the helper itself has CAP_SYS_ADMIN)")
    volume, spec = tmp_path / "volume", tmp_path / "spec"
    volume.mkdir()
    spec.mkdir()
    (spec / "spec.json").write_text("spec-secret")
    (volume / "data").symlink_to("/proc/self")  # the directory restic was about to enter, swapped
    reader = ["/bin/sh", "-c", f"cat data/environ {spec}/spec.json; exit 0"]
    hidden = [sys.executable, "-I", "-S", "-c", restic._HIDE_HELPER_SECRETS, f"/proc:{spec}", *reader]

    shown = subprocess.run(reader, cwd=volume, env={"RESTIC_PASSWORD": "env-secret"}, capture_output=True)
    done = subprocess.run(
        ["unshare", "-Ur", *hidden], cwd=volume, env={"RESTIC_PASSWORD": "env-secret"}, capture_output=True
    )

    assert b"env-secret" in shown.stdout and b"spec-secret" in shown.stdout  # the race, unhidden
    assert done.stderr.count(b"No such file") == 2, done.stderr
    assert b"secret" not in done.stdout


def test_plain_restore_rejects_nonempty_target(monkeypatch: pytest.MonkeyPatch) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload(action="restore"))

    monkeypatch.setattr(
        "storage.workspace.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=21, stdout="", stderr=""),
    )

    with pytest.raises(WorkspaceResolutionError, match="new or empty"):
        WorkspaceResolver(environ={"LIUM_STORAGE_HELPER_IMAGE": "executor:test"}).resolve(operation)


def test_encrypted_workspace_resolves_verified_plaintext_view(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload(mode="encrypted_running"))
    process_root = tmp_path / "4321"
    plaintext = process_root / "root" / "root" / "checkpoints"
    plaintext.mkdir(parents=True)
    (process_root / "cgroup").write_text(f"0::/docker/{CONTAINER_ID}\n")
    (process_root / "mountinfo").write_text(
        "36 25 0:32 / /root rw,nosuid,nodev - fuse.gocryptfs gocryptfs rw,user_id=0\n"
    )
    inspection = json.dumps(
        [
            {
                "Id": CONTAINER_ID,
                "State": {"Running": True, "Pid": 4321},
                "Mounts": [{"Name": "customer-volume", "Destination": "/lium-cipher"}],
            }
        ]
    )

    commands: list[list[str]] = []

    def run_docker(command: list[str], **kwargs: object) -> SimpleNamespace:
        commands.append(command)
        stdout = inspection if command[1] == "inspect" else ""
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr("storage.workspace.subprocess.run", run_docker)

    workspace = WorkspaceResolver(
        docker_binary="docker",
        proc_root=tmp_path,
        environ={"LIUM_STORAGE_HELPER_IMAGE": "executor:test"},
    ).resolve(operation)

    assert workspace == DockerUserNamespaceWorkspace(
        image="executor:test",
        container_name="rental-pod",
        container_id=CONTAINER_ID,
        pid=4321,
        path=PurePosixPath("/root/checkpoints"),
        read_only=True,
    )
    preflight = next(command for command in commands if command[1] == "run")
    assert preflight[preflight.index("--pid") + 1] == "host"
    assert "--privileged" in preflight
    assert preflight[preflight.index("--entrypoint") + 1] == "/usr/bin/nsenter"
    assert "-U" in preflight
    assert "-m" not in preflight


def _running_encrypted_pod(tmp_path: Path, plaintext_relative: str = "root/root") -> str:
    process_root = tmp_path / "4321"
    (process_root / plaintext_relative).mkdir(parents=True)
    (process_root / "cgroup").write_text(f"0::/docker/{CONTAINER_ID}\n")
    (process_root / "mountinfo").write_text(
        "36 25 0:32 / /root rw,nosuid,nodev - fuse.gocryptfs gocryptfs rw,user_id=0\n"
    )
    return json.dumps(
        [
            {
                "Id": CONTAINER_ID,
                "State": {"Running": True, "Pid": 4321},
                "Mounts": [{"Name": "customer-volume", "Destination": "/lium-cipher"}],
            }
        ]
    )


@pytest.mark.parametrize("bootstrap", (None, False))
def test_online_encrypted_restore_still_refuses_a_nonempty_target(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bootstrap: bool | None,
) -> None:
    operation = StorageOperationSpec.from_mapping(
        _operation_payload(action="restore", mode="encrypted_running", requested_path="/root", bootstrap=bootstrap)
    )
    inspection = _running_encrypted_pod(tmp_path)

    def run_docker(command: list[str], **kwargs: object) -> SimpleNamespace:
        if command[1] == "inspect":
            return SimpleNamespace(returncode=0, stdout=inspection, stderr="")
        return SimpleNamespace(returncode=21, stdout="", stderr="")   # the target has entries

    monkeypatch.setattr("storage.workspace.subprocess.run", run_docker)

    with pytest.raises(WorkspaceResolutionError, match="new or empty"):
        WorkspaceResolver(
            docker_binary="docker", proc_root=tmp_path, environ={"LIUM_STORAGE_HELPER_IMAGE": "executor:test"}
        ).resolve(operation)


def test_bootstrap_encrypted_restore_skips_the_emptiness_preflight(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # DAH-3274: at create time the pod has been running since `docker run`, so `.jupyter` or
    # `.bashrc` may already sit in the fresh mount. Nothing there is the customer's; the
    # preflight only checks the target is a directory and the restore writes over it.
    operation = StorageOperationSpec.from_mapping(
        _operation_payload(action="restore", mode="encrypted_running", requested_path="/root", bootstrap=True)
    )
    inspection = _running_encrypted_pod(tmp_path)
    scripts: list[str] = []

    def run_docker(command: list[str], **kwargs: object) -> SimpleNamespace:
        if command[1] == "inspect":
            return SimpleNamespace(returncode=0, stdout=inspection, stderr="")
        scripts.append(command[command.index("-c") + 1])
        modes.append(command[command.index("-c") + 4])
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    modes: list[str] = []
    monkeypatch.setattr("storage.workspace.subprocess.run", run_docker)

    workspace = WorkspaceResolver(
        docker_binary="docker", proc_root=tmp_path, environ={"LIUM_STORAGE_HELPER_IMAGE": "executor:test"}
    ).resolve(operation)

    assert workspace.read_only is False
    (preflight,) = scripts
    assert preflight == SAFE_ENTER_SCRIPT
    assert modes == ["check-restore"]  # only the shape is checked, emptiness is not required


def test_bootstrap_flag_is_refused_outside_encrypted_running() -> None:
    with pytest.raises(
        OperationSpecError, match="bootstrap is only meaningful for encrypted_running"
    ):
        StorageOperationSpec.from_mapping(_operation_payload(action="restore", bootstrap=True))
    # a backup carrying the flag would parse and silently ignore it (review, taiberium)
    with pytest.raises(OperationSpecError, match="bootstrap is only meaningful for restore"):
        StorageOperationSpec.from_mapping(
            _operation_payload(action="backup", mode="encrypted_running", bootstrap=True)
        )
    with pytest.raises(OperationSpecError, match="must be a boolean"):
        StorageOperationSpec.from_mapping(
            _operation_payload(action="restore", mode="encrypted_running", bootstrap="yes")  # type: ignore[arg-type]
        )


def test_encrypted_workspace_fails_closed_without_gocryptfs_mount(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload(mode="encrypted_running"))
    process_root = tmp_path / "4321"
    (process_root / "root" / "root" / "checkpoints").mkdir(parents=True)
    (process_root / "cgroup").write_text(f"0::/docker/{CONTAINER_ID}\n")
    (process_root / "mountinfo").write_text("36 25 0:32 / /root rw - ext4 /dev/sda rw\n")
    inspection = json.dumps(
        [
            {
                "Id": CONTAINER_ID,
                "State": {"Running": True, "Pid": 4321},
                "Mounts": [{"Name": "customer-volume", "Destination": "/lium-cipher"}],
            }
        ]
    )

    monkeypatch.setattr(
        "storage.workspace.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=inspection, stderr=""),
    )

    with pytest.raises(WorkspaceResolutionError, match="not a live fuse.gocryptfs mount"):
        WorkspaceResolver(
            docker_binary="docker",
            proc_root=tmp_path,
            environ={"LIUM_STORAGE_HELPER_IMAGE": "executor:test"},
        ).resolve(operation)


def test_encrypted_workspace_fails_closed_when_pid_cgroup_does_not_match(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload(mode="encrypted_running"))
    process_root = tmp_path / "4321"
    (process_root / "root" / "root" / "checkpoints").mkdir(parents=True)
    (process_root / "cgroup").write_text("0::/docker/not-the-rental\n")
    (process_root / "mountinfo").write_text(
        "36 25 0:32 / /root rw,nosuid,nodev - fuse.gocryptfs gocryptfs rw,user_id=0\n"
    )
    inspection = json.dumps(
        [
            {
                "Id": CONTAINER_ID,
                "State": {"Running": True, "Pid": 4321},
                "Mounts": [{"Name": "customer-volume", "Destination": "/lium-cipher"}],
            }
        ]
    )
    monkeypatch.setattr(
        "storage.workspace.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=inspection, stderr=""),
    )

    with pytest.raises(WorkspaceResolutionError, match="PID cgroup does not match"):
        WorkspaceResolver(
            docker_binary="docker",
            proc_root=tmp_path,
            environ={"LIUM_STORAGE_HELPER_IMAGE": "executor:test"},
        ).resolve(operation)


def test_encrypted_workspace_without_host_pid_namespace_names_the_host_fault(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload(mode="encrypted_running"))
    inspection = json.dumps(
        [
            {
                "Id": CONTAINER_ID,
                "State": {"Running": True, "Pid": 4321},
                "Mounts": [{"Name": "customer-volume", "Destination": "/lium-cipher"}],
            }
        ]
    )
    monkeypatch.setattr(
        "storage.workspace.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=inspection, stderr=""),
    )

    with pytest.raises(WorkspaceResolutionError, match=r"host PID namespace \(pid: host\)"):
        WorkspaceResolver(
            docker_binary="docker",
            proc_root=tmp_path,
            environ={"LIUM_STORAGE_HELPER_IMAGE": "executor:test"},
        ).resolve(operation)


def test_encrypted_workspace_fails_closed_when_container_restarts_during_resolution(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload(mode="encrypted_running"))
    process_root = tmp_path / "4321"
    plaintext = process_root / "root" / "root" / "checkpoints"
    plaintext.mkdir(parents=True)
    (process_root / "cgroup").write_text(f"0::/docker/{CONTAINER_ID}\n")
    (process_root / "mountinfo").write_text(
        "36 25 0:32 / /root rw,nosuid,nodev - fuse.gocryptfs gocryptfs rw,user_id=0\n"
    )
    inspections = iter(
        [
            json.dumps(
                [
                    {
                        "Id": CONTAINER_ID,
                        "State": {"Running": True, "Pid": 4321},
                        "Mounts": [{"Name": "customer-volume", "Destination": "/lium-cipher"}],
                    }
                ]
            ),
            json.dumps(
                [
                    {
                        "Id": CONTAINER_ID,
                        "State": {"Running": True, "Pid": 9999},
                        "Mounts": [{"Name": "customer-volume", "Destination": "/lium-cipher"}],
                    }
                ]
            ),
        ]
    )

    def run_docker(command: list[str], **kwargs: object) -> SimpleNamespace:
        if command[1] == "inspect":
            return SimpleNamespace(returncode=0, stdout=next(inspections), stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("storage.workspace.subprocess.run", run_docker)

    with pytest.raises(WorkspaceResolutionError, match="container changed"):
        WorkspaceResolver(
            docker_binary="docker",
            proc_root=tmp_path,
            environ={"LIUM_STORAGE_HELPER_IMAGE": "executor:test"},
        ).resolve(operation)


class _FakePopen:
    def __init__(self, command: list[str], *args: object, **kwargs: object) -> None:
        self.command = command
        self.cwd = kwargs.get("cwd")
        self.stdout = iter(
            [
                '{"message_type":"status","percent_done":0.5}\n',
                f'{{"message_type":"summary","snapshot_id":"{SNAPSHOT_ID}"}}\n',
            ]
        )

    def wait(self) -> int:
        return 3

    def kill(self) -> None:
        return None


def test_exit_code_three_with_snapshot_is_completed_partial(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload())
    output = io.StringIO()
    events = JsonEventWriter(str(OPERATION_ID), 0, output=output)
    (tmp_path / "file").write_text("x")
    workspace = LocalWorkspace(tmp_path)
    runner = ResticStorageRunner(operation, workspace, event_writer=events)

    monkeypatch.setattr(
        "storage.restic.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="[]", stderr=""),
    )
    monkeypatch.setattr("storage.restic.subprocess.Popen", _FakePopen)

    result = runner.run()

    assert result.status == "COMPLETED"
    assert result.result_quality is OperationResultQuality.PARTIAL
    assert result.snapshot_id == SNAPSHOT_ID
    assert '"result_quality":"PARTIAL"' in output.getvalue()




def test_stale_helper_cleanup_removes_only_long_exited_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload())
    workspace = WorkspaceResolver(environ={"LIUM_STORAGE_HELPER_IMAGE": "executor:test"}).resolve(operation)
    runner = ResticStorageRunner(operation, workspace)
    old = (datetime.now(timezone.utc) - timedelta(minutes=11)).strftime("%Y-%m-%dT%H:%M:%S.123456789Z")
    fresh = (datetime.now(timezone.utc) - timedelta(minutes=2)).strftime("%Y-%m-%dT%H:%M:%S.123456789Z")
    calls: list[list[str]] = []

    def fake_run(command: list[str], *args: object, **kwargs: object) -> SimpleNamespace:
        calls.append(command)
        stdout = ""
        if command[1] == "ps":
            stdout = "old\nfresh\nrestarted\n"
        elif command[1] == "inspect":
            stdout = f"old exited {old}\nfresh exited {fresh}\nrestarted running {old}\n"
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr("storage.restic.subprocess.run", fake_run)

    runner._remove_stopped_helpers()

    assert "status=exited" in calls[0] and "label=lium.backup-helper" in calls[0]
    assert [c[1:] for c in calls if c[1] == "rm"] == [["rm", "--force", "old"]]


def test_in_helper_restore_uses_native_json_restore_to_requested_directory() -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload(action="restore"))
    runner = ResticStorageRunner(operation, LocalWorkspace(Path("/workspace/restored")))

    command, _ = runner._restore_execution_command(SNAPSHOT_ID)

    assert "--workdir" not in command
    assert command[-2:] == ["--", SNAPSHOT_ID]
    script = command.index(SAFE_ENTER_SCRIPT)
    assert command[script + 1 : script + 4] == ["/workspace", "restored", "restore"]
    assert "--no-cache" not in command  # uncached, every folder is two S3 requests, one after the other
    assert "s3.connections=16" in command
    assert command[command.index("--target") + 1] == "."
    assert "restore" in command
    assert "--json" in command
    assert "--sparse" in command
    assert "dump" not in command


def _encrypted_workspace(path: str, read_only: bool = True) -> NamespaceWorkspace:
    """the in-helper encrypted workspace: the path as the rental sees it"""
    return NamespaceWorkspace(4321, CONTAINER_ID, PurePosixPath(path))


def test_encrypted_backup_runs_restic_inside_the_rental_namespaces() -> None:
    """DAH-6447: the launcher joins the rental's user, mount and network namespaces (not its PID namespace, where the
    rental could read restic's environment), so a symlink the rental swaps in mid-backup resolves in its own root"""
    operation = StorageOperationSpec.from_mapping(_operation_payload(mode="encrypted_running"))
    runner = ResticStorageRunner(operation, _encrypted_workspace("/root/checkpoints"))

    command, cwd = runner._execution_command(["backup", "--json", "."], working_directory=True)

    assert cwd is None
    assert command[0] == "/usr/local/bin/python3"
    assert "docker" not in " ".join(command)  # already in the helper: no per-command docker run
    launcher = command.index(RENTAL_EXEC_SOURCE)
    assert command[launcher - 3 : launcher] == ["-I", "-S", "-c"]
    # pid and the container it must belong to, rental-side working directory, the same path checked inside the rental,
    # restic and CA opened beforehand
    assert command[launcher + 1 :] == [
        "4321", CONTAINER_ID, "/root/checkpoints", "/root/checkpoints", "/usr/local/bin/restic", CA_BUNDLE,
        "backup", "--json", ".",  # no --no-cache: uncached, every folder of the last backup is its own S3 request
    ]
    assert not any("/proc/" in argument for argument in command[launcher + 1 :])
    assert not any(argument.startswith("s3.connections=") for argument in command)


def test_encrypted_restore_preserves_user_xattrs() -> None:
    operation = StorageOperationSpec.from_mapping(
        _operation_payload(action="restore", mode="encrypted_running")
    )
    runner = ResticStorageRunner(operation, _encrypted_workspace("/root/restored", read_only=False))

    command, cwd = runner._restore_execution_command(SNAPSHOT_ID)

    assert cwd is None
    launcher = command.index(RENTAL_EXEC_SOURCE)
    # no backup pre-check; restic creates the target inside the rental's root, from the rental's /
    assert command[launcher + 1 : launcher + 5] == ["4321", CONTAINER_ID, "/", ""]
    assert "--no-cache" not in command
    assert command[command.index("--target") + 1] == "/root/restored"
    assert not any("/proc/4321" in argument for argument in command)
    assert "restore" in command
    assert "--json" in command
    excluded_xattrs = [
        command[index + 1]
        for index, argument in enumerate(command)
        if argument == "--exclude-xattr"
    ]
    assert excluded_xattrs == ["security.*", "trusted.*"]
    assert "user.*" not in excluded_xattrs


def test_spec_refuses_a_volume_passphrase() -> None:
    # DAH-3274: the spec file lands on the provider's disk; a validator that still puts the
    # gocryptfs passphrase in it is refused before anything is built from it.
    payload = _operation_payload(action="restore", mode="encrypted_running")
    payload["workspace"]["volume_passphrase"] = "gocryptfs-secret"

    with pytest.raises(OperationSpecError, match="must not carry volume_passphrase"):
        StorageOperationSpec.from_mapping(payload)


def test_encrypted_bootstrap_mode_no_longer_exists() -> None:
    payload = _operation_payload(action="restore", mode="encrypted_bootstrap")

    with pytest.raises(OperationSpecError, match="workspace.mode must be one of"):
        StorageOperationSpec.from_mapping(payload)


@pytest.mark.parametrize(
    "workspace",
    [
        DockerVolumeWorkspace(
            image="executor:test",
            volume_name="customer-volume",
            path=PurePosixPath("/workspace"),
            read_only=False,
        ),
        DockerUserNamespaceWorkspace(
            image="executor:test",
            container_name="rental-pod",
            container_id=CONTAINER_ID,
            pid=4321,
            path=PurePosixPath("/root"),
            read_only=False,
        ),
    ],
    ids=["plain_volume", "encrypted_running"],
)
def test_no_rendered_helper_spec_carries_a_volume_passphrase(
    workspace: DockerVolumeWorkspace | DockerUserNamespaceWorkspace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The rendered `docker run` argv plus the environment handed to it IS the helper's
    # container spec — what `docker inspect` and config.v2.json show the provider. Grep it.
    monkeypatch.setenv("LIUM_VOLUME_PASSPHRASE", "leaked-from-the-executor-environment")
    mode = "encrypted_running" if isinstance(workspace, DockerUserNamespaceWorkspace) else "plain_volume"
    payload = _operation_payload(action="restore", mode=mode)
    runner = ResticStorageRunner(StorageOperationSpec.from_mapping(payload), workspace)
    command, env = _launched_helper(monkeypatch, runner, json.dumps(payload))
    rendered = [*command, *env.values()]
    forwarded_env = {command[index + 1] for index, argument in enumerate(command) if argument == "-e"}

    # only `-e NAME` entries cross from the executor's environment into the container
    assert "LIUM_VOLUME_PASSPHRASE" not in forwarded_env, forwarded_env
    assert not any("passphrase" in item.lower() for item in rendered), rendered
    assert not any("gocryptfs" in item for item in rendered), rendered
    assert "leaked-from-the-executor-environment" not in " ".join(rendered)


@pytest.mark.parametrize(
    ("mem_total_kib", "expected"),
    [
        (14 * 1024 * 1024, "4096m"),  # quarter is 3.5 GiB: floor 4g
        (32 * 1024 * 1024, "8192m"),
        (128 * 1024 * 1024, "16384m"),  # quarter is 32 GiB: capped at 16g
    ],
)
def test_restic_restore_helper_memory_is_a_quarter_of_host_ram_between_4g_and_16g(
    tmp_path: Path, mem_total_kib: int, expected: str
) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal:       {mem_total_kib} kB\nMemFree:        1024 kB\n")

    assert restic_restore_helper_memory(str(meminfo)) == expected


def test_restic_restore_helper_memory_falls_back_to_4g_when_meminfo_is_unreadable(tmp_path: Path) -> None:
    assert restic_restore_helper_memory(str(tmp_path / "missing")) == "4g"
    garbled = tmp_path / "meminfo"
    garbled.write_text("MemFree: 1 kB\n")
    assert restic_restore_helper_memory(str(garbled)) == "4g"


def test_legacy_tar_restore_keeps_the_4g_helper_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _operation_payload(action="restore")
    payload.update(engine="tar_aws_cli", snapshot_id=None, legacy_object_key="legacy/object.tgz")
    workspace = DockerVolumeWorkspace(
        image="executor:test",
        volume_name="customer-volume",
        path=PurePosixPath("/workspace/restored"),
        read_only=False,
    )
    runner = ResticStorageRunner(StorageOperationSpec.from_mapping(payload), workspace)

    command, _ = _launched_helper(monkeypatch, runner, json.dumps(payload))

    assert command[command.index("--memory") + 1] == "4g"


def test_a_helper_whose_start_fails_is_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _operation_payload()
    workspace = DockerVolumeWorkspace("executor:test", "customer-volume", PurePosixPath("/workspace/x"), False)
    runner = ResticStorageRunner(StorageOperationSpec.from_mapping(payload), workspace)
    calls: list[list[str]] = []

    def fake_run(command: list[str], *args: object, **kwargs: object) -> SimpleNamespace:
        calls.append(command)
        return SimpleNamespace(returncode=125 if command[1] == "run" else 0, stdout="", stderr="start failed")

    monkeypatch.setattr("storage.restic.subprocess.run", fake_run)
    with pytest.raises(ResticOperationError):
        runner.launch_wrapper_helper("/usr/bin/python3", RUNNER, json.dumps(payload))

    assert calls[-1][1:] == ["rm", "--force", runner._helper_container_name()]


def test_a_second_start_leaves_the_running_helper_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _operation_payload()
    workspace = DockerVolumeWorkspace("executor:test", "customer-volume", PurePosixPath("/workspace/x"), False)
    runner = ResticStorageRunner(StorageOperationSpec.from_mapping(payload), workspace)
    conflict = (
        "docker: Error response from daemon: Conflict. The container name "
        f'"/{runner._helper_container_name()}" is already in use by container "0319a9844c62".'
    )
    calls: list[list[str]] = []

    def fake_run(command: list[str], *args: object, **kwargs: object) -> SimpleNamespace:
        calls.append(command)
        return SimpleNamespace(returncode=125 if command[1] == "run" else 0, stdout="", stderr=conflict)

    monkeypatch.setattr("storage.restic.subprocess.run", fake_run)
    runner.launch_wrapper_helper("/usr/bin/python3", RUNNER, json.dumps(payload))

    assert calls[-1][1] == "run"


def _launched_helper(
    monkeypatch: pytest.MonkeyPatch, runner: ResticStorageRunner, spec_json: str
) -> tuple[list[str], dict[str, str]]:
    """The `docker run` the executor starts the helper with, and the environment handed to it."""
    launched: list[tuple[list[str], dict[str, str]]] = []

    def fake_run(command: list[str], *args: object, **kwargs: object) -> SimpleNamespace:
        if command[1] == "run":
            launched.append((command, kwargs.get("env") or {}))  # type: ignore[arg-type]
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("storage.restic.subprocess.run", fake_run)
    runner.launch_wrapper_helper("/usr/bin/python3", RUNNER, spec_json)
    return launched[0]


def test_local_cancellation_marker_is_observed() -> None:
    events = JsonEventWriter(
        str(OPERATION_ID),
        0,
        cancellation_probe=lambda: True,
    )

    assert events.cancellation_requested is True


class _FakeRestorePopen:
    def __init__(self, command: list[str], *args: object, **kwargs: object) -> None:
        self.stdout = iter(["tar: LIUM_RESTORE_CHECKPOINT_1024\n"])

    def wait(self) -> int:
        return 0

    def kill(self) -> None:
        return None


class _SingleEventPopen:
    def __init__(self, command: list[str], *args: object, **kwargs: object) -> None:
        self.stdout = iter(['{"message_type":"status","percent_done":0.1}\n'])


def test_reporting_lease_loss_terminates_the_owned_process(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload())
    events = SimpleNamespace(
        heartbeat_interval_seconds=1,
        restic_event=MagicMock(side_effect=ReportingLeaseExpired("lease expired")),
    )
    runner = ResticStorageRunner(operation, LocalWorkspace(tmp_path), event_writer=events)
    terminate = MagicMock()
    monkeypatch.setattr("storage.restic.subprocess.Popen", _SingleEventPopen)
    monkeypatch.setattr(runner, "_terminate_process", terminate)

    with pytest.raises(ReportingLeaseExpired, match="lease expired"):
        runner._stream_command(["backup-test"], None)

    terminate.assert_called_once()


def test_restore_checkpoint_emits_bounded_progress(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload(action="restore"))
    output = io.StringIO()
    events = JsonEventWriter(str(OPERATION_ID), 0, output=output)
    runner = ResticStorageRunner(operation, LocalWorkspace(tmp_path), event_writer=events)
    monkeypatch.setattr("storage.restic.subprocess.Popen", _FakeRestorePopen)

    exit_code, _ = runner._stream_command(
        ["restore-test"],
        None,
        restore_stats=RestoreStats(total_size=20 * 1024 * 1024, total_file_count=3),
    )

    assert exit_code == 0
    event = json.loads(output.getvalue())
    assert event["payload"]["percent_done"] == 0.5
    assert event["payload"]["bytes_restored"] == 10 * 1024 * 1024


class _ReporterResponse:
    status_code = 200

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, bool]:
        return {"cancel_requested": True}


class _ReporterSession:
    def __init__(self) -> None:
        self.requests: list[dict[str, object]] = []

    def put(self, url: str, **kwargs: object) -> _ReporterResponse:
        self.requests.append({"url": url, **kwargs})
        return _ReporterResponse()


def test_reporter_preserves_zero_counters_and_receives_cancellation() -> None:
    session = _ReporterSession()
    reporter = StorageEventReporter(
        OPERATION_ID,
        StorageAction.BACKUP,
        ReporterSpec(
            api_url="https://api.example",
            auth_token="token",
            resource=ReporterResource.BACKUP,
        ),
        session=session,
    )

    reporter.send(
        {
            "event": "restic",
            "payload": {
                "message_type": "status",
                "percent_done": 0,
                "total_files": 0,
                "files_done": 0,
                "total_bytes": 0,
                "bytes_done": 0,
            },
        }
    )

    assert reporter.cancel_requested is True
    request = session.requests[0]
    assert request["url"] == f"https://api.example/backup-logs/{OPERATION_ID}/progress"
    payload = request["json"]
    assert isinstance(payload, dict)
    assert payload["total_files"] == 0
    assert payload["processed_files"] == 0
    assert payload["total_bytes"] == 0
    assert payload["processed_bytes"] == 0


def test_a_rerun_reports_its_own_progress() -> None:
    session = _ReporterSession()
    clock = _ManualClock()
    reporter = StorageEventReporter(
        OPERATION_ID,
        StorageAction.BACKUP,
        ReporterSpec(api_url="https://api.example", auth_token="token", resource=ReporterResource.BACKUP),
        session=session,
        clock=clock,
    )

    reporter.send({"event": "restic", "payload": {"message_type": "status", "percent_done": 1}})
    reporter.send({"event": "rerun"})
    clock.now += 10
    reporter.send({"event": "restic", "payload": {"message_type": "status", "percent_done": 0.25}})

    assert [request["json"]["progress"] for request in session.requests] == [99.9, 25.0]
    assert session.requests[-1]["json"]["stage"] == "BACKUP"


def test_restore_reporter_surfaces_scan_then_restore_stages() -> None:
    session = _ReporterSession()
    clock = _ManualClock()
    reporter = StorageEventReporter(
        OPERATION_ID,
        StorageAction.RESTORE,
        ReporterSpec(
            api_url="https://api.example",
            auth_token="token",
            resource=ReporterResource.RESTORE,
        ),
        session=session,
        clock=clock,
    )

    reporter.send(
        {"event": "restic", "payload": {"message_type": "status", "total_files": 123}}
    )
    clock.now += 10
    reporter.send(
        {
            "event": "restic",
            "payload": {"message_type": "status", "total_files": 123, "files_restored": 1},
        }
    )

    first_payload = session.requests[0]["json"]
    second_payload = session.requests[1]["json"]
    assert isinstance(first_payload, dict)
    assert isinstance(second_payload, dict)
    assert first_payload["stage"] == "SCANNING"
    assert first_payload["total_files"] == 123
    assert second_payload["stage"] == "RESTORING"


def test_reporter_includes_specific_restic_error_in_failed_result() -> None:
    session = _ReporterSession()
    reporter = StorageEventReporter(
        OPERATION_ID,
        StorageAction.BACKUP,
        ReporterSpec(
            api_url="https://api.example",
            auth_token="token",
            resource=ReporterResource.BACKUP,
        ),
        session=session,
    )

    reporter.send({"event": "diagnostic", "message": "docker emitted an unrelated warning"})
    reporter.send(
        {
            "event": "restic",
            "payload": {
                "message_type": "error",
                "error": {"message": "failed to save model.bin: no space left on device"},
            },
        }
    )
    reporter.send({"event": "result", "status": "FAILED", "exit_code": 1})

    terminal_payload = session.requests[-1]["json"]
    assert isinstance(terminal_payload, dict)
    assert terminal_payload["error_message"] == (
        "failed to save model.bin: no space left on device"
    )


def test_reporter_sends_restic_summary_only_on_completed_backup() -> None:
    session = _ReporterSession()
    reporter = StorageEventReporter(
        OPERATION_ID,
        StorageAction.BACKUP,
        ReporterSpec(
            api_url="https://api.example",
            auth_token="token",
            resource=ReporterResource.BACKUP,
        ),
        session=session,
    )
    summary = {
        "message_type": "summary",
        "data_added": 4096,
        "data_added_packed": 2048,
        "files_new": 2,
        "files_changed": 1,
        "files_unmodified": 7,
        "snapshot_id": "a" * 64,
    }

    reporter.send({"event": "restic", "payload": summary})
    assert "data_added_bytes" not in session.requests[-1]["json"]
    reporter.send({"event": "result", "status": "COMPLETED", "result_quality": "FULL"})

    terminal_payload = session.requests[-1]["json"]
    assert isinstance(terminal_payload, dict)
    assert terminal_payload["data_added_bytes"] == 4096
    assert terminal_payload["data_added_packed_bytes"] == 2048
    assert (
        terminal_payload["files_new"],
        terminal_payload["files_changed"],
        terminal_payload["files_unmodified"],
    ) == (2, 1, 7)


class _FailingReporterSession:
    def put(self, *args: object, **kwargs: object) -> None:
        raise requests.ConnectionError("backend unavailable")


class _RevokedReporterSession:
    def put(self, *args: object, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(status_code=404)


def test_missing_restore_log_revokes_runner_without_waiting_for_lease() -> None:
    reporter = StorageEventReporter(
        OPERATION_ID,
        StorageAction.RESTORE,
        ReporterSpec(
            api_url="https://api.example",
            auth_token="token",
            resource=ReporterResource.RESTORE,
        ),
        session=_RevokedReporterSession(),
    )

    with pytest.raises(ReportingLeaseExpired, match="no longer active"):
        reporter.send({"event": "heartbeat"})


class _ManualClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_terminal_reporting_retries_until_the_reporting_lease_expires() -> None:
    clock = _ManualClock()
    reporter = StorageEventReporter(
        OPERATION_ID,
        StorageAction.BACKUP,
        ReporterSpec(
            api_url="https://api.example",
            auth_token="token",
            resource=ReporterResource.BACKUP,
            failure_timeout_seconds=3,
        ),
        session=_FailingReporterSession(),
        clock=clock,
        sleeper=clock.sleep,
    )

    with pytest.raises(ReportingLeaseExpired, match="reporting was unavailable"):
        reporter.send({"event": "result", "status": "COMPLETED", "result_quality": "FULL"})

    assert clock.now == 3


class _WafBlockedSession:
    def __init__(self) -> None:
        self.status_code = 403
        self.put_times: list[float] = []
        self.clock: _ManualClock | None = None

    def put(self, *args: object, **kwargs: object) -> SimpleNamespace:
        assert self.clock is not None
        self.put_times.append(self.clock.now)
        status_code = self.status_code

        def raise_for_status() -> None:
            if status_code >= 400:
                raise requests.HTTPError(f"{status_code} blocked")

        return SimpleNamespace(
            status_code=status_code, raise_for_status=raise_for_status, json=lambda: {}
        )


def test_progress_reporting_is_throttled_and_backs_off_on_403() -> None:
    clock = _ManualClock()
    session = _WafBlockedSession()
    session.clock = clock
    session.status_code = 200
    reporter = StorageEventReporter(
        OPERATION_ID,
        StorageAction.RESTORE,
        ReporterSpec(
            api_url="https://api.example",
            auth_token="token",
            resource=ReporterResource.RESTORE,
        ),
        session=session,
        clock=clock,
    )

    # Four events a second for 30 s while the backend accepts: one PUT per 10 s.
    for _ in range(120):
        reporter.send({"event": "heartbeat"})
        clock.now += 0.25
    assert session.put_times == [0.0, 10.0, 20.0]

    # The WAF now answers 403: retries spread out (10, 20, 40, 60 s ceilings, with jitter)
    # and never raise while the reporting lease is still valid.
    session.status_code = 403
    session.put_times.clear()
    for _ in range(480):
        reporter.send({"event": "heartbeat"})
        clock.now += 0.25
    gaps = [b - a for a, b in zip(session.put_times, session.put_times[1:])]
    assert len(session.put_times) <= 8
    assert all(gap >= 5 for gap in gaps)
    assert all(gap <= 60.25 for gap in gaps)
    assert any(gap > 20 for gap in gaps)

    # The final result is always sent, even inside the backoff window.
    session.status_code = 200
    session.put_times.clear()
    reporter.send({"event": "result", "status": "COMPLETED", "result_quality": "FULL"})
    assert session.put_times == [clock.now]


def test_reporter_full_completion_finishes_known_counters() -> None:
    session = _ReporterSession()
    reporter = StorageEventReporter(
        OPERATION_ID,
        StorageAction.BACKUP,
        ReporterSpec(
            api_url="https://api.example",
            auth_token="token",
            resource=ReporterResource.BACKUP,
        ),
        session=session,
    )

    reporter.send(
        {
            "event": "restic",
            "payload": {
                "message_type": "status",
                "total_files": 7,
                "files_done": 2,
                "total_bytes": 100,
                "bytes_done": 25,
            },
        }
    )
    reporter.send(
        {"event": "result", "status": "COMPLETED", "result_quality": "FULL", "exit_code": 0}
    )

    terminal_payload = session.requests[-1]["json"]
    assert isinstance(terminal_payload, dict)
    assert terminal_payload["processed_files"] == 7
    assert terminal_payload["processed_bytes"] == 100


def test_reporter_uses_backup_summary_counters() -> None:
    session = _ReporterSession()
    reporter = StorageEventReporter(
        OPERATION_ID,
        StorageAction.BACKUP,
        ReporterSpec(
            api_url="https://api.example",
            auth_token="token",
            resource=ReporterResource.BACKUP,
        ),
        session=session,
    )

    reporter.send(
        {
            "event": "restic",
            "payload": {
                "message_type": "status",
                "total_files": 726,
                "files_done": 16,
                "total_bytes": 17_424,
                "bytes_done": 408,
            },
        }
    )
    reporter.send(
        {
            "event": "restic",
            "payload": {
                "message_type": "summary",
                "total_files_processed": 2_002,
                "total_bytes_processed": 268_483_487,
            },
        }
    )
    reporter.send(
        {"event": "result", "status": "COMPLETED", "result_quality": "FULL", "exit_code": 0}
    )

    terminal_payload = session.requests[-1]["json"]
    assert isinstance(terminal_payload, dict)
    assert terminal_payload["total_files"] == 2_002
    assert terminal_payload["processed_files"] == 2_002
    assert terminal_payload["total_bytes"] == 268_483_487
    assert terminal_payload["processed_bytes"] == 268_483_487


@pytest.mark.parametrize("build", ["backup", "restore", "legacy"])
def test_in_helper_commands_refuse_a_symlink_out_of_the_volume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, build: str
) -> None:
    """DAH-6446/DAH-6447: the command never runs when the workspace path leads through a renter symlink."""
    volume, outside = tmp_path / "volume", tmp_path / "outside"
    volume.mkdir()
    outside.mkdir()
    (outside / "data").write_text("x")
    (volume / "link").symlink_to(outside)
    monkeypatch.setattr("storage.restic.HELPER_VOLUME_ROOT", str(volume))
    payload = _operation_payload(action="backup" if build == "backup" else "restore")
    if build == "legacy":
        payload.update(engine="tar_aws_cli", snapshot_id=None, legacy_object_key="legacy/object.tgz")
    marker = outside / "ran"
    runner = ResticStorageRunner(
        StorageOperationSpec.from_mapping(payload), LocalWorkspace(volume / "link"), restic_binary="/usr/bin/touch"
    )
    if build == "backup":
        command, _ = runner._execution_command([str(marker)], working_directory=True)
    elif build == "restore":
        command, _ = runner._restore_execution_command(SNAPSHOT_ID)
    else:
        command, _ = runner._legacy_restore_execution_command("legacy/object.tgz")

    completed = subprocess.run([sys.executable, *command[1:]], capture_output=True)

    assert completed.returncode == SYMLINK_EXIT, completed.stderr
    assert b"symlink in path" in completed.stderr
    assert sorted(p.name for p in outside.iterdir()) == ["data"]


def test_in_helper_backup_of_a_missing_source_is_a_no_op_before_restic(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("storage.restic.HELPER_VOLUME_ROOT", str(tmp_path))
    marker = tmp_path / "ran"
    runner = ResticStorageRunner(
        StorageOperationSpec.from_mapping(_operation_payload()), LocalWorkspace(tmp_path / "missing"),
        restic_binary="/usr/bin/touch",
    )
    command, _ = runner._execution_command([str(marker)], working_directory=True)

    completed = subprocess.run([sys.executable, *command[1:]], capture_output=True)

    assert completed.returncode == 66
    assert not marker.exists()


def test_a_restore_through_a_symlink_fails_with_a_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = ResticStorageRunner(
        StorageOperationSpec.from_mapping(_operation_payload(action="restore")),
        LocalWorkspace(Path("/workspace/r")),
    )
    monkeypatch.setattr(runner, "_stream_command", lambda *a, **k: (SYMLINK_EXIT, None))

    with pytest.raises(ResticOperationError, match="symlink, which is not followed"):
        runner._restore()


def test_local_backup_of_a_file_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "backup"
    path.write_text("x")
    monkeypatch.setattr("storage.restic.HELPER_VOLUME_ROOT", str(tmp_path))
    runner = ResticStorageRunner(
        StorageOperationSpec.from_mapping(_operation_payload()), LocalWorkspace(path), restic_binary="/bin/false"
    )

    with pytest.raises(ResticOperationError, match="not a directory"):
        runner._backup()


def test_local_backup_never_follows_a_symlink_to_a_host_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The missing/empty check is the walker's: a renter symlink to a host dir is refused, never listed or backed up."""
    volume, host = tmp_path / "volume", tmp_path / "host"
    volume.mkdir()
    host.mkdir()
    (volume / "link").symlink_to(host)  # empty: the old pre-check would have returned a no-op here
    monkeypatch.setattr("storage.restic.HELPER_VOLUME_ROOT", str(volume))
    runner = ResticStorageRunner(
        StorageOperationSpec.from_mapping(_operation_payload()), LocalWorkspace(volume / "link"), restic_binary="/bin/false"
    )

    with pytest.raises(ResticOperationError, match="symlink, which is not followed"):
        runner._backup()


class _MissingSourcePopen(_FakePopen):
    def __init__(self, command: list[str], *args: object, **kwargs: object) -> None:
        super().__init__(command, *args, **kwargs)
        self.stdout = iter(["sh: cd: can't cd to /workspace/missing: No such file or directory\n"])

    def wait(self) -> int:
        return 66


def test_backup_of_a_missing_path_is_an_empty_no_op(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload())
    (tmp_path / "file").write_text("x")  # past the local pre-check: restic itself reports the missing source
    runner = ResticStorageRunner(operation, LocalWorkspace(tmp_path))
    monkeypatch.setattr(
        "storage.restic.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="[]", stderr=""),
    )
    monkeypatch.setattr("storage.restic.subprocess.Popen", _MissingSourcePopen)

    result = runner._backup()

    assert (result.status, result.result_quality, result.snapshot_id) == ("COMPLETED", OperationResultQuality.EMPTY, None)


_EMPTY_JSON = '{"message_type":"exit_error","code":1,"message":"Fatal: unable to save snapshot: snapshot is empty"}\n'
_EMPTY_TEXT = "Fatal: unable to save snapshot: snapshot is empty\n"
_EMPTY_IN_FILENAME = '{"message_type":"status","current_files":["/data/snapshot is empty.txt"]}\n'


def _run_backup_with_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lines: list[str], exclude_patterns: list[str]
) -> object:
    class _Popen(_FakePopen):
        def __init__(self, command: list[str], *args: object, **kwargs: object) -> None:
            super().__init__(command, *args, **kwargs)
            self.stdout = iter(lines)

        def wait(self) -> int:
            return 1

    (tmp_path / "file").write_text("x")
    payload = _operation_payload()
    payload["workspace"]["exclude_patterns"] = exclude_patterns
    runner = ResticStorageRunner(StorageOperationSpec.from_mapping(payload), LocalWorkspace(tmp_path))
    monkeypatch.setattr(
        "storage.restic.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="[]", stderr=""),
    )
    monkeypatch.setattr("storage.restic.subprocess.Popen", _Popen)
    return runner._backup()


@pytest.mark.parametrize("line", [_EMPTY_JSON, _EMPTY_TEXT], ids=["json", "text"])
def test_backup_with_every_file_excluded_is_an_empty_no_op(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, line: str
) -> None:
    result = _run_backup_with_output(monkeypatch, tmp_path, [line], [".cache"])

    assert (result.status, result.result_quality, result.snapshot_id) == ("COMPLETED", OperationResultQuality.EMPTY, None)


@pytest.mark.parametrize(
    ("lines", "exclude_patterns"),
    [([_EMPTY_JSON], []), ([_EMPTY_IN_FILENAME], [".cache"])],
    ids=["no-excludes", "filename-contains-text"],
)
def test_backup_empty_snapshot_without_excludes_or_real_error_still_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lines: list[str], exclude_patterns: list[str]
) -> None:
    with pytest.raises(ResticOperationError):
        _run_backup_with_output(monkeypatch, tmp_path, lines, exclude_patterns)


@pytest.mark.parametrize("make_dir", [False, True], ids=["missing", "empty"])
def test_local_backup_of_a_missing_or_empty_directory_skips_restic(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, make_dir: bool
) -> None:
    path = tmp_path / "backup"
    if make_dir:
        path.mkdir()
    monkeypatch.setattr("storage.restic.HELPER_VOLUME_ROOT", str(tmp_path))
    marker = tmp_path / "ran"
    runner = ResticStorageRunner(
        StorageOperationSpec.from_mapping(_operation_payload()), LocalWorkspace(path), restic_binary="/usr/bin/touch"
    )
    monkeypatch.setattr(runner, "_restic_command", lambda arguments: ["/usr/bin/touch", str(marker)])

    result = runner._backup()

    assert not marker.exists()

    assert (result.status, result.result_quality, result.snapshot_id) == ("COMPLETED", OperationResultQuality.EMPTY, None)


def test_backup_passes_the_exclude_patterns_to_restic(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    payload = _operation_payload()
    payload["workspace"]["exclude_patterns"] = [".cache", ".ssh"]
    (tmp_path / "file").write_text("x")
    runner = ResticStorageRunner(StorageOperationSpec.from_mapping(payload), LocalWorkspace(tmp_path))
    commands = []
    monkeypatch.setattr(runner, "_stream", lambda command, **kwargs: commands.append(command) or (0, {"snapshot_id": SNAPSHOT_ID}))

    runner._backup()

    assert commands[0][-3:] == ["--exclude=.cache", "--exclude=.ssh", "."]


# As neurons/executor/Dockerfile pins it.
RESTIC_URL = "https://github.com/restic/restic/releases/download/v0.19.1/restic_0.19.1_linux_amd64.bz2"
RESTIC_SHA256 = "f415415624dcc452f2a02b8c33641791a8c6d6d3b65bbb3543fcf9a25151585c"


@pytest.fixture(scope="session")
def restic_binary(tmp_path_factory: pytest.TempPathFactory) -> str:
    """restic on PATH, else the pinned release, checksum-verified (CI has no restic)."""
    if found := shutil.which("restic"):
        return found
    archive = requests.get(RESTIC_URL, timeout=60).content
    assert hashlib.sha256(archive).hexdigest() == RESTIC_SHA256
    binary = tmp_path_factory.mktemp("restic") / "restic"
    binary.write_bytes(bz2.decompress(archive))
    binary.chmod(0o755)
    return str(binary)


def test_real_restic_skips_nested_excludes_and_keeps_neighbours(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, restic_binary: str
) -> None:
    """The runner's own backup arguments, run by the real restic binary against a local repository."""
    workspace = tmp_path / "workspace"
    for name in ("proj/.config/gcloud/credentials.db", "proj/.config/gcloud_notes", "proj/.config/other/x", ".env",
                 ".env.local", "proj/model.bin"):
        (workspace / name).parent.mkdir(parents=True, exist_ok=True)
        (workspace / name).write_text("x")
    payload = _operation_payload()
    payload["workspace"]["exclude_patterns"] = [".config/gcloud", ".env"]
    runner = ResticStorageRunner(StorageOperationSpec.from_mapping(payload), LocalWorkspace(workspace))
    commands = []
    monkeypatch.setattr(runner, "_stream", lambda command, **kwargs: commands.append(command) or (0, {"snapshot_id": SNAPSHOT_ID}))
    runner._backup()
    env = {**os.environ, "RESTIC_REPOSITORY": str(tmp_path / "repo"), "RESTIC_PASSWORD": "test"}

    restic = restic_binary
    subprocess.run([restic, "init"], env=env, check=True, capture_output=True)
    subprocess.run([restic, *commands[0]], cwd=workspace, env=env, check=True, capture_output=True)
    listing = subprocess.run([restic, "ls", "latest", "--json"], env=env, check=True, capture_output=True, text=True)
    paths = {entry["path"] for entry in map(json.loads, listing.stdout.splitlines()) if entry.get("path")}

    assert {"/proj/.config/gcloud_notes", "/proj/.config/other/x", "/.env.local", "/proj/model.bin"} <= paths
    assert not {path for path in paths if "/.config/gcloud/" in path or path.endswith("/.config/gcloud")}
    assert "/.env" not in paths


@pytest.mark.parametrize("patterns", [".cache", [""], [1]])
def test_operation_spec_rejects_malformed_exclude_patterns(patterns: object) -> None:
    payload = _operation_payload()
    payload["workspace"]["exclude_patterns"] = patterns

    with pytest.raises(OperationSpecError):
        StorageOperationSpec.from_mapping(payload)


def test_queued_diagnostic_logs_stay_under_the_waf_body_limit() -> None:
    lines = [f"{index}" + "ж" * 1999 for index in range(20)]

    kept = _newest_within_bytes(lines)

    assert kept == lines[-len(kept) :]
    assert len(json.dumps(kept)) <= PENDING_LOGS_MAX_BYTES + len(kept) * 2
    assert len(json.dumps({"logs": kept})) < 64_000


@pytest.mark.parametrize(("kind", "passes"), [("absent", True), ("dir", True), ("file", False)])
def test_encrypted_backup_preflight_lets_an_absent_path_through(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str, passes: bool
) -> None:
    target = tmp_path / "backup"
    if kind == "dir":
        target.mkdir()
    elif kind == "file":
        target.write_text("x")

    real_run = subprocess.run

    def run_locally(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        start = command.index("python3")
        return real_run([sys.executable, *command[start + 1 :]], capture_output=True, text=True)

    monkeypatch.setattr("storage.workspace.subprocess.run", run_locally)
    validate = lambda: WorkspaceResolver(docker_binary="docker")._validate_running_path(  # noqa: E731
        image="executor:test",
        pid=1,
        visible_root=PurePosixPath(str(tmp_path)),
        visible_path=PurePosixPath(str(target)),
        requested_path=PurePosixPath("/root/backup"),
        action=StorageAction.BACKUP,
    )

    if passes:
        validate()
    else:
        with pytest.raises(WorkspaceResolutionError, match="not a directory"):
            validate()



@pytest.mark.parametrize(
    ("returncode", "stderr", "message"),
    [
        (20, "", "backup source is not a directory: /root"),
        (20, "not a directory: root\n", "backup source is not a directory: /root: not a directory: root"),
        (67, "symlink in path: root\n",
         "backup path /root leads through a symlink, which is not followed: symlink in path: root"),
        (1, "nsenter: cannot open /proc/123/ns/user: No such file\n",
         "could not check backup path /root: exit 1: nsenter: cannot open /proc/123/ns/user: No such file"),
    ],
)
def test_encrypted_path_check_reports_the_real_failure(
    monkeypatch: pytest.MonkeyPatch, returncode: int, stderr: str, message: str
) -> None:
    """DAH-5691: only the script's own exit code means "not a directory"; docker/nsenter errors surface as-is"""
    monkeypatch.setattr(
        "storage.workspace.subprocess.run",
        lambda command, **kwargs: SimpleNamespace(returncode=returncode, stdout="", stderr=stderr),
    )
    with pytest.raises(WorkspaceResolutionError) as raised:
        WorkspaceResolver(docker_binary="docker")._validate_running_path(
            image="executor:test",
            pid=123,
            visible_root=PurePosixPath("/proc/123/root"),
            visible_path=PurePosixPath("/proc/123/root/root"),
            requested_path=PurePosixPath("/root"),
            action=StorageAction.BACKUP,
        )
    assert str(raised.value) == message

EXPIRED_LINE = "Save(<data/1234>) returned error, retrying after 1s: ExpiredToken: The provided token has expired.\n"


class _RenewalSession:
    """DAH-4945: the backend's progress and credentials routes"""

    def __init__(self, status_code: int = 200) -> None:
        self.status_code = status_code
        self.posts: list[dict[str, object]] = []
        self.puts: list[dict[str, object]] = []

    def put(self, url: str, **kwargs: object) -> SimpleNamespace:
        self.puts.append(kwargs)
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {})

    def post(self, url: str, **kwargs: object) -> SimpleNamespace:
        self.posts.append({"url": url, **kwargs})
        n = len(self.posts)
        body = {"access_key_id": f"key-{n}", "secret_access_key": f"secret-{n}", "session_token": f"token-{n}"}
        return SimpleNamespace(status_code=self.status_code, raise_for_status=lambda: None, json=lambda: body)


def _renewing_runner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    session: _RenewalSession,
    expired_runs: int,
    first_line: str | None = None,
) -> tuple[ResticStorageRunner, list[dict[str, str]]]:
    spec = ReporterSpec(api_url="https://api.test", auth_token="op-token", resource=ReporterResource.BACKUP)
    reporter = StorageEventReporter(
        OPERATION_ID, StorageAction.BACKUP, spec, session=session, sleeper=lambda _: None
    )
    events = JsonEventWriter(str(OPERATION_ID), 0, output=io.StringIO(), reporter=reporter)
    (tmp_path / "file").write_text("x")
    runner = ResticStorageRunner(
        StorageOperationSpec.from_mapping(_operation_payload()), LocalWorkspace(tmp_path), event_writer=events
    )
    environments: list[dict[str, str]] = []

    class _Popen(_FakePopen):
        def __init__(self, command: list[str], *args: object, **kwargs: object) -> None:
            super().__init__(command, *args, **kwargs)
            environments.append(dict(kwargs["env"]))
            if len(environments) <= expired_runs:
                self.stdout = iter(['{"message_type":"status","percent_done":0.5}\n', EXPIRED_LINE])
            elif first_line and len(environments) == 1:
                summary = json.dumps({"message_type": "summary", "snapshot_id": SNAPSHOT_ID})
                self.stdout = iter([*first_line.splitlines(keepends=True), summary + "\n"])

    monkeypatch.setattr("storage.restic.subprocess.Popen", _Popen)
    monkeypatch.setattr(runner, "_terminate_process", MagicMock())
    monkeypatch.setattr(
        "storage.restic.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="[]", stderr=""),
    )
    return runner, environments


@pytest.mark.parametrize(
    ("line", "renewals"),
    [
        (EXPIRED_LINE, 1),
        ("client.PutObject: The provided token has expired.\n", 1),
        ('{"message_type":"error","error":{"message":"The provided token has expired."}}\n', 1),
        ('{"message_type":"exit_error","message":"The provided token has expired."}\n', 1),
        ('{"message_type":"status","current_files":["/workspace/ExpiredToken.java"]}\n', 0),
        (
            '{"message_type":"error","error":{"message":"permission denied"},'
            '"item":"/workspace/ExpiredToken.java"}\n',
            0,
        ),
        (
            '{"message_type":"error","error":{"message":"open /workspace/ExpiredToken.java: permission denied"},'
            '"during":"archival","item":"/workspace/ExpiredToken.java"}\n',
            0,
        ),
        # restic keeps relative source paths: removing the absolute item leaves "open ExpiredToken.java: ..."
        (
            json.dumps(
                {
                    "message_type": "error",
                    "during": "archival",
                    "item": "/workspace/ExpiredToken.java",
                    "error": {"message": "/workspace/ExpiredToken.java: open ExpiredToken.java: permission denied"},
                }
            )
            + "\n",
            0,
        ),
        # expiry while restic removes its lock after the snapshot was saved
        (json.dumps({"message_type": "summary", "snapshot_id": SNAPSHOT_ID}) + "\n" + EXPIRED_LINE, 0),
    ],
)
def test_backup_renews_expired_credentials_and_reruns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, line: str, renewals: int
) -> None:
    session = _RenewalSession()
    runner, environments = _renewing_runner(
        monkeypatch, tmp_path, session, expired_runs=0, first_line=line
    )

    result = runner.run()

    assert (result.status, result.snapshot_id) == ("COMPLETED", SNAPSHOT_ID)
    assert (len(environments), len(session.posts)) == (renewals + 1, renewals)
    if renewals:
        assert [env["AWS_SESSION_TOKEN"] for env in environments] == ["session-token", "token-1"]
        assert environments[1]["AWS_ACCESS_KEY_ID"] == "key-1"
        (post,) = session.posts
        assert post["url"] == f"https://api.test/backup-logs/{OPERATION_ID}/credentials"
        assert post["headers"] == {"Authorization": "Bearer op-token"}


def test_backup_fails_when_the_backend_refuses_renewal(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runner, environments = _renewing_runner(
        monkeypatch, tmp_path, _RenewalSession(410), expired_runs=1
    )

    with pytest.raises(ResticOperationError, match="could not be renewed"):
        runner.run()
    assert len(environments) == 1


def test_backup_renews_at_most_three_times(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    session = _RenewalSession()
    runner, environments = _renewing_runner(monkeypatch, tmp_path, session, expired_runs=99)

    with pytest.raises(ResticOperationError, match="credentials expired"):
        runner.run()
    assert (len(environments), len(session.posts)) == (4, 3)


TIMEOUT_EXIT = (
    '{"message_type":"exit_error","code":1,"message":"Fatal: unable to save snapshot: client.PutObject: '
    'Put \\"https://bucket.s3.amazonaws.com/restic/v1/pods/p/data/54/54ce\\": request timeout"}\n'
)
SOCKET_EXIT = (
    '{"message_type":"exit_error","code":1,"message":"Fatal: unable to save snapshot: client.PutObject: Your socket '
    'connection to the server was not read from or written to within the timeout period. Idle connections will be closed."}\n'
)


@pytest.mark.parametrize(
    ("first_runs", "runs", "completed"),
    [
        pytest.param([TIMEOUT_EXIT], 2, True, id="one timeout reruns and completes"),
        pytest.param([SOCKET_EXIT], 2, True, id="any failed upload reruns"),
        pytest.param([TIMEOUT_EXIT, TIMEOUT_EXIT], 2, False, id="a second timeout fails"),
        pytest.param(
            [TIMEOUT_EXIT, '{"message_type":"exit_error","code":1,"message":"Fatal: repository is already locked"}\n'],
            2,
            False,
            id="a different second failure is the one reported",
        ),
        pytest.param(
            ['{"message_type":"exit_error","code":1,"message":"Fatal: repository is already locked"}\n'],
            1,
            False,
            id="no rerun for a non-network failure",
        ),
    ],
)
def test_backup_reruns_once_after_an_s3_upload_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, first_runs: list[str], runs: int, completed: bool
) -> None:
    runner, _ = _renewing_runner(monkeypatch, tmp_path, _RenewalSession(), expired_runs=0)
    calls: list[list[str]] = []

    class _Popen(_FakePopen):
        def __init__(self, command: list[str], *args: object, **kwargs: object) -> None:
            super().__init__(command, *args, **kwargs)
            calls.append(command)
            self._failed = len(calls) <= len(first_runs)
            if self._failed:
                self.stdout = iter([first_runs[len(calls) - 1]])

        def wait(self) -> int:
            return 1 if self._failed else 0

    monkeypatch.setattr("storage.restic.subprocess.Popen", _Popen)

    if completed:
        assert (runner.run().status, len(calls)) == ("COMPLETED", runs)
    else:
        with pytest.raises(ResticOperationError, match="restic backup failed with exit 1"):
            runner.run()
        assert len(calls) == runs
        # the reported cause is the last run's own fatal error, not the first run's timeout
        assert first_runs[-1].split('"message":"')[1][:30] in runner._events._reporter._restic_failure_detail


_ENOENT = "open : no such file or directory"
_SUMMARY = {"message_type": "summary", "files_restored": 38373, "total_files": 38374}


@pytest.mark.parametrize(
    ("exit_code", "summary", "errors", "expected"),
    [
        (1, _SUMMARY, [_ENOENT, "Fatal: There were 1 errors"], "PARTIAL"),
        (1, _SUMMARY, ["mkdir : no such file or directory", "lstat : no such file or directory"], "PARTIAL"),
        # restic 0.19.1 when the file goes between its owner and its timestamp
        (1, _SUMMARY, ['failed to restore timestamp of "/root/a": no such file or directory'], "PARTIAL"),
        (1, _SUMMARY, ["xattr.LList /root/a: no such file or directory"], "PARTIAL"),
        (1, _SUMMARY, ['failed to restore timestamp of "/root/a": operation not permitted'], None),
        (1, _SUMMARY, ["write : no space left on device", "Fatal: There were 1 errors"], None),
        (1, _SUMMARY, [_ENOENT, "ciphertext verification failed"], None),
        (1, _SUMMARY, ["Fatal: unable to load index: pack not found"], None),
        (1, _SUMMARY, ["open : permission denied"], None),
        # no loss bound: restore 98b90ab8 lost 471 of 38,844 files from one deleted folder
        (1, {"message_type": "summary", "files_restored": 38373, "total_files": 38844}, [_ENOENT] * 471, "PARTIAL"),
        # a folder the workload deleted: restic reports each item's open and then its lchown
        (1, _SUMMARY, [("/root/a", _ENOENT), ("/root/a", "lchown : no such file or directory")], "PARTIAL"),
        (1, {"message_type": "summary", "files_restored": 50, "total_files": 52}, [_ENOENT] * 2, "PARTIAL"),
        # the whole target vanished: restic wrote every file, then each one was removed
        (1, {"message_type": "summary", "files_restored": 2, "total_files": 2}, [_ENOENT] * 2, None),
        (1, _SUMMARY, [], None),
        (1, {"message_type": "summary", "files_restored": 0}, [_ENOENT], None),
        (1, None, [_ENOENT], None),
        (2, _SUMMARY, [_ENOENT], None),
    ],
)
def test_restore_completes_partial_only_for_vanished_files(
    monkeypatch: pytest.MonkeyPatch, exit_code: int, summary: dict | None, errors: list, expected: str | None
) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload(action="restore"))
    runner = ResticStorageRunner(operation, LocalWorkspace(Path("/workspace/restored")))

    def stream(*_a, **_k):
        # a bare message is its own item
        runner._restore_errors.extend(e if isinstance(e, tuple) else (f"/root/item{i}", e) for i, e in enumerate(errors))
        return exit_code, summary

    monkeypatch.setattr(runner, "_stream_command", stream)

    if expected is None:
        with pytest.raises(ResticOperationError):
            runner._restore()
        return
    result = runner._restore()
    assert result.status == "COMPLETED"
    assert result.result_quality is OperationResultQuality.PARTIAL


def test_failed_restore_reports_the_renter_path_not_proc_root() -> None:
    session = _ReporterSession()
    reporter = StorageEventReporter(
        OPERATION_ID,
        StorageAction.RESTORE,
        ReporterSpec(api_url="https://api.example", auth_token="token", resource=ReporterResource.RESTORE),
        session=session,
    )
    for message in (
        "open /proc/88100/root/root/cache/a: no such file or directory",  # removed by the pod's own work: not the cause
        "write /proc/88100/root/root/restored/model.safetensors: no space left on device",
        "write /proc/88100/root/root/restored/other: no space left on device",
    ):
        reporter.send({"event": "restic", "payload": {"message_type": "error", "error": {"message": message}}})
    reporter.send({"event": "restic", "payload": {"message_type": "exit_error", "message": "Fatal: There were 3 errors"}})
    reporter.send({"event": "restic", "payload": {"message_type": "summary", "files_restored": 120, "total_files": 400}})
    reporter.send({"event": "result", "status": "FAILED", "exit_code": 1})

    final = session.requests[-1]["json"]
    assert final["status"] == "FAILED"
    assert final["error_message"] == (
        "write /root/restored/model.safetensors: no space left on device; restored 120 of 400 files"
    )


def test_partial_restore_reports_restored_of_total_and_removed_items() -> None:
    session = _ReporterSession()
    reporter = StorageEventReporter(
        OPERATION_ID,
        StorageAction.RESTORE,
        ReporterSpec(api_url="https://api.example", auth_token="token", resource=ReporterResource.RESTORE),
        session=session,
    )
    for i in range(471):
        item = f"/proc/88100/root/root/data/cache/{i}.bin"
        for op in ("open", "lchown"):  # restic reports a vanished item twice; N counts items
            message = f"{op} {item}: no such file or directory"
            reporter.send({"event": "restic", "payload": {"message_type": "error", "error": {"message": message}, "item": item}})
    reporter.send({"event": "restic", "payload": {"message_type": "summary", "files_restored": 38373, "total_files": 38844}})
    reporter.send({"event": "restic", "payload": {"message_type": "exit_error", "message": "Fatal: There were 942 errors"}})
    reporter.send({"event": "result", "status": "COMPLETED", "result_quality": "PARTIAL", "exit_code": 1})

    final = session.requests[-1]["json"]
    assert final["status"] == "COMPLETED"
    assert final["result_quality"] == "PARTIAL"
    assert final["error_message"] == (
        "Restored 38373 of 38844 files; 471 were removed on the pod during the restore, first: /root/data/cache/0.bin"
    )


def test_partial_restore_counts_files_left_on_the_pod() -> None:
    session = _ReporterSession()
    reporter = StorageEventReporter(
        OPERATION_ID,
        StorageAction.RESTORE,
        ReporterSpec(api_url="https://api.example", auth_token="token", resource=ReporterResource.RESTORE),
        session=session,
    )
    # restic counted 400 writes, but 5 of the 403 files were removed afterwards: only 398 are left
    for i in range(5):
        item = f"/proc/88100/root/root/data/{i}.bin"
        message = f"open {item}: no such file or directory"
        reporter.send({"event": "restic", "payload": {"message_type": "error", "error": {"message": message}, "item": item}})
    reporter.send({"event": "restic", "payload": {"message_type": "summary", "files_restored": 400, "total_files": 403}})
    reporter.send({"event": "result", "status": "COMPLETED", "result_quality": "PARTIAL", "exit_code": 1})

    final = session.requests[-1]["json"]
    assert final["error_message"].startswith("Restored 398 of 403 files; 5 were removed")
    assert final["processed_files"] == 398


def test_real_restic_finds_each_folders_own_parent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, restic_binary: str
) -> None:
    """DAH-8883: a pod may back up several folders into its one repository; each must find its own last snapshot."""
    commands = []
    runner = ResticStorageRunner(StorageOperationSpec.from_mapping(_operation_payload()), LocalWorkspace(tmp_path))
    monkeypatch.setattr(runner, "_stream", lambda command, **kwargs: commands.append(command) or (0, {"snapshot_id": SNAPSHOT_ID}))
    runner._backup()
    env = {**os.environ, "RESTIC_REPOSITORY": str(tmp_path / "repo"), "RESTIC_PASSWORD": "test"}
    subprocess.run([restic_binary, "init"], env=env, check=True, capture_output=True)

    summaries = []
    for name in ("root", "data", "root", "data"):
        path = tmp_path / name
        if not path.exists():
            path.mkdir()
            for index in range(20):
                (path / f"{name}{index}").write_text(name)
        result = subprocess.run(
            [restic_binary, *commands[0]], cwd=path, env={**env, "PWD": str(path)}, check=True, capture_output=True, text=True
        )
        summaries.append(next(m for m in map(json.loads, result.stdout.splitlines()) if m.get("message_type") == "summary"))

    assert [summary["files_unmodified"] for summary in summaries] == [0, 0, 20, 20]


def test_a_folder_outside_the_volume_is_reached_through_the_running_pod_without_privileged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """DAH-8883: a plain pod (no gocryptfs, the host's user namespace) backs up a folder of its container layer."""
    payload = _operation_payload(mode="container", requested_path="/data")
    operation = StorageOperationSpec.from_mapping(payload)
    (tmp_path / "4321").mkdir()
    (tmp_path / "4321" / "cgroup").write_text(f"0::/docker/{CONTAINER_ID}\n")
    inspection = json.dumps([{"Id": CONTAINER_ID, "State": {"Running": True, "Pid": 4321}, "Mounts": []}])
    commands: list[list[str]] = []

    def run_docker(command: list[str], **kwargs: object) -> SimpleNamespace:
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout=inspection if command[1] == "inspect" else "", stderr="")

    monkeypatch.setattr("storage.workspace.subprocess.run", run_docker)
    workspace = WorkspaceResolver(
        docker_binary="docker", proc_root=tmp_path, environ={"LIUM_STORAGE_HELPER_IMAGE": "executor:test"}
    ).resolve(operation)

    assert workspace.path == PurePosixPath("/data")
    preflight = next(command for command in commands if command[1] == "run")
    assert preflight[preflight.index("--entrypoint") + 1] == "python3"
    assert preflight[-3:] == [str(tmp_path / "4321" / "root"), "data", "check-backup"]
    helper, _ = _launched_helper(monkeypatch, ResticStorageRunner(operation, workspace), json.dumps(payload))
    for command in (preflight, helper):
        assert command[command.index("--pid") + 1] == "host"
        assert "--privileged" not in command
        assert [command[i + 1] for i, part in enumerate(command) if part == "--cap-add"] == ["SYS_ADMIN", "SYS_PTRACE"]


@pytest.mark.parametrize(("mode", "one_file_system"), [("container", True), ("plain_volume", False)])
def test_only_a_backup_outside_the_volume_stays_on_one_file_system(
    monkeypatch: pytest.MonkeyPatch, mode: str, one_file_system: bool
) -> None:
    payload = _operation_payload(mode=mode, requested_path="/" if mode == "container" else "/root")
    runner = ResticStorageRunner(StorageOperationSpec.from_mapping(payload), NamespaceWorkspace(4321, CONTAINER_ID, PurePosixPath("/")))
    commands = []
    monkeypatch.setattr(runner, "_stream", lambda command, **kwargs: commands.append(command) or (0, {"snapshot_id": SNAPSHOT_ID}))

    runner._backup()

    assert ("--one-file-system" in commands[0]) is one_file_system
    # both paths can read /workspace: the other mode's snapshot must not be the parent
    host = commands[0][commands[0].index("--host") + 1]
    assert host == f"lium-pod-{runner._operation.pod_id}{'-container' if one_file_system else ''}"


@pytest.mark.parametrize("step", ["_backup", "_ensure_repository_for_backup"])
def test_an_operation_ends_soon_after_its_pod_is_gone(monkeypatch: pytest.MonkeyPatch, step: str) -> None:
    pod = subprocess.Popen(["sleep", "60"])
    container_id = Path(f"/proc/{pod.pid}/cgroup").read_text()  # whatever its cgroup says stands in for the ID in it
    runner = ResticStorageRunner(
        StorageOperationSpec.from_mapping(_operation_payload(mode="container", requested_path="/")),
        NamespaceWorkspace(pod.pid, container_id, PurePosixPath("/")),
    )
    restic_that_retries = ["sleep", "20"]
    monkeypatch.setattr("storage.restic.SAVED_SNAPSHOT_LOOKUP_SECONDS", 1.5)
    monkeypatch.setattr(runner, "_restic_command", lambda arguments: restic_that_retries)
    monkeypatch.setattr(runner, "_rental_restic_command", lambda arguments, working_directory: restic_that_retries)
    ends = threading.Timer(1.5, lambda: (pod.kill(), pod.wait()))
    ends.start()
    started = time.monotonic()

    with pytest.raises(ResticOperationError, match="the pod stopped or was removed"):
        getattr(runner, step)()

    assert 1.5 <= time.monotonic() - started < 10


@pytest.mark.parametrize("exited_before_check", [True, False])
def test_backup_keeps_its_snapshot_when_the_pod_stops_after_restic_exits(
    monkeypatch: pytest.MonkeyPatch, exited_before_check: bool
) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload(mode="container", requested_path="/"))
    runner = ResticStorageRunner(operation, NamespaceWorkspace(4321, CONTAINER_ID, PurePosixPath("/")))
    child = SimpleNamespace(stdout=_FakePopen(["backup"]).stdout, returncode=0 if exited_before_check else None)
    child.poll = child.wait = lambda: child.returncode
    monkeypatch.setattr("storage.restic.subprocess.Popen", lambda *args, **kwargs: child)

    def read_cgroup(path: Path) -> str:
        assert child.returncode is None
        child.returncode = 0
        raise FileNotFoundError

    monkeypatch.setattr(Path, "read_text", read_cgroup)

    result = runner._backup()

    assert result.status == "COMPLETED"
    assert result.result_quality is OperationResultQuality.FULL
    assert result.snapshot_id == SNAPSHOT_ID


@pytest.mark.parametrize("gone_at", ["status", "summary"])
def test_backup_keeps_its_snapshot_during_lock_cleanup(monkeypatch: pytest.MonkeyPatch, gone_at: str) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload(mode="container", requested_path="/"))
    workspace = NamespaceWorkspace(4321, CONTAINER_ID, PurePosixPath("/"))
    output = io.StringIO()
    events = JsonEventWriter(str(OPERATION_ID), 0, output=output)
    runner = ResticStorageRunner(operation, workspace, event_writer=events)
    lines = "".join(_FakePopen(["backup"]).stdout)
    unlocking = [sys.executable, "-c", f"import time; print({lines!r}, flush=True); time.sleep(20)"]
    monkeypatch.setattr(runner, "_rental_restic_command", lambda *args: unlocking)
    monkeypatch.setattr(Path, "read_text", lambda path: "" if gone_at in output.getvalue() else CONTAINER_ID)

    result = runner._backup()

    assert (result.status, result.snapshot_id) == ("COMPLETED", SNAPSHOT_ID)
    assert (result.result_quality, result.exit_code) == (OperationResultQuality.PARTIAL, 128 + signal.SIGTERM)


@pytest.mark.parametrize("listing", [
    "saved", "saved-after-expiry", "saved-then-stalled", "saved-then-failed",
    "cut-off", "not-saved", "refused", "stalled", "renewal-refused",
])
def test_a_snapshot_saved_before_its_summary_is_found_by_the_operation(
    monkeypatch: pytest.MonkeyPatch, listing: str
) -> None:
    session = _RenewalSession(410 if listing == "renewal-refused" else 200)
    operation = StorageOperationSpec.from_mapping(_operation_payload(mode="container", requested_path="/"))
    reporter = StorageEventReporter(
        OPERATION_ID,
        StorageAction.BACKUP,
        ReporterSpec(api_url="https://api.example", auth_token="token", resource=ReporterResource.BACKUP),
        session=session,
    )
    output = io.StringIO()
    events = JsonEventWriter(str(OPERATION_ID), 0, output=output, reporter=reporter)
    runner = ResticStorageRunner(operation, NamespaceWorkspace(4321, CONTAINER_ID, PurePosixPath("/")), event_writer=events)
    # what restic 0.19.1 prints on a SIGTERM
    stopped = (
        "import signal, sys, time\n"
        "def stop(*_):\n"
        "    print('signal terminated received, cleaning up')\n"
        "    print('{\"message_type\":\"exit_error\",\"code\":130,\"message\":\"Fatal: context canceled\"}')\n"
        "    sys.exit(130)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "print('{\"message_type\":\"status\",\"percent_done\":0.5}', flush=True)\n"
        "time.sleep(20)\n"
    )
    saved = [{"id": SNAPSHOT_ID, "summary": {"files_new": 3, "total_files_processed": 7, "total_bytes_processed": 9}}]
    answers = {
        "saved": ["echo", json.dumps(saved)],
        # restic 0.19.1 retries an expired session for minutes and prints only "Stat: 400 Bad Request"
        "saved-after-expiry": [
            "sh", "-c", '[ "$AWS_SESSION_TOKEN" = token-1 ] || exec sleep 20; echo "$0"', json.dumps(saved),
        ],
        "saved-then-stalled": ["sh", "-c", 'echo "$0"; exec sleep 20', json.dumps(saved)],
        "saved-then-failed": ["sh", "-c", 'echo "$0"; exit 1', json.dumps(saved)],
        "cut-off": ["sh", "-c", 'printf %s "$0"; exec sleep 20', json.dumps(saved)[:-5]],
        "not-saved": ["echo", "[]"],
        "refused": ["false"],
        "stalled": ["sleep", "20"],
        "renewal-refused": ["false"],
    }
    asked: list[list[str]] = []
    monkeypatch.setattr("storage.restic.SAVED_SNAPSHOT_LOOKUP_SECONDS", 1.5)
    monkeypatch.setattr(runner, "_rental_restic_command", lambda *args: [sys.executable, "-c", stopped])
    monkeypatch.setattr(runner, "_restic_command", lambda arguments: asked.append(arguments) or answers[listing])
    monkeypatch.setattr(Path, "read_text", lambda path: "" if "status" in output.getvalue() else CONTAINER_ID)

    if listing.startswith("saved"):
        result = runner._backup()
        assert (result.status, result.result_quality) == ("COMPLETED", OperationResultQuality.PARTIAL)
        assert result.snapshot_id == SNAPSHOT_ID
        events.result(result)
        sent = session.puts[-1]["json"]
        assert (sent["snapshot_id"], sent["total_files"], sent["total_bytes"], sent["files_new"]) == (SNAPSHOT_ID, 7, 9, 3)
    else:
        with pytest.raises(ResticOperationError, match="the pod stopped or was removed") as error:
            runner._backup()
        events.diagnostic(str(error.value))
        events.result(ResticResult("FAILED", None, None, 1))
        assert session.puts[-1]["json"]["error_message"] == str(error.value)  # not restic's shutdown error
    # a list, even an empty one, is the answer; only without one is the session renewed, and only then asked again
    no_list = listing in ("saved-after-expiry", "cut-off", "refused", "stalled", "renewal-refused")
    lookups = 2 if no_list and listing != "renewal-refused" else 1
    assert len(session.posts) == int(no_list)
    # after the backup itself
    assert asked[1:] == [["snapshots", "--json", "--tag", f"lium-operation:{OPERATION_ID}"]] * lookups


@pytest.mark.parametrize("path", ["/proc", "//proc", "/./proc//1/root", "/sys", "/dev/shm", "/lium-cipher"])
def test_a_system_folder_is_refused_and_the_renter_is_told(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    session = _ReporterSession()
    monkeypatch.setattr("storage.reporting.requests.Session", lambda: session)
    reporter = {"api_url": "https://api.example", "auth_token": "token", "resource": "backup"}
    payload = {**_operation_payload(mode="container", requested_path=path), "reporter": reporter}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    monkeypatch.setattr("sys.argv", ["storage_runner.py", "--spec", "-"])
    monkeypatch.setattr(storage_runner.signal, "signal", lambda *a: None)
    monkeypatch.setattr("storage.workspace.subprocess.run", lambda *a, **k: pytest.fail("docker was called"))

    assert storage_runner.main() == 1
    reported = session.requests[-1]["json"]
    assert reported["status"] == "FAILED"
    assert reported["error_message"].endswith("is a system folder and cannot be backed up or restored")


def test_a_folder_outside_the_volume_needs_the_container() -> None:
    payload = _operation_payload(mode="container", requested_path="/data")
    del payload["workspace"]["container_name"]  # type: ignore[attr-defined]
    with pytest.raises(OperationSpecError, match="container_name is required for container"):
        StorageOperationSpec.from_mapping(payload)


# Runs as root of a user namespace: starts a pod that shares it, as a pod without Sysbox shares the host's, and runs
# the launcher with a shell in restic's place, which prints whether the two host capabilities are still in reach.
SAME_USER_DRIVER = r"""
import subprocess, sys
launcher, ca, container = sys.argv[1:]
pod = subprocess.Popen(
    ["unshare", "--mount", "--net", "--pid", "--fork", "--kill-child", "--mount-proc", "/bin/sh", "-c", "echo ready; sleep 600"],
    stdout=subprocess.PIPE, text=True,
)
try:
    assert pod.stdout.readline().strip() == "ready"
    (pid,) = open(f"/proc/{pod.pid}/task/{pod.pid}/children").read().split()
    container = container or open(f"/proc/{pid}/cgroup").read()  # holds the container's ID for a real pod
    # the system's python: it needs no LD_LIBRARY_PATH, which the launcher clears
    probe = "import ctypes; libc = ctypes.CDLL(None); print([libc.prctl(23, c, 0, 0, 0) for c in (19, 21)])"
    result = subprocess.run(
        [sys.executable, "-I", "-S", launcher, pid, container, "/", "/", "/bin/sh", ca, "-c", 'exec /usr/bin/python3 -S -c "$0"', probe],
        capture_output=True, text=True,
    )
finally:
    pod.kill()
print(result.stdout + result.stderr)
"""


@pytest.mark.parametrize(
    ("container", "output"),
    [
        ("", "[0, 0]"),  # CAP_SYS_PTRACE and CAP_SYS_ADMIN are gone from the bounding set
        (CONTAINER_ID, "is not in the rental's container"),
    ],
)
def test_real_launcher_enters_only_its_own_pod_and_drops_the_host_rights(
    tmp_path: Path, container: str, output: str
) -> None:
    outer = ["unshare", "--user", "--map-root-user", "--mount", "--pid", "--fork", "--mount-proc"]
    if not shutil.which("unshare") or subprocess.run([*outer, "true"], capture_output=True).returncode != 0:
        pytest.skip("unprivileged user namespaces are not available")
    ca = tmp_path / "ca.crt"
    ca.write_text("unused")
    launcher = Path(storage_runner.__file__).parent / "storage" / "rental_exec.py"

    driver = subprocess.run(
        [*outer, sys.executable, "-c", SAME_USER_DRIVER, str(launcher), str(ca), container],
        capture_output=True, text=True, timeout=60
    )

    assert driver.stdout.strip().endswith(output), driver.stdout + driver.stderr


IMAGE = "sha256:" + "c" * 64


@pytest.mark.parametrize("encrypted", [False, True])
def test_executor_only_launches_the_helper_detached_with_the_runner_as_its_entrypoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, encrypted: bool
) -> None:
    # DAH-5893: the executor resolves the workspace and starts the helper; restic, retries and reporting run in the
    # helper, so an executor restart leaves the operation running.
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({**_operation_payload(), "detach": True})))
    monkeypatch.setattr("sys.argv", ["storage_runner.py", "--spec", "-"])
    workspace = (
        DockerUserNamespaceWorkspace(IMAGE, "rental-pod", CONTAINER_ID, 4242, PurePosixPath("/root"), True)
        if encrypted
        else DockerVolumeWorkspace(IMAGE, "customer-volume", PurePosixPath("/workspace/checkpoints"), True)
    )
    monkeypatch.setattr(storage_runner.WorkspaceResolver, "resolve", lambda self, operation: workspace)
    calls: list[tuple[list[str], dict[str, str]]] = []

    spec_inputs: list[str] = []

    def fake_run(command: list[str], *args: object, **kwargs: object) -> SimpleNamespace:
        calls.append((command, kwargs.get("env") or {}))  # type: ignore[arg-type]
        if command[1] == "exec" and command[-1] == restic.HELPER_SPEC_PATH:
            spec_inputs.append(kwargs["input"])  # type: ignore[arg-type]
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("storage.restic.subprocess.run", fake_run)
    monkeypatch.setattr("storage.restic.subprocess.Popen", lambda *a, **k: pytest.fail("the executor ran restic"))

    assert storage_runner.main() == 0

    command, env = next((c, e) for c, e in calls if c[1] == "run")
    assert "--detach" in command and "--rm" not in command
    assert f"{restic.HELPER_SPEC_DIR}:rw,nosuid,nodev,noexec,size=1m,mode=0700" in command
    entrypoint = command.index("--entrypoint")
    # the helper waits for the launching runner's own files, then runs them: its image need not hold that runner
    assert command[entrypoint + 1 : entrypoint + 7] == [
        sys.executable, IMAGE, "-I", "-c", restic._AWAIT_HELPER_RUNNER, f"{restic.HELPER_RUNNER_DIR}/storage_runner.py"
    ]
    assert command[entrypoint + 7] == "--in-helper"
    sent = next(c for c, _ in calls if c[1] == "exec" and c[-1] == restic.HELPER_RUNNER_DIR)
    assert sent[-2] == restic._UNPACK_HELPER_RUNNER
    assert ("--namespace-pid" in command and "--privileged" in command and "host" in command) is encrypted
    assert (command[-2:] == ["--container-id", CONTAINER_ID]) is encrypted
    assert ("customer-volume:/workspace:ro" in command) is not encrypted
    # DAH-7914: the plain helper may mount, only to cover /proc and the spec for restic
    assert ("SYS_ADMIN" in command and "apparmor=unconfined" in command) is not encrypted
    # review, Pixel: the helper's config (what docker inspect shows after it ends) holds no secret at all
    for secret in ("access-key", "secret-key", "session-token", "repository-password"):
        assert secret not in " ".join(command) + " ".join(env.values())
    exec_command, _ = next((c, e) for c, e in calls if c[1] == "exec" and c[-1] == restic.HELPER_SPEC_PATH)
    assert exec_command[:4] == ["/usr/bin/docker", "exec", "-i", command[command.index("--name") + 1]]
    assert exec_command[-1] == restic.HELPER_SPEC_PATH
    assert json.loads(spec_inputs[0])["repository"]["password"] == "repository-password"


@pytest.mark.parametrize(("oom_kills", "message"), [("1", "backup ran out of memory"), ("0", "backup was killed")])
def test_in_helper_a_killed_restic_child_is_reported_from_the_helper_cgroup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, oom_kills: str, message: str
) -> None:
    events = tmp_path / "memory.events"
    events.write_text(f"low 0\nhigh 0\nmax 3\noom 1\noom_kill {oom_kills}\n")
    monkeypatch.setattr("storage.restic.CGROUP_MEMORY_EVENTS", str(events))
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "file").write_text("x")
    operation = StorageOperationSpec.from_mapping(_operation_payload())
    runner = ResticStorageRunner(operation, LocalWorkspace(tmp_path / "data"), event_writer=JsonEventWriter(
        str(OPERATION_ID), 0, output=io.StringIO()))

    class SignalledPopen(_FakePopen):
        def wait(self) -> int:
            return -9  # restic is the wrapper's own child: Popen reports the signal, not 137

    monkeypatch.setattr(
        "storage.restic.subprocess.run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="[]", stderr="")
    )
    monkeypatch.setattr("storage.restic.subprocess.Popen", SignalledPopen)

    with pytest.raises(ResticOperationError, match=message):
        runner.run()


def test_in_helper_sigterm_reports_cancelled(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # cancel is `docker kill --signal TERM <helper>`: the wrapper stops restic and reports CANCELLED itself
    monkeypatch.setattr("sys.argv", ["storage_runner.py", "--in-helper", "--workspace", "/workspace"])
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(_operation_payload()))
    monkeypatch.setattr(restic, "HELPER_SPEC_PATH", str(spec))

    def cancelled(self: object) -> None:
        raise StorageOperationCancelled("storage runner received SIGTERM")

    monkeypatch.setattr(storage_runner.ResticStorageRunner, "run", cancelled)
    output = io.StringIO()
    monkeypatch.setattr(storage_runner, "JsonEventWriter", lambda *a, **k: JsonEventWriter(*a, **{**k, "output": output}))
    previous = signal.getsignal(signal.SIGTERM)
    try:
        assert storage_runner.main() == 130
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert '"status":"CANCELLED"' in output.getvalue()
    assert not spec.exists()  # read once, then removed from the helper's tmpfs


def test_encrypted_legacy_tar_restore_enters_the_target_without_following_links() -> None:
    """awscli is not a static binary and cannot run inside the rental: the helper enters the target through safe_path"""
    payload = _operation_payload(action="restore", mode="encrypted_running")
    payload.update(engine="tar_aws_cli", snapshot_id=None, legacy_object_key="legacy/object.tgz")
    runner = ResticStorageRunner(
        StorageOperationSpec.from_mapping(payload), _encrypted_workspace("/root/restored", read_only=False)
    )

    command, _ = runner._legacy_restore_execution_command("legacy/object.tgz")

    assert command[:5] == ["/usr/bin/nsenter", "-t", "4321", "-U", "--"]
    script = command.index(SAFE_ENTER_SCRIPT)
    assert command[script + 1 : script + 4] == ["/proc/4321/root", "root/restored", "restore"]
    assert command[-1] == "."


@pytest.mark.parametrize(
    ("kind", "exit_code"),
    [("missing", 66), ("empty", 66), ("file", 1), ("files", 0), ("unchecked", 0)],
)
def test_rental_launcher_checks_the_source_then_executes_restic_by_descriptor(
    tmp_path: Path, kind: str, exit_code: int
) -> None:
    """The launcher's last step, run for real: the missing/empty check, then restic executed from its descriptor
    (no path the rental could replace) with PWD and the CA path set. Joining the namespaces needs a root helper."""
    source = tmp_path / "source"
    if kind in ("empty", "files"):
        source.mkdir()
    if kind == "files":
        (source / "data").write_text("x")
    if kind == "file":
        source.write_text("x")
    # /bin/sh stands in for restic (a static binary): prints where and how it was started
    probe = 'echo "$(pwd -P) $PWD $SSL_CERT_FILE $SSL_CERT_DIR $TMPDIR $RESTIC_CACHE_DIR"'
    cwd = source if kind == "files" else tmp_path
    run = (
        "import os, runpy, sys; launcher = runpy.run_path(sys.argv[1]); "
        "launcher['exec_restic'](os.open('/bin/sh', os.O_RDONLY | os.O_CLOEXEC), *sys.argv[2:4], ['-c', sys.argv[4]])"
    )
    result = subprocess.run(
        [sys.executable, "-c", run, str(Path(storage_runner.__file__).parent / "storage" / "rental_exec.py"),
         str(cwd), "" if kind == "unchecked" else str(source), probe],
        capture_output=True,
        text=True,
    )

    assert result.returncode == exit_code, result.stderr
    assert result.stdout == (f"{cwd} {cwd} /proc/certs/lium-ca.crt /proc/certs /proc /proc/restic-cache\n" if exit_code == 0 else "")


def test_real_encrypted_restore_through_a_rental_symlink_stays_in_the_rental_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, restic_binary: str
) -> None:
    """DAH-6447 end to end, unprivileged: the runner's own launcher argv runs the real restic, by descriptor, inside
    a chrooted rental; an absolute symlink in the target resolves in the rental's root, not the caller's"""
    unshare = shutil.which("unshare")
    if not unshare:
        pytest.skip("util-linux unshare is not available")
    probe = [unshare, "--user", "--map-root-user", "--mount", "--pid", "--net", "--fork", "true"]
    if subprocess.run(probe, capture_output=True).returncode != 0:
        pytest.skip("unprivileged user namespaces are not available")

    source = tmp_path / "source"
    source.mkdir()
    (source / "file0").write_text("0")
    rental = tmp_path / "rental"
    (rental / "proc").mkdir(parents=True)
    env = {**os.environ, "RESTIC_REPOSITORY": str(rental / "repo"), "RESTIC_PASSWORD": "test"}
    subprocess.run([restic_binary, "init"], env=env, check=True, capture_output=True)
    backup = subprocess.run(
        [restic_binary, "--no-cache", "backup", "--json", "."],
        cwd=source, env=env, check=True, capture_output=True, text=True,
    )
    messages = map(json.loads, backup.stdout.splitlines())
    snapshot_id = next(m for m in messages if m.get("message_type") == "summary")["snapshot_id"]
    caller_side = tmp_path / "caller-side"
    caller_side.mkdir()
    rental_side = rental / str(caller_side).lstrip("/")
    rental_side.mkdir(parents=True)
    (rental / "data").mkdir()
    (rental / "data" / "link").symlink_to(caller_side)  # absolute: the escape the helper's own root would allow

    # the rental: own user, mount, PID and network namespaces, its /proc, chrooted into its root
    keep_alive = (
        "import os, sys, time; os.chroot(sys.argv[1]); os.chdir('/'); print('ready', flush=True); time.sleep(600)"
    )
    rental_process = subprocess.Popen(
        [*probe[:-1], "--kill-child", "/bin/sh", "-c", 'mount --bind "$1" "$1" && mount -t proc proc "$1/proc" && exec "$2" -c "$3" "$1"',
         "sh", str(rental), sys.executable, keep_alive],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        if rental_process.stdout.readline().strip() != "ready":
            pytest.skip(f"could not start a test rental: {rental_process.stderr.read()[-300:]}")
        (pid,) = Path(f"/proc/{rental_process.pid}/task/{rental_process.pid}/children").read_text().split()
        ca = tmp_path / "ca.crt"
        ca.write_text("unused by a local repository")
        monkeypatch.setattr("storage.restic.CA_BUNDLE", str(ca))
        workspace = replace(
            _encrypted_workspace("/data/link/restored", read_only=False),
            pid=int(pid),
            container_id=Path(f"/proc/{pid}/cgroup").read_text(),  # holds the container's ID for a real pod
        )
        runner = ResticStorageRunner(
            StorageOperationSpec.from_mapping(_operation_payload(action="restore", mode="encrypted_running")),
            workspace,
            restic_binary=restic_binary,
        )
        command, _ = runner._restore_execution_command(snapshot_id)
        helper = [sys.executable, *command[1:]]

        result = subprocess.run(helper, env={**env, "RESTIC_REPOSITORY": "/repo"}, capture_output=True, text=True)
    finally:
        rental_process.kill()
        rental_process.wait()

    # exit 1 is fine: restic cannot restore the caller's uid, which the rental's user namespace does not map
    assert result.returncode in (0, 1), result.stdout + result.stderr
    assert (rental_side / "restored" / "file0").read_text() == "0"
    assert list(caller_side.iterdir()) == []
    assert not (rental / "proc" / "certs").exists()  # the CA tmpfs lived only in restic's own mount namespace


@pytest.mark.parametrize(
    ("privileged", "joined"),
    [(True, ["net", "mnt", "user"]), (False, ["user", "net", "mnt"])],
)
def test_launcher_joins_the_user_namespace_last_unless_only_it_grants_the_others(
    privileged: bool, joined: list[str]
) -> None:
    """Privileged (the helper), net and mnt go first: after joining the rental's user namespace the helper can no
    longer join a network namespace an ancestor user namespace owns. Unprivileged, they are retried after it."""
    launcher = runpy.run_path(str(Path(storage_runner.__file__).parent / "storage" / "rental_exec.py"))
    calls: list[str] = []

    def setns(name: str, flag: int) -> None:
        if not privileged and "user" not in calls and name != "user":
            raise PermissionError(1, "setns: Operation not permitted")
        calls.append(name)

    launcher["join_namespaces"](setns, [("net", 1), ("mnt", 2), ("user", 3)])

    assert calls == joined


def test_launcher_fails_when_the_user_namespace_itself_is_refused() -> None:
    launcher = runpy.run_path(str(Path(storage_runner.__file__).parent / "storage" / "rental_exec.py"))

    def setns(name: str, flag: int) -> None:
        raise PermissionError(1, "setns: Operation not permitted")

    with pytest.raises(PermissionError):
        launcher["join_namespaces"](setns, [("net", 1), ("mnt", 2), ("user", 3)])


# Runs as root of a user namespace that owns the network namespace: starts the rental in a child user namespace that
# keeps that network (owned by its ancestor, as under Sysbox), serves TLS on its loopback with a certificate the
# rental trusts in its own /etc/ssl/certs, and runs the launcher as the privileged helper does.
ANCESTOR_NET_DRIVER = r"""
import http.server, ssl, subprocess, sys, threading
launcher, rental, restic, ca, cert, key = sys.argv[1:]
subprocess.run(["ip", "link", "set", "lo", "up"], check=True)
server = http.server.HTTPServer(("127.0.0.1", 0), http.server.BaseHTTPRequestHandler)
context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
context.load_cert_chain(cert, key)
server.socket = context.wrap_socket(server.socket, server_side=True)
threading.Thread(target=server.serve_forever, daemon=True).start()
keep_alive = "import os, sys, time; os.chroot(sys.argv[1]); print('ready', flush=True); time.sleep(600)"
rental_process = subprocess.Popen(
    ["unshare", "--user", "--map-root-user", "--mount", "--pid", "--fork", "--kill-child", "/bin/sh", "-c",
     'mount --bind "$1" "$1" && mount -t proc proc "$1/proc" && exec "$2" -c "$3" "$1"', "sh", rental, sys.executable, keep_alive],
    stdout=subprocess.PIPE, text=True,
)
try:
    assert rental_process.stdout.readline().strip() == "ready"
    (pid,) = open(f"/proc/{rental_process.pid}/task/{rental_process.pid}/children").read().split()
    cgroup = open(f"/proc/{pid}/cgroup").read()  # holds the container's ID for a real pod
    repository = f"rest:https://127.0.0.1:{server.server_port}/"
    # restic retries a TLS failure with backoff for minutes: its first retry line already names the cause
    result = subprocess.run(
        ["timeout", "10", sys.executable, "-I", "-S", launcher, pid, cgroup, "/", "", restic, ca, "--no-cache", "-r",
         repository, "cat", "config"],
        capture_output=True, text=True, env={"RESTIC_PASSWORD": "test"},
    )
finally:
    rental_process.kill()
print(result.returncode)
print(result.stdout + result.stderr)
"""


def test_real_launcher_joins_an_ancestor_owned_network_and_ignores_the_rentals_cas(
    tmp_path: Path, restic_binary: str
) -> None:
    """DAH-6447: the network namespace belongs to an ancestor of the rental's user namespace (joining the user
    namespace first would drop the right to join it), and a CA the rental installed in /etc/ssl/certs must not
    authenticate a server on that network: restic trusts only the helper's CA."""
    unshare = shutil.which("unshare")
    if not unshare:
        pytest.skip("util-linux unshare is not available")
    outer = [unshare, "--user", "--map-root-user", "--net", "--mount", "--fork"]
    if subprocess.run([*outer, unshare, "--user", "--map-root-user", "--pid", "--fork", "true"]).returncode != 0:
        pytest.skip("unprivileged user namespaces are not available")
    if not (shutil.which("ip") and shutil.which("openssl")):
        pytest.skip("ip and openssl are needed")

    rental = tmp_path / "rental"
    (rental / "proc").mkdir(parents=True)
    (rental / "etc" / "ssl" / "certs").mkdir(parents=True)
    cert, key = tmp_path / "server.pem", tmp_path / "server.key"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=127.0.0.1",
         "-addext", "subjectAltName=IP:127.0.0.1", "-keyout", str(key), "-out", str(cert)],
        check=True, capture_output=True,
    )
    shutil.copy(cert, rental / "etc" / "ssl" / "certs" / "rental-installed.pem")
    ca = tmp_path / "ca.crt"
    ca.write_text("the helper's CA bundle, which trusts nothing here")
    launcher = Path(storage_runner.__file__).parent / "storage" / "rental_exec.py"

    driver = subprocess.run(
        [*outer, sys.executable, "-c", ANCESTOR_NET_DRIVER, str(launcher), str(rental), restic_binary, str(ca),
         str(cert), str(key)],
        capture_output=True, text=True, timeout=120,
    )

    assert driver.returncode == 0, driver.stderr
    code, output = driver.stdout.split("\n", 1)
    assert "setns" not in output, output  # joined the ancestor-owned network
    assert "certificate signed by unknown authority" in output, output
    assert code != "0"


@pytest.mark.parametrize("encrypted", [False, True])
def test_legacy_restore_downloads_from_the_root_directory(tmp_path: Path, encrypted: bool) -> None:
    """awscli resolves `-` through getcwd, which fails inside the rental's tree under an encrypted helper."""
    payload = _operation_payload(action="restore")
    payload.update(engine="tar_aws_cli", snapshot_id=None, legacy_object_key="legacy/object.tgz")
    workspace = (
        _encrypted_workspace("/root/r", read_only=False)
        if encrypted
        else LocalWorkspace(Path("/workspace/r"))
    )
    command, _ = ResticStorageRunner(
        StorageOperationSpec.from_mapping(payload), workspace
    )._legacy_restore_execution_command("legacy/object.tgz")
    script = command[command.index("/bin/bash") + 4]  # after "-o pipefail -c"
    record, fake_aws, target = tmp_path / "aws_cwd", tmp_path / "aws", tmp_path / "r"
    target.mkdir()
    fake_aws.write_text(f'#!/bin/sh\npwd > "{record}"\n')
    fake_aws.chmod(0o755)

    subprocess.run(
        ["/bin/bash", "-o", "pipefail", "-c", script, "bash", str(fake_aws), "bucket", "k", "."],
        cwd=target,
        capture_output=True,
    )

    assert record.read_text().strip() == "/"


def test_load_operation_reads_the_spec_from_stdin_and_refuses_a_spec_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # the spec carries the repository credentials: it never sits in a file on the node, even briefly
    payload = {"action": "restore", "repository": {"password": "p"}}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    assert storage_runner._load_operation("-") == payload

    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(payload))
    with pytest.raises(OperationSpecError, match="stdin"):
        storage_runner._load_operation(str(spec))


def test_a_cancel_that_finished_before_the_runner_started_starts_no_helper(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The cancel found no runner to signal: its marker alone must keep the helper from starting."""
    marker = tmp_path / "op.cancel"
    marker.touch()
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({**_operation_payload(), "detach": True})))
    monkeypatch.setattr("sys.argv", ["storage_runner.py", "--spec", "-", "--cancel-file", str(marker)])
    workspace = DockerVolumeWorkspace(IMAGE, "customer-volume", PurePosixPath("/workspace/checkpoints"), True)
    monkeypatch.setattr(storage_runner.WorkspaceResolver, "resolve", lambda self, operation: workspace)
    monkeypatch.setattr("storage.restic.subprocess.run", lambda *a, **k: pytest.fail("a helper was started"))
    output = io.StringIO()
    monkeypatch.setattr(storage_runner, "JsonEventWriter", lambda *a, **k: JsonEventWriter(*a, **{**k, "output": output}))
    previous = signal.getsignal(signal.SIGTERM)
    try:
        assert storage_runner.main() == 130
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert '"status":"CANCELLED"' in output.getvalue()


def test_without_detach_the_executor_returns_only_when_the_helper_ends(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """An older validator (no spec "detach") reads the runner's exit as the end, so the runner follows the helper."""
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(_operation_payload())))
    monkeypatch.setattr("sys.argv", ["storage_runner.py", "--spec", "-"])
    workspace = DockerVolumeWorkspace(IMAGE, "customer-volume", PurePosixPath("/workspace/checkpoints"), True)
    monkeypatch.setattr(storage_runner.WorkspaceResolver, "resolve", lambda self, operation: workspace)
    calls: list[str] = []

    def fake_run(command: list[str], *args: object, **kwargs: object) -> SimpleNamespace:
        calls.append(command[1])
        return SimpleNamespace(returncode=0, stdout="3\n" if command[1] == "wait" else "", stderr="")

    monkeypatch.setattr("storage.restic.subprocess.run", fake_run)

    assert storage_runner.main() == 3
    assert calls[-6:] == ["run", "exec", "exec", "logs", "wait", "rm"]


def test_the_helper_spec_write_is_atomic_and_private(tmp_path: Path) -> None:
    # the exact script the executor runs through `docker exec -i`: the spec appears whole, readable by its owner only
    target = tmp_path / "spec.json"
    subprocess.run([sys.executable, "-I", "-c", restic._WRITE_HELPER_SPEC, str(target)], input='{"a":1}', text=True, check=True)
    assert target.read_text() == '{"a":1}'
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert not (tmp_path / "spec.json.part").exists()


def test_the_helper_gets_the_files_of_the_runner_that_launched_it(tmp_path: Path) -> None:
    # the exact scripts the launch runs in the helper: a runner staged outside the image arrives whole and is started
    staged = tmp_path / "staged"
    (staged / "storage").mkdir(parents=True)
    (staged / "storage_runner.py").write_text("import sys\nfrom storage import marker\nprint(marker.NAME, *sys.argv[1:])\n")
    # a regular package, as the real one: it must win over an installed `storage` further down sys.path
    (staged / "storage" / "__init__.py").write_text("")
    (staged / "storage" / "marker.py").write_text("NAME = 'staged'\n")
    target = tmp_path / "in-helper"
    waiting = subprocess.Popen(
        [sys.executable, "-I", "-c", restic._AWAIT_HELPER_RUNNER, str(target / "storage_runner.py"), "--in-helper"],
        stdout=subprocess.PIPE, text=True,
    )
    subprocess.run(
        [sys.executable, "-I", "-c", restic._UNPACK_HELPER_RUNNER, str(target)],
        input=restic._runner_archive(staged / "storage_runner.py"), text=True, check=True,
    )
    assert waiting.communicate(timeout=30)[0] == "staged --in-helper\n"
    assert not (tmp_path / "in-helper.part").exists()


@pytest.mark.parametrize("failing", [restic.HELPER_RUNNER_DIR, restic.HELPER_SPEC_PATH])
def test_a_failed_hand_off_removes_the_started_helper(monkeypatch: pytest.MonkeyPatch, failing: str) -> None:
    runner = ResticStorageRunner(
        StorageOperationSpec.from_mapping(_operation_payload()),
        DockerVolumeWorkspace(IMAGE, "customer-volume", PurePosixPath("/workspace"), True),
    )
    calls: list[list[str]] = []

    def fake_run(command: list[str], *args: object, **kwargs: object) -> SimpleNamespace:
        calls.append(command)
        failed = command[1] == "exec" and command[-1] == failing
        return SimpleNamespace(returncode=1 if failed else 0, stdout="", stderr="exec failed")

    monkeypatch.setattr("storage.restic.subprocess.run", fake_run)
    with pytest.raises(ResticOperationError, match="did not start"):
        runner.launch_wrapper_helper("/usr/bin/python3", RUNNER, "{}")
    assert calls[-1][1:3] == ["rm", "--force"]


def test_an_unreadable_runner_starts_no_helper(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    runner = ResticStorageRunner(
        StorageOperationSpec.from_mapping(_operation_payload()),
        DockerVolumeWorkspace(IMAGE, "customer-volume", PurePosixPath("/workspace"), True),
    )
    monkeypatch.setattr("storage.restic.subprocess.run", lambda *a, **k: pytest.fail("docker ran"))
    with pytest.raises(OSError):
        runner.launch_wrapper_helper("/usr/bin/python3", str(tmp_path / "storage_runner.py"), "{}")


def test_a_cancel_during_the_wait_for_the_runner_ends_the_helper(tmp_path: Path) -> None:
    waiting = subprocess.Popen([sys.executable, "-I", "-c", restic._AWAIT_HELPER_RUNNER, str(tmp_path / "never.py")])
    time.sleep(0.5)
    waiting.terminate()
    assert waiting.wait(timeout=10) == 130
