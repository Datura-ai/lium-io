import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest
from storage import restic
from storage.models import (
    OperationResultQuality,
    OperationSpecError,
    StorageOperationSpec,
)
from storage.restic import (
    JsonEventWriter,
    ResticOperationError,
    ResticStorageRunner,
)
from storage.safe_path import SAFE_ENTER_SCRIPT, SYMLINK_EXIT
from storage.workspace import (
    LocalWorkspace,
    WorkspaceResolutionError,
    WorkspaceResolver,
)

OPERATION_ID = UUID("11111111-1111-4111-8111-111111111111")
POD_ID = UUID("22222222-2222-4222-8222-222222222222")
SNAPSHOT_ID = "a" * 64
CONTAINER_ID = "b" * 64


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
    if mode == "encrypted_running":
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


def test_restore_requires_snapshot_id() -> None:
    payload = _operation_payload(action="restore")
    payload["snapshot_id"] = None

    with pytest.raises(OperationSpecError, match="snapshot_id is required"):
        StorageOperationSpec.from_mapping(payload)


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


def test_requested_path_must_stay_inside_volume() -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload(requested_path="/etc"))

    with pytest.raises(WorkspaceResolutionError, match="outside volume path"):
        WorkspaceResolver(environ={"LIUM_STORAGE_HELPER_IMAGE": "executor:test"}).resolve(operation)


def test_plain_restore_rejects_nonempty_target(monkeypatch: pytest.MonkeyPatch) -> None:
    operation = StorageOperationSpec.from_mapping(_operation_payload(action="restore"))

    monkeypatch.setattr(
        "storage.workspace.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=21, stdout="", stderr=""),
    )

    with pytest.raises(WorkspaceResolutionError, match="new or empty"):
        WorkspaceResolver(environ={"LIUM_STORAGE_HELPER_IMAGE": "executor:test"}).resolve(operation)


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


def test_spec_refuses_a_volume_passphrase() -> None:
    # DAH-3274: the spec file lands on the provider's disk; a validator that still puts the
    # gocryptfs passphrase in it is refused before anything is built from it.
    payload = _operation_payload(action="restore", mode="encrypted_running")
    payload["workspace"]["volume_passphrase"] = "gocryptfs-secret"

    with pytest.raises(OperationSpecError, match="must not carry volume_passphrase"):
        StorageOperationSpec.from_mapping(payload)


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


def test_a_restore_through_a_symlink_fails_with_a_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = ResticStorageRunner(
        StorageOperationSpec.from_mapping(_operation_payload(action="restore")),
        LocalWorkspace(Path("/workspace/r")),
    )
    monkeypatch.setattr(runner, "_stream_command", lambda *a, **k: (SYMLINK_EXIT, None))

    with pytest.raises(ResticOperationError, match="symlink, which is not followed"):
        runner._restore()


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


_EMPTY_JSON = '{"message_type":"exit_error","code":1,"message":"Fatal: unable to save snapshot: snapshot is empty"}\n'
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


_ENOENT = "open : no such file or directory"
_SUMMARY = {"message_type": "summary", "files_restored": 38373, "total_files": 38374}


@pytest.mark.parametrize(
    ("exit_code", "summary", "errors", "expected"),
    [
        (1, _SUMMARY, [_ENOENT, "Fatal: There were 1 errors"], "PARTIAL"),
        (1, _SUMMARY, ["mkdir : no such file or directory", "lstat : no such file or directory"], "PARTIAL"),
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


def test_backup_passes_the_exclude_patterns_to_restic(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    payload = _operation_payload()
    payload["workspace"]["exclude_patterns"] = [".cache", ".ssh"]
    (tmp_path / "file").write_text("x")
    runner = ResticStorageRunner(StorageOperationSpec.from_mapping(payload), LocalWorkspace(tmp_path))
    commands = []
    monkeypatch.setattr(runner, "_stream", lambda command, **kwargs: commands.append(command) or (0, {"snapshot_id": SNAPSHOT_ID}))

    runner._backup()

    assert commands[0][-3:] == ["--exclude=.cache", "--exclude=.ssh", "."]
