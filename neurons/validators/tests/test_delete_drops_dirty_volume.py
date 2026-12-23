"""DAH-5101: a delete does not wait for the pod's unwritten volume data to reach a slow disk.
The volume's files are unlinked on the host before the stop, so the kernel drops their unwritten
pages at the last close instead of flushing them at the unmount (Kosta85's node, 8c7d58d6-2ac4-4d77-a9b0-d86f5559782b).
"""
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from services.storage_operations import REMOTE_OPERATION_DIRECTORY
from services.docker_service import (
    _wipe_volume_cmd,
)

WIPE_CMD = _wipe_volume_cmd("volume_dirty", "pod_dirty")

_DOCKER_ROOT = "/var/lib/docker"
_PLUGIN_ID = "0123456789abcdef"


def _run_wipe(
    tmp_path: Path,
    volume: str,
    driver: str,
    mountpoint: str,
    *,
    users: str = "pod_dirty",
    fail: str = "",
    operation_volumes: tuple[str, ...] = (),
    volume_markers: tuple[str, ...] = (),
) -> subprocess.CompletedProcess:
    """Runs the wipe command under sh against a docker stub whose answers come from the arguments;
    `users` is what `docker ps` lists on the volume, `fail` names the stub call that exits nonzero
    (inspect, ps, info, plugin). Returns the process."""
    host_root = tmp_path / "host"
    operations = tmp_path / "storage-operations"
    operations.mkdir(exist_ok=True)
    for i, name in enumerate(operation_volumes):
        spec = {"action": "backup", "workspace": {"volume_name": name}}
        (operations / f"op{i}.json").write_text(json.dumps(spec, separators=(",", ":"), sort_keys=True))
    for i, name in enumerate(volume_markers):
        # a running operation: the runner has stripped its spec to the reporter, the marker stays
        (operations / f"run{i}.json").write_text(json.dumps({"reporter": {"resource": "backup"}}))
        (operations / f"run{i}.volume").write_text(f"{name}\n")
    docker = tmp_path / "docker"
    docker.write_text(
        "#!/bin/sh\n"
        f"fail={shlex.quote(fail)}\n"
        'case "$*" in\n'
        f'  *"{{{{.Driver}}}} {{{{.Mountpoint}}}}"*) [ "$fail" = inspect ] && exit 1; echo {shlex.quote(driver + " " + mountpoint)};;\n'
        f'  *"ps -a --filter volume="*) [ "$fail" = ps ] && exit 1; printf %s {shlex.quote(users)};;\n'
        f'  *"{{{{.DockerRootDir}}}}"*) [ "$fail" = info ] && exit 1; echo {_DOCKER_ROOT};;\n'
        f'  *"{{{{.Id}}}}"*) [ "$fail" = plugin ] && exit 1; echo {_PLUGIN_ID};;\n'
        "  *) exit 99;;\n"
        "esac\n"
    )
    docker.chmod(0o755)
    command = (
        _wipe_volume_cmd(volume, "pod_dirty")
        .replace("/usr/bin/docker", str(docker))
        .replace("/proc/1/root", str(host_root))
        .replace(str(REMOTE_OPERATION_DIRECTORY), str(operations))
    )
    return subprocess.run(["sh", "-c", command], capture_output=True, text=True)


def _host_files(tmp_path: Path, *dirs: str) -> dict[str, Path]:
    # every host-side dir the wipe might touch, each holding one file that must survive unless wiped
    host_root = tmp_path / "host"
    files = {}
    for rel in dirs:
        directory = host_root / rel.lstrip("/")
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "data.bin").write_bytes(b"x")
        files[rel] = directory / "data.bin"
    return files


_LOCAL_MOUNT = f"{_DOCKER_ROOT}/volumes/volume_dirty/_data"
_VLOOPBACK_HOST_DIR = f"{_DOCKER_ROOT}/plugins/{_PLUGIN_ID}/propagated-mount/volume_dirty"
_OTHER_DIRS = (
    f"{_DOCKER_ROOT}/volumes/other/_data",
    f"{_DOCKER_ROOT}/plugins/{_PLUGIN_ID}/propagated-mount/other",
    "/etc",
)


@pytest.mark.parametrize(
    "driver, mountpoint, wiped_dir",
    [
        ("local", _LOCAL_MOUNT, _LOCAL_MOUNT),
        ("vloopback:v3", "/mnt/volume_dirty", _VLOOPBACK_HOST_DIR),
        ("vloopback", "/mnt/volume_dirty", _VLOOPBACK_HOST_DIR),
    ],
)
@pytest.mark.parametrize("users", ["pod_dirty", ""], ids=["pod-on-volume", "pod-already-gone"])
def test_wipe_removes_only_the_volumes_files_under_its_expected_host_dir(
    tmp_path, driver, mountpoint, wiped_dir, users
):
    files = _host_files(tmp_path, wiped_dir, *_OTHER_DIRS)

    completed = _run_wipe(tmp_path, "volume_dirty", driver, mountpoint, users=users)

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == f"wiped {wiped_dir}"
    assert "docker run" not in WIPE_CMD and "docker exec" not in WIPE_CMD
    assert not files[wiped_dir].exists()
    assert all(files[other].exists() for other in _OTHER_DIRS)
    assert (tmp_path / "host" / wiped_dir.lstrip("/")).is_dir()


@pytest.mark.parametrize("driver, mountpoint", [("local", _LOCAL_MOUNT), ("vloopback:v3", "/mnt/volume_dirty")])
def test_wipe_leaves_a_volume_whose_backup_is_starting(tmp_path, driver, mountpoint):
    # DAH-7077: the backup's spec names the volume before its helper mounts it
    wiped_dir = _LOCAL_MOUNT if driver == "local" else _VLOOPBACK_HOST_DIR
    files = _host_files(tmp_path, wiped_dir)

    completed = _run_wipe(tmp_path, "volume_dirty", driver, mountpoint, operation_volumes=("other", "volume_dirty"))

    assert completed.returncode == 7
    assert completed.stdout.strip() == "volume has a storage operation"
    assert files[wiped_dir].exists()


def test_wipe_leaves_a_volume_whose_running_operation_stripped_its_spec(tmp_path):
    # Pixel's review: the runner rewrites the spec without the workspace once it has read it
    files = _host_files(tmp_path, _LOCAL_MOUNT)

    completed = _run_wipe(tmp_path, "volume_dirty", "local", _LOCAL_MOUNT, volume_markers=("volume_dirty",))

    assert completed.returncode == 7
    assert files[_LOCAL_MOUNT].exists()


@pytest.mark.parametrize("flag", ["--source-volume", "--target-volume"])
def test_wipe_leaves_a_volume_a_legacy_tar_job_runs_on(tmp_path, flag):
    files = _host_files(tmp_path, _LOCAL_MOUNT)
    job = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)", flag, "volume_dirty", "--backup-path", "/x"]
    )
    try:
        completed = _run_wipe(tmp_path, "volume_dirty", "local", _LOCAL_MOUNT)
    finally:
        job.kill()
        job.wait()

    assert completed.returncode == 7
    assert files[_LOCAL_MOUNT].exists()


def test_wipe_runs_when_only_another_volume_has_a_marker_or_legacy_job(tmp_path):
    files = _host_files(tmp_path, _LOCAL_MOUNT)
    job = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)", "--source-volume", "volume_dirty_2", "--backup-path", "/x"]
    )
    try:
        completed = _run_wipe(tmp_path, "volume_dirty", "local", _LOCAL_MOUNT, volume_markers=("volume_dirty_2",))
    finally:
        job.kill()
        job.wait()

    assert completed.returncode == 0, completed.stderr
    assert not files[_LOCAL_MOUNT].exists()


def test_wipe_runs_when_only_another_volume_has_a_storage_operation(tmp_path):
    files = _host_files(tmp_path, _LOCAL_MOUNT)

    completed = _run_wipe(tmp_path, "volume_dirty", "local", _LOCAL_MOUNT, operation_volumes=("volume_dirty_2",))

    assert completed.returncode == 0, completed.stderr
    assert not files[_LOCAL_MOUNT].exists()


@pytest.mark.parametrize(
    "driver, mountpoint, users, fail, exit_status",
    [
        ("local", _LOCAL_MOUNT, "pod_dirty", "inspect", 2),
        ("local", _LOCAL_MOUNT, "pod_dirty", "ps", 2),
        ("local", "", "pod_dirty", "", 5),
        ("local", f"{_DOCKER_ROOT}/volumes/other/_data", "pod_dirty", "", 5),
        ("local", "/", "pod_dirty", "", 5),
        ("vloopback:v3", "/mnt/other", "pod_dirty", "", 5),
        ("vloopback:v3", "", "pod_dirty", "", 5),
        ("vloopback:v3", "/mnt/volume_dirty", "pod_dirty", "info", 3),
        ("vloopback:v3", "/mnt/volume_dirty", "pod_dirty", "plugin", 3),
        ("nfs", "/mnt/volume_dirty", "pod_dirty", "", 5),
        ("local", _LOCAL_MOUNT, "pod_dirty", "none", 4),
        # a running backup's helper still reads the volume (review, 27.10)
        ("local", _LOCAL_MOUNT, "pod_dirty\nlium-storage-0123456789ab", "", 6),
        ("local", _LOCAL_MOUNT, "lium-storage-0123456789ab", "", 6),
        ("vloopback:v3", "/mnt/volume_dirty", "pod_dirty\nlium-storage-0123456789ab", "", 6),
    ],
)
def test_wipe_removes_nothing_when_a_lookup_fails_or_the_volume_is_shared_or_the_path_is_unexpected(
    tmp_path, driver, mountpoint, users, fail, exit_status
):
    # the BLOCKER of the review: an empty or foreign path must never reach the rm
    dirs = _OTHER_DIRS + (_VLOOPBACK_HOST_DIR, _LOCAL_MOUNT) if exit_status != 4 else _OTHER_DIRS
    files = _host_files(tmp_path, *dirs)

    completed = _run_wipe(tmp_path, "volume_dirty", driver, mountpoint, users=users, fail=fail)

    assert completed.returncode == exit_status, completed.stdout + completed.stderr
    assert all(file.exists() for file in files.values())
    assert sorted(os.listdir(tmp_path / "host")) == sorted(
        {rel.lstrip("/").split("/")[0] for rel in dirs}
    )


def test_wipe_reports_a_failed_rm_instead_of_a_success(tmp_path):
    files = _host_files(tmp_path, _LOCAL_MOUNT)
    (files[_LOCAL_MOUNT].parent / "data.bin").chmod(0o444)
    files[_LOCAL_MOUNT].parent.chmod(0o555)
    try:
        completed = _run_wipe(tmp_path, "volume_dirty", "local", _LOCAL_MOUNT)
    finally:
        files[_LOCAL_MOUNT].parent.chmod(0o755)

    assert completed.returncode != 0
    assert "wiped" not in completed.stdout
