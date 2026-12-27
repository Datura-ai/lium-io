"""DAH-7320: the plugin's s3fs wrapper and the host script that mounts the cache disk, run with stub tools."""

import os
import subprocess
from pathlib import Path

import pytest

from services import s3fs_cache_disk

WRAPPER = Path(__file__).parent.parent / "s3fs_volume_plugin" / "s3fs"


def _stubs(tmp_path, **scripts) -> dict:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in scripts.items():
        stub = bin_dir / name.replace("_", ".")
        stub.write_text(f'#!/bin/sh\necho "{name.replace("_", ".")} $*" >> "{tmp_path}/calls"\n{body}\n')
        stub.chmod(0o755)
    return {"PATH": f"{bin_dir}:{os.environ['PATH']}"}


@pytest.mark.parametrize("mounted", [True, False])
def test_the_plugin_uses_a_cache_only_on_its_own_disk(tmp_path, mounted):
    env = _stubs(tmp_path, mountpoint=f"exit {0 if mounted else 1}")
    script = WRAPPER.read_text().replace("exec /usr/bin/s3fs", "printf '%s\\n'")

    args = subprocess.run(
        ["sh", "-c", script, "s3fs", "/mnt/x", "-o", "allow_other,bucket=b"], env=env, capture_output=True, text=True, check=True
    ).stdout.splitlines()

    cache = ["-o", "use_cache=/var/cache/s3fs,del_cache,ensure_diskfree=1024"] if mounted else []
    assert args == [*cache, "/mnt/x", "-o", "allow_other,bucket=b"]


def _run_host_script(tmp_path, *, free_gb, node_has_cryptsetup=True, before_uptime=10**10) -> tuple[str, str]:
    rootfs = tmp_path / "plugins" / "abcdef0123456789" / "rootfs"
    (rootfs / "usr/local/bin").mkdir(parents=True)
    (rootfs / "usr/local/bin/s3fs").touch(0o755)
    loader = rootfs / "usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"
    loader.parent.mkdir(parents=True)
    loader.write_text(f'#!/bin/sh\necho "loader $*" >> "{tmp_path}/calls"\n')
    loader.chmod(0o755)
    env = _stubs(
        tmp_path,
        mountpoint="exit 1",
        df=f"echo header; echo disk 0 0 {free_gb * 1024**2}",
        fallocate=': > "$3"',
        losetup="echo /dev/loop7",
        mkfs_ext4="exit 1",
        umount="",
        **({"cryptsetup": ""} if node_has_cryptsetup else {}),
    )
    env["PATH"] = f"{tmp_path}/bin:/usr/bin:/bin"  # not /usr/sbin, where this machine's own cryptsetup is
    out = subprocess.run(
        ["sh", "-c", s3fs_cache_disk._HOST_SCRIPT, "sh", str(tmp_path), "abcdef0123456789", str(before_uptime)],
        env=env, capture_output=True, text=True, check=True,
    ).stdout
    assert not (rootfs / "var/cache/s3fs.img").exists()
    return out.splitlines()[-1], (tmp_path / "calls").read_text()


def test_a_failed_step_releases_the_disk(tmp_path):
    result, calls = _run_host_script(tmp_path, free_gb=s3fs_cache_disk.CACHE_DISK_GB + s3fs_cache_disk.KEEP_FREE_GB)

    assert result == "s3fs_cache_skipped mkfs"
    assert calls.endswith("cryptsetup close lium-s3fs-abcdef012345\nlosetup -d /dev/loop7\n")


def test_a_node_without_cryptsetup_runs_the_copy_in_the_plugin(tmp_path):
    result, calls = _run_host_script(tmp_path, free_gb=100, node_has_cryptsetup=False)

    rootfs = tmp_path / "plugins/abcdef0123456789/rootfs"
    plugin_cryptsetup = f"loader --library-path {rootfs}/usr/lib/x86_64-linux-gnu {rootfs}/usr/sbin/cryptsetup"
    assert f"{plugin_cryptsetup} -q open --type plain" in calls
    assert result == "s3fs_cache_skipped mkfs"  # the stubbed next step, so the disk was opened


def test_a_node_short_of_space_gets_no_disk(tmp_path):
    result, calls = _run_host_script(tmp_path, free_gb=s3fs_cache_disk.CACHE_DISK_GB)

    assert result == "s3fs_cache_skipped no_space"
    assert "fallocate" not in calls


def test_a_command_that_reaches_the_host_late_takes_no_disk(tmp_path):
    result, calls = _run_host_script(tmp_path, free_gb=100, before_uptime=1)

    assert result == "s3fs_cache_skipped late"
    assert "fallocate" not in calls


@pytest.mark.parametrize("docker_hangs", [False, True])
def test_the_whole_command_ends_in_time(tmp_path, monkeypatch, docker_hangs):
    monkeypatch.setattr(s3fs_cache_disk, "TIMEOUT_SECONDS", 1)
    env = _stubs(tmp_path, docker="sleep 30" if docker_hangs else "echo of-$1", nsenter="echo s3fs_cache_ready")
    command = s3fs_cache_disk.cache_disk_command("s3fs-test", before_uptime=99).replace("/usr/bin/docker", "docker")

    out = subprocess.run(["sh", "-c", command], env=env, capture_output=True, text=True, timeout=10).stdout

    calls = (tmp_path / "calls").read_text()
    if docker_hangs:
        assert (out, "nsenter" in calls) == ("s3fs_cache_skipped command_failed\n", False)
    else:
        assert out == "s3fs_cache_ready\n"
        assert "docker plugin inspect --format {{.Id}} s3fs-test\n" in calls
        assert calls.endswith(" sh of-info of-plugin 99\n")
