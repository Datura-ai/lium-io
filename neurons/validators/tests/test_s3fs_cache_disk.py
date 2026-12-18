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


_FREE_KB = (s3fs_cache_disk.CACHE_DISK_GB + s3fs_cache_disk.KEEP_FREE_GB) * 1024**2


def _run_host_script(tmp_path, *, wrapper=True, free_kb=_FREE_KB, mounted=False, **failing):
    rootfs = tmp_path / "plugins" / "abcdef0123456789" / "rootfs"
    (rootfs / "usr/local/bin").mkdir(parents=True)
    if wrapper:
        (rootfs / "usr/local/bin/s3fs").write_text("")
        (rootfs / "usr/local/bin/s3fs").chmod(0o755)
    bodies = {
        "mountpoint": f"exit {0 if mounted else 1}",
        "df": f"echo header; echo disk 0 0 {free_kb}",
        "fallocate": ': > "$3"',
        "losetup": "echo /dev/loop7",
        "cryptsetup": "",
        "mkfs_ext4": "",
        "mount": "",
        "umount": "",
    }
    bodies |= {name: f"{bodies[name]}\nexit 1" for name in failing}
    env = _stubs(tmp_path, **bodies)
    out = subprocess.run(
        ["sh", "-c", s3fs_cache_disk._HOST_SCRIPT, "sh", str(tmp_path), "abcdef0123456789"],
        env=env, capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    calls = (tmp_path / "calls").read_text().splitlines()
    assert not (rootfs / "var/cache/s3fs.img").exists()
    return out[-1], calls


def test_the_disk_frees_itself_once_unmounted(tmp_path):
    result, calls = _run_host_script(tmp_path)

    assert result == "s3fs_cache_ready"
    # after the mount both devices are only released, so they close with it
    assert calls[-2:] == ["cryptsetup close --deferred lium-s3fs-abcdef012345", "losetup -d /dev/loop7"]


@pytest.mark.parametrize("step", ["fallocate", "losetup", "cryptsetup", "mkfs_ext4", "mount"])
def test_a_failed_step_leaves_nothing_behind(tmp_path, step):
    result, calls = _run_host_script(tmp_path, **{step: True})

    assert result.startswith("s3fs_cache_skipped ")
    if step not in ("fallocate", "losetup"):
        assert calls[-1] == "losetup -d /dev/loop7"


@pytest.mark.parametrize(
    ("case", "result"),
    [
        ({"mounted": True}, "s3fs_cache_ready"),
        ({"wrapper": False}, "s3fs_cache_skipped plugin_without_cache_support"),
        ({"free_kb": _FREE_KB - 1}, "s3fs_cache_skipped no_space"),
    ],
)
def test_no_disk_is_allocated(tmp_path, case, result):
    outcome, calls = _run_host_script(tmp_path, **case)

    assert outcome == result
    assert not any(call.startswith("fallocate") for call in calls)
