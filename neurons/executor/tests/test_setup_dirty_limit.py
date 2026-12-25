"""setup_dirty_limit.sh (DAH-7683): limit the host's dirty page cache by the write speed of the Docker-root disk.

The script runs against a fixture /proc and /sys tree under DIRTY_LIMIT_SYS_ROOT. The facts that a fixture
cannot fake (kernel, filesystem, device, disk speed, machine id, volume mounts) come from environment overrides."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "setup_dirty_limit.sh"
MB = 1_000_000
GB = 1000 * MB
HOST_ID_IN_GROUP_0 = "00000000000000000000000000000002"
HOST_ID_IN_GROUP_7 = "00000000000000000000000000000004"
DISK = "259:0"
NO_DISK_LIMIT_RATIO = 1_000_000  # max_ratio_fine of a disk with no limit: 100 % in parts per million
PARTITION = "259:1"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    vm = tmp_path / "proc" / "sys" / "vm"
    vm.mkdir(parents=True)
    for name, value in (
        ("dirty_bytes", 0),
        ("dirty_background_bytes", 0),
        ("dirty_ratio", 20),
        ("dirty_background_ratio", 10),
    ):
        (vm / name).write_text(f"{value}\n")
    set_ram_gb(tmp_path, 2048)
    (tmp_path / "proc" / "1" / "root" / "run").mkdir(parents=True)

    disk = tmp_path / "sys" / "block" / "nvme0n1"
    (disk / "nvme0n1p1").mkdir(parents=True)
    (disk / "dev").write_text(f"{DISK}\n")
    (disk / "nvme0n1p1" / "dev").write_text(f"{PARTITION}\n")
    (disk / "nvme0n1p1" / "partition").write_text("1\n")
    dev_block = tmp_path / "sys" / "dev" / "block"
    dev_block.mkdir(parents=True)
    (dev_block / DISK).symlink_to(disk)
    (dev_block / PARTITION).symlink_to(disk / "nvme0n1p1")
    bdi = tmp_path / "sys" / "class" / "bdi" / DISK
    bdi.mkdir(parents=True)
    (bdi / "strict_limit").write_text("0\n")
    (bdi / "max_bytes").write_text(f"{300 * GB}\n")
    (bdi / "max_ratio_fine").write_text(f"{NO_DISK_LIMIT_RATIO}\n")
    return tmp_path


def set_ram_gb(root: Path, gb: int) -> None:
    (root / "proc" / "meminfo").write_text(f"MemTotal:       {gb * GB // 1024} kB\nMemFree: 1 kB\n")


def read(root: Path, path: str) -> int:
    return int((root / path).read_text())


def node_limit(root: Path) -> tuple[int, int]:
    return read(root, "proc/sys/vm/dirty_bytes"), read(root, "proc/sys/vm/dirty_background_bytes")


def disk_limit(root: Path) -> tuple[int, int]:
    return read(root, f"sys/class/bdi/{DISK}/strict_limit"), read(
        root, f"sys/class/bdi/{DISK}/max_bytes"
    )


# the one place the node limit is set: XFS with a kernel older than 6.16, from the second release step
OLD_XFS = {"fs": "xfs", "kernel": "6.8.0-155-generic", "release_step": 2}


def run(
    root: Path,
    *,
    fs: str = "ext2/ext3",
    kernel: str = "7.0.0-1021-aws",
    mb_per_s: int = 1000,
    dev: str = PARTITION,
    host_id: str = HOST_ID_IN_GROUP_0,
    volume_mounts: str | None = "",
    docker_root: str = "/var/lib/docker",
    path: str | None = None,
    release_step: int = 1,
    allowed_group: int = 7,
    system_dev: str = "8:1",
) -> subprocess.CompletedProcess[str]:
    env = {
            **os.environ,
            "DIRTY_LIMIT_SYS_ROOT": str(root),
            "DIRTY_LIMIT_DOCKER_ROOT": docker_root,
            "DIRTY_LIMIT_FS": fs,
            "DIRTY_LIMIT_KERNEL": kernel,
            "DIRTY_LIMIT_MB_S": str(mb_per_s),
            "DIRTY_LIMIT_DEV": dev,
            "DIRTY_LIMIT_SYSTEM_DEV": system_dev,
            "DIRTY_LIMIT_HOST_ID": host_id,
            "DIRTY_LIMIT_RELEASE_STEP": str(release_step),
            "DIRTY_LIMIT_ALLOWED_GROUP": str(allowed_group),
    }
    if volume_mounts is not None:
        env["DIRTY_LIMIT_VOLUME_MOUNTS"] = volume_mounts
    if path is not None:
        env["PATH"] = f"{path}:{env['PATH']}"
    return subprocess.run(
        ["bash", str(SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_ext4_gets_the_disk_limit_only(root: Path) -> None:
    # a node limit would also slow pod volume writes 3x, and Docker does not wait for those
    completed = run(root, mb_per_s=1000)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert node_limit(root) == (0, 0)
    assert disk_limit(root) == (1, 2 * GB)
    assert "[dirty-limit] set" in completed.stdout


def test_xfs_on_kernel_6_16_or_newer_gets_the_disk_limit_only(root: Path) -> None:
    run(root, fs="xfs", kernel="7.0.0-1021-aws")

    assert node_limit(root) == (0, 0)
    assert disk_limit(root) == (1, 2 * GB)


@pytest.mark.parametrize("fs", ["ext2/ext3", "xfs"])
def test_a_kernel_older_than_6_16_is_not_touched_in_the_first_step(root: Path, fs: str) -> None:
    completed = run(root, fs=fs, kernel="6.8.0-155-generic")

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert node_limit(root) == (0, 0)
    assert disk_limit(root) == (0, 300 * GB)
    assert "older than 6.16" in completed.stdout


@pytest.mark.parametrize("fs", ["btrfs", "zfs"])
def test_another_filesystem_keeps_the_host_setting(root: Path, fs: str) -> None:
    # on btrfs the node limit did not shorten the Docker wait (AWS 18 Dec 2026: 113 s with and without it)
    completed = run(root, fs=fs)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert node_limit(root) == (0, 0)
    assert disk_limit(root) == (0, 300 * GB)
    assert f"file system {fs}: no limit here" in completed.stdout


def test_the_second_step_gives_an_older_kernel_the_disk_limit_on_ext4_and_the_node_limit_on_xfs(root: Path) -> None:
    run(root, kernel="6.8.0-155-generic", release_step=2)
    assert disk_limit(root) == (1, 2 * GB)
    assert node_limit(root) == (0, 0)

    run(root, **OLD_XFS)
    assert node_limit(root) == (10 * GB, 5 * GB)


@pytest.mark.parametrize(
    ("ram_gb", "mb_per_s", "node", "disk"),
    [
        (2048, 50, 1 * GB, 256 * MB),  # slow disk: the floors
        (2048, 5000, 32 * GB, 2 * GB),  # fast disk, much RAM: the ceilings
        (64, 5000, 6400 * MB, 2 * GB),  # node limit at most 10 % of RAM
        (
            8,
            5000,
            1 * GB,
            500 * MB,
        ),  # small RAM: the 1 GB floor wins, disk limit at most half of it
        (2048, 0, 1 * GB, 256 * MB),  # speed not measured
    ],
)
def test_limits_are_kept_between_their_floors_and_ceilings(
    root: Path, ram_gb: int, mb_per_s: int, node: int, disk: int
) -> None:
    set_ram_gb(root, ram_gb)

    run(root, mb_per_s=mb_per_s)
    assert disk_limit(root)[1] == disk

    run(root, mb_per_s=mb_per_s, **OLD_XFS)
    assert node_limit(root)[0] == node


def test_a_lower_limit_that_the_provider_set_is_kept(root: Path) -> None:
    (root / "proc/sys/vm/dirty_bytes").write_text(f"{4 * GB}\n")
    (root / "proc/sys/vm/dirty_background_bytes").write_text(f"{1 * GB}\n")
    (root / f"sys/class/bdi/{DISK}/strict_limit").write_text("1\n")
    (root / f"sys/class/bdi/{DISK}/max_bytes").write_text(f"{512 * MB}\n")

    run(root, mb_per_s=1000)
    assert disk_limit(root) == (1, 512 * MB)

    run(root, mb_per_s=1000, **OLD_XFS)
    assert node_limit(root) == (4 * GB, 1 * GB)


def test_a_higher_limit_that_the_provider_set_is_lowered(root: Path) -> None:
    (root / "proc/sys/vm/dirty_bytes").write_text(f"{100 * GB}\n")

    run(root, mb_per_s=1000, **OLD_XFS)

    assert node_limit(root) == (10 * GB, 5 * GB)


def test_a_low_ratio_that_the_provider_set_is_kept(root: Path) -> None:
    set_ram_gb(root, 64)
    (root / "proc/sys/vm/dirty_ratio").write_text(
        "2\n"
    )  # 2 % of 64 GB is less than the 6.4 GB target

    run(root, mb_per_s=1000, **OLD_XFS)

    assert node_limit(root) == (0, 0)


def test_our_own_limit_from_an_earlier_start_is_replaced(root: Path) -> None:
    run(root, mb_per_s=100)
    run(root, mb_per_s=100, **OLD_XFS)
    assert disk_limit(root) == (1, 256 * MB)
    assert node_limit(root)[0] == 1 * GB

    run(root, mb_per_s=1000)
    run(root, mb_per_s=1000, **OLD_XFS)

    assert node_limit(root) == (10 * GB, 5 * GB)
    assert disk_limit(root) == (1, 2 * GB)


def test_a_device_without_a_bdi_keeps_the_host_setting(root: Path) -> None:
    completed = run(root, dev="0:42")  # btrfs, zfs, overlay: an anonymous device

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert node_limit(root) == (0, 0)
    assert disk_limit(root) == (0, 300 * GB)
    assert "no writeback setting" in completed.stdout


def test_a_host_in_a_later_group_is_not_touched(root: Path) -> None:
    completed = run(root, host_id=HOST_ID_IN_GROUP_7, allowed_group=6)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert node_limit(root) == (0, 0)
    assert disk_limit(root) == (0, 300 * GB)
    assert "host group 7 is not in the release yet" in completed.stdout


def test_an_unreadable_proc_fails_open_with_a_warning(tmp_path: Path) -> None:
    completed = run(tmp_path)

    assert completed.returncode == 1
    assert "[dirty-limit] cannot read" in completed.stdout


def test_a_kept_provider_limit_stays_kept_on_the_next_start(root: Path) -> None:
    set_ram_gb(root, 64)
    (root / "proc/sys/vm/dirty_ratio").write_text("2\n")

    run(root, mb_per_s=1000, **OLD_XFS)
    run(root, mb_per_s=1000, **OLD_XFS)

    assert node_limit(root) == (0, 0)


def test_our_own_disk_limit_is_replaced_after_free_memory_moved_its_bytes(root: Path) -> None:
    # the kernel keeps the limit as a ratio of the memory that can be dirty, so max_bytes read back moves with it
    run(root, mb_per_s=100)
    kernel_keeps_our_disk_limit_as(root, ratio=826)
    (root / f"sys/class/bdi/{DISK}/max_bytes").write_text(f"{128 * MB}\n")

    run(root, mb_per_s=1000)

    assert disk_limit(root) == (1, 2 * GB)


def test_a_later_start_does_not_lift_the_limit_over_the_one_the_provider_had(root: Path) -> None:
    (root / f"sys/class/bdi/{DISK}/strict_limit").write_text("1\n")
    (root / f"sys/class/bdi/{DISK}/max_bytes").write_text(f"{512 * MB}\n")
    (root / f"sys/class/bdi/{DISK}/max_ratio_fine").write_text("1700\n")
    run(root, mb_per_s=100)
    assert disk_limit(root) == (1, 256 * MB)
    kernel_keeps_our_disk_limit_as(root, ratio=850)

    run(root, mb_per_s=1000)

    assert disk_limit(root) == (1, 512 * MB)


def test_a_rental_with_a_folder_volume_keeps_the_host_setting(root: Path) -> None:
    # its saves go to the Docker disk, so the limit would slow its training 16-21 %
    completed = run(root, volume_mounts="local reserve_data\nlocal volume_1f0c\n")

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert node_limit(root) == (0, 0)
    assert disk_limit(root) == (0, 300 * GB)
    assert "folder volume" in completed.stdout


def test_a_rental_with_a_sized_volume_gets_the_limit(root: Path) -> None:
    completed = run(root, volume_mounts="local reserve_data\nlium/vloopback-v3:latest volume_1f0c\n")

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert disk_limit(root) == (1, 2 * GB)


def test_a_slow_disk_that_also_holds_the_host_system_keeps_the_host_setting(root: Path) -> None:
    run(root, mb_per_s=1000, system_dev=PARTITION)
    assert disk_limit(root) == (1, 2 * GB)
    kernel_keeps_our_disk_limit_as(root, ratio=826)

    completed = run(root, mb_per_s=82, system_dev=PARTITION)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert disk_ratio(root) == (0, NO_DISK_LIMIT_RATIO)
    assert "system disk writes only 82 MB/s" in completed.stdout


@pytest.fixture
def failing_docker(tmp_path: Path) -> str:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text("#!/bin/sh\nexit 1\n")
    docker.chmod(0o755)
    return str(bin_dir)


def test_a_docker_that_cannot_list_containers_keeps_the_host_setting(root: Path, failing_docker: str) -> None:
    # a folder-volume rental can run there, and we cannot see it
    completed = run(root, volume_mounts=None, path=failing_docker)

    assert completed.returncode == 1
    assert disk_limit(root) == (0, 300 * GB)
    assert "cannot list the volume mounts" in completed.stdout


def test_an_unknown_docker_root_keeps_the_host_setting(root: Path, failing_docker: str) -> None:
    # an empty root would measure and limit the host's root disk
    completed = run(root, docker_root="", path=failing_docker)

    assert completed.returncode == 1
    assert disk_limit(root) == (0, 300 * GB)
    assert "cannot read the Docker root" in completed.stdout


def mark(root: Path) -> Path:
    return root / "proc/1/root/run/lium-dirty-limit"


def disk_ratio(root: Path) -> tuple[int, int]:
    return read(root, f"sys/class/bdi/{DISK}/strict_limit"), read(root, f"sys/class/bdi/{DISK}/max_ratio_fine")


def kernel_keeps_our_disk_limit_as(root: Path, ratio: int) -> None:
    """What a real kernel does at our max_bytes write and the fixture files cannot: it stores the limit as a ratio."""
    (root / f"sys/class/bdi/{DISK}/max_ratio_fine").write_text(f"{ratio}\n")
    ours, before = mark(root).read_text().splitlines()
    mark(root).write_text(f"{ours.split()[0]} {ratio}\n{before}\n")


def test_a_host_that_left_the_release_gets_its_disk_setting_back(root: Path) -> None:
    run(root)
    kernel_keeps_our_disk_limit_as(root, ratio=826)

    completed = run(root, host_id=HOST_ID_IN_GROUP_7, allowed_group=6)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert disk_ratio(root) == (0, NO_DISK_LIMIT_RATIO)
    assert "per-disk limit removed" in completed.stdout
    assert not mark(root).exists()


def test_a_step_back_gives_the_node_setting_back(root: Path) -> None:
    (root / "proc/sys/vm/dirty_bytes").write_text(f"{100 * GB}\n")
    (root / "proc/sys/vm/dirty_background_bytes").write_text(f"{50 * GB}\n")
    run(root, **OLD_XFS)
    assert node_limit(root) == (10 * GB, 5 * GB)

    completed = run(root, fs="xfs", kernel="6.8.0-155-generic")  # release step 1 again

    assert node_limit(root) == (100 * GB, 50 * GB)
    assert "node limit removed" in completed.stdout
    assert not mark(root).exists()


def test_the_node_setting_goes_back_in_the_unit_that_each_of_its_two_limits_had(root: Path) -> None:
    # the provider had the default dirty_ratio and its own background limit in bytes
    (root / "proc/sys/vm/dirty_background_bytes").write_text(f"{100 * MB}\n")
    (root / "proc/sys/vm/dirty_background_ratio").write_text("0\n")
    run(root, **OLD_XFS)
    assert node_limit(root) == (10 * GB, 5 * GB)

    run(root, fs="xfs", kernel="6.8.0-155-generic")

    assert read(root, "proc/sys/vm/dirty_ratio") == 20
    assert read(root, "proc/sys/vm/dirty_background_bytes") == 100 * MB
    assert read(root, "proc/sys/vm/dirty_background_ratio") == 0


def test_a_limit_that_the_provider_changed_after_us_is_not_removed(root: Path) -> None:
    run(root)
    kernel_keeps_our_disk_limit_as(root, ratio=826)
    (root / f"sys/class/bdi/{DISK}/max_ratio_fine").write_text("1700\n")

    completed = run(root, host_id=HOST_ID_IN_GROUP_7, allowed_group=6)

    assert disk_ratio(root) == (1, 1700)
    assert "removed" not in completed.stdout


def test_the_values_before_our_first_write_are_kept_over_the_next_starts(root: Path) -> None:
    run(root, mb_per_s=100)
    kernel_keeps_our_disk_limit_as(root, ratio=826)
    run(root, mb_per_s=1000)

    run(root, host_id=HOST_ID_IN_GROUP_7, allowed_group=6)

    assert disk_ratio(root) == (0, NO_DISK_LIMIT_RATIO)


def test_a_folder_volume_rental_that_came_after_the_limit_gets_the_host_setting_back(root: Path) -> None:
    run(root)
    kernel_keeps_our_disk_limit_as(root, ratio=826)

    completed = run(root, volume_mounts="local volume_0a1b\n")

    assert disk_ratio(root) == (0, NO_DISK_LIMIT_RATIO)
    assert "per-disk limit removed" in completed.stdout


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes a read-only file")
def test_a_failed_removal_keeps_the_mark_for_the_next_start(root: Path) -> None:
    run(root)
    kernel_keeps_our_disk_limit_as(root, ratio=826)
    (root / f"sys/class/bdi/{DISK}/max_ratio_fine").chmod(0o444)

    completed = run(root, host_id=HOST_ID_IN_GROUP_7, allowed_group=6)

    assert "cannot remove the per-disk limit" in completed.stdout
    assert mark(root).exists()
