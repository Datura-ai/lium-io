"""DAH-5244: the host disk reading the validator takes before it starts a container. On the stand a writer whose
dirty pages sat on the Docker root made `docker run` wait 50-370 s while the same device under a direct-I/O
writer gave 1 s: `sync -f` on the Docker root is the signal, the disk counters around it are telemetry."""

from __future__ import annotations

import subprocess

import pytest
from services.task import host_disk as module
from services.task.host_disk import (
    CAP_MARKER,
    DISK_PRESSURE_SYNCFS_SECONDS,
    DiskPressureReading,
    bdi_cap_bytes_for,
    disk_pressure_command,
    parse_disk_pressure,
)

GIB = 1024**3
CAP_TARGET = 8 * GIB


def output(
    *,
    start: float = 100.0,
    end: float = 100.3,
    rc: str = "0",
    devices: tuple[str, ...] = ("nvme0n1p2", "nvme0n1"),
    ticks: int = 100,
    ms: int = 500,
    ios: int = 50,
    sectors: int = 20_000,
    dirty_kb: int = 1_048_576,
    psi: str = "3.50",
) -> str:
    device_lines = "".join(f"lium_tp_device name={d}\n" for d in devices)
    first = "lium_dp t=100.0 dirty=524288:1024 psi=1.00 io=nvme0n1:1000:100:200:10,sda:5:0:0:0,\n"
    second = (
        f"lium_dp t=102.0 dirty={dirty_kb}:2048 psi={psi} "
        f"io=nvme0n1:{1000 + sectors}:{100 + ticks}:{200 + ms}:{10 + ios},sda:5:0:0:0,\n"
    )
    return device_lines + first + second + f"lium_dp_sync start={start} end={end} rc={rc}\n"


def test_command_times_a_detached_syncfs_on_the_docker_root_between_two_snapshots():
    cmd = disk_pressure_command()
    assert "timeout 5 /usr/bin/docker info" in cmd
    assert 'sync -f "$sr"' in cmd and "</dev/null >/dev/null 2>&1 &" in cmd
    assert cmd.index("DockerRootDir") < cmd.index("lium_tp_device") < cmd.index("sync -f")
    assert cmd.count("dps;") == 2 and "/proc/diskstats" in cmd and "$h/proc/meminfo" in cmd
    assert cmd.index("lium_dp_sync") < cmd.index("dp=0")


def test_a_quick_sync_is_no_pressure_and_the_disk_fields_are_read():
    reading = parse_disk_pressure(output())
    assert reading == DiskPressureReading(
        syncfs_seconds=0.3,
        syncfs_timed_out=False,
        device="nvme0n1",
        mb_per_s=5.1,
        util_percent=5.0,
        await_ms=10.0,
        dirty_mb=1024,
        writeback_mb=2,
        psi_io_full_avg10=3.5,
        pressure=False,
        reason=None,
        error=None,
    )


@pytest.mark.parametrize(
    "end, rc, seconds, timed_out",
    [(105.0, "0", 5.0, False), (120.0, "", 20.0, True)],
    ids=["slow", "timed_out"],
)
def test_a_slow_or_unfinished_sync_is_pressure(end, rc, seconds, timed_out):
    reading = parse_disk_pressure(output(end=end, rc=rc))
    assert reading.pressure and reading.reason == "syncfs"
    assert reading.syncfs_seconds == seconds and reading.syncfs_timed_out is timed_out
    assert seconds >= DISK_PRESSURE_SYNCFS_SECONDS or timed_out


def test_a_saturated_disk_without_a_sync_backlog_is_telemetry_only():
    # the direct-I/O stage of the stand: device pinned, host Dirty high, sync fast
    reading = parse_disk_pressure(output(ticks=2000, ms=20_000, ios=100, sectors=400_000, dirty_kb=1_500_000))
    assert reading.util_percent == 100.0 and reading.await_ms == 200.0 and reading.mb_per_s == 102.4
    assert reading.pressure is False


def test_await_needs_enough_completed_ios():
    assert parse_disk_pressure(output(ios=5, ms=1000)).await_ms is None
    assert parse_disk_pressure(output(ios=20, ms=1000)).await_ms == 50.0


def test_the_busiest_docker_root_device_is_reported_whatever_its_name():
    # an nbd or dm device under the root counts like a disk; a device that is not under the root does not
    out = output(devices=("dm-0", "nbd0")).replace("io=nvme0n1:", "io=nbd0:")
    assert parse_disk_pressure(out).device == "nbd0"
    out = output(devices=("sdb",))
    assert parse_disk_pressure(out).device is None


@pytest.mark.parametrize(
    "transform, error",
    [
        (lambda o: o.replace("rc=", "rc=127"), "syncfs_unavailable"),
        (lambda o: o.replace("rc=", "rc=1"), "syncfs_failed"),
        (lambda o: "\n".join(ln for ln in o.splitlines() if not ln.startswith("lium_dp_sync")), "no_output"),
        (lambda o: "", "no_output"),
    ],
    ids=["no_sync_binary", "sync_failed", "no_sync_line", "empty"],
)
def test_a_reading_that_could_not_be_taken_is_never_pressure(transform, error):
    reading = parse_disk_pressure(transform(output(end=120.0, rc="")))
    assert reading.error == error and reading.pressure is False


def test_an_unresolved_docker_root_device_still_times_the_sync():
    # btrfs/zfs roots give a 0:NN device with no sysfs entry; the sync needs the path, not the device
    out = output(end=120.0, rc="").replace("lium_tp_device name=nvme0n1p2\n", "").replace("lium_tp_device name=nvme0n1\n", "")
    reading = parse_disk_pressure(out)
    assert reading.pressure is True and reading.error is None and reading.device is None and reading.dirty_mb == 1024


def test_a_counter_reset_between_snapshots_is_skipped():
    out = output().replace("io=nvme0n1:21000:200:700:60", "io=nvme0n1:10:200:700:60")
    reading = parse_disk_pressure(out)
    assert reading.device is None and reading.dirty_mb == 1024


# The probe itself under sh, with the host files and the sync replaced: the sync's duration is what comes out,
# a sync that outlives the poll cap is reported without a return code, and the shell's own `dp` agrees.
@pytest.mark.parametrize("sync_takes, expect_dp", [("0.2", "0"), ("60", "1")], ids=["fast", "stuck"])
def test_probe_shell_reports_the_sync_duration_and_sets_dp(tmp_path, sync_takes, expect_dp, monkeypatch):
    monkeypatch.setattr(module, "SYNCFS_POLL_SECONDS", 1)
    (tmp_path / "uptime").write_text("100.00 400.00\n")
    (tmp_path / "uptime_later").write_text("100.30 400.00\n")
    (tmp_path / "meminfo").write_text("Dirty:            4096 kB\nWriteback:        512 kB\n")
    (tmp_path / "pressure").mkdir()
    (tmp_path / "pressure" / "io").write_text("some avg10=1.00 avg60=0.00 avg300=0.00 total=1\nfull avg10=0.50 avg60=0.00 avg300=0.00 total=1\n")
    (tmp_path / "diskstats").write_text(" 259 0 nvme0n1 10 0 1000 200 10 0 1000 300 0 100 500 0 0 0 0 0 0\n")
    probe = module._PRESSURE_PROBE.replace(
        f"while [ $i -lt {module.SYNCFS_POLL_SECONDS * 4} ]", "while [ $i -lt 4 ]"
    )
    script = (
        'r=/var/lib/docker; dv="nvme0n1p2 nvme0n1"; '
        + probe.replace("h=/proc/1/root; [ $h/ -ef / ] && h=; ", f"h={tmp_path}; ")
        .replace('sync -f "$sr"', f"sleep {sync_takes}")
        .replace("echo \"$rc $(cut -d' ' -f1 /proc/uptime)\"", f"echo \"$rc $(cut -d' ' -f1 {tmp_path}/uptime_later)\"")
        .replace("/proc/uptime", f"{tmp_path}/uptime")
        .replace("/proc/diskstats", f"{tmp_path}/diskstats")
        .replace("$h/proc/meminfo", f"{tmp_path}/meminfo")
        .replace("$h/proc/pressure/io", f"{tmp_path}/pressure/io")
        + 'echo "dp=$dp"'
    )
    out = subprocess.run(["sh", "-c", script], capture_output=True, text=True, timeout=30).stdout
    reading = parse_disk_pressure("lium_tp_device name=nvme0n1\n" + out)
    assert out.strip().endswith(f"dp={expect_dp}"), out
    assert reading.syncfs_timed_out is (expect_dp == "1")
    if expect_dp == "0":
        assert reading.syncfs_seconds == 0.3  # the sync's own end, not the 2 s snapshot window
    assert reading.device == "nvme0n1" and reading.dirty_mb == 4 and reading.psi_io_full_avg10 == 0.5


@pytest.mark.parametrize(
    "backing, expected",
    [("/srv/docker.img", ["loop4", "nvme0n1p1", "nvme0n1"]), (None, ["loop4"])],
    ids=["image-on-disk", "no-backing-file"],
)
def test_a_loop_docker_root_resolves_the_disk_holding_its_image(tmp_path, backing, expected):
    # a loop device has no slaves, so its IO is found through the mount holding its image
    devices = tmp_path / "devices"
    (devices / "nvme0n1" / "nvme0n1p1").mkdir(parents=True)
    (devices / "nvme0n1" / "nvme0n1p1" / "partition").write_text("1\n")
    (devices / "loop4" / "loop").mkdir(parents=True)
    if backing:
        (devices / "loop4" / "loop" / "backing_file").write_text(backing + "\n")
    for parent, name, target in [
        ("class", "loop4", devices / "loop4"),
        ("class", "nvme0n1p1", devices / "nvme0n1" / "nvme0n1p1"),
        ("class", "nvme0n1", devices / "nvme0n1"),
        ("dev", "7:4", devices / "loop4"),
        ("dev", "259:1", devices / "nvme0n1" / "nvme0n1p1"),
    ]:
        (tmp_path / parent).mkdir(exist_ok=True)
        (tmp_path / parent / name).symlink_to(target)
    (tmp_path / "mountinfo").write_text(
        "29 1 259:1 / / rw - ext4 /dev/nvme0n1p1 rw\n30 29 7:4 / /var/lib/docker rw - ext4 /dev/loop4 rw\n"
    )
    script = (
        module.DOCKER_ROOT_DEVICES.replace("timeout 5 /usr/bin/docker info -f '{{.DockerRootDir}}'", "false")
        .replace("/proc/1/mountinfo", f"{tmp_path}/mountinfo")
        .replace("/sys/class/block", f"{tmp_path}/class")
        .replace("/sys/dev/block", f"{tmp_path}/dev")
    )
    out = subprocess.run(["sh", "-c", script], capture_output=True, text=True, timeout=30).stdout
    names = [line.split("name=", 1)[1] for line in out.splitlines() if line.startswith(module.DEVICE_MARKER)]
    assert names == expected, out


def test_the_dirty_cap_runs_only_when_a_cap_is_configured():
    plain = disk_pressure_command()
    capped = disk_pressure_command(bdi_cap_bytes=CAP_TARGET)

    assert "max_bytes" not in plain and "strict_limit" not in plain
    assert f"target={CAP_TARGET}" in capped
    assert capped.index("lium_dp_sync") < capped.index(CAP_MARKER)


def test_the_cap_line_is_read_into_the_reading():
    reading = parse_disk_pressure(
        output() + f"{CAP_MARKER} target={CAP_TARGET} cap={CAP_TARGET // 2} changed=1 ours=1 error=\n"
    )

    assert reading.bdi_cap_target_bytes == CAP_TARGET
    assert reading.bdi_cap_bytes == CAP_TARGET // 2
    assert reading.bdi_cap_changed is True and reading.bdi_cap_ours is True
    assert reading.bdi_cap_error is None


def test_a_reading_without_the_cap_line_has_no_cap_fields():
    reading = parse_disk_pressure(output())

    assert reading.bdi_cap_target_bytes is None and reading.bdi_cap_bytes is None
    assert reading.bdi_cap_changed is None and reading.bdi_cap_ours is None and reading.bdi_cap_error is None


@pytest.mark.parametrize(
    "mode, hotkeys, hotkey, expected",
    [
        ("off", "", "5A", None),
        ("allowlist", "5B, 5A", "5A", CAP_TARGET),
        ("allowlist", "5B", "5A", None),
        ("all", "", "5A", CAP_TARGET),
    ],
)
def test_the_cap_rollout_mode_decides_the_node(mode, hotkeys, hotkey, expected):
    assert bdi_cap_bytes_for(mode, hotkeys, hotkey, 8) == expected


def test_a_live_customer_rental_is_never_capped_mid_rental():
    assert bdi_cap_bytes_for("all", "", "5A", 8, customer_rental=True) is None


def test_a_zero_target_disables_the_cap():
    assert bdi_cap_bytes_for("all", "", "5A", 0) is None


def _run_cap(
    tmp_path,
    *,
    rc: str,
    max_bytes: int | None,
    ratio_fine: int = 1_000_000,
    strict: int = 0,
    dirty_kb: int = 0,
    state: bool = False,
):
    bdi = tmp_path / "sys" / "class" / "bdi" / "8:2"
    bdi.mkdir(parents=True)
    if max_bytes is not None:
        (bdi / "max_bytes").write_text(f"{max_bytes}\n")
    (bdi / "max_ratio_fine").write_text(f"{ratio_fine}\n")
    (bdi / "strict_limit").write_text(f"{strict}\n")
    (tmp_path / "run").mkdir()
    if state:
        (tmp_path / "run" / "lium-bdi-cap.8:2").write_text(f"{max_bytes}\n")
    (tmp_path / "proc").mkdir()
    (tmp_path / "proc" / "meminfo").write_text(
        f"Dirty:             {dirty_kb // 2} kB\nWriteback:         {dirty_kb // 2} kB\n"
    )
    script = (
        f"h={tmp_path}; m=8:2; rc={rc}; "
        + module._BDI_CAP_PREFIX.replace("__TARGET__", str(CAP_TARGET))
        + module._BDI_CAP_BODY
    )
    out = subprocess.run(["sh", "-c", script], capture_output=True, text=True, timeout=30)
    tokens = module._tokens(out.stdout.strip().splitlines()[-1], CAP_MARKER)
    return tokens, bdi


def test_an_idle_node_gets_the_target_cap(tmp_path):
    # the sync completed, so nothing is queued: set the target, not a step below a host-sized default
    tokens, bdi = _run_cap(tmp_path, rc="0", max_bytes=400 * GIB)

    assert tokens["cap"] == str(CAP_TARGET) and tokens["changed"] == "1" and tokens["ours"] == "1"
    assert int((bdi / "max_bytes").read_text()) == CAP_TARGET
    assert (bdi / "strict_limit").read_text().strip() == "1"


def test_a_provider_cap_is_left_alone(tmp_path):
    tokens, bdi = _run_cap(tmp_path, rc="0", max_bytes=10 * GIB, ratio_fine=500_000)

    assert tokens["error"] == "provider_limit" and tokens["changed"] == "0"
    assert int((bdi / "max_bytes").read_text()) == 10 * GIB
    assert (bdi / "strict_limit").read_text().strip() == "0"


def test_a_timed_out_sync_steps_the_cap_down_instead_of_blocking_on_the_backlog(tmp_path):
    # 90 GiB + 10 GiB in Dirty/Writeback: the first cap is 90 GiB, so writers are never stopped behind
    # the 100 GiB already queued; the next reading lowers it again
    tokens, bdi = _run_cap(tmp_path, rc="", max_bytes=200 * GIB, dirty_kb=100 * 1024**2)

    assert tokens["cap"] == str(90 * GIB) and tokens["changed"] == "1"
    assert int((bdi / "max_bytes").read_text()) == 90 * GIB


def test_a_lower_cap_is_never_raised(tmp_path):
    tokens, bdi = _run_cap(tmp_path, rc="0", max_bytes=2 * GIB, state=True)

    assert tokens["cap"] == str(2 * GIB) and tokens["changed"] == "1"
    assert int((bdi / "max_bytes").read_text()) == 2 * GIB
    assert (bdi / "strict_limit").read_text().strip() == "1"


def test_an_unreachable_bdi_fails_open(tmp_path):
    (tmp_path / "run").mkdir()
    script = (
        f"h={tmp_path}; m=8:2; rc=0; "
        + module._BDI_CAP_PREFIX.replace("__TARGET__", str(CAP_TARGET))
        + module._BDI_CAP_BODY
    )
    out = subprocess.run(["sh", "-c", script], capture_output=True, text=True, timeout=30)

    assert f"error=unavailable" in out.stdout


def test_a_kernel_default_below_the_target_is_enforced_and_marked_ours(tmp_path):
    # a small-RAM host's default max_bytes can be below the target; strict_limit still has to enforce it
    tokens, bdi = _run_cap(tmp_path, rc="0", max_bytes=5 * GIB)

    assert tokens["cap"] == str(5 * GIB) and tokens["changed"] == "1" and tokens["ours"] == "1"
    assert (tmp_path / "run" / "lium-bdi-cap.8:2").read_text().strip() == str(5 * GIB)
    assert (bdi / "strict_limit").read_text().strip() == "1"


def test_a_zero_limit_is_replaced_with_the_target_instead_of_blocking_writes(tmp_path):
    tokens, bdi = _run_cap(tmp_path, rc="0", max_bytes=0)

    assert tokens["cap"] == str(CAP_TARGET) and tokens["changed"] == "1"
    assert int((bdi / "max_bytes").read_text()) == CAP_TARGET
