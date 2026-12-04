"""The host's Docker-root disk as the validator's containers are about to meet it (DAH-5244).

A `docker run` on an overlay root waits in `ovl_sync_fs -> sync_inodes_sb` for every dirty page on the Docker
filesystem's superblock. On the 2026-10-28 stand a tenant writing through the page cache cost 50-370 s per
`docker run`; the same writer in a direct-I/O loop volume on the same saturated device cost 1 s. Device
utilisation and host Dirty were the same in both, so neither predicts the stall; the time `sync -f` takes on
the Docker root does, because it is that very wait. The diskstats and meminfo fields around it are telemetry.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import NamedTuple

# a healthy Docker root syncs in well under a second; beyond this the port-check containers (60 s) are at risk
DISK_PRESSURE_SYNCFS_SECONDS = 5.0
# how long the shell waits for the sync before reporting it as timed out: a third of the port-check timeout
SYNCFS_POLL_SECONDS = 20
# consecutive cycles a rented or filler node may skip its port check under pressure before it runs regardless
DISK_PRESSURE_MAX_DEFERRALS = 3
# `await` over fewer completed I/Os than this is a few slow requests, not a latency
AWAIT_MIN_COMPLETED_IOS = 20
DEVICE_MARKER = "lium_tp_device"
PRESSURE_MARKER = "lium_dp"
CAP_MARKER = "lium_dp_cap"
SNAPSHOT_SECONDS = 2
_SYNC_UNAVAILABLE_RC = 127

# The devices under the docker root (the probe's writable layer) from init's mountinfo through sysfs: the
# device itself (a partition, dm, md, nbd or loop), its dm/md slaves, a partition's disk and the device holding a
# loop's backing file (sysfs lists no slaves for a loop, so IO the host writes past the image would go unseen),
# four levels deep. `docker info` is bounded: on the hosts this reading is for, dockerd itself may be stuck in
# `sync_inodes_sb`.
DOCKER_ROOT_DEVICES = (
    "r=$(timeout 5 /usr/bin/docker info -f '{{.DockerRootDir}}' 2>/dev/null); r=${r:-/var/lib/docker}; "
    # the device (major:minor) of the mount holding path $1
    'mdev() { awk -v r="$1" \'r==$5 || $5=="/" || index(r, $5 "/")==1 '
    "{ if (length($5) >= n) { n=length($5); m=$3 } } END{print m}' /proc/1/mountinfo 2>/dev/null; }; "
    'm=$(mdev "$r"); ds=; dv=; [ -n "$m" ] && ds=$(readlink -f /sys/dev/block/$m 2>/dev/null) && ds=${ds##*/}; '
    "for i in 1 2 3 4; do n=; for d in $ds; do [ -e /sys/class/block/$d ] || continue; "
    f'echo "{DEVICE_MARKER} name=$d"; dv="$dv $d"; '
    '[ -e /sys/class/block/$d/partition ] && p=$(readlink -f /sys/class/block/$d) && p=${p%/*} && n="$n ${p##*/}"; '
    'b=$(cat /sys/class/block/$d/loop/backing_file 2>/dev/null) && b=$(mdev "$b") && [ -n "$b" ] '
    '&& b=$(readlink -f /sys/dev/block/$b 2>/dev/null) && n="$n ${b##*/}"; '
    'n="$n $(ls /sys/class/block/$d/slaves 2>/dev/null)"; done; ds=$n; done; '
)

# `sync -f` on the Docker root through the host's root (`/proc/1/root`: the executor shares the host PID
# namespace), detached with its descriptors closed so this command returns at the poll cap while a sync in D
# state finishes on its own; it only writes back pages the kernel was going to write back. Meanwhile two
# snapshots SNAPSHOT_SECONDS apart of /proc/diskstats (sectors, io_ticks, ms spent, I/Os completed) for the
# Docker-root devices, with the host's Dirty/Writeback and I/O pressure stall. `dp` is left set for the caller.
_PRESSURE_PROBE = (
    'h=/proc/1/root; [ $h/ -ef / ] && h=; sr="$h$r"; [ -d "$sr" ] || sr=$r; '
    "sf=/tmp/lium_syncfs.$$; rm -f $sf $sf.t; find /tmp -maxdepth 1 -name 'lium_syncfs.*' -mmin +60 -delete 2>/dev/null; "
    "ts=$(cut -d' ' -f1 /proc/uptime); "
    # the sync's own end time next to its rc, written whole: a half-written file would read as a timeout
    '( sync -f "$sr" 2>/dev/null; rc=$?; echo "$rc $(cut -d\' \' -f1 /proc/uptime)" > $sf.t && mv $sf.t $sf ) '
    "</dev/null >/dev/null 2>&1 & "
    f'dps() {{ echo "{PRESSURE_MARKER} t=$(cut -d\' \' -f1 /proc/uptime) '
    "dirty=$(awk '/^Dirty:/{d=$2} /^Writeback:/{w=$2} END{print d\":\"w}' $h/proc/meminfo 2>/dev/null) "
    "psi=$(awk '/^full/{sub(\"avg10=\",\"\",$2); print $2}' $h/proc/pressure/io 2>/dev/null) "
    'io=$(awk -v ds=" $(echo $dv) " \'index(ds, " "$3" "){printf "%s:%.0f:%.0f:%.0f:%.0f,", '
    "$3, $6+$10, $13, $7+$11, $4+$8}' /proc/diskstats)\"; }; "
    f"dps; sleep {SNAPSHOT_SECONDS}; dps; i=0; "
    f"while [ $i -lt {SYNCFS_POLL_SECONDS * 4} ] && [ ! -e $sf ]; do sleep 0.25; i=$((i+1)); done; "
    "src=$(cat $sf 2>/dev/null); rm -f $sf; rc=${src%% *}; te=${src#* }; "
    "[ -n \"$src\" ] || te=$(cut -d' ' -f1 /proc/uptime); "
    f'echo "{PRESSURE_MARKER}_sync start=$ts end=$te rc=$rc"; '
    'dp=0; if [ -z "$rc" ]; then dp=1; elif [ "$rc" = 0 ] && '
    f'awk -v s=$ts -v e=$te "BEGIN{{exit !(e-s >= {DISK_PRESSURE_SYNCFS_SECONDS})}}"; then dp=1; fi; '
)


# A per-disk dirty-page cap for the Docker root (DAH-7683). The provider's global dirty thresholds are
# sized by RAM, so a 2 TB host may hold hundreds of GB of dirty pages; `sync -f` on the Docker root then
# makes every container start wait for that queue. `max_bytes` + `strict_limit` on the Docker root's
# backing device bounds only that filesystem's queue, not the host's other disks or the direct-I/O tenant
# volumes. The kernel shares a BDI's max_ratio across its cgroup writeback wbs by write bandwidth, so
# this is one queue for the device, not one per container. The probe has just timed `sync -f`, so a
# successful sync leaves the queue empty and the target
# can be applied at once; after a timeout the cap steps down from the current queue so writers are not
# stopped behind a backlog they did not create. A provider's own lower ratio is left alone, and a cap is
# never raised. Every write is fail-open and reported on the CAP_MARKER line.
_BDI_CAP_PREFIX = (
    'b="$h/sys/class/bdi/$m"; st="$h/run/lium-bdi-cap.$m"; [ -w "$h/run" ] || st="$h/tmp/lium-bdi-cap.$m"; '
    "target=__TARGET__; cap=; changed=0; ours=0; err=; "
)
_BDI_CAP_BODY = (
    'if [ -n "$m" ] && [ -d "$b" ] && [ -w "$b/max_bytes" ] && [ -w "$b/strict_limit" ]; then '
    'fine=$(cat "$b/max_ratio_fine" 2>/dev/null); '
    '[ -n "$fine" ] || fine=$(($(cat "$b/max_ratio" 2>/dev/null || echo 100) * 10000)); '
    '[ -f "$st" ] && ours=1; cur=$(cat "$b/max_bytes" 2>/dev/null); strict=$(cat "$b/strict_limit" 2>/dev/null); '
    'if [ "$ours" = 0 ] && [ -n "$fine" ] && [ "$fine" != 1000000 ]; then err=provider_limit; '
    "else want=$target; "
    'if [ "$rc" != 0 ]; then '
    "pending=$(awk '/^(Dirty|Writeback):/{s+=$2} END{printf \"%.0f\", s*1024}' \"$h/proc/meminfo\" 2>/dev/null); "
    '[ -n "$pending" ] && [ "$pending" -gt 0 ] && want=$((pending - pending/10)); '
    "fi; "
    '[ "$want" -ge "$target" ] || want=$target; '
    '[ -n "$cur" ] && [ "$cur" -gt 0 ] && [ "$cur" -lt "$want" ] && want=$cur; '
    'if [ -n "$cur" ] && [ "$cur" -eq "$want" ]; then '
    'cap=$cur; [ "$ours" = 1 ] || { echo "$cur" > "$st" 2>/dev/null && ours=1; }; '
    'if [ "$strict" != 1 ]; then '
    'if echo 1 > "$b/strict_limit" 2>/dev/null; then changed=1; else err=strict_failed; fi; fi; '
    'elif [ -n "$cur" ] && [ "$cur" -gt "$want" ]; then '
    'if echo "$want" > "$b/max_bytes" 2>/dev/null; then '
    'echo "$want" > "$st" 2>/dev/null || true; ours=1; '
    'if echo 1 > "$b/strict_limit" 2>/dev/null; then changed=1; else err=strict_failed; fi; '
    'cap=$(cat "$b/max_bytes" 2>/dev/null); else err=write_failed; cap=$cur; fi; '
    "else "
    'if echo "$want" > "$b/max_bytes" 2>/dev/null; then '
    'echo "$want" > "$st" 2>/dev/null || true; ours=1; '
    'if echo 1 > "$b/strict_limit" 2>/dev/null; then changed=1; else err=strict_failed; fi; '
    'cap=$(cat "$b/max_bytes" 2>/dev/null); else err=write_failed; fi; '
    "fi; fi; "
    "else err=unavailable; fi; "
    f'echo "{CAP_MARKER} target=$target cap=$cap changed=$changed ours=$ours error=$err"; '
)


def bdi_cap_bytes_for(
    mode: str, hotkeys: str, hotkey: str, gb: int, *, customer_rental: bool = False
) -> int | None:
    """The Docker-root dirty cap for this node, or None when the rollout mode or a live customer rental
    leaves it alone: lowering the cap below a renter's backlog would stop their writers until it drains."""
    if mode == "off" or gb <= 0 or customer_rental:
        return None
    if mode == "allowlist":
        allowed = {entry.strip() for entry in hotkeys.split(",") if entry.strip()}
        if hotkey not in allowed:
            return None
    return gb * 1024**3


def disk_pressure_command(bdi_cap_bytes: int | None = None) -> str:
    command = DOCKER_ROOT_DEVICES + _PRESSURE_PROBE
    if bdi_cap_bytes:
        command += _BDI_CAP_PREFIX.replace("__TARGET__", str(bdi_cap_bytes)) + _BDI_CAP_BODY
    return command


def disk_pressure_probe() -> str:
    """The probe alone, for a command that has already resolved the devices (`$r`, `$dv`)."""
    return _PRESSURE_PROBE


@dataclass(frozen=True)
class DiskPressureReading:
    syncfs_seconds: float | None = None
    syncfs_timed_out: bool | None = None
    # the Docker-root device with the most io_ticks in the window, and its numbers
    device: str | None = None
    mb_per_s: float | None = None
    util_percent: float | None = None
    await_ms: float | None = None
    dirty_mb: int | None = None
    writeback_mb: int | None = None
    psi_io_full_avg10: float | None = None
    pressure: bool = False
    # "syncfs" when pressure, else None
    reason: str | None = None
    # None = read; else why the sync part could not be: no_output, syncfs_unavailable, syncfs_failed, read_failed
    error: str | None = None
    # the Docker-root dirty-page cap this probe found or set (DAH-7683); all None when the cap is off
    bdi_cap_target_bytes: int | None = None
    bdi_cap_bytes: int | None = None
    bdi_cap_changed: bool | None = None
    bdi_cap_ours: bool | None = None
    bdi_cap_error: str | None = None

    def as_spec(self) -> dict[str, str | float | int | bool | None]:
        return asdict(self)


@dataclass(frozen=True)
class _DiskSnapshot:
    uptime_seconds_text: str
    dirty_and_writeback_kb: str
    psi_io_full_avg10: str
    device_counters: str

    @classmethod
    def from_tokens(cls, tokens: dict[str, str]) -> _DiskSnapshot:
        return cls(
            uptime_seconds_text=tokens.get("t", ""),
            dirty_and_writeback_kb=tokens.get("dirty", ""),
            psi_io_full_avg10=tokens.get("psi", ""),
            device_counters=tokens.get("io", ""),
        )


def _tokens(line: str, marker: str) -> dict[str, str]:
    return dict(token.partition("=")[::2] for token in line[len(marker) :].split())


def _int_or_none(text: str) -> int | None:
    return int(text) if text.isdigit() else None


def _cap_fields(tokens: dict[str, str]) -> dict[str, int | bool | str | None]:
    raw_error = tokens.get("error", "")
    return {
        "bdi_cap_target_bytes": _int_or_none(tokens.get("target", "")),
        "bdi_cap_bytes": _int_or_none(tokens.get("cap", "")),
        "bdi_cap_changed": tokens.get("changed") == "1",
        "bdi_cap_ours": tokens.get("ours") == "1",
        "bdi_cap_error": raw_error or None,
    }


def parse_disk_pressure(stdout: str) -> DiskPressureReading:
    """The reading from the probe's output; the disk fields are filled even when the sync part failed."""
    devices: list[str] = []
    snapshots: list[_DiskSnapshot] = []
    sync: dict[str, str] | None = None
    cap: dict[str, str] | None = None
    for line in (stdout or "").splitlines():
        if line.startswith(f"{DEVICE_MARKER} name="):
            devices.append(line.partition("=")[2].strip())
        elif line.startswith(f"{PRESSURE_MARKER} "):
            snapshots.append(_DiskSnapshot.from_tokens(_tokens(line, PRESSURE_MARKER)))
        elif line.startswith(f"{PRESSURE_MARKER}_sync "):
            sync = _tokens(line, f"{PRESSURE_MARKER}_sync")
        elif line.startswith(f"{CAP_MARKER} "):
            cap = _tokens(line, CAP_MARKER)
    reading = DiskPressureReading()
    if len(snapshots) == 2:
        reading = _read_disk_telemetry(snapshots[0], snapshots[1], set(devices))
    if cap is not None:
        reading = replace(reading, **_cap_fields(cap))
    # no resolved device only blanks the disk fields: `sync -f` on the Docker root needs none of them
    if sync is None:
        return replace(reading, error="no_output")
    try:
        seconds = float(sync["end"]) - float(sync["start"])
    except (KeyError, ValueError):
        return replace(reading, error="no_output")
    rc = sync.get("rc", "")
    if rc == str(_SYNC_UNAVAILABLE_RC):
        return replace(reading, error="syncfs_unavailable")
    if rc not in ("", "0"):
        return replace(reading, error="syncfs_failed")
    timed_out = rc == ""
    pressure = timed_out or (rc == "0" and seconds >= DISK_PRESSURE_SYNCFS_SECONDS)
    return replace(
        reading,
        syncfs_seconds=round(seconds, 2),
        syncfs_timed_out=timed_out,
        pressure=pressure,
        reason="syncfs" if pressure else None,
    )


class _DeviceWindow(NamedTuple):
    """One Docker-root device's /proc/diskstats counters moved between the two snapshots."""

    name: str
    sectors_transferred: int
    io_ticks_ms: int
    total_io_duration_ms: int
    ios_completed: int


class _DeviceCounters(NamedTuple):
    sectors_transferred: int
    io_ticks_ms: int
    total_io_duration_ms: int
    ios_completed: int


def _read_disk_telemetry(first: _DiskSnapshot, second: _DiskSnapshot, devices: set[str]) -> DiskPressureReading:
    # the busiest (io_ticks) of the Docker-root devices over the window; another disk's traffic says nothing
    reading = DiskPressureReading()
    try:
        elapsed_seconds = max(float(second.uptime_seconds_text) - float(first.uptime_seconds_text), 0.01)
    except ValueError:
        return reading
    dirty_kb, _, writeback_kb = second.dirty_and_writeback_kb.partition(":")
    if dirty_kb.isdigit() and writeback_kb.isdigit():
        reading = replace(reading, dirty_mb=int(dirty_kb) // 1024, writeback_mb=int(writeback_kb) // 1024)
    try:
        reading = replace(reading, psi_io_full_avg10=float(second.psi_io_full_avg10))
    except ValueError:
        pass
    busiest_device_window = _busiest_device_window(first.device_counters, second.device_counters, devices)
    if busiest_device_window is not None:
        reading = replace(
            reading,
            device=busiest_device_window.name,
            mb_per_s=round(busiest_device_window.sectors_transferred * 512 / elapsed_seconds / 1e6, 1),
            util_percent=round(min(busiest_device_window.io_ticks_ms / (elapsed_seconds * 1000) * 100, 100.0), 1),
            await_ms=(
                round(busiest_device_window.total_io_duration_ms / busiest_device_window.ios_completed, 1)
                if busiest_device_window.ios_completed >= AWAIT_MIN_COMPLETED_IOS
                else None
            ),
        )
    return reading


def _busiest_device_window(first: str, second: str, devices: set[str]) -> _DeviceWindow | None:
    before = _io_counters(first)
    busiest_device_window: _DeviceWindow | None = None
    for name, after in _io_counters(second).items():
        if name not in before or name not in devices:
            continue
        window = _DeviceWindow(name, *(a - b for a, b in zip(after, before[name])))
        if min(window[1:]) < 0:  # a counter reset or a device that came back
            continue
        if busiest_device_window is None or window.io_ticks_ms > busiest_device_window.io_ticks_ms:
            busiest_device_window = window
    return busiest_device_window


def _io_counters(raw: str) -> dict[str, _DeviceCounters]:
    counters: dict[str, _DeviceCounters] = {}
    for entry in raw.split(","):
        name, _, numbers = entry.partition(":")
        counter_values = numbers.split(":")
        if name and len(counter_values) == 4 and all(part.lstrip("-").isdigit() for part in counter_values):
            counters[name] = _DeviceCounters(*(int(part) for part in counter_values))
    return counters
