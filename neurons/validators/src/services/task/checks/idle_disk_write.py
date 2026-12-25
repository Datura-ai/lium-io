from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import replace
from typing import NamedTuple

from core.config import settings
from core.utils import _m, get_extra_info
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.redis_service import create_started_at_key

from ..availability import ReachSource, ReachTarget
from ..messages import IdleDiskWriteMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .container_download_speed import download_speed_command
from .rented_throughput import (
    _DISK_SCRIPT,
    _SNAPSHOT,
    DISK_TIMEOUT_SECONDS,
    parse_busy,
    parse_disk,
    phase_offset_seconds,
)
from .task_time import task_seconds_left

logger = logging.getLogger(__name__)

INTERVAL_SECONDS = 24 * 3600
# a write the task's end cut off logs nothing: try again this soon, not a day later
CUT_WRITE_RETRY_SECONDS = 3600
# After a slow reading, until a write passes. One slow write is often a passing load, so a second one decides.
SLOW_RETRY_SECONDS = 3600
SLOW_READINGS_BEFORE_VERDICT = 2
# the 2 s busy window before the write
SNAPSHOT_TIMEOUT_SECONDS = 30
# container start, the O_DIRECT write and the buffered retry
WRITE_TIMEOUT_SECONDS = 2 * DISK_TIMEOUT_SECONDS + 30
# the backend's rented re-read: one un-retried read with a 30 s timeout
_RENTED_REREAD_TIMEOUT_SECONDS = 30
# cap on the Redis re-read before the sustained write
_RENT_MARKS_TIMEOUT_SECONDS = 30
# Redis, scoring and the result save after this check
_AFTER_CHECK_SLACK_SECONDS = 60
_RESERVE_SECONDS = (
    SNAPSHOT_TIMEOUT_SECONDS + _RENTED_REREAD_TIMEOUT_SECONDS + WRITE_TIMEOUT_SECONDS + _AFTER_CHECK_SLACK_SECONDS
)
# The 256 MiB write ends inside a drive's own write cache: a host whose disk held ~90 MB/s under load read ~3 GB/s.
# This write runs past that cache and reads the rate over its second half, the drive's own speed.
SUSTAINED_SECONDS = 30
SUSTAINED_MAX_MIB = 16 * 1024
# written over and over: a rent that starts meanwhile is sized on the free disk, so the write must not take much of it
SUSTAINED_FILE_MIB = 1024
SUSTAINED_CHUNK_MIB = 64
SUSTAINED_MIN_FREE_MIB = 4 * SUSTAINED_FILE_MIB
SUSTAINED_MARKER = "lium_disk_sustained"
# shortcut: O_DIRECT only (a buffered write would measure the page cache), so a filesystem that refuses it logs
# direct_refused; add a dsync fallback if those nodes turn out to matter
_SUSTAINED_SCRIPT = (
    "up() { cut -d' ' -f1 /proc/uptime; }; f=/root/lium_sus; rm -f $f; "
    "a=$(df -Pk /root | awk 'NR==2{print $4}'); "
    f'if [ $(( ${{a:-0}} / 1024 )) -lt {SUSTAINED_MIN_FREE_MIB} ]; then echo "{SUSTAINED_MARKER} skipped=low_space"; else '
    "s=$(up); e=$s; i=0; rc=0; m=; "
    f"while [ $i -lt {SUSTAINED_MAX_MIB // SUSTAINED_CHUNK_MIB} ]; do "
    f"left=$(( ${{s%.*}} + {SUSTAINED_SECONDS} - ${{e%.*}} )); [ $left -gt 0 ] || break; "
    f"timeout $left dd if=/dev/zero of=$f bs=1M count={SUSTAINED_CHUNK_MIB} "
    f"seek=$(( i % {SUSTAINED_FILE_MIB // SUSTAINED_CHUNK_MIB} * {SUSTAINED_CHUNK_MIB} )) conv=notrunc oflag=direct 2>/dev/null; "
    # full: the end of the last whole chunk, printed only when the next one was cut
    'rc=$?; l=$e; e=$(up); [ $rc = 0 ] || { m="$m full=$l"; break; }; i=$(( i + 1 )); '
    f'if [ -z "$m" ] && [ $(( ${{e%.*}} - ${{s%.*}} )) -ge {SUSTAINED_SECONDS // 2} ]; then '
    f'm="mid=$e mid_bytes=$(( i * {SUSTAINED_CHUNK_MIB * 1024 * 1024} ))"; fi; done; '
    f'echo "{SUSTAINED_MARKER} bytes=$(( i * {SUSTAINED_CHUNK_MIB * 1024 * 1024} )) start=$s end=$e rc=$rc $m"; rm -f $f; fi; '
)
# container start and the write
SUSTAINED_TIMEOUT_SECONDS = SUSTAINED_SECONDS + 45
# only a node that got here early (9 of 10 do): the liumd shadow, the egress guard and the sysbox upgrade still run
# after this, and the batch's GPU migration retries wait for its slowest node
_SUSTAINED_RESERVE_SECONDS = 540
_REDIS_PREFIX = "idle_disk_write"
# DAH-5385: the last reading and when it was taken (epoch seconds), sent in the specs every cycle (the backend keeps
# only the latest specs) for filler start
SPECS_KEY = "idle_disk_write_mb_per_s"
SPECS_MEASURED_AT_KEY = "idle_disk_write_measured_at"
_READING_PREFIX = "idle_disk_write_reading"
# from the write only: a node that cannot be measured again stops sending its figure after this (the backend still
# keeps the last figure it got)
_READING_TTL_SECONDS = 3 * INTERVAL_SECONDS


class DiskReading(NamedTuple):
    mb_per_s: float
    measured_at: float  # epoch seconds
    slow_in_a_row: int
    slow_past_cache: bool = False  # the long write was the slow one: only a long write that passes ends the count


async def _rented_since(ctx: Context, since: float) -> bool:
    """A customer pod in the rental data, a rental being created, or a create stamped after `since` (epoch s), so one
    that came and went is seen too. A rental state that cannot be read counts as rented."""
    redis, uuid = ctx.services.redis, str(ctx.executor.uuid)
    if ctx.state.rented_data is None:
        return True
    rented = ctx.state.rented_data.executors.get(uuid)
    if rented is not None and rented.pods:
        return True
    try:
        async with asyncio.timeout(_RENT_MARKS_TIMEOUT_SECONDS):
            if await redis.renting_in_progress(ctx.miner_hotkey, uuid):
                return True
            started = await redis.get(create_started_at_key(ctx.miner_hotkey, uuid))
        return started is not None and float(started) > since
    except Exception:  # noqa: BLE001 — unknown (incl. too slow) counts as rented
        return True


class IdleDiskWriteCheck:
    """DAH-5320: the disk a renter's container writes to, on idle and filler nodes. A renter's pod on a node crawled
    because the docker root disk wrote 12.8 MB/s with fsync; RentedThroughputCheck only reads rented nodes.

    Once a day per node at a per-node phase, last in the pipeline (after VerifyX, the matmul, rental verification
    and the rental probe, so it never takes their time): unless the disks under the docker root already move
    RENTED_THROUGHPUT_DISK_BUSY_MB_PER_S, a throwaway container writes RentedThroughputCheck's DISK_PROBE_BYTES with
    fsync into its writable layer. Logs IDLE_DISK_WRITE with the MB/s, the card, the provider and a verdict (fail under
    RENTED_THROUGHPUT_DISK_MIN_MB_PER_S). A slow node is measured every SLOW_RETRY_SECONDS; with
    IDLE_DISK_WRITE_ENFORCE_ENABLED, from its second slow reading in a row the backend takes it off the market
    until one passes. Its score and a running filler are untouched.
    A second container then writes O_DIRECT for SUSTAINED_SECONDS, past the drive's own write cache, and logs
    IDLE_DISK_WRITE_SUSTAINED. Under the same limit it replaces the short reading and counts as slow.
    A node running a filler counts as busy from IDLE_DISK_WRITE_FILLER_BUSY_MB_PER_S (sectors read plus written): a
    filler moving its disk under the rented busy line would otherwise lower the reading. The filler comes from the
    cycle-start list, or else from the backend's fresh list, so a filler started mid-cycle counts too. DAH-5385:
    every cycle that reaches this check sends the last reading to the backend as specs[SPECS_KEY]; filler start
    keeps the big fillers off a slow disk. A node the backend still rents is never measured: TenantEnforcementCheck
    halts most such cycles earlier, and its passing returns (a rental of another hotkey or address, a stale pod)
    reach _skip_reason's re-read of the rented list, so the backend holds the last reading it had.
    """

    check_id = "executor.validate.idle_disk_write"
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        if not settings.IDLE_DISK_WRITE_CHECK_ENABLED:
            return self._result(ctx, {"reason": "IDLE_DISK_WRITE_CHECK_ENABLED is off"}, None)
        what: dict = {}
        try:
            what["reason"] = await self._measure(ctx, what)
        except Exception:  # noqa: BLE001 — a failed probe is no reading: the last one stands
            logger.warning(_m("Idle disk write: probe failed", extra=get_extra_info(ctx.default_extra)))
            what["reason"] = "probe failed"
        return self._result(ctx, what, what.pop("reading", None) or await _last_reading(ctx))

    async def _measure(self, ctx: Context, what: dict) -> str:
        key = f"{_REDIS_PREFIX}:{ctx.miner_hotkey}:{ctx.executor.uuid}"
        skip = await self._skip_reason(ctx, key, what)
        if skip is not None:
            return skip
        started_at = time.time()
        retry_stamp = started_at - INTERVAL_SECONDS + CUT_WRITE_RETRY_SECONDS
        await ctx.services.redis.set(key, str(retry_stamp), ex=2 * INTERVAL_SECONDS)
        result = await ctx.runner.run(
            download_speed_command(bool(ctx.state.sysbox_runtime), _DISK_SCRIPT),
            timeout=WRITE_TIMEOUT_SECONDS,
            retryable=False,
        )
        await ctx.services.redis.set(key, str(started_at), ex=2 * INTERVAL_SECONDS)
        disk = parse_disk(result.stdout or "")
        last = await _last_reading(ctx)
        slow_before = last.slow_in_a_row if last else 0
        held = last is not None and last.slow_past_cache
        # a write that timed out with nothing written parses as 0.0 MB/s: no measurement, not a slow disk
        measured = disk.mb_per_s is not None and disk.bytes > 0
        verdict = None
        if measured:
            verdict = "fail" if disk.mb_per_s < settings.RENTED_THROUGHPUT_DISK_MIN_MB_PER_S else "pass"
            # sent this cycle even if Redis then fails to keep it
            slow_in_a_row = slow_before + 1 if verdict == "fail" else slow_before if held else 0
            what["reading"] = DiskReading(disk.mb_per_s, time.time(), slow_in_a_row, held)
        gpu_details = ctx.state.gpu_details or ctx.state.specs.get("gpu", {}).get("details", [])
        logger.info(
            _m(
                "IDLE_DISK_WRITE",
                extra=get_extra_info(
                    {
                        **ctx.default_extra,
                        "mb_per_s": disk.mb_per_s,
                        "bytes": disk.bytes,
                        "seconds": disk.seconds,
                        "error": disk.error,
                        "disk_min_mb_per_s": settings.RENTED_THROUGHPUT_DISK_MIN_MB_PER_S,
                        "gpu_model": ctx.state.gpu_model or (gpu_details[0].get("name") if gpu_details else None),
                        "miner_hotkey": ctx.miner_hotkey,
                        "filler": _has_filler(ctx.state.rented_data, ctx),
                        "shadow_verdict": verdict,
                        "enforced": settings.IDLE_DISK_WRITE_ENFORCE_ENABLED,
                    }
                ),
            )
        )
        if measured:
            await _store_reading(ctx, what["reading"])
            sustained = await self._sustained_write(ctx, started_at)
            if sustained is not None:
                slow_past_cache = sustained < settings.RENTED_THROUGHPUT_DISK_MIN_MB_PER_S
                sent = disk.mb_per_s
                if slow_past_cache and verdict == "pass":
                    verdict = "fail"
                    # not enforced: the backend picks default jobs by the MB/s it gets: it still gets the short reading
                    sent = sustained if settings.IDLE_DISK_WRITE_ENFORCE_ENABLED else sent
                slow_in_a_row = slow_before + 1 if verdict == "fail" else 0
                what["reading"] = DiskReading(sent, time.time(), slow_in_a_row, slow_past_cache)
                await _store_reading(ctx, what["reading"])
        return f"measured: {verdict or 'no verdict'}"

    async def _sustained_write(self, ctx: Context, idle_since: float) -> float | None:
        """MB/s past the drive's own cache (over the whole write when it ended too fast for a second half); None when
        not measured."""
        # a container of its own, after the short reading is stored: a disk that stalls here cannot lose that reading
        if task_seconds_left(ctx) < _SUSTAINED_RESERVE_SECONDS:
            return None
        if await _rented_since(ctx, idle_since):
            return None
        result = await ctx.runner.run(
            download_speed_command(bool(ctx.state.sysbox_runtime), _SUSTAINED_SCRIPT),
            timeout=SUSTAINED_TIMEOUT_SECONDS,
            retryable=False,
        )
        sustained = parse_sustained(result.stdout or "")
        logger.info(
            _m("IDLE_DISK_WRITE_SUSTAINED", extra=get_extra_info({**ctx.default_extra, **sustained}))
        )
        tail = sustained.get("sustained_tail_mb_per_s")
        return tail if tail is not None else sustained.get("sustained_mb_per_s")

    async def _skip_reason(self, ctx: Context, key: str, what: dict) -> str | None:
        """Why not now: not due, too little task time, or the node not idle. None = write now."""
        redis = ctx.services.redis
        raw = await redis.get(key)
        now = time.time()
        if raw is None:
            # first sight: due at the node's phase within the next day, so a deploy doesn't write on the fleet at once
            await redis.set(key, str(now - _node_fraction_of_day(ctx) * INTERVAL_SECONDS), ex=2 * INTERVAL_SECONDS)
            return "first sight"
        last = await _last_reading(ctx)
        if now < float(raw) + (SLOW_RETRY_SECONDS if last and last.slow_in_a_row else INTERVAL_SECONDS):
            return "not due"
        if task_seconds_left(ctx) < _RESERVE_SECONDS:
            return "no time left"

        # first, so a busy node (never stamped, so due every cycle) costs one 2 s read and no backend list
        snapshot = await ctx.runner.run(_SNAPSHOT, timeout=SNAPSHOT_TIMEOUT_SECONDS, retryable=False)
        _, disk_busy = parse_busy(snapshot.stdout or "")
        what["disk_busy_mb_per_s"] = disk_busy
        if disk_busy is None:
            # the docker root's disks are not resolvable (btrfs/zfs, no host view): no later cycle reads them either
            await redis.set(key, str(now), ex=2 * INTERVAL_SECONDS)
            return "docker root disk not resolvable"
        busy = f"disk busy ({disk_busy:.0f} MB/s)"
        if disk_busy >= settings.RENTED_THROUGHPUT_DISK_BUSY_MB_PER_S:
            return busy
        filler_busy = disk_busy >= settings.IDLE_DISK_WRITE_FILLER_BUSY_MB_PER_S
        if filler_busy and _has_filler(ctx.state.rented_data, ctx):
            return busy
        fresh = await ctx.services.backend.get_rented_executors_now()
        if fresh is None:
            return "rented state unknown"
        # a filler started since the cycle-start snapshot (capability.py's race): its download is not the disk's speed
        if filler_busy and _has_filler(fresh, ctx):
            return busy
        rented_now = fresh.executors.get(ctx.executor.uuid)
        if rented_now is not None and rented_now.pods:
            return "rented"
        if await redis.renting_in_progress(ctx.miner_hotkey, ctx.executor.uuid):
            return "rent in progress"
        return None

    def _result(self, ctx: Context, what: dict, reading: DiskReading | None) -> CheckResult:
        if reading is None:
            return CheckResult(passed=True, event=render_message(Msg.LOGGED, ctx=ctx, check_id=self.check_id, what=what))
        what["mb_per_s_sent"], what["measured_at"], what["slow_in_a_row"], what["slow_past_cache"] = reading
        specs = {**ctx.state.specs, SPECS_KEY: reading.mb_per_s, SPECS_MEASURED_AT_KEY: reading.measured_at}
        slow = settings.IDLE_DISK_WRITE_ENFORCE_ENABLED and reading.slow_in_a_row >= SLOW_READINGS_BEFORE_VERDICT
        if slow:
            what["min_mb_per_s"] = settings.RENTED_THROUGHPUT_DISK_MIN_MB_PER_S
            what["reach_source"], what["reach_target"] = str(ReachSource.VALIDATOR), str(ReachTarget.NODE)
        event = render_message(Msg.SLOW if slow else Msg.LOGGED, ctx=ctx, check_id=self.check_id, what=what)
        # the SLOW event alone hides the node: a failed result becomes fatal (score 0) if the SSH session drops here
        return CheckResult(passed=True, event=event, updates={"state": replace(ctx.state, specs=specs)})


def parse_sustained(stdout: str) -> dict:
    """The sustained write's log fields: MB/s over the whole write and over its second half (the tail, None when the
    write ended before the half-way sample), or sustained_error."""
    line = next((ln for ln in stdout.splitlines() if ln.startswith(f"{SUSTAINED_MARKER} ")), None)
    if line is None:
        return {"sustained_error": "no_output"}
    t = dict(w.partition("=")[::2] for w in line[len(SUSTAINED_MARKER) :].split())
    if "skipped" in t:
        return {"sustained_error": t["skipped"]}
    try:
        n, rc = int(t["bytes"]), int(t["rc"])
        start, end = float(t["start"]), float(t["end"])
        # a write that ended before the half-way sample prints no mid
        h, mid = int(t.get("mid_bytes", n)), float(t.get("mid", end))
        full = float(t.get("full", end))
    except (KeyError, ValueError):
        return {"sustained_error": "no_output"}
    timed_out = rc in (124, 137, 143)
    if n == 0:
        return {"sustained_error": "stalled" if timed_out else "direct_refused"}
    if rc != 0 and not timed_out:
        return {"sustained_error": "write_failed"}
    tail = _rate(n - h, full - mid, end - mid) if end - mid > 1 else None
    return {
        "sustained_mb_per_s": _rate(n, full - start, end - start),
        "sustained_tail_mb_per_s": tail,
        "sustained_bytes": n,
        "sustained_seconds": end - start,
    }


def _rate(whole_bytes: int, whole_seconds: float, seconds: float) -> float:
    """MB/s over the whole chunks. A chunk cut after them bounds it: the disk wrote less than that chunk in the time
    it had, so a disk that stalls there is not as fast as its last whole chunk."""
    with_cut_chunk = (whole_bytes + SUSTAINED_CHUNK_MIB * 1024 * 1024) / max(seconds, 0.01)
    return min(whole_bytes / max(whole_seconds, 0.01), with_cut_chunk) / 1e6


def _reading_key(ctx: Context) -> str:
    return f"{_READING_PREFIX}:{ctx.miner_hotkey}:{ctx.executor.uuid}"


async def _store_reading(ctx: Context, reading: DiskReading) -> None:
    try:
        await ctx.services.redis.set(_reading_key(ctx), ":".join(map(str, reading)), ex=_READING_TTL_SECONDS)
    except Exception:  # noqa: BLE001 — the next cycles send nothing until the next probe; this one still does
        logger.warning(_m("Idle disk write: reading not stored", extra=get_extra_info(ctx.default_extra)))


async def _last_reading(ctx: Context) -> DiskReading | None:
    """The stored reading; not refreshed here, so it expires _READING_TTL_SECONDS after its probe."""
    try:
        raw = await ctx.services.redis.get(_reading_key(ctx))
        if raw is None:
            return None
        # a reading stored before the count has two fields
        mb_per_s, measured_at, *slow = str(raw if isinstance(raw, str) else raw.decode()).split(":")
        return DiskReading(float(mb_per_s), float(measured_at), int(slow[0]) if slow else 0, slow[1:] == ["True"])
    except Exception:  # noqa: BLE001 — no reading is sent as none: the backend then allows every filler
        return None


def _node_fraction_of_day(ctx: Context) -> float:
    """The node's fixed place in the day, from the same hash as RentedThroughputCheck's phase."""
    return phase_offset_seconds(ctx.executor.uuid) / (settings.RENTED_THROUGHPUT_INTERVAL_HOURS * 3600)


def _has_filler(rented_data: RentedExecutorsResponse | None, ctx: Context) -> bool:
    return bool(rented_data and rented_data.get_filler_containers(ctx.executor.uuid))
