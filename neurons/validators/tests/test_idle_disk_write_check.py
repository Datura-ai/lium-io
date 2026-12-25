"""DAH-5320: IdleDiskWriteCheck, the daily shadow disk write on idle and filler nodes."""

from __future__ import annotations

import asyncio
import os
import subprocess
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse, RentedPod
from services.redis_service import create_started_at_key
from services.task.availability import run_availability_errors
from services.task.checks import idle_disk_write as module
from services.task.checks import task_time
from services.task.checks.idle_disk_write import IdleDiskWriteCheck
from services.task.pipeline import Pipeline
from services.task.runner import SSHCommandResult

from tests.helpers import build_services, build_state, default_executor, make_context

EXECUTOR = default_executor()
pytestmark = pytest.mark.asyncio
KEY = f"idle_disk_write:miner-hotkey:{EXECUTOR.uuid}"


def snap(disk_mb_per_s: float) -> str:
    """Two snapshots 2 s apart of the docker root disk: sectors moved at disk_mb_per_s."""
    sectors = int(disk_mb_per_s * 1e6 * 2 / 512)
    return (
        "lium_tp_device name=nvme0n1\n"
        "lium_tp t=0.00 rx=0 tx=0 io=nvme0n1:0,\n"
        f"lium_tp t=2.00 rx=0 tx=0 io=nvme0n1:{sectors},\n"
    )


def write(mb_per_s: float) -> str:
    """The dd line: 256 MiB at mb_per_s."""
    n = 256 * 1024 * 1024
    return f"lium_disk bytes={n} start=0.00 end={n / 1e6 / mb_per_s:.2f} rc=0\n"


IDLE = snap(1)
POD = RentedExecutorsResponse(
    executors={
        EXECUTOR.uuid: RentedExecutor(
            miner_hotkey="miner-hotkey",
            executor_ip_address=EXECUTOR.address,
            executor_ip_port=str(EXECUTOR.port),
            pods=[RentedPod(pod_id="p1", container_name="pod_p1")],
        )
    }
)
FILLER = RentedExecutorsResponse(executors={}, all_filler_containers_by_executor={EXECUTOR.uuid: ["filler_1"]})


class FakeRunner:
    def __init__(self, *answers: str):
        self.answers = list(answers)
        self.commands: list[str] = []

    async def run(self, cmd, *, timeout=60, check=False, retryable=True, stdin_text=None):  # noqa: ASYNC109
        self.commands.append(cmd)
        now = datetime.now(UTC)
        out = self.answers.pop(0) if self.answers else ""
        return SSHCommandResult(
            command="", command_id="c", exit_code=0, stdout=out, stderr="", duration_ms=10,
            started_at=now, finished_at=now, success=True,
        )


class FakeRedis:
    def __init__(self):
        self.store: dict[str, str] = {}
        self.renting_in_progress = AsyncMock(return_value=False)

    async def get(self, key):
        return self.store.get(key)

    async def set(self, key, value, ex=None):
        self.store[key] = value


class Clock:
    now = 1_790_000_000.0
    mono = 0.0

    def time(self) -> float:
        return self.now

    def monotonic(self) -> float:
        return self.mono


@contextmanager
def flags(enabled=True, enforce=True):
    fake = SimpleNamespace(
        IDLE_DISK_WRITE_CHECK_ENABLED=enabled,
        IDLE_DISK_WRITE_ENFORCE_ENABLED=enforce,
        RENTED_THROUGHPUT_DISK_MIN_MB_PER_S=50.0,
        RENTED_THROUGHPUT_DISK_BUSY_MB_PER_S=200.0,
        IDLE_DISK_WRITE_FILLER_BUSY_MB_PER_S=5.0,
        RENTED_THROUGHPUT_INTERVAL_HOURS=3.0,
        JOB_TIME_OUT=900,
    )
    clock = Clock()
    with (
        patch.object(module, "settings", fake),
        patch.object(module, "time", clock),
        patch.object(task_time, "time", clock),
    ):
        yield clock


def make_ctx(clock, *answers: str, rented_data=None, fresh=None, due=True):
    runner, redis = FakeRunner(*answers), FakeRedis()
    ctx = make_context(
        state=build_state(rented_data=rented_data, sysbox_runtime=True, gpu_model="NVIDIA B200"),
        runner=runner,
        services=build_services(redis=redis),
    )
    clock.mono = ctx.started_at_monotonic
    ctx.services.backend.get_rented_executors_now.return_value = fresh or RentedExecutorsResponse(executors={})
    if due:
        redis.store[KEY] = str(clock.now - 2 * 86400)
    return ctx, runner, redis


def writes(runner) -> int:
    return sum("lium_disk" in c and "conv=fsync" in c for c in runner.commands)


@pytest.mark.parametrize(("mb_per_s", "verdict"), [(12.8, "fail"), (400, "pass")])
async def test_logs_the_write_speed_card_and_provider_and_one_reading_passes(caplog, mb_per_s, verdict):
    with flags() as clock, caplog.at_level("INFO"):
        ctx, runner, _ = make_ctx(clock, IDLE, write(mb_per_s))
        res = await IdleDiskWriteCheck().run(ctx)
    assert res.passed and not IdleDiskWriteCheck.fatal and writes(runner) == 1
    extra = next(r for r in caplog.records if r.getMessage() == "IDLE_DISK_WRITE").msg.extra
    assert extra["shadow_verdict"] == verdict and extra["mb_per_s"] == pytest.approx(mb_per_s, rel=0.01)
    assert extra["gpu_model"] == "NVIDIA B200" and extra["miner_hotkey"] == "miner-hotkey" and extra["enforced"]


@pytest.mark.parametrize("enforce", [True, False])
async def test_the_second_slow_reading_an_hour_later_hides_the_node_until_one_passes(enforce):
    with flags(enforce=enforce) as clock:
        ctx, runner, _ = make_ctx(clock, IDLE, write(13))
        assert (await IdleDiskWriteCheck().run(ctx)).passed
        clock.now += module.SLOW_RETRY_SECONDS - 1
        assert (await IdleDiskWriteCheck().run(ctx)).passed and writes(runner) == 1

        clock.now += 1
        runner.answers = [IDLE, write(13)]
        slow = await IdleDiskWriteCheck().run(ctx)
        assert writes(runner) == 2
        clock.now += 900  # not due: the last reading still holds
        held = await IdleDiskWriteCheck().run(ctx)
        assert writes(runner) == 2
        for res in (slow, held):
            assert res.passed and res.event.is_availability_error == enforce
            assert not res.fatal and res.updates["state"].specs[module.SPECS_KEY] == pytest.approx(13, rel=0.01)

        clock.now += module.SLOW_RETRY_SECONDS
        runner.answers = [IDLE, write(400)]
        res = await IdleDiskWriteCheck().run(ctx)
        assert writes(runner) == 3 and res.passed and not res.event.is_availability_error
        clock.now += module.SLOW_RETRY_SECONDS
        await IdleDiskWriteCheck().run(ctx)
        assert writes(runner) == 3  # back to once a day


async def test_a_session_that_drops_does_not_make_the_slow_disk_fail_the_run():
    with flags() as clock:
        ctx, _, redis = make_ctx(clock, IDLE, write(13))
        redis.store[module._reading_key(ctx)] = f"13.0:{clock.now}:1"
        ctx = ctx.model_copy(update={"ssh": SimpleNamespace(is_closed=lambda: True)})
        ok, events, _ = await Pipeline([IdleDiskWriteCheck()], AsyncMock(), reconnect=AsyncMock()).run(ctx)
    assert ok and [e.reason_code for e in events] == ["IDLE_DISK_WRITE_SLOW"]
    assert [e["reason_code"] for e in run_availability_errors(ok, events)] == ["IDLE_DISK_WRITE_SLOW"]


async def test_a_fast_reading_between_two_slow_ones_starts_the_count_again():
    with flags() as clock:
        ctx, runner, _ = make_ctx(clock)
        for mb_per_s, wait in ((13, 3600), (400, 86400), (13, 3600)):
            runner.answers = [IDLE, write(mb_per_s)]
            assert (await IdleDiskWriteCheck().run(ctx)).passed
            clock.now += wait
    assert writes(runner) == 3


async def test_measures_a_filler_node_but_not_while_its_docker_root_disk_is_busy():
    with flags() as clock:
        ctx, runner, _ = make_ctx(clock, IDLE, write(400), rented_data=FILLER)
        await IdleDiskWriteCheck().run(ctx)
        assert writes(runner) == 1

        ctx, runner, redis = make_ctx(clock, snap(300), rented_data=FILLER)
        await IdleDiskWriteCheck().run(ctx)
        assert writes(runner) == 0 and len(runner.commands) == 1  # the 2 s read only
        ctx.services.backend.get_rented_executors_now.assert_not_called()
        assert float(redis.store[KEY]) < clock.now - 86400  # not stamped: the next cycle tries again


async def test_a_filler_writing_under_the_rented_busy_line_still_skips_the_probe():
    with flags() as clock:
        ctx, runner, _ = make_ctx(clock, snap(20), rented_data=FILLER)
        res = await IdleDiskWriteCheck().run(ctx)
        assert writes(runner) == 0 and res.event.what_we_saw["reason"] == "disk busy (20 MB/s)"

        ctx, runner, _ = make_ctx(clock, snap(20), write(400))  # no filler: 20 MB/s is the provider's, not busy
        await IdleDiskWriteCheck().run(ctx)
        assert writes(runner) == 1


async def test_the_last_reading_goes_to_the_backend_every_cycle_until_the_next():
    """DAH-5385: the backend keeps only the latest specs, so a day without a probe still carries the reading."""
    with flags() as clock:
        ctx, _, redis = make_ctx(clock, due=False)
        assert not (await IdleDiskWriteCheck().run(ctx)).updates  # never measured: nothing sent

        ctx, _, redis = make_ctx(clock, IDLE, write(13))
        res = await IdleDiskWriteCheck().run(ctx)
        assert res.updates["state"].specs[module.SPECS_KEY] == pytest.approx(13, rel=0.01)

        ctx2, runner, _ = make_ctx(clock, due=False)  # not due: the stored reading still rides along
        ctx2.services.redis.store.update(redis.store)
        res = await IdleDiskWriteCheck().run(ctx2)
        assert writes(runner) == 0
        assert res.updates["state"].specs[module.SPECS_KEY] == pytest.approx(13, rel=0.01)


async def test_a_stored_reading_is_not_refreshed_on_read_so_it_expires_after_its_probe():
    with flags() as clock:
        ctx, _, redis = make_ctx(clock, due=False)
        key = f"{module._READING_PREFIX}:miner-hotkey:{EXECUTOR.uuid}"
        redis.store[key] = f"13.0:{clock.now - 3600}"
        redis.set = AsyncMock()
        res = await IdleDiskWriteCheck().run(ctx)
    specs = res.updates["state"].specs
    assert specs[module.SPECS_KEY] == 13.0 and specs[module.SPECS_MEASURED_AT_KEY] == clock.now - 3600
    assert all(c.args[0] != key for c in redis.set.await_args_list)


async def test_the_reading_is_sent_even_when_redis_fails_to_keep_it():
    with flags() as clock:
        ctx, runner, redis = make_ctx(clock, IDLE, write(13))
        real_set = redis.set

        async def set_(k, v, ex=None):
            if k.startswith(module._READING_PREFIX):
                raise ConnectionError
            await real_set(k, v, ex)

        redis.set = set_
        res = await IdleDiskWriteCheck().run(ctx)
    assert writes(runner) == 1
    assert res.updates["state"].specs[module.SPECS_KEY] == pytest.approx(13, rel=0.01)
    assert res.updates["state"].specs[module.SPECS_MEASURED_AT_KEY] == clock.now
    assert res.event.what_we_saw["mb_per_s_sent"] == pytest.approx(13, rel=0.01)


async def test_a_filler_started_since_cycle_start_keeps_its_download_from_being_measured():
    """lio#1953 review: the snapshot has no filler, the fresh list has one; 20 MB/s is its download."""
    with flags() as clock:
        ctx, runner, _ = make_ctx(clock, snap(20), write(400), fresh=FILLER)
        res = await IdleDiskWriteCheck().run(ctx)
    assert writes(runner) == 0 and res.event.what_we_saw["reason"] == "disk busy (20 MB/s)"
    assert res.event.what_we_saw["disk_busy_mb_per_s"] == pytest.approx(20, rel=0.01)


async def test_a_write_that_timed_out_with_nothing_written_sends_no_reading():
    """lio#1953 review: bytes=0 parses as 0.0 MB/s, which the backend would hold as a slow disk for a day."""
    with flags() as clock:
        ctx, runner, redis = make_ctx(clock, IDLE, "lium_disk bytes=0 start=0.00 end=150.00 rc=124\n")
        res = await IdleDiskWriteCheck().run(ctx)
    assert writes(runner) == 1 and not res.updates
    assert not any(k.startswith(module._READING_PREFIX) for k in redis.store)


async def test_skips_a_node_rented_since_cycle_start():
    with flags() as clock:
        ctx, runner, _ = make_ctx(clock, IDLE, fresh=POD)
        await IdleDiskWriteCheck().run(ctx)
        assert writes(runner) == 0

        ctx, runner, redis = make_ctx(clock, IDLE)
        redis.renting_in_progress.return_value = True
        await IdleDiskWriteCheck().run(ctx)
        assert writes(runner) == 0


async def test_once_a_day_at_the_node_phase():
    with flags() as clock:
        ctx, runner, redis = make_ctx(clock, due=False)
        with patch.object(module, "_node_fraction_of_day", lambda c: 1.0):
            await IdleDiskWriteCheck().run(ctx)  # first sight: stamped, nothing run
        assert not runner.commands and KEY in redis.store
        runner.answers = [IDLE, write(400)]
        await IdleDiskWriteCheck().run(ctx)
        assert writes(runner) == 1
        clock.now += 23 * 3600
        await IdleDiskWriteCheck().run(ctx)
        assert writes(runner) == 1
        clock.now += 3600
        runner.answers = [IDLE, write(400)]
        await IdleDiskWriteCheck().run(ctx)
        assert writes(runner) == 2


@pytest.mark.parametrize(("elapsed", "runs"), [(500, 1), (520, 0)])
async def test_runs_only_while_its_own_reads_fit(elapsed, runs):
    with flags() as clock:
        ctx, runner, _ = make_ctx(clock, IDLE, write(400))
        clock.mono = ctx.started_at_monotonic + elapsed  # 900 - 120 - elapsed against 30 + 30 + 150 + 60 slack
        await IdleDiskWriteCheck().run(ctx)
    assert writes(runner) == runs


async def test_a_failure_or_the_flag_off_never_changes_the_result():
    with flags() as clock:
        ctx, runner, redis = make_ctx(clock)
        redis.store[KEY] = "not-a-number"
        assert (await IdleDiskWriteCheck().run(ctx)).passed and not runner.commands
    with flags(enabled=False) as clock:
        ctx, runner, _ = make_ctx(clock)
        assert (await IdleDiskWriteCheck().run(ctx)).passed and not runner.commands


async def test_an_unresolvable_docker_root_disk_is_its_own_reason_and_stamps_the_day():
    with flags() as clock:
        ctx, runner, redis = make_ctx(clock, "lium_tp t=0.00 io=\nlium_tp t=2.00 io=\n")
        res = await IdleDiskWriteCheck().run(ctx)
    assert writes(runner) == 0 and float(redis.store[KEY]) == clock.now
    assert res.event.what_we_saw["reason"] == "docker root disk not resolvable"



class CutRunner(FakeRunner):
    """The task ends (cancelled at its timeout) while the write runs."""

    async def run(self, cmd, **kwargs):
        if "lium_disk" in cmd:
            raise asyncio.CancelledError
        return await super().run(cmd, **kwargs)


async def test_a_write_cut_by_the_task_end_is_retried_within_the_hour_not_the_day():
    with flags() as clock:
        ctx, _, _ = make_ctx(clock)
        with pytest.raises(asyncio.CancelledError):
            await IdleDiskWriteCheck().run(ctx.model_copy(update={"runner": CutRunner(IDLE)}))
        clock.now += 3600
        runner = FakeRunner(IDLE, write(400))
        await IdleDiskWriteCheck().run(ctx.model_copy(update={"runner": runner}))
    assert writes(runner) == 1


GIB = 1024**3
NO_RENTS = RentedExecutorsResponse(executors={})
# the 256 MiB write reads ~3 GB/s, the drive then holds ~90 MB/s once its cache is full
SUSTAINED = f"lium_disk_sustained bytes={4 * GIB} start=10.00 end=40.00 rc=124 mid=25.00 mid_bytes={int(2.65 * GIB)}\n"


def sustained_writes(runner) -> int:
    return sum(module.SUSTAINED_MARKER in c for c in runner.commands)


async def test_logs_the_sustained_write_past_the_drive_cache_and_sends_the_short_write_when_it_passes(caplog):
    with flags() as clock, caplog.at_level("INFO"):
        ctx, runner, _ = make_ctx(clock, IDLE, write(2982), SUSTAINED, rented_data=NO_RENTS)
        res = await IdleDiskWriteCheck().run(ctx)
    extra = next(r for r in caplog.records if r.getMessage() == "IDLE_DISK_WRITE_SUSTAINED").msg.extra
    assert res.passed and writes(runner) == 1 and sustained_writes(runner) == 1
    assert extra["sustained_tail_mb_per_s"] == pytest.approx(1.35 * GIB / 15 / 1e6, rel=0.01)
    assert extra["sustained_mb_per_s"] == pytest.approx(4 * GIB / 30 / 1e6, rel=0.01)
    assert res.updates["state"].specs[module.SPECS_KEY] == pytest.approx(2982, rel=0.01)


@pytest.mark.parametrize("enforce", [True, False])
async def test_a_disk_that_is_slow_only_past_its_cache_hides_the_node_on_the_second_reading(enforce):
    slow_tail = f"lium_disk_sustained bytes={4 * GIB} start=10 end=40 rc=124 mid=25 mid_bytes={4 * GIB - 300_000_000}\n"
    with flags(enforce=enforce) as clock:
        ctx, runner, _ = make_ctx(clock, IDLE, write(2982), slow_tail, rented_data=NO_RENTS)
        first = await IdleDiskWriteCheck().run(ctx)
        clock.now += module.SLOW_RETRY_SECONDS
        runner.answers = [IDLE, write(2982), slow_tail]
        second = await IdleDiskWriteCheck().run(ctx)
        clock.now += module.SLOW_RETRY_SECONDS
        runner.answers = [IDLE, write(2982), SUSTAINED]
        third = await IdleDiskWriteCheck().run(ctx)
    assert sustained_writes(runner) == 3
    assert [r.event.is_availability_error for r in (first, second, third)] == [False, enforce, False]
    assert second.updates["state"].specs[module.SPECS_KEY] == pytest.approx(20 if enforce else 2982, rel=0.01)


@pytest.mark.parametrize(("slow_write", "held"), [("short", False), ("long", True)])
async def test_a_short_pass_ends_the_count_of_a_slow_long_write_only_with_a_long_pass(slow_write, held):
    slow_tail = f"lium_disk_sustained bytes={4 * GIB} start=10 end=40 rc=124 mid=25 mid_bytes={4 * GIB - 300_000_000}\n"
    slow = [IDLE, write(2982), slow_tail] if slow_write == "long" else [IDLE, write(13), SUSTAINED]
    no_long = "lium_disk_sustained skipped=low_space\n"
    with flags() as clock:
        ctx, runner, _ = make_ctx(clock, rented_data=NO_RENTS)
        hidden = []
        for answers in (slow, slow, [IDLE, write(2982), no_long], [IDLE, write(2982), SUSTAINED]):
            runner.answers = list(answers)
            hidden.append((await IdleDiskWriteCheck().run(ctx)).event.is_availability_error)
            clock.now += module.SLOW_RETRY_SECONDS if len(hidden) < 3 or held else module.INTERVAL_SECONDS
    assert sustained_writes(runner) == 4
    assert hidden == [False, True, held, False]


async def test_a_sustained_write_that_fails_keeps_the_short_reading():
    with flags() as clock:
        ctx, runner, redis = make_ctx(clock, IDLE, write(400), rented_data=NO_RENTS)
        run = runner.run

        async def ssh_drops_on_the_sustained_write(cmd, **kwargs):
            if module.SUSTAINED_MARKER in cmd:
                raise RuntimeError("ssh dropped")
            return await run(cmd, **kwargs)

        runner.run = ssh_drops_on_the_sustained_write
        res = await IdleDiskWriteCheck().run(ctx)
    assert res.passed and res.updates["state"].specs[module.SPECS_KEY] == pytest.approx(400, rel=0.01)
    assert float(redis.store[KEY]) == clock.now


async def test_the_sustained_write_leaves_the_task_time_to_a_pending_cold_retry():
    with flags() as clock:
        ctx, runner, _ = make_ctx(clock, IDLE, write(400), SUSTAINED, rented_data=NO_RENTS)
        ctx = ctx.model_copy(update={"state": replace(ctx.state, verifyx_cold_retry=object())})
        await IdleDiskWriteCheck().run(ctx)
    assert writes(runner) == 1 and sustained_writes(runner) == 0


async def test_no_sustained_write_once_a_rent_started_during_the_short_one():
    with flags() as clock:
        ctx, runner, redis = make_ctx(clock, IDLE, write(400), SUSTAINED, rented_data=NO_RENTS)
        run = runner.run

        async def rent_created_during_the_short_write(cmd, **kwargs):
            if "conv=fsync" in cmd:
                redis.store[create_started_at_key(ctx.miner_hotkey, EXECUTOR.uuid)] = str(clock.now + 5)
            return await run(cmd, **kwargs)

        runner.run = rent_created_during_the_short_write
        await IdleDiskWriteCheck().run(ctx)
    assert writes(runner) == 1 and sustained_writes(runner) == 0


@pytest.mark.parametrize(("seconds_left", "runs"), [(541, 1), (539, 0)])  # exactly 540 can round below the limit
async def test_the_sustained_write_runs_only_while_it_fits(seconds_left, runs):
    with flags() as clock:
        ctx, runner, _ = make_ctx(clock, IDLE, write(400), SUSTAINED, rented_data=NO_RENTS)
        run = runner.run

        async def slow_short_write(cmd, **kwargs):
            if "conv=fsync" in cmd:
                clock.mono = ctx.started_at_monotonic + 900 - 120 - seconds_left
            return await run(cmd, **kwargs)

        runner.run = slow_short_write
        await IdleDiskWriteCheck().run(ctx)
    assert writes(runner) == 1 and sustained_writes(runner) == runs


@pytest.mark.parametrize(
    ("line", "error"),
    [
        ("", "no_output"),
        ("lium_disk_sustained skipped=low_space\n", "low_space"),
        ("lium_disk_sustained bytes=0 start=1 end=1 rc=1 \n", "direct_refused"),
        ("lium_disk_sustained bytes=0 start=1 end=31 rc=143 \n", "stalled"),
    ],
)
def test_an_unmeasured_sustained_write_logs_why(line, error):
    assert module.parse_sustained(line) == {"sustained_error": error}


def test_a_write_done_before_the_half_way_sample_logs_its_own_speed_and_no_tail():
    got = module.parse_sustained("lium_disk_sustained bytes=3000000000 start=0 end=2 rc=0 \n")
    assert got["sustained_tail_mb_per_s"] is None and got["sustained_mb_per_s"] == pytest.approx(1500, rel=0.01)


def test_a_disk_that_stalls_after_the_half_way_sample_logs_a_zero_tail():
    line = f"lium_disk_sustained bytes={GIB} start=0 end=30 rc=124 mid=15 mid_bytes={GIB}\n"
    assert module.parse_sustained(line)["sustained_tail_mb_per_s"] == 0


@pytest.mark.parametrize(
    ("chunks", "full", "tail"),
    [
        (11, 29.0, 52.7),  # a chunk cut after 1 s: 53 MB/s, not the 49 its lost bytes would read
        (1, 15.1, 8.9),  # one more chunk and then a stall: at most two chunks in 15 s, never 671
    ],
)
def test_the_tail_rate_stops_at_the_last_whole_chunk(chunks, full, tail):
    n = GIB + chunks * 64 * 1024**2
    line = f"lium_disk_sustained bytes={n} start=0 end=30 rc=124 mid=15 mid_bytes={GIB} full={full}\n"
    assert module.parse_sustained(line)["sustained_tail_mb_per_s"] == pytest.approx(tail, rel=0.01)


@pytest.mark.parametrize(("free_kib", "error"), [(4 * 1024**2, None), (4 * 1024**2 - 1024, "low_space")])
def test_the_sustained_script_writes_16_gib_over_one_gib_and_removes_the_file(tmp_path, free_kib, error):
    calls = tmp_path / "calls"
    for name, script in {
        "df": f"echo header; echo disk 0 0 {free_kib}",
        "cut": "echo 100.00",
        "timeout": f'shift; echo "$@" >> {calls}',
    }.items():
        (tmp_path / name).write_text(f"#!/bin/sh\n{script}\n")
        (tmp_path / name).chmod(0o700)
    probe_file = tmp_path / "lium_sus"
    probe_file.write_text("left by an earlier run")
    script = module._SUSTAINED_SCRIPT.replace("/root/lium_sus", str(probe_file))
    out = subprocess.run(
        ["sh", "-c", script], env={"PATH": f"{tmp_path}:{os.environ['PATH']}"}, capture_output=True, text=True, check=True
    ).stdout
    assert not probe_file.exists() and module.parse_sustained(out).get("sustained_error") == error
    if error is None:
        seeks = [int(line.split("seek=")[1].split()[0]) for line in calls.read_text().splitlines()]
        assert len(seeks) * 64 == 16 * 1024 and max(seeks) + 64 == 1024
        assert module.parse_sustained(out)["sustained_bytes"] == 16 * GIB
