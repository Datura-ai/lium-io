"""A renter on a node listed at ~3 Gbps downloaded at 0.7-2 MB/s and the disk crawled, while the idle-node
download check never looks at a rented node."""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse, RentedPod
from services.task.checks import container_download_speed as download_module
from services.task.checks import rented_throughput as module
from services.task.checks.container_download_speed import CAP_BYTES
from services.task.checks.rented_throughput import (
    RentedThroughputCheck,
    _State,
    parse_busy,
    parse_disk,
    parse_during,
    pods_incomplete,
    slow_detail,
    throughput_command,
)
from services.task.messages import RentedThroughputMessages as Msg
from services.task.score_calculator import calculate_scores

from tests.helpers import build_services, build_state, default_executor, make_context
from tests.test_container_download_speed_check import (
    FAST,
    RENTALS,
    PYPI_ONLY_SLOW,
    SLOW,
    UP,
    Clock,
    FakeRedis,
    FleetRedis,
    FakeRunner,
    line,
)
from tests.test_partial_rental_split_scoring import _build_incentive, _make_job

EXECUTOR = default_executor()
pytestmark = pytest.mark.asyncio


def snaps(
    rx_bytes: int = 0,
    sectors: int = 0,
    tx_bytes: int = 0,
    counters: bool = True,
    during_rx: int = 0,
    during_sectors: int = 0,
    during_ios: int = 0,
    cover: bool = False,
    pod: bool = True,
    prov: str | None = None,
) -> str:
    """The docker root on nvme0n1, then two host snapshots 2 s apart: bytes received and sent on the NICs and sectors
    moved on nvme0n1 in between. counters=False: the host's NIC counters were not readable. Then one after the disk
    container (10 s; the probe's own 256 MiB and 4096 requests plus during_sectors/during_ios) and one after the fetch
    container (10 s; during_rx on top of the probe's own downloads). The rented pod (pid 4242) moved the during_*
    traffic itself in its own network namespace and cgroup; cover=True: the host moved it outside the pod (a
    provider's cover traffic), so the pod's counters stay still. pod=False: no pod counters readable. prov="cg:nt":
    the provenance of the processes in the pod's cgroup and netns (1 = all the container's, 0 = a foreign one,
    empty = unreadable); None: the older five-field format (provenance unreadable)."""

    def net(rx: int, tx: int) -> str:
        return f"rx={1000 + rx} tx={1000 + tx} " if counters else ""

    def p(rx: int = 0, moved: int = 0, ios: int = 0) -> str:
        if not pod:
            return ""
        if cover:
            rx = moved = ios = 0
        tail = "" if prov is None else f":{prov}"
        return f" pod=4242:{1000 + rx}:1000:{moved}:{ios}{tail},"

    own_sectors, own_rx = 256 * 2048, 2 * 16 * 1024 * 1024
    s2 = 500 + sectors + own_sectors + during_sectors
    n2 = 9 + 4096 + during_ios
    rx3 = rx_bytes + own_rx + during_rx
    in_disk = p(0, during_sectors * 512, during_ios)
    return (
        "lium_tp_device name=nvme0n1p2\nlium_tp_device name=nvme0n1\n"
        f"lium_tp t=100.0 {net(0, 0)}io=nvme0n1:500:9,sda:7:1,{p()}\n"
        f"lium_tp t=102.0 {net(rx_bytes, tx_bytes)}io=nvme0n1:{500 + sectors}:9,sda:7:1,{p()}\n"
        f"lium_tp t=112.0 {net(rx_bytes, tx_bytes)}io=nvme0n1:{s2}:{n2},sda:7:1,{in_disk}\n"
        f"lium_tp t=122.0 {net(rx3, tx_bytes)}io=nvme0n1:{s2}:{n2},sda:7:1,"
        f"{p(during_rx, during_sectors * 512, during_ios)}\n"
    )


def disk(mb: int = 256, secs: float = 0.5, rc: int = 0) -> str:
    return f"lium_disk bytes={mb * 1024 * 1024} start=10.0 end={10 + secs} rc={rc}\n"



async def test_a_standing_disk_verdict_never_reports_a_passing_write_as_the_failure():
    with flags() as clock:
        ctx, _ = make_ctx(SLOW_DISK, SLOW_DISK, BUSY_DISK)
        check = RentedThroughputCheck()
        await check.run(ctx)
        clock.now += 31 * 60
        await check.run(ctx)
        clock.now += 31 * 60
        slow = await check.run(ctx)
    assert slow.updates["rented_throughput_slow_detail"] == "disk"


GOOD = snaps() + disk() + FAST
SLOW_DISK = snaps() + disk(secs=30.0) + FAST  # 9 MB/s
SLOW_NET = snaps() + disk() + SLOW
# the renter is pulling 400 Mbps: a slow probe download is the shared link, not the host
BUSY_NET = snaps(rx_bytes=100_000_000) + disk() + SLOW
BUSY_UPLOAD = snaps(tx_bytes=100_000_000) + disk() + SLOW
NO_COUNTERS = snaps(counters=False) + disk() + SLOW
# the renter's loader keeps the disk busy; the network is healthy
BUSY_DISK = snaps(sectors=2_000_000) + disk() + FAST
NET_UNMEASURED = snaps(counters=False) + disk() + FAST


def rented(hotkey: str = "miner-hotkey", status: str | None = None) -> RentedExecutorsResponse:
    return RentedExecutorsResponse(
        executors={
            EXECUTOR.uuid: RentedExecutor(
                miner_hotkey=hotkey,
                executor_ip_address=EXECUTOR.address,
                executor_ip_port=str(EXECUTOR.port),
                pods=[RentedPod(pod_id="p1", container_name="pod_p1", status=status)],
            )
        }
    )


@contextmanager
def flags(*, read_pressure: bool = True, enforce_pressure: bool = False, reachable: bool = True, enforced: bool = True):
    fake = SimpleNamespace(
        RENTED_THROUGHPUT_CHECK_ENABLED=True,
        RENTED_THROUGHPUT_INTERVAL_HOURS=3.0,
        RENTED_THROUGHPUT_DISK_MIN_MB_PER_S=50.0,
        RENTED_THROUGHPUT_BUSY_MBPS=200.0,
        RENTED_THROUGHPUT_DISK_BUSY_MB_PER_S=200.0,
        CONTAINER_DOWNLOAD_SPEED_MIN_MBPS=10.0,
        CONTAINER_SPEED_FLEET_RULE_ENFORCED=enforced,
        CONTAINER_UPLOAD_SPEED_MIN_MBPS=10.0,
        CONTAINER_LONG_RTT_SINK="",
        DISK_PRESSURE_CHECK_ENABLED=read_pressure,
        DISK_PRESSURE_GATE_ENFORCEMENT_ENABLED=enforce_pressure,
    )
    clock = Clock()

    async def reaches(url):
        return reachable

    with (
        patch.object(module, "settings", fake),
        patch.object(download_module, "settings", fake),
        patch.object(module, "time", clock),
        patch.object(download_module, "time", clock),
        patch.object(download_module, "validator_reaches", reaches),
        patch.object(module, "phase_offset_seconds", lambda uuid: 3 * 3600),
    ):
        yield clock


def make_ctx(*answers: str, rented_data=None, redis=None):
    runner = FakeRunner(*answers)
    ctx = make_context(
        state=build_state(
            rented_data=rented() if rented_data is None else rented_data, sysbox_runtime=True
        ),
        runner=runner,
        services=build_services(redis=redis or FakeRedis()),
    )
    return ctx, runner


def test_defaults_enforce_with_a_kill_switch():
    fields = type(module.settings).model_fields
    assert fields["RENTED_THROUGHPUT_CHECK_ENABLED"].default is True
    assert fields["RENTED_THROUGHPUT_DISK_MIN_MB_PER_S"].default == 50.0
    assert RentedThroughputCheck.fatal is False


def test_command_samples_the_host_then_probes_disk_and_network_in_the_renter_runtime():
    cmd = throughput_command(True, ["pod_p1", "it's"])
    assert cmd.index("/proc/1/net/dev") < cmd.index("/usr/bin/docker run")
    # the rented pods' pid and id first, quoted: their own counters are read in every snapshot
    assert cmd.startswith(
        "pp=$(for c in pod_p1 'it'\"'\"'s'; do /usr/bin/docker inspect -f '{{.State.Pid}}/{{.Id}}'"
    )
    assert "pod=$(pods)" in cmd
    assert subprocess.run(["sh", "-n", "-c", cmd], capture_output=True).returncode == 0
    # host counters after the disk container and after the fetch container
    disk_run, fetch_run = cmd.split("/usr/bin/docker run")[1:]
    assert "dd if=/dev/zero" in disk_run and "; snap; " in disk_run and "wget" not in disk_run
    assert "wget" in fetch_run and fetch_run.endswith("; snap")
    assert cmd.index("DockerRootDir") < cmd.index("/proc/1/mountinfo") < cmd.index("lium_tp_device")
    assert "--runtime=sysbox-runc" in cmd and '--network "$net"' in cmd
    assert (
        "oflag=direct" in cmd
        and "conv=fsync" in cmd
        and "https://files.pythonhosted.org/packages/" in cmd
    )


def test_parse_disk_and_busy():
    assert parse_disk(disk(secs=1.0)).mb_per_s == pytest.approx(268.4, rel=1e-3)
    assert parse_disk(disk(mb=20, secs=60.0, rc=143)).mb_per_s == pytest.approx(
        0.35, rel=1e-2
    )  # timed out: slow
    assert parse_disk(disk(rc=1)).error == "write_failed"
    # O_DIRECT refused, the buffered retry is the reading
    assert parse_disk(disk(mb=0, rc=1) + disk(secs=2.0)).error is None
    assert parse_disk("").error == "no_output"
    rx, io = parse_busy(snaps(rx_bytes=50_000_000, sectors=2_000_000))
    assert rx == pytest.approx(200.0) and io == pytest.approx(512.0)
    assert parse_busy(snaps(rx_bytes=1, tx_bytes=50_000_000))[0] == pytest.approx(200.0)
    assert parse_busy(snaps(counters=False, sectors=2_000_000)) == (None, pytest.approx(512.0))
    assert parse_busy(snaps().replace("lium_tp_device name=nvme0n1\n", ""))[1] is None
    assert parse_busy("") == (None, None)
    # the old two-field io format still parses
    assert parse_busy(snaps(sectors=2_000_000).replace(":9,", ",").replace(":1,", ","))[
        1
    ] == pytest.approx(512.0)
    assert parse_during(snaps()) == (0.0, (0.0, 0.0))
    net, (mb, iops) = parse_during(
        snaps(during_rx=50_000_000, during_sectors=200_000, during_ios=1000)
    )
    # the pod's own counters only: no probe bytes to take out
    assert (
        net == pytest.approx(40.0) and mb == pytest.approx(10.24) and iops == pytest.approx(100.0)
    )
    # the same traffic made by the host outside the pod is not the renter's
    assert parse_during(
        snaps(during_rx=50_000_000, during_sectors=200_000, during_ios=1000, cover=True)
    ) == (0.0, (0.0, 0.0))
    two = "".join(ln + "\n" for ln in snaps().splitlines()[:4])  # no counters after the probe
    assert parse_during(two) == (None, (None, None))
    assert parse_during(snaps(pod=False)) == (None, (None, None))
    restarted = snaps().rsplit("pod=4242", 1)  # the pod restarted (a new pid) during the fetch
    assert parse_during("pod=4243".join(restarted))[0] is None


async def test_good_reading_passes():
    with flags():
        ctx, runner = make_ctx(GOOD)
        res = await RentedThroughputCheck().run(ctx)
    assert res.passed and res.event.reason_code == Msg.OK.reason and len(runner.commands) == 1


@pytest.mark.parametrize("resolved", [True, False])
@pytest.mark.parametrize("seconds", [0.5, 30])
@pytest.mark.parametrize("relevant", [0, 2_000_000])
@pytest.mark.parametrize("unrelated", [0, 2_000_000])
async def test_only_the_docker_root_disk_excuses_the_disk(resolved, seconds, relevant, unrelated):
    pod = " pod=4242:1000:1000:0:0,"  # the rented pod idle and readable throughout
    after = f"io=sda:{7 + relevant + 256 * 2048},nvme0n1:{500 + unrelated},{pod}\n"
    output = (
        ("lium_tp_device name=sda\n" if resolved else "")
        + f"lium_tp t=100 rx=1000 tx=1000 io=sda:7,nvme0n1:500,{pod}\n"
        f"lium_tp t=102 rx=1000 tx=1000 io=sda:{7 + relevant},nvme0n1:{500 + unrelated},{pod}\n"
        f"lium_tp t=140 rx=1000 tx=1000 {after}"
        f"lium_tp t=150 rx=1000 tx=1000 {after}" + disk(secs=seconds) + FAST
    )
    with flags():
        ctx, _ = make_ctx(output)
        _, net, disk_side = await RentedThroughputCheck()._measure_and_judge(ctx)
    assert net == "pass"
    # an unresolved docker root is never judged on another disk's traffic, and neither it nor a busy docker-root disk
    # is an outright excuse: a slow write is inconclusive (never a strike)
    slow = seconds == 30
    if not resolved or relevant:
        assert disk_side == ("inconclusive" if slow else "none")
    else:
        assert disk_side == ("fail" if slow else "pass")


@pytest.mark.parametrize(
    "answer, recovery",
    [
        (SLOW_DISK, GOOD),
        (SLOW_NET, GOOD),
        # the failed side passes while the other side is no verdict: the streak still ends
        (SLOW_NET, BUSY_DISK),
        (SLOW_DISK, NET_UNMEASURED),
    ],
)
async def test_two_slow_readings_zero_the_score_until_that_side_passes(answer, recovery):
    with flags() as clock:
        ctx, runner = make_ctx(answer, answer, recovery)
        check = RentedThroughputCheck()
        first = await check.run(ctx)
        assert first.passed and first.event.reason_code == Msg.SLOW_ONCE.reason
        clock.now += 31 * 60
        second = await check.run(ctx)
        assert not second.passed and second.event.reason_code == Msg.SLOW.reason
        assert second.updates["rented_throughput_passed"] is False
        assert "on that resource stayed under its busy threshold" in second.event.remediation
        clock.now += 60  # the finding stands between readings
        assert (await check.run(ctx)).passed is False and len(runner.commands) == 2
        clock.now += 31 * 60
        assert (await check.run(ctx)).passed is True


# a failure older than the window (the node was unrented for hours) counts with no later reading
async def test_a_failure_older_than_the_window_starts_no_streak():
    with flags() as clock:
        ctx, runner = make_ctx(SLOW_NET, SLOW_NET, SLOW_NET)
        check = RentedThroughputCheck()
        assert (await check.run(ctx)).event.reason_code == Msg.SLOW_ONCE.reason
        clock.now += module._window_seconds() + 60
        late = await check.run(ctx)
        assert late.passed and late.event.reason_code == Msg.SLOW_ONCE.reason and len(runner.commands) == 2
        clock.now += 31 * 60  # a retry on time still counts
        assert (await check.run(ctx)).event.reason_code == Msg.SLOW.reason


# fail, pass, fail on the normal cadence: two of the last three readings failed, so the side is SLOW
# (two-in-a-row never struck a node that alternated like this)
async def test_two_failures_in_the_last_three_readings_strike_with_a_pass_between():
    with flags() as clock:
        ctx, runner = make_ctx(SLOW_NET, GOOD, SLOW_NET)
        check = RentedThroughputCheck()
        assert (await check.run(ctx)).event.reason_code == Msg.SLOW_ONCE.reason
        clock.now += 31 * 60
        passed = await check.run(ctx)
        # the fail is still in the window, but this reading passed: it says so (review at 0be9e973)
        assert passed.passed and passed.event.reason_code == Msg.OK.reason
        clock.now += 3 * 3600 + 60
        third = await check.run(ctx)
        assert not third.passed and third.event.reason_code == Msg.SLOW.reason and len(runner.commands) == 3


# healthy control: one early fail, then passes, then one lone fail later is not two of the last three
async def test_a_lone_failure_after_passes_does_not_strike():
    with flags() as clock:
        ctx, runner = make_ctx(SLOW_NET, GOOD, GOOD, SLOW_NET)
        check = RentedThroughputCheck()
        await check.run(ctx)
        clock.now += 31 * 60
        for _ in range(2):
            assert (await check.run(ctx)).passed
            clock.now += 3 * 3600 + 60
        last = await check.run(ctx)
        assert last.passed and last.event.reason_code == Msg.SLOW_ONCE.reason and len(runner.commands) == 4


# a confirmed SLOW does not expire when later cycles are too short to measure: only a passing reading clears it
async def test_a_standing_slow_verdict_does_not_expire_with_time():
    with flags() as clock:
        ctx, runner = make_ctx(SLOW_NET, SLOW_NET)
        check = RentedThroughputCheck()
        await check.run(ctx)
        clock.now += 31 * 60
        assert (await check.run(ctx)).event.reason_code == Msg.SLOW.reason
        clock.now += 2 * 3600
        with patch.object(module, "task_seconds_left", lambda ctx: 0):
            late = await check.run(ctx)
        assert not late.passed and late.event.reason_code == Msg.SLOW.reason and len(runner.commands) == 2


# a lone strike keeps its 30-min retry: the overdue reading runs (the strike expires only past the window, 450 min with
# the 3 h interval) and late cycles still count toward NOT_RUN
@pytest.mark.parametrize("gap_minutes, reason", [(89, Msg.SLOW.reason), (300, Msg.SLOW.reason), (451, Msg.SLOW_ONCE.reason)])
async def test_an_overdue_retry_still_measures_and_expires_the_strike_only_then(gap_minutes, reason):
    with flags() as clock:
        ctx, runner = make_ctx(SLOW_NET, SLOW_NET)
        check = RentedThroughputCheck()
        await check.run(ctx)
        clock.now += gap_minutes * 60
        late = ctx.model_copy(update={"started_at_monotonic": ctx.started_at_monotonic - 650})
        for skips in range(1, module.LATE_SKIPS_BEFORE_VERDICT):
            assert (await check.run(late)).event.reason_code == Msg.SKIPPED.reason
            assert stored(ctx)["late_skips"] == skips
        assert (await check.run(late)).event.reason_code == Msg.NOT_RUN.reason
        assert (await check.run(ctx)).event.reason_code == reason and len(runner.commands) == 2


SLOW_BOTH = snaps() + disk(secs=30.0) + SLOW


# each side's lone strike expires on its own; a confirmed side's streak stays (net, disk counts after the reading)
@pytest.mark.parametrize(
    "before, after, counts, reason",
    [
        ([SLOW_NET, SLOW_BOTH], SLOW_DISK, (0, 1), Msg.SLOW_ONCE.reason),  # stale disk strike gone, net passed
        ([SLOW_DISK, SLOW_BOTH], SLOW_NET, (1, 0), Msg.SLOW_ONCE.reason),  # stale net strike gone, disk passed
        ([SLOW_NET, SLOW_BOTH], SLOW_BOTH, (3, 1), Msg.SLOW.reason),  # confirmed net kept, disk restarts
        ([SLOW_DISK, SLOW_BOTH], SLOW_BOTH, (1, 3), Msg.SLOW.reason),  # confirmed disk kept, net restarts
        ([SLOW_BOTH], SLOW_BOTH, (1, 1), Msg.SLOW_ONCE.reason),
    ],
    ids=["stale-disk", "stale-net", "confirmed-net", "confirmed-disk", "both-stale"],
)
async def test_stale_strikes_expire_per_side(before, after, counts, reason):
    with flags() as clock:
        ctx, _ = make_ctx(*before, after)
        check = RentedThroughputCheck()
        for _ in before:
            await check.run(ctx)
            clock.now += 31 * 60
        clock.now += module._window_seconds()
        assert (await check.run(ctx)).event.reason_code == reason
        assert (stored(ctx)["net_failures"], stored(ctx)["disk_strikes"]) == counts
        assert stored(ctx)["failures_in_a_row"] == max(counts)


# a disk streak saved before the field was renamed still counts; the old name is never written again, so code that
# reads only it (a revert to before the loop/dm root was measured) starts its disk streak over
async def test_the_disk_streak_reads_the_old_field_and_saves_only_the_new_one():
    with flags() as clock:
        ctx, _ = make_ctx(SLOW_DISK)
        # one disk strike, its retry due (RETRY_SECONDS) and still in a row (STREAK_GAP_SECONDS)
        old = {"at": clock.now - 31 * 60, "failures_in_a_row": 1, "net_failures": 0, "disk_failures": 1, "reading": {}}
        ctx.services.redis.store[f"rented_throughput:{ctx.executor.uuid}"] = json.dumps(old)
        assert (await RentedThroughputCheck().run(ctx)).event.reason_code == Msg.SLOW.reason
        assert stored(ctx)["disk_strikes"] == 2 and "disk_failures" not in stored(ctx)


# the host NICs busy either way (inconclusive), or their counters unreadable (no verdict): no strike, the streak stays
@pytest.mark.parametrize("busy", [BUSY_NET, BUSY_UPLOAD, NO_COUNTERS])
async def test_a_busy_renter_is_no_verdict_and_keeps_the_streak(busy):
    with flags() as clock:
        ctx, runner = make_ctx(SLOW_NET, busy, SLOW_NET)
        check = RentedThroughputCheck()
        await check.run(ctx)
        clock.now += 31 * 60
        busy = await check.run(ctx)
        assert busy.passed and busy.event.reason_code == Msg.UNMEASURED.reason  # no verdict, not "slow once"
        clock.now += 31 * 60
        assert (await check.run(ctx)).passed is False


# The renter starts loading the disk or the link only after the 2 s window, while the probe measures it: inconclusive,
# so one or two such readings are never a strike. Idle during the probe, the same slow reading fails.
@pytest.mark.parametrize(
    "answer, side",
    [
        (
            snaps(during_sectors=2_000_000) + disk(secs=30.0) + FAST,
            "disk",
        ),  # 100 MB/s of renter writes
        (snaps(during_ios=500) + disk(secs=30.0) + FAST, "disk"),  # 50 random requests/s, few bytes
        (snaps(during_rx=40_000_000) + disk() + SLOW, "net"),  # ~29 Mbps of renter downloads
    ],
    ids=["disk_bytes", "disk_requests", "network"],
)
async def test_renter_load_during_the_probe_is_inconclusive(answer, side):
    with flags():
        ctx, _ = make_ctx(answer)
        reading, net, disk_side = await RentedThroughputCheck()._measure_and_judge(ctx)
    assert (net == "inconclusive") is (side in ("net", "both"))
    assert (disk_side == "inconclusive") is (side in ("disk", "both"))
    assert "during_disk_iops" in reading
    with flags() as clock:
        ctx, _ = make_ctx(answer, answer)
        check = RentedThroughputCheck()
        for _ in range(2):
            assert (await check.run(ctx)).passed
            clock.now += 31 * 60
    with flags():
        _, net, disk_side = await RentedThroughputCheck()._measure_and_judge(make_ctx(SLOW_DISK)[0])
        assert disk_side == "fail"
        _, net, disk_side = await RentedThroughputCheck()._measure_and_judge(make_ctx(SLOW_NET)[0])
        assert net == "fail"


# A provider's cover traffic (the same load made by the host outside the rented pod) never excuses a slow side: the
# failure stands.
@pytest.mark.parametrize(
    "answer",
    [
        snaps(during_sectors=2_000_000, cover=True) + disk(secs=30.0) + SLOW,
        snaps(during_ios=500, cover=True) + disk(secs=30.0) + SLOW,
        snaps(during_rx=40_000_000, cover=True) + disk(secs=30.0) + SLOW,
    ],
    ids=[
        "host_disk_bytes",
        "host_disk_requests",
        "host_network",
    ],
)
async def test_cover_traffic_outside_the_pod_does_not_excuse_a_slow_node(answer):
    with flags():
        _, net, disk_side = await RentedThroughputCheck()._measure_and_judge(make_ctx(answer)[0])
    assert (net, disk_side) == ("fail", "fail")
    with flags() as clock:
        ctx, _ = make_ctx(answer, answer)
        check = RentedThroughputCheck()
        await check.run(ctx)
        clock.now += 31 * 60
        assert (await check.run(ctx)).passed is False


# Pod A moves renter traffic on both sides while pod B's cgroup goes unreadable and B then restarts (a new pid): A's
# readings still count, so both slow sides are inconclusive rather than failing.
async def test_a_busy_pod_still_excuses_when_another_pod_restarts():
    lines = snaps(during_rx=40_000_000, during_sectors=2_000_000).splitlines()
    b = ["5151:1:1:1:1,", "5151:1:1:1:1,", "5151:1:1::,", "5152:1:1:1:1,"]
    answer = (
        "\n".join(lines[:2] + [ln.replace(" pod=", f" pod={x}") for ln, x in zip(lines[2:], b)])
        + "\n"
    )
    answer += disk(secs=30.0) + SLOW
    assert parse_during(answer)[0] == pytest.approx(32.0)
    with flags():
        _, net, disk_side = await RentedThroughputCheck()._measure_and_judge(make_ctx(answer)[0])
    assert (net, disk_side) == ("inconclusive", "inconclusive")


async def never_strikes(answer: str, readings: int = 5) -> None:
    with flags() as clock:
        ctx, _ = make_ctx(*[answer] * readings)
        check = RentedThroughputCheck()
        for _ in range(readings):
            assert (await check.run(ctx)).passed
            assert stored(ctx)["failures_in_a_row"] == 0
            clock.now += 31 * 60


# Owner decision: IO that cannot be attributed never fails a node. Pod IO whose provenance cannot be read (who was in
# the pod's cgroup or netns) is inconclusive: no strike, however many probes in a row.
@pytest.mark.parametrize(
    "answer",
    [
        snaps(during_ios=200)
        + disk(secs=30.0)
        + FAST,  # 20 tiny requests/s charged to the pod cgroup
        snaps(during_rx=40_000_000) + disk() + SLOW,  # ~32 Mbps charged to the pod netns
        snaps(during_ios=200, prov=":") + disk(secs=30.0) + FAST,  # provenance fields empty
        snaps(during_rx=40_000_000, prov=":") + disk() + SLOW,
    ],
    ids=["cgroup_io", "netns_io", "cgroup_provenance_unreadable", "netns_provenance_unreadable"],
)
async def test_unattributed_pod_io_never_strikes(answer):
    await never_strikes(answer)


# Load on the host NICs or the docker-root disk in the 2 s before the probe (whoever made it), host NIC counters not
# readable, docker root devices unresolved, lium-rentals not inspectable so the probe falls back to the default bridge,
# a fetch container that never reports, a disk write that fails or reports nothing, no output at all (an SSH timeout):
# nothing attributable to the host was measured, so inconclusive and never a strike, however many in a row.
@pytest.mark.parametrize(
    "answer",
    [
        snaps(rx_bytes=100_000_000) + disk() + SLOW,  # 400 Mbps on the host NICs
        snaps(sectors=2_000_000) + disk(secs=30.0) + FAST,  # 512 MB/s on the docker-root disk
        snaps(counters=False) + disk() + SLOW,  # host NIC counters unreadable
        snaps().replace("lium_tp_device name=nvme0n1p2\nlium_tp_device name=nvme0n1\n", "")
        + disk(secs=30.0)
        + FAST,  # docker root devices unresolved
        SLOW_NET.replace(
            "lium_dl_net name=lium-rentals", "lium_dl_net name=bridge"
        ),  # bridge fallback
        snaps() + disk() + RENTALS,  # the fetch container did not start: no endpoint line
        snaps() + disk(rc=1) + FAST,  # the disk write failed
        snaps() + FAST,  # the disk container reported nothing
        "",  # the whole command timed out: no helper output
        # the renter saturates the disk until the write times out unreported, with its own pod IO over DURING_DISK_*
        snaps(during_ios=500, prov="1:1") + FAST,
    ],
    ids=[
        "busy_nics",
        "busy_disk",
        "no_host_counters",
        "docker_root_unresolved",
        "bridge_fallback",
        "fetch_container_not_started",
        "disk_write_failed",
        "disk_no_output",
        "no_output",
        "renter_saturates_disk_past_timeout",
    ],
)
async def test_unmeasured_or_unattributable_never_strikes(answer):
    await never_strikes(answer)


# What the validator cannot tell apart from the endpoint's own fault stays no verdict, uncapped: an HTTP error, or an
# endpoint the validator cannot reach either.
async def test_validator_side_fetch_errors_stay_no_verdict():
    http_error = RENTALS + line("pypi", 0, 0.1, 1, "wget: server returned error: HTTP/1.1 503") + UP
    http_error += line("hf", CAP_BYTES, 1.0, 0)
    with flags():
        ctx = make_ctx(snaps() + disk() + http_error)[0]
        _, net, _ = await RentedThroughputCheck()._measure_and_judge(ctx)
    assert net == "none"


# an upload the receiver refuses (HTTP 429) measured nothing: no verdict, never a pass
async def test_an_upload_the_receiver_refuses_is_no_verdict():
    refused = RENTALS + line("pypi", CAP_BYTES, 1.0, 0) + line("hf", CAP_BYTES, 1.0, 0)
    refused += line("cf_up", 0, 0.1, 1, "wget: server returned error: HTTP/1.1 429 Too Many Requests")
    with flags():
        ctx = make_ctx(snaps() + disk() + refused)[0]
        _, net, _ = await RentedThroughputCheck()._measure_and_judge(ctx)
    assert net == "none"


# DAH-6887: an upload refused reading after reading holds a network strike only for a bounded number of readings
async def test_an_upload_the_receiver_keeps_refusing_ends_the_network_streak_after_the_cap():
    refused = RENTALS + line("pypi", CAP_BYTES, 1.0, 0) + line("hf", CAP_BYTES, 1.0, 0)
    refused += line("cf_up", 0, 0.1, 1, "wget: server returned error: HTTP/1.1 429 Too Many Requests")
    held = module.UPLOAD_HTTP_ERROR_READINGS_HELD
    with flags() as clock:
        ctx, _ = make_ctx(snaps() + disk() + SLOW, *[snaps() + disk() + refused] * (held + 1))
        check = RentedThroughputCheck()
        await check.run(ctx)
        assert stored(ctx)["net_failures"] == 1
        for n in range(1, held + 1):
            clock.now += 31 * 60
            await check.run(ctx)
            assert (stored(ctx)["net_failures"], stored(ctx)["reading"]["upload_http_errors_in_a_row"]) == (1, n)
        clock.now += 31 * 60
        last = await check.run(ctx)
    # the pass ends the hold; the earlier fail stays in the window, one short of a verdict
    assert stored(ctx)["net_failures"] == 1 and last.passed
    assert stored(ctx)["reading"]["network_verdict"] == "pass"


# record-only, the rented reading sends no upload and keeps the cycle budget it had without one (lio#2411)
@pytest.mark.parametrize("enforced", [True, False])
async def test_the_rented_upload_and_its_time_come_only_with_the_enforced_rule(enforced):
    downloads = RENTALS + line("pypi", CAP_BYTES, 1.0, 0) + line("hf", CAP_BYTES, 1.0, 0)
    with flags(enforced=enforced):
        ctx = make_ctx(snaps() + disk() + downloads)[0]
        _, net, _ = await RentedThroughputCheck()._measure_and_judge(ctx)
        assert module.min_task_seconds_left() == module.MIN_TASK_SECONDS_LEFT + (module.UPLOAD_SECONDS if enforced else 0)
        command = throughput_command(False, ["c"])
    assert ("upl cf_up" in command) is enforced
    # DAH-7387: the rented reading runs the idle check's own path read, never a measurement of its own
    assert "ping -q -c 50 -i 0.2 1.1.1.1" in command
    # enforced, the missing upload line is a probe that died early; record-only nothing was asked of it
    assert net == ("inconclusive" if enforced else "pass")


async def test_the_rented_reading_records_the_path_read():
    downloads = RENTALS + line("pypi", CAP_BYTES, 1.0, 0) + line("hf", CAP_BYTES, 1.0, 0) + UP
    path = "lium_path_loss target=1.1.1.1 50 packets transmitted, 40 packets received, 20% packet loss\n"
    with flags():
        ctx = make_ctx(snaps() + disk() + downloads + path)[0]
        reading, _, _ = await RentedThroughputCheck()._measure_and_judge(ctx)
    assert reading["path"]["loss"][0]["loss_pct"] == 20.0 and reading["path"]["long_rtt_upload"] is None


# DAH-7387 review: the record-only path read never turns a due reading into a late skip; with only the reading's own
# budget left the reading runs without it
@pytest.mark.parametrize("extra, with_path", [(1, False), (download_module.path_seconds(), True)])
async def test_the_path_read_runs_only_when_the_cycle_has_its_seconds_too(extra, with_path):
    with flags():
        ctx, runner = make_ctx(GOOD)
        with patch.object(module, "task_seconds_left", lambda ctx: module.min_task_seconds_left() + extra):
            result = await RentedThroughputCheck().run(ctx)
    assert result.passed and len(runner.commands) == 1 and stored(ctx)["late_skips"] == 0
    assert ("ping -q -c 50" in runner.commands[0]) is with_path
    assert (stored(ctx)["reading"]["path"] is not None) is with_path


# DAH-7387 review: the network side's counters end when the fetches end, not after the path read's pings and flow
def test_the_network_snapshot_is_taken_when_the_fetches_end():
    out = subprocess.run(
        [
            "sh",
            "-c",
            "snap() { echo SNAP; }; printf 'a\\nlium_path_begin\\nloss\\nlium_path_long bytes=1\\nlast' "
            + module.SNAP_AT_PATH,
        ],
        capture_output=True,
        text=True,
    ).stdout
    assert out.splitlines() == ["a", "lium_path_begin", "SNAP", "loss", "lium_path_long bytes=1", "SNAP", "last"]
    cmd = throughput_command(True, ["c"])
    fetch_run = cmd.split("/usr/bin/docker run")[2]
    assert fetch_run.index("; wait;") > fetch_run.index('echo "lium_path_begin"') and module.SNAP_AT_PATH in fetch_run
    assert module.SNAP_AT_PATH not in throughput_command(True, ["c"], path=False)
    assert subprocess.run(["sh", "-n", "-c", cmd], capture_output=True).returncode == 0


# a fetch cut mid-transfer (BusyBox wget's premature-EOF exit 1) is the node's when the validator reaches the endpoint
@pytest.mark.parametrize("reachable, verdict", [(True, "fail"), (False, "none")])
async def test_a_cut_fetch_fails_only_when_the_validator_reaches_it(reachable, verdict):
    cut = RENTALS + line("pypi", 1024, 0.2, 1, "wget: connection closed prematurely") + UP
    cut += line("hf", CAP_BYTES, 1.0, 0)
    with flags(reachable=reachable):
        ctx = make_ctx(snaps() + disk() + cut)[0]
        _, net, _ = await RentedThroughputCheck()._measure_and_judge(ctx)
    assert net == verdict


# Owner decision (#lium-io, 26 Oct 16:23Z): a renter keeping the disk or link busy gets no verdict, never SLOW. Pod IO
# from only the container's own processes is renter load: no verdict, uncapped, however many probes in a row.
@pytest.mark.parametrize(
    "answer",
    [
        snaps(during_ios=500, prov="1:1") + disk(secs=30.0) + FAST,
        snaps(during_rx=40_000_000, prov="1:1") + disk() + SLOW,
    ],
    ids=["disk", "network"],
)
async def test_renter_io_from_the_containers_own_processes_never_strikes(answer):
    with flags() as clock:
        ctx, _ = make_ctx(*[answer] * 4)
        check = RentedThroughputCheck()
        for _ in range(4):
            assert (await check.run(ctx)).passed
            assert stored(ctx)["failures_in_a_row"] == 0
            clock.now += 3 * 3600 + 60


# A host process attached to the pod's cgroup or netns makes the pod IO the provider's: no excuse, the slow side fails.
@pytest.mark.parametrize(
    "answer, side",
    [
        (snaps(during_ios=500, prov="0:1") + disk(secs=30.0) + FAST, "disk"),
        (snaps(during_rx=40_000_000, prov="1:0") + disk() + SLOW, "net"),
    ],
    ids=["cgroup_helper", "netns_helper"],
)
async def test_a_host_helper_in_the_pods_cgroup_or_netns_is_a_failure(answer, side):
    with flags():
        _, net, disk_side = await RentedThroughputCheck()._measure_and_judge(make_ctx(answer)[0])
    assert {"net": net, "disk": disk_side}[side] == "fail"
    with flags() as clock:
        ctx, _ = make_ctx(answer, answer)
        check = RentedThroughputCheck()
        await check.run(ctx)
        clock.now += 31 * 60
        assert (await check.run(ctx)).passed is False


def with_pod(answer: str, entry: str) -> str:
    """Another rented pod listed before 4242, the same entry in every snapshot."""
    return answer.replace(" pod=", f" pod={entry}")


# Unsure measurement prerequisites keep a slow side inconclusive even when a pod holds a foreign process.
@pytest.mark.parametrize(
    "answer, side",
    [
        (snaps(counters=False, during_rx=40_000_000, prov="1:0") + disk() + SLOW, "net"),
        (
            (snaps(during_rx=40_000_000, prov="1:0") + disk() + SLOW).replace(
                "lium_dl_net name=lium-rentals", "lium_dl_net name=bridge"
            ),
            "net",
        ),
        (
            snaps(during_ios=500, prov="0:1").replace(
                "lium_tp_device name=nvme0n1p2\nlium_tp_device name=nvme0n1\n", ""
            )
            + disk(secs=30.0)
            + FAST,
            "disk",
        ),
    ],
    ids=["no_host_counters", "bridge_fallback", "docker_root_unresolved"],
)
async def test_unsure_measurement_wins_over_a_foreign_process(answer, side):
    with flags():
        _, net, disk_side = await RentedThroughputCheck()._measure_and_judge(make_ctx(answer)[0])
    assert {"net": net, "disk": disk_side}[side] == "inconclusive"


# Each pod is judged on its own: a foreign process in an idle pod does not void another pod's renter load.
@pytest.mark.parametrize(
    "answer, side",
    [
        (snaps(during_ios=200, prov="1:1") + disk(secs=30.0) + FAST, "disk"),
        (snaps(during_rx=40_000_000, prov="1:1") + disk() + SLOW, "net"),
    ],
    ids=["disk", "network"],
)
async def test_a_foreign_process_in_another_pod_does_not_void_renter_load(answer, side):
    answer = with_pod(answer, "5151:1:1:1:1:0:0,")
    with flags():
        _, net, disk_side = await RentedThroughputCheck()._measure_and_judge(make_ctx(answer)[0])
    assert {"net": net, "disk": disk_side}[side] == "none"


# Renter traffic excuses a slow probe only when the two together reach the floor: then the link carried the floor and
# the shortfall is the shared link. A collapsed link with a trickle of renter traffic is judged, whatever the trickle's
# provenance; a renter moving hundreds of Mbps beside a near-zero probe stays no verdict.
@pytest.mark.parametrize(
    "answer, verdict",
    [
        (snaps(during_rx=7_000_000, prov="1:1") + disk() + SLOW, "fail"),  # trickle plus probe stays under the floor
        (snaps(during_rx=7_000_000) + disk() + SLOW, "fail"),  # same trickle, provenance unreadable
        (snaps(during_rx=430_000_000, prov="1:1") + disk() + SLOW, "none"),  # a busy renter beside the probe
        (GOOD, "pass"),
        # every download slow: the best one plus the renter's traffic is what the link carried
        (
            snaps(during_rx=7_000_000, prov="1:1")
            + disk()
            + RENTALS
            + line("pypi", 1_800_000, 30.0, 143)
            + line("hf", 16 * 1024 * 1024, 14.9, 0)
            + UP,
            "none",
        ),
    ],
    ids=["trickle_own", "trickle_unattributed", "busy_renter", "healthy", "mixed_downloads"],
)
async def test_renter_traffic_excuses_a_slow_probe_only_when_it_explains_the_shortfall(answer, verdict):
    with flags():
        _, net, _ = await RentedThroughputCheck()._measure_and_judge(make_ctx(answer)[0])
    assert net == verdict


# A transitional pod's readable counters never stand in for a running pod whose container could not be read.
async def test_a_transitional_pod_does_not_mask_a_running_pods_missing_counters():
    answer = with_pod(snaps() + disk(secs=30.0) + SLOW, "1/0::::::,")
    assert pods_incomplete(answer, 1) == (True, True)
    data = rented()
    data.executors[EXECUTOR.uuid].pods.insert(
        0, RentedPod(pod_id="p0", container_name="pod_p0", status="REBOOT_PENDING")
    )
    with flags():
        ctx, runner = make_ctx(answer, rented_data=data)
        _, net, disk_side = await RentedThroughputCheck()._measure_and_judge(ctx)
    assert (net, disk_side) == ("inconclusive", "inconclusive")
    assert "for c in pod_p1 pod_p0;" in runner.commands[0] and "|| echo 0/-" in runner.commands[0]


def stopped_pod(answer_tail: str) -> str:
    """The rented pod (4242) readable when each side began, unreadable at its end (stopped or restarted mid-probe)."""
    lines = snaps().splitlines()
    lines[4] = re.sub(r" pod=4242:(\d+):(\d+):\d*:\d*,", r" pod=4242:\1:\2::,", lines[4])
    lines[5] = re.sub(r" pod=4242:[^,]*,", " pod=4242::::,", lines[5])
    return "\n".join(lines) + "\n" + answer_tail


STOPPED = stopped_pod(disk(secs=30.0) + SLOW)


def stored(ctx) -> dict:
    return json.loads(ctx.services.redis.store[f"rented_throughput:{EXECUTOR.uuid}"])


# Incomplete pod counters are no evidence of renter IO (the provider can make them incomplete) and no proof of a slow
# node: the slow sides are inconclusive, neither excused nor failed.
@pytest.mark.parametrize(
    "answer",
    [
        STOPPED,
        snaps(pod=False) + disk(secs=30.0) + SLOW,
        "".join(ln + "\n" for ln in snaps().splitlines()[:4]) + disk(secs=30.0) + SLOW,
    ],
    ids=["stopped_mid_probe", "never_readable", "no_snapshot_after"],
)
async def test_incomplete_pod_counters_are_inconclusive(answer):
    with flags():
        _, net, disk_side = await RentedThroughputCheck()._measure_and_judge(make_ctx(answer)[0])
    assert (net, disk_side) == ("inconclusive", "inconclusive")


async def test_pods_incomplete():
    assert pods_incomplete(STOPPED, 1) == (True, True)
    assert pods_incomplete(snaps(), 1) == (False, False)
    assert pods_incomplete(snaps(pod=False), 1) == (True, True)
    # a second rented pod never readable while the first is readable and idle: still incomplete
    assert pods_incomplete(snaps(), 2) == (True, True)
    with flags():
        # incomplete counters do not turn a passing side inconclusive
        _, net, disk_side = await RentedThroughputCheck()._measure_and_judge(
            make_ctx(stopped_pod(disk() + FAST))[0]
        )
        assert (net, disk_side) == ("pass", "pass")


async def test_one_inconclusive_reading_is_no_strike_and_is_reprobed_soon():
    with flags() as clock:
        ctx, _ = make_ctx(STOPPED)
        result = await RentedThroughputCheck().run(ctx)
        assert result.passed
        state = stored(ctx)
        assert state["failures_in_a_row"] == 0 and state["measured"] is False
        clock.now += 31 * 60  # re-probed after RETRY_SECONDS, not the 3 h interval
        await RentedThroughputCheck().run(ctx)
        assert stored(ctx)["at"] == clock.now


# Inconclusive readings neither strike nor clear: a slow node's streak stays, and the next failing reading zeroes it.
async def test_inconclusive_readings_keep_the_streak():
    with flags() as clock:
        ctx, _ = make_ctx(SLOW_NET, *[STOPPED] * 4, SLOW_NET)
        check = RentedThroughputCheck()
        for _ in range(5):
            assert (await check.run(ctx)).passed
            assert stored(ctx)["failures_in_a_row"] == 1
            clock.now += 31 * 60
        assert (await check.run(ctx)).passed is False


# The container restarts mid-probe: its cgroup is recreated with lower counters under the same pid key. A reset counter
# is unknown IO, not zero: the slow side is inconclusive, not a failure.
async def test_a_reset_pod_counter_is_incomplete_not_idle():
    lines = snaps().splitlines()
    lines[4] = re.sub(r" pod=4242:(\d+):(\d+):\d*:\d*,", r" pod=4242:\1:\2:0:0,", lines[4])
    lines[3] = lines[3].replace(" pod=4242:1000:1000:0:0,", " pod=4242:1000:1000:5000:50,")
    answer = "\n".join(lines) + "\n" + disk(secs=30.0) + FAST
    assert pods_incomplete(answer, 1) == (False, True)
    with flags():
        _, _, disk_side = await RentedThroughputCheck()._measure_and_judge(make_ctx(answer)[0])
    assert disk_side == "inconclusive"


# Every rented pod's container is read, whatever its backend status: a running rental reported in transition still
# has its IO attributed to the renter.
async def test_every_rented_pod_is_attributed():
    data = rented()
    data.executors[EXECUTOR.uuid].pods.append(
        RentedPod(pod_id="p2", container_name="pod_p2", status="RESTARTING")
    )
    with flags():
        ctx, runner = make_ctx(GOOD, rented_data=data)
        await RentedThroughputCheck()._measure_and_judge(ctx)
    assert "for c in pod_p1 pod_p2;" in runner.commands[0]


def test_pod_counters_come_from_the_pods_netns_and_cgroup(tmp_path):
    (tmp_path / "net").mkdir()
    (tmp_path / "net" / "dev").write_text(
        "Inter-|   Receive\n face |bytes\n"
        "    lo: 9 0 0 0 0 0 0 0 9 0 0 0 0 0 0 0\n"
        "  eth0: 1000 0 0 0 0 0 0 0 60 0 0 0 0 0 0 0\n"
    )
    scope = tmp_path / "cg" / "system.slice" / "docker-abc.scope"
    scope.mkdir(parents=True)
    (scope / "io.stat").write_text(
        "259:0 rbytes=100 wbytes=200 rios=3 wios=4 dbytes=0 dios=0\n8:0 rbytes=0 wbytes=0 rios=0 wios=0\n"
    )
    (scope / "cgroup.procs").write_text("")  # no process left in it: nothing foreign
    script = (
        module._SNAPSHOT.replace("[ /proc/1/root/ -ef / ] && return; ", "")
        .replace("[ /proc/$p/ns/net -ef /proc/1/ns/net ] || ", "")
        .replace("/proc/$p/net/dev", f"{tmp_path}/net/dev")
        # the pods' netns is a fixture path too: PIDs 4242/4343 are real on the runner and may sit in a container's netns
        .replace("[ -e /proc/$p/ns/net ]", f"[ -e {tmp_path}/ns/net ]")
        .replace("/proc/1/root/sys/fs/cgroup", f"{tmp_path}/cg")
        .split("snap() {")[0]
    )
    assert f"[ -e {tmp_path}/ns/net ]" in script  # the stub took: a renamed check would silently read the runner's /proc again
    out = subprocess.run(
        ["sh", "-c", f"pp='4242/abc 4343/gone'; {script} pods"],
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout
    # the second pod's cgroup is gone: its disk counters and provenance are empty (unreadable), never zero; no netns
    # here, so no network provenance either
    assert out.splitlines()[-1] == "1/4242:1000:60:300:7:1:,2/4343:1000:60::::,", out


# F-1998: a docker root on a loop image resolves to the loop device alone (sysfs links no backing disk); the busy
# snapshot read only sd/nvme/vd/xvd/md names, so it had no counters there and the disk was never measured
@pytest.mark.parametrize("dv", ["loop4", "dm-0 nvme0n1"])
def test_busy_snapshot_reads_the_resolved_docker_root_devices(tmp_path, dv):
    first, second = tmp_path / "ds", tmp_path / "ds2"
    line = " 7 4 loop4 10 0 {} 0 10 0 {} 0 0 {} 0\n 252 0 dm-0 1 0 {} 0 1 0 {} 0 0 {} 0\n 259 0 nvme0n1 1 0 7 0 1 0 7 0 0 5 0\n"
    first.write_text(line.format(500, 500, 100, 500, 500, 100))
    second.write_text(line.format(500, 500 + 2_000_000, 900, 500, 500 + 2_000_000, 900))
    script = (
        module._COUNTER_SNAPSHOTS.replace("/proc/diskstats", str(first))
        .replace("[ /proc/1/root/ -ef / ] ||", "")
        .replace(f"sleep {module.BUSY_WINDOW_SECONDS}; ", f"cp {second} {first}; ")
    )
    out = subprocess.run(["sh", "-c", f'dv="{dv}"; {script}'], capture_output=True, text=True, timeout=30).stdout
    # exactly the resolved devices are printed, never every diskstats row (parse_busy's own filter would hide that)
    names = [sorted(e.split(":")[0] for e in ln.split("io=")[1].split()[0].split(",") if e) for ln in out.splitlines() if "io=" in ln]
    assert names == [sorted(dv.split())] * 2, out
    devices = "".join(f"lium_tp_device name={d}\n" for d in dv.split())
    # 2,000,000 sectors in the snapshots' own window: an idle nvme0n1 next to it never stands in for the busy device
    busy = parse_busy(devices + out)[1]
    assert busy is not None and busy > 0, out


# own(): a process is the container's when it descends from the init; a host process attached to the cgroup is not,
# even in the init's PID namespace (pid 1 shares this test's namespace). This shell plays the container init.
def test_provenance_tells_the_containers_processes_from_a_host_helper(tmp_path):
    script = module._SNAPSHOT.split("pods() {")[0]
    cmd = (
        f"{script} p=$$; sleep 30 & child=$!; "
        'echo "$child" | prov; printf "%s\n%s\n" "$child" 1 | prov; echo 999999999 | prov; '
        "own 1; echo $?; (p=999999999; own $child; echo $?); kill $child"
    )
    out = subprocess.run(["sh", "-c", cmd], capture_output=True, text=True, timeout=30).stdout
    # the child is the container's; pid 1 (a host process) is foreign; a PID gone mid-read is unreadable (empty),
    # never the container's own; the init itself gone (the container restarted) is unreadable too, never foreign
    assert out.splitlines()[-5:] == ["1", "0", "", "1", "2"], out


async def test_idle_foreign_or_stopped_rentals_are_left_alone():
    for rented_data in (
        RentedExecutorsResponse(executors={}),
        rented(hotkey="other"),
        rented(status="STOPPED"),
    ):
        with flags():
            ctx, runner = make_ctx(rented_data=rented_data)
            res = await RentedThroughputCheck().run(ctx)
        assert res.passed and not runner.commands and res.event.reason_code == Msg.SKIPPED.reason


# A download over the default bridge (lium-rentals not inspectable) did not measure the renter's path: a slow one is
# inconclusive, a fast one no verdict, so it neither strikes at once nor clears a failure established on lium-rentals;
# only a fast lium-rentals reading recovers.
@pytest.mark.parametrize("network", ["lium-rentals", "bridge"])
@pytest.mark.parametrize("fast", [True, False])
async def test_only_a_reading_on_the_rentals_network_judges_the_network(network, fast):
    answer = (GOOD if fast else SLOW_NET).replace(
        "lium_dl_net name=lium-rentals", f"lium_dl_net name={network}"
    )
    on_rentals = network == "lium-rentals"
    with flags():
        ctx, _ = make_ctx(answer)
        _, net, _ = await RentedThroughputCheck()._measure_and_judge(ctx)
    assert net == (
        ("pass" if fast else "fail") if on_rentals else ("none" if fast else "inconclusive")
    )
    with flags() as clock:
        ctx, _ = make_ctx(SLOW_NET, SLOW_NET, answer)
        check = RentedThroughputCheck()
        await check.run(ctx)
        clock.now += 31 * 60
        assert (await check.run(ctx)).passed is False
        clock.now += 31 * 60
        third = await check.run(ctx)
    assert third.passed is (on_rentals and fast)
    assert third.updates.get("rented_throughput_passed", True) is (on_rentals and fast)
    with flags() as clock:  # two slow bridge readings never zero the score
        ctx, _ = make_ctx(answer, answer)
        check = RentedThroughputCheck()
        await check.run(ctx)
        clock.now += 31 * 60
        assert (await check.run(ctx)).passed is (fast or not on_rentals)


# bond0 carries eth0+eth1's traffic, br-ex (OVS, uplinks enslaved to ovs-system) the same, and eth0.100 is a VLAN on
# eth0. Each case sums to eth0+eth1+eth2 = rx 1005 tx 101: a counted bond0/br-ex/VLAN or a dropped uplink shows.
# With the host's sysfs only physical NICs (a device link) count; without it, names and the host's bonding status.
_BOND = {"bond0": None, "br-ex": None, "eth0": "bond0", "eth1": "bond0", "eth2": ""}
_OVS = {"ovs-system": None, "br-ex": None, "eth0": "ovs-system", "eth1": "ovs-system", "eth2": ""}


@pytest.mark.parametrize(
    "sysfs, bonded",
    [(_BOND, False), (_OVS, False), ({}, True)],
    ids=["bond", "ovs", "no_host_sysfs"],
)
def test_bond_members_and_vlans_are_not_counted_twice(tmp_path, sysfs, bonded):
    net = tmp_path / "net"
    net.mkdir()
    for name, master in sysfs.items():  # None: virtual; else physical, enslaved to master when set
        (net / name).mkdir()
        if master is not None:
            (net / name / "device").mkdir()
        if master:
            (net / name / "master").symlink_to(net / master)
    bonding = tmp_path / "bonding"
    bonding.mkdir()
    if bonded:
        (bonding / "bond0").write_text(
            "Bonding Mode: IEEE 802.3ad\nSlave Interface: eth0\nMII Status: up\nSlave Interface: eth1\n"
        )
    rows = [
        ("lo", 9, 9),
        ("bond0", 1000, 100),
        ("br-ex", 1000, 100),
        ("ovs-system", 0, 0),
        ("eth0", 600, 60),
        ("eth1", 400, 40),
        ("eth0.100", 300, 30),
        ("eth2", 5, 1),
    ]
    dev = tmp_path / "dev"
    dev.write_text(
        "Inter-|   Receive\n face |bytes\n"
        + "".join(
            f"{n}: {rx} 0 0 0 0 0 0 0 {tx} 0 0 0 0 0 0 0\n"
            # no bond on the OVS host, else the old rule's bond0 would stand in for the dropped uplinks
            for n, rx, tx in rows
            if not (sysfs is _OVS and n == "bond0")
        )
    )
    script = (
        module._SNAPSHOT.replace("/proc/1/root/sys/class/net/*", f"{net}/*")
        .replace("/proc/1/net/bonding/*", f"{bonding}/*")
        .replace("/proc/1/net/dev", str(dev))
        .replace("[ /proc/1/root/ -ef / ] ||", "")
        .replace(f"sleep {module.BUSY_WINDOW_SECONDS}; ", "")
    )
    out = subprocess.run(["sh", "-c", script], capture_output=True, text=True, timeout=30).stdout
    assert out.count("rx=1005 tx=101") == 2, out


# Redis reads but refuses writes: the reading taken is kept in memory, so the next cycle in the interval runs no probe
async def test_unrecorded_reading_still_holds_the_cadence():
    class ReadOnlyRedis(FakeRedis):
        async def set(self, key, value, ex=None):
            raise ConnectionError("READONLY")

    redis = ReadOnlyRedis()
    redis.store[f"rented_throughput:{EXECUTOR.uuid}"] = '{"at": 0}'
    with flags() as clock, patch.dict(module._UNSAVED, clear=True):
        runner = FakeRunner(GOOD, GOOD)
        ctx = make_context(
            state=build_state(rented_data=rented(), sysbox_runtime=True),
            runner=runner,
            services=build_services(redis=redis),
        )
        check = RentedThroughputCheck()
        assert (await check.run(ctx)).passed and len(runner.commands) == 1
        clock.now += 60
        assert (await check.run(ctx)).passed and len(runner.commands) == 1
        clock.now += 3 * 3600
        await check.run(ctx)
        assert len(runner.commands) == 2


# No record yet, Redis reads but refuses writes, a real phase below the interval: the initial state is kept in memory
# (else each cycle recreates it in the future and the node is never probed); once Redis takes writes it is saved
async def test_a_new_node_is_probed_while_redis_refuses_writes():
    class FlakyRedis(FakeRedis):
        down = True

        async def set(self, key, value, ex=None):
            if self.down:
                raise ConnectionError("READONLY")
            await super().set(key, value, ex=ex)

    redis = FlakyRedis()
    runner = FakeRunner(GOOD, GOOD)
    ctx = make_context(
        state=build_state(rented_data=rented(), sysbox_runtime=True),
        runner=runner,
        services=build_services(redis=redis),
    )
    check = RentedThroughputCheck()
    with (
        flags() as clock,
        patch.object(module, "phase_offset_seconds", lambda uuid: 3600),
        patch.dict(module._UNSAVED, clear=True),
    ):
        for _ in range(2):  # due 2 h after the first cycle
            await check.run(ctx)
            assert not runner.commands
            clock.now += 3600
        await check.run(ctx)
        assert len(runner.commands) == 1
        redis.down = False
        clock.now += 3 * 3600
        await check.run(ctx)
        assert len(runner.commands) == 2 and module._UNSAVED == {}
        assert f"rented_throughput:{EXECUTOR.uuid}" in redis.store


# Redis refuses writes for both nodes: each keeps its own unsaved streak (one node's failed save never drops the
# other's), and once Redis takes writes again the saved state is used and nothing stays in memory
async def test_unrecorded_streaks_grow_for_every_node_until_redis_recovers():
    class FlakyRedis(FakeRedis):
        down = True

        async def set(self, key, value, ex=None):
            if self.down:
                raise ConnectionError("READONLY")
            await super().set(key, value, ex=ex)

    redis = FlakyRedis()
    other = EXECUTOR.model_copy(update={"uuid": "other-node"})
    nodes = []
    for executor in (EXECUTOR, other):
        redis.store[f"rented_throughput:{executor.uuid}"] = '{"at": 0}'
        rented_data = rented()
        rented_data.executors[executor.uuid] = rented_data.executors.pop(EXECUTOR.uuid)
        ctx = make_context(
            executor=executor,
            state=build_state(rented_data=rented_data, sysbox_runtime=True),
            runner=FakeRunner(*[SLOW_DISK] * 5),
            services=build_services(redis=redis),
        )
        nodes.append(ctx)
    check = RentedThroughputCheck()
    with flags() as clock, patch.dict(module._UNSAVED, clear=True):
        for streak in (1, 2, 3, 4):
            clock.now += 31 * 60
            for ctx in nodes:
                await check.run(ctx)
            assert [module._UNSAVED[c.executor.uuid].failures_in_a_row for c in nodes] == [
                min(streak, module.WINDOW_READINGS),
                min(streak, module.WINDOW_READINGS),
            ]
        redis.down = False
        clock.now += 31 * 60
        for ctx in nodes:
            assert (await check.run(ctx)).passed is False
        assert module._UNSAVED == {}
        assert all(
            '"failures_in_a_row": 3' in redis.store[f"rented_throughput:{c.executor.uuid}"]
            for c in nodes
        )


# One incentive cycle from the check's verdict to the pools: a throughput-failed node earns from neither pool, also
# when only part of a split node is rented (its free GPUs would otherwise draw idle pay)
@pytest.mark.parametrize("rented_gpus", [8, 1])
@pytest.mark.parametrize(
    "answers, enabled, earns",
    [
        ([GOOD], True, True),
        ([SLOW_DISK, SLOW_DISK], True, False),
        ([SLOW_DISK, SLOW_DISK, GOOD], True, True),
        ([SLOW_DISK, SLOW_DISK], False, True),
    ],
    ids=["pass", "fail", "recovery", "disabled"],
)
async def test_a_throughput_failed_node_earns_from_neither_pool(
    rented_gpus, answers, enabled, earns
):
    with flags() as clock, patch.dict(module._UNSAVED, clear=True):
        module.settings.RENTED_THROUGHPUT_CHECK_ENABLED = enabled
        ctx, _ = make_ctx(*answers)
        for _ in answers:
            result = await RentedThroughputCheck().run(ctx)
            clock.now += 31 * 60
    unpriced = ctx.executor.model_copy(
        update={"price_per_gpu": None}
    )  # no market price table in tests
    score_ctx = ctx.model_copy(update={**(result.updates or {}), "executor": unpriced})
    score, job_score, _ = calculate_scores(score_ctx, rented=True)
    job = _make_job(gpu_count=8, rented_gpu_count=rented_gpus)
    job.score, job.job_score = score, job_score
    incentive = _build_incentive(job)
    incentive._calculate_rental_share = Mock(return_value=0.1)
    incentive.calculate_mining_scores()

    idle = job.incentive_idle or 0.0
    assert ((job.incentive or 0.0) - idle > 0) is earns  # mining (rented) pool
    assert idle == (
        pytest.approx(0.1) if earns and rented_gpus == 1 else 0.0
    )  # rental-share (idle) pool


# DAH-5244: the command times `sync -f` on the Docker root before the probe container. Enforced, a stalling sync
# leaves the container out (its start would wait on the same pages): nothing measured, the streak stands. In shadow
# the probe runs and the reading says what the verdict would have been.
def _pressure(stalled: bool) -> str:
    end = 120.0 if stalled else 100.3
    rc = "" if stalled else "0"
    return (
        "lium_dp t=100.0 dirty=524288:1024 psi=1.00 io=nvme0n1:1000:100:200:10,\n"
        "lium_dp t=102.0 dirty=1048576:2048 psi=3.50 io=nvme0n1:21000:200:700:60,\n"
        f"lium_dp_sync start=100.0 end={end} rc={rc}\n"
    )


def test_command_leaves_the_probe_container_out_under_pressure_only_when_enforced():
    shadow = throughput_command(True, [])
    enforced = throughput_command(True, [], skip_under_pressure=True)
    assert 'sync -f "$sr"' in shadow and "lium_dp_skipped" not in shadow
    assert enforced.index("lium_dp_sync") < enforced.index('if [ "$dp" = 1 ]') < enforced.index("/usr/bin/docker run")
    assert shadow.index("lium_tp_device") < shadow.index("sync -f") < shadow.index("/usr/bin/docker run")


async def test_shadow_runs_the_probe_and_records_what_the_gate_would_say():
    with flags():
        ctx, runner = make_ctx(snaps() + _pressure(stalled=True) + disk(secs=30.0) + FAST)
        reading, net, disk_side = await RentedThroughputCheck()._measure_and_judge(ctx)
    assert "lium_dp_skipped" not in runner.commands[0]
    assert (net, disk_side) == ("pass", "fail")
    assert reading["disk_pressure"]["pressure"] is True and reading["disk_pressure"]["syncfs_timed_out"] is True
    assert reading["disk_verdict_shadow"] == "none"
    with flags():
        ctx, _ = make_ctx(snaps() + _pressure(stalled=False) + disk(secs=30.0) + FAST)
        reading, _, _ = await RentedThroughputCheck()._measure_and_judge(ctx)
    assert reading["disk_pressure"]["pressure"] is False and reading["disk_verdict_shadow"] == "fail"


async def test_enforced_pressure_is_no_verdict_on_both_sides_and_keeps_the_streak():
    skipped = snaps() + _pressure(stalled=True) + "lium_dp_skipped\n"
    with flags(enforce_pressure=True) as clock:
        ctx, runner = make_ctx(SLOW_DISK, skipped, SLOW_DISK)
        check = RentedThroughputCheck()
        await check.run(ctx)
        clock.now += 31 * 60
        under_pressure = await check.run(ctx)
        assert under_pressure.passed and under_pressure.event.reason_code == Msg.UNMEASURED.reason
        what = under_pressure.event.what_we_saw
        assert what["probe_skipped"] == "disk pressure" and what["disk_verdict"] == what["network_verdict"] == "none"
        assert what["disk_pressure"]["reason"] == "syncfs" and what["endpoints"] == []
        clock.now += 31 * 60
        assert (await check.run(ctx)).passed is False
    assert all("lium_dp_skipped" in cmd for cmd in runner.commands)


def test_command_reads_the_disk_pressure_only_with_the_reading_on():
    with_reading = throughput_command(True, [], read_pressure=True)
    without = throughput_command(True, [], read_pressure=False)
    assert "sync -f" in with_reading and "lium_dp" in with_reading
    assert "sync -f" not in without and "lium_dp" not in without and "/usr/bin/docker run" in without


def test_command_reads_the_disk_pressure_before_the_counter_snapshots():
    cmd = throughput_command(True, [], skip_under_pressure=True)
    busy_window = cmd.index("snap; sleep")
    assert cmd.index("lium_tp_device") < cmd.index("sync -f") < cmd.index("lium_dp_sync") < busy_window
    assert busy_window < cmd.index('if [ "$dp" = 1 ]')


async def test_reading_off_sends_the_command_without_the_sync_and_judges_as_before():
    with flags(read_pressure=False, enforce_pressure=True):
        ctx, runner = make_ctx(SLOW_DISK)
        reading, net, disk_side = await RentedThroughputCheck()._measure_and_judge(ctx)
    assert "sync -f" not in runner.commands[0] and "lium_dp_skipped" not in runner.commands[0]
    assert (net, disk_side) == ("pass", "fail") and "disk_pressure" not in reading


SKIPPED = snaps() + _pressure(stalled=True) + "lium_dp_skipped\n"
PRESSURED_GOOD = snaps() + _pressure(stalled=True) + disk() + FAST


async def test_the_fourth_reading_under_pressure_runs_the_probe_regardless():
    # bounded like the port check: sustained pressure may not leave the probe container unstarted for good; the
    # forced probe measures the network and logs the disk, whose side stays unjudged under the pressure it read
    with flags(enforce_pressure=True) as clock, patch.dict(module._UNSAVED, clear=True):
        ctx, runner = make_ctx(SKIPPED, SKIPPED, SKIPPED, PRESSURED_GOOD, SKIPPED)
        check = RentedThroughputCheck()
        results = []
        for _ in range(5):
            results.append(await check.run(ctx))
            clock.now += 3 * 3600 + 1
    skip_allowed = ["lium_dp_skipped" in cmd for cmd in runner.commands]
    assert skip_allowed == [True, True, True, False, True]
    assert [r.event.reason_code for r in results] == [Msg.UNMEASURED.reason] * 5
    forced = results[3].event.what_we_saw
    assert "probe_skipped" not in forced and forced["network_verdict"] == "pass"
    assert forced["disk_verdict"] == "none" and forced["disk"]["mb_per_s"] is not None


async def test_an_enforced_probe_that_ran_under_pressure_judges_no_disk_side():
    # the skip budget spent or its reservation refused: the probe runs and its dd waits on the tenant's pages, so
    # the disk is busy, not slow - what disk_verdict_shadow promises in shadow, enforcement delivers
    with flags(enforce_pressure=True):
        ctx, _ = make_ctx(snaps() + _pressure(stalled=True) + disk(secs=30.0) + FAST)
        reading, net, disk_side = await RentedThroughputCheck()._measure_and_judge(ctx)
    assert (net, disk_side) == ("pass", "none")
    assert reading["disk"]["mb_per_s"] is not None and reading["disk_verdict_shadow"] == "none"
    with flags(enforce_pressure=True):
        ctx, _ = make_ctx(snaps() + _pressure(stalled=False) + disk(secs=30.0) + FAST)
        _, _, disk_side = await RentedThroughputCheck()._measure_and_judge(ctx)
    assert disk_side == "fail"


async def test_a_skip_redis_refuses_to_record_runs_the_probe():
    class ReadOnlyRedis(FakeRedis):
        async def set(self, key, value, ex=None):
            raise ConnectionError("OOM command not allowed when used memory > 'maxmemory'")

    redis = ReadOnlyRedis()
    redis.store[f"rented_throughput:{EXECUTOR.uuid}"] = '{"at": 0}'
    with flags(enforce_pressure=True), patch.dict(module._UNSAVED, clear=True):
        runner = FakeRunner(PRESSURED_GOOD)
        ctx = make_context(
            state=build_state(rented_data=rented(), sysbox_runtime=True),
            runner=runner,
            services=build_services(redis=redis),
        )
        res = await RentedThroughputCheck().run(ctx)
    # the probe ran: the network is measured, the disk side is unjudged under the pressure it read
    assert res.passed and res.event.reason_code == Msg.UNMEASURED.reason
    what = res.event.what_we_saw
    assert "probe_skipped" not in what and (what["network_verdict"], what["disk_verdict"]) == ("pass", "none")
    assert len(runner.commands) == 1 and "lium_dp_skipped" not in runner.commands[0]


# a slow disk whose output the host ended with the marker, pressure read or not
FORGED = snaps() + _pressure(stalled=True) + disk(secs=30.0) + FAST + "lium_dp_skipped\n"


@pytest.mark.parametrize(
    "read_pressure, enforce, recorded, output, disk_verdict, skipped",
    [
        (True, False, None, FORGED, "fail", False),  # enforcement off: no skip offered
        (False, True, None, FORGED, "fail", False),  # reading off: no skip offered
        # the reservation Redis refused to record, the budget spent: the probe ran; the disk side is unjudged for
        # the pressure the validator's own sync read, not for the marker
        (True, True, "refused", FORGED, "none", False),
        (True, True, {"at": 0, "probe_skips_in_a_row": 3}, FORGED, "none", False),
        (True, True, None, snaps() + _pressure(stalled=False) + disk(secs=30.0) + FAST + "lium_dp_skipped\n", "fail", False),
        (True, True, None, SKIPPED, "none", True),  # the skip the validator offered, under the pressure it read
    ],
    ids=["enforcement_off", "reading_off", "reservation_refused", "budget_spent", "no_pressure_read", "offered"],
)
async def test_a_skip_marker_the_validator_did_not_offer_grants_nothing(
    read_pressure, enforce, recorded, output, disk_verdict, skipped
):
    # the host's output cannot grant a skip: the marker counts only in the reading whose command carried it and
    # whose sync stalled; anywhere else it is noise and the rest of the output is judged
    class ReadOnlyRedis(FakeRedis):
        async def set(self, key, value, ex=None):
            raise ConnectionError("OOM command not allowed when used memory > 'maxmemory'")

    redis = ReadOnlyRedis() if recorded == "refused" else FakeRedis()
    redis.store[f"rented_throughput:{EXECUTOR.uuid}"] = json.dumps(recorded if isinstance(recorded, dict) else {"at": 0})
    with flags(read_pressure=read_pressure, enforce_pressure=enforce), patch.dict(module._UNSAVED, clear=True):
        runner = FakeRunner(output)
        ctx = make_context(
            state=build_state(rented_data=rented(), sysbox_runtime=True),
            runner=runner,
            services=build_services(redis=redis),
        )
        res = await RentedThroughputCheck().run(ctx)

    what = res.event.what_we_saw
    assert what["disk_verdict"] == disk_verdict
    assert (what.get("probe_skipped") == "disk pressure") is skipped
    assert what.get("unsolicited_skip_marker", False) is (not skipped)
    assert res.event.reason_code == (Msg.UNMEASURED.reason if disk_verdict == "none" else Msg.SLOW_ONCE.reason)


async def test_a_late_cycle_skips_the_reading_instead_of_losing_the_node():
    # 316223c6 (30 Oct 17:49Z): the reading started with ~150 s left and the task deadline dropped the whole cycle
    with flags() as clock:
        ctx, runner = make_ctx(SLOW_DISK, SLOW_DISK, GOOD)
        late = ctx.model_copy(update={"started_at_monotonic": ctx.started_at_monotonic - 650})
        check = RentedThroughputCheck()
        skipped = await check.run(late)
        assert skipped.passed and skipped.event.reason_code == Msg.SKIPPED.reason
        assert skipped.event.what_we_saw["reason"] == "too little cycle time left"
        assert runner.commands == []
        # still due: the next cycle measures; a standing SLOW verdict survives a late cycle
        assert (await check.run(ctx)).event.reason_code == Msg.SLOW_ONCE.reason
        clock.now += 31 * 60
        assert (await check.run(ctx)).passed is False
        clock.now += 31 * 60
        assert (await check.run(late)).passed is False and len(runner.commands) == 2


async def test_repeated_late_cycles_fail_the_reading_until_one_completes():
    # the provider controls how long the earlier checks take; endless late cycles must not keep the score
    with flags():
        ctx, runner = make_ctx(GOOD)
        late = ctx.model_copy(update={"started_at_monotonic": ctx.started_at_monotonic - 650})
        check = RentedThroughputCheck()
        for skips in range(1, module.LATE_SKIPS_BEFORE_VERDICT):
            result = await check.run(late)
            assert result.passed and result.event.reason_code == Msg.SKIPPED.reason
            assert stored(ctx)["late_skips"] == skips
        failed = await check.run(late)
        # no command ran, so not the measured-slow claim
        assert failed.passed is False and failed.event.reason_code == Msg.NOT_RUN.reason
        assert failed.updates == {
            "rented_throughput_passed": False,
            "rented_throughput_not_run": True,
        }
        assert runner.commands == []
        # a completed reading resets the counter
        assert (await check.run(ctx)).passed
        assert stored(ctx)["late_skips"] == 0 and len(runner.commands) == 1


async def test_late_skips_count_while_redis_refuses_writes():
    # READONLY during a failover: GET works, SET fails; the skip count must still reach the verdict
    with flags(), patch.dict(module._UNSAVED, clear=True):
        ctx, runner = make_ctx(GOOD)
        late = ctx.model_copy(update={"started_at_monotonic": ctx.started_at_monotonic - 650})
        check = RentedThroughputCheck()
        assert (await check.run(late)).passed  # first skip, saved
        ctx.services.redis.set = AsyncMock(side_effect=Exception("READONLY"))
        for _ in range(1, module.LATE_SKIPS_BEFORE_VERDICT - 1):
            assert (await check.run(late)).passed
        failed = await check.run(late)
        assert failed.passed is False and failed.event.reason_code == Msg.NOT_RUN.reason
        assert runner.commands == []


class SlowRedis(FakeRedis):
    async def set(self, key, value, ex=None):
        await asyncio.sleep(30)


async def test_a_slow_redis_save_on_a_late_skip_never_drops_the_cycle():
    # a SET slower than the cycle time left must not run into the task deadline: bounded, the count kept in memory
    with flags(), patch.dict(module._UNSAVED, clear=True):
        ctx, runner = make_ctx(GOOD)
        redis = SlowRedis()
        redis.store[f"rented_throughput:{EXECUTOR.uuid}"] = '{"at": 0}'
        ctx = ctx.model_copy(update={"services": build_services(redis=redis)})
        check = RentedThroughputCheck()
        # 0.3 s of save budget, then 0 (the save is skipped): both return in time and count the skip
        for skips, left in ((1, module.SAVE_RESERVE_SECONDS + 0.3), (2, 1)):
            late = ctx.model_copy(
                update={
                    "started_at_monotonic": ctx.started_at_monotonic
                    - (module.task_seconds_left(ctx) - left)
                }
            )
            result = await asyncio.wait_for(check.run(late), 5)
            assert result.passed and result.event.reason_code == Msg.SKIPPED.reason
            assert module._UNSAVED[EXECUTOR.uuid].late_skips == skips
        assert runner.commands == []


async def test_a_slow_redis_save_after_a_reading_never_drops_the_cycle():
    # the initial-state save and the reading's save are bounded too: each gets 0.3 s, the reading kept in memory
    with flags(), patch.dict(module._UNSAVED, clear=True):
        ctx, runner = make_ctx(GOOD)
        ctx = ctx.model_copy(update={"services": build_services(redis=SlowRedis())})
        with patch.object(module, "SAVE_RESERVE_SECONDS", module.task_seconds_left(ctx) - 0.3):
            result = await asyncio.wait_for(RentedThroughputCheck().run(ctx), 5)
        assert result.passed and len(runner.commands) == 1
        assert module._UNSAVED[EXECUTOR.uuid].reading


@pytest.mark.parametrize(
    "answer, detail",
    [
        (SLOW_NET, r"network: pypi \d+\.\d Mbps, hf \d+\.\d Mbps measured, 10 Mbps required"),
        (SLOW_DISK, r"disk: \d+\.\d MB/s measured, 50 MB/s required"),
        (
            SLOW_BOTH,
            r"network: pypi \d+\.\d Mbps, hf \d+\.\d Mbps measured, 10 Mbps required; disk: \d+\.\d MB/s measured, 50 MB/s required",
        ),
    ],
    ids=["network", "disk", "both"],
)
async def test_a_slow_verdict_names_the_failed_side_with_measured_and_required_values(answer, detail):
    with flags() as clock:
        ctx, _ = make_ctx(answer, answer)
        check = RentedThroughputCheck()
        await check.run(ctx)
        clock.now += 31 * 60
        slow = await check.run(ctx)
    assert re.fullmatch(detail, slow.updates["rented_throughput_slow_detail"])
    assert slow.event.remediation.startswith(f"failed: {slow.updates['rented_throughput_slow_detail']}. ")
    ctx = ctx.model_copy(update=slow.updates)
    _, _, warning = calculate_scores(ctx, rented=True)
    assert f"network or disk throughput ({slow.updates['rented_throughput_slow_detail']})" in warning


# the standing verdict names only endpoints a failing reading confirmed: an HF cut the validator also sees is never
# the failure, whether it rides beside a slow PyPI or arrives on a later no-verdict reading
HF_CUT = line("hf", 1024, 0.2, 1, "wget: connection closed prematurely")
SLOW_PYPI_HF_CUT = snaps() + disk() + RENTALS + line("pypi", 1_800_000, 30.0, 143) + HF_CUT + UP
PYPI_OK_HF_CUT = snaps() + disk() + RENTALS + line("pypi", CAP_BYTES, 1.0, 0) + HF_CUT + UP


@pytest.mark.parametrize(
    "answers, detail",
    [
        ((SLOW_PYPI_HF_CUT, SLOW_PYPI_HF_CUT), r"network: pypi \d+\.\d Mbps measured, 10 Mbps required"),
        ((SLOW_NET, SLOW_NET, PYPI_OK_HF_CUT), "network"),
    ],
    ids=["unconfirmed-hf-beside-slow-pypi", "later-no-verdict-reading"],
)
async def test_a_slow_verdict_names_only_confirmed_endpoints(answers, detail):
    with flags(reachable=False) as clock:
        ctx, _ = make_ctx(*answers)
        check = RentedThroughputCheck()
        for _ in answers:
            slow = await check.run(ctx)
            clock.now += 31 * 60
    assert re.fullmatch(detail, slow.updates["rented_throughput_slow_detail"])


async def test_a_reading_sends_one_control_request_per_endpoint_and_names_the_confirmed_one():
    # both fetches cut: _judge's control requests (PyPI fails, HF answers) are reused, never repeated
    both_cuts = snaps() + disk() + RENTALS + line("pypi", 0, 30.0, 143) + line("hf", 0, 30.0, 143) + UP
    urls = dict(download_module.ENDPOINTS)
    reaches = AsyncMock(side_effect=lambda url: url == urls["hf"])
    with flags(), patch.object(download_module, "validator_reaches", reaches):
        ctx, _ = make_ctx(both_cuts)
        reading, net, _ = await RentedThroughputCheck()._measure_and_judge(ctx)
    assert net == "fail"
    assert sorted(c.args[0] for c in reaches.await_args_list) == sorted(urls.values())
    assert [e.split()[0] for e in reading["net_failed"]] == ["hf"]


@pytest.mark.parametrize(
    "verdict, mb, detail",
    [
        ("fail", 8.9, "disk: 8.9 MB/s measured, 50 MB/s required"),
        ("pass", 80.0, "disk"),
        ("none", 8.9, "disk"),
        ("inconclusive", 8.9, "disk"),
    ],
)
def test_a_standing_disk_verdict_names_only_a_write_this_reading_judged_failing(verdict, mb, detail):
    # two confirmed failures stand; a later excused (renter load) or unsure write is not published as the failure
    reading = {"disk": {"mb_per_s": mb}, "disk_min_mb_per_s": 50, "disk_verdict": verdict}
    assert slow_detail(_State(at=0, disk_failures=2, reading=reading)) == detail


@pytest.mark.parametrize(
    "failed, detail",
    [
        (["cf_up 3.0 Mbps"], "network: cf_up 3.0 Mbps measured, 5 Mbps required"),
        (["pypi 1.5 Mbps"], "network: pypi 1.5 Mbps measured, 10 Mbps required"),
        (
            ["pypi 1.5 Mbps", "cf_up 3.0 Mbps"],
            "network: pypi 1.5 Mbps, cf_up 3.0 Mbps measured, 10 Mbps download, 5 Mbps upload required",
        ),
        # an upload that did not finish names no rate (ticket 1623)
        (["cf_up did not finish in 30 s"], "network: cf_up did not finish in 30 s, 5 Mbps required"),
    ],
)
def test_a_failed_upload_is_shown_against_the_upload_minimum(failed, detail):
    # lio#2411: the upload is judged by CONTAINER_UPLOAD_SPEED_MIN_MBPS, so the detail names that minimum for it
    reading = {"net_failed": failed, "min_mbps": 10, "min_upload_mbps": 5}
    assert slow_detail(_State(at=0, net_failures=2, reading=reading)) == detail


@pytest.mark.parametrize(
    "failed, download, upload",
    [
        (["pypi 1.5 Mbps", "hf 2.0 Mbps"], True, False),
        (["cf_up 3.0 Mbps"], False, True),
        (["pypi 1.5 Mbps", "cf_up 3.0 Mbps"], True, True),
    ],
)
def test_the_rented_instructions_name_only_the_network_side_that_failed(failed, download, upload):
    text = RentedThroughputCheck._remediation(_State(at=0, net_failures=2, reading={"net_failed": failed}), Msg.SLOW)
    assert ("downloading from PyPI" in text) is download and ("uploading" in text) is upload


async def test_a_rented_pod_slow_to_pypi_only_on_this_providers_path_fails():
    # PyPI slow and HF fast on one node only: the old rule passed it
    answer = snaps() + disk() + PYPI_ONLY_SLOW
    with flags():
        ctx, _ = make_ctx(answer, redis=FleetRedis(pypi=(2, 40), hf=(0, 40), cf_up=(0, 40)))
        reading, net, _ = await RentedThroughputCheck()._measure_and_judge(ctx)
        assert net == "fail" and reading["net_failed"] == ["pypi 0.5 Mbps"]
    with flags():
        # a PyPI burst across the fleet stays the CDN's
        ctx, _ = make_ctx(answer, redis=FleetRedis(pypi=(20, 40), hf=(0, 40), cf_up=(0, 40)))
        _, net, _ = await RentedThroughputCheck()._measure_and_judge(ctx)
        assert net == "pass"


# the probe stopped before it reported the upload endpoint
PARTIAL_NET = "".join(ln for ln in SLOW_NET.splitlines(keepends=True) if "ep=cf_up" not in ln)


@pytest.mark.parametrize(
    "answer, recorded", [(SLOW_NET, True), (BUSY_NET, False), (NO_COUNTERS, False), (PARTIAL_NET, False)]
)
async def test_only_a_reading_this_check_judges_goes_into_the_fleet_window(answer, recorded):
    # a slow reading on a busy, unmeasured or partly measured host is no verdict here, so it never speaks for the endpoint
    with flags():
        fleet = FleetRedis()
        ctx, _ = make_ctx(answer, redis=fleet)
        await RentedThroughputCheck()._measure_and_judge(ctx)
        mine = [m for ms in fleet.fleet.values() for _, m in ms if json.loads(m)[0] == ctx.miner_hotkey]
        assert bool(mine) is recorded


async def sent_mbps(ctx) -> float | None:
    return await download_module.slow_download_mbps(ctx.services.redis, ctx.miner_hotkey, ctx.executor.uuid)


def long_read(rx: int = 0, pod: bool = True) -> str:
    """A long download of 0.5 Mbps and the snapshot after it; the rented pod received `rx` bytes since snaps()."""
    counters = f" pod=4242:{1000 + rx}:1000:0:0," if pod else ""
    return f"lium_path_long bytes=625000 start=130.0 end=140.0\nlium_tp t=140.0 rx=0 tx=0 io={counters}\n"


LONG = long_read()
SLOW_LONG = SLOW_NET + LONG
BUSY_LONG = BUSY_NET + LONG


# DAH-7387: the node's last slow container download, for the listing
async def test_an_unusable_reading_keeps_the_last_slow_download_and_a_fast_one_clears_it():
    with flags() as clock, patch.dict(download_module._UNSAVED_DOWNLOADS, clear=True):
        ctx, runner = make_ctx(SLOW_LONG, BUSY_LONG, snaps() + disk(), GOOD)  # third: nothing fetched
        for sent in (0.5, 0.5, 0.5, None):
            await RentedThroughputCheck().run(ctx)
            assert await sent_mbps(ctx) == sent
            clock.now += 4 * 3600
    assert len(runner.commands) == 4


@pytest.mark.parametrize(
    "answer, pods, sent",
    [
        (SLOW_LONG, 1, 0.5),
        (SLOW_LONG, 2, None),  # the second pod's counters are not readable, so its traffic is unknown
        (snaps(during_rx=40_000_000) + disk() + SLOW + LONG, 1, None),
        (snaps(rx_bytes=2_000_000) + disk() + SLOW + LONG, 1, None),  # 8 Mbps before the probe
        (NO_COUNTERS + LONG, 1, None),
        # 2 Mbps since the disk container, but 5.6 when all of it fell into the long read
        (SLOW_NET + long_read(rx=7_000_000), 1, None),
        (SLOW_NET + long_read(pod=False), 1, None),
        (SLOW_NET + "lium_path_long bytes=625000 start=130.0 end=140.0\n", 1, None),  # no snapshot after it
    ],
    ids=[
        "quiet",
        "second_pod_unreadable",
        "pod_traffic",
        "host_traffic",
        "no_host_counters",
        "pod_traffic_in_the_long_read",
        "pod_unreadable_in_the_long_read",
        "long_read_without_snapshot",
    ],
)
async def test_a_slow_rented_reading_counts_only_when_nothing_else_used_the_link(answer, pods, sent):
    data = rented()
    data.executors[EXECUTOR.uuid].pods += [
        RentedPod(pod_id=f"p{i}", container_name=f"pod_p{i}") for i in range(2, pods + 1)
    ]
    with flags(), patch.dict(download_module._UNSAVED_DOWNLOADS, clear=True):
        ctx, runner = make_ctx(answer, rented_data=data)
        await RentedThroughputCheck().run(ctx)
        assert runner.commands and await sent_mbps(ctx) == sent


async def test_an_upload_is_sent_once_two_in_a_row_were_slow_until_a_fast_one():
    slow_up = GOOD.replace(UP, line("cf_up", CAP_BYTES, 20.0, 0))
    stalled = GOOD.replace(UP, line("cf_up", 0, 30.0, 143))
    with flags() as clock, patch.dict(download_module._UNSAVED_DOWNLOADS, clear=True):
        ctx, _ = make_ctx(slow_up, stalled, stalled, GOOD, slow_up)
        # the faster of the last two; a stalled upload counts as the most it could have run at
        for sent in (None, 6.7, 4.5, None, None):
            await RentedThroughputCheck().run(ctx)
            keys = (ctx.services.redis, ctx.miner_hotkey, ctx.executor.uuid)
            assert await download_module.slow_download_mbps(*keys, "upload") == sent
            assert await sent_mbps(ctx) is None
            clock.now += 4 * 3600


async def test_a_download_too_slow_to_round_up_is_not_sent_as_zero():
    with patch.dict(download_module._UNSAVED_DOWNLOADS, clear=True):
        ctx, _ = make_ctx()
        key = download_module._download_key(ctx.miner_hotkey, ctx.executor.uuid)
        download_module._UNSAVED_DOWNLOADS[key] = (0.02, 60.0)
        assert await sent_mbps(ctx) == 0.1


async def test_a_fast_reading_beside_traffic_clears_the_slow_download():
    with flags() as clock, patch.dict(download_module._UNSAVED_DOWNLOADS, clear=True):
        ctx, _ = make_ctx(SLOW_LONG, snaps(rx_bytes=100_000_000) + disk() + FAST)
        await RentedThroughputCheck().run(ctx)
        assert await sent_mbps(ctx) == 0.5
        clock.now += 4 * 3600
        await RentedThroughputCheck().run(ctx)
        assert await sent_mbps(ctx) is None


async def test_a_download_redis_refuses_to_save_is_sent_and_saved_later():
    class ReadOnlyRedis(FakeRedis):
        refuses = True

        async def set(self, key, value, ex=None):
            if self.refuses:
                raise ConnectionError("READONLY")
            await super().set(key, value, ex=ex)

    with flags(), patch.dict(download_module._UNSAVED_DOWNLOADS, clear=True), patch.dict(module._UNSAVED, clear=True):
        redis = ReadOnlyRedis()
        ctx, _ = make_ctx(SLOW_LONG, redis=redis)
        key = f"container_download:{ctx.miner_hotkey}:{EXECUTOR.uuid}"
        redis.store[key] = "[12.0, 11.0]"
        await RentedThroughputCheck().run(ctx)
        assert [await sent_mbps(ctx), await sent_mbps(ctx)] == [0.5, 0.5]
        redis.refuses = False
        assert await sent_mbps(ctx) == 0.5
        assert key not in download_module._UNSAVED_DOWNLOADS and json.loads(redis.store[key])[0] < 1


async def test_the_node_state_keeps_the_rented_network_failure_until_the_network_side_passes():
    with flags() as clock:
        ctx, _ = make_ctx(GOOD, SLOW_NET, SLOW_NET.replace(RENTALS, "lium_dl_net name=bridge\n"), BUSY_NET, GOOD)
        node = f"{ctx.miner_hotkey}:{EXECUTOR.uuid}"
        node_states = ctx.services.node_states
        node_states.remember(node, gpu_uuids="GPU-a", port_setup="ports", boot_id="boot-1")
        check = RentedThroughputCheck()
        failed_at = []
        for _ in range(5):
            await check.run(ctx)
            failed_at.append(node_states.by_node[node].rented_network_failed_at)
            clock.now += 4 * 3600
        failure_time = clock.now - 4 * 4 * 3600
    # a pass, the failure, then a bridge fallback and a busy host (neither judges the side), then the pass that clears it
    assert failed_at == [0.0, failure_time, failure_time, failure_time, 0.0]
