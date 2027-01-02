"""CONTAINER_DOWNLOAD_SLOW: the host-side speed test read a node at 297-588 Mbps while a renter's container on it
fetched from PyPI at under 1 Mbps. The check measures from inside a container, the way a renter downloads."""

from __future__ import annotations

import json
import subprocess
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse, RentedPod

from services.task import check_runner, failure_streak
from services.task.check_runner import CheckRunner
from services.task.check_schedule import SnapshotStore
from services.task.checks import container_download_speed as module
from services.task.checks.container_download_speed import (
    CAP_BYTES,
    ContainerDownloadSpeedCheck,
    download_speed_command,
    parse_download_speed,
)
from services.task.failure_streak import FailureStreak
from services.task.messages import CheckScheduleMessages
from services.task.messages import ContainerDownloadSpeedMessages as Msg
from services.task.result_handler import ResultHandler
from services.task.runner import SSHCommandResult
from tests.helpers import build_services, build_state, default_executor, make_context

EXECUTOR = default_executor()
pytestmark = pytest.mark.asyncio


def line(ep: str, got: int, secs: float, rc: int, err: str = "") -> str:
    return f"lium_dl ep={ep} bytes={got} start=100.00 end={100 + secs:.2f} rc={rc}\nlium_dl_err ep={ep} {err}\n"


RENTALS = "lium_dl_net name=lium-rentals\n"
# the pod's upload: 16 MiB posted in 1.0 s = 134 Mbps
UP = line("cf_up", CAP_BYTES, 1.0, 0)
BRIDGE = "lium_dl_net name=bridge\n"  # a node with no rental yet has no lium-rentals network
# 16 MiB in 1.0 s = 134 Mbps on both
FAST = RENTALS + line("pypi", CAP_BYTES, 1.0, 0) + line("hf", CAP_BYTES, 1.0, 0) + UP
# a slow link: both endpoints crawl, 1.8 MB in the 30 s bound
SLOW = RENTALS + line("pypi", 1_800_000, 30.0, 143) + line("hf", 1_800_000, 30.0, 143) + UP
# only PyPI's CDN crawls while Hugging Face reads fast: the CDN path, not the node
PYPI_ONLY_SLOW = RENTALS + line("pypi", 1_800_000, 30.0, 143) + line("hf", CAP_BYTES, 1.0, 0) + UP
SLOW_ON_BRIDGE = SLOW.replace(RENTALS, BRIDGE)
DNS_DOWN = (
    RENTALS
    + line("pypi", 0, 0.05, 1, "wget: bad address 'files.pythonhosted.org'")
    + line("hf", CAP_BYTES, 1.0, 0)
    + UP
)


def result(stdout: str = "", *, exit_code: int = 0, error_type: str | None = None) -> SSHCommandResult:
    now = datetime.now(UTC)
    return SSHCommandResult(
        command="",
        command_id="c",
        exit_code=exit_code,
        stdout=stdout,
        stderr="",
        duration_ms=10,
        started_at=now,
        finished_at=now,
        success=exit_code == 0 and error_type is None,
        error_type=error_type,
        error_message="timed out" if error_type else None,
    )


class FakeRunner:
    def __init__(self, *answers: str):
        self.answers = list(answers)
        self.commands: list[str] = []

    async def run(self, cmd, *, timeout=60, check=False, retryable=True, stdin_text=None):
        self.commands.append(cmd)
        return result(self.answers.pop(0) if self.answers else FAST)


class FakeRedis:
    def __init__(self):
        self.store: dict[str, str] = {}

    async def get(self, key):
        return self.store.get(key)

    async def set(self, key, value, ex=None, nx=False):
        if nx and key in self.store:
            return False
        self.store[key] = value
        return True

    async def pttl(self, key):
        return -1 if key in self.store else -2


def member(hotkey: str, uuid: str, at: float, bad: int) -> str:
    """One fleet-window entry as the check writes it."""
    return json.dumps([hotkey, uuid, round(at, 3), bad])


class FleetRedis(FakeRedis):
    """FakeRedis with the endpoint fleet window, preloaded with other providers' readings."""

    def __init__(self, **slow_share: tuple[int, int]):
        super().__init__()
        self.fleet: dict[str, list[tuple[float, str]]] = {}
        for endpoint, (slow, total) in slow_share.items():
            for i in range(total):
                self.fleet.setdefault(endpoint, []).append(
                    (Clock.now - 60, member(f"5Other{i % 7}", f"node-{i}", Clock.now - 60, int(i < slow)))
                )

    async def record_endpoint_speed(self, endpoint, member, now, window_seconds):
        self.fleet.setdefault(endpoint, []).append((now, member))

    async def endpoint_speeds_since(self, endpoint, since):
        return [m for t, m in self.fleet.get(endpoint, []) if t >= since]


class Clock:
    now = 1_790_000_000.0

    def time(self) -> float:
        return self.now


@contextmanager
def flags(*, reachable=True, enforced=True):
    fake = SimpleNamespace(
        CONTAINER_DOWNLOAD_SPEED_CHECK_ENABLED=True,
        CONTAINER_DOWNLOAD_SPEED_MIN_MBPS=10.0,
        CONTAINER_UPLOAD_SPEED_MIN_MBPS=10.0,
        CONTAINER_SPEED_FLEET_RULE_ENFORCED=enforced,
        CONTAINER_LONG_RTT_SINK="",
    )
    clock = Clock()

    async def reaches(url):
        return reachable

    with (
        patch.object(module, "settings", fake),
        patch.object(module, "time", clock),
        patch.object(module, "validator_reaches", reaches),
    ):
        yield clock


def make_ctx(*answers: str, redis=None, rented_data=None):
    runner = FakeRunner(*answers)
    redis = redis or FakeRedis()
    ctx = make_context(
        state=build_state(rented_data=rented_data, sysbox_runtime=True),
        runner=runner,
        services=build_services(redis=redis),
    )
    return ctx, runner, redis


def saved_streak(redis) -> dict:
    (streak_json,) = [value for key, value in redis.store.items() if key.startswith("failure_streak:")]
    return json.loads(streak_json)


@contextmanager
def scheduled(ctx, clock, *, skip_enabled=True):
    """Runs the check as the pipeline does, through one CheckRunner whose clock is the test's; yields the run and the
    store behind it."""
    store = SnapshotStore()
    store.node_states = ctx.services.node_states
    node_key = f"{ctx.miner_hotkey}:{ctx.executor.uuid}"

    async def run_in_new_cycle(cycle_ctx=ctx):
        store.node_states.remember(node_key, gpu_uuids="GPU-a", port_setup="ports", boot_id="boot-1")
        return await CheckRunner(store).run(ContainerDownloadSpeedCheck(), cycle_ctx)

    with (
        patch.object(check_runner, "time", clock),
        patch("services.task.check_schedule.time", clock),
        patch.object(check_runner.settings, "CHECK_SCHEDULE_SKIP_ENABLED", skip_enabled),
    ):
        yield run_in_new_cycle, store


def test_defaults_are_bounded():
    fields = type(module.settings).model_fields
    assert fields["CONTAINER_DOWNLOAD_SPEED_CHECK_ENABLED"].default is True
    assert fields["CONTAINER_DOWNLOAD_SPEED_MIN_MBPS"].default == 10.0
    assert ContainerDownloadSpeedCheck.schedule.interval == timedelta(hours=6)


def test_command_runs_in_a_container_with_the_renter_runtime_and_a_size_cap():
    cmd = download_speed_command(True)
    # the rentals bridge, or the default bridge where it cannot be made
    assert "docker network inspect lium-rentals" in cmd and "net=lium-rentals" in cmd and "net=bridge" in cmd
    assert '/usr/bin/docker run --rm --network "$net" --runtime=sysbox-runc ' in cmd
    assert "Range" not in cmd and f"head -c {CAP_BYTES}" in cmd  # busybox wget fails on 206
    assert all(url in cmd for _, url in module.ENDPOINTS)  # both pinned files, in full
    assert "--runtime" not in download_speed_command(False)


@pytest.mark.parametrize(
    ("template", "ran_on"), [("present", "lium-rentals"), ("made", "lium-rentals"), ("uncreatable", "bridge")]
)
def test_a_missing_rentals_bridge_is_made_before_the_reading(tmp_path, template, ran_on):
    log, state, docker = tmp_path / "log", tmp_path / "template", tmp_path / "docker"
    if template == "present":
        state.touch()
    docker.write_text(
        f'#!/bin/sh\necho "$*" >> {log}\ncase "$1 $2" in\n"network inspect") [ -e {state} ];;\n'
        f'"network create") {"exit 1" if template == "uncreatable" else f"touch {state}"};;\n'
        'run*) while [ "$1" != --network ]; do shift; done; echo "ran on $2";;\nesac\n'
    )
    docker.chmod(0o755)
    cmd = download_speed_command(False).replace("/usr/bin/docker", str(docker))
    out = subprocess.run(["/bin/sh", "-c", cmd], capture_output=True, text=True, timeout=30).stdout
    assert out == f"{module.MARKER}_net name={ran_on}\nran on {ran_on}\n"
    create = (
        "network create --driver bridge -o com.docker.network.bridge.enable_icc=false "
        "--label io.lium.purpose=rental-isolation lium-rentals"
    )
    assert log.read_text().splitlines().count(create) == (template != "present")


def test_parse_reports_the_network_on_every_reading_failed_or_not():
    assert [r.network for r in parse_download_speed(DNS_DOWN)] == ["lium-rentals"] * 3
    assert parse_download_speed(DNS_DOWN)[0].error == "dns_failed"
    assert parse_download_speed(FAST.replace(RENTALS, ""))[0].network is None


def test_parse_measures_mbps_and_names_errors():
    fast = parse_download_speed(FAST)
    assert [r.endpoint for r in fast] == ["pypi", "hf", "cf_up"]
    assert fast[0].mbps == pytest.approx(CAP_BYTES * 8 / 1e6, rel=1e-3) and fast[0].error is None

    slow = parse_download_speed(SLOW)[0]
    assert slow.error is None and slow.mbps == pytest.approx(0.48)  # a timed-out read is the slow reading

    assert parse_download_speed(DNS_DOWN)[0].error == "dns_failed"
    assert parse_download_speed(line("pypi", 0, 30, 143))[0].error == "timeout"
    assert parse_download_speed(line("pypi", 0, 1, 1, "wget: server returned error: HTTP/1.1 403"))[0].error == "http_error"
    assert parse_download_speed(line("pypi", 0, 1, 1, "wget: can't connect: Connection refused"))[0].error == "unreachable"
    # head stopped the read at the cap and wget died of SIGPIPE
    assert parse_download_speed(line("pypi", CAP_BYTES, 2.0, 1))[0].mbps is not None
    assert parse_download_speed(line("hf", CAP_BYTES, 1.7, 141))[1].mbps is not None  # staging node, 20 Oct
    assert parse_download_speed("")[1].error == "no_output"


async def test_fast_passes_and_logs_the_reading(caplog):
    with flags(), caplog.at_level("INFO"):
        ctx, runner, redis = make_ctx(FAST)
        res = await ContainerDownloadSpeedCheck().run(ctx)
    assert res.passed and res.event.reason_code == Msg.OK.reason
    assert len(runner.commands) == 1
    record = next(r for r in caplog.records if "CONTAINER_DOWNLOAD_SPEED" in r.getMessage())
    assert record is not None


async def test_clean_pass_is_reused_within_the_interval_and_clears_the_streak():
    with flags() as clock:
        ctx, runner, redis = make_ctx(SLOW, FAST, FAST)
        with scheduled(ctx, clock) as (run, store):
            await run()
            assert not store.snapshots
            clock.now += 15 * 60
            assert (await run()).event.reason_code == Msg.OK.reason
            assert saved_streak(redis)["first_failed_at"] is None

            clock.now += 6 * 3600 - 1
            reused = await run()
            assert reused.passed and reused.event.reason_code == CheckScheduleMessages.MEASUREMENT_REUSED.reason
            assert len(runner.commands) == 2

            clock.now += 1
            await run()
            assert len(runner.commands) == 3


async def test_the_first_failure_passes_saves_nothing_and_the_third_wave_fails_the_node():
    with flags() as clock:
        ctx, runner, redis = make_ctx(SLOW, SLOW, SLOW, SLOW)
        with scheduled(ctx, clock) as (run, store):
            start = clock.now
            for minutes, passed, template in (
                (0, True, Msg.SLOW_ONCE),
                (15, True, Msg.SLOW_ONCE),
                (29, False, Msg.SLOW),
                (31, False, Msg.SLOW),
            ):
                clock.now = start + minutes * 60
                res = await run()
                assert (res.passed, res.event.reason_code) == (passed, template.reason)
                assert not store.snapshots and saved_streak(redis)["first_failed_at"] == start
        assert len(runner.commands) == 4


async def test_a_recheck_right_after_the_first_failure_measures_live_and_cannot_confirm_it():
    with flags() as clock:
        ctx, runner, _ = make_ctx(SLOW, SLOW, SLOW)
        with scheduled(ctx, clock) as (run, _):
            for _ in range(3):
                assert (await run()).event.reason_code == Msg.SLOW_ONCE.reason
                clock.now += 60
        assert len(runner.commands) == 3


async def test_the_check_runs_live_every_cycle_while_skipping_is_off():
    with flags() as clock:
        ctx, runner, _ = make_ctx(FAST, FAST, SLOW)
        with scheduled(ctx, clock, skip_enabled=False) as (run, _):
            for template in (Msg.OK, Msg.OK, Msg.SLOW_ONCE):
                assert (await run()).event.reason_code == template.reason
                clock.now += 15 * 60
        assert len(runner.commands) == 3


async def test_a_rented_network_failure_after_the_pass_makes_the_idle_node_measure_live():
    with flags() as clock:
        ctx, runner, _ = make_ctx(FAST, FAST)
        node_key = f"{ctx.miner_hotkey}:{ctx.executor.uuid}"
        with scheduled(ctx, clock) as (run, store):
            await run()
            clock.now += 3600
            store.node_states.set_rented_network_failed_at(node_key, clock.now)
            clock.now += 15 * 60
            assert (await run()).event.reason_code == Msg.OK.reason
            assert len(runner.commands) == 2
            # the pass measured after the rented failure stands
            clock.now += 15 * 60
            await run()
        assert len(runner.commands) == 2


async def test_unreadable_streak_skips_the_reading_and_a_refused_write_only_warns(caplog):
    class RefusingRedis(FakeRedis):
        readable = False

        async def get(self, key):
            if not self.readable:
                raise ConnectionError("redis is down")
            return await super().get(key)

        async def set(self, key, value, ex=None, nx=False):
            raise ConnectionError("READONLY")

    with flags():
        redis = RefusingRedis()
        ctx, runner, _ = make_ctx(SLOW, redis=redis)
        skipped = await ContainerDownloadSpeedCheck().run(ctx)
        assert skipped.passed and skipped.event.reason_code == Msg.SKIPPED.reason and not runner.commands
        redis.readable = True
        caplog.clear()
        res = await ContainerDownloadSpeedCheck().run(ctx)
    assert res.passed and res.event.reason_code == Msg.SLOW_ONCE.reason
    assert "Failure streak not recorded in Redis" in [record.getMessage() for record in caplog.records]


async def test_the_streak_is_kept_for_seven_days_under_the_check_the_hotkey_and_the_node():
    lifetimes = {}

    class LifetimeRedis(FakeRedis):
        async def set(self, key, value, ex=None, nx=False):
            lifetimes[key] = ex
            return await super().set(key, value, ex=ex, nx=nx)

    with flags():
        ctx, _, _ = make_ctx(SLOW, redis=LifetimeRedis())
        await ContainerDownloadSpeedCheck().run(ctx)
    key = f"failure_streak:{ContainerDownloadSpeedCheck.check_id}:{ctx.miner_hotkey}:{EXECUTOR.uuid}"
    assert lifetimes == {key: 7 * 24 * 3600}


@pytest.mark.parametrize("confirmed", [True, False])
async def test_a_reading_with_no_verdict_leaves_the_failure_as_it_was(confirmed):
    with flags() as clock:
        ctx, _, redis = make_ctx("")
        check = ContainerDownloadSpeedCheck()
        streak = FailureStreak(first_failed_at=clock.now - 3600, confirmed=confirmed)
        await check.failure_streaks.write(ctx, streak)

        res = await check.run(ctx)

    assert res.passed is not confirmed and res.measurement is None
    assert res.event.reason_code == (Msg.SLOW if confirmed else Msg.UNMEASURED).reason
    assert FailureStreak(**saved_streak(redis)) == streak


async def test_one_slow_cdn_while_the_other_endpoint_is_fast_passes():
    # DAH-5979: PyPI's CDN alone crawled on unrelated networks at once while Hugging Face read 20-80 Mbps
    with flags():
        burst = FleetRedis(pypi=(15, 40), hf=(0, 40), cf_up=(0, 40))
        ctx, _, _ = make_ctx(PYPI_ONLY_SLOW, redis=burst)
        check = ContainerDownloadSpeedCheck()
        res = await check.run(ctx)
        assert res.passed and res.event.reason_code == Msg.OK.reason and res.measurement is not None


async def test_one_slow_cdn_that_only_this_provider_reads_slow_fails_the_node():
    # one provider's pods read PyPI slow on many readings while HF reads fast and other providers read PyPI fast
    with flags() as clock:
        fleet = FleetRedis(pypi=(2, 40), hf=(0, 40), cf_up=(0, 40))
        ctx, runner, redis = make_ctx(PYPI_ONLY_SLOW, PYPI_ONLY_SLOW, redis=fleet)
        check = ContainerDownloadSpeedCheck()
        first = await check.run(ctx)
        assert first.passed and first.event.reason_code == Msg.SLOW_ONCE.reason
        clock.now += 31 * 60
        second = await check.run(ctx)
        assert second.passed is False and second.event.reason_code == Msg.SLOW.reason
        assert [r["endpoint"] for r in second.event.what_we_saw["endpoints"] if r["mbps"] < 10] == ["pypi"]
        # this node's own readings went into the window under its hotkey
        mine = [json.loads(m) for _, m in redis.fleet["pypi"] if json.loads(m)[0] == ctx.miner_hotkey]
        assert len(mine) == 2 and all(m[3] == 1 for m in mine)


async def test_the_fleet_control_leaves_out_this_providers_own_nodes():
    with flags():
        # every slow PyPI reading in the window is this provider's: the rest of the fleet reads it fast
        fleet = FleetRedis(pypi=(0, 30), hf=(0, 30), cf_up=(0, 30))
        ctx, _, _ = make_ctx(PYPI_ONLY_SLOW, redis=fleet)
        for i in range(30):
            fleet.fleet["pypi"].append((Clock.now - 30, f"{ctx.miner_hotkey}|sibling-{i}|0|1"))
        res = await ContainerDownloadSpeedCheck().run(ctx)
        assert res.event.reason_code == Msg.SLOW_ONCE.reason


async def test_too_few_fleet_readings_keep_the_excuse():
    with flags():
        ctx, _, _ = make_ctx(PYPI_ONLY_SLOW, redis=FleetRedis(pypi=(0, 5), hf=(0, 5), cf_up=(0, 5)))
        res = await ContainerDownloadSpeedCheck().run(ctx)
        assert res.passed and res.event.reason_code == Msg.OK.reason


@pytest.mark.parametrize("enforced", [True, False])
async def test_the_instructions_name_slow_downloads_only_when_the_upload_was_fast(enforced):
    with flags(enforced=enforced) as clock:
        ctx, _, _ = make_ctx(SLOW, SLOW)
        check = ContainerDownloadSpeedCheck()
        first = await check.run(ctx)
        clock.now += 31 * 60
        second = await check.run(ctx)
    for res in (first, second):
        assert "downloads from PyPI or Hugging Face too slowly" in res.event.remediation
        assert "upload" not in res.event.remediation


async def test_the_instructions_name_the_upload_when_only_the_upload_was_slow():
    slow_up = FAST.replace(UP, line("cf_up", 0, 30.0, 143))
    with flags():
        ctx, _, _ = make_ctx(slow_up, redis=FleetRedis(pypi=(0, 30), hf=(0, 30), cf_up=(1, 30)))
        res = await ContainerDownloadSpeedCheck().run(ctx)
    assert res.event.reason_code == Msg.SLOW_ONCE.reason
    assert "uploads too slowly" in res.event.remediation and "PyPI" not in res.event.remediation
    # what the provider sees: the upload did not finish, never an unmeasured Mbps figure (ticket 1623)
    up = res.event.what_we_saw["endpoints"][2]
    assert up["endpoint"] == "cf_up" and up["mbps"] is None and up["unfinished"]
    assert up["detail"] == "the upload did not finish in 30 s"


async def test_a_slow_upload_fails_unless_the_fleet_uploads_slow_too():
    slow_up = FAST.replace(UP, line("cf_up", 0, 30.0, 143))  # the upload did not finish in time: an upper-bound slow reading
    with flags():
        ctx, _, _ = make_ctx(slow_up, redis=FleetRedis(pypi=(0, 30), hf=(0, 30), cf_up=(1, 30)))
        res = await ContainerDownloadSpeedCheck().run(ctx)
        assert res.event.reason_code == Msg.SLOW_ONCE.reason
    with flags():
        ctx, _, _ = make_ctx(slow_up, redis=FleetRedis(pypi=(0, 30), hf=(0, 30), cf_up=(20, 30)))
        res = await ContainerDownloadSpeedCheck().run(ctx)
        assert res.event.reason_code == Msg.OK.reason


def test_parse_an_upload_that_did_not_finish_records_no_rate_and_is_judged_by_its_upper_bound():
    up = parse_download_speed(line("cf_up", 0, 30.0, 143))[2]
    # no rate was measured, so none is stored or shown; the verdict still judges the best case it could have been
    assert up.error is None and up.mbps is None and up.unfinished
    assert up.detail == "the upload did not finish in 30 s"
    assert up.judged_mbps == pytest.approx(CAP_BYTES * 8 / 30 / 1e6)
    assert parse_download_speed(line("cf_up", CAP_BYTES, 2.0, 0))[2].mbps == pytest.approx(CAP_BYTES * 8 / 2 / 1e6)
    assert parse_download_speed(line("cf_up", 0, 0.1, 1, "wget: bad address 'speed.cloudflare.com'"))[2].error == (
        "dns_failed"
    )


# DAH-7387: the pod path's packet loss and one long-RTT flow, recorded with every reading
PATH_OUT = (
    "lium_path_loss target=1.1.1.1 50 packets transmitted, 49 packets received, 2% packet loss\n"
    "lium_path_loss target=8.8.8.8 ping: permission denied (are you root?)\n"
    "lium_path_rtt bytes=8000000 seconds=8\n"
    "lium_path_rtt_err \n"
)


def test_parse_path_reads_each_targets_loss_and_the_long_rtt_rate():
    path = module.parse_path(PATH_OUT)
    assert path["loss"][0] == {"target": "1.1.1.1", "sent": 50, "received": 49, "loss_pct": 2.0, "detail": None}
    assert path["loss"][1]["loss_pct"] is None and "permission denied" in path["loss"][1]["detail"]
    assert path["long_rtt_upload"] == {"bytes": 8000000, "seconds": 8.0, "mbps": 8.0, "detail": None}
    refused = module.parse_path("lium_path_rtt bytes=0 seconds=8\nlium_path_rtt_err nc: can't connect\n")
    # a refused connection measured no rate, so it is not a 0 Mbps flow
    assert refused["long_rtt_upload"]["mbps"] is None and refused["long_rtt_upload"]["detail"] == "nc: can't connect"
    assert module.parse_path("") == {"loss": [], "long_download": None, "long_rtt_upload": None}


def test_the_path_read_pings_alongside_the_fetches_and_flows_to_the_sink_only_when_one_is_set():
    import subprocess

    with patch.object(module.settings, "CONTAINER_LONG_RTT_SINK", ""):
        script = module.network_script()
        no_upload = module.network_script(upload=False)
    assert "upl cf_up" not in no_upload
    assert script.index("ping -q -c 50 -i 0.2 1.1.1.1") < script.index("probe pypi") < script.index("; wait;")
    assert "upl cf_up" in script and " nc " not in script
    with patch.object(module.settings, "CONTAINER_LONG_RTT_SINK", "sink.example:9"):
        with_sink = module.network_script()
    assert " nc sink.example 9 </dev/zero" in with_sink and "/proc/net/dev" in with_sink and "/sys/" not in with_sink
    for s in (script, no_upload, with_sink):
        assert subprocess.run(["sh", "-n", "-c", s], capture_output=True).returncode == 0  # parses in a POSIX shell
    with patch.object(module.settings, "CONTAINER_LONG_RTT_SINK", "no-port"):
        assert " nc " not in module.network_script()


# /proc/net/dev as sysbox-runc shows it: the namespace's own interface is not called eth0
PROC_NET_DEV = (
    "Inter-|   Receive                                                |  Transmit\n"
    " face |bytes    packets errs drop fifo frame compressed multicast"
    "|bytes    packets errs drop fifo colls carrier compressed\n"
    "    lo:  900 9 0 0 0 0 0 0  900 9 0 0 0 0 0 0\n"
    "  veth1a2b: 5000 50 0 0 0 0 0 0 5502025728 70 0 0 0 0 0 0\n"
)


def test_the_flow_counter_reads_the_namespaces_own_interfaces_without_eth0(tmp_path):
    import subprocess

    dev = tmp_path / "dev"
    dev.write_text(PROC_NET_DEV)
    out = subprocess.run(["sh", "-c", module._tx_bytes_cmd(str(dev))], capture_output=True, text=True).stdout
    assert out.strip() == "5502025728"  # lo left out


@pytest.mark.parametrize(
    "rc, stderr, err",
    [
        ("1", "", "nc exited rc=1"),  # busybox nc to a closed port: rc 1 and no message
        ("1", "nc: can't connect", "nc: can't connect"),
        ("143", "", None),  # ran its full time and timeout ended it
        ("0", "", None),  # the sink closed it
        (None, "", None),  # still running when the counter was read
    ],
)
def test_a_flow_that_failed_without_a_word_still_reports_an_error(tmp_path, rc, stderr, err):
    import subprocess

    rc_file, err_file = tmp_path / "rc", tmp_path / "err"
    err_file.write_text(stderr)
    if rc is not None:
        rc_file.write_text(rc + "\n")
    cmd = module._rtt_err_cmd(str(rc_file), str(err_file))
    out = subprocess.run(["sh", "-c", cmd], capture_output=True, text=True).stdout
    path = module.parse_path("lium_path_rtt bytes=0 seconds=8\n" + out)
    assert path["long_rtt_upload"]["detail"] == err
    assert (path["long_rtt_upload"]["mbps"] is None) == (err is not None)


# DAH-7387: a slow Hugging Face fetch is read again over several connections, and that speed is the listing's
LONG_16 = "lium_path_long bytes=20000000 start=100.0 end=110.0\n"
LONG_64 = "lium_path_long bytes=80000000 start=100.0 end=110.0\n"
HF_SLOW = RENTALS + line("pypi", CAP_BYTES, 1.4, 0) + line("hf", CAP_BYTES, 4.2, 0)
HF_FAST = RENTALS + line("pypi", CAP_BYTES, 30.0, 0) + line("hf", CAP_BYTES, 0.9, 0)


@pytest.mark.parametrize(
    "stdout, sent",
    [
        (HF_SLOW + UP + LONG_16, 16.0),
        (HF_SLOW + UP + LONG_64, None),  # a long read always takes 10 s: its speed says whether it was slow
        (HF_SLOW + UP, 12.0),  # no time for the longer read: the fast PyPI fetch does not clear the last one
        (HF_SLOW + UP + "lium_path_long bytes=0 start=1.0 end=11.0\n", 12.0),
        (HF_SLOW + UP + "lium_path_long bytes= start=1.0 end=4.0\n", 12.0),  # a connection failed
        (HF_SLOW + UP + "lium_path_long bytes=30000000 start=1.0 end=4.0\n", 12.0),  # a connection was stopped early
        (HF_SLOW + UP + "lium_path_long bytes=268435456 start=1.0 end=4.0\n", None),  # fast over several connections
        (HF_FAST + UP, None),
        (SLOW, 12.0),  # slow short fetches alone: never the listing's speed
        (RENTALS + line("pypi", CAP_BYTES, 1.0, 0) + line("hf", 0, 0.1, 1, "wget: bad address") + UP, 12.0),
        ((HF_SLOW + UP + LONG_16).replace(RENTALS, BRIDGE), 12.0),  # not the renter's path
    ],
    ids=["long", "long_not_slow", "no_long", "long_read_nothing", "long_cut", "long_stopped", "long_fast", "hf_fast", "both_slow", "hf_failed", "bridge"],
)
async def test_the_listing_gets_the_long_hugging_face_download(stdout, sent):
    with flags(), patch.dict(module._UNSAVED_DOWNLOADS, clear=True):
        ctx, _, _ = make_ctx(stdout)
        module._UNSAVED_DOWNLOADS[module._download_key(ctx.miner_hotkey, ctx.executor.uuid)] = (12.0, 11.0)
        await ContainerDownloadSpeedCheck().run(ctx)
        assert await module.slow_download_mbps(ctx.services.redis, ctx.miner_hotkey, ctx.executor.uuid) == sent


# the stub answers 5 bytes and exits 0: all of a 5-byte part, or a connection that ended before its part was read
@pytest.mark.parametrize("hf_seconds, part, long", [(0.0, 5, False), (2.2, 5, True), (2.2, 6, False)])
def test_the_script_reads_hugging_face_again_only_after_a_slow_fetch(tmp_path, hf_seconds, part, long):
    # the real script against a wget that answers at once, or slowly for the first Hugging Face fetch
    import subprocess

    (tmp_path / "wget").write_text(
        "#!/bin/sh\n"
        f'case "$*" in *huggingface*) [ -e {tmp_path}/seen ] || {{ touch {tmp_path}/seen; sleep {hf_seconds}; }};; esac\n'
        "echo data\n"
    )
    (tmp_path / "ping").write_text("#!/bin/sh\necho '50 packets transmitted, 50 packets received, 0% packet loss'\n")
    for name in ("wget", "ping"):
        (tmp_path / name).chmod(0o755)
    with patch.object(module, "LONG_READ_STREAM_BYTES", part):
        script = module.network_script(upload=False)
        env = {"PATH": f"{tmp_path}:/usr/bin:/bin"}
        out = subprocess.run(["sh", "-c", script], capture_output=True, text=True, env=env)
        path = module.parse_path(out.stdout)
    assert [r["received"] for r in path["loss"]] == [50, 50]
    assert (path["long_download"] is not None) is long
    if long:
        assert path["long_download"]["bytes"] == 5 * module.LONG_READ_STREAMS


async def test_the_idle_check_runs_the_path_read_and_logs_it():
    with flags():
        ctx, runner, _ = make_ctx(FAST + PATH_OUT)
        with patch.object(module.logger, "info") as info:
            res = await ContainerDownloadSpeedCheck().run(ctx)
    assert res.passed and "ping -q -c 50" in runner.commands[0]
    [logged] = [c.args[0].extra for c in info.call_args_list if str(c.args[0]) == "CONTAINER_DOWNLOAD_SPEED"]
    assert logged["path"]["loss"][0]["loss_pct"] == 2.0 and logged["path"]["long_rtt_upload"]["mbps"] == 8.0


@pytest.mark.parametrize("seconds_left, path_read", [(10_000, True), (1, False)])
async def test_the_idle_path_read_runs_only_when_the_cycle_has_its_seconds_too(seconds_left, path_read):
    with flags(), patch.object(module, "task_seconds_left", lambda ctx: seconds_left):
        ctx, runner, _ = make_ctx(FAST + PATH_OUT)
        readings, path = await ContainerDownloadSpeedCheck()._measure(ctx)
    assert ("ping -q -c 50" in runner.commands[0]) is path_read
    assert (path is not None) is path_read and readings


def test_the_upload_posts_the_capped_body_to_the_speed_test_sink():
    cmd = download_speed_command(True)
    assert "--post-file=/tmp/u" in cmd and "https://speed.cloudflare.com/__up" in cmd
    assert f"head -c {CAP_BYTES} /dev/zero" in cmd


@pytest.mark.parametrize("open_streak", [FailureStreak(), FailureStreak(1.0), FailureStreak(1.0, confirmed=True)])
async def test_a_failing_default_bridge_reading_is_never_enforced_and_ends_the_streak(open_streak):
    with flags():
        ctx, _, redis = make_ctx(SLOW_ON_BRIDGE)
        check = ContainerDownloadSpeedCheck()
        await check.failure_streaks.write(ctx, open_streak)
        res = await check.run(ctx)
    assert res.passed and res.event.reason_code == Msg.SLOW_OBSERVED.reason and res.measurement is None
    assert FailureStreak(**saved_streak(redis)) == FailureStreak()


async def test_rentals_failures_after_a_bridge_failure_are_enforced():
    with flags() as clock:
        ctx, _, _ = make_ctx(SLOW_ON_BRIDGE, SLOW, SLOW)
        check = ContainerDownloadSpeedCheck()
        await check.run(ctx)
        clock.now += 31 * 60
        second = await check.run(ctx)
        clock.now += 31 * 60
        third = await check.run(ctx)
    assert second.passed and second.event.reason_code == Msg.SLOW_ONCE.reason
    assert not third.passed and third.event.reason_code == Msg.SLOW.reason


async def test_slow_then_fast_resets():
    with flags() as clock:
        ctx, runner, redis = make_ctx(SLOW, FAST)
        check = ContainerDownloadSpeedCheck()
        await check.run(ctx)
        clock.now += 31 * 60
        res = await check.run(ctx)
    assert res.passed and res.event.reason_code == Msg.OK.reason


@pytest.mark.parametrize(
    "upload",
    [
        line("cf_up", 0, 0.1, 1, "wget: server returned error: HTTP/1.1 403 Forbidden"),
        line("cf_up", 0, 0.1, 1, "wget: server returned error: HTTP/1.1 429 Too Many Requests"),
    ],
)
@pytest.mark.parametrize("enforced", [True, False])
async def test_an_upload_the_receiver_refuses_keeps_the_streak_only_when_enforced(upload, enforced):
    fast_downloads = RENTALS + line("pypi", CAP_BYTES, 1.0, 0) + line("hf", CAP_BYTES, 1.0, 0) + upload
    with flags(enforced=enforced) as clock:
        ctx, runner, redis = make_ctx(SLOW, fast_downloads)
        check = ContainerDownloadSpeedCheck()
        await check.run(ctx)
        first_failed_at = saved_streak(redis)["first_failed_at"]
        clock.now += 31 * 60
        res = await check.run(ctx)
    if enforced:
        assert res.passed and res.event.reason_code == Msg.UNMEASURED.reason and res.measurement is None
        assert saved_streak(redis)["first_failed_at"] == first_failed_at == clock.now - 31 * 60
    else:
        # record-only the upload decides nothing: fast downloads clear the failure, as on main
        assert res.passed and res.event.reason_code == Msg.OK.reason
        assert saved_streak(redis)["first_failed_at"] is None and res.measurement is not None


async def test_an_upload_the_receiver_keeps_refusing_holds_the_streak_only_for_a_bounded_number_of_readings():
    # DAH-6887: a Cloudflare 429 on every upload must not keep a node whose downloads are fast at CONTAINER_DOWNLOAD_SLOW
    refused = line("cf_up", 0, 0.1, 1, "wget: server returned error: HTTP/1.1 429 Too Many Requests")
    fast_downloads = RENTALS + line("pypi", CAP_BYTES, 1.0, 0) + line("hf", CAP_BYTES, 1.0, 0) + refused
    held = failure_streak.UPLOAD_HTTP_ERROR_READINGS_HELD
    with flags(enforced=True) as clock:
        ctx, runner, redis = make_ctx(SLOW, SLOW, *[fast_downloads] * (held + 1))
        check = ContainerDownloadSpeedCheck()
        await check.run(ctx)
        clock.now += 31 * 60
        assert not (await check.run(ctx)).passed
        for _ in range(held):
            clock.now += 31 * 60
            assert not (await check.run(ctx)).passed
        clock.now += 31 * 60
        res = await check.run(ctx)
    assert res.passed and res.event.reason_code == Msg.UNMEASURED.reason and res.measurement is None
    assert FailureStreak(**saved_streak(redis)) == FailureStreak()


async def test_fast_downloads_and_upload_clear_a_failure():
    with flags() as clock:
        ctx, runner, redis = make_ctx(SLOW, FAST)
        check = ContainerDownloadSpeedCheck()
        await check.run(ctx)
        clock.now += 31 * 60
        res = await check.run(ctx)
    assert res.passed and res.event.reason_code == Msg.OK.reason
    assert saved_streak(redis)["first_failed_at"] is None


@pytest.mark.parametrize(
    "stderr",
    ["wget: error getting response: Connection reset by peer", "wget: can't connect to remote host: Connection refused"],
)
async def test_an_upload_error_is_judged_by_the_fleet_and_recorded_in_its_window(stderr):
    cut_up = FAST.replace(UP, line("cf_up", 0, 0.2, 1, stderr))
    with flags():
        # the other providers' uploads go through: this node's failed upload is its own
        fleet = FleetRedis(pypi=(0, 30), hf=(0, 30), cf_up=(0, 30))
        ctx, _, _ = make_ctx(cut_up, redis=fleet)
        res = await ContainerDownloadSpeedCheck().run(ctx)
        assert res.event.reason_code == Msg.SLOW_ONCE.reason
        assert json.loads(fleet.fleet["cf_up"][-1][1])[3] == 1
    with flags():
        # a quarter of the fleet fails the upload too: the receiver's doing, no verdict
        ctx, _, redis = make_ctx(cut_up, redis=FleetRedis(pypi=(0, 30), hf=(0, 30), cf_up=(10, 30)))
        res = await ContainerDownloadSpeedCheck().run(ctx)
        assert res.passed and res.event.reason_code == Msg.UNMEASURED.reason
        assert saved_streak(redis)["first_failed_at"] is None


async def test_a_window_entry_in_another_format_is_skipped_not_fatal():
    with flags():
        fleet = FleetRedis(pypi=(0, 30), hf=(0, 30), cf_up=(0, 30))
        for junk in (
            "5Old|node|1790000000.000|1",
            "not json",
            json.dumps({"a": 1}),
            json.dumps([1, 2]),
            # well-formed JSON with a list or a dict where a node id is expected
            json.dumps(["5Other", ["node"], Clock.now - 30, 1]),
            json.dumps([{"hk": 1}, "node", Clock.now - 30, 1]),
        ):
            fleet.fleet["pypi"].append((Clock.now - 30, junk))
        ctx, _, _ = make_ctx(PYPI_ONLY_SLOW, redis=fleet)
        res = await ContainerDownloadSpeedCheck().run(ctx)
    assert res.event.reason_code == Msg.SLOW_ONCE.reason


async def test_a_uuid_with_any_character_round_trips_through_the_window():
    with flags():
        fleet = FleetRedis()
        ctx, _, _ = make_ctx(PYPI_ONLY_SLOW, redis=fleet)
        ctx.executor.uuid = 'odd|uuid"]'
        await ContainerDownloadSpeedCheck().run(ctx)
    assert json.loads(fleet.fleet["pypi"][-1][1])[1] == 'odd|uuid"]'


async def test_the_fleet_comparison_result_is_logged(caplog):
    cut_up = FAST.replace(UP, line("cf_up", 0, 0.2, 1, "wget: error getting response: Connection reset by peer"))
    for stdout in (PYPI_ONLY_SLOW, cut_up):
        with flags(enforced=False):
            fleet = FleetRedis(pypi=(0, 30), hf=(0, 30), cf_up=(0, 30))
            ctx, _, redis = make_ctx(stdout, redis=fleet)
            caplog.clear()
            with caplog.at_level("INFO"):
                res = await ContainerDownloadSpeedCheck().run(ctx)
            expected = Msg.OK  # a reset upload is a node-side reading, judged like a slow one
            assert res.passed and res.event.reason_code == expected.reason
            assert saved_streak(redis)["first_failed_at"] is None
            logged = next(r for r in caplog.records if "CONTAINER_DOWNLOAD_SPEED" in r.getMessage())
            assert logged.msg.extra["would_fail"] == ["pypi" if stdout is PYPI_ONLY_SLOW else "cf_up"]
            assert json.loads(fleet.fleet["pypi"][-1][1])[0] == ctx.miner_hotkey
    with flags(enforced=False):
        ctx, _, _ = make_ctx(SLOW)
        res = await ContainerDownloadSpeedCheck().run(ctx)
        assert res.event.reason_code == Msg.SLOW_ONCE.reason


async def test_endpoint_unreachable_counts_only_when_the_validator_reaches_it():
    with flags(reachable=True):
        ctx, _, redis = make_ctx(DNS_DOWN)
        res = await ContainerDownloadSpeedCheck().run(ctx)
        assert res.event.reason_code == Msg.SLOW_ONCE.reason
        assert res.event.what_we_saw["endpoints"][0]["error"] == "dns_failed"
    with flags(reachable=False):
        ctx, _, redis = make_ctx(DNS_DOWN)
        res = await ContainerDownloadSpeedCheck().run(ctx)
        assert res.passed and res.event.reason_code == Msg.UNMEASURED.reason
        assert saved_streak(redis)["first_failed_at"] is None


@pytest.mark.parametrize(
    "stderr",
    [
        "wget: error getting response: Connection reset by peer",
        "ssl_client: SSL_connect: unexpected eof while reading",
        "net/http: TLS handshake timeout",
        "wget: connection closed prematurely",
    ],
)
async def test_connection_reset_counts_only_when_the_validator_reaches_it(stderr):
    cut = RENTALS + line("pypi", 0, 0.2, 1, stderr) + line("hf", CAP_BYTES, 1.0, 0)
    assert parse_download_speed(cut)[0].error == "connection_reset"
    with flags(reachable=True):
        ctx, _, _ = make_ctx(cut)
        res = await ContainerDownloadSpeedCheck().run(ctx)
        assert res.event.reason_code == Msg.SLOW_ONCE.reason
    with flags(reachable=False):
        ctx, _, redis = make_ctx(cut)
        res = await ContainerDownloadSpeedCheck().run(ctx)
        assert res.passed and res.event.reason_code == Msg.UNMEASURED.reason
        assert saved_streak(redis)["first_failed_at"] is None


async def test_container_that_did_not_run_is_no_verdict():
    with flags():
        ctx, _, _ = make_ctx("docker: Error response from daemon: unknown runtime")
        res = await ContainerDownloadSpeedCheck().run(ctx)
    assert res.passed and res.event.reason_code == Msg.UNMEASURED.reason


async def test_rented_and_filler_nodes_are_skipped():
    pod = RentedExecutorsResponse(
        executors={
            EXECUTOR.uuid: RentedExecutor(
                miner_hotkey="miner-hotkey",
                executor_ip_address=EXECUTOR.address,
                executor_ip_port=str(EXECUTOR.port),
                pods=[RentedPod(pod_id="p1", container_name="pod_p1")],
            )
        }
    )
    filler = RentedExecutorsResponse(
        executors={}, all_filler_containers_by_executor={EXECUTOR.uuid: ["filler_1"]}
    )
    with flags():
        for rented_data in (pod, filler):
            ctx, runner, _ = make_ctx(rented_data=rented_data)
            res = await ContainerDownloadSpeedCheck().run(ctx)
            assert not runner.commands and res.event.reason_code == Msg.SKIPPED.reason


async def test_a_node_copying_the_uuid_cannot_fail_the_owner():
    with flags() as clock:
        redis = FakeRedis()
        copycat = make_context(
            state=build_state(sysbox_runtime=True),
            runner=FakeRunner(SLOW, SLOW),
            services=build_services(redis=redis),
            miner_hotkey="copycat-hotkey",
        )
        check = ContainerDownloadSpeedCheck()
        await check.run(copycat)
        clock.now += 31 * 60
        assert not (await check.run(copycat)).passed

        ctx, _, _ = make_ctx(FAST, redis=redis)
        res = await check.run(ctx)
    assert res.passed and res.event.reason_code == Msg.OK.reason


def test_the_upload_body_has_no_nul_bytes(tmp_path):
    # BusyBox wget sends a --post-file body through strlen(), so a NUL body goes out empty and the upload reads fast
    import os
    import subprocess

    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "timeout").write_text('#!/bin/sh\nshift\nexec "$@"\n')
    (stub / "wget").write_text(
        '#!/bin/sh\nfor a; do case "$a" in --post-file=*) cp "${a#--post-file=}" "$OUT";; esac; done\nexit 0\n'
    )
    for f in stub.iterdir():
        f.chmod(0o755)
    out = tmp_path / "body"
    env = {**os.environ, "PATH": f"{stub}:{os.environ['PATH']}", "OUT": str(out)}
    subprocess.run(["sh", "-c", module._FETCH_SCRIPT], env=env, check=True, capture_output=True, timeout=60)
    body = out.read_bytes()
    assert len(body) == module.CAP_BYTES and b"\0" not in body


async def test_the_fleet_control_counts_each_other_node_once_by_its_latest_reading():
    # each other node counts once, by its latest reading in the window
    with flags():
        fleet = FleetRedis(pypi=(0, 30), hf=(0, 30), cf_up=(0, 30))
        for n in range(3):
            for k in range(6):
                at = Clock.now - 3000 + k * 300
                fleet.fleet["pypi"].append((at, member("5Slow", f"slow-{n}", at, 1)))
        ctx, _, _ = make_ctx(PYPI_ONLY_SLOW, redis=fleet)
        res = await ContainerDownloadSpeedCheck().run(ctx)
        assert res.event.reason_code == Msg.SLOW_ONCE.reason
    with flags():
        # a node that read slow and then fast counts as fast
        fleet = FleetRedis(pypi=(10, 30), hf=(0, 30), cf_up=(0, 30))
        for i in range(10):
            fleet.fleet["pypi"].append((Clock.now - 30, member(f"5Other{i % 7}", f"node-{i}", Clock.now - 30, 0)))
        ctx, _, _ = make_ctx(PYPI_ONLY_SLOW, redis=fleet)
        res = await ContainerDownloadSpeedCheck().run(ctx)
        assert res.event.reason_code == Msg.SLOW_ONCE.reason


async def test_a_cycle_this_check_ends_still_sends_the_slow_download():
    # DAH-7387: published where the cycle's specs leave, so the listing keeps the reading of a node this check fails
    with flags() as clock, patch.dict(module._UNSAVED_DOWNLOADS, clear=True):
        slow = SLOW + "lium_path_long bytes=625000 start=1.0 end=11.0\n"
        ctx, _, _ = make_ctx(slow, slow)
        check = ContainerDownloadSpeedCheck()
        await check.run(ctx)
        clock.now += 31 * 60
        ended = await check.run(ctx)
        result = await ResultHandler(ctx.services.redis, dry_run=True).handle_result(
            context=ctx,
            miner_info=SimpleNamespace(miner_hotkey=ctx.miner_hotkey, job_batch_id="b"),
            executor_info=ctx.executor,
            verified_job_info={},
            log_text="x",
            success=False,
            validation_event=ended.event,
        )
    assert ended.passed is False and result.spec["container_download_mbps"] == 0.5
