"""GpuThermalThrottleCheck and the scrape readings it needs (support ticket-0492).

Two rented H100s ran at 345-650 MHz under 92-100% load for two days (healthy ~1980 MHz) with SW thermal
slowdown at 86-87 C. The scrape kept only the clock, and no check looked at temperature or the clocks-event
reasons. The check is non-fatal and observe-only: a warning event, the score unchanged.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import json

import pytest
from neurons.validators.tests.helpers import (
    FakeRedis,
    build_scrape_namespace,
    build_services,
    build_state,
)
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse
from services.task.availability import APPLIES_WHEN_FREE, AvailabilityErrorCode, availability_errors
from services.task.checks import gpu_thermal_throttle
from services.task.checks.gpu_thermal_throttle import GpuThermalThrottleCheck
from services.task.checks.rented_gpu_drop import RentedGpuDropCheck
from services.task.messages import GpuThermalThrottleMessages as Msg
from services.task.pipeline_factory import PipelineFactory
from services.task.service import settle_availability_errors

SRC = Path(__file__).resolve().parents[1] / "src"

SW_THERMAL = 0x20
HW_THERMAL = 0x40
HW_SLOWDOWN = 0x8
SW_POWER_CAP = 0x4
GPU_IDLE = 0x1


def h100(**overrides: Any) -> dict[str, Any]:
    """One gpu_details row as MachineSpecScrapeCheck leaves it, healthy and busy."""
    row: dict[str, Any] = {
        "name": "NVIDIA H100 80GB HBM3",
        "uuid": "GPU-aaaa",
        "gpu_utilization": 98,
        "graphics_speed": 1980,
        "max_graphics_speed": 1980,
        "temperature": 62,
        "clocks_event_reasons": 0,
    }
    row.update(overrides)
    return row


class LoadRunner:
    """DAH-6469: the validator's load runs until the kill command; the scrape under it reads these rows.

    readings None: the scrape under the load decrypts nothing. load_ends_early: the load exits on its own (a fault,
    an error) before the reading comes back."""

    def __init__(self, *readings: dict[str, Any], scrape_nothing: bool = False, load_ends_early: bool = False):
        self.readings = None if scrape_nothing else list(readings)
        self.load_ends_early = load_ends_early
        self.calls: list[str] = []
        self.timeouts: list[float] = []
        self.killed = asyncio.Event()
        self.scraped_under_load: list[bool] = []

    async def run(self, cmd, *, timeout=60, check=False, retryable=True, stdin_text=None):
        self.calls.append(cmd)
        self.timeouts.append(timeout)
        if cmd.startswith("pkill"):
            self.killed.set()
            return SimpleNamespace(stdout="", stderr="", exit_code=0, success=True, duration_ms=1)
        if not self.load_ends_early:
            await self.killed.wait()
        return SimpleNamespace(stdout="", stderr="", exit_code=-1, success=False, duration_ms=1)

    async def scrape(self, timeout: int) -> list[dict[str, Any]]:
        if self.load_ends_early:
            await asyncio.sleep(0)  # the load exits while the scrape runs
        self.scraped_under_load.append(not self.killed.is_set())
        return self.readings or []


@pytest.fixture(autouse=True)
def _no_warmup_wait(monkeypatch):
    monkeypatch.setattr(gpu_thermal_throttle, "LOAD_WARMUP_SECONDS", 0)
    monkeypatch.setattr(gpu_thermal_throttle, "scrape_gpu_details", lambda ctx, timeout: ctx.runner.scrape(timeout))


async def run(
    context_factory,
    *rows: dict[str, Any],
    rented: bool = False,
    rental_hotkey: str = "miner-hotkey",
    redis=None,
    runner=None,
):
    rented_data = None
    if rented:
        pod = {"pod_id": "pod-1", "container_name": "c", "gpu_count": 1}
        executor = RentedExecutor.model_validate(
            {
                "miner_hotkey": rental_hotkey,
                "executor_ip_address": "1.2.3.4",
                "executor_ip_port": "8080",
                "pods": [pod],
            }
        )
        rented_data = RentedExecutorsResponse(executors={context_factory().executor.uuid: executor})
    ctx = context_factory(
        state=build_state(gpu_details=list(rows), rented_data=rented_data),
        services=build_services(redis=redis or FakeRedis()),
        # a scrape under the load that reads nothing by default: the hold behaves as before DAH-6469
        runner=runner or LoadRunner(scrape_nothing=True),
    )
    return await GpuThermalThrottleCheck().run(ctx)


# --------------------------------------------------------------------------------------------------
# flagged
# --------------------------------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_the_ticket_reading_is_flagged(context_factory):
    # Arrange: the incident as the renter's nvidia-smi showed it
    row = h100(
        graphics_speed=345, temperature=87, gpu_utilization=100, clocks_event_reasons=SW_THERMAL
    )

    # Act
    result = await run(context_factory, row)

    # Assert: an unrented node fails with score 0 until the cooling is fixed
    assert result.passed is False
    assert result.event.reason_code == Msg.COLLAPSED.reason
    assert result.updates["score"] == 0.0
    gpu = result.event.what_we_saw["gpus"][0]
    assert gpu["uuid"] == "GPU-aaaa"
    assert gpu["temperature_c"] == 87
    assert gpu["graphics_clock_mhz"] == 345
    assert gpu["clocks_event_reasons"] == "0x20"
    assert gpu["reasons"] == ["sw_thermal_slowdown", "clock_below_half_of_max"]
    assert gpu["collapsed"] is True


@pytest.mark.asyncio
async def test_a_collapsed_gpu_on_a_rented_node_only_warns(context_factory):
    row = h100(graphics_speed=345, temperature=95, clocks_event_reasons=SW_THERMAL | HW_THERMAL)

    result = await run(context_factory, row, rented=True)

    assert result.passed is True
    assert result.event.reason_code == Msg.THROTTLED.reason


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bits", "name"),
    [
        (SW_THERMAL, "sw_thermal_slowdown"),
        (HW_THERMAL, "hw_thermal_slowdown"),
        (HW_SLOWDOWN, "hw_slowdown"),
    ],
)
async def test_a_thermal_or_slowdown_bit_alone_is_flagged(context_factory, bits, name):
    # a mild throttle the matmul tolerance lets through: clock still above half of max
    result = await run(context_factory, h100(graphics_speed=1700, clocks_event_reasons=bits))

    assert result.event.reason_code == Msg.THROTTLED.reason
    assert result.event.what_we_saw["gpus"][0]["reasons"] == [name]


@pytest.mark.asyncio
async def test_a_collapsed_clock_is_flagged_when_the_driver_reports_no_reasons(context_factory):
    result = await run(context_factory, h100(graphics_speed=650, clocks_event_reasons=None))

    assert result.event.reason_code == Msg.THROTTLED.reason
    assert result.event.what_we_saw["gpus"][0]["reasons"] == ["clock_below_half_of_max"]


@pytest.mark.asyncio
async def test_only_the_throttled_card_of_a_multi_gpu_node_is_listed(context_factory):
    result = await run(
        context_factory,
        h100(uuid="GPU-ok"),
        h100(uuid="GPU-hot", graphics_speed=500, clocks_event_reasons=SW_THERMAL | HW_SLOWDOWN),
    )

    assert result.event.reason_code == Msg.COLLAPSED.reason
    assert result.event.what_we_saw["collapsed_count"] == 1
    assert [gpu["uuid"] for gpu in result.event.what_we_saw["gpus"]] == ["GPU-hot"]


# --------------------------------------------------------------------------------------------------
# pass
# --------------------------------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_a_healthy_busy_gpu_passes(context_factory):
    result = await run(context_factory, h100())

    assert result.passed is True
    assert result.event.reason_code == Msg.OK.reason


@pytest.mark.asyncio
async def test_an_idle_gpu_is_not_judged(context_factory):
    # an idle card drops its clock on purpose
    result = await run(
        context_factory,
        h100(gpu_utilization=0, graphics_speed=345, clocks_event_reasons=GPU_IDLE | SW_THERMAL),
    )

    assert result.event.reason_code == Msg.OK.reason


@pytest.mark.asyncio
async def test_a_low_clock_explained_by_a_power_cap_is_left_to_the_power_limit_check(
    context_factory,
):
    result = await run(context_factory, h100(graphics_speed=800, clocks_event_reasons=SW_POWER_CAP))

    assert result.event.reason_code == Msg.OK.reason


@pytest.mark.asyncio
async def test_a_low_clock_explained_by_a_lowered_power_limit_is_left_to_the_power_limit_check(context_factory):
    row = h100(graphics_speed=800, clocks_event_reasons=SW_POWER_CAP, power_limit=350, power_default_limit=700)

    result = await run(context_factory, row)

    assert result.event.reason_code == Msg.OK.reason


@pytest.mark.asyncio
async def test_a_power_cap_at_the_default_limit_holding_the_clock_under_half_is_flagged(context_factory):
    # ticket-1219: two of eight cards at SW power cap, ~720 MHz of ~2000, power limit 600 W = default
    row = h100(graphics_speed=720, clocks_event_reasons=SW_POWER_CAP, power_limit=600, power_default_limit=600)

    result = await run(context_factory, row)

    assert result.event.reason_code == Msg.THROTTLED.reason
    assert result.event.what_we_saw["gpus"][0]["reasons"] == ["clock_below_half_of_max"]


@pytest.mark.asyncio
async def test_a_power_cap_at_the_default_limit_is_never_a_collapse(context_factory):
    row = h100(graphics_speed=720, clocks_event_reasons=SW_POWER_CAP, power_limit=600, power_default_limit=600)

    result = await run(context_factory, row)

    assert result.passed
    assert result.event.reason_code != Msg.COLLAPSED.reason


@pytest.mark.asyncio
async def test_an_old_scrape_without_the_new_fields_passes(context_factory):
    # the rows a scrape from before this change leaves: no temperature, max clock or reasons
    row = h100(graphics_speed=345)
    for key in ("temperature", "max_graphics_speed", "clocks_event_reasons"):
        del row[key]

    result = await run(context_factory, row)

    assert result.passed is True
    assert result.event.reason_code == Msg.OK.reason


@pytest.mark.asyncio
async def test_no_gpu_details_passes(context_factory):
    result = await run(context_factory)

    assert result.event.reason_code == Msg.OK.reason


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "row",
    [
        h100(
            graphics_speed=1965, temperature=74, clocks_event_reasons=SW_THERMAL
        ),  # a thermal bit at full clock
        h100(
            graphics_speed=650, clocks_event_reasons=None
        ),  # a low clock the driver gives no reason for
    ],
)
async def test_only_a_collapse_with_a_slowdown_bit_fails(context_factory, row):
    result = await run(context_factory, row)

    assert result.passed is True
    assert result.event.reason_code == Msg.THROTTLED.reason


# --------------------------------------------------------------------------------------------------
# hold: a collapse is remembered until a busy clean reading (28 Oct, 8x H200 c63f453b)
# --------------------------------------------------------------------------------------------------
COLLAPSED_ROW = h100(graphics_speed=345, temperature=88, clocks_event_reasons=SW_THERMAL)
IDLE_ROW = h100(gpu_utilization=0, graphics_speed=345, clocks_event_reasons=GPU_IDLE)


def _hold_key(context_factory) -> str:
    ctx = context_factory()
    return f"{gpu_thermal_throttle.THERMAL_HOLD_KEY_PREFIX}:{ctx.miner_hotkey}:{ctx.executor.uuid}"


@pytest.mark.asyncio
async def test_a_rented_collapse_is_marked_and_only_warns(context_factory):
    redis = FakeRedis()

    result = await run(context_factory, COLLAPSED_ROW, rented=True, redis=redis)

    assert result.passed is True
    assert result.event.reason_code == Msg.THROTTLED.reason
    key = _hold_key(context_factory)
    assert json.loads(redis.store[key])["gpus"] == ["GPU-aaaa"]
    assert redis.ttl[key] == gpu_thermal_throttle.THERMAL_HOLD_SECONDS


@pytest.mark.asyncio
@pytest.mark.parametrize("first_rented", [True, False])
async def test_an_idle_cycle_after_a_collapse_is_held(context_factory, first_rented):
    redis = FakeRedis()
    await run(context_factory, COLLAPSED_ROW, rented=first_rented, redis=redis)

    result = await run(context_factory, IDLE_ROW, redis=redis)

    assert result.passed is False
    assert result.event.reason_code == Msg.COLLAPSED.reason
    assert result.updates["score"] == 0.0
    assert result.event.what_we_saw["held_from_rental"] is True
    assert result.event.what_we_saw["held_gpu_uuids"] == ["GPU-aaaa"]
    assert result.event.what_we_saw["held_since"]


@pytest.mark.asyncio
async def test_a_held_node_under_rental_still_only_warns(context_factory):
    redis = FakeRedis()
    await run(context_factory, COLLAPSED_ROW, redis=redis)

    result = await run(context_factory, IDLE_ROW, rented=True, redis=redis)

    assert result.passed is True
    assert _hold_key(context_factory) in redis.store


@pytest.mark.asyncio
async def test_a_busy_clean_reading_clears_the_hold(context_factory):
    redis = FakeRedis()
    await run(context_factory, COLLAPSED_ROW, rented=True, redis=redis)

    cleared = await run(context_factory, h100(), redis=redis)
    idle_after = await run(context_factory, IDLE_ROW, redis=redis)

    assert cleared.passed is True
    assert cleared.event.reason_code == Msg.OK.reason
    assert redis.store == {}
    assert idle_after.passed is True


@pytest.mark.asyncio
async def test_only_the_marked_gpu_that_read_clean_is_cleared(context_factory):
    redis = FakeRedis()
    await run(
        context_factory,
        {**COLLAPSED_ROW, "uuid": "GPU-a"},
        {**COLLAPSED_ROW, "uuid": "GPU-b"},
        rented=True,
        redis=redis,
    )

    result = await run(
        context_factory, h100(uuid="GPU-a"), h100(uuid="GPU-b", gpu_utilization=0), redis=redis
    )

    assert result.passed is False
    assert result.event.what_we_saw["held_gpu_uuids"] == ["GPU-b"]


@pytest.mark.asyncio
async def test_a_replaced_marked_gpu_is_cleared(context_factory):
    redis = FakeRedis()
    await run(context_factory, {**COLLAPSED_ROW, "uuid": "GPU-a"}, rented=True, redis=redis)

    result = await run(context_factory, h100(uuid="GPU-new", gpu_utilization=0), redis=redis)

    assert result.passed is True
    assert await redis.get(_hold_key(context_factory)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["graphics_speed", "max_graphics_speed", "clocks_event_reasons"])
async def test_a_busy_reading_missing_a_field_keeps_the_hold(context_factory, missing):
    # review: a reading judge_gpu cannot judge is not a clean one
    redis = FakeRedis()
    await run(context_factory, COLLAPSED_ROW, rented=True, redis=redis)
    row = h100()
    del row[missing]

    result = await run(context_factory, row, redis=redis)

    assert result.passed is False
    assert result.event.what_we_saw["held_gpu_uuids"] == ["GPU-aaaa"]


@pytest.mark.asyncio
async def test_a_row_without_a_uuid_drops_no_mark_as_replaced(context_factory):
    # review: one row with no uuid does not make the whole marked set look replaced
    redis = FakeRedis()
    await run(
        context_factory,
        {**COLLAPSED_ROW, "uuid": "GPU-a"},
        {**COLLAPSED_ROW, "uuid": "GPU-b"},
        rented=True,
        redis=redis,
    )
    no_uuid = h100(gpu_utilization=0)
    del no_uuid["uuid"]

    result = await run(context_factory, no_uuid, h100(uuid="GPU-a", gpu_utilization=0), redis=redis)

    assert result.passed is False
    assert result.event.what_we_saw["held_gpu_uuids"] == ["GPU-a", "GPU-b"]


@pytest.mark.asyncio
@pytest.mark.parametrize("held", [False, True])
async def test_a_collapse_fail_hides_the_node_at_once(context_factory, held):
    # review: an availability entry as GpuLossHoldCheck's, on a fresh collapse and on a held cycle
    redis = FakeRedis()
    if held:
        await run(context_factory, COLLAPSED_ROW, rented=True, redis=redis)

    result = await run(context_factory, IDLE_ROW if held else COLLAPSED_ROW, redis=redis)

    assert result.passed is False
    [entry] = availability_errors([result.event])
    assert entry.reason_code == AvailabilityErrorCode.GPU_THERMAL_COLLAPSE
    assert (entry.reach_source, entry.reach_target) == ("validator", "gpu")
    assert entry.what_we_saw.get("held_from_rental", False) is held
    if held:
        # a retained hold may be a power brake at full clock: no cycle reading names a collapse (QA 6225328924)
        assert result.event.event == entry.message == Msg.COLLAPSED.event
        assert "collapsed" not in entry.message


@pytest.mark.asyncio
async def test_a_rented_collapse_warning_is_no_availability_entry(context_factory):
    result = await run(context_factory, COLLAPSED_ROW, rented=True)

    assert availability_errors([result.event]) == []


@pytest.mark.asyncio
async def test_a_redis_outage_is_no_hold(context_factory):
    # read fails: no hold; write fails: the collapse verdict stands; neither raises
    redis = FakeRedis(failing=True)

    idle = await run(context_factory, IDLE_ROW, redis=redis)
    collapsed = await run(context_factory, COLLAPSED_ROW, redis=redis)
    rented = await run(context_factory, COLLAPSED_ROW, rented=True, redis=redis)

    assert idle.passed is True
    assert idle.event.reason_code == Msg.OK.reason
    assert collapsed.event.reason_code == Msg.COLLAPSED.reason
    assert rented.event.reason_code == Msg.THROTTLED.reason


@pytest.mark.asyncio
async def test_a_dry_run_writes_no_hold(context_factory, monkeypatch):
    monkeypatch.setattr(gpu_thermal_throttle.settings, "DRY_RUN", True)
    redis = FakeRedis()

    await run(context_factory, COLLAPSED_ROW, rented=True, redis=redis)

    assert redis.store == {}


# --------------------------------------------------------------------------------------------------
# pipelines
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "build",
    [
        PipelineFactory.build_checks,
        PipelineFactory.build_fast_path_checks,
        PipelineFactory.build_dry_run_checks,
    ],
)
def test_the_check_runs_right_after_the_rented_gpu_drop_check(build):
    # before the rented short-circuit, so rented nodes are judged too (fabric port check, GPU loss hold between)
    ids = [check.check_id for check in build()]

    assert ids.index(GpuThermalThrottleCheck.check_id) == ids.index(RentedGpuDropCheck.check_id) + 3


# --------------------------------------------------------------------------------------------------
# scrape: the clocks-event reasons fall back to the pre-535 name
# --------------------------------------------------------------------------------------------------
class _FakeNvmlError(Exception):
    pass


def test_clocks_event_reasons_fall_back_to_the_throttle_reasons_call():
    calls: list[str] = []

    def fake_pointer(name):
        calls.append(name)
        if name == "nvmlDeviceGetCurrentClocksEventReasons":
            raise _FakeNvmlError(name)

        def fn(handle, reasons_ref):
            reasons_ref._obj.value = SW_THERMAL
            return 0

        return fn

    import ctypes

    scrape = build_scrape_namespace(
        SRC / "miner_jobs" / "machine_scrape.py",
        {"nvmlDeviceGetClocksEventReasons"},
        {
            "c_ulonglong": ctypes.c_ulonglong,
            "byref": ctypes.byref,
            "NVMLError": _FakeNvmlError,
            "_nvmlGetFunctionPointer": fake_pointer,
            "_nvmlCheckReturn": lambda ret: None,
        },
    )

    assert scrape["nvmlDeviceGetClocksEventReasons"](object()) == SW_THERMAL
    assert calls == [
        "nvmlDeviceGetCurrentClocksEventReasons",
        "nvmlDeviceGetCurrentClocksThrottleReasons",
    ]


@pytest.mark.asyncio
async def test_a_collapsed_gpu_under_another_miners_rental_on_a_different_endpoint_fails(context_factory):
    # DAH-4263: another miner's rental on a different endpoint is not this node's rental.
    row = h100(graphics_speed=345, temperature=95, clocks_event_reasons=SW_THERMAL | HW_THERMAL)

    result = await run(context_factory, row, rented=True, rental_hotkey="other-miner-hotkey")

    assert result.passed is False


# --- the event names the cause the driver reports, never heat for a slowdown it does not call thermal ---------

HW_POWER_BRAKE = 0x80
# the brake as the incident and the prod log replay show it: always with HW_SLOWDOWN (review 6223273500)
LOGGED_BRAKE = HW_SLOWDOWN | HW_POWER_BRAKE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bits", "causes", "title", "fix"),
    [
        (SW_THERMAL, ["thermal"], "GPU clock collapsed by overheating", "Fix the cooling"),
        (HW_SLOWDOWN | HW_THERMAL, ["thermal"], "GPU clock collapsed by overheating", "Fix the cooling"),
        (HW_SLOWDOWN | HW_POWER_BRAKE, ["power_brake"], "GPU clock collapsed by a power brake", "power supply"),
        (HW_SLOWDOWN, ["hw_slowdown"], "GPU clock collapsed by a hardware slowdown", "without saying why"),
        (
            SW_THERMAL | HW_SLOWDOWN | HW_POWER_BRAKE,
            ["thermal", "power_brake"],
            "GPU clock collapsed by overheating and a power brake",
            "power supply",
        ),
    ],
    ids=["sw-thermal", "hw-thermal", "power-brake", "hw-slowdown-only", "thermal-and-brake"],
)
async def test_a_collapse_names_the_cause_from_the_reason_bits(context_factory, bits, causes, title, fix):
    result = await run(context_factory, h100(graphics_speed=500, clocks_event_reasons=bits))

    assert result.passed is False  # the block is the same for every cause
    assert result.event.reason_code == Msg.COLLAPSED.reason
    assert result.event.what_we_saw["gpus"][0]["causes"] == causes
    assert result.event.event == title
    assert fix in result.event.remediation
    if "thermal" not in causes:
        assert "cooling" not in result.event.remediation.split("power supply")[0]
    # several causes at once: each fix stands, none tells the provider to rule another out
    assert "not the cooling" not in result.event.remediation
    for cause in causes:
        assert gpu_thermal_throttle.CAUSES[cause][1] in result.event.remediation
    # the portal shows the availability entry's message: it must name the same cause
    entry = next(e for e in availability_errors([result.event]) if e.reason_code == Msg.COLLAPSED.reason)
    assert entry.message == title


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("row", "causes", "title"),
    [
        (
            h100(graphics_speed=720, clocks_event_reasons=SW_POWER_CAP, power_limit=600, power_default_limit=600),
            ["power_cap"],
            "GPU throttled under load by its power cap",
        ),
        (h100(graphics_speed=650, clocks_event_reasons=None), ["low_clock"], "GPU throttled under load by an unreported cause"),
        (h100(graphics_speed=1700, clocks_event_reasons=HW_SLOWDOWN), ["hw_slowdown"], "GPU throttled under load by a hardware slowdown"),
    ],
    ids=["power-cap-at-default", "no-reason", "hw-slowdown-near-full-clock"],
)
async def test_a_warning_names_the_cause_from_the_reason_bits(context_factory, row, causes, title):
    result = await run(context_factory, row)

    assert result.passed is True
    assert result.event.reason_code == Msg.THROTTLED.reason
    assert result.event.what_we_saw["gpus"][0]["causes"] == causes
    assert result.event.event == title


# --------------------------------------------------------------------------------------------------
# DAH-7770: a hardware power brake at full reported clock
# --------------------------------------------------------------------------------------------------
def _brake_key(context_factory) -> str:
    ctx = context_factory()
    return f"{gpu_thermal_throttle.BRAKE_SEEN_KEY_PREFIX}:{ctx.miner_hotkey}:{ctx.executor.uuid}"


@pytest.mark.asyncio
@pytest.mark.parametrize("bits", [LOGGED_BRAKE, LOGGED_BRAKE | SW_POWER_CAP], ids=["0x88", "0x8c"])
async def test_a_power_brake_at_full_clock_warns_then_collapses_on_the_next_busy_reading(context_factory, bits):
    # Arrange: the incident's reading, all at the max clock
    redis = FakeRedis()
    braked = h100(clocks_event_reasons=bits)

    # Act
    first = await run(context_factory, braked, redis=redis)
    second = await run(context_factory, braked, redis=redis)

    # Assert
    assert first.passed is True
    assert first.event.reason_code == Msg.THROTTLED.reason
    assert first.event.what_we_saw["gpus"][0]["causes"] == ["power_brake"]
    assert second.passed is False
    assert second.event.reason_code == Msg.COLLAPSED.reason
    # the clock never dropped, so the title does not say it collapsed (review 6205112533)
    assert second.event.event == "GPU held back by a power brake"
    assert json.loads(redis.store[_hold_key(context_factory)])["gpus"] == ["GPU-aaaa"]


@pytest.mark.asyncio
async def test_a_bare_power_brake_bit_only_warns_however_often_it_is_seen(context_factory):
    # 0x80 without HW_SLOWDOWN is never logged on main, so its prod count is unknown: it warns, never holds
    redis = FakeRedis()
    braked = h100(clocks_event_reasons=HW_POWER_BRAKE)

    first = await run(context_factory, braked, redis=redis)
    second = await run(context_factory, braked, redis=redis)

    assert first.event.reason_code == Msg.THROTTLED.reason
    assert first.event.what_we_saw["gpus"][0]["causes"] == ["power_brake"]
    assert second.passed is True
    assert second.event.reason_code == Msg.THROTTLED.reason
    assert _hold_key(context_factory) not in redis.store
    assert _brake_key(context_factory) not in redis.store


@pytest.mark.asyncio
async def test_an_isolated_power_brake_followed_by_a_clean_reading_is_never_held(context_factory):
    redis = FakeRedis()

    await run(context_factory, h100(clocks_event_reasons=LOGGED_BRAKE), redis=redis)
    clean = await run(context_factory, h100(), redis=redis)
    braked_again = await run(context_factory, h100(clocks_event_reasons=LOGGED_BRAKE), redis=redis)

    assert clean.event.reason_code == Msg.OK.reason
    assert braked_again.passed is True
    assert braked_again.event.reason_code == Msg.THROTTLED.reason
    assert _hold_key(context_factory) not in redis.store


@pytest.mark.asyncio
async def test_an_idle_reading_between_two_braked_ones_keeps_the_first_sighting(context_factory):
    redis = FakeRedis()

    await run(context_factory, h100(clocks_event_reasons=LOGGED_BRAKE), redis=redis)
    idle = await run(context_factory, IDLE_ROW, redis=redis)
    second = await run(context_factory, h100(clocks_event_reasons=LOGGED_BRAKE), redis=redis)

    assert idle.event.reason_code == Msg.OK.reason
    assert second.event.reason_code == Msg.COLLAPSED.reason


@pytest.mark.asyncio
async def test_a_confirmed_brake_on_a_rented_node_only_warns_and_holds_it_for_when_it_is_free(context_factory):
    redis = FakeRedis()
    braked = h100(clocks_event_reasons=LOGGED_BRAKE)

    await run(context_factory, braked, rented=True, redis=redis)
    rented = await run(context_factory, braked, rented=True, redis=redis)
    free = await run(context_factory, IDLE_ROW, redis=redis)

    assert rented.passed is True
    assert rented.event.reason_code == Msg.THROTTLED.reason
    assert free.passed is False
    assert free.event.what_we_saw["held_gpu_uuids"] == ["GPU-aaaa"]


@pytest.mark.asyncio
async def test_a_held_card_still_braking_at_full_clock_does_not_clear_the_hold(context_factory):
    redis = FakeRedis()
    await run(context_factory, COLLAPSED_ROW, rented=True, redis=redis)

    result = await run(context_factory, h100(clocks_event_reasons=HW_POWER_BRAKE), redis=redis)

    assert result.passed is False
    assert result.event.what_we_saw["held_gpu_uuids"] == ["GPU-aaaa"]


@pytest.mark.asyncio
async def test_a_held_card_braking_under_the_validators_load_stays_collapsed(context_factory):
    redis = FakeRedis()
    braked = h100(clocks_event_reasons=LOGGED_BRAKE)
    await run(context_factory, braked, redis=redis)
    await run(context_factory, braked, redis=redis)

    result = await run(context_factory, IDLE_ROW, redis=redis, runner=LoadRunner(braked))

    assert result.passed is False
    assert result.event.what_we_saw["collapsed_count"] == 1


@pytest.mark.asyncio
async def test_a_clean_reading_under_the_validators_load_forgets_the_brake_sightings(context_factory):
    # review 6226933548: the load's clean reading clears the hold as the cycle's own does, so the next brake only warns
    redis = FakeRedis()
    braked = h100(clocks_event_reasons=LOGGED_BRAKE)
    await run(context_factory, braked, redis=redis)
    await run(context_factory, braked, redis=redis)

    recovered = await run(context_factory, IDLE_ROW, redis=redis, runner=LoadRunner(h100()))
    forgotten = _brake_key(context_factory) not in redis.store
    first = await run(context_factory, braked, redis=redis)
    second = await run(context_factory, braked, redis=redis)

    assert recovered.passed is True
    assert forgotten
    assert first.passed is True
    assert first.event.reason_code == Msg.THROTTLED.reason
    assert second.passed is False
    assert second.event.reason_code == Msg.COLLAPSED.reason


@pytest.mark.asyncio
async def test_a_sighting_older_than_a_day_does_not_confirm_even_when_another_gpu_renews_the_key(
    context_factory, monkeypatch
):
    # review 6227962266: A braked at 0 h, B at 20 h, A at 40 h is two separate brakes of A, not one confirmed
    redis = FakeRedis()
    braked_a = h100(clocks_event_reasons=LOGGED_BRAKE)
    braked_b = h100(uuid="GPU-bbbb", clocks_event_reasons=LOGGED_BRAKE)
    idle_a = dict(IDLE_ROW)
    idle_b = h100(uuid="GPU-bbbb", gpu_utilization=0, graphics_speed=345, clocks_event_reasons=GPU_IDLE)
    clock = {"now": 1_000_000.0}
    monkeypatch.setattr(gpu_thermal_throttle, "_now", lambda: clock["now"])

    await run(context_factory, braked_a, idle_b, redis=redis)
    clock["now"] += 20 * 3600
    await run(context_factory, idle_a, braked_b, redis=redis)
    clock["now"] += 20 * 3600
    result = await run(context_factory, braked_a, idle_b, redis=redis)

    assert result.passed is True
    assert result.event.reason_code == Msg.THROTTLED.reason


@pytest.mark.asyncio
async def test_the_power_cap_bit_alone_at_full_clock_is_no_brake(context_factory):
    # a capped card (the PEARL filler's lowered limit) reports SW_POWER_CAP, never the brake
    redis = FakeRedis()
    capped = h100(clocks_event_reasons=SW_POWER_CAP, power_limit=490, power_default_limit=700)

    await run(context_factory, capped, redis=redis)
    second = await run(context_factory, capped, redis=redis)

    assert second.event.reason_code == Msg.OK.reason
    assert redis.store == {}


@pytest.mark.asyncio
async def test_a_dry_run_writes_no_brake_sighting(context_factory, monkeypatch):
    monkeypatch.setattr(gpu_thermal_throttle.settings, "DRY_RUN", True)
    redis = FakeRedis()

    await run(context_factory, h100(clocks_event_reasons=LOGGED_BRAKE), redis=redis)

    assert _brake_key(context_factory) not in redis.store


# --------------------------------------------------------------------------------------------------
# DAH-8845: a 700 W module that reaches its power cap under half its clock
# --------------------------------------------------------------------------------------------------
def capped_module(**overrides: Any) -> dict[str, Any]:
    return h100(
        **{
            "graphics_speed": 600,
            "clocks_event_reasons": SW_POWER_CAP,
            "power_limit": 630,
            "power_default_limit": 700,
            **overrides,
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [490, 630, 700])
async def test_a_module_under_half_its_clock_at_its_power_cap_warns_then_collapses(context_factory, limit):
    redis = FakeRedis()

    first = await run(context_factory, capped_module(power_limit=limit), redis=redis)
    second = await run(context_factory, capped_module(power_limit=limit), redis=redis)

    assert first.passed is True
    assert first.event.reason_code == Msg.THROTTLED.reason
    assert first.event.what_we_saw["gpus"][0]["causes"] == ["power_cap"]
    assert second.passed is False
    assert second.event.reason_code == Msg.COLLAPSED.reason
    assert second.event.event == "GPU clock collapsed by its power cap"
    assert json.loads(redis.store[_hold_key(context_factory)])["gpus"] == ["GPU-aaaa"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "row",
    [
        capped_module(power_limit=490, graphics_speed=1290),  # healthy at 70% of its power
        capped_module(power_limit=420),  # capped lower than that: GpuPowerLimitCheck judges the cap
        capped_module(power_limit=490, power_default_limit=600),  # another model: some run so when healthy
    ],
    ids=["healthy", "lower-cap", "other-model"],
)
async def test_a_capped_card_that_is_no_slow_module_passes_however_often_it_is_seen(context_factory, row):
    redis = FakeRedis()

    results = [await run(context_factory, row, redis=redis) for _ in range(2)]

    assert [result.event.reason_code for result in results] == [Msg.OK.reason] * 2


@pytest.mark.asyncio
async def test_a_slow_module_on_a_rented_node_only_warns_and_is_held_once_free(context_factory):
    redis = FakeRedis()

    await run(context_factory, capped_module(), rented=True, redis=redis)
    rented = await run(context_factory, capped_module(), rented=True, redis=redis)
    free = await run(context_factory, IDLE_ROW, redis=redis)

    assert rented.passed is True
    assert rented.event.reason_code == Msg.THROTTLED.reason
    assert free.passed is False
    assert free.event.what_we_saw["held_gpu_uuids"] == ["GPU-aaaa"]


async def _sent(context_factory, result, ok: bool = True) -> list[dict] | None:
    """The availability entries the run that had this check result reports."""
    report = SimpleNamespace(availability_errors=None, session_lost_in_port_check=False, reached_the_node=None)
    ctx = context_factory(**result.updates)
    await settle_availability_errors(report, ok, [result.event], ctx, [], ctx.executor.uuid)
    return report.availability_errors


@pytest.mark.asyncio
async def test_a_rented_node_with_a_slow_module_takes_no_new_rental(context_factory):
    redis = FakeRedis()

    first = await run(context_factory, capped_module(), rented=True, redis=redis)
    confirmed = await run(context_factory, capped_module(), rented=True, redis=redis)
    # a light load at full clock proves nothing: a slow card runs so too
    light = await run(context_factory, h100(power_default_limit=700), rented=True, redis=redis)

    assert await _sent(context_factory, first) == []
    for result in (confirmed, light):
        assert result.passed is True and "score" not in result.updates
        [entry] = await _sent(context_factory, result)
        assert (entry["reason_code"], entry[APPLIES_WHEN_FREE]) == (AvailabilityErrorCode.GPU_THERMAL_COLLAPSE, True)
        assert entry["message"] == "GPU held back by its power cap"
        assert entry["remediation"].startswith("Wait until every rental on the node ends")
        assert entry["what_we_saw"]["held_gpu_uuids"] == ["GPU-aaaa"]
        # a run that stopped early keeps the list the backend stored, the marked entry with it
        assert await _sent(context_factory, result, ok=False) is None


@pytest.mark.asyncio
async def test_a_slow_module_clears_only_below_its_power_cap_under_the_validators_load(context_factory):
    # 28 Dec: 1800 MHz under this load, at the cap; a healthy module stays far below it
    redis = FakeRedis()
    await run(context_factory, capped_module(), rented=True, redis=redis)
    await run(context_factory, capped_module(), rented=True, redis=redis)

    slow = await run(context_factory, IDLE_ROW, redis=redis, runner=LoadRunner(capped_module(graphics_speed=1800)))
    repaired = await run(context_factory, IDLE_ROW, redis=redis, runner=LoadRunner(h100(power_default_limit=700)))
    rented_again = await run(context_factory, IDLE_ROW, rented=True, redis=redis)

    assert slow.passed is False
    assert slow.event.event == "GPU held back by its power cap"
    assert slow.event.what_we_saw["collapsed_count"] == 1
    assert repaired.passed is True
    assert await _sent(context_factory, rented_again) == []


@pytest.mark.asyncio
async def test_a_slow_module_stays_held_when_the_uncapped_probe_still_warns(context_factory):
    redis = FakeRedis()
    await run(context_factory, capped_module(), rented=True, redis=redis)
    await run(context_factory, capped_module(), rented=True, redis=redis)

    slow = await run(context_factory, IDLE_ROW, redis=redis, runner=LoadRunner(capped_module(clocks_event_reasons=0)))

    assert slow.passed is False
    assert slow.event.reason_code == Msg.COLLAPSED.reason
    assert json.loads(redis.store[_hold_key(context_factory)])["slow"] == ["GPU-aaaa"]

    clean = capped_module(graphics_speed=1800, clocks_event_reasons=0)
    recovered = await run(context_factory, IDLE_ROW, redis=redis, runner=LoadRunner(clean))

    assert recovered.event.reason_code == Msg.OK.reason
    assert _hold_key(context_factory) not in redis.store


@pytest.mark.asyncio
async def test_a_slow_module_at_its_cap_stays_held_without_the_default_limit(context_factory):
    redis = FakeRedis()
    await run(context_factory, capped_module(), rented=True, redis=redis)
    await run(context_factory, capped_module(), rented=True, redis=redis)

    row = capped_module(graphics_speed=1800, power_default_limit=None)
    still_slow = await run(context_factory, IDLE_ROW, redis=redis, runner=LoadRunner(row))

    assert still_slow.passed is False
    [entry] = await _sent(context_factory, still_slow, ok=False)
    assert entry["reason_code"] == AvailabilityErrorCode.GPU_THERMAL_COLLAPSE


@pytest.mark.asyncio
async def test_a_module_held_for_heat_is_kept_and_cleared_as_any_card(context_factory):
    redis = FakeRedis()
    hot = await run(context_factory, {**COLLAPSED_ROW, "power_default_limit": 700}, rented=True, redis=redis)

    cool = await run(context_factory, capped_module(graphics_speed=1290), rented=True, redis=redis)

    assert await _sent(context_factory, hot) == [] and await _sent(context_factory, cool) == []
    assert _hold_key(context_factory) not in redis.store


@pytest.mark.asyncio
async def test_another_model_at_its_power_cap_under_the_load_still_clears_the_hold(context_factory):
    redis = FakeRedis()
    await run(context_factory, COLLAPSED_ROW, redis=redis)
    other = capped_module(power_default_limit=600, graphics_speed=1800)

    result = await run(context_factory, IDLE_ROW, redis=redis, runner=LoadRunner(other))

    assert result.passed is True


# --------------------------------------------------------------------------------------------------
# DAH-6469: the validator loads a held node's cards itself
# --------------------------------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_a_clean_reading_under_the_load_clears_the_hold(context_factory):
    redis = FakeRedis()
    await run(context_factory, COLLAPSED_ROW, redis=redis)
    runner = LoadRunner(h100())

    result = await run(context_factory, IDLE_ROW, redis=redis, runner=runner)

    assert result.passed is True
    assert await redis.get(_hold_key(context_factory)) is None
    # the cards were read while the load still ran, and the load was killed before the check returned
    assert runner.scraped_under_load == [True]
    load, kill = runner.calls
    assert "--heat-seconds " in load and "--thermal" not in load
    assert kill == gpu_thermal_throttle.LOAD_KILL_COMMAND
    assert runner.killed.is_set()


@pytest.mark.asyncio
async def test_a_collapse_under_the_load_keeps_the_node_out(context_factory):
    redis = FakeRedis()
    await run(context_factory, COLLAPSED_ROW, redis=redis)

    result = await run(context_factory, IDLE_ROW, redis=redis, runner=LoadRunner(COLLAPSED_ROW))

    assert result.passed is False
    assert result.event.what_we_saw["collapsed_count"] == 1
    assert result.event.what_we_saw["load_probe"]["still_held"] == ["GPU-aaaa"]
    assert json.loads(redis.store[_hold_key(context_factory)])["gpus"] == ["GPU-aaaa"]


@pytest.mark.asyncio
async def test_a_card_seen_braked_before_that_brakes_again_under_the_load_collapses(context_factory):
    # review 6227927339: a card outside the hold, braked in an earlier cycle and again under the load, is confirmed
    redis = FakeRedis()
    braked_b = h100(uuid="GPU-bbbb", clocks_event_reasons=LOGGED_BRAKE)
    await run(context_factory, COLLAPSED_ROW, braked_b, redis=redis)

    idle_b = h100(uuid="GPU-bbbb", gpu_utilization=0, graphics_speed=345, clocks_event_reasons=GPU_IDLE)
    result = await run(context_factory, IDLE_ROW, idle_b, redis=redis, runner=LoadRunner(h100(), braked_b))

    assert result.passed is False
    assert result.event.reason_code == Msg.COLLAPSED.reason
    assert result.event.what_we_saw["collapsed_count"] == 1


@pytest.mark.asyncio
async def test_a_card_first_seen_braked_in_this_cycle_only_warns_under_the_load(context_factory):
    # the cycle's own scrape and the load reading are one sighting, not two cycles
    redis = FakeRedis()
    await run(context_factory, COLLAPSED_ROW, redis=redis)
    braked_b = h100(uuid="GPU-bbbb", clocks_event_reasons=LOGGED_BRAKE)

    result = await run(context_factory, IDLE_ROW, braked_b, redis=redis, runner=LoadRunner(h100(), braked_b))

    assert result.passed is True
    assert result.event.reason_code == Msg.THROTTLED.reason
    assert "GPU-bbbb" in json.loads(redis.store[_brake_key(context_factory)])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "runner",
    [
        LoadRunner(scrape_nothing=True),  # no payload decrypted
        LoadRunner(h100(gpu_utilization=10)),  # the load never showed
        LoadRunner(h100(uuid="GPU-other")),  # another card's reading does not clear this one
        # busy above half its clock but still braking for heat (H100, 7 Nov: cleared at 0.682 with the bit set)
        LoadRunner(h100(graphics_speed=1350, clocks_event_reasons=SW_THERMAL)),
        LoadRunner(h100(graphics_speed=1350, clocks_event_reasons=HW_THERMAL)),
        # a clean busy reading, but the load had already exited when it came back
        LoadRunner(h100(), load_ends_early=True),
    ],
)
async def test_a_reading_that_proves_nothing_keeps_the_hold(context_factory, runner):
    redis = FakeRedis()
    await run(context_factory, COLLAPSED_ROW, redis=redis)

    result = await run(context_factory, IDLE_ROW, redis=redis, runner=runner)

    assert result.passed is False
    assert result.event.what_we_saw["held_gpu_uuids"] == ["GPU-aaaa"]
    assert _hold_key(context_factory) in redis.store


@pytest.mark.asyncio
async def test_the_usage_checks_keep_the_scrape_from_before_the_load(context_factory):
    redis = FakeRedis()
    await run(context_factory, COLLAPSED_ROW, redis=redis)
    ctx = context_factory(
        state=build_state(gpu_details=[IDLE_ROW]),
        services=build_services(redis=redis),
        runner=LoadRunner(h100(gpu_utilization=100)),
    )

    await GpuThermalThrottleCheck().run(ctx)

    assert ctx.state.gpu_details == [IDLE_ROW]


@pytest.mark.asyncio
async def test_a_load_that_outlives_the_kill_is_cut_off(context_factory, monkeypatch):
    class StuckLoad(LoadRunner):
        async def run(self, cmd, **kwargs):
            if cmd.startswith("pkill"):
                self.calls.append(cmd)
                return SimpleNamespace(stdout="", stderr="no", exit_code=1, success=False, duration_ms=1)
            await asyncio.Event().wait()  # an SSH call that never returns

    monkeypatch.setattr(gpu_thermal_throttle, "LOAD_KILL_SECONDS", 0.01)
    redis = FakeRedis()
    await run(context_factory, COLLAPSED_ROW, redis=redis)

    result = await run(context_factory, IDLE_ROW, redis=redis, runner=StuckLoad(h100()))

    # the check returns, with the reading taken under the load
    assert result.passed is True


@pytest.mark.asyncio
async def test_the_load_runs_on_every_eligible_held_cycle(context_factory):
    redis = FakeRedis()
    await run(context_factory, COLLAPSED_ROW, redis=redis)
    runners = [LoadRunner(h100(graphics_speed=1350, clocks_event_reasons=SW_THERMAL)) for _ in range(3)]

    for runner in runners:
        await run(context_factory, IDLE_ROW, redis=redis, runner=runner)

    assert [runner.scraped_under_load for runner in runners] == [[True]] * 3


@pytest.mark.asyncio
async def test_a_busy_scrape_reading_with_the_thermal_bit_does_not_clear_the_hold(context_factory):
    redis = FakeRedis()
    await run(context_factory, COLLAPSED_ROW, redis=redis)

    result = await run(context_factory, h100(graphics_speed=1350, clocks_event_reasons=SW_THERMAL), redis=redis)

    assert result.passed is False
    assert result.event.what_we_saw["held_gpu_uuids"] == ["GPU-aaaa"]


@pytest.mark.asyncio
async def test_a_busy_scrape_reading_without_the_thermal_bit_clears_the_hold(context_factory):
    redis = FakeRedis()
    await run(context_factory, COLLAPSED_ROW, redis=redis)

    result = await run(context_factory, h100(clocks_event_reasons=SW_POWER_CAP), redis=redis)

    assert result.passed is True
    assert await redis.get(_hold_key(context_factory)) is None


@pytest.mark.asyncio
async def test_no_load_when_the_task_has_not_the_whole_sequence_left(context_factory, monkeypatch):
    redis = FakeRedis()
    await run(context_factory, COLLAPSED_ROW, redis=redis)
    monkeypatch.setattr(
        gpu_thermal_throttle, "task_seconds_left", lambda ctx: gpu_thermal_throttle._load_probe_seconds(ctx) - 1
    )
    runner = LoadRunner(h100())

    result = await run(context_factory, IDLE_ROW, redis=redis, runner=runner)

    assert runner.calls == []
    assert result.event.what_we_saw["held_gpu_uuids"] == ["GPU-aaaa"]


@pytest.mark.asyncio
async def test_no_load_without_a_hold_or_under_a_rental(context_factory):
    redis = FakeRedis()
    runner = LoadRunner(h100())
    await run(context_factory, IDLE_ROW, redis=redis, runner=runner)
    await run(context_factory, COLLAPSED_ROW, redis=redis, rented=True, runner=runner)
    await run(context_factory, IDLE_ROW, redis=redis, rented=True, runner=runner)

    assert runner.calls == []


@pytest.mark.asyncio
async def test_the_load_outlasts_the_warmup_and_the_slowest_scrape_and_fits_the_task(context_factory):
    import re

    from core.config import settings

    redis = FakeRedis()
    await run(context_factory, COLLAPSED_ROW, redis=redis)
    runner = LoadRunner(h100())
    await run(context_factory, IDLE_ROW, redis=redis, runner=runner)
    ctx = context_factory()
    timeout = gpu_thermal_throttle._scrape_timeout(ctx)

    heat = float(re.search(r"--heat-seconds (\d+)", runner.calls[0]).group(1))
    # the fault rounds, then the heat: still running when the slowest scrape returns, until the kill
    assert gpu_thermal_throttle.PROBE_SECONDS + heat >= gpu_thermal_throttle.LOAD_WARMUP_SECONDS + timeout
    # the executor task has room for the whole sequence: the load is skipped otherwise, never cut off
    assert gpu_thermal_throttle._load_probe_seconds(ctx) < settings.JOB_TIME_OUT - 120


def test_the_kill_pattern_matches_the_load_and_not_its_own_shell():
    import re

    pattern = re.compile(gpu_thermal_throttle.LOAD_PROCESS_PATTERN)
    assert pattern.search("/usr/bin/python3 -I - --seconds 4 --heat-seconds 544")
    assert not pattern.search(gpu_thermal_throttle.LOAD_KILL_COMMAND)
    # the ordinary fault probe of the same cycle is not touched
    assert not pattern.search("/usr/bin/python3 -I - --seconds 4")


def test_the_heat_phase_runs_dense_launches_until_its_seconds_are_up(monkeypatch):
    from miner_jobs import gpu_fault_probe as probe

    calls: list[str] = []
    cuda = SimpleNamespace(call=lambda name, *args, **kwargs: calls.append(name))
    monkeypatch.setattr(probe, "_load_kernels", lambda _cuda, ptx, kernels: {"k_heat": object()})
    monkeypatch.setattr(probe, "_launch", lambda *args: calls.append("launch"))

    report = probe.heat(cuda, None, 1 << 20, 0, 0.05)

    assert report["heat_launches"] >= 1
    assert report["heat_s"] >= 0.05
    assert calls.count("launch") == report["heat_launches"]


def test_a_heat_kernel_that_does_not_compile_is_reported_not_raised(monkeypatch):
    from miner_jobs import gpu_fault_probe as probe

    def refuse(*_args):
        raise probe.ProbeError("PTX JIT failed: CUDA_ERROR_INVALID_PTX")

    monkeypatch.setattr(probe, "_load_kernels", refuse)

    assert probe.heat(SimpleNamespace(call=None), None, 1 << 20, 0, 0.05) == {
        "heat_error": "PTX JIT failed: CUDA_ERROR_INVALID_PTX"
    }
