import time
from datetime import UTC, datetime

import pytest

from core.config import settings
from core.nvidia_driver import (
    DriverPolicy,
    branch_floor_hold_started,
    compliant_driver_version,
    driver_below_branch_floor,
    driver_below_listing_minimum,
    driver_below_minimum,
)
from incentive.default import get_min_driver_multiplier
from neurons.validators.src.services.task.checks.nvml_digest import NvmlDigestCheck
from neurons.validators.src.services.task.messages import NvmlDigestMessages as Msg

from tests.helpers import build_context_config, build_state

GOOD = "58fc46eefa8ebb265293556951a75a39:67185f510159acdc8f38b768b059bfb0f3ec5869baaffd1dc1c949e52012b18f"


@pytest.mark.parametrize(
    ("driver", "floor"),
    [
        ("580.95.05", "580.178.04"),
        ("580.159.03", "580.178.04"),
        ("580.178.04", None),
        ("580.200.01", None),
        ("590.48.01", "595.91.07"),  # no 590 floor listed: the next listed branch's floor applies
        ("595.71.05", "595.91.07"),
        ("595.91.07", None),
        ("600.10.01", "610.57.04"),
        ("610.43.02", "610.57.04"),
        ("610.57.04", None),
        ("615.71.09", None),
        ("620.10.01", None),  # newer than every listed branch
        ("575.57.08", "580.178.04"),  # older than every listed branch
        ("535.183.01", "580.178.04"),
        ("", None),
        ("unknown", None),
    ],
)
def test_the_floor_of_the_drivers_branch(driver, floor):
    assert driver_below_branch_floor(driver) == floor


def test_log_mode_changes_neither_the_minimum_nor_the_multiplier(monkeypatch):
    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE", "log")

    assert driver_below_minimum("580.95.05") is None
    assert get_min_driver_multiplier("580.95.05") == 1.0
    assert driver_below_minimum("575.57.08") == settings.MIN_NVIDIA_DRIVER_VERSION  # the old minimum still applies


def test_on_mode_counts_the_branch_floor_as_the_minimum(monkeypatch):
    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE", "on")
    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE_FROM", 0)

    assert driver_below_minimum("580.95.05") == "580.178.04"
    assert driver_below_minimum("590.48.01") == "595.91.07"
    assert driver_below_minimum("595.91.07") is None
    assert driver_below_minimum("575.57.08") == "580.178.04"  # never the lower network minimum: one upgrade, not two
    assert get_min_driver_multiplier("580.95.05") == 0.0
    assert get_min_driver_multiplier("580.95.05", is_rented=True) == 1.0


@pytest.mark.parametrize("enforced", [True, False])
@pytest.mark.parametrize(("driver", "paid"), [
    ("580.95.05", True),    # below the 580 floor only: the host cannot upgrade under the rental, the floor waits
    ("575.57.08", False),   # below the network minimum too, which the remainder was already held to
])
def test_a_partly_rented_split_nodes_free_remainder_is_held_to_the_network_minimum_only(
    monkeypatch, enforced, driver, paid
):
    from tests.test_split_remainder_port_floor import _make_job, _score

    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE", "on")
    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE_FROM", 0 if enforced else 2**62)
    job = _make_job(available_port_count=8, gpu_count=9, rented_gpu_count=1)
    job.nvidia_driver_version = driver

    _score(job)

    assert (job.incentive_idle > 0) is paid
    assert get_min_driver_multiplier(driver, is_split_remainder=True) == (1.0 if paid else 0.0)


def test_a_saved_cycle_replays_the_driver_verdict_it_was_scored_with(monkeypatch):
    from incentive.policy import ScoringPolicy

    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE", "log")
    saved = ScoringPolicy.current().model_dump_json()

    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE", "on")  # replayed after the floors went on
    replayed = ScoringPolicy.model_validate_json(saved).driver

    assert replayed.enforce_branch_floor is False
    assert replayed.branch_floors == settings.NVIDIA_DRIVER_BRANCH_FLOORS
    assert get_min_driver_multiplier("580.95.05", policy=replayed) == 1.0
    assert get_min_driver_multiplier("580.95.05") == 0.0  # the live rule


def test_before_the_hold_starts_the_floors_cost_the_idle_incentive_but_not_the_listing(monkeypatch):
    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE", "on")
    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE_FROM", int(time.time()) + 3600)

    assert get_min_driver_multiplier("580.95.05") == 0.0
    assert get_min_driver_multiplier("580.95.05", is_rented=True) == 1.0
    assert branch_floor_hold_started() is False
    assert driver_below_listing_minimum("580.95.05") is None
    assert driver_below_listing_minimum("575.57.08") == settings.MIN_NVIDIA_DRIVER_VERSION

    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE_FROM", 0)

    assert branch_floor_hold_started() is True
    assert driver_below_listing_minimum("580.95.05") == "580.178.04"


def test_the_estimate_driver_is_below_neither_floor(monkeypatch):
    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE", "on")
    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE_FROM", 0)

    assert driver_below_minimum(compliant_driver_version()) is None


def test_the_defaults_enforce_the_floors_and_hold_from_fri_18_dec_12_utc():
    fields = type(settings).model_fields
    assert fields["NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE"].default == "on"
    assert fields["NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE_FROM"].default == int(
        datetime(2026, 12, 18, 12, tzinfo=UTC).timestamp()
    )
    assert fields["NVIDIA_DRIVER_BRANCH_FLOORS"].default == "580.178.04,595.91.07,610.57.04,615.71.09"
    assert fields["MIN_NVIDIA_DRIVER_VERSION"].default == "580.65.06"


def test_a_captured_policy_keeps_its_mode_and_the_split_remainder_exemption(monkeypatch):
    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE", "log")
    before = DriverPolicy.current()
    assert before.enforce_branch_floor is False
    assert driver_below_minimum("580.95.05", before) is None
    assert get_min_driver_multiplier("580.95.05", policy=before) == 1.0

    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE", "on")
    after = DriverPolicy.current()
    assert after.enforce_branch_floor is True
    assert get_min_driver_multiplier("580.95.05", policy=after) == 0.0
    # the free remainder of a split node: branch floors exempt, the network minimum still held
    assert get_min_driver_multiplier("580.95.05", is_split_remainder=True, policy=after) == 1.0
    assert get_min_driver_multiplier("575.57.08", is_split_remainder=True, policy=after) == 0.0

    # a captured policy is read, not the live settings: a later change does not move this cycle's scores
    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE", "off")
    assert get_min_driver_multiplier("580.95.05", policy=after) == 0.0


def _ctx(context_factory, driver):
    specs = {"gpu": {"driver": driver}, "md5_checksums": {"libnvidia_ml": GOOD}}
    return context_factory(config=build_context_config(nvml_digest_map={driver: GOOD}), state=build_state(specs=specs))


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["log", "on"])
async def test_the_nvml_event_records_the_floor_and_still_passes(context_factory, monkeypatch, mode):
    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE", mode)

    result = await NvmlDigestCheck().run(_ctx(context_factory, "580.95.05"))

    assert result.passed is True
    assert result.event.reason_code == Msg.DIGEST_OK.reason
    assert result.event.what_we_saw["driver"] == "580.95.05"
    assert result.event.what_we_saw["driver_below_branch_floor"] == "580.178.04"


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "driver"), [("off", "580.95.05"), ("log", "580.178.04")])
async def test_no_floor_field_when_off_or_at_the_floor(context_factory, monkeypatch, mode, driver):
    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE", mode)

    result = await NvmlDigestCheck().run(_ctx(context_factory, driver))

    assert result.passed is True
    assert "driver_below_branch_floor" not in result.event.what_we_saw
