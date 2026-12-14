import pytest

from core.config import settings
from core.nvidia_driver import compliant_driver_version, driver_below_branch_floor, driver_below_minimum
from incentive.default import get_min_driver_multiplier
from neurons.validators.src.services.task.checks.nvml_digest import NvmlDigestCheck
from neurons.validators.src.services.task.messages import NvmlDigestMessages as Msg

from tests.helpers import build_context_config, build_state

GOOD = "58fc46eefa8ebb265293556951a75a39:67185f510159acdc8f38b768b059bfb0f3ec5869baaffd1dc1c949e52012b18f"


@pytest.mark.parametrize(
    ("driver", "floor"),
    [
        ("580.95.05", "580.159.03"),
        ("580.159.02", "580.159.03"),
        ("580.159.03", None),
        ("580.200.01", None),
        ("590.48.01", None),  # no 590 floor listed: the 580 floor applies
        ("595.58.03", "595.71.05"),
        ("595.71.05", None),
        ("600.10.01", None),
        ("575.57.08", "580.159.03"),  # older than every listed branch
        ("535.183.01", "580.159.03"),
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

    assert driver_below_minimum("580.95.05") == "580.159.03"
    assert driver_below_minimum("595.71.05") is None
    assert get_min_driver_multiplier("580.95.05") == 0.0
    assert get_min_driver_multiplier("580.95.05", is_rented=True) == 1.0


def test_the_estimate_driver_is_below_neither_floor(monkeypatch):
    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE", "on")

    assert driver_below_minimum(compliant_driver_version()) is None


def test_the_default_is_log_and_the_old_minimum_is_unchanged():
    fields = type(settings).model_fields
    assert fields["NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE"].default == "log"
    assert fields["MIN_NVIDIA_DRIVER_VERSION"].default == "580.65.06"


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
    assert result.event.what_we_saw["driver_below_branch_floor"] == "580.159.03"


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "driver"), [("off", "580.95.05"), ("log", "580.159.03")])
async def test_no_floor_field_when_off_or_at_the_floor(context_factory, monkeypatch, mode, driver):
    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE", mode)

    result = await NvmlDigestCheck().run(_ctx(context_factory, driver))

    assert result.passed is True
    assert "driver_below_branch_floor" not in result.event.what_we_saw
