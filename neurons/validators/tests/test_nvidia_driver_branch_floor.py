from core.config import settings
from core.nvidia_driver import (
    driver_below_minimum,
)
from incentive.default import get_min_driver_multiplier


def test_on_mode_counts_the_branch_floor_as_the_minimum(monkeypatch):
    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE", "on")
    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE_FROM", 0)

    assert driver_below_minimum("580.95.05") == "580.178.04"
    assert driver_below_minimum("590.48.01") == "595.91.07"
    assert driver_below_minimum("595.91.07") is None
    assert driver_below_minimum("575.57.08") == "580.178.04"  # never the lower network minimum: one upgrade, not two
    assert get_min_driver_multiplier("580.95.05") == 0.0
    assert get_min_driver_multiplier("580.95.05", is_rented=True) == 1.0
