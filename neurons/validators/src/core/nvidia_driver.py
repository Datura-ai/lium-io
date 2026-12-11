"""The network's minimum NVIDIA driver (settings.MIN_NVIDIA_DRIVER_VERSION): one rule for the incentive gate and the
rental probe, so a node the incentive asks to upgrade is never told by the probe that nothing is wrong with it."""

import time

from core.config import settings


def parse_driver_version(value: str) -> tuple[int, ...] | None:
    """A dotted NVIDIA driver version ("580.95.05") as an int tuple for ordering; None when missing or non-numeric."""
    if not value:
        return None
    try:
        return tuple(int(part) for part in str(value).strip().split("."))
    except (TypeError, ValueError):
        return None


def driver_below_minimum(driver_version: str) -> str | None:
    """The network minimum when the reported driver is older than it, else None. A missing or unparseable reading is
    not below: a real GPU always reports a driver string, so an unknown reading fails open rather than penalising.
    With NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE=on, the floor of the driver's branch counts as a minimum too, and is the
    version named first: a node told the lower network minimum would need a second upgrade."""
    if branch_floor_enforced() and (floor := driver_below_branch_floor(driver_version)):
        return floor
    return driver_below_network_minimum(driver_version)


def driver_below_network_minimum(driver_version: str) -> str | None:
    """MIN_NVIDIA_DRIVER_VERSION when the reported driver is older than it, else None (an unknown reading is not)."""
    minimum = settings.MIN_NVIDIA_DRIVER_VERSION
    reported = parse_driver_version(driver_version)
    required = parse_driver_version(minimum)
    if reported is not None and required is not None and reported < required:
        return minimum
    return None


def branch_floor_enforced() -> bool:
    """NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE=on and its start time reached (before it, on behaves as log)."""
    return (
        settings.NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE == "on"
        and time.time() >= settings.NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE_FROM
    )


def _branch_floors() -> list[tuple[tuple[int, ...], str]]:
    floors = [(parse_driver_version(f), f.strip()) for f in settings.NVIDIA_DRIVER_BRANCH_FLOORS.split(",")]
    return sorted((parsed, text) for parsed, text in floors if parsed is not None)


def driver_below_branch_floor(driver_version: str) -> str | None:
    """The floor the reported driver must reach when it is older than it, else None. That is the listed floor of the
    lowest branch (major version) at or above the driver's: a branch with no floor of its own between listed ones
    (590 between 580 and 595) needs the next listed branch, so it is below. A driver newer than every listed branch
    is compared with the highest floor and passes. An unknown reading is not below, as in driver_below_minimum."""
    reported = parse_driver_version(driver_version)
    floors = _branch_floors()
    if reported is None or not floors:
        return None
    at_or_above = [floor for floor in floors if floor[0][0] >= reported[0]]
    parsed, text = at_or_above[0] if at_or_above else floors[-1]
    return text if reported < parsed else None


def compliant_driver_version() -> str:
    """A driver version that is below neither floor (price estimates assume a compliant node)."""
    candidates = [(parse_driver_version(settings.MIN_NVIDIA_DRIVER_VERSION), settings.MIN_NVIDIA_DRIVER_VERSION)]
    candidates += _branch_floors()
    return max((c for c in candidates if c[0] is not None), default=(None, settings.MIN_NVIDIA_DRIVER_VERSION))[1]
