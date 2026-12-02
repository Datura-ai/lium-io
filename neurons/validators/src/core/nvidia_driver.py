"""The network's minimum NVIDIA driver (settings.MIN_NVIDIA_DRIVER_VERSION): one rule for the incentive gate and the
rental probe, so a node the incentive asks to upgrade is never told by the probe that nothing is wrong with it."""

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
    not below: a real GPU always reports a driver string, so an unknown reading fails open rather than penalising."""
    minimum = settings.MIN_NVIDIA_DRIVER_VERSION
    reported = parse_driver_version(driver_version)
    required = parse_driver_version(minimum)
    return minimum if reported is not None and required is not None and reported < required else None
