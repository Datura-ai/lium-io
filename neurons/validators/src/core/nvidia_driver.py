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
    not below: a real GPU always reports a driver string, so an unknown reading fails open rather than penalising.
    With NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE=on, the floor of the driver's branch counts as a minimum too."""
    minimum = settings.MIN_NVIDIA_DRIVER_VERSION
    reported = parse_driver_version(driver_version)
    required = parse_driver_version(minimum)
    if reported is not None and required is not None and reported < required:
        return minimum
    if settings.NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE == "on":
        return driver_below_branch_floor(driver_version)
    return None


def _branch_floors() -> list[tuple[tuple[int, ...], str]]:
    floors = [(parse_driver_version(f), f.strip()) for f in settings.NVIDIA_DRIVER_BRANCH_FLOORS.split(",")]
    return sorted((parsed, text) for parsed, text in floors if parsed is not None)


def driver_below_branch_floor(driver_version: str) -> str | None:
    """The floor of the reported driver's branch when the driver is older than it, else None. The branch floor is the
    listed floor of the highest branch (major version) at or below the driver's; a driver older than every listed
    branch is below the lowest floor. An unknown reading is not below, as in driver_below_minimum."""
    reported = parse_driver_version(driver_version)
    floors = _branch_floors()
    if reported is None or not floors:
        return None
    at_or_below = [floor for floor in floors if floor[0][0] <= reported[0]]
    parsed, text = at_or_below[-1] if at_or_below else floors[0]
    return text if reported < parsed else None


def compliant_driver_version() -> str:
    """A driver version that is below neither floor (price estimates assume a compliant node)."""
    candidates = [(parse_driver_version(settings.MIN_NVIDIA_DRIVER_VERSION), settings.MIN_NVIDIA_DRIVER_VERSION)]
    candidates += _branch_floors()
    return max((c for c in candidates if c[0] is not None), default=(None, settings.MIN_NVIDIA_DRIVER_VERSION))[1]
