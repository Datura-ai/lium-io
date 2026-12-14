"""The network's minimum NVIDIA driver (settings.MIN_NVIDIA_DRIVER_VERSION): one rule for the incentive gate and the
rental probe, so a node the incentive asks to upgrade is never told by the probe that nothing is wrong with it."""

from pydantic import BaseModel


class DriverPolicy(BaseModel, frozen=True):
    minimum: str
    enforce_branch_floor: bool
    branch_floors: str

    @classmethod
    def current(cls) -> "DriverPolicy":
        from core.config import settings

        return cls(
            minimum=settings.MIN_NVIDIA_DRIVER_VERSION,
            enforce_branch_floor=settings.NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE == "on",
            branch_floors=settings.NVIDIA_DRIVER_BRANCH_FLOORS,
        )


def parse_driver_version(value: str) -> tuple[int, ...] | None:
    """A dotted NVIDIA driver version ("580.95.05") as an int tuple for ordering; None when missing or non-numeric."""
    if not value:
        return None
    try:
        return tuple(int(part) for part in str(value).strip().split("."))
    except (TypeError, ValueError):
        return None


def driver_below_minimum(driver_version: str, policy: DriverPolicy | None = None) -> str | None:
    """The network minimum when the reported driver is older than it, else None. A missing or unparseable reading is
    not below: a real GPU always reports a driver string, so an unknown reading fails open rather than penalising.
    With NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE=on, the floor of the driver's branch counts as a minimum too."""
    policy = policy or DriverPolicy.current()
    minimum = policy.minimum
    reported = parse_driver_version(driver_version)
    required = parse_driver_version(minimum)
    if reported is not None and required is not None and reported < required:
        return minimum
    if policy.enforce_branch_floor:
        return driver_below_branch_floor(driver_version, policy)
    return None


def _branch_floors(policy: DriverPolicy) -> list[tuple[tuple[int, ...], str]]:
    floors = [(parse_driver_version(f), f.strip()) for f in policy.branch_floors.split(",")]
    return sorted((parsed, text) for parsed, text in floors if parsed is not None)


def driver_below_branch_floor(driver_version: str, policy: DriverPolicy | None = None) -> str | None:
    """The floor of the reported driver's branch when the driver is older than it, else None. The branch floor is the
    listed floor of the highest branch (major version) at or below the driver's; a driver older than every listed
    branch is below the lowest floor. An unknown reading is not below, as in driver_below_minimum."""
    reported = parse_driver_version(driver_version)
    floors = _branch_floors(policy or DriverPolicy.current())
    if reported is None or not floors:
        return None
    at_or_below = [floor for floor in floors if floor[0][0] <= reported[0]]
    parsed, text = at_or_below[-1] if at_or_below else floors[0]
    return text if reported < parsed else None


def compliant_driver_version(policy: DriverPolicy | None = None) -> str:
    """A driver version that is below neither floor (price estimates assume a compliant node)."""
    policy = policy or DriverPolicy.current()
    candidates = [(parse_driver_version(policy.minimum), policy.minimum)]
    candidates += _branch_floors(policy)
    return max((c for c in candidates if c[0] is not None), default=(None, policy.minimum))[1]
