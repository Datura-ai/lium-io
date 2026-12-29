"""The network's minimum NVIDIA driver (settings.MIN_NVIDIA_DRIVER_VERSION): one rule for the incentive gate and the
rental probe, so a node the incentive asks to upgrade is never told by the probe that nothing is wrong with it."""

import time

from pydantic import BaseModel


class DriverPolicy(BaseModel, frozen=True):
    """The driver rule as one scoring cycle reads it, captured with the cycle so a replay scores as the cycle did.
    The free remainder of a split node is exempt from the floors per node (get_min_driver_multiplier)."""

    minimum: str
    enforce_branch_floor: bool
    branch_floors: str

    @classmethod
    def current(cls) -> "DriverPolicy":
        # settings only here and in branch_floor_hold_started: a replay of captured inputs never imports core.config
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
    With NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE=on, the floor of the driver's branch counts as a minimum too, and is the
    version named first: a node told the lower network minimum would need a second upgrade."""
    policy = policy or DriverPolicy.current()
    if policy.enforce_branch_floor and (floor := driver_below_branch_floor(driver_version, policy)):
        return floor
    return driver_below_network_minimum(driver_version, policy)


def driver_below_network_minimum(driver_version: str, policy: DriverPolicy | None = None) -> str | None:
    """MIN_NVIDIA_DRIVER_VERSION when the reported driver is older than it, else None (an unknown reading is not)."""
    minimum = (policy or DriverPolicy.current()).minimum
    reported = parse_driver_version(driver_version)
    required = parse_driver_version(minimum)
    if reported is not None and required is not None and reported < required:
        return minimum
    return None


def branch_floor_hold_started() -> bool:
    """NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE=on and the rental probe's start time reached: before it the floors cost a
    free node its idle incentive only, from it on the node is also held."""
    from core.config import settings

    return (
        settings.NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE == "on"
        and time.time() >= settings.NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE_FROM
    )


def driver_below_listing_minimum(driver_version: str) -> str | None:
    """What the rental probe holds a node to: the branch floors once their hold has started, the network minimum
    before it."""
    if branch_floor_hold_started():
        return driver_below_minimum(driver_version)
    return driver_below_network_minimum(driver_version)


def _branch_floors(policy: DriverPolicy) -> list[tuple[tuple[int, ...], str]]:
    floors = [(parse_driver_version(f), f.strip()) for f in policy.branch_floors.split(",")]
    return sorted((parsed, text) for parsed, text in floors if parsed is not None)


def driver_below_branch_floor(driver_version: str, policy: DriverPolicy | None = None) -> str | None:
    """The floor the reported driver must reach when it is older than it, else None. That is the listed floor of the
    lowest branch (major version) at or above the driver's: a branch with no floor of its own between listed ones
    (590 between 580 and 595) needs the next listed branch, so it is below. A driver newer than every listed branch
    is compared with the highest floor and passes. An unknown reading is not below, as in driver_below_minimum."""
    reported = parse_driver_version(driver_version)
    floors = _branch_floors(policy or DriverPolicy.current())
    if reported is None or not floors:
        return None
    at_or_above = [floor for floor in floors if floor[0][0] >= reported[0]]
    parsed, text = at_or_above[0] if at_or_above else floors[-1]
    return text if reported < parsed else None


def compliant_driver_version(policy: DriverPolicy | None = None) -> str:
    """A driver version that is below neither floor (price estimates assume a compliant node)."""
    policy = policy or DriverPolicy.current()
    candidates = [(parse_driver_version(policy.minimum), policy.minimum)]
    candidates += _branch_floors(policy)
    return max((c for c in candidates if c[0] is not None), default=(None, policy.minimum))[1]
