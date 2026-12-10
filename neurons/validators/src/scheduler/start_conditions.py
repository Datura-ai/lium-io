"""Why a due check must not start right now: each condition once, judged before every start."""

from scheduler.checks.base import Check, StartBlocker, Verdict
from scheduler.checks.disk_pressure import DiskPressureCheck
from scheduler.checks.disk_space import DiskSpaceCheck
from scheduler.commands.node_telemetry import NodeTelemetryReading
from scheduler.due_checks import CheckRow
from scheduler.targets import Node

# an ok older than this says nothing about the disk now
DISK_VERDICT_MAX_AGE_SECONDS: float = 900.0


def get_start_blocker(
    check: Check,
    node: Node,
    telemetry: NodeTelemetryReading | None,
    rows: dict[tuple[str, str], CheckRow],
    now: float,
) -> StartBlocker | None:
    # the first of the check's own blockers that holds on this node right now
    for start_blocker in check.start_blockers:
        if start_blocker is StartBlocker.NO_TELEMETRY and telemetry is None:
            return start_blocker
        if start_blocker is StartBlocker.DISK_NOT_HEALTHY and not is_disk_healthy(node, rows, now):
            return start_blocker
    return None


def is_disk_healthy(node: Node, rows: dict[tuple[str, str], CheckRow], now: float) -> bool:
    # both disk checks stand ok and were decided lately; no row yet, a failure or an old verdict is not healthy
    for disk_check in (DiskSpaceCheck, DiskPressureCheck):
        row = rows.get((node.executor_id, disk_check.name))
        if row is None or row.verdict is not Verdict.OK or row.verdict_at is None:
            return False
        if now - row.verdict_at > DISK_VERDICT_MAX_AGE_SECONDS:
            return False
    return True
