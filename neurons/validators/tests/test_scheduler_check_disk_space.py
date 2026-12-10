import pytest
from scheduler.checks.base import CheckInput, Verdict
from scheduler.checks.disk_space import DiskSpaceCheck, DiskSpaceFailure
from scheduler.commands.disk_usage import DiskUsageReading, ReadDiskUsage
from scheduler.targets import Node

from core.config import settings
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.const import MAX_DISK_UTILIZATION_PERCENT
from services.task.checks.disk_space import KB_PER_GB

CHECKED_AT = 1_765_000_000.0
NODE = Node(executor_id="executor-1", miner_hotkey="miner-hotkey", is_rented=False, rented_pods=())
FREE_FLOOR_GB = settings.MIN_FREE_DISK_GB


def decide_disk_verdict(
    used_percent: float, free_gb: float, kept_volume_gb: int = 0, total_gb: int = 1000
) -> str:
    # pod-kept's volume is kept by the backend, pod-live's is a live pod's, pod-gone has no volume on this host
    disk_usage = DiskUsageReading(
        total_kb=total_gb * KB_PER_GB,
        free_kb=int(free_gb * KB_PER_GB),
        used_percent=used_percent,
        kb_by_volume_name={"volume_pod-kept": kept_volume_gb * KB_PER_GB, "volume_pod-live": 100 * KB_PER_GB},
    )
    decision = DiskSpaceCheck().decide_verdict(
        CheckInput(
            target=NODE,
            readings={ReadDiskUsage: disk_usage},
            backend_data=RentedExecutorsResponse(executors={}, retained_volume_pod_ids=["pod-kept", "pod-gone"]),
            memory=None,
            checked_at=CHECKED_AT,
        )
    )
    return str(decision.reason or decision.verdict)


@pytest.mark.parametrize(
    "used_percent, free_gb",
    [
        (MAX_DISK_UTILIZATION_PERCENT / 2, FREE_FLOOR_GB * 12),
        (MAX_DISK_UTILIZATION_PERCENT, FREE_FLOOR_GB * 2),
    ],
    ids=["roomy", "exactly_at_the_cap"],
)
def test_disk_within_limits_is_ok(used_percent: float, free_gb: float):
    # Act
    verdict = decide_disk_verdict(used_percent=used_percent, free_gb=free_gb)

    # Assert
    assert verdict == Verdict.OK


def test_disk_too_full_fails():
    # Act
    verdict = decide_disk_verdict(used_percent=MAX_DISK_UTILIZATION_PERCENT + 1, free_gb=FREE_FLOOR_GB * 2)

    # Assert
    assert verdict == DiskSpaceFailure.TOO_FULL


def test_disk_free_below_the_floor_fails():
    # Act
    verdict = decide_disk_verdict(
        used_percent=MAX_DISK_UTILIZATION_PERCENT - 10, free_gb=FREE_FLOOR_GB - 0.1, total_gb=FREE_FLOOR_GB * 5
    )

    # Assert
    assert verdict == DiskSpaceFailure.FREE_TOO_LOW


def test_disk_kept_volume_does_not_count_as_used():
    # Act
    verdict = decide_disk_verdict(
        used_percent=MAX_DISK_UTILIZATION_PERCENT + 5, free_gb=FREE_FLOOR_GB + 10, kept_volume_gb=100
    )

    # Assert
    assert verdict == Verdict.OK


def test_disk_kept_volume_does_not_lift_the_free_floor():
    # Act
    verdict = decide_disk_verdict(
        used_percent=MAX_DISK_UTILIZATION_PERCENT + 5, free_gb=FREE_FLOOR_GB - 10, kept_volume_gb=100
    )

    # Assert
    assert verdict == DiskSpaceFailure.FREE_TOO_LOW


def test_disk_live_pod_volume_still_counts():
    # Act
    verdict = decide_disk_verdict(used_percent=MAX_DISK_UTILIZATION_PERCENT + 5, free_gb=FREE_FLOOR_GB + 10)

    # Assert
    assert verdict == DiskSpaceFailure.TOO_FULL
