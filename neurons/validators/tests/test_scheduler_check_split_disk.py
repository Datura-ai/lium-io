"""DAH-8032: the split_disk rule on the machine specs and disk usage readings and the storage_limit verdict."""

import dataclasses

from scheduler.checks.base import Decision, KnownVerdict, TargetKind, Verdict
from scheduler.checks.split_disk import SplitDiskCheck, SplitDiskEvidence
from scheduler.checks.storage_limit import StorageLimitCheck
from scheduler.commands.disk_usage import DiskUsageReading, ReadDiskUsage
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler_factories import CHECKED_AT, NODE, build_check_input
from test_scheduler_machine_specs import build_machine_specs_reading, build_raw_machine_specs

from core.config import settings
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse, RentedPod
from services.task.checks.disk_space import KB_PER_GB

FREE_FLOOR_GB = settings.MIN_FREE_DISK_GB
GPU_COUNT = 8
RENTED_NODE = dataclasses.replace(NODE, is_rented=True)
FRESH_STORAGE_LIMIT_OK = KnownVerdict(Verdict.OK, CHECKED_AT - 60)


def build_backend_data(
    pod_gpu_counts: list[int | None], gpu_splitting_min_count: int | None, listed_executor_id: str = NODE.executor_id
) -> RentedExecutorsResponse:
    # the node's rental with one pod per GPU count; no pod means the backend lists no rental on it
    pods = [
        RentedPod(pod_id=f"pod-{pod_number}", container_name=f"container-{pod_number}", gpu_count=gpu_count)
        for pod_number, gpu_count in enumerate(pod_gpu_counts)
    ]
    rented_executor = RentedExecutor(
        miner_hotkey=NODE.miner_hotkey, executor_ip_address="10.0.0.1", executor_ip_port="8080", pods=pods
    )
    return RentedExecutorsResponse(
        executors={listed_executor_id: rented_executor} if pods else {},
        gpu_splitting_config={} if gpu_splitting_min_count is None else {NODE.executor_id: gpu_splitting_min_count},
    )


def decide_on_split_disk(
    *,
    pod_gpu_counts: list[int | None],
    gpu_splitting_min_count: int | None = 2,
    free_gb: float = FREE_FLOOR_GB * 2,
    storage_limit_verdict: KnownVerdict | None = FRESH_STORAGE_LIMIT_OK,
    listed_executor_id: str = NODE.executor_id,
) -> Decision:
    raw_machine_specs = build_raw_machine_specs()
    raw_machine_specs["data_gpu"]["gpu_count"] = GPU_COUNT
    disk_usage = DiskUsageReading(
        total_kb=FREE_FLOOR_GB * 20 * KB_PER_GB, free_kb=int(free_gb * KB_PER_GB), used_percent=50, kb_by_volume_name={}
    )
    check_input = build_check_input(
        {ReadMachineSpecs: build_machine_specs_reading(raw_machine_specs), ReadDiskUsage: disk_usage},
        target=RENTED_NODE,
        backend_data=build_backend_data(pod_gpu_counts, gpu_splitting_min_count, listed_executor_id),
        known_verdicts={} if storage_limit_verdict is None else {StorageLimitCheck: storage_limit_verdict},
    )
    return SplitDiskCheck().decide_verdict(check_input)


def test_the_check_runs_on_every_node_with_the_specs_and_the_disk_usage_and_reads_the_storage_limit_verdict():
    # Arrange
    check = SplitDiskCheck()

    # Act
    commands = check.get_needed_commands(NODE)

    # Assert
    assert commands == [ReadMachineSpecs(), ReadDiskUsage()]
    assert check.target_kind is TargetKind.NODE
    assert check.needed_checks == (StorageLimitCheck,)


def test_a_partly_rented_split_node_above_the_free_disk_floor_lists_every_free_split():
    # Act
    decision = decide_on_split_disk(pod_gpu_counts=[2, 1])

    # Assert
    assert decision == Decision(
        Verdict.OK,
        evidence=SplitDiskEvidence(
            free_gb=float(FREE_FLOOR_GB * 2), gpu_count=GPU_COUNT, rented_gpu_count=3, gpu_splitting_min_count=2
        ),
        spec_values={"split_disk": {"free_split_count": 2, "listable_split_count": 2, "listable_gpu_count": 5}},
    )


def test_a_partly_rented_split_node_exactly_at_the_free_disk_floor_lists_every_free_split():
    # Act
    decision = decide_on_split_disk(pod_gpu_counts=[2], free_gb=FREE_FLOOR_GB)

    # Assert
    assert decision.spec_values == {
        "split_disk": {"free_split_count": 3, "listable_split_count": 3, "listable_gpu_count": 6}
    }


def test_a_partly_rented_split_node_below_the_free_disk_floor_lists_no_free_split_and_is_still_ok():
    # Act
    decision = decide_on_split_disk(pod_gpu_counts=[2], free_gb=FREE_FLOOR_GB - 0.1)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.spec_values == {
        "split_disk": {"free_split_count": 3, "listable_split_count": 0, "listable_gpu_count": 0}
    }


def test_a_rental_listed_under_another_letter_case_of_the_executor_id_is_this_nodes_rental():
    # Act
    decision = decide_on_split_disk(pod_gpu_counts=[2], listed_executor_id=NODE.executor_id.upper())

    # Assert
    assert decision.spec_values == {
        "split_disk": {"free_split_count": 3, "listable_split_count": 3, "listable_gpu_count": 6}
    }


def test_a_node_without_a_rental_publishes_no_sizing():
    # Act
    decision = decide_on_split_disk(pod_gpu_counts=[])

    # Assert
    assert decision == Decision(Verdict.OK)


def test_a_node_without_a_split_config_publishes_no_sizing():
    # Act
    decision = decide_on_split_disk(pod_gpu_counts=[2], gpu_splitting_min_count=None)

    # Assert
    assert decision == Decision(Verdict.OK)


def test_a_pod_that_does_not_report_its_gpus_publishes_no_sizing():
    # Act
    decision = decide_on_split_disk(pod_gpu_counts=[2, None])

    # Assert
    assert decision == Decision(Verdict.OK)


def test_a_node_with_less_than_one_free_split_publishes_no_sizing():
    # Act
    decision = decide_on_split_disk(pod_gpu_counts=[4, 3])

    # Assert
    assert decision == Decision(Verdict.OK)


def test_a_failed_storage_limit_verdict_publishes_no_sizing():
    # Act
    decision = decide_on_split_disk(
        pod_gpu_counts=[2], storage_limit_verdict=KnownVerdict(Verdict.FAILED, CHECKED_AT - 60)
    )

    # Assert
    assert decision == Decision(Verdict.OK)


def test_a_storage_limit_never_decided_on_the_node_is_unknown():
    # Act
    decision = decide_on_split_disk(pod_gpu_counts=[2], storage_limit_verdict=None)

    # Assert
    assert decision == Decision(Verdict.UNKNOWN)


def test_a_storage_limit_verdict_of_a_month_ago_is_still_read():
    # Arrange
    storage_limit_verdict = KnownVerdict(Verdict.OK, CHECKED_AT - 30 * 24 * 60 * 60)

    # Act
    decision = decide_on_split_disk(pod_gpu_counts=[2], storage_limit_verdict=storage_limit_verdict)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.spec_values is not None


def test_a_node_the_split_does_not_size_is_ok_without_any_storage_limit_verdict():
    # Act
    decision = decide_on_split_disk(pod_gpu_counts=[4, 4], storage_limit_verdict=None)

    # Assert
    assert decision == Decision(Verdict.OK)
