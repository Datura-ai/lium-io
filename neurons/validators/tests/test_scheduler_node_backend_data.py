"""DAH-8032: one node's facts looked up in the backend's rented list (src/scheduler/node_backend_data.py)."""

import dataclasses
from datetime import UTC, datetime

from scheduler.node_backend_data import build_node_backend_data
from scheduler.storage import NodeBackendData
from scheduler_factories import NODE

from protocol.vc_protocol.compute_requests import MaintenanceWindow, RentedExecutor, RentedExecutorsResponse, RentedPod

WINDOW = MaintenanceWindow(
    starting_at=datetime(2026, 12, 10, 8, 0, tzinfo=UTC), expiring_at=datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
)
NODE_WITH_COLDKEY = dataclasses.replace(NODE, miner_coldkey="miner-coldkey")


def build_rented_executor(pod_gpu_counts: list[int | None]) -> RentedExecutor:
    pods = [
        RentedPod(pod_id=f"pod-{pod_number}", container_name=f"container-{pod_number}", gpu_count=gpu_count)
        for pod_number, gpu_count in enumerate(pod_gpu_counts)
    ]
    return RentedExecutor(
        miner_hotkey=NODE.miner_hotkey, executor_ip_address="10.0.0.1", executor_ip_port="8080", pods=pods
    )


def build_for_node(backend_data: RentedExecutorsResponse) -> NodeBackendData:
    return build_node_backend_data(NODE_WITH_COLDKEY.executor_id, NODE_WITH_COLDKEY, backend_data)


def test_an_executor_the_backend_says_nothing_about_gets_empty_facts_and_the_fleet_lists():
    # Arrange
    backend_data = RentedExecutorsResponse(
        executors={},
        banned_guids=["gpu-banned"],
        banned_provider_guids=["gpu-of-banned-provider"],
        retained_volume_pod_ids=["pod-kept"],
    )

    # Act
    node_backend_data = build_for_node(backend_data)

    # Assert
    assert node_backend_data == NodeBackendData(
        running_maintenance_window=None,
        gpu_splitting_min_count=None,
        rented_gpu_count=None,
        filler_ports=[],
        is_provider_banned_by_keys_or_executor_id=False,
        is_spot=False,
        filler_containers=(),
        filler_killed_at_create=False,
        banned_gpu_uuids=["gpu-banned"],
        banned_provider_gpu_uuids=["gpu-of-banned-provider"],
        retained_volume_pod_ids=["pod-kept"],
    )


def test_a_node_the_storage_does_not_list_knows_no_ban_by_keys():
    # Arrange
    backend_data = RentedExecutorsResponse(executors={}, banned_hotkeys=[NODE.miner_hotkey])

    # Act
    node_backend_data = build_node_backend_data(NODE.executor_id, None, backend_data)

    # Assert
    assert node_backend_data.is_provider_banned_by_keys_or_executor_id is None


def test_the_split_config_and_the_filler_ports_are_the_nodes_own():
    # Arrange
    backend_data = RentedExecutorsResponse(
        executors={},
        gpu_splitting_config={NODE.executor_id: 2, "executor-2": 4},
        filler_ports_by_executor={NODE.executor_id: [40001], "executor-2": [40002]},
    )

    # Act
    node_backend_data = build_for_node(backend_data)

    # Assert
    assert (node_backend_data.gpu_splitting_min_count, node_backend_data.filler_ports) == (2, [40001])


def test_a_banned_hotkey_bans_the_provider():
    # Act
    node_backend_data = build_for_node(RentedExecutorsResponse(executors={}, banned_hotkeys=[NODE.miner_hotkey]))

    # Assert
    assert node_backend_data.is_provider_banned_by_keys_or_executor_id is True


def test_a_banned_coldkey_bans_the_provider():
    # Act
    node_backend_data = build_for_node(RentedExecutorsResponse(executors={}, banned_coldkeys=["miner-coldkey"]))

    # Assert
    assert node_backend_data.is_provider_banned_by_keys_or_executor_id is True


def test_a_banned_executor_id_bans_the_provider():
    # Act
    node_backend_data = build_for_node(RentedExecutorsResponse(executors={}, banned_executor_ids=[NODE.executor_id]))

    # Assert
    assert node_backend_data.is_provider_banned_by_keys_or_executor_id is True


def test_a_node_listed_in_maintenance_gets_its_window():
    # Arrange
    backend_data = RentedExecutorsResponse(
        executors={},
        maintenance_executor_ids=[NODE.executor_id],
        maintenance_windows_by_executor={NODE.executor_id: WINDOW},
    )

    # Act
    node_backend_data = build_for_node(backend_data)

    # Assert
    assert node_backend_data.running_maintenance_window == WINDOW


def test_the_maintenance_ids_are_matched_in_any_letter_case():
    # Arrange
    backend_data = RentedExecutorsResponse(
        executors={},
        maintenance_executor_ids=[NODE.executor_id.upper()],
        maintenance_windows_by_executor={NODE.executor_id.upper(): WINDOW},
    )

    # Act
    node_backend_data = build_for_node(backend_data)

    # Assert
    assert node_backend_data.running_maintenance_window == WINDOW


def test_a_window_whose_node_is_not_listed_as_in_maintenance_is_not_running():
    # Arrange
    backend_data = RentedExecutorsResponse(executors={}, maintenance_windows_by_executor={NODE.executor_id: WINDOW})

    # Act
    node_backend_data = build_for_node(backend_data)

    # Assert
    assert node_backend_data.running_maintenance_window is None


def test_another_nodes_maintenance_is_not_this_nodes():
    # Arrange
    backend_data = RentedExecutorsResponse(
        executors={},
        maintenance_executor_ids=["executor-2"],
        maintenance_windows_by_executor={"executor-2": WINDOW},
    )

    # Act
    node_backend_data = build_for_node(backend_data)

    # Assert
    assert node_backend_data.running_maintenance_window is None


def test_the_rented_gpu_count_sums_the_pods():
    # Act
    node_backend_data = build_for_node(
        RentedExecutorsResponse(executors={NODE.executor_id: build_rented_executor([2, 1])})
    )

    # Assert
    assert node_backend_data.rented_gpu_count == 3


def test_a_rental_listed_under_another_letter_case_of_the_executor_id_is_this_nodes_rental():
    # Act
    node_backend_data = build_for_node(
        RentedExecutorsResponse(executors={NODE.executor_id.upper(): build_rented_executor([2])})
    )

    # Assert
    assert node_backend_data.rented_gpu_count == 2


def test_a_pod_that_does_not_report_its_gpus_leaves_the_rented_gpu_count_unknown():
    # Act
    node_backend_data = build_for_node(
        RentedExecutorsResponse(executors={NODE.executor_id: build_rented_executor([2, None])})
    )

    # Assert
    assert node_backend_data.rented_gpu_count is None


def test_a_rental_without_a_pod_has_no_rented_gpu_count():
    # Act
    node_backend_data = build_for_node(RentedExecutorsResponse(executors={NODE.executor_id: build_rented_executor([])}))

    # Assert
    assert node_backend_data.rented_gpu_count is None


def test_split_gpu_count_requires_this_registration_to_own_the_rental():
    rental = build_rented_executor([3]).model_copy(update={"miner_hotkey": "other-miner"})
    backend = RentedExecutorsResponse(executors={NODE.executor_id: rental})
    other_endpoint = dataclasses.replace(NODE, public_address="192.0.2.11", executor_port=8080)
    same_endpoint = dataclasses.replace(NODE, public_address=rental.executor_ip_address, executor_port=8080)

    foreign = build_node_backend_data(NODE.executor_id, other_endpoint, backend)
    shared = build_node_backend_data(NODE.executor_id, same_endpoint, backend)
    unlisted = build_node_backend_data(NODE.executor_id, None, backend)

    assert foreign.rented_gpu_count is None
    assert shared.rented_gpu_count == 3
    assert unlisted.rented_gpu_count is None
