from protocol.vc_protocol.compute_requests import MaintenanceWindow, RentedExecutorsResponse

from scheduler.storage import NodeBackendData
from scheduler.targets import Node


def build_node_backend_data(
    executor_id: str, listed_node: Node | None, backend_data: RentedExecutorsResponse
) -> NodeBackendData:
    # the node's facts out of the whole backend answer; `listed_node` is None when the storage lists no such node
    is_provider_banned_by_keys_or_executor_id = None
    if listed_node is not None:
        is_provider_banned_by_keys_or_executor_id = backend_data.is_provider_banned(
            miner_hotkey=listed_node.miner_hotkey,
            miner_coldkey=listed_node.miner_coldkey,
            executor_uuid=executor_id,
        )
    return NodeBackendData(
        running_maintenance_window=get_running_maintenance_window(executor_id, backend_data),
        gpu_splitting_min_count=backend_data.gpu_splitting_config.get(executor_id),
        rented_gpu_count=get_rented_gpu_count_when_every_pod_reports_it(executor_id, backend_data),
        filler_ports=backend_data.get_filler_ports(executor_id),
        is_provider_banned_by_keys_or_executor_id=is_provider_banned_by_keys_or_executor_id,
        banned_gpu_uuids=backend_data.banned_guids,
        banned_provider_gpu_uuids=backend_data.banned_provider_guids,
        retained_volume_pod_ids=backend_data.retained_volume_pod_ids,
        is_spot=executor_id in backend_data.spot_executor_ids,
        default_job_owner=backend_data.get_default_job_owner(executor_id),
        filler_containers=tuple(backend_data.get_filler_containers(executor_id)),
        filler_killed_at_create=executor_id in backend_data.filler_create_kill_executor_ids,
    )


def get_running_maintenance_window(executor_id: str, backend_data: RentedExecutorsResponse) -> MaintenanceWindow | None:
    # the window of a node the backend lists as in maintenance now; its ids are matched case-insensitively
    lowercase_id = executor_id.lower()
    is_in_maintenance = any(listed_id.lower() == lowercase_id for listed_id in backend_data.maintenance_executor_ids)
    if not is_in_maintenance:
        return None
    for window_executor_id, window in backend_data.maintenance_windows_by_executor.items():
        if window_executor_id.lower() == lowercase_id:
            return window
    return None


def get_rented_gpu_count_when_every_pod_reports_it(
    executor_id: str, backend_data: RentedExecutorsResponse
) -> int | None:
    # None for a node without a pod, and when a pod does not say how many GPUs it holds
    for listed_executor_id, rented_executor in backend_data.executors.items():
        # the backend's ids are matched case-insensitively, as the node source does
        if listed_executor_id.lower() != executor_id.lower():
            continue
        rented_gpu_count = 0
        for pod in rented_executor.pods:
            if pod.gpu_count is None or pod.gpu_count <= 0:
                return None
            rented_gpu_count += pod.gpu_count
        return rented_gpu_count or None
    return None
