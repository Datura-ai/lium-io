from protocol.vc_protocol.compute_requests import MaintenanceWindow, RentedExecutorsResponse

from scheduler.storage import NodeBackendData
from scheduler.targets import Node
from services.task.checks.rental_owner import rental_owned_by
from services.task.result_handler import rental_gpu_count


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
        rented_gpu_count=get_owned_rental_gpu_count(listed_node, backend_data),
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


def get_owned_rental_gpu_count(listed_node: Node | None, backend_data: RentedExecutorsResponse) -> int | None:
    # Split sizing uses only the pods owned by this miner or running on its registered endpoint.
    if listed_node is None:
        return None
    for executor_id, rental in backend_data.executors.items():
        if executor_id.lower() == listed_node.executor_id.lower():
            return rental_gpu_count(rental_owned_by(
                rental, listed_node.miner_hotkey, listed_node.public_address,
                listed_node.executor_port if listed_node.executor_port is not None else "",
            ))
    return None
