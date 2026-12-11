import asyncio
import time
from dataclasses import dataclass

from clients.subtensor_client import SubtensorClient
from core.config import settings
from protocol.vc_protocol.compute_requests import RentedExecutor
from scheduler.interfaces import BackendDataSource
from scheduler.targets import Node, RentedPod
from services.container_cleanup import listed_container_names
from services.miner_service import MinerService
from services.task.checks.rental_owner import rental_owned_by
from services.task.result_handler import rental_gpu_count
from services.pod_ssh_probe import POD_STATUS_RUNNING, pod_ssh_targets


@dataclass(frozen=True)
class NodeLocation:
    # which miner a node belongs to and where that miner says it is
    miner_hotkey: str
    public_address: str
    executor_port: int | None = None
    miner_coldkey: str | None = None    # the backend's rented list names no coldkey


class MinerNodeSource:
    """The scheduler's `NodeSource`: every node the miners list or the backend rents, except manual rentals."""

    def __init__(
        self,
        *,
        subtensor_client: SubtensorClient,
        miner_service: MinerService,
        backend_data_source: BackendDataSource,
        refresh_seconds: float,
    ) -> None:
        self.subtensor_client = subtensor_client
        self.miner_service = miner_service
        self.backend_data_source = backend_data_source
        self.refresh_seconds = refresh_seconds
        self.discovery_task: asyncio.Task[dict[str, NodeLocation]] | None = None
        self.discovery_started_at = 0.0

    async def get_nodes(self) -> list[Node]:
        # the miners' node list as last read, each node merged with the current rental state
        backend_data, node_location_by_listed_executor_id = await asyncio.gather(
            self.backend_data_source.get_backend_data(), self.get_node_location_by_listed_executor_id()
        )
        # ids stay as the miner sent them, the key the wave and the express lane hold the node by in
        # `MinerService.in_flight`; the backend's ids are matched case-insensitively, as the wave does
        rented_executor_by_lowercase_id = {
            executor_id.lower(): rented_executor for executor_id, rented_executor in backend_data.executors.items()
        }
        manual_rental_lowercase_ids = {executor_id.lower() for executor_id in backend_data.manual_rental_executors}
        listed_lowercase_ids = {executor_id.lower() for executor_id in node_location_by_listed_executor_id}
        node_location_by_executor_id = node_location_by_listed_executor_id | {
            executor_id: NodeLocation(rented_executor.miner_hotkey, rented_executor.executor_ip_address)
            for executor_id, rented_executor in backend_data.executors.items()
            if executor_id.lower() not in listed_lowercase_ids
        }
        nodes: list[Node] = []
        fleet_ssh_target_count = len(pod_ssh_targets(backend_data)) if settings.VALIDATION_COMPARISON_ENABLED else None
        protected_containers = frozenset(listed_container_names(backend_data)) if settings.VALIDATION_COMPARISON_ENABLED else None
        for executor_id, node_location in node_location_by_executor_id.items():
            lowercase_id = executor_id.lower()
            # a manual rental is the renter's machine: the validator does not contact it
            if lowercase_id in manual_rental_lowercase_ids:
                continue
            rented_executor = rented_executor_by_lowercase_id.get(lowercase_id)
            owned_rental = None
            if settings.VALIDATION_COMPARISON_ENABLED and rented_executor:
                owned_rental = rental_owned_by(
                    rented_executor, node_location.miner_hotkey, node_location.public_address,
                    node_location.executor_port if node_location.executor_port is not None else "",
                )
            nodes.append(
                Node(
                    executor_id=executor_id,
                    miner_hotkey=node_location.miner_hotkey,
                    public_address=node_location.public_address,
                    is_rented=rented_executor is not None,
                    rental_snapshot_at=backend_data.read_at,
                    fleet_ssh_target_count=fleet_ssh_target_count,
                    fleet_protected_containers=protected_containers,
                    listed_owner_hotkey=(
                        backend_data.executor_owner_hotkeys.get(executor_id) if settings.VALIDATION_COMPARISON_ENABLED else None
                    ),
                    owned_rental_gpu_count=rental_gpu_count(owned_rental),
                    default_job_owner=backend_data.get_default_job_owner(executor_id) if settings.VALIDATION_COMPARISON_ENABLED else None,
                    rental_registration_conflict=bool(
                        settings.VALIDATION_COMPARISON_ENABLED and rented_executor and not owned_rental
                    ),
                    rental_pod_ids=frozenset(pod.pod_id for pod in rented_executor.pods) if rented_executor else frozenset(),
                    rented_pods=get_watched_rented_pods(executor_id, rented_executor),
                    miner_coldkey=node_location.miner_coldkey,
                    executor_port=node_location.executor_port,
                )
            )
        return nodes

    async def get_node_location_by_listed_executor_id(self) -> dict[str, NodeLocation]:
        # concurrent callers await the same discovery; a failed one is not kept, the next call discovers again
        if self.discovery_task is None or self.is_discovery_stale_or_failed(self.discovery_task):
            self.discovery_started_at = time.monotonic()
            self.discovery_task = asyncio.create_task(self.discover_node_location_by_listed_executor_id())
        return await self.discovery_task

    def is_discovery_stale_or_failed(self, discovery_task: asyncio.Task[dict[str, NodeLocation]]) -> bool:
        if not discovery_task.done():
            return False
        if discovery_task.cancelled() or discovery_task.exception() is not None:
            return True
        return time.monotonic() - self.discovery_started_at >= self.refresh_seconds

    async def discover_node_location_by_listed_executor_id(self) -> dict[str, NodeLocation]:
        # a miner that does not answer lists no nodes this time
        miners = await self.subtensor_client.get_miners()
        executors_by_miner = await asyncio.gather(*(self.miner_service.list_executors(miner) for miner in miners))
        node_location_by_listed_executor_id: dict[str, NodeLocation] = {}
        for miner, executors in zip(miners, executors_by_miner, strict=True):
            for executor in executors or []:
                node_location = NodeLocation(miner.hotkey, executor.address, executor.port, miner.coldkey)
                node_location_by_listed_executor_id[executor.uuid] = node_location
        return node_location_by_listed_executor_id


def get_watched_rented_pods(executor_id: str, rented_executor: RentedExecutor | None) -> tuple[RentedPod, ...]:
    # the pods the rented pod watch dials (services/pod_ssh_probe.py) and counts (RUNNING only)
    if rented_executor is None:
        return ()
    return tuple(
        RentedPod(
            pod_id=pod.pod_id,
            executor_id=executor_id,
            node_ip_address=rented_executor.executor_ip_address,
            ssh_port=pod.ssh_port,
            container_name=pod.docker_container_name,
            container_id=pod.container_id,
        )
        for pod in rented_executor.pods
        if pod.ssh_port and pod.status == POD_STATUS_RUNNING
    )
