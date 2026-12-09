import asyncio
import time

from clients.subtensor_client import SubtensorClient
from protocol.vc_protocol.compute_requests import RentedExecutor
from scheduler.core import BackendDataSource, Node, RentedPod
from services.miner_service import MinerService
from services.pod_ssh_probe import POD_STATUS_RUNNING


class MinerNodeSource:
    """The scheduler's `NodeSource`: every node every miner lists, plus the rented ones no miner listed."""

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
        self.miner_hotkey_by_executor_id: dict[str, str] = {}
        self.listed_at: float | None = None

    async def get_nodes(self) -> list[Node]:
        # the miners' node list as last read, each node merged with the current rental state
        backend_data = await self.backend_data_source.get_backend_data()
        if self.listed_at is None or time.monotonic() - self.listed_at >= self.refresh_seconds:
            self.miner_hotkey_by_executor_id = await self.get_miner_hotkey_by_listed_executor_id()
            self.listed_at = time.monotonic()
        # ids stay as the miner sent them, the key the wave and the express lane hold the node by in
        # `MinerService.in_flight`; the backend's ids are matched case-insensitively, as the wave does
        rented_executor_by_lowercase_id = {
            executor_id.lower(): rented_executor for executor_id, rented_executor in backend_data.executors.items()
        }
        manual_rental_lowercase_ids = {executor_id.lower() for executor_id in backend_data.manual_rental_executors}
        listed_lowercase_ids = {executor_id.lower() for executor_id in self.miner_hotkey_by_executor_id}
        miner_hotkey_by_executor_id = self.miner_hotkey_by_executor_id | {
            executor_id: rented_executor.miner_hotkey
            for executor_id, rented_executor in backend_data.executors.items()
            if executor_id.lower() not in listed_lowercase_ids
        }
        nodes: list[Node] = []
        for executor_id, miner_hotkey in miner_hotkey_by_executor_id.items():
            lowercase_id = executor_id.lower()
            rented_executor = rented_executor_by_lowercase_id.get(lowercase_id)
            nodes.append(
                Node(
                    executor_id=executor_id,
                    miner_hotkey=miner_hotkey,
                    is_rented=rented_executor is not None,
                    rented_pods=()
                    if lowercase_id in manual_rental_lowercase_ids
                    else get_watched_rented_pods(executor_id, rented_executor),
                )
            )
        return nodes

    async def get_miner_hotkey_by_listed_executor_id(self) -> dict[str, str]:
        # a miner that does not answer lists no nodes this time
        miners = await self.subtensor_client.get_miners()
        executor_ids_by_miner = await asyncio.gather(
            *(self.miner_service.list_executor_ids(miner) for miner in miners)
        )
        return {
            executor_id: miner.hotkey
            for miner, executor_ids in zip(miners, executor_ids_by_miner, strict=True)
            for executor_id in executor_ids or []
        }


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
        )
        for pod in rented_executor.pods
        if pod.ssh_port and pod.status == POD_STATUS_RUNNING
    )
