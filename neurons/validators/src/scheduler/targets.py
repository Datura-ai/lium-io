"""What a check is run on: a node or a rented pod on it."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RentedPod:
    pod_id: str
    executor_id: str
    node_ip_address: str
    ssh_port: int | None
    container_name: str    # the pod's container on the node, as the backend's rented list names it
    container_id: str | None = None

    @property
    def target_id(self) -> str:
        return self.pod_id


@dataclass(frozen=True)
class Node:
    executor_id: str
    miner_hotkey: str
    public_address: str    # where the miner says the node is; the backend's record for a node only the backend lists
    is_rented: bool
    rented_pods: tuple[RentedPod, ...]    # only the running ones with an SSH port
    miner_coldkey: str | None = None    # None for a node only the backend lists
    executor_port: int | None = None
    rental_snapshot_at: float | None = None
    rental_pod_ids: frozenset[str] = frozenset()    # includes stopped pods and pods without SSH
    fleet_ssh_target_count: int | None = None
    listed_owner_hotkey: str | None = None
    rental_registration_conflict: bool = False
    owned_rental_gpu_count: int | None = None

    @property
    def target_id(self) -> str:
        return self.executor_id


Target = Node | RentedPod
