"""Where the scheduler takes what it knows about the outside world. The core never asks a miner, the backend or
a node for these: it takes the last known value from the storage and trusts the storage to keep it fresh.

Who fills the storage is not the core's business. Today the storage reads a value itself when it has none young
enough; later a loop of its own fills it; later still a stream from the node does. The core stays the same."""

from dataclasses import dataclass
from typing import Protocol

from protocol.vc_protocol.compute_requests import MaintenanceWindow

from scheduler.commands.node_telemetry import NodeTelemetryReading
from scheduler.targets import Node


@dataclass(frozen=True)
class StoredTelemetry:
    reading: NodeTelemetryReading
    read_at: float    # unix time the node answered; a rule that needs young figures compares it with now


@dataclass(frozen=True)
class NodeBackendData:
    # what the backend last said that concerns one node, already looked up; empty or None where it said nothing
    running_maintenance_window: MaintenanceWindow | None
    gpu_splitting_min_count: int | None
    rented_gpu_count: int | None    # None for a node without a pod, and when a pod does not say how many GPUs it holds
    filler_ports: list[int]
    # None when the storage lists no such node, so it knows none of its keys
    is_provider_banned_by_keys_or_executor_id: bool | None
    # the fleet-wide lists a rule matches against what the node itself reports
    banned_gpu_uuids: list[str]
    banned_provider_gpu_uuids: list[str]
    retained_volume_pod_ids: list[str]
    is_spot: bool | None = None
    default_job_owner: str | None = None
    filler_containers: tuple[str, ...] | None = None
    filler_killed_at_create: bool | None = None


class Storage(Protocol):
    async def get_nodes(self) -> list[Node]:
        """Every node the scheduler checks: the nodes the miners list merged with the backend's rentals.

        In: nothing.
        Out: one `Node` per executor, with `is_rented` and its rented pods as the backend last said. A manual
        rental is left out. A node only the backend knows is included.
        Freshness: the miners' lists and the rentals are each as old as the storage lets them get.
        """
        ...

    async def get_node(self, executor_id: str) -> Node | None:
        """One node as the storage knows it now.

        In: an executor id.
        Out: the `Node` with its current rental state, or None when the miners and the backend no longer list
        it. Used after a node's commands: a node whose rental began or ended meanwhile, or that is gone, makes
        their readings worthless.
        """
        ...

    async def get_new_renter_pod(self, node: Node, pass_started_at: float) -> str | None:
        """A renter create that the node's initial rental snapshot did not account for."""
        ...

    async def get_node_backend_data(self, executor_id: str) -> NodeBackendData:
        """What the backend last said about one node.

        In: an executor id.
        Out: the node's facts from the backend's rented list, the same one `get_nodes` merged in or a newer one,
        with the fleet-wide lists a rule matches the node's readings against. An executor the backend says
        nothing about gets empty per-node facts, never None.
        Given to the rules after a node's commands.
        """
        ...

    async def get_telemetry(self, executor_id: str) -> StoredTelemetry | None:
        """The node's last telemetry.

        In: the executor id of a node `get_nodes` lists. Only the key: how the storage reaches the node, if it
        has to, is its own business.
        Out: the reading with the time the node gave it, or None when the storage has nothing young enough:
        the node did not answer, or its last answer is older than the storage keeps. None is how the core
        learns a node is silent.
        A reading is published to the backend by whoever put it into the storage, once, not by the core.
        """
        ...
