import asyncio
import logging
import time

from core.config import settings
from scheduler.commands.node_telemetry import NodeTelemetryReading, ReadNodeTelemetry
from scheduler.interfaces import BackendDataSource, CommandRunner, DecisionPublisher, NodeSource
from scheduler.node_backend_data import build_node_backend_data
from scheduler.storage import NodeBackendData, StoredTelemetry
from scheduler.targets import Node
from services.redis_service import RedisService
from services.task.checks.rented_mid_cycle import renter_pod_created_after_snapshot

logger = logging.getLogger(__name__)

# half the pass period: every pass reads a node anew, two callers within one pass share the reading
TELEMETRY_MAX_AGE_SECONDS: float = 30.0
TELEMETRY_TIMEOUT_SECONDS: float = 10.0
# nodes read at the same time; the rest wait their turn
NODES_READ_AT_ONCE: int = 50


class RefreshedStorage:
    """The scheduler's `Storage`: nodes and rentals from the refreshed sources, telemetry read on demand when the
    stored reading is too old."""

    def __init__(
        self,
        *,
        node_source: NodeSource,
        redis_service: RedisService,
        backend_data_source: BackendDataSource,
        command_runner: CommandRunner,
        decision_publisher: DecisionPublisher,
    ) -> None:
        self.node_source = node_source
        self.redis_service = redis_service
        self.backend_data_source = backend_data_source
        self.command_runner = command_runner
        self.decision_publisher = decision_publisher
        # the last `get_nodes` answer: how a read reaches a node, and which stored readings are still wanted
        self.listed_node_by_executor_id: dict[str, Node] = {}
        self.stored_telemetry_by_executor_id: dict[str, StoredTelemetry] = {}
        # one read at a time per node; the task object is held because asyncio keeps only a weak reference
        self.telemetry_read_task_by_executor_id: dict[str, asyncio.Task[StoredTelemetry | None]] = {}
        self.node_slots = asyncio.Semaphore(NODES_READ_AT_ONCE)

    async def get_nodes(self) -> list[Node]:
        # A replacement registration or rental needs a fresh reading, including when the old request is in flight.
        nodes = await self.node_source.get_nodes()
        current_nodes = {node.executor_id: node for node in nodes}
        for executor_id in self.stored_telemetry_by_executor_id.keys() | self.telemetry_read_task_by_executor_id.keys():
            previous = self.listed_node_by_executor_id[executor_id]
            if not previous.has_same_registration_and_rental(current_nodes.get(executor_id)):
                self.stored_telemetry_by_executor_id.pop(executor_id, None)
                self.telemetry_read_task_by_executor_id.pop(executor_id, None)
        self.listed_node_by_executor_id = current_nodes
        return nodes

    async def get_node(self, executor_id: str) -> Node | None:
        # through `get_nodes`, so the rental state is as fresh as the sources allow
        await self.get_nodes()
        return self.listed_node_by_executor_id.get(executor_id)

    async def get_new_renter_pod(self, node: Node, pass_started_at: float) -> str | None:
        listed_at = node.rental_snapshot_at if node.rental_snapshot_at is not None else pass_started_at
        return await renter_pod_created_after_snapshot(
            self.redis_service, node.miner_hotkey, node.executor_id, node.rental_pod_ids, listed_at,
        )

    async def get_node_backend_data(self, executor_id: str) -> NodeBackendData:
        backend_data = await self.backend_data_source.get_backend_data()
        return build_node_backend_data(executor_id, self.listed_node_by_executor_id.get(executor_id), backend_data)

    async def get_telemetry(self, executor_id: str) -> StoredTelemetry | None:
        # an executor the last node list does not name is not read; concurrent callers for one node share a read
        node = self.listed_node_by_executor_id.get(executor_id)
        if node is None:
            return None
        stored_telemetry = self.stored_telemetry_by_executor_id.get(executor_id)
        if stored_telemetry is not None and time.time() - stored_telemetry.read_at < TELEMETRY_MAX_AGE_SECONDS:
            return stored_telemetry
        read_task = self.telemetry_read_task_by_executor_id.get(executor_id)
        if read_task is None:
            read_task = asyncio.create_task(self.read_and_store_telemetry(node))
            self.telemetry_read_task_by_executor_id[executor_id] = read_task
        try:
            return await read_task
        finally:
            if self.telemetry_read_task_by_executor_id.get(executor_id) is read_task:
                self.telemetry_read_task_by_executor_id.pop(executor_id)

    async def read_and_store_telemetry(self, node: Node) -> StoredTelemetry | None:
        # a silent node loses its stored reading: None tells the core it is silent now
        reading = await self.read_telemetry(node)
        if self.telemetry_read_task_by_executor_id.get(node.executor_id) is not asyncio.current_task():
            return None
        if reading is None:
            self.stored_telemetry_by_executor_id.pop(node.executor_id, None)
            return None
        stored_telemetry = StoredTelemetry(reading=reading, read_at=time.time())
        self.stored_telemetry_by_executor_id[node.executor_id] = stored_telemetry
        if not settings.VALIDATION_COMPARISON_ENABLED:
            await self.publish_telemetry(node, stored_telemetry)
        return stored_telemetry

    async def read_telemetry(self, node: Node) -> NodeTelemetryReading | None:
        # None when the node did not answer in time
        read_node_telemetry = ReadNodeTelemetry()
        try:
            # the wait for a slot is not the node's fault: the timeout starts after it
            async with self.node_slots:
                readings_by_command = await asyncio.wait_for(
                    self.command_runner.do_many(node, [read_node_telemetry], one_at_a_time=False),
                    timeout=TELEMETRY_TIMEOUT_SECONDS,
                )
        except Exception:
            logger.exception("telemetry failed: node=%s", node.executor_id)
            return None
        return readings_by_command.get(read_node_telemetry)

    async def publish_telemetry(self, node: Node, stored_telemetry: StoredTelemetry) -> None:
        # a failed publish must not fail the read
        try:
            await self.decision_publisher.publish_telemetry(node, stored_telemetry.reading, stored_telemetry.read_at)
        except Exception:
            logger.exception("telemetry publish failed: node=%s", node.executor_id)
