"""The check schedule's in-process store, copied to Redis between cycles so a restart keeps its measurements."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, fields

from core.log_message import StructuredLogger
from pydantic import TypeAdapter, ValidationError
from services.redis_service import RedisService

from core.config import settings

from .check_schedule import SNAPSHOT_TTL, Measurement, Snapshot, SnapshotStore
from .invalidation import NodeState

logger = logging.getLogger(__name__)

# The version is raised by a release whose checks must measure every node again: older copies are not read.
SNAPSHOT_BACKUP_KEY = "check_schedule_snapshots:v2"


class SnapshotBackup:
    # The checks read only the in-process store; Redis holds a copy that outlives the process.
    def __init__(self, redis_service: RedisService, store: SnapshotStore):
        self.redis_service = redis_service
        self.store = store
        self.log = StructuredLogger(logger)

    async def save_store_to_redis(self) -> None:
        # the whole store under one key; a failed write costs only the copy, never the cycle
        try:
            # in observation a saved pass outlives a live failure on purpose: it must not be skipped on once a
            # restart turns skipping on, so the copy is left empty
            snapshots = self.store.snapshots if settings.CHECK_SCHEDULE_SKIP_ENABLED else {}
            saved_snapshots = [
                {
                    "key": key,
                    "measured_at": snapshot.measured_at,
                    "type": type(snapshot.measurement).__name__,
                    # not asdict: it recurses into what a node reported and deep-copies it
                    "measurement": {
                        field.name: getattr(snapshot.measurement, field.name)
                        for field in fields(snapshot.measurement)
                    },
                }
                for key, snapshot in snapshots.items()
            ]
            # a node with nothing saved has nothing a later change could void
            nodes_with_snapshots = {key.rsplit(":", 1)[0] for key in snapshots}
            saved_node_states = {
                node_key: asdict(node_state)
                for node_key, node_state in self.store.node_states.by_node.items()
                if node_key in nodes_with_snapshots
            }
            store_json = json.dumps({"snapshots": saved_snapshots, "node_states": saved_node_states})
            await self.redis_service.set(SNAPSHOT_BACKUP_KEY, store_json, ex=int(SNAPSHOT_TTL.total_seconds()))
            self.log.info(
                "Check schedule store saved", snapshots=len(saved_snapshots), json_bytes=len(store_json)
            )
        except Exception as exc:
            self.log.error("Check schedule store not saved", exc_info=True, error=repr(exc)[:300])

    async def restore_store_from_redis(self) -> None:
        # the copy the last cycle left; whatever is not read back runs live, as every check did after a restart
        try:
            store_json = await self.redis_service.get(SNAPSHOT_BACKUP_KEY)
            saved_store = json.loads(store_json) if store_json else {"snapshots": [], "node_states": {}}
            saved_snapshots = saved_store["snapshots"]
            node_state_adapter = TypeAdapter(NodeState)
            for node_key, saved_node_state in saved_store["node_states"].items():
                try:
                    self.store.node_states.by_node[node_key] = node_state_adapter.validate_python(saved_node_state)
                except ValidationError:
                    continue  # this build reads the state differently: the node counts as changed and runs live
            measurement_adapters = {
                measurement_type.__name__: TypeAdapter(measurement_type)
                for measurement_type in Measurement.__subclasses__()
            }
            for saved in saved_snapshots:
                measurement_adapter = measurement_adapters.get(saved["type"])
                if measurement_adapter is None:
                    continue  # saved by a build that had this check's measurement: the check runs live
                try:
                    snapshot = Snapshot(
                        float(saved["measured_at"]), measurement_adapter.validate_python(saved["measurement"])
                    )
                except (ValidationError, TypeError, ValueError):
                    continue  # this build reads the entry differently: the check runs live
                self.store.save(saved["key"], snapshot)
            self.log.info(
                "Check schedule store restored", saved=len(saved_snapshots), restored=len(self.store.snapshots)
            )
        except Exception as exc:
            self.log.error("Check schedule store not restored", exc_info=True, error=repr(exc)[:300])
