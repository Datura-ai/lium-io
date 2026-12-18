"""The check schedule's in-process store, copied to Redis between cycles so a restart keeps its measurements."""

from __future__ import annotations

import json
import logging
from dataclasses import fields

from core.log_message import StructuredLogger
from pydantic import TypeAdapter, ValidationError
from services.redis_service import RedisService

from .check_schedule import SNAPSHOT_TTL, Measurement, Snapshot, SnapshotStore

logger = logging.getLogger(__name__)

# The version is raised by a release whose checks must measure every node again: older copies are not read.
SNAPSHOT_BACKUP_KEY = "check_schedule_snapshots:v1"


class SnapshotBackup:
    # The checks read only the in-process store; Redis holds a copy that outlives the process.
    def __init__(self, redis_service: RedisService, store: SnapshotStore):
        self.redis_service = redis_service
        self.store = store
        self.log = StructuredLogger(logger)

    async def save_store_to_redis(self) -> None:
        # the whole store under one key; a failed write costs only the copy, never the cycle
        try:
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
                for key, snapshot in self.store.snapshots.items()
            ]
            payload = json.dumps(saved_snapshots)
            await self.redis_service.set(SNAPSHOT_BACKUP_KEY, payload, ex=int(SNAPSHOT_TTL.total_seconds()))
            self.log.info("Check schedule store saved", snapshots=len(saved_snapshots), payload_bytes=len(payload))
        except Exception as exc:
            self.log.error("Check schedule store not saved", exc_info=True, error=repr(exc)[:300])

    async def restore_store_from_redis(self) -> None:
        # the copy the last cycle left; a failed read leaves the store empty and every check runs live
        try:
            payload = await self.redis_service.get(SNAPSHOT_BACKUP_KEY)
            saved_snapshots = json.loads(payload) if payload else []
            measurement_adapters = {
                measurement_type.__name__: TypeAdapter(measurement_type)
                for measurement_type in Measurement.__subclasses__()
            }
            for saved in saved_snapshots:
                measurement_adapter = measurement_adapters.get(saved["type"])
                if measurement_adapter is None:
                    continue  # saved by a build that had this check's measurement: the check runs live
                try:
                    measurement = measurement_adapter.validate_python(saved["measurement"])
                except ValidationError:
                    continue  # this build reads the measurement differently: the check runs live
                self.store.save(saved["key"], Snapshot(saved["measured_at"], measurement))
            self.log.info(
                "Check schedule store restored", saved=len(saved_snapshots), restored=len(self.store.snapshots)
            )
        except Exception as exc:
            self.log.error("Check schedule store not restored", exc_info=True, error=repr(exc)[:300])
