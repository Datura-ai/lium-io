"""The check schedule's in-process store, copied to Redis between cycles so a restart keeps its measurements."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, fields

from core.log_message import StructuredLogger
from pydantic import TypeAdapter, ValidationError
from services.redis_service import RedisService
from services.rental_docker_sdk import RENTAL_NETWORK_NAME

from core.config import settings

from .check_runner import ScheduledCheck
from .check_schedule import SNAPSHOT_TTL, Measurement, Snapshot, SnapshotStore
from .checks.container_download_speed import ContainerDownloadMeasurement, ContainerDownloadSpeedCheck
from .checks.registry_pull import (
    REGISTRY_PULL_CONTROLS,
    REGISTRY_PULL_IMAGE,
    RegistryPullCheck,
    RegistryPullMeasurement,
)
from .checks.rented_throughput import _REDIS_PREFIX as RENTED_THROUGHPUT_PREFIX
from .checks.rented_throughput import _State as RentedThroughputState
from .failure_streak import FailureStreaks
from .invalidation import NodeState

logger = logging.getLogger(__name__)

# The version is raised by a release whose checks must measure every node again: older copies are not read.
SNAPSHOT_BACKUP_KEY = "check_schedule_snapshots:v2"


def _is_clean_old_download_pass(state: dict) -> bool:
    return bool(state["measured"]) and not state["failures_in_a_row"] and not state.get("upload_http_errors_in_a_row")


def _is_clean_old_registry_pass(state: dict) -> bool:
    # a state without a counter for every image never pulled them all
    failures_by_image = state["failures_by_image"]
    return state["outcome"] == "ok" and all(failures_by_image.get(image) == 0 for image in REGISTRY_PULL_CONTROLS)


def _rented_network_failed_after(rented_state_json: bytes | str | None, measured_at: float) -> bool:
    # by the minimums in force now, on the network renters use; an unreadable state says nothing
    rented = RentedThroughputState.from_raw(rented_state_json)
    if rented is None or rented.at <= measured_at:
        return False
    reading, endpoints = rented.reading, rented.reading.get("endpoints") or []
    return (
        reading.get("network_verdict") == "fail"
        and reading.get("min_mbps") == settings.CONTAINER_DOWNLOAD_SPEED_MIN_MBPS
        and reading.get("min_upload_mbps") == settings.CONTAINER_UPLOAD_SPEED_MIN_MBPS
        and bool(endpoints)
        and all(isinstance(e, dict) and e.get("network") == RENTAL_NETWORK_NAME for e in endpoints)
    )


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

    async def seed_passes_from_old_redis_state(self) -> None:
        # Remove in the next release: the last passes two checks kept in Redis before they moved to the schedule, so
        # the deploy does not measure the whole fleet at once. A failure costs only the seed.
        download_check, registry_check = ContainerDownloadSpeedCheck(), RegistryPullCheck()
        try:
            seeded_downloads = await self._seed_check_passes(
                "container_download_speed:",
                download_check,
                download_check.failure_streaks,
                _is_clean_old_download_pass,
                ContainerDownloadMeasurement(),
            )
            seeded_pulls = await self._seed_check_passes(
                "registry_pull_probe:",
                registry_check,
                registry_check.failure_streaks[REGISTRY_PULL_IMAGE],
                _is_clean_old_registry_pass,
                RegistryPullMeasurement(),
            )
            self.log.info("Old check passes seeded", downloads=seeded_downloads, registry_pulls=seeded_pulls)
        except Exception as exc:
            self.log.error("Old check passes not seeded", exc_info=True, error=repr(exc)[:300])

    async def _seed_check_passes(
        self,
        old_prefix: str,
        check: ScheduledCheck,
        failure_streaks: FailureStreaks,
        is_clean_pass: Callable[[dict], bool],
        measurement: Measurement,
    ) -> int:
        old_keys = [
            key.decode() if isinstance(key, bytes) else key
            async for key in self.redis_service.redis.scan_iter(match=f"{old_prefix}*", count=1000)
        ]
        # "<miner hotkey>:<executor uuid>", as node_key writes it; an older key with the uuid alone names no owner
        nodes = [node for key in old_keys if ":" in (node := key.removeprefix(old_prefix))]
        old_states = await self.redis_service.mget([f"{old_prefix}{node}" for node in nodes])
        streaks = await self.redis_service.mget([failure_streaks.key(node) for node in nodes])
        rented_states = await self.redis_service.mget(
            [f"{RENTED_THROUGHPUT_PREFIX}:{node.partition(':')[2]}" for node in nodes]
        )
        seeded = 0
        for node, old_state_json, streak, rented_state in zip(nodes, old_states, streaks, rented_states):
            snapshot_key = f"{node}:{check.check_id}"
            # a streak on record: this build has measured the node since, and that reading may have failed
            if streak is not None or self.store.last_snapshot(snapshot_key) is not None:
                continue
            try:
                old_state = json.loads(old_state_json)
                measured_at = float(old_state["at"])
                is_reusable = is_clean_pass(old_state)
            except (AttributeError, KeyError, TypeError, ValueError):
                continue  # not a state the last release wrote: the check runs live
            if check.schedule.invalidate_rule.rented_network_failed and _rented_network_failed_after(
                rented_state, measured_at
            ):
                continue
            if is_reusable and time.time() - measured_at < check.schedule.interval.total_seconds():
                self.store.save(snapshot_key, Snapshot(measured_at, measurement))
                seeded += 1
        return seeded
