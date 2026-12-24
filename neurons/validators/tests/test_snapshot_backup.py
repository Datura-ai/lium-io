import json
import logging

import pytest
from neurons.validators.src.services.task.check_schedule import Snapshot, SnapshotStore
from neurons.validators.src.services.task.checks.capability import CapabilityMeasurement
from neurons.validators.src.services.task.checks.port_connectivity import PortsMeasurement
from neurons.validators.src.services.task.checks.verifyx import VerifyxMeasurement
from neurons.validators.src.services.task.invalidation import NodeState
from neurons.validators.src.services.task.messages import CheckScheduleMessages
from neurons.validators.src.services.task.snapshot_backup import (
    SNAPSHOT_BACKUP_KEY,
    SnapshotBackup,
)
from services.const import MIN_PORT_COUNT

from core.config import settings
from tests.test_check_schedule import port_context, ports, run_pipeline


class KeyValueRedis:
    def __init__(self):
        self.values: dict[str, str] = {}
        self.lifetimes: dict[str, int | None] = {}

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.values[key] = value
        self.lifetimes[key] = ex
        return True

    async def get(self, key: str) -> str | None:
        return self.values.get(key)


class UnreachableRedis:
    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        raise ConnectionError("redis is down")

    async def get(self, key: str) -> str | None:
        raise ConnectionError("redis is down")


@pytest.fixture(autouse=True)
def skipping_enabled(monkeypatch):
    monkeypatch.setattr(settings, "CHECK_SCHEDULE_SKIP_ENABLED", True)


def errors(caplog):
    return [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]


@pytest.mark.asyncio
async def test_store_restored_after_a_restart_holds_every_measurement_as_it_was_saved(monkeypatch):
    monkeypatch.setattr("neurons.validators.src.services.task.check_schedule.time.time", lambda: 2000.0)
    redis = KeyValueRedis()
    store_before_restart = SnapshotStore()
    store_before_restart.save("hotkey:node:ports", Snapshot(1000.0, PortsMeasurement(((22, 8000), (80, 8001)), 2, 100, True)))
    store_before_restart.save("hotkey:node:capability", Snapshot(1100.0, CapabilityMeasurement({"0": {"tflops": 2**70}})))
    store_before_restart.save("hotkey:node:verifyx", Snapshot(1200.0, VerifyxMeasurement()))
    store_before_restart.node_states.by_node["hotkey:node"] = NodeState("GPU-a", "203.0.113.7|8000-8001", "boot-1", 900.0, 800.0, 700.0)
    await SnapshotBackup(redis, store_before_restart).save_store_to_redis()
    store_after_restart = SnapshotStore()

    await SnapshotBackup(redis, store_after_restart).restore_store_from_redis()

    assert store_after_restart.snapshots == store_before_restart.snapshots
    assert store_after_restart.node_states.by_node == store_before_restart.node_states.by_node
    assert list(store_after_restart.snapshots) == list(store_before_restart.snapshots)
    assert redis.lifetimes[SNAPSHOT_BACKUP_KEY] == 7 * 24 * 3600


@pytest.mark.asyncio
async def test_deeply_nested_metrics_of_one_node_do_not_stop_the_save(monkeypatch, caplog):
    monkeypatch.setattr("neurons.validators.src.services.task.check_schedule.time.time", lambda: 2000.0)
    nested_metrics: dict = {}
    for _ in range(600):
        nested_metrics = {"deeper": nested_metrics}
    redis = KeyValueRedis()
    store = SnapshotStore()
    store.save("hotkey:node:capability", Snapshot(1100.0, CapabilityMeasurement(nested_metrics)))

    await SnapshotBackup(redis, store).save_store_to_redis()

    assert errors(caplog) == []
    assert SNAPSHOT_BACKUP_KEY in redis.values


@pytest.mark.asyncio
async def test_port_check_skips_on_a_store_restored_after_a_restart(monkeypatch):
    redis = KeyValueRedis()
    store_before_restart = SnapshotStore()
    ctx = port_context()
    await run_pipeline(ports(store_before_restart), ctx)
    await SnapshotBackup(redis, store_before_restart).save_store_to_redis()
    store_after_restart = SnapshotStore()
    await SnapshotBackup(redis, store_after_restart).restore_store_from_redis()
    ctx.services.connectivity.called_with = None

    passed, events, final = await run_pipeline(ports(store_after_restart), ctx)

    assert passed
    assert ctx.services.connectivity.called_with is None
    assert final.port_count == MIN_PORT_COUNT
    assert events[0].reason_code == CheckScheduleMessages.MEASUREMENT_REUSED.reason


@pytest.mark.asyncio
async def test_restore_with_nothing_saved_leaves_the_store_empty(caplog):
    store = SnapshotStore()

    await SnapshotBackup(KeyValueRedis(), store).restore_store_from_redis()

    assert store.snapshots == {}
    assert errors(caplog) == []


@pytest.mark.asyncio
async def test_restore_leaves_out_a_measurement_this_build_cannot_read(monkeypatch):
    monkeypatch.setattr("neurons.validators.src.services.task.check_schedule.time.time", lambda: 2000.0)
    redis = KeyValueRedis()
    redis.values[SNAPSHOT_BACKUP_KEY] = json.dumps({"node_states": {"hotkey:node": {"gpu_uuids": "GPU-a"}}, "snapshots": [
        {"key": "hotkey:node:gone", "measured_at": 1000.0, "type": "MeasurementOfARemovedCheck", "measurement": {}},
        {"key": "hotkey:node:ports", "measured_at": 1100.0, "type": "PortsMeasurement", "measurement": {"ports": []}},
        {"key": "hotkey:node:capability", "measured_at": None, "type": "CapabilityMeasurement", "measurement": {"gpu_metrics": None}},
        {"key": "hotkey:node:verifyx", "measured_at": 1200.0, "type": "VerifyxMeasurement", "measurement": {}},
    ]})
    store = SnapshotStore()

    await SnapshotBackup(redis, store).restore_store_from_redis()

    assert store.snapshots == {"hotkey:node:verifyx": Snapshot(1200.0, VerifyxMeasurement())}
    assert store.node_states.by_node == {}


@pytest.mark.asyncio
async def test_restore_leaves_out_a_port_check_saved_without_sysbox(monkeypatch):
    # an older build saved these; read back, one slow image download kept a recovered node at score 0
    monkeypatch.setattr("neurons.validators.src.services.task.check_schedule.time.time", lambda: 2000.0)
    redis = KeyValueRedis()
    redis.values[SNAPSHOT_BACKUP_KEY] = json.dumps({"node_states": {}, "snapshots": [
        {"key": f"hotkey:{node}:ports", "measured_at": 1000.0, "type": "PortsMeasurement", "measurement": {
            "verified_port_pairs": [[22, 8000]], "probed_port_count": 1, "declared_port_count": 100, "sysbox_runtime": sysbox,
        }}
        for node, sysbox in (("missed", False), ("passed", True))
    ]})
    store = SnapshotStore()

    await SnapshotBackup(redis, store).restore_store_from_redis()

    assert store.snapshots == {"hotkey:passed:ports": Snapshot(1000.0, PortsMeasurement(((22, 8000),), 1, 100, True))}


@pytest.mark.asyncio
async def test_unreachable_redis_fails_neither_the_save_nor_the_restore(monkeypatch, caplog):
    monkeypatch.setattr("neurons.validators.src.services.task.check_schedule.time.time", lambda: 2000.0)
    store = SnapshotStore()
    store.save("hotkey:node:verifyx", Snapshot(1200.0, VerifyxMeasurement()))
    backup = SnapshotBackup(UnreachableRedis(), store)

    await backup.save_store_to_redis()
    await backup.restore_store_from_redis()

    assert list(store.snapshots) == ["hotkey:node:verifyx"]
    assert errors(caplog) == ["Check schedule store not saved", "Check schedule store not restored"]


@pytest.mark.asyncio
async def test_observation_saves_an_empty_copy_so_a_restart_into_skipping_measures_every_node(monkeypatch):
    monkeypatch.setattr("neurons.validators.src.services.task.check_schedule.time.time", lambda: 2000.0)
    monkeypatch.setattr(settings, "CHECK_SCHEDULE_SKIP_ENABLED", False)
    redis = KeyValueRedis()
    store_in_observation = SnapshotStore()
    store_in_observation.save("hotkey:node:verifyx", Snapshot(1200.0, VerifyxMeasurement()))
    await SnapshotBackup(redis, store_in_observation).save_store_to_redis()
    store_after_restart = SnapshotStore()

    await SnapshotBackup(redis, store_after_restart).restore_store_from_redis()

    assert store_after_restart.snapshots == {}
    assert list(store_in_observation.snapshots) == ["hotkey:node:verifyx"]
