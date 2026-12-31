import fnmatch
import json
import logging
import time
from dataclasses import asdict

import pytest
from neurons.validators.src.services.task.check_runner import CheckRunner
from neurons.validators.src.services.task.check_schedule import Snapshot, SnapshotStore
from neurons.validators.src.services.task.checks.capability import CapabilityMeasurement
from neurons.validators.src.services.task.checks.container_download_speed import (
    ContainerDownloadMeasurement,
    ContainerDownloadSpeedCheck,
)
from neurons.validators.src.services.task.checks.port_connectivity import PortsMeasurement
from neurons.validators.src.services.task.checks.registry_pull import (
    REGISTRY_PULL_CONTROLS,
    REGISTRY_PULL_IMAGE,
    RegistryPullCheck,
    RegistryPullMeasurement,
)
from neurons.validators.src.services.task.checks.verifyx import VerifyxMeasurement
from neurons.validators.src.services.task.invalidation import NodeState
from neurons.validators.src.services.task.messages import CheckScheduleMessages
from neurons.validators.src.services.task.snapshot_backup import (
    SNAPSHOT_BACKUP_KEY,
    SnapshotBackup,
)
from services.const import MIN_PORT_COUNT

from core.config import settings
from tests.test_check_schedule import port_context, ports, run_check_in_new_cycle, run_pipeline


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

    async def mget(self, keys: list[str]) -> list[str | None]:
        return [self.values.get(key) for key in keys]

    @property
    def redis(self):
        return self

    async def scan_iter(self, match: str, count: int):
        for key in fnmatch.filter(self.values, match):
            yield key.encode()


class UnreachableRedis:
    @property
    def redis(self):
        raise ConnectionError("redis is down")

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


@pytest.mark.asyncio
async def test_a_node_state_saved_before_the_rented_network_field_restores():
    redis = KeyValueRedis()
    node_state = NodeState("GPU-a", "ports", "boot-1", 900.0, 800.0, 700.0)
    saved = {key: value for key, value in asdict(node_state).items() if key != "rented_network_failed_at"}
    redis.values[SNAPSHOT_BACKUP_KEY] = json.dumps({"node_states": {"hotkey:node": saved}, "snapshots": []})
    store = SnapshotStore()

    await SnapshotBackup(redis, store).restore_store_from_redis()

    assert store.node_states.by_node == {"hotkey:node": node_state}


# what the release before the check schedule wrote for a clean pass
def old_download_state(at: float) -> str:
    return json.dumps({
        "at": at, "failures_in_a_row": 0, "readings": [], "measured": True,
        "failing_readings_on_rentals_network": 0, "upload_http_errors_in_a_row": 0, "interval_from": None,
    })


def old_registry_state(at: float) -> str:
    return json.dumps({
        "at": at, "outcome": "ok", "failures_in_a_row": 0, "failures_by_image": dict.fromkeys(REGISTRY_PULL_CONTROLS, 0),
        "reading": {}, "no_verdict": None, "hub_control": None,
    })


@pytest.mark.asyncio
async def test_seeded_passes_are_reused_by_the_check_runner_for_a_node_it_sees_for_the_first_time(caplog):
    ctx = port_context()
    node = f"{ctx.miner_hotkey}:{ctx.executor.uuid}"
    measured_at = time.time() - 3600
    redis = KeyValueRedis()
    redis.values[f"container_download_speed:{node}"] = old_download_state(measured_at)
    redis.values[f"registry_pull_probe:{node}"] = old_registry_state(measured_at)
    store = SnapshotStore()

    await SnapshotBackup(redis, store).seed_passes_from_old_redis_state()

    # no runner in this context: a live run of either check would raise
    for check in (ContainerDownloadSpeedCheck(), RegistryPullCheck()):
        result = await run_check_in_new_cycle(CheckRunner(store), check, ctx)
        assert result.event.reason_code == CheckScheduleMessages.MEASUREMENT_REUSED.reason
    assert store.snapshots == {
        f"{node}:{ContainerDownloadSpeedCheck.check_id}": Snapshot(measured_at, ContainerDownloadMeasurement()),
        f"{node}:{RegistryPullCheck.check_id}": Snapshot(measured_at, RegistryPullMeasurement()),
    }
    assert errors(caplog) == []


@pytest.mark.parametrize(
    ("key", "old_state", "age_hours", "changed"),
    [
        ("container_download_speed:hotkey:node", old_download_state, 1, {"failures_in_a_row": 1}),
        ("container_download_speed:hotkey:node", old_download_state, 1, {"measured": False}),
        ("container_download_speed:hotkey:node", old_download_state, 1, {"upload_http_errors_in_a_row": 4}),
        ("container_download_speed:hotkey:node", old_download_state, 7, {}),
        ("container_download_speed:node", old_download_state, 1, {}),
        ("container_download_speed:hotkey:node", old_download_state, 1, {"at": None}),
        ("registry_pull_probe:hotkey:node", old_registry_state, 1, {"outcome": "rate_limited"}),
        ("registry_pull_probe:hotkey:node", old_registry_state, 1, {"failures_by_image": {}}),
        ("registry_pull_probe:hotkey:node", old_registry_state, 1, {
            "failures_by_image": {**dict.fromkeys(REGISTRY_PULL_CONTROLS, 0), REGISTRY_PULL_IMAGE: 1},
        }),
        ("registry_pull_probe:hotkey:node", old_registry_state, 7, {}),
    ],
    ids=[
        "open-failure", "no-verdict", "uploads-refused", "expired", "no-hotkey", "unreadable",
        "image-without-verdict", "one-image-only", "failing-image", "pull-expired",
    ],
)
@pytest.mark.asyncio
async def test_only_a_fresh_clean_pass_is_seeded(key, old_state, age_hours, changed, caplog):
    redis = KeyValueRedis()
    redis.values[key] = json.dumps({**json.loads(old_state(time.time() - age_hours * 3600)), **changed})
    store = SnapshotStore()

    await SnapshotBackup(redis, store).seed_passes_from_old_redis_state()

    assert store.snapshots == {}
    assert errors(caplog) == []


@pytest.mark.asyncio
async def test_a_seed_replaces_neither_a_restored_snapshot_nor_a_reading_of_this_build():
    now = time.time()
    redis = KeyValueRedis()
    for node in ("restored", "measured-since"):
        redis.values[f"container_download_speed:hotkey:{node}"] = old_download_state(now - 3600)
        redis.values[f"registry_pull_probe:hotkey:{node}"] = old_registry_state(now - 3600)
    redis.values[ContainerDownloadSpeedCheck().failure_streaks.key("hotkey:measured-since")] = "{}"
    redis.values[RegistryPullCheck().failure_streaks[REGISTRY_PULL_IMAGE].key("hotkey:measured-since")] = "{}"
    store = SnapshotStore()
    restored = {
        f"hotkey:restored:{ContainerDownloadSpeedCheck.check_id}": Snapshot(now - 60, ContainerDownloadMeasurement()),
        f"hotkey:restored:{RegistryPullCheck.check_id}": Snapshot(now - 60, RegistryPullMeasurement()),
    }
    store.snapshots.update(restored)

    await SnapshotBackup(redis, store).seed_passes_from_old_redis_state()

    assert store.snapshots == restored


@pytest.mark.asyncio
async def test_a_failed_seed_costs_only_the_seed(caplog):
    store = SnapshotStore()

    await SnapshotBackup(UnreachableRedis(), store).seed_passes_from_old_redis_state()

    assert store.snapshots == {}
    assert errors(caplog) == ["Old check passes not seeded"]


@pytest.mark.parametrize(
    ("minutes_after_the_pass", "changed", "download_seeded"),
    [
        (30, {}, False),
        (-30, {}, True),
        (30, {"network_verdict": "pass"}, True),
        (30, {"network_verdict": "pass", "disk_verdict": "fail"}, True),
        (30, {"min_mbps": settings.CONTAINER_DOWNLOAD_SPEED_MIN_MBPS + 1}, True),
        (30, {"endpoints": [{"endpoint": "hf", "network": "bridge"}]}, True),
        (30, None, True),
    ],
    ids=["later-failure", "earlier-failure", "later-pass", "disk-only", "other-minimums", "bridge", "unreadable"],
)
@pytest.mark.asyncio
async def test_a_later_rented_network_failure_blocks_only_the_download_seed(
    minutes_after_the_pass, changed, download_seeded, caplog
):
    measured_at = time.time() - 3600
    failed_reading = {
        "endpoints": [{"endpoint": "hf", "network": "lium-rentals"}],
        "network_verdict": "fail",
        "disk_verdict": "pass",
        "min_mbps": settings.CONTAINER_DOWNLOAD_SPEED_MIN_MBPS,
        "min_upload_mbps": settings.CONTAINER_UPLOAD_SPEED_MIN_MBPS,
    }
    redis = KeyValueRedis()
    redis.values["container_download_speed:hotkey:node"] = old_download_state(measured_at)
    redis.values["registry_pull_probe:hotkey:node"] = old_registry_state(measured_at)
    redis.values["rented_throughput:node"] = (
        "not json"
        if changed is None
        else json.dumps({"at": measured_at + minutes_after_the_pass * 60, "reading": {**failed_reading, **changed}})
    )
    store = SnapshotStore()

    await SnapshotBackup(redis, store).seed_passes_from_old_redis_state()

    assert (f"hotkey:node:{ContainerDownloadSpeedCheck.check_id}" in store.snapshots) is download_seeded
    assert f"hotkey:node:{RegistryPullCheck.check_id}" in store.snapshots
    assert errors(caplog) == []
