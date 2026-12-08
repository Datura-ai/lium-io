"""The rentals shadow: field statuses, log-only, sampled, off by default."""

from __future__ import annotations

import json
import logging

import pytest
import services.task.checks.liumd_rentals_shadow as rentals_shadow
from protocol.vc_protocol.compute_requests import (
    RentedExecutor,
    RentedExecutorsResponse,
    RentedPod,
)
from services.executor_api_client import LiumdUnavailable
from services.liumd_exec_client import LiumdCollectSnapshot, LiumdRefusal
from services.task.checks.liumd_rentals_shadow import (
    LiumdRentalsShadowCheck,
    compare_rentals_snapshot,
)

from core.config import settings
from tests.helpers import build_context_config, build_services, build_state, make_context

POD_ID = "a" * 64
FILLER_ID = "b" * 64
SELF_ID = "c" * 64
POD_DIGEST = "sha256:" + "1" * 64
FILLER_DIGEST = "sha256:" + "2" * 64
SELF_DIGEST = "sha256:" + "3" * 64

SNAPSHOT = {
    "containers": [
        {
            "id": POD_ID,
            "name": "pod_abc",
            "state": "running",
            "host_pid": 4242,
            "pid_mode": "",
            "image_digest": POD_DIGEST,
            "image_repository": "daturaai/pod",
            "lium": {
                "owned": True,
                "pod_id": "abc",
                "container_type": "pod",
                "cpu_count": "8",
            },
            "labels": {"io.lium.pod_id": "abc", "io.lium.cpu_count": "8"},
            "resources": {
                "cpu_quota": 800_000,
                "cpu_period": 100_000,
                "cpu_shares": 1024,
                "nano_cpus": 8_000_000_000,
                "cpuset_cpus": "",
                "memory_limit": 34_359_738_368,
                "pids_limit": 4096,
                "shm_size": 67_108_864,
                "oom_score_adj": 0,
            },
            "network": {
                "mode": "lium-rentals-abc",
                "host": False,
                "networks": [
                    {
                        "name": "lium-rentals-abc",
                        "network_id": "net-pod",
                        "ip_address": "10.200.0.2",
                    }
                ],
                "ports": [{"container_port": "22/tcp", "host_ip": "0.0.0.0", "host_port": 20022}],
            },
            "mounts": [
                {
                    "kind": "volume",
                    "volume_name": "volume_abc",
                    "destination": "/workspace",
                    "read_only": False,
                }
            ],
            "devices": [{"path_on_host": "/dev/nvidia0"}],
            "device_requests": [{"count": 1, "capabilities": [["gpu"]]}],
            "ulimits": [{"name": "nofile", "soft": 1024, "hard": 4096}],
            "raw": {"HostConfig": {}},
        },
        {
            "id": FILLER_ID,
            "name": "filler_xyz",
            "state": "running",
            "host_pid": 880,
            "pid_mode": "host",
            "image_digest": FILLER_DIGEST,
            "image_repository": "daturaai/filler",
            "lium": {
                "owned": True,
                "pod_id": "run-1",
                "container_type": "filler",
                "workload": "filler",
            },
            "labels": {"io.lium.pod_id": "run-1", "io.lium.workload": "filler"},
            "resources": {"nano_cpus": 4_000_000_000},
            "network": {"mode": "host", "host": True, "networks": [], "ports": []},
            "mounts": [],
            "devices": [],
            "device_requests": [],
            "ulimits": [],
            "raw": {"HostConfig": {}},
        },
        {
            "id": SELF_ID,
            "name": "liumd-agent",
            "state": "running",
            "host_pid": 555,
            "pid_mode": "host",
            "image_digest": SELF_DIGEST,
            "image_repository": "daturaai/executor",
            "lium": {"owned": False, "container_type": "other"},
            "labels": {},
            "resources": {"shm_size": 67_108_864},
            "network": {"mode": "bridge", "host": False, "networks": [], "ports": []},
            "mounts": [],
            "devices": [],
            "device_requests": [],
            "ulimits": [],
            "raw": {"HostConfig": {}},
        },
    ],
    "self_container_id": SELF_ID,
    "errors": [],
    "bounds": {"containers_listed": 4, "containers_kept": 3},
}

SPECS = {
    "docker": {
        "container_id": SELF_ID,
        "containers": [
            {
                "container_id": POD_ID,
                "name": "pod_abc",
                "digest": POD_DIGEST,
                "repository": "daturaai/pod",
            },
            {
                "container_id": FILLER_ID,
                "name": "filler_xyz",
                "digest": FILLER_DIGEST,
                "repository": "daturaai/filler",
            },
            {
                "container_id": SELF_ID,
                "name": "liumd-agent",
                "digest": SELF_DIGEST,
                "repository": "daturaai/executor",
            },
        ],
    },
    "cpu": {"count": 32},
    "executor_pid_mode": "host",
}

RENTED = RentedExecutorsResponse(
    executors={
        "executor-123": RentedExecutor(
            miner_hotkey="miner-hotkey",
            executor_ip_address="1.2.3.4",
            executor_ip_port="22",
            pods=[
                RentedPod(
                    pod_id="abc",
                    container_name="pod_abc",
                    container_id=POD_ID,
                    status="RUNNING",
                )
            ],
        )
    },
    all_filler_containers_by_executor={"executor-123": ["filler_xyz"]},
)


class _Redis:
    def __init__(self, counter: int = 1):
        self.counter = counter

    async def incr(self, key, ex=None):
        return self.counter


class _Client:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    async def collect_rentals(self, ssh, intent):
        self.calls.append(intent)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _snapshot(payload=None) -> dict:
    return json.loads(json.dumps(payload or SNAPSHOT))


def _collected(snapshot=None) -> LiumdCollectSnapshot:
    return LiumdCollectSnapshot(
        nonce="0123456789abcdef0123456789abcdef",
        executor_uuid="executor-123",
        collected_at=1_800_000_000,
        elapsed_ms=12,
        snapshot=_snapshot(snapshot),
        build_sha="abc1234",
        round_trip_ms=900,
    )


def _context(*, redis=None, specs=SPECS, rented_data=RENTED, rented_pod_faults=None):
    return make_context(
        services=build_services(redis=redis or _Redis()),
        config=build_context_config(validator_keypair=object()),
        state=build_state(
            specs=specs,
            rented_data=rented_data,
            rented_pod_faults=rented_pod_faults,
        ),
        ssh=object(),
    )


def _check(answer) -> tuple[LiumdRentalsShadowCheck, _Client]:
    client = _Client(answer)
    return LiumdRentalsShadowCheck(client_factory=lambda ctx, timeout: client), client


@pytest.fixture(autouse=True)
def _flags(monkeypatch):
    monkeypatch.setattr(settings, "LIUMD_RENTALS_SHADOW_ENABLED", True)
    monkeypatch.setattr(settings, "LIUMD_RENTALS_SHADOW_EVERY_N_CYCLES", 1)
    monkeypatch.setattr(settings, "LIUMD_RENTALS_SHADOW_TIMEOUT_SECONDS", 90)


def _records(caplog) -> list[dict]:
    return [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == rentals_shadow.__name__ and record.getMessage().startswith("{")
    ]


@pytest.mark.asyncio
async def test_every_parity_field_matches_and_one_line_per_field_is_logged(caplog):
    caplog.set_level(logging.INFO, logger=rentals_shadow.__name__)
    check, client = _check(_collected())
    result = await check.run(_context(rented_pod_faults={"abc": []}))
    assert result.passed is True
    assert result.updates == {}
    assert client.calls and client.calls[0]["domain"] == "rentals"
    records = _records(caplog)
    fields = {record["field"]: record for record in records if "field" in record}
    assert fields["docker.container_id"]["status"] == "match"
    assert fields["executor_pid_mode"]["status"] == "match"
    assert fields["executor_pid_mode"]["old"] == "host"
    assert fields["docker.containers.pod_abc.container_id"]["status"] == "match"
    assert fields["docker.containers.pod_abc.digest"]["status"] == "match"
    assert fields["docker.containers.filler_xyz.repository"]["status"] == "match"
    assert fields["rented_pods.pod_abc.present"]["status"] == "match"
    assert fields["rented_pods.pod_abc.container_id"]["status"] == "match"
    assert fields["rented_pods.pod_abc.pod_label"]["status"] == "match"
    assert fields["rented_pods.pod_abc.state"]["status"] == "match"
    assert fields["rented_pods.pod_abc.selected_for_pod_checks"]["status"] == "match"
    assert fields["rented_pods.pod_abc.pid_readable"]["status"] == "match"
    assert fields["rented_fillers.filler_xyz.present"]["status"] == "match"
    assert fields["rented_fillers.filler_xyz.state"]["status"] == "match"
    assert fields["rented_pods.pod_abc.pod_state.cpu_findings"]["status"] == "match"
    assert fields["rented_pods.pod_abc.pod_state.proc_fuse"]["status"] == "missing_new"
    assert fields["rented_pods.pod_abc.pod_state.proc_fuse"]["scope"] == "uncollected"
    assert fields["rented_pods.pod_abc.pod_state.oom_priority"]["scope"] == "uncollected"
    assert fields["rented_containers.pod_abc.resources.pids_limit"]["scope"] == "new"
    assert fields["rented_containers.pod_abc.network.host_network"]["new"] is False
    assert fields["rented_containers.pod_abc.ownership_labels"]["new"] == [
        "io.lium.cpu_count",
        "io.lium.pod_id",
    ]
    summary = [record for record in records if "summary" in record][0]
    assert summary["summary"]["parity"]["different"] == 0
    assert summary["summary"]["parity"]["missing_new"] == 0
    assert summary["summary"]["uncollected"]["total"] == 2


@pytest.mark.asyncio
async def test_a_different_digest_is_logged_and_never_fails_the_node(caplog):
    caplog.set_level(logging.INFO, logger=rentals_shadow.__name__)
    changed = _snapshot()
    changed["containers"][0]["image_digest"] = "sha256:" + "9" * 64
    check, _ = _check(_collected(changed))
    result = await check.run(_context(rented_pod_faults={"abc": []}))
    assert result.passed is True
    fields = {record["field"]: record for record in _records(caplog) if "field" in record}
    assert fields["docker.containers.pod_abc.digest"]["status"] == "different"
    assert fields["docker.containers.pod_abc.digest"]["old"] == POD_DIGEST
    assert fields["docker.containers.pod_abc.digest"]["new"] == "sha256:" + "9" * 64


@pytest.mark.asyncio
async def test_a_running_pod_without_an_init_pid_cannot_be_read_by_the_ownership_check(caplog):
    caplog.set_level(logging.INFO, logger=rentals_shadow.__name__)
    changed = _snapshot()
    changed["containers"][0]["host_pid"] = 0
    check, _ = _check(_collected(changed))
    result = await check.run(_context(rented_pod_faults={"abc": []}))
    assert result.passed is True
    fields = {record["field"]: record for record in _records(caplog) if "field" in record}
    assert fields["rented_pods.pod_abc.pid_readable"]["status"] == "different"
    assert fields["rented_pods.pod_abc.pid_readable"]["new"] is False


@pytest.mark.asyncio
async def test_a_pod_cut_below_its_cpu_share_matches_the_resources_verdict(caplog):
    caplog.set_level(logging.INFO, logger=rentals_shadow.__name__)
    cut = _snapshot()
    cut["containers"][0]["resources"]["cpuset_cpus"] = "0-1"
    check, _ = _check(_collected(cut))
    result = await check.run(_context(rented_pod_faults={"abc": ["cpuset_pinned"]}))
    assert result.passed is True
    fields = {record["field"]: record for record in _records(caplog) if "field" in record}
    assert fields["rented_pods.pod_abc.pod_state.cpu_findings"]["status"] == "match"
    assert fields["rented_pods.pod_abc.pod_state.cpu_findings"]["new"] == ["cpuset_pinned"]


@pytest.mark.asyncio
async def test_the_snapshot_config_alone_is_compared_with_the_stored_verdict(caplog):
    # A cgroup-only finding is not in the snapshot; the stored verdict still carries it, so the
    # difference is logged with the note that names the missing read instead of being hidden.
    caplog.set_level(logging.INFO, logger=rentals_shadow.__name__)
    check, _ = _check(_collected())
    result = await check.run(_context(rented_pod_faults={"abc": ["cpuset_pinned"]}))
    assert result.passed is True
    fields = {record["field"]: record for record in _records(caplog) if "field" in record}
    assert fields["rented_pods.pod_abc.pod_state.cpu_findings"]["status"] == "different"
    assert "init cgroup" in fields["rented_pods.pod_abc.pod_state.cpu_findings"]["note"]


def test_missing_sides_get_their_own_status_and_new_facts_are_marked_new():
    changed = _snapshot()
    changed["containers"] = [c for c in changed["containers"] if c["name"] != "filler_xyz"]
    by_field = {
        comparison.field: comparison
        for comparison in compare_rentals_snapshot(
            changed,
            specs=SPECS,
            rented_data=RENTED,
            executor_uuid="executor-123",
            miner_hotkey="miner-hotkey",
            rented_pod_faults={"abc": []},
        )
    }
    assert by_field["docker.containers.filler_xyz.digest"].status == "missing_new"
    assert by_field["rented_fillers.filler_xyz.present"].status == "missing_new"
    assert by_field["rented_containers.pod_abc.resources.pids_limit"].scope == "new"
    assert by_field["rented_containers.pod_abc.resources.pids_limit"].status == "missing_old"
    assert by_field["rented_containers.pod_abc.mount_volumes"].new == ["volume_abc"]
    assert by_field["rented_containers.pod_abc.gpu_requests"].new == [
        {"count": 1, "capabilities": [["gpu"]]}
    ]
    assert by_field["rented_containers.pod_abc.network.ports"].new[0]["host_port"] == 20022
    assert by_field["rentals.errors.count"].new == 0


def test_a_running_container_outside_the_rentals_set_is_counted_once():
    specs = json.loads(json.dumps(SPECS))
    specs["docker"]["containers"].append(
        {
            "container_id": "9" * 64,
            "name": "container_probe",
            "digest": "",
            "repository": "",
        }
    )
    by_field = {
        comparison.field: comparison
        for comparison in compare_rentals_snapshot(_snapshot(), specs=specs, rented_data=None)
    }
    assert by_field["docker.containers.outside_rentals"].old == ["container_probe"]
    assert by_field["docker.containers.outside_rentals"].scope == "new"
    assert "docker.containers.container_probe.container_id" not in by_field


def test_a_container_no_old_row_carries_is_marked_new_only_when_running():
    changed = _snapshot()
    changed["containers"][0]["name"] = "pod_new"
    by_field = {
        comparison.field: comparison
        for comparison in compare_rentals_snapshot(
            changed,
            specs=SPECS,
            rented_data=None,
        )
    }
    assert by_field["docker.containers.pod_new.container_id"].scope == "new"
    changed["containers"][0]["state"] = "exited"
    by_field = {
        comparison.field: comparison
        for comparison in compare_rentals_snapshot(changed, specs=SPECS, rented_data=None)
    }
    assert "docker.containers.pod_new.container_id" not in by_field


def test_no_stored_pod_verdict_is_not_read_as_a_clean_one():
    by_field = {
        comparison.field: comparison
        for comparison in compare_rentals_snapshot(
            _snapshot(),
            specs=SPECS,
            rented_data=RENTED,
            executor_uuid="executor-123",
            miner_hotkey="miner-hotkey",
            rented_pod_faults=None,
        )
    }
    assert "rented_pods.pod_abc.pod_state.cpu_findings" not in by_field
    assert "rented_pods.pod_abc.pod_state.proc_fuse" not in by_field


@pytest.mark.asyncio
async def test_no_snapshot_logs_a_skip_and_never_fails():
    check, _ = _check(LiumdUnavailable("timeout", "no exit status"))
    result = await check.run(_context())
    assert result.passed is True
    assert result.updates == {}


@pytest.mark.asyncio
async def test_a_refused_intent_is_a_skip_and_never_fails():
    check, _ = _check(
        LiumdRefusal(
            exit_status=5,
            error="nonce_replayed",
            detail="already used",
            echoed=True,
            round_trip_ms=3,
        )
    )
    result = await check.run(_context())
    assert result.passed is True
    assert result.updates == {}


@pytest.mark.asyncio
async def test_an_unsampled_cycle_makes_no_record(caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger=rentals_shadow.__name__)
    monkeypatch.setattr(settings, "LIUMD_RENTALS_SHADOW_EVERY_N_CYCLES", 4)
    check, client = _check(_collected())
    result = await check.run(_context(redis=_Redis(counter=3)))
    assert result.passed is True
    assert _records(caplog) == []
    assert client.calls == []


@pytest.mark.asyncio
async def test_no_scraped_specs_is_a_skip():
    check, client = _check(_collected())
    result = await check.run(_context(specs={}))
    assert result.passed is True
    assert client.calls == []


def test_the_flag_is_the_only_gate(monkeypatch):
    from services.task.pipeline_factory import _rentals_shadow_checks

    monkeypatch.setattr(settings, "LIUMD_RENTALS_SHADOW_ENABLED", False)
    assert _rentals_shadow_checks() == []
    monkeypatch.setattr(settings, "LIUMD_RENTALS_SHADOW_ENABLED", True)
    assert len(_rentals_shadow_checks()) == 1
