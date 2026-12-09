"""The docker collection-parity shadow: field statuses, log-only, sampled, off by default."""

from __future__ import annotations

import json
import logging

import pytest
import services.task.checks.liumd_docker_shadow as docker_shadow
from protocol.vc_protocol.compute_requests import (
    RentedExecutor,
    RentedExecutorsResponse,
    RentedPod,
)
from services.task.checks.liumd_docker_shadow import (
    LiumdDockerShadowCheck,
    compare_docker_snapshot,
)
from services.task.messages import LiumdDockerMessages as Msg

from core.config import settings
from tests.helpers import build_context_config, build_services, build_state, make_context

POD_ID = "a" * 64
FILLER_ID = "b" * 64
SELF_ID = "c" * 64

SNAPSHOT = {
    "daemon": {
        "version": "27.3.1",
        "api_version": "1.47",
        "min_api_version": "1.24",
        "root_dir": "/var/lib/docker",
        "storage_driver": "overlay2",
        "runtimes": ["nvidia", "runc", "sysbox-runc"],
        "runtime_paths": {"sysbox-runc": "/usr/bin/sysbox-runc"},
        "default_runtime": "runc",
        "cgroup_driver": "systemd",
        "cgroup_version": "2",
        "cdi_enabled": True,
        "cdi_spec_dirs": ["/etc/cdi"],
        "nvidia_runtime": True,
        "sysbox_runtime": True,
        "ncpu": 32,
        "mem_total": 274877906944,
        "containers_total": 4,
        "containers_running": 3,
        "containers_paused": 0,
        "containers_stopped": 1,
        "images_total": 3,
    },
    "containers": [
        {
            "id": POD_ID,
            "name": "pod_abc",
            "state": "running",
            "pid_mode": "",
            "image_digest": "sha256:" + "1" * 64,
            "image_repository": "daturaai/pod",
            "lium": {"pod_id": "abc", "container_type": "pod", "cpu_count": "8"},
            "processes": [{"pid": 4242, "cmdline": None}],
        },
        {
            "id": FILLER_ID,
            "name": "filler_xyz",
            "state": "running",
            "pid_mode": "host",
            "image_digest": "sha256:" + "2" * 64,
            "image_repository": "daturaai/filler",
            "lium": {"pod_id": "run-1", "container_type": "filler"},
            "processes": [{"pid": 880, "cmdline": "python train.py"}],
        },
        {
            "id": SELF_ID,
            "name": "liumd-agent",
            "state": "running",
            "pid_mode": "host",
            "image_digest": "sha256:" + "3" * 64,
            "image_repository": "daturaai/executor",
            "lium": {"container_type": "other"},
            "processes": [{"pid": 555, "cmdline": None}],
        },
        {
            "id": "d" * 64,
            "name": "stopped-one",
            "state": "exited",
            "pid_mode": "host",
            "image_digest": "sha256:" + "1" * 64,
            "image_repository": "daturaai/pod",
            "lium": {"container_type": "other"},
            "processes": [],
        },
    ],
    "images": [{"id": "sha256:" + "1" * 64}],
    "networks": [{"name": "lium-rentals"}, {"name": "bridge"}],
    "self_container_id": SELF_ID,
    "errors": [],
}

SPECS = {
    "docker": {
        "version": "27.3.1",
        "container_id": SELF_ID,
        "containers": [
            {
                "container_id": POD_ID,
                "name": "pod_abc",
                "digest": "sha256:" + "1" * 64,
                "repository": "daturaai/pod",
            },
            {
                "container_id": FILLER_ID,
                "name": "filler_xyz",
                "digest": "sha256:" + "2" * 64,
                "repository": "daturaai/filler",
            },
            {
                "container_id": SELF_ID,
                "name": "liumd-agent",
                "digest": "sha256:" + "3" * 64,
                "repository": "daturaai/executor",
            },
        ],
    },
    "executor_pid_mode": "host",
    "sysbox_runtime": True,
    "sysbox_version": "0.6.6",
    "gpu_processes": [{"pid": 4242, "container_name": "pod_abc", "cmdline": ""}],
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


def _collected(snapshot=None) -> dict:
    return {
        "snapshot": json.loads(json.dumps(snapshot or SNAPSHOT)),
        "nonce": "0123456789abcdef0123456789abcdef",
        "executor_uuid": "executor-123",
        "collected_at": 1_800_000_000,
        "elapsed_ms": 12,
        "build_sha": "abc1234",
        "round_trip_ms": 900,
    }


def _context(
    *, redis=None, specs=SPECS, gpu_processes=None, rented_data=RENTED, docker_snapshot="default"
):
    return make_context(
        services=build_services(redis=redis or _Redis()),
        config=build_context_config(validator_keypair=object()),
        state=build_state(
            specs=specs,
            gpu_processes=gpu_processes
            if gpu_processes is not None
            else SPECS["gpu_processes"],
            rented_data=rented_data,
            docker_snapshot=_collected() if docker_snapshot == "default" else docker_snapshot,
        ),
        ssh=object(),
    )


@pytest.fixture(autouse=True)
def _flags(monkeypatch):
    monkeypatch.setattr(settings, "LIUMD_DOCKER_SHADOW_ENABLED", True)
    monkeypatch.setattr(settings, "LIUMD_DOCKER_SHADOW_EVERY_N_CYCLES", 1)
    monkeypatch.setattr(settings, "LIUMD_DOCKER_SHADOW_TIMEOUT_SECONDS", 90)


def _records(caplog) -> list[dict]:
    return [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == docker_shadow.__name__ and record.getMessage().startswith("{")
    ]


@pytest.mark.asyncio
async def test_every_parity_field_matches_and_one_line_per_field_is_logged(caplog):
    caplog.set_level(logging.INFO, logger=docker_shadow.__name__)
    result = await LiumdDockerShadowCheck().run(_context())
    assert result.passed is True
    assert result.updates == {}
    records = _records(caplog)
    fields = {record["field"]: record for record in records if "field" in record}
    assert fields["docker.version"]["status"] == "match"
    assert fields["docker.container_id"]["status"] == "match"
    assert fields["docker.containers.pod_abc.container_id"]["status"] == "match"
    assert fields["docker.containers.pod_abc.digest"]["status"] == "match"
    assert fields["docker.containers.filler_xyz.repository"]["status"] == "match"
    assert fields["executor_pid_mode"]["status"] == "match"
    assert fields["specs.sysbox_runtime"]["status"] == "match"
    assert fields["rented_pods.pod_abc.present"]["status"] == "match"
    assert fields["rented_pods.pod_abc.container_id"]["status"] == "match"
    assert fields["rented_pods.pod_abc.pod_label"]["status"] == "match"
    assert fields["rented_fillers.filler_xyz.present"]["status"] == "match"
    assert fields["gpu_processes.4242.container_name"]["status"] == "match"
    assert fields["gpu_processes.4242.container_name"]["scope"] == "live"
    assert fields["specs.sysbox_version"]["status"] == "missing_new"
    assert fields["specs.sysbox_version"]["scope"] == "uncollected"
    assert "not its version" in fields["specs.sysbox_version"]["note"]
    summary = [record for record in records if "summary" in record][0]
    assert summary["summary"]["parity"]["different"] == 0
    assert summary["summary"]["parity"]["missing_new"] == 0


@pytest.mark.asyncio
async def test_a_different_digest_is_logged_and_never_fails_the_node(caplog):
    caplog.set_level(logging.INFO, logger=docker_shadow.__name__)
    changed = json.loads(json.dumps(SNAPSHOT))
    changed["containers"][0]["image_digest"] = "sha256:" + "9" * 64
    result = await LiumdDockerShadowCheck().run(_context(docker_snapshot=_collected(changed)))
    assert result.passed is True
    fields = {record["field"]: record for record in _records(caplog) if "field" in record}
    assert fields["docker.containers.pod_abc.digest"]["status"] == "different"
    assert fields["docker.containers.pod_abc.digest"]["old"] == "sha256:" + "1" * 64
    assert fields["docker.containers.pod_abc.digest"]["new"] == "sha256:" + "9" * 64


def test_missing_sides_get_their_own_status_and_new_facts_are_marked_new():
    changed = json.loads(json.dumps(SNAPSHOT))
    changed["containers"] = [c for c in changed["containers"] if c["name"] != "filler_xyz"]
    comparisons = compare_docker_snapshot(
        changed,
        specs=SPECS,
        gpu_processes=[
            {"pid": 999_999, "container_name": "gone", "cmdline": ""},
        ],
        rented_data=RENTED,
        executor_uuid="executor-123",
        miner_hotkey="miner-hotkey",
    )
    by_field = {comparison.field: comparison for comparison in comparisons}
    assert by_field["docker.containers.filler_xyz.digest"].status == "missing_new"
    assert by_field["rented_fillers.filler_xyz.present"].status == "missing_new"
    assert by_field["gpu_processes.999999.container_name"].status == "missing_new"
    assert by_field["gpu_processes.999999.container_name"].scope == "live"
    assert by_field["daemon.storage_driver"].scope == "new"
    assert by_field["daemon.storage_driver"].status == "missing_old"
    assert by_field["daemon.cdi_enabled"].scope == "new"
    assert by_field["docker.images.count"].new == 1
    assert by_field["rented_pods.pod_abc.container_type"].scope == "new"


def test_an_empty_pid_mode_is_a_value_not_a_missing_fact():
    # Regression: machine_scrape writes HostConfig.PidMode as "" for a private namespace; reading
    # "" as missing would hide the very difference PidHostRequiredCheck judges.
    specs = {**SPECS, "executor_pid_mode": ""}
    snapshot = json.loads(json.dumps(SNAPSHOT))
    for container in snapshot["containers"]:
        if container["name"] == "liumd-agent":
            container["pid_mode"] = ""
    by_field = {
        comparison.field: comparison
        for comparison in compare_docker_snapshot(
            snapshot,
            specs=specs,
            gpu_processes=[],
            rented_data=RENTED,
            executor_uuid="executor-123",
            miner_hotkey="miner-hotkey",
        )
    }
    assert by_field["executor_pid_mode"].status == "match"
    assert by_field["executor_pid_mode"].old == ""
    assert by_field["executor_pid_mode"].new == ""


@pytest.mark.asyncio
async def test_no_snapshot_logs_a_skip_and_never_fails():
    result = await LiumdDockerShadowCheck().run(_context(docker_snapshot=None))
    assert result.passed is True
    assert result.event.reason_code == Msg.SKIPPED.reason
    assert result.updates == {}


@pytest.mark.asyncio
async def test_the_stored_copy_is_what_is_compared(caplog):
    # MachineSpecScrapeCheck collected it; the shadow reads the envelope's nonce and timings, never
    # a second collection.
    caplog.set_level(logging.INFO, logger=docker_shadow.__name__)
    result = await LiumdDockerShadowCheck().run(_context())
    assert result.passed is True
    summary = [record for record in _records(caplog) if "summary" in record][0]
    assert summary["nonce"] == "0123456789abcdef0123456789abcdef"
    assert summary["build_sha"] == "abc1234"
    assert summary["round_trip_ms"] == 900
    assert result.event.what_we_saw["round_trip_ms"] == 900


@pytest.mark.asyncio
async def test_a_snapshot_without_its_snapshot_object_is_a_skip():
    result = await LiumdDockerShadowCheck().run(
        _context(docker_snapshot={"nonce": "x", "round_trip_ms": 1})
    )
    assert result.passed is True
    assert result.event.reason_code == Msg.SKIPPED.reason


@pytest.mark.asyncio
async def test_an_unsampled_cycle_makes_no_record(caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger=docker_shadow.__name__)
    monkeypatch.setattr(settings, "LIUMD_DOCKER_SHADOW_EVERY_N_CYCLES", 4)
    result = await LiumdDockerShadowCheck().run(_context(redis=_Redis(counter=3)))
    assert result.passed is True
    assert _records(caplog) == []


@pytest.mark.asyncio
async def test_no_scraped_specs_is_a_skip():
    result = await LiumdDockerShadowCheck().run(_context(specs={}))
    assert result.passed is True
    assert result.event.reason_code == Msg.SKIPPED.reason


def test_the_flag_is_the_only_gate(monkeypatch):
    from services.task.pipeline_factory import _docker_shadow_checks

    monkeypatch.setattr(settings, "LIUMD_DOCKER_SHADOW_ENABLED", False)
    assert _docker_shadow_checks() == []
    monkeypatch.setattr(settings, "LIUMD_DOCKER_SHADOW_ENABLED", True)
    assert len(_docker_shadow_checks()) == 1
