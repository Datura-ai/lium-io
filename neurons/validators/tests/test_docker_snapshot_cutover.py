"""VALIDATOR_LIUMD_DOCKER: the CPU and pid-mode checks read the cycle's typed docker snapshot.

Each test runs the same facts through the SSH path and the snapshot path and compares the verdict
and the event payload; the flag-off case proves the snapshot is ignored.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from neurons.validators.src.services.task.checks.docker_cpu import DockerCpuCheck
from neurons.validators.src.services.task.checks.pid_host_required import PidHostRequiredCheck
from neurons.validators.src.services.task.messages import (
    DockerCpuMessages,
    PidHostRequiredMessages,
)

from core.config import settings
from tests.helpers import build_state

SELF_ID = "c" * 64


def _stored(rows, daemon=None) -> dict:
    return {
        "snapshot": {
            "daemon": daemon or {},
            "containers": rows,
            "self_container_id": SELF_ID,
        },
        "nonce": "stored-nonce",
        "executor_uuid": "executor-123",
        "collected_at": 1_800_000_000,
        "elapsed_ms": 12,
        "build_sha": "abc1234",
        "round_trip_ms": 900,
    }


def _verdict(result) -> tuple:
    event = result.event
    return (
        result.passed,
        event.reason_code,
        event.event,
        event.severity,
        event.impact,
        event.remediation,
        json.loads(json.dumps(event.what_we_saw, default=str)),
        event.warnings,
    )


def _cpu_ssh(ncpu="10"):
    calls = []

    async def run(cmd, *args, **kwargs):
        calls.append(cmd)
        assert "NCPU" in cmd
        return SimpleNamespace(exit_status=0, stdout=ncpu, stderr="")

    return SimpleNamespace(run=run), calls


# --- DockerCpuCheck -------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ncpu, passed, reason",
    [
        ("12", True, DockerCpuMessages.OK.reason),
        ("10", False, DockerCpuMessages.MISMATCH.reason),
    ],
    ids=["healthy", "limited"],
)
async def test_docker_cpu_snapshot_matches_ssh(context_factory, monkeypatch, ncpu, passed, reason):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_DOCKER", False)
    state = build_state(specs={"cpu": {"count": 12}})
    ssh, calls = _cpu_ssh(ncpu)
    old = await DockerCpuCheck().run(context_factory(state=state, ssh=ssh))

    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_DOCKER", True)
    snapshot_state = build_state(
        specs={"cpu": {"count": 12}},
        docker_snapshot=_stored([], daemon={"ncpu": int(ncpu)}),
    )
    silent = SimpleNamespace(run=lambda *a, **k: (_ for _ in ()).throw(AssertionError("ssh read")))
    seen = await DockerCpuCheck().run(context_factory(state=snapshot_state, ssh=silent))

    assert _verdict(seen) == _verdict(old)
    assert seen.passed is passed and seen.event.reason_code == reason
    assert calls  # the old path really read docker info


@pytest.mark.asyncio
async def test_docker_cpu_flag_off_keeps_the_ssh_read(context_factory, monkeypatch):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_DOCKER", False)
    state = build_state(
        specs={"cpu": {"count": 12}},
        docker_snapshot=_stored([], daemon={"ncpu": 12}),
    )
    ssh, calls = _cpu_ssh("10")
    result = await DockerCpuCheck().run(context_factory(state=state, ssh=ssh))
    assert result.passed is False
    assert result.event.reason_code == DockerCpuMessages.MISMATCH.reason
    assert calls


@pytest.mark.asyncio
async def test_docker_cpu_without_a_stored_ncpu_is_unreadable_not_a_read(
    context_factory, monkeypatch
):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_DOCKER", True)
    state = build_state(specs={"cpu": {"count": 12}}, docker_snapshot=_stored([]))
    silent = SimpleNamespace(run=lambda *a, **k: (_ for _ in ()).throw(AssertionError("ssh read")))
    result = await DockerCpuCheck().run(context_factory(state=state, ssh=silent))
    assert result.passed is True
    assert result.event.reason_code == DockerCpuMessages.OK.reason


# --- PidHostRequiredCheck -------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "spec_pid_mode, snapshot_pid_mode, passed, reason",
    [
        ("host", "host", True, PidHostRequiredMessages.OK.reason),
        ("", "", False, PidHostRequiredMessages.MISSING.reason),
        ("host", "", False, PidHostRequiredMessages.MISSING.reason),
    ],
    ids=["healthy", "private-both", "snapshot-is-authoritative"],
)
async def test_pid_host_snapshot_matches_ssh(
    context_factory, monkeypatch, spec_pid_mode, snapshot_pid_mode, passed, reason
):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_DOCKER", False)
    state = build_state(specs={"executor_pid_mode": spec_pid_mode})
    old = await PidHostRequiredCheck().run(context_factory(state=state, ssh=None))

    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_DOCKER", True)
    snapshot_state = build_state(
        specs={"executor_pid_mode": spec_pid_mode},
        docker_snapshot=_stored(
            [{"id": SELF_ID, "name": "liumd-agent", "pid_mode": snapshot_pid_mode}]
        ),
    )
    seen = await PidHostRequiredCheck().run(context_factory(state=snapshot_state, ssh=None))

    assert seen.passed is passed and seen.event.reason_code == reason
    if spec_pid_mode == snapshot_pid_mode:
        assert _verdict(seen) == _verdict(old)


@pytest.mark.asyncio
async def test_pid_host_flag_off_ignores_the_snapshot(context_factory, monkeypatch):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_DOCKER", False)
    state = build_state(
        specs={"executor_pid_mode": ""},
        docker_snapshot=_stored([{"id": SELF_ID, "name": "liumd-agent", "pid_mode": "host"}]),
    )
    result = await PidHostRequiredCheck().run(context_factory(state=state, ssh=None))
    assert result.passed is False
    assert result.event.reason_code == PidHostRequiredMessages.MISSING.reason


@pytest.mark.asyncio
async def test_pid_host_without_a_snapshot_keeps_the_scraped_mode(context_factory, monkeypatch):
    monkeypatch.setattr(settings, "VALIDATOR_LIUMD_DOCKER", True)
    state = build_state(specs={"executor_pid_mode": "host"}, docker_snapshot=None)
    result = await PidHostRequiredCheck().run(context_factory(state=state, ssh=None))
    assert result.passed is True
    assert result.event.reason_code == PidHostRequiredMessages.OK.reason


def test_the_cutover_flag_is_off_by_default():
    from core.config import Settings

    assert Settings.model_fields["VALIDATOR_LIUMD_DOCKER"].default is False
