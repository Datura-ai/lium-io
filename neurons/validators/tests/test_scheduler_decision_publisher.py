from dataclasses import dataclass
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from protocol.vc_protocol.compute_requests import CheckDecisionResponse
from scheduler.checks.base import Check, Decision, Family, TargetKind, Verdict
from scheduler.due_checks import DueCheck
from scheduler.decision_publisher import BackendDecisionPublisher
from scheduler.targets import Node, RentedPod
from scheduler_factories import (
    CONTAINER_WIRE,
    GPU_WIRE,
    NEW_DAEMON_TELEMETRY_READING,
    TELEMETRY_READING,
    build_new_daemon_telemetry_wire,
    build_telemetry_wire,
)

DECIDED_AT = datetime(2026, 12, 9, 10, 0, tzinfo=UTC)
EXECUTOR_ID = "7b0b8a3e-3f5c-4c1e-9d0a-2f6f1b9c8e11"
POD_ID = "c3f1d2a4-5b6e-4f70-8a91-b2c3d4e5f607"


class RentedPodStubCheck(Check):
    name = "rented_pod_stub"
    family = Family.POD_WATCH
    target_kind = TargetKind.RENTED_POD


class IdleNodeStubCheck(Check):
    name = "idle_node_stub"
    family = Family.READS
    target_kind = TargetKind.IDLE_NODE


@dataclass(frozen=True)
class DiskEvidence:
    free_gb: float
    measured_at: datetime


def _backend_client(response: CheckDecisionResponse | None) -> AsyncMock:
    backend_client = AsyncMock()
    backend_client.report_check_decision = AsyncMock(return_value=response)
    return backend_client


@pytest.mark.asyncio
async def test_rented_pod_decision_is_sent_with_the_pod_as_target():
    backend_client = _backend_client(CheckDecisionResponse(recorded=True))
    pod = RentedPod(
        pod_id=POD_ID,
        executor_id=EXECUTOR_ID,
        node_ip_address="198.51.100.7",
        ssh_port=40022,
        container_name="pod-container",
    )
    due_check = DueCheck(check=RentedPodStubCheck(), target=pod, commands=[], memory=None)
    decision = Decision(verdict=Verdict.FAILED, reason="no_banner")

    await BackendDecisionPublisher(backend_client).publish_decision(due_check, decision, DECIDED_AT.timestamp())

    backend_client.report_check_decision.assert_awaited_once_with(
        EXECUTOR_ID,
        target_id=POD_ID,
        target_kind=TargetKind.RENTED_POD,
        check_name="rented_pod_stub",
        family=Family.POD_WATCH,
        verdict=Verdict.FAILED,
        reason="no_banner",
        evidence=None,
        decided_at="2026-12-09T10:00:00+00:00",
    )


@pytest.mark.asyncio
async def test_idle_node_decision_sends_dataclass_evidence_as_json():
    backend_client = _backend_client(CheckDecisionResponse(recorded=True))
    node = Node(
        executor_id=EXECUTOR_ID,
        miner_hotkey="5HotkeyStub",
        public_address="203.0.113.7",
        is_rented=False,
        rented_pods=(),
    )
    due_check = DueCheck(check=IdleNodeStubCheck(), target=node, commands=[], memory=None)
    evidence = DiskEvidence(free_gb=12.5, measured_at=DECIDED_AT)
    decision = Decision(verdict=Verdict.OK, evidence=evidence)

    await BackendDecisionPublisher(backend_client).publish_decision(due_check, decision, DECIDED_AT.timestamp())

    backend_client.report_check_decision.assert_awaited_once_with(
        EXECUTOR_ID,
        target_id=EXECUTOR_ID,
        target_kind=TargetKind.IDLE_NODE,
        check_name="idle_node_stub",
        family=Family.READS,
        verdict=Verdict.OK,
        reason=None,
        evidence={"free_gb": 12.5, "measured_at": "2026-12-09T10:00:00Z"},
        decided_at="2026-12-09T10:00:00+00:00",
    )


@pytest.mark.asyncio
async def test_a_decision_the_backend_answered_as_not_recorded_is_reported_as_not_recorded():
    backend_client = _backend_client(CheckDecisionResponse(recorded=False))
    node = Node(
        executor_id=EXECUTOR_ID,
        miner_hotkey="5HotkeyStub",
        public_address="203.0.113.7",
        is_rented=False,
        rented_pods=(),
    )
    due_check = DueCheck(check=IdleNodeStubCheck(), target=node, commands=[], memory=None)

    is_recorded = await BackendDecisionPublisher(backend_client).publish_decision(
        due_check, Decision(verdict=Verdict.OK), DECIDED_AT.timestamp()
    )

    assert is_recorded is False


@pytest.mark.asyncio
async def test_failed_send_is_logged_and_reported_as_not_recorded(caplog):
    backend_client = _backend_client(None)
    node = Node(
        executor_id=EXECUTOR_ID,
        miner_hotkey="5HotkeyStub",
        public_address="203.0.113.7",
        is_rented=False,
        rented_pods=(),
    )
    due_check = DueCheck(check=IdleNodeStubCheck(), target=node, commands=[], memory=None)

    is_recorded = await BackendDecisionPublisher(backend_client).publish_decision(
        due_check, Decision(verdict=Verdict.UNKNOWN), DECIDED_AT.timestamp()
    )

    assert is_recorded is False
    assert EXECUTOR_ID in caplog.text and "idle_node_stub" in caplog.text


RENTED_NODE = Node(
    executor_id=EXECUTOR_ID,
    miner_hotkey="5HotkeyStub",
    public_address="203.0.113.7",
    is_rented=True,
    rented_pods=(),
)


@pytest.mark.asyncio
async def test_telemetry_is_sent_under_the_names_it_had_as_a_check_with_the_reading_as_json_evidence():
    backend_client = _backend_client(CheckDecisionResponse(recorded=True))

    await BackendDecisionPublisher(backend_client).publish_telemetry(
        RENTED_NODE, TELEMETRY_READING, DECIDED_AT.timestamp()
    )

    backend_client.report_check_decision.assert_awaited_once_with(
        EXECUTOR_ID,
        target_id=EXECUTOR_ID,
        target_kind="node",
        check_name="node_telemetry",
        family="telemetry",
        verdict="ok",
        reason=None,
        evidence={
            **build_telemetry_wire([GPU_WIRE]),
            "memory_dirty_bytes": None,
            "memory_writeback_bytes": None,
            "root_filesystem": None,
            "docker_data_root_filesystem": None,
            "docker_error": None,
        },
        decided_at="2026-12-09T10:00:00+00:00",
    )


@pytest.mark.asyncio
async def test_telemetry_of_a_new_daemon_is_sent_with_the_disk_figures_and_without_the_container_list():
    # Arrange
    backend_client = _backend_client(CheckDecisionResponse(recorded=True))
    expected_evidence = build_new_daemon_telemetry_wire([CONTAINER_WIRE])
    del expected_evidence["containers"]

    # Act
    await BackendDecisionPublisher(backend_client).publish_telemetry(
        RENTED_NODE, NEW_DAEMON_TELEMETRY_READING, DECIDED_AT.timestamp()
    )

    # Assert
    assert backend_client.report_check_decision.await_args.kwargs["evidence"] == expected_evidence


@pytest.mark.asyncio
async def test_a_raising_telemetry_send_is_logged_and_not_raised(caplog):
    backend_client = AsyncMock()
    backend_client.report_check_decision = AsyncMock(side_effect=RuntimeError("backend down"))

    await BackendDecisionPublisher(backend_client).publish_telemetry(
        RENTED_NODE, TELEMETRY_READING, DECIDED_AT.timestamp()
    )

    assert "telemetry not sent" in caplog.text and EXECUTOR_ID in caplog.text


@pytest.mark.asyncio
async def test_telemetry_the_backend_did_not_record_is_logged(caplog):
    backend_client = _backend_client(None)

    await BackendDecisionPublisher(backend_client).publish_telemetry(
        RENTED_NODE, TELEMETRY_READING, DECIDED_AT.timestamp()
    )

    assert "telemetry not recorded" in caplog.text and EXECUTOR_ID in caplog.text
