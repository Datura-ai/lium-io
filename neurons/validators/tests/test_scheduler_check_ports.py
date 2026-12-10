"""DAH-8032: the ports rule on the port probe, its verification from the validator and the backend's filler ports."""

import pytest
from scheduler.checks.base import CONTAINER_PROBE_START_BLOCKERS, Decision, Family, TargetKind, Verdict
from scheduler.checks.ports import (
    PORT_PROBE_LIFETIME_SECONDS,
    PortsCheck,
    PortsEvidence,
    PortsMemory,
    PortsReason,
    RefusedPortProbeEvidence,
)
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.commands.port_probe import OutsideReading, PortProbeVerification, StartPortProbe, VerifyPortProbe
from scheduler_factories import CHECKED_AT, NODE, build_check_input
from test_scheduler_machine_specs import build_machine_specs_reading, build_raw_machine_specs
from test_scheduler_port_probe import build_port_probe_reading

from core.config import settings
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.const import BATCH_PORT_VERIFICATION_SIZE, MIN_PORT_COUNT, PORT_VERIFY_FIRST_MISS_TTL_SECONDS
from services.executor_connectivity.models import PortPair

GPU_COUNT = 8


def build_ports(port_count: int) -> tuple[PortPair, ...]:
    return tuple(PortPair(9001 + port_index, 40001 + port_index) for port_index in range(port_count))


def decide_on_ports(
    *,
    published_port_count: int = 10,
    answered_port_count: int = 10,
    outside_reading: OutsideReading = OutsideReading.REACHED,
    is_probe_expired: bool = False,
    docker_error: str | None = None,
    filler_ports: list[int] | None = None,
    gpu_splitting_min_count: int | None = None,
    memory: PortsMemory | None = None,
    checked_at: float = CHECKED_AT,
) -> Decision:
    # a probe that published the first ports of its range, of which the first `answered_port_count` answered
    raw_machine_specs = build_raw_machine_specs()
    raw_machine_specs["data_gpu"]["gpu_count"] = GPU_COUNT
    published_ports = build_ports(published_port_count)
    verification = PortProbeVerification(
        answered_ports=published_ports[:answered_port_count],
        is_probe_expired=is_probe_expired,
        outside_reading=outside_reading,
    )
    backend_data = RentedExecutorsResponse(
        executors={},
        filler_ports_by_executor={NODE.executor_id: filler_ports or []},
        gpu_splitting_config={} if gpu_splitting_min_count is None else {NODE.executor_id: gpu_splitting_min_count},
    )
    readings = {
        ReadMachineSpecs: build_machine_specs_reading(raw_machine_specs),
        StartPortProbe: build_port_probe_reading(published_ports, docker_error=docker_error),
        VerifyPortProbe: verification,
    }
    check_input = build_check_input(readings, backend_data=backend_data, memory=memory, checked_at=checked_at)
    return PortsCheck().decide_verdict(check_input)


def test_the_ports_check_probes_an_idle_node_like_the_other_container_probes():
    # Assert
    assert PortsCheck.family is Family.PORTS
    assert PortsCheck.target_kind is TargetKind.IDLE_NODE
    assert PortsCheck.start_blockers == CONTAINER_PROBE_START_BLOCKERS


def test_the_port_probe_is_asked_last_with_the_waves_port_cap_and_verified_at_the_nodes_address():
    # Arrange
    start_port_probe = StartPortProbe(
        max_port_count=BATCH_PORT_VERIFICATION_SIZE, lifetime_seconds=PORT_PROBE_LIFETIME_SECONDS
    )

    # Act
    commands = PortsCheck().get_needed_commands(NODE)

    # Assert
    assert commands == [
        ReadMachineSpecs(),
        start_port_probe,
        VerifyPortProbe(public_address=NODE.public_address, start_port_probe=start_port_probe),
    ]


def test_a_node_whose_published_ports_all_answer_passes_and_publishes_them():
    # Act
    decision = decide_on_ports(published_port_count=4, answered_port_count=4)

    # Assert
    assert decision == Decision(
        Verdict.OK,
        next_memory=PortsMemory(),
        evidence=PortsEvidence(
            declared_port_count=4,
            published_port_count=4,
            answered_port_count=4,
            filler_port_count=0,
            required_port_count=MIN_PORT_COUNT,
            outside_reading=OutsideReading.REACHED,
            is_outside_miss_repeated=False,
        ),
        spec_values={
            "verified_ports": [40001, 40002, 40003, 40004],
            "available_port_count": 4,
            "port_range": "40001-40004",
            "port_mappings": None,
            "port_verify_first_miss": False,
        },
    )


def test_a_node_with_fewer_answering_ports_than_the_floor_fails_and_still_publishes_what_answered():
    # Act
    decision = decide_on_ports(published_port_count=10, answered_port_count=MIN_PORT_COUNT - 1)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason is PortsReason.INSUFFICIENT_PORTS
    assert decision.spec_values["verified_ports"] == [40001, 40002]
    assert decision.spec_values["available_port_count"] == MIN_PORT_COUNT - 1


def test_a_node_with_no_free_declared_port_fails_with_an_empty_port_list():
    # Act
    decision = decide_on_ports(published_port_count=0, answered_port_count=0, outside_reading=OutsideReading.NOT_READ)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason is PortsReason.INSUFFICIENT_PORTS
    assert decision.spec_values["verified_ports"] == []


def test_the_ports_of_the_nodes_fillers_count_after_the_answered_ones_and_only_once():
    # Act
    decision = decide_on_ports(published_port_count=2, answered_port_count=2, filler_ports=[40090, 40002, 40080])

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.spec_values["verified_ports"] == [40001, 40002, 40080, 40090]
    assert decision.spec_values["available_port_count"] == 4
    assert decision.evidence.filler_port_count == 2


def test_a_split_node_needs_the_floor_for_each_of_its_splits():
    # Arrange
    split_count = GPU_COUNT // 2
    required_port_count = split_count * MIN_PORT_COUNT

    # Act
    short_decision = decide_on_ports(
        published_port_count=20, answered_port_count=required_port_count - 1, gpu_splitting_min_count=2
    )
    full_decision = decide_on_ports(
        published_port_count=20, answered_port_count=required_port_count, gpu_splitting_min_count=2
    )

    # Assert
    assert short_decision.verdict is Verdict.FAILED
    assert short_decision.reason is PortsReason.INSUFFICIENT_PORTS_FOR_SPLITS
    assert short_decision.evidence.required_port_count == required_port_count
    assert short_decision.spec_values["available_port_count"] == required_port_count - 1
    assert full_decision.verdict is Verdict.OK


def test_a_split_node_below_the_plain_floor_fails_on_the_plain_floor():
    # Act
    decision = decide_on_ports(answered_port_count=MIN_PORT_COUNT - 1, gpu_splitting_min_count=2)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason is PortsReason.INSUFFICIENT_PORTS


def test_a_run_docker_refused_is_unknown_publishes_nothing_and_keeps_the_memory():
    # Arrange
    memory = PortsMemory(port_miss_at=CHECKED_AT - 60, outside_miss_at=CHECKED_AT - 60)

    # Act
    decision = decide_on_ports(
        published_port_count=0, answered_port_count=0, docker_error="docker run exited 125: boom", memory=memory
    )

    # Assert
    assert decision == Decision(
        Verdict.UNKNOWN,
        reason=PortsReason.DOCKER_REFUSED_PROBE,
        next_memory=memory,
        evidence=RefusedPortProbeEvidence("docker run exited 125: boom"),
    )


def test_an_expired_probe_is_unknown_publishes_nothing_and_keeps_the_memory():
    # Arrange
    memory = PortsMemory(port_miss_at=CHECKED_AT - 60)

    # Act
    decision = decide_on_ports(answered_port_count=0, is_probe_expired=True, memory=memory)

    # Assert
    assert decision == Decision(Verdict.UNKNOWN, reason=PortsReason.PROBE_EXPIRED, next_memory=memory)


def test_the_first_probe_with_an_unanswered_port_is_marked_as_the_first_miss():
    # Act
    decision = decide_on_ports(published_port_count=10, answered_port_count=9)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.spec_values["port_verify_first_miss"] is True
    assert decision.next_memory.port_miss_at == CHECKED_AT


def test_a_miss_repeated_inside_the_window_is_not_a_first_miss_and_restarts_the_window():
    # Arrange
    memory = PortsMemory(port_miss_at=CHECKED_AT - PORT_VERIFY_FIRST_MISS_TTL_SECONDS)

    # Act
    decision = decide_on_ports(published_port_count=10, answered_port_count=9, memory=memory)

    # Assert
    assert decision.spec_values["port_verify_first_miss"] is False
    assert decision.next_memory.port_miss_at == CHECKED_AT


def test_a_miss_after_the_window_ran_out_is_a_first_miss_again():
    # Arrange
    memory = PortsMemory(port_miss_at=CHECKED_AT - PORT_VERIFY_FIRST_MISS_TTL_SECONDS - 1)

    # Act
    decision = decide_on_ports(published_port_count=10, answered_port_count=9, memory=memory)

    # Assert
    assert decision.spec_values["port_verify_first_miss"] is True


def test_a_full_pass_does_not_clear_the_recorded_miss():
    # Arrange
    memory = PortsMemory(port_miss_at=CHECKED_AT - 60)

    # Act
    decision = decide_on_ports(memory=memory)

    # Assert
    assert decision.spec_values["port_verify_first_miss"] is False
    assert decision.next_memory.port_miss_at == CHECKED_AT - 60


def test_one_outside_reading_that_reached_none_is_no_verdict_and_is_remembered(monkeypatch: pytest.MonkeyPatch):
    # Arrange
    monkeypatch.setattr(settings, "EXTERNAL_PORT_PROBE_ENFORCE", True)

    # Act
    decision = decide_on_ports(outside_reading=OutsideReading.REACHED_NONE)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.spec_values["available_port_count"] == 10
    assert decision.next_memory.outside_miss_at == CHECKED_AT
    assert decision.evidence.is_outside_miss_repeated is False


def test_the_second_outside_reading_in_a_row_that_reached_none_counts_no_port_when_enforced(
    monkeypatch: pytest.MonkeyPatch,
):
    # Arrange
    monkeypatch.setattr(settings, "EXTERNAL_PORT_PROBE_ENFORCE", True)
    memory = PortsMemory(outside_miss_at=CHECKED_AT - 900)

    # Act
    decision = decide_on_ports(outside_reading=OutsideReading.REACHED_NONE, filler_ports=[40080], memory=memory)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason is PortsReason.INSUFFICIENT_PORTS
    assert decision.spec_values["verified_ports"] == []
    assert decision.spec_values["available_port_count"] == 0
    assert decision.evidence.is_outside_miss_repeated is True
    assert decision.next_memory.outside_miss_at == CHECKED_AT


def test_the_second_outside_reading_in_a_row_that_reached_none_is_only_recorded_when_not_enforced(
    monkeypatch: pytest.MonkeyPatch,
):
    # Arrange
    monkeypatch.setattr(settings, "EXTERNAL_PORT_PROBE_ENFORCE", False)
    memory = PortsMemory(outside_miss_at=CHECKED_AT - 900)

    # Act
    decision = decide_on_ports(outside_reading=OutsideReading.REACHED_NONE, memory=memory)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.spec_values["available_port_count"] == 10
    assert decision.evidence.is_outside_miss_repeated is True


def test_an_outside_miss_older_than_the_window_is_a_first_one_again(monkeypatch: pytest.MonkeyPatch):
    # Arrange
    monkeypatch.setattr(settings, "EXTERNAL_PORT_PROBE_ENFORCE", True)
    memory = PortsMemory(outside_miss_at=CHECKED_AT - PORT_VERIFY_FIRST_MISS_TTL_SECONDS - 1)

    # Act
    decision = decide_on_ports(outside_reading=OutsideReading.REACHED_NONE, memory=memory)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.is_outside_miss_repeated is False


def test_an_outside_reading_that_reached_a_port_clears_the_recorded_outside_miss():
    # Arrange
    memory = PortsMemory(outside_miss_at=CHECKED_AT - 900)

    # Act
    decision = decide_on_ports(outside_reading=OutsideReading.REACHED, memory=memory)

    # Assert
    assert decision.next_memory.outside_miss_at is None


def test_an_outside_prober_that_gave_no_reading_keeps_the_recorded_outside_miss():
    # Arrange
    memory = PortsMemory(outside_miss_at=CHECKED_AT - 900)

    # Act
    decision = decide_on_ports(outside_reading=OutsideReading.NOT_READ, memory=memory)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.next_memory.outside_miss_at == CHECKED_AT - 900
