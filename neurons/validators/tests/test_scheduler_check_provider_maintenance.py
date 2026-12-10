"""DAH-8032: the provider_maintenance rule on the backend's maintenance list."""

from datetime import UTC, datetime

from scheduler.checks.base import Decision, TargetKind, Verdict
from scheduler.checks.provider_maintenance import (
    ProviderMaintenanceCheck,
    ProviderMaintenanceEvidence,
    ProviderMaintenanceFailure,
)
from scheduler.due_checks import build_due_check, get_decision
from scheduler_factories import CHECKED_AT, NODE, build_check_input

from protocol.vc_protocol.compute_requests import MaintenanceWindow, RentedExecutorsResponse

WINDOW = MaintenanceWindow(
    starting_at=datetime(2026, 12, 10, 8, 0, tzinfo=UTC), expiring_at=datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
)


def decide_on_backend_data(backend_data: RentedExecutorsResponse) -> Decision:
    return ProviderMaintenanceCheck().decide_verdict(build_check_input({}, backend_data=backend_data))


def test_the_check_runs_on_idle_nodes_without_a_command():
    # Arrange
    check = ProviderMaintenanceCheck()

    # Act
    commands = check.get_needed_commands(NODE)

    # Assert
    assert commands == []
    assert check.target_kind is TargetKind.IDLE_NODE


def test_a_node_the_backend_does_not_list_in_maintenance_is_ok():
    # Arrange
    backend_data = RentedExecutorsResponse(
        executors={},
        maintenance_executor_ids=["executor-2"],
        maintenance_windows_by_executor={"executor-2": WINDOW},
    )

    # Act
    decision = decide_on_backend_data(backend_data)

    # Assert
    assert decision == Decision(Verdict.OK)


def test_a_node_inside_its_maintenance_window_fails_with_the_window():
    # Arrange
    backend_data = RentedExecutorsResponse(
        executors={},
        maintenance_executor_ids=[NODE.executor_id],
        maintenance_windows_by_executor={NODE.executor_id: WINDOW},
    )

    # Act
    decision = decide_on_backend_data(backend_data)

    # Assert
    assert decision == Decision(
        Verdict.FAILED,
        reason=ProviderMaintenanceFailure.IN_WINDOW,
        evidence=ProviderMaintenanceEvidence(starting_at=WINDOW.starting_at, expiring_at=WINDOW.expiring_at),
    )


def test_the_backend_ids_are_matched_in_any_letter_case():
    # Arrange
    backend_data = RentedExecutorsResponse(
        executors={},
        maintenance_executor_ids=[NODE.executor_id.upper()],
        maintenance_windows_by_executor={NODE.executor_id.upper(): WINDOW},
    )

    # Act
    decision = decide_on_backend_data(backend_data)

    # Assert
    assert decision.verdict is Verdict.FAILED


def test_a_window_whose_node_is_not_listed_as_in_maintenance_is_ok():
    # Arrange
    backend_data = RentedExecutorsResponse(executors={}, maintenance_windows_by_executor={NODE.executor_id: WINDOW})

    # Act
    decision = decide_on_backend_data(backend_data)

    # Assert
    assert decision.verdict is Verdict.OK


def test_the_check_decides_without_any_reading():
    # Arrange
    due_check = build_due_check(ProviderMaintenanceCheck(), NODE, NODE, {})

    # Act
    decision = get_decision(due_check, {}, RentedExecutorsResponse(executors={}), CHECKED_AT)

    # Assert
    assert decision == Decision(Verdict.OK)
