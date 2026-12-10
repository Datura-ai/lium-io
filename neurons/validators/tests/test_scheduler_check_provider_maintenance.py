"""DAH-8032: the provider_maintenance rule on the backend's maintenance list."""

import dataclasses
from datetime import UTC, datetime

from scheduler.checks.base import Decision, TargetKind, Verdict
from scheduler.checks.provider_maintenance import (
    ProviderMaintenanceCheck,
    ProviderMaintenanceEvidence,
    ProviderMaintenanceFailure,
)
from scheduler.due_checks import build_due_check, get_decision
from scheduler_factories import CHECKED_AT, EMPTY_NODE_BACKEND_DATA, NODE, build_check_input

from protocol.vc_protocol.compute_requests import MaintenanceWindow

WINDOW = MaintenanceWindow(
    starting_at=datetime(2026, 12, 10, 8, 0, tzinfo=UTC), expiring_at=datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
)


def decide_on_window(running_maintenance_window: MaintenanceWindow | None) -> Decision:
    node_backend_data = dataclasses.replace(
        EMPTY_NODE_BACKEND_DATA, running_maintenance_window=running_maintenance_window
    )
    return ProviderMaintenanceCheck().decide_verdict(build_check_input({}, backend_data=node_backend_data))


def test_the_check_runs_on_idle_nodes_without_a_command():
    # Arrange
    check = ProviderMaintenanceCheck()

    # Act
    commands = check.get_needed_commands(NODE)

    # Assert
    assert commands == []
    assert check.target_kind is TargetKind.IDLE_NODE


def test_a_node_without_a_running_maintenance_window_is_ok():
    # Act
    decision = decide_on_window(None)

    # Assert
    assert decision == Decision(Verdict.OK)


def test_a_node_inside_its_maintenance_window_fails_with_the_window():
    # Act
    decision = decide_on_window(WINDOW)

    # Assert
    assert decision == Decision(
        Verdict.FAILED,
        reason=ProviderMaintenanceFailure.IN_WINDOW,
        evidence=ProviderMaintenanceEvidence(starting_at=WINDOW.starting_at, expiring_at=WINDOW.expiring_at),
    )


def test_the_check_decides_without_any_reading():
    # Arrange
    due_check = build_due_check(ProviderMaintenanceCheck(), NODE, NODE, {})

    # Act
    decision = get_decision(due_check, {}, EMPTY_NODE_BACKEND_DATA, CHECKED_AT)

    # Assert
    assert decision == Decision(Verdict.OK)
