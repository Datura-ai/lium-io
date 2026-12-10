"""DAH-8032: the needrestart guard reading, built from the document liumd sends."""

from pydantic import TypeAdapter
from scheduler.commands.needrestart_guard import (
    EnsureNeedrestartGuard,
    NeedrestartGuardReading,
    NeedrestartGuardState,
)
from scheduler.liumd_node_command_client import get_command_input


def build_needrestart_guard_wire(**changed_keys) -> dict:
    # the document of a host whose guard was already in place
    return {
        "state_before": "present",
        "is_repaired": False,
        "state_after": "present",
        "unguarded_services_after": [],
        "unproven_reason_after": None,
        "repair_error": None,
        **changed_keys,
    }


def build_needrestart_guard_reading(**changed_keys) -> NeedrestartGuardReading:
    return TypeAdapter(EnsureNeedrestartGuard.reading_type).validate_python(
        build_needrestart_guard_wire(**changed_keys)
    )


def test_the_wire_document_of_a_written_guard_is_read_with_both_states():
    # Act
    reading = build_needrestart_guard_reading(state_before="missing", is_repaired=True)

    # Assert
    assert reading == NeedrestartGuardReading(
        state_before=NeedrestartGuardState.MISSING,
        is_repaired=True,
        state_after=NeedrestartGuardState.PRESENT,
        unguarded_services_after=(),
        unproven_reason_after=None,
        repair_error=None,
    )


def test_the_wire_document_of_a_partial_guard_keeps_its_unguarded_services_and_reason():
    # Act
    reading = build_needrestart_guard_reading(
        state_before="partial",
        state_after="partial",
        unguarded_services_after=["docker", "containerd"],
        unproven_reason_after="/etc/needrestart/conf.d/zz-local.conf line 1, loaded after the guard, is not a literal setting",
    )

    # Assert
    assert reading.state_after is NeedrestartGuardState.PARTIAL
    assert reading.unguarded_services_after == ("docker", "containerd")
    assert reading.unproven_reason_after.startswith("/etc/needrestart/conf.d/zz-local.conf line 1")


def test_the_command_is_sent_to_the_node_without_input():
    # Act
    command_input = get_command_input(EnsureNeedrestartGuard())

    # Assert
    assert EnsureNeedrestartGuard.name == "ensure_needrestart_guard/1"
    assert command_input == {}
