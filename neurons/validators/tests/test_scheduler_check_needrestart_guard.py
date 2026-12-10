"""DAH-8032: the needrestart_guard rule on the reading of the node's own repair."""

from unittest.mock import MagicMock

from core.config import settings
from scheduler.checks.base import Decision, Family, TargetKind, Verdict
from scheduler.checks.needrestart_guard import NeedrestartGuardCheck, NeedrestartGuardReason
from scheduler.commands.needrestart_guard import EnsureNeedrestartGuard
from scheduler.construct import construct_scheduler
from scheduler_factories import NODE, build_check_input
from test_scheduler_needrestart_guard import build_needrestart_guard_reading


def decide_on_needrestart_guard(**changed_keys) -> Decision:
    readings = {EnsureNeedrestartGuard: build_needrestart_guard_reading(**changed_keys)}
    return NeedrestartGuardCheck().decide_verdict(build_check_input(readings))


def test_the_needed_command_is_the_guard_repair():
    # Arrange / Act
    commands = NeedrestartGuardCheck().get_needed_commands(NODE)

    # Assert
    assert commands == [EnsureNeedrestartGuard()]


def test_the_check_runs_on_rented_and_idle_nodes_in_the_host_upkeep_family_with_nothing_blocking_its_start():
    # Arrange / Act
    check = NeedrestartGuardCheck()

    # Assert
    assert check.family is Family.HOST_UPKEEP
    assert check.target_kind is TargetKind.NODE
    assert check.start_blockers == ()


def test_the_constructed_scheduler_runs_the_check_at_the_host_upkeep_period():
    # Arrange / Act
    scheduler = construct_scheduler(
        backend_client=MagicMock(), miner_service=MagicMock(), subtensor_client=MagicMock(), keypair=MagicMock()
    )

    # Assert
    host_upkeep_check_types = [type(check) for check in scheduler.checks if check.family is Family.HOST_UPKEEP]
    assert host_upkeep_check_types == [NeedrestartGuardCheck]
    assert scheduler.period_seconds_by_family[Family.HOST_UPKEEP] == settings.SCHEDULER_HOST_UPKEEP_PERIOD_SECONDS
    assert settings.SCHEDULER_HOST_UPKEEP_PERIOD_SECONDS == 900


def test_a_guard_that_was_present_is_ok_with_the_reading_as_evidence():
    # Arrange
    reading = build_needrestart_guard_reading()

    # Act
    decision = decide_on_needrestart_guard()

    # Assert
    assert decision == Decision(Verdict.OK, evidence=reading)


def test_a_guard_the_node_wrote_in_this_run_is_ok_and_the_evidence_says_it_was_repaired():
    # Arrange / Act
    decision = decide_on_needrestart_guard(state_before="missing", is_repaired=True)

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.is_repaired is True


def test_a_host_without_needrestart_is_ok():
    # Arrange / Act
    decision = decide_on_needrestart_guard(state_before="no_needrestart", state_after="no_needrestart")

    # Assert
    assert decision.verdict is Verdict.OK


def test_a_guard_still_missing_after_a_refused_write_fails_with_the_write_error_as_evidence():
    # Arrange / Act
    decision = decide_on_needrestart_guard(
        state_before="missing", state_after="missing", repair_error="conf.tmp: Read-only file system"
    )

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == NeedrestartGuardReason.MISSING
    assert decision.evidence.repair_error == "conf.tmp: Read-only file system"


def test_a_guard_still_partial_after_the_run_fails():
    # Arrange / Act
    decision = decide_on_needrestart_guard(
        state_before="partial", state_after="partial", unguarded_services_after=["docker"]
    )

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == NeedrestartGuardReason.MISSING
