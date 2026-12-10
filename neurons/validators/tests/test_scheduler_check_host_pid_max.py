"""DAH-8032: the host_pid_max rule on the host config reading."""

from scheduler.checks.base import Decision, Verdict
from scheduler.checks.host_pid_max import HostPidMaxCheck, HostPidMaxEvidence, HostPidMaxFailure
from scheduler.commands.host_config import ReadHostConfig
from scheduler_factories import NODE, build_check_input
from test_scheduler_host_config import build_host_config_reading

from core.config import settings
from services.host_pid_max import MIN_RENTAL_PIDS_LIMIT

LOWEST_USABLE_PID_MAX = settings.RENTAL_PIDS_LIMIT_HOST_MARGIN + MIN_RENTAL_PIDS_LIMIT


def decide_on_kernel_pid_max(kernel_pid_max: str) -> Decision:
    readings = {ReadHostConfig: build_host_config_reading(kernel_pid_max=kernel_pid_max)}
    return HostPidMaxCheck().decide_verdict(build_check_input(readings))


def test_the_needed_command_is_the_host_config():
    # Arrange / Act
    commands = HostPidMaxCheck().get_needed_commands(NODE)

    # Assert
    assert commands == [ReadHostConfig()]


def test_the_lowest_usable_pid_max_is_ok():
    # Arrange / Act
    decision = decide_on_kernel_pid_max(str(LOWEST_USABLE_PID_MAX))

    # Assert
    assert decision == Decision(
        Verdict.OK, evidence=HostPidMaxEvidence(host_pid_max=LOWEST_USABLE_PID_MAX, parse_error=None)
    )


def test_a_pid_max_below_the_lowest_usable_fails():
    # Arrange / Act
    decision = decide_on_kernel_pid_max(str(LOWEST_USABLE_PID_MAX - 1))

    # Assert
    assert decision == Decision(
        Verdict.FAILED,
        reason=HostPidMaxFailure.UNUSABLE,
        evidence=HostPidMaxEvidence(host_pid_max=LOWEST_USABLE_PID_MAX - 1, parse_error=None),
    )


def test_an_unparsable_pid_max_fails_with_the_parse_error():
    # Arrange / Act
    decision = decide_on_kernel_pid_max("max")

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == HostPidMaxFailure.UNUSABLE
    assert decision.evidence == HostPidMaxEvidence(host_pid_max=None, parse_error="unparsable output 'max'")


def test_an_unparsable_pid_max_is_ok_while_the_rental_pids_limit_is_off(monkeypatch):
    # Arrange
    monkeypatch.setattr(settings, "RENTAL_PIDS_LIMIT_PER_CPU", 0)

    # Act
    decision = decide_on_kernel_pid_max("max")

    # Assert
    assert decision.verdict is Verdict.OK
