"""DAH-8032: the login_user rule on the host config reading."""

from scheduler.checks.base import Decision, Verdict
from scheduler.checks.login_user import LoginUserCheck, LoginUserEvidence, LoginUserFailure
from scheduler.commands.host_config import ReadHostConfig
from scheduler_factories import NODE, build_check_input
from test_scheduler_host_config import build_host_config_reading


def decide_on_login_uid(login_uid: int) -> Decision:
    readings = {ReadHostConfig: build_host_config_reading(login_uid=login_uid)}
    return LoginUserCheck().decide_verdict(build_check_input(readings))


def test_the_needed_command_is_the_host_config():
    # Arrange / Act
    commands = LoginUserCheck().get_needed_commands(NODE)

    # Assert
    assert commands == [ReadHostConfig()]


def test_a_root_login_is_ok():
    # Arrange / Act
    decision = decide_on_login_uid(0)

    # Assert
    assert decision == Decision(Verdict.OK, evidence=LoginUserEvidence(login_uid=0))


def test_a_login_that_is_not_root_fails():
    # Arrange / Act
    decision = decide_on_login_uid(1000)

    # Assert
    assert decision == Decision(
        Verdict.FAILED, reason=LoginUserFailure.NOT_ROOT, evidence=LoginUserEvidence(login_uid=1000)
    )
