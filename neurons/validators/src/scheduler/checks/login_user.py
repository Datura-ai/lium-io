from dataclasses import dataclass
from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.host_config import HostConfigReading, ReadHostConfig
from scheduler.targets import Node

ROOT_UID = 0


class LoginUserFailure(StrEnum):
    NOT_ROOT = "not_root"


@dataclass(frozen=True)
class LoginUserEvidence:
    login_uid: int


class LoginUserCheck(Check):
    name = "login_user"
    family = Family.HOST_CONFIG
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadHostConfig()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        host_config: HostConfigReading = check_input.readings[ReadHostConfig]
        evidence = LoginUserEvidence(login_uid=host_config.login_uid)
        if host_config.login_uid != ROOT_UID:
            return Decision(Verdict.FAILED, reason=LoginUserFailure.NOT_ROOT, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
