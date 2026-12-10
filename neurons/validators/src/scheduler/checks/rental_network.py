from dataclasses import dataclass
from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.host_config import HostConfigReading, ReadHostConfig
from scheduler.targets import Node
from services.rental_docker_sdk import rental_network_isolated

ERROR_TEXT_MAX_CHARS = 300


class RentalNetworkReason(StrEnum):
    NOT_ISOLATED = "not_isolated"
    NOT_READ = "not_read"


@dataclass(frozen=True)
class RentalNetworkEvidence:
    is_present: bool | None    # None when docker did not answer
    driver: str | None
    options: dict[str, str]
    docker_error: str | None


class RentalNetworkCheck(Check):
    name = "rental_network"
    family = Family.HOST_CONFIG
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadHostConfig()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # the rentals network of the node, judged by the rule the rental create refuses on
        host_config: HostConfigReading = check_input.readings[ReadHostConfig]
        rental_network = host_config.rental_network
        if rental_network is None:
            docker_error = (host_config.docker_error or "")[:ERROR_TEXT_MAX_CHARS] or None
            return Decision(
                Verdict.UNKNOWN,
                reason=RentalNetworkReason.NOT_READ,
                evidence=RentalNetworkEvidence(is_present=None, driver=None, options={}, docker_error=docker_error),
            )
        evidence = RentalNetworkEvidence(
            is_present=rental_network.is_present,
            driver=rental_network.driver,
            options=rental_network.options,
            docker_error=None,
        )
        # a host without the network is fine: the rental create makes it
        if not rental_network.is_present:
            return Decision(Verdict.OK, evidence=evidence)
        if rental_network_isolated({"Driver": rental_network.driver, "Options": rental_network.options}):
            return Decision(Verdict.OK, evidence=evidence)
        return Decision(Verdict.FAILED, reason=RentalNetworkReason.NOT_ISOLATED, evidence=evidence)
