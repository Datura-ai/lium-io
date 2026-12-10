"""DAH-8032: the rental_network rule on the host config reading."""

from scheduler.checks.base import Decision, Verdict
from scheduler.checks.rental_network import RentalNetworkCheck, RentalNetworkEvidence, RentalNetworkReason
from scheduler.commands.host_config import ReadHostConfig
from scheduler_factories import NODE, build_check_input
from test_scheduler_host_config import ISOLATED_RENTAL_NETWORK_WIRE, build_host_config_reading

from services.rental_docker_sdk import RENTAL_NETWORK_ICC_OPTION


def decide_on_host_config(**changed_keys) -> Decision:
    readings = {ReadHostConfig: build_host_config_reading(**changed_keys)}
    return RentalNetworkCheck().decide_verdict(build_check_input(readings))


def test_the_needed_command_is_the_host_config():
    # Arrange / Act
    commands = RentalNetworkCheck().get_needed_commands(NODE)

    # Assert
    assert commands == [ReadHostConfig()]


def test_an_isolated_bridge_is_ok():
    # Arrange / Act
    decision = decide_on_host_config()

    # Assert
    assert decision == Decision(
        Verdict.OK,
        evidence=RentalNetworkEvidence(
            is_present=True, driver="bridge", options={RENTAL_NETWORK_ICC_OPTION: "false"}, docker_error=None
        ),
    )


def test_a_host_without_the_network_is_ok():
    # Arrange / Act
    decision = decide_on_host_config(rental_network={"is_present": False, "driver": None, "options": {}})

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.is_present is False


def test_a_bridge_with_inter_container_traffic_on_fails():
    # Arrange / Act
    decision = decide_on_host_config(rental_network={**ISOLATED_RENTAL_NETWORK_WIRE, "options": {}})

    # Assert
    assert decision == Decision(
        Verdict.FAILED,
        reason=RentalNetworkReason.NOT_ISOLATED,
        evidence=RentalNetworkEvidence(is_present=True, driver="bridge", options={}, docker_error=None),
    )


def test_a_network_of_another_driver_fails():
    # Arrange / Act
    decision = decide_on_host_config(rental_network={**ISOLATED_RENTAL_NETWORK_WIRE, "driver": "macvlan"})

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == RentalNetworkReason.NOT_ISOLATED


def test_a_docker_that_did_not_answer_is_unknown_with_a_cut_error():
    # Arrange / Act
    decision = decide_on_host_config(rental_network=None, docker_error="x" * 500)

    # Assert
    assert decision == Decision(
        Verdict.UNKNOWN,
        reason=RentalNetworkReason.NOT_READ,
        evidence=RentalNetworkEvidence(is_present=None, driver=None, options={}, docker_error="x" * 300),
    )
