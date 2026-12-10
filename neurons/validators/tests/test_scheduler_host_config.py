"""DAH-8032: the host config reading, built from the document liumd sends."""

from pydantic import TypeAdapter
from scheduler.commands.host_config import HostConfigReading, ReadHostConfig, RentalNetworkReading

from services.rental_docker_sdk import RENTAL_NETWORK_ICC_OPTION

ISOLATED_RENTAL_NETWORK_WIRE = {
    "is_present": True,
    "driver": "bridge",
    "options": {RENTAL_NETWORK_ICC_OPTION: "false"},
}


def build_host_config_wire(**changed_keys) -> dict:
    # the document of a node set up the usual way, with a docker that answered
    return {
        "login_uid": 0,
        "kernel_pid_max": "4194304",
        "docker_cpu_count": 128,
        "rental_network": ISOLATED_RENTAL_NETWORK_WIRE,
        "docker_error": None,
        **changed_keys,
    }


def build_host_config_reading(**changed_keys) -> HostConfigReading:
    return TypeAdapter(ReadHostConfig.reading_type).validate_python(build_host_config_wire(**changed_keys))


def test_the_wire_document_is_read_with_its_nested_network():
    # Act
    reading = build_host_config_reading()

    # Assert
    assert reading == HostConfigReading(
        login_uid=0,
        kernel_pid_max="4194304",
        docker_cpu_count=128,
        rental_network=RentalNetworkReading(
            is_present=True, driver="bridge", options={RENTAL_NETWORK_ICC_OPTION: "false"}
        ),
        docker_error=None,
    )


def test_a_silent_docker_leaves_its_facts_empty():
    # Act
    reading = build_host_config_reading(
        docker_cpu_count=None, rental_network=None, docker_error="no answer within 10s"
    )

    # Assert
    assert reading.docker_cpu_count is None
    assert reading.rental_network is None
    assert reading.docker_error == "no answer within 10s"
