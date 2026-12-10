"""DAH-8032: the docker_cpu rule on the machine specs and the host config readings."""

from scheduler.checks.base import Decision, TargetKind, Verdict
from scheduler.checks.docker_cpu import DockerCpuCheck, DockerCpuEvidence, DockerCpuFailure, DockerCpuUnknown
from scheduler.commands.host_config import ReadHostConfig
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler_factories import NODE, build_check_input
from test_scheduler_host_config import build_host_config_reading
from test_scheduler_machine_specs import build_machine_specs_reading, build_raw_machine_specs


def decide_on(advertised_cpu_count: int | None, docker_cpu_count: int | None) -> Decision:
    raw_document = build_raw_machine_specs()
    raw_document["data_cpu"]["cpu_count"] = advertised_cpu_count
    readings = {
        ReadMachineSpecs: build_machine_specs_reading(raw_document),
        ReadHostConfig: build_host_config_reading(docker_cpu_count=docker_cpu_count),
    }
    return DockerCpuCheck().decide_verdict(build_check_input(readings))


def test_the_check_runs_on_idle_nodes_with_the_specs_and_the_host_config():
    # Arrange
    check = DockerCpuCheck()

    # Act
    commands = check.get_needed_commands(NODE)

    # Assert
    assert commands == [ReadMachineSpecs(), ReadHostConfig()]
    assert check.target_kind is TargetKind.IDLE_NODE


def test_a_docker_that_counts_every_advertised_cpu_is_ok():
    # Arrange / Act
    decision = decide_on(128, 128)

    # Assert
    assert decision == Decision(Verdict.OK, evidence=DockerCpuEvidence(advertised_cpu_count=128, docker_cpu_count=128))


def test_a_docker_that_counts_fewer_cpus_than_advertised_fails():
    # Arrange / Act
    decision = decide_on(128, 16)

    # Assert
    assert decision == Decision(
        Verdict.FAILED,
        reason=DockerCpuFailure.DOCKER_CPU_MISMATCH,
        evidence=DockerCpuEvidence(advertised_cpu_count=128, docker_cpu_count=16),
    )


def test_a_missing_advertised_count_is_unknown():
    # Arrange / Act
    decision = decide_on(None, 128)

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason == DockerCpuUnknown.ADVERTISED_COUNT_MISSING


def test_a_docker_that_did_not_answer_is_unknown():
    # Arrange / Act
    decision = decide_on(128, None)

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason == DockerCpuUnknown.DOCKER_COUNT_UNREAD


def test_a_docker_count_of_zero_is_unknown():
    # Arrange / Act
    decision = decide_on(128, 0)

    # Assert
    assert decision.verdict is Verdict.UNKNOWN
    assert decision.reason == DockerCpuUnknown.DOCKER_COUNT_UNREAD
