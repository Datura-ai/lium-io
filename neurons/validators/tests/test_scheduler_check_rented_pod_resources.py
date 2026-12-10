"""DAH-8032: the rented_pod_resources rule on the rented pod reading."""

from dataclasses import replace

import pytest
from scheduler.due_checks import build_due_check, get_decision
from scheduler_factories import CHECKED_AT, EMPTY_NODE_BACKEND_DATA, NODE
from scheduler.checks.base import Decision, Family, TargetKind, Verdict
from scheduler.checks.rented_pod_init_process import RentedPodUnread
from scheduler.checks.rented_pod_resources import RentedPodResourcesCheck, RentedPodResourcesReason
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.commands.rented_pod import ReadRentedPod
from test_scheduler_rented_pod import POD, build_rented_pod_check_input, build_rented_pod_wire


def decide_on_rented_pod(executor_pid_mode: str = "host", **wire_changes) -> Decision:
    check_input = build_rented_pod_check_input(
        build_rented_pod_wire(**wire_changes), executor_pid_mode=executor_pid_mode
    )
    return RentedPodResourcesCheck().decide_verdict(check_input)


def test_the_check_reads_each_rented_pod_with_the_specs():
    # Arrange
    check = RentedPodResourcesCheck()

    # Act
    commands = check.get_needed_commands(POD)

    # Assert
    assert commands == [ReadRentedPod(container_name="container_pod-1"), ReadMachineSpecs()]
    assert check.target_kind is TargetKind.RENTED_POD
    assert check.family is Family.READS


def test_a_pod_with_its_deployed_cpus_is_ok():
    # Arrange / Act
    decision = decide_on_rented_pod()

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.deployed_cpus == 8
    assert decision.evidence.findings == []


def test_a_cpuset_docker_records_fails():
    # Arrange / Act
    decision = decide_on_rented_pod(container_changes={"cpuset_cpus": "0-3"})

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == RentedPodResourcesReason.RESOURCES_REDUCED
    assert decision.evidence.findings == ["cpuset_pinned"]


def test_a_quota_cut_in_the_cgroup_alone_fails():
    # Arrange / Act
    decision = decide_on_rented_pod(init_process_changes={"cgroup_cpu_max_chain": ["200000 100000"]})

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.evidence.findings == ["cpu_quota_reduced"]
    assert decision.evidence.cgroup_quota_cpus == 2.0


def test_a_raised_oom_priority_is_recorded_and_ok():
    # Arrange / Act
    decision = decide_on_rented_pod(init_process_changes={"oom_score_adj": 500})

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.findings == ["oom_priority_raised"]


def test_a_pod_without_the_label_and_a_quota_is_entitled_to_the_advertised_cpus():
    # Arrange / Act
    decision = decide_on_rented_pod(
        container_changes={"rental_cpu_count_label": None, "nano_cpus": 0},
        init_process_changes={"cgroup_cpuset_effective": "0-63", "cgroup_cpu_max_chain": []},
    )

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.evidence.min_cpus == 121.6
    assert decision.evidence.findings == ["cpuset_pinned"]


def test_an_executor_outside_the_host_pid_namespace_is_judged_on_the_docker_record_alone():
    # Arrange / Act
    decision = decide_on_rented_pod(
        executor_pid_mode="", init_process_changes={"cgroup_cpu_max_chain": ["200000 100000"]}
    )

    # Assert
    assert decision.verdict is Verdict.OK
    assert decision.evidence.cgroup_quota_cpus is None


def test_a_docker_that_did_not_answer_is_unknown():
    # Arrange / Act
    decision = decide_on_rented_pod(
        is_container_present=None, docker_error="no answer within 10s", container=None, init_process=None
    )

    # Assert
    assert decision == Decision(Verdict.UNKNOWN, reason=RentedPodUnread.DOCKER_NOT_ANSWERING)


def test_a_container_that_is_not_running_is_unknown():
    # Arrange / Act
    decision = decide_on_rented_pod(container_changes={"state": "exited", "init_pid": None}, init_process=None)

    # Assert
    assert decision == Decision(Verdict.UNKNOWN, reason=RentedPodUnread.CONTAINER_NOT_RUNNING)


def test_a_container_docker_does_not_have_is_unknown():
    # Arrange / Act
    decision = decide_on_rented_pod(is_container_present=False, container=None, init_process=None)

    # Assert
    assert decision == Decision(Verdict.UNKNOWN, reason=RentedPodUnread.CONTAINER_NOT_RUNNING)


@pytest.mark.parametrize(("recorded_id", "accepted"), [(None, True), ("created", True), ("replaced", False)])
def test_pod_resource_reading_belongs_to_the_recorded_container(recorded_id, accepted):
    pod = replace(POD, container_id=recorded_id)
    check = build_due_check(RentedPodResourcesCheck(), pod, NODE, {})
    readings = build_rented_pod_check_input(build_rented_pod_wire(container_changes={"container_id": "created"})).readings

    decision = get_decision(check, {cmd: readings[type(cmd)] for cmd in check.commands}, EMPTY_NODE_BACKEND_DATA, CHECKED_AT)

    assert (decision is not None) is accepted
