"""DAH-8032: the grace_host_arch rule on the machine specs reading."""

from dataclasses import replace

import pytest

from scheduler.checks.base import Decision, Verdict
from scheduler.checks.grace_host_arch import GraceHostArchCheck, GraceHostArchFailure
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.targets import Node
from services.task.messages import GraceHostArchMessages
from scheduler_factories import build_check_input
from test_scheduler_machine_specs import build_machine_specs_reading, build_raw_machine_specs

NODE = Node(
    executor_id="executor-1",
    miner_hotkey="miner-hotkey",
    public_address="203.0.113.7",
    is_rented=True,
    rented_pods=(),
)


def decide_on_model_and_arch(gpu_name: str, capacity_mb: int, machine_arch: str, node: Node = NODE) -> Decision:
    raw_document = build_raw_machine_specs()
    for gpu_detail in raw_document["data_gpu"]["gpu_details"]:
        gpu_detail["gpu.name"] = gpu_name
        gpu_detail["gpu.capacity"] = capacity_mb
    raw_document["data_machine_arch"] = machine_arch
    readings = {ReadMachineSpecs: build_machine_specs_reading(raw_document)}
    return GraceHostArchCheck().decide_verdict(build_check_input(readings, target=node))


def test_a_grace_module_on_an_aarch64_host_is_ok():
    # Arrange / Act
    decision = decide_on_model_and_arch("NVIDIA GB200", 189471, "aarch64")

    # Assert
    assert decision.verdict is Verdict.OK


def test_a_rental_entry_with_no_pods_cannot_hold_the_arch_failure():
    # Arrange / Act
    decision = decide_on_model_and_arch("NVIDIA GB200", 189471, "x86_64")

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == GraceHostArchFailure.HOST_NOT_AARCH64


def test_another_gpu_on_an_x86_64_host_is_ok():
    # Arrange / Act
    decision = decide_on_model_and_arch("NVIDIA H100 80GB HBM3", 81559, "x86_64")

    # Assert
    assert decision.verdict is Verdict.OK


@pytest.mark.parametrize("conflict", [False, True])
def test_only_an_owned_rental_holds_the_architecture_failure(conflict, monkeypatch):
    monkeypatch.setattr("core.config.settings.VALIDATION_COMPARISON_ENABLED", True)
    node = replace(NODE, rental_pod_ids=frozenset({"rented-pod"}), rental_registration_conflict=conflict)

    decision = decide_on_model_and_arch("NVIDIA GB200", 189471, "x86_64", node)

    assert decision.verdict == (Verdict.FAILED if conflict else Verdict.OK)
    assert decision.reason == (GraceHostArchFailure.HOST_NOT_AARCH64 if conflict else GraceHostArchMessages.REJECTED_WHILE_RENTED.reason)
