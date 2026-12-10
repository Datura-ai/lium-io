"""DAH-8032: the grace_host_arch rule on the machine specs reading."""

from scheduler.checks.base import CheckInput, Decision, Verdict
from scheduler.checks.grace_host_arch import GraceHostArchCheck, GraceHostArchFailure
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.targets import Node
from test_scheduler_machine_specs import build_machine_specs_reading, build_raw_machine_specs

from protocol.vc_protocol.compute_requests import RentedExecutorsResponse

CHECKED_AT = 1_765_000_000.0
NODE = Node(executor_id="executor-1", miner_hotkey="miner-hotkey", is_rented=True, rented_pods=())


def decide_on_model_and_arch(gpu_name: str, capacity_mb: int, machine_arch: str) -> Decision:
    raw_document = build_raw_machine_specs()
    for gpu_detail in raw_document["data_gpu"]["gpu_details"]:
        gpu_detail["gpu.name"] = gpu_name
        gpu_detail["gpu.capacity"] = capacity_mb
    raw_document["data_machine_arch"] = machine_arch
    return GraceHostArchCheck().decide_verdict(
        CheckInput(
            target=NODE,
            readings={ReadMachineSpecs: build_machine_specs_reading(raw_document)},
            backend_data=RentedExecutorsResponse(executors={}),
            memory=None,
            checked_at=CHECKED_AT,
        )
    )


def test_a_grace_module_on_an_aarch64_host_is_ok():
    # Arrange / Act
    decision = decide_on_model_and_arch("NVIDIA GB200", 189471, "aarch64")

    # Assert
    assert decision.verdict is Verdict.OK


def test_a_grace_module_on_another_host_arch_fails_on_a_rented_node_too():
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
