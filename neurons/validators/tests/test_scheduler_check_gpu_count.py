"""DAH-8032: the gpu_count rule on the machine specs reading."""

from scheduler.checks.base import CheckInput, Decision, Verdict
from scheduler.checks.gpu_count import GpuCountCheck, GpuCountEvidence, GpuCountFailure
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.targets import Node
from test_scheduler_machine_specs import build_machine_specs_reading, build_raw_machine_specs

from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.const import MAX_GPU_COUNT

CHECKED_AT = 1_765_000_000.0
NODE = Node(executor_id="executor-1", miner_hotkey="miner-hotkey", is_rented=False, rented_pods=())


def decide_on_gpu_count(gpu_count: int) -> Decision:
    raw_document = build_raw_machine_specs()
    raw_document["data_gpu"]["gpu_count"] = gpu_count
    return GpuCountCheck().decide_verdict(
        CheckInput(
            target=NODE,
            readings={ReadMachineSpecs: build_machine_specs_reading(raw_document)},
            backend_data=RentedExecutorsResponse(executors={}),
            memory=None,
            checked_at=CHECKED_AT,
        )
    )


def test_a_gpu_count_up_to_the_maximum_is_ok():
    # Arrange / Act
    decision = decide_on_gpu_count(MAX_GPU_COUNT)

    # Assert
    assert decision == Decision(
        Verdict.OK, evidence=GpuCountEvidence(gpu_count=MAX_GPU_COUNT, max_gpu_count=MAX_GPU_COUNT)
    )


def test_a_gpu_count_above_the_maximum_fails():
    # Arrange / Act
    decision = decide_on_gpu_count(MAX_GPU_COUNT + 1)

    # Assert
    assert decision.verdict is Verdict.FAILED
    assert decision.reason == GpuCountFailure.EXCEEDS_MAX
