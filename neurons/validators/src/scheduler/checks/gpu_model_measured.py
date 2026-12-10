from dataclasses import dataclass
from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.checks.gpu_work_proof import GpuWorkProofCheck, get_gpu_work_proof_commands
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.commands.matmul import (
    EveryCardGpuWorkProof,
    EveryCardGpuWorkRun,
    GpuWorkAnswer,
    GpuWorkProof,
    ProveGpuWork,
    ProveGpuWorkOnEveryCard,
)
from scheduler.targets import Node
from services.gpu_spec_table import normalize_gpu_model
from services.matrix_validation_service import ValidationService
from services.task.checks.gpu_model_truth import (
    BELOW_MODEL,
    NOT_MEASURED,
    GpuModelMismatch,
    gpu_model_mismatches,
    judged_cards,
    not_measured,
    reported_gpu_model,
    unmeasured_cards,
)


class GpuModelMeasuredFailure(StrEnum):
    # the kinds of `GpuModelMismatch` this check stores
    BELOW_MODEL = BELOW_MODEL
    NOT_MEASURED = NOT_MEASURED


class GpuModelMeasuredUnknown(StrEnum):
    GPU_WORK_NOT_PROVEN = "gpu_work_not_proven"


@dataclass(frozen=True)
class GpuModelMeasuredMemory:
    # what the wave keeps as the node's stored GPU model verdict
    mismatches: tuple[GpuModelMismatch, ...] = ()
    measured_ok_card_indexes: tuple[int, ...] = ()    # cards with a measured pass since their last miss


@dataclass(frozen=True)
class GpuModelMeasuredEvidence:
    mismatches: tuple[GpuModelMismatch, ...]


class GpuModelMeasuredCheck(Check):
    name = "gpu_model_measured"
    family = Family.GPU
    target_kind = TargetKind.IDLE_NODE
    memory_type = GpuModelMeasuredMemory
    # this check starts the same challenges, so nothing may start it that holds the work proof back
    start_blockers = GpuWorkProofCheck.start_blockers

    def __init__(self, *, validation_service: ValidationService) -> None:
        self.validation_service = validation_service

    def get_needed_commands(self, target: Node) -> list[Command]:
        return get_gpu_work_proof_commands(target, self.validation_service)

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # the figures each card's sealed answer measured against the model the specs name, as the wave's
        # `judge_gpu_model` judges them; a stored mismatch of a card this run did not measure stands
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        every_card: EveryCardGpuWorkProof = check_input.readings[ProveGpuWorkOnEveryCard]
        gpu_work_proof: GpuWorkProof = check_input.readings[ProveGpuWork]
        memory: GpuModelMeasuredMemory = check_input.memory or GpuModelMeasuredMemory()
        is_gpu_work_proven = (
            gpu_work_proof.answer is GpuWorkAnswer.CORRECT
            and every_card.run in (EveryCardGpuWorkRun.NOT_NEEDED, EveryCardGpuWorkRun.JUDGED)
            and not every_card.fails_the_node
        )
        if not is_gpu_work_proven:
            return Decision(
                Verdict.UNKNOWN, reason=GpuModelMeasuredUnknown.GPU_WORK_NOT_PROVEN, next_memory=memory
            )
        specs = machine_specs.specs
        metrics_by_card_index = {
            card_proof.card_index: card_proof.metrics for card_proof in every_card.card_proofs if card_proof.metrics
        }
        found_mismatches = gpu_model_mismatches(specs, gpu_work_proof.metrics, metrics_by_card_index)
        measured_card_indexes = judged_cards(gpu_work_proof.metrics, metrics_by_card_index)
        mismatched_card_indexes = {mismatch.card_index for mismatch in found_mismatches}
        measured_ok_card_indexes = (
            set(memory.measured_ok_card_indexes) | measured_card_indexes
        ) - mismatched_card_indexes
        # a mismatch stored for a model the node no longer reports on that card is no verdict
        mismatches = [
            mismatch
            for mismatch in memory.mismatches
            if mismatch.card_index not in measured_card_indexes
            and normalize_gpu_model(mismatch.reported_gpu_model)
            == normalize_gpu_model(reported_gpu_model(specs, mismatch.card_index))
        ] + found_mismatches
        for card_index in sorted(unmeasured_cards(specs, gpu_work_proof.metrics) - measured_card_indexes):
            if card_index in measured_ok_card_indexes:
                measured_ok_card_indexes.discard(card_index)
            elif all(mismatch.card_index != card_index for mismatch in mismatches):
                mismatches.append(not_measured(specs, card_index))
        next_memory = GpuModelMeasuredMemory(
            mismatches=tuple(mismatches), measured_ok_card_indexes=tuple(sorted(measured_ok_card_indexes))
        )
        evidence = GpuModelMeasuredEvidence(mismatches=next_memory.mismatches)
        if mismatches:
            return Decision(
                Verdict.FAILED,
                reason=GpuModelMeasuredFailure(mismatches[0].kind),
                next_memory=next_memory,
                evidence=evidence,
            )
        return Decision(Verdict.OK, next_memory=next_memory, evidence=evidence)
