from collections import Counter
from dataclasses import dataclass
from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.machine_specs import MachineSpecsReading, ReadMachineSpecs
from scheduler.targets import Node
from services.const import GPU_MODEL_RATES
from services.gpu_spec_table import reference_gpu_model


class GpuModelValidFailure(StrEnum):
    UNSUPPORTED_MODEL = "unsupported_model"
    DETAILS_MISMATCH = "details_mismatch"
    MIXED_MODELS = "mixed_models"


@dataclass(frozen=True)
class GpuModelValidEvidence:
    gpu_count: int
    gpu_details_count: int
    card_models: tuple[str | None, ...]
    # the supported model each card is scored as; None for a card with no supported reference
    card_references: tuple[str | None, ...]


class GpuModelValidCheck(Check):
    name = "gpu_model_valid"
    uses_machine_and_initial_registration = True
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # every card's model against the supported models, in the wave's order of findings
        machine_specs: MachineSpecsReading = check_input.readings[ReadMachineSpecs]
        gpu_details = machine_specs.gpu_details
        card_models = [detail.get("name") for detail in gpu_details] if machine_specs.gpu_count > 0 else []
        card_references = [
            model if model in GPU_MODEL_RATES else reference_gpu_model(model, detail.get("capacity"))
            for model, detail in zip(card_models, gpu_details)
        ]
        evidence = GpuModelValidEvidence(
            gpu_count=machine_specs.gpu_count,
            gpu_details_count=len(gpu_details),
            card_models=tuple(card_models),
            card_references=tuple(card_references),
        )
        # a zero count has no card to name, so it fails here as unsupported
        first_reference = card_references[0] if card_references else None
        if first_reference not in GPU_MODEL_RATES:
            return Decision(Verdict.FAILED, reason=GpuModelValidFailure.UNSUPPORTED_MODEL, evidence=evidence)
        if len(gpu_details) != machine_specs.gpu_count:
            return Decision(Verdict.FAILED, reason=GpuModelValidFailure.DETAILS_MISMATCH, evidence=evidence)
        if any(reference not in GPU_MODEL_RATES for reference in card_references):
            return Decision(Verdict.FAILED, reason=GpuModelValidFailure.UNSUPPORTED_MODEL, evidence=evidence)
        # one unknown name with different memory gets different references, so a card is keyed by both
        card_kinds = Counter(
            model if model == reference else f"{model} (as {reference})"
            for model, reference in zip(card_models, card_references)
        )
        if len(card_kinds) > 1:
            return Decision(Verdict.FAILED, reason=GpuModelValidFailure.MIXED_MODELS, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
