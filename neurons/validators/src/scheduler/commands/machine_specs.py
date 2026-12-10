from dataclasses import dataclass
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, model_validator

from scheduler.commands.base import NodeCommand
from services.task.checks.gpu_identity import enforced, evaluate_gpu_identity
from services.task.checks.machine_spec_scrape import _normalize_liumd_document, derive_gpu_facts


class MachineSpecsReading(BaseModel):
    """The node's machine specs as the wave's checks see them: normalized names and the derived GPU fields."""

    model_config = ConfigDict(frozen=True)

    specs: dict[str, Any]    # every key may be absent
    gpu_model: str | None
    gpu_count: int
    gpu_details: list[dict[str, Any]]
    gpu_uuids: str
    gpu_model_count: str | None
    session_tdx_attestation_passed: bool | None = None

    session_event_context: dict[str, Any] | None = None

    def has_accepted_gpu_document(self, evidence_mode: str) -> bool:
        # An empty device list stops the wave at the scrape. A disputed identity needs its own kernel read.
        gpu = self.specs.get("gpu")
        details = gpu.get("details") if isinstance(gpu, dict) else None
        if not details:
            return False
        if evidence_mode != "enforce":
            return True
        judged = evaluate_gpu_identity(self.specs.get("gpu_identity"), len(details), claimed_model=details[0].get("name"))
        return not enforced(evidence_mode, judged)

    @model_validator(mode="before")
    @classmethod
    def build_from_liumd_document(cls, raw_document: Any) -> Any:
        # the node sends the raw `data_*` document; the wave's own functions turn it into these fields
        if not isinstance(raw_document, dict):
            return raw_document
        specs = _normalize_liumd_document(raw_document)
        gpu_facts = derive_gpu_facts(specs)
        return {
            "specs": specs,
            "gpu_model": gpu_facts.gpu_model,
            "gpu_count": gpu_facts.gpu_count,
            "gpu_details": gpu_facts.gpu_details,
            "gpu_uuids": gpu_facts.gpu_uuids,
            "gpu_model_count": gpu_facts.gpu_model_count,
        }


@dataclass(frozen=True)
class ReadMachineSpecs(NodeCommand):
    # runs on the node through liumd; the same document `liumd specs` prints
    active_worker_seconds = 0
    name: ClassVar[str] = "read_machine_specs/1"
    reading_type: ClassVar[type] = MachineSpecsReading
