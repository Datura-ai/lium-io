from dataclasses import dataclass
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, model_validator

from scheduler.commands.base import NodeCommand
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
