from dataclasses import dataclass
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, StrictBool, model_validator

from scheduler.commands.base import NodeCommand
from services.task.checks.machine_spec_scrape import _normalize_liumd_document


class HostCapabilitiesReading(BaseModel):
    """What the node's container probes found, under the wave's normalized names."""

    model_config = ConfigDict(frozen=True)

    specs: dict[str, Any]    # every probe key, the ones below included
    sysbox_runtime: StrictBool | None
    sysbox_runtime_scrape_error: str | None
    sysbox_version: str | None
    storage_limit_supported: StrictBool | None
    storage_limit_scrape_error: str | None

    @model_validator(mode="before")
    @classmethod
    def build_from_liumd_document(cls, raw_document: Any) -> Any:
        # the node sends the raw `data_*` keys; a probe answer without either verdict is not a reading
        if not isinstance(raw_document, dict):
            return raw_document
        specs = _normalize_liumd_document(raw_document)
        if specs.get("sysbox_runtime") is None and specs.get("storage_limit_supported") is None:
            raise ValueError("No host capability verdict was reported")
        return {
            "specs": specs,
            "sysbox_runtime": specs.get("sysbox_runtime"),
            "sysbox_runtime_scrape_error": specs.get("sysbox_runtime_scrape_error"),
            "sysbox_version": specs.get("sysbox_version"),
            "storage_limit_supported": specs.get("storage_limit_supported"),
            "storage_limit_scrape_error": specs.get("storage_limit_scrape_error"),
        }


@dataclass(frozen=True)
class ProbeHostCapabilities(NodeCommand):
    # runs on the node through liumd: starts short-lived GPU containers, so only on a node without a rental
    name: ClassVar[str] = "probe_host_capabilities/1"
    reading_type: ClassVar[type] = HostCapabilitiesReading
