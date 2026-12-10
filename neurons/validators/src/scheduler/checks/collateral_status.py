from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum

from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.collateral_status import ReadCollateralStatus
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.targets import Node
from services.collateral_status import CollateralStatus


class CollateralStatusUnknown(StrEnum):
    READ_FAILED = "read_failed"


@dataclass(frozen=True)
class CollateralStatusEvidence:
    collateral_deposited: bool
    contract_version: str | None
    collateral_tao: Decimal | None
    required_tao: Decimal | None
    error_message: str | None


class CollateralStatusCheck(Check):
    name = "collateral_status"
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs(), ReadCollateralStatus(miner_hotkey=target.miner_hotkey, executor_id=target.executor_id)]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # what the contract holds for this executor; never fails a node, the evidence is the answer
        collateral_status: CollateralStatus = check_input.readings[ReadCollateralStatus]
        evidence = CollateralStatusEvidence(
            collateral_deposited=collateral_status.deposited,
            contract_version=collateral_status.contract_version,
            collateral_tao=collateral_status.collateral_tao,
            required_tao=collateral_status.required_tao,
            error_message=collateral_status.error_message,
        )
        if collateral_status.read_failed:
            return Decision(Verdict.UNKNOWN, reason=CollateralStatusUnknown.READ_FAILED, evidence=evidence)
        return Decision(Verdict.OK, evidence=evidence)
