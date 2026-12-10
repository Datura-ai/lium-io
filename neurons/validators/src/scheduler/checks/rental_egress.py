from datura.rental_egress import NO_BOOT_UNIT
from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.rental_egress import ReadRentalEgress
from scheduler.targets import Node
from services.task.messages import RentalEgressGuardMessages as Msg


class RentalEgressGuardCheck(Check):
    name = "rental_egress_guard"
    family = Family.READS
    target_kind = TargetKind.NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadRentalEgress()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # Only a full readback can confirm the installed guard.
        snapshot = check_input.readings[ReadRentalEgress]
        if snapshot.status == "no_network":
            if any(value is not None for value in (snapshot.bridge, snapshot.legacy_bridges, snapshot.missing, snapshot.boot)):
                return Decision(Verdict.UNKNOWN, reason="inconsistent_inventory")
            return Decision(Verdict.OK, reason=Msg.SKIPPED.reason, evidence={"reason": "no rental network"})
        if snapshot.status != "read" or snapshot.missing is None or snapshot.legacy_bridges is None:
            return Decision(Verdict.UNKNOWN, reason=Msg.NOT_READ.reason)
        if not snapshot.bridge and not snapshot.legacy_bridges:
            return Decision(Verdict.UNKNOWN, reason="inconsistent_inventory")
        if snapshot.missing or (snapshot.boot and any(line != NO_BOOT_UNIT for line in snapshot.boot)):
            return Decision(Verdict.UNKNOWN, reason=Msg.MISSING.reason)
        if snapshot.boot is None:
            return Decision(Verdict.UNKNOWN, reason=Msg.NOT_READ.reason)
        return Decision(Verdict.OK, reason=Msg.PRESENT.reason, evidence=snapshot.model_dump(exclude={"status"}))
