from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.gpu_identity import ProveGpuIdentity
from scheduler.commands.machine_specs import ReadMachineSpecs
from scheduler.targets import Node


class GpuAttestationIdentityCheck(Check):
    name = "gpu_attestation_identity"
    family = Family.GPU
    target_kind = TargetKind.IDLE_NODE

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadMachineSpecs(), ProveGpuIdentity()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # A signed observation establishes the presented identity. Continuity needs independent history.
        proof = check_input.readings[ProveGpuIdentity]
        identities = [card["identity"] for card in proof["verified"].values()]
        if proof["ambiguous_inventory"]:
            reason = "ambiguous_inventory"
        elif proof["invalid"] or len(set(identities)) != len(identities):
            reason = "invalid_identity_evidence"
        elif proof["unavailable"] or not identities:
            reason = "identity_unavailable"
        else:
            reason = "requires_identity_history"
        return Decision(Verdict.UNKNOWN, reason=reason, evidence=proof)
