from scheduler.checks.base import Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.node_telemetry import NodeTelemetryReading, ReadNodeTelemetry
from scheduler.targets import Node


class NodeTelemetryCheck(Check[None]):
    # records what the node reports; the core never calls the rule without the reading
    name = "node_telemetry"
    family = Family.TELEMETRY
    target_kind = TargetKind.NODE
    is_every_decision_published = True

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ReadNodeTelemetry()]

    def decide_verdict(self, check_input: CheckInput[None]) -> Decision[None, NodeTelemetryReading]:
        return Decision(Verdict.OK, evidence=check_input.readings[ReadNodeTelemetry])
