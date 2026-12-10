import math

from scheduler.checks.base import CONTAINER_PROBE_START_BLOCKERS, Check, CheckInput, Decision, Family, TargetKind, Verdict
from scheduler.commands.base import Command
from scheduler.commands.container_network import ProbeContainerDownloadSpeed, ProbeContainerOutbound
from scheduler.targets import Node
from services.rental_docker_sdk import RENTAL_NETWORK_NAME
from services.task.checks.container_download_speed import _is_bad, parse_download_speed
from services.task.checks.container_outbound import read_networks
from services.task.messages import ContainerDownloadSpeedMessages, ContainerOutboundMessages


class ContainerOutboundCheck(Check):
    name = "container_outbound"
    family = Family.NETWORK
    target_kind = TargetKind.IDLE_NODE
    start_blockers = CONTAINER_PROBE_START_BLOCKERS

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ProbeContainerOutbound()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        reading = check_input.readings[ProbeContainerOutbound]
        verdict, networks = read_networks(reading.output, 1)
        if reading.completed and verdict == "ok" and set(networks) in ({RENTAL_NETWORK_NAME}, {"bridge"}):
            return Decision(Verdict.OK, reason=ContainerOutboundMessages.OK.reason, evidence=networks)
        return Decision(Verdict.UNKNOWN, reason="requires_network_confirmation", evidence=networks)


class ContainerDownloadSpeedCheck(Check):
    name = "container_download_speed"
    family = Family.NETWORK
    target_kind = TargetKind.IDLE_NODE
    start_blockers = CONTAINER_PROBE_START_BLOCKERS

    def get_needed_commands(self, target: Node) -> list[Command]:
        return [ProbeContainerDownloadSpeed()]

    def decide_verdict(self, check_input: CheckInput) -> Decision:
        # Record the wave's per-endpoint measurements. An incomplete or poor reading still needs fleet history.
        reading = check_input.readings[ProbeContainerDownloadSpeed]
        endpoints = parse_download_speed(reading.output)
        if (reading.completed and all(
            endpoint.network in {RENTAL_NETWORK_NAME, "bridge"} and endpoint.mbps is not None and math.isfinite(endpoint.mbps)
            and endpoint.seconds is not None and endpoint.seconds > 0 and not _is_bad(endpoint) for endpoint in endpoints
        )):
            return Decision(Verdict.OK, reason=ContainerDownloadSpeedMessages.OK.reason, evidence=endpoints)
        return Decision(Verdict.UNKNOWN, reason="requires_speed_confirmation", evidence=endpoints)
