"""When a saved check measurement no longer stands: the node changed after it, or this cycle's facts contradict it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum


class InvalidationReason(StrEnum):
    # lium-stats keeps the value as the run's schedule_reason: the shared prefix tells these runs from the rest
    GPUS_CHANGED = "invalidated_gpus_changed"
    PORTS_CHANGED = "invalidated_ports_changed"
    NODE_REBOOTED = "invalidated_node_rebooted"
    SYSBOX_DOWN = "invalidated_sysbox_down"
    NO_SAVED_DOWNLOAD_SPEED = "invalidated_no_saved_download_speed"
    RENTED_NETWORK_FAILED = "invalidated_rented_network_failed"
    RULE_FAILED = "invalidated_rule_failed"


@dataclass(frozen=True)
class NodeState:
    """What is remembered about a node between cycles."""

    # last seen values, kept only to notice the next change
    gpu_uuids: str
    port_setup: str
    boot_id: str
    # when each of them last changed: what the rules compare with the measurement's time
    gpus_changed_at: float
    ports_changed_at: float
    rebooted_at: float
    # when RentedThroughputCheck last failed the network side, 0 once it passes; a state saved before the field has none
    rented_network_failed_at: float = 0.0


def updated_node_state(
    last_seen: NodeState | None, *, gpu_uuids: str, port_setup: str, boot_id: str, now: float
) -> NodeState:
    # a node seen for the first time counts as changed now, so nothing measured before stands for it
    return NodeState(
        gpu_uuids=gpu_uuids,
        port_setup=port_setup,
        boot_id=boot_id,
        gpus_changed_at=last_seen.gpus_changed_at if last_seen and last_seen.gpu_uuids == gpu_uuids else now,
        ports_changed_at=last_seen.ports_changed_at if last_seen and last_seen.port_setup == port_setup else now,
        rebooted_at=last_seen.rebooted_at if last_seen and last_seen.boot_id == boot_id else now,
        rented_network_failed_at=last_seen.rented_network_failed_at if last_seen else 0.0,
    )


@dataclass(frozen=True)
class CycleFacts:
    """What this cycle read and the next one reads again; facts only, the extra rules decide."""

    sysbox_down: bool
    saved_download_speed: float | None


ExtraRule = Callable[[CycleFacts], InvalidationReason | None]


@dataclass(frozen=True)
class InvalidateRule:
    gpus_changed: bool = False
    ports_changed: bool = False
    rebooted: bool = False
    rented_network_failed: bool = False
    # conditions of one check that are not a change of the node
    extra_rules: tuple[ExtraRule, ...] = ()


def invalidation_reason(
    rule: InvalidateRule, measured_at: float, node: NodeState, facts: CycleFacts
) -> InvalidationReason | None:
    # the first reason the measurement no longer stands, None while it does
    if rule.gpus_changed and measured_at < node.gpus_changed_at:
        return InvalidationReason.GPUS_CHANGED
    if rule.ports_changed and measured_at < node.ports_changed_at:
        return InvalidationReason.PORTS_CHANGED
    if rule.rebooted and measured_at < node.rebooted_at:
        return InvalidationReason.NODE_REBOOTED
    if rule.rented_network_failed and measured_at < node.rented_network_failed_at:
        return InvalidationReason.RENTED_NETWORK_FAILED
    for extra_rule in rule.extra_rules:
        if reason := extra_rule(facts):
            return reason
    return None


def sysbox_is_down(facts: CycleFacts) -> InvalidationReason | None:
    return InvalidationReason.SYSBOX_DOWN if facts.sysbox_down else None


def no_saved_download_speed(facts: CycleFacts) -> InvalidationReason | None:
    # the average the backend keeps is what a saved pass publishes
    return InvalidationReason.NO_SAVED_DOWNLOAD_SPEED if facts.saved_download_speed is None else None


PORT_CONNECTIVITY_RULE = InvalidateRule(gpus_changed=True, ports_changed=True, extra_rules=(sysbox_is_down,))
VERIFYX_RULE = InvalidateRule(gpus_changed=True, extra_rules=(no_saved_download_speed,))
CAPABILITY_RULE = InvalidateRule(gpus_changed=True, rebooted=True)
CONTAINER_DOWNLOAD_SPEED_RULE = InvalidateRule(rented_network_failed=True)
# only the interval ends a clean pull
REGISTRY_PULL_RULE = InvalidateRule()
