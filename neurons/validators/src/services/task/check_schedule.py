"""When a check's last measurement could stand in for the next run, and the in-process store that keeps it."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from datetime import timedelta
from enum import StrEnum

from .invalidation import InvalidateRule, InvalidationReason, NodeState, updated_node_state

# A node nobody validated for a week is gone; its snapshot is not kept.
SNAPSHOT_TTL = timedelta(days=7)


class Action(StrEnum):
    RUN = "run"
    SKIP = "skip"


class Reason(StrEnum):
    NOTHING_TO_REUSE = "nothing_to_reuse"
    NOT_REUSABLE_THIS_CYCLE = "not_reusable_this_cycle"
    INTERVAL_EXPIRED = "interval_expired"
    FRESH_SUCCESS = "fresh_success"


@dataclass(frozen=True)
class Measurement:
    """What a check's pass keeps for a later cycle to publish in place of a live run; each check declares its own."""


@dataclass(frozen=True)
class Snapshot:
    measured_at: float
    measurement: Measurement


@dataclass(frozen=True)
class Decision:
    action: Action
    reason: Reason | InvalidationReason


@dataclass(frozen=True)
class CheckSchedule:
    # how long a measured pass stands for the check
    interval: timedelta
    # what ends it earlier
    invalidate_rule: InvalidateRule

    def decide(
        self, previous: Snapshot | None, now: float, invalidated: InvalidationReason | None, reusable: bool
    ) -> Decision:
        # only a fresh measurement the check can publish on this cycle's context may stand for this run
        if previous is None:
            return Decision(Action.RUN, Reason.NOTHING_TO_REUSE)
        if now - previous.measured_at >= self.interval.total_seconds():
            return Decision(Action.RUN, Reason.INTERVAL_EXPIRED)
        if invalidated:
            return Decision(Action.RUN, invalidated)
        if not reusable:
            return Decision(Action.RUN, Reason.NOT_REUSABLE_THIS_CYCLE)
        return Decision(Action.SKIP, Reason.FRESH_SUCCESS)


def node_key(miner_hotkey: str, executor_uuid: str) -> str:
    return f"{miner_hotkey}:{executor_uuid}"


class NodeStates:
    # the scrape writes a node's state once a cycle, RentedThroughputCheck its network side; the check runner reads it
    def __init__(self) -> None:
        self.by_node: dict[str, NodeState] = {}

    def remember(self, node: str, *, gpu_uuids: str, port_setup: str, boot_id: str) -> None:
        self.by_node[node] = updated_node_state(
            self.by_node.get(node), gpu_uuids=gpu_uuids, port_setup=port_setup, boot_id=boot_id, now=time.time()
        )

    def set_rented_network_failed_at(self, node: str, failed_at: float) -> None:
        if node_state := self.by_node.get(node):
            self.by_node[node] = replace(node_state, rented_network_failed_at=failed_at)

    def forget(self, node: str) -> None:
        self.by_node.pop(node, None)


class SnapshotStore:
    # In process: no check waits on Redis. SnapshotBackup copies it to Redis between cycles for a restart.
    # A measurement is saved when its run ends, so the front holds about the oldest and expires first.
    def __init__(self, ttl: timedelta = SNAPSHOT_TTL):
        self.ttl_seconds = ttl.total_seconds()
        self.snapshots: dict[str, Snapshot] = {}
        self.node_states = NodeStates()

    def last_snapshot(self, key: str) -> Snapshot | None:
        return self.snapshots.get(key)

    def drop(self, key: str) -> None:
        self.snapshots.pop(key, None)

    def save(self, key: str, snapshot: Snapshot) -> None:
        self.snapshots.pop(key, None)
        self.snapshots[key] = snapshot
        expired_before = time.time() - self.ttl_seconds
        while self.snapshots:
            oldest = next(iter(self.snapshots))
            if self.snapshots[oldest].measured_at >= expired_before:
                return
            del self.snapshots[oldest]
