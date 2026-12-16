"""When a check's last measurement could stand in for the next run, and the in-process store that keeps it."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from typing import Any

from .pipeline import CheckResult, Context

# A node nobody validated for a week is gone; its snapshot is not kept.
SNAPSHOT_TTL = timedelta(days=7)


class Action(StrEnum):
    RUN = "run"
    SKIP = "skip"


class Reason(StrEnum):
    NEVER_CHECKED = "never_checked"
    PREVIOUSLY_FAILED = "previously_failed"
    NO_VERDICT = "no_verdict"
    NODE_CHANGED = "node_changed"
    INVALIDATED = "invalidated"
    INTERVAL_EXPIRED = "interval_expired"
    FRESH_SUCCESS = "fresh_success"
    BUSY = "busy"
    IN_PROGRESS = "in_progress"


class Status(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Snapshot:
    measured_at: float
    node_setup: tuple
    status: Status
    # the schedule's compared fields as this run measured them
    compared_values: dict[str, object]


@dataclass(frozen=True)
class DecisionInput:
    snapshot: Snapshot | None
    now: float
    node_setup: tuple
    invalidated_at: float


@dataclass(frozen=True)
class Decision:
    action: Action
    reason: Reason


@dataclass(frozen=True)
class CheckSchedule:
    # how long a measured pass stands for the check; None keeps it until the node changes or SNAPSHOT_TTL ends
    interval: timedelta | None = None
    # published state fields a reused pass would carry over unchanged
    compared_fields: tuple[str, ...] = ()
    # scheduled on the all-cards proof the check carries, not on its own pass; a single card has no proof
    judged_by_all_cards_proof: bool = False

    def applies_to(self, ctx: Context) -> bool:
        return not self.judged_by_all_cards_proof or (ctx.state.gpu_count or 0) > 1

    def status(self, result: CheckResult) -> Status:
        if self.judged_by_all_cards_proof:
            proof = result.all_cards
            if proof is None or not proof.per_card:
                return Status.UNKNOWN
            return Status.PASS if proof.passed else Status.FAIL
        if not result.measured:
            return Status.UNKNOWN
        return Status.PASS if result.passed else Status.FAIL

    def compared_values(self, result: CheckResult) -> dict[str, object]:
        state = result.updates.get("state")
        if state is None:
            return {}
        return {name: getattr(state, name) for name in self.compared_fields}

    def decide(self, decision_input: DecisionInput) -> Decision:
        # only a fresh pass measured on the same node setup, with nothing rented since, may stand for this run
        previous = decision_input.snapshot
        if previous is None:
            return Decision(Action.RUN, Reason.NEVER_CHECKED)
        if previous.status == Status.FAIL:
            return Decision(Action.RUN, Reason.PREVIOUSLY_FAILED)
        if previous.status == Status.UNKNOWN:
            return Decision(Action.RUN, Reason.NO_VERDICT)
        if previous.node_setup != decision_input.node_setup:
            return Decision(Action.RUN, Reason.NODE_CHANGED)
        if decision_input.invalidated_at > previous.measured_at:
            return Decision(Action.RUN, Reason.INVALIDATED)
        if self.interval and decision_input.now - previous.measured_at >= self.interval.total_seconds():
            return Decision(Action.RUN, Reason.INTERVAL_EXPIRED)
        return Decision(Action.SKIP, Reason.FRESH_SUCCESS)


class SnapshotStore:
    # In process for the observation phase: a restart only makes every check run as never measured.
    # Only a fresh measurement is saved, at the end, so the front holds the oldest and expires first.
    def __init__(self, ttl: timedelta = SNAPSHOT_TTL):
        self.ttl_seconds = ttl.total_seconds()
        self.snapshots: dict[str, Snapshot] = {}
        self.invalidations: dict[str, float] = {}
        self.held: set[str] = set()

    def invalidate(self, node: str) -> None:
        self.invalidations.pop(node, None)
        self.invalidations[node] = time.time()

    def invalidated_at(self, node: str) -> float:
        return self.invalidations.get(node, 0.0)

    def is_measuring(self, key: str) -> bool:
        return key in self.held

    @contextmanager
    def reserve(self, key: str) -> Iterator[Snapshot | None]:
        # Holds the key while it is measured and yields its last snapshot. A run that raises drops it.
        self.held.add(key)
        snapshot = self.snapshots.get(key)
        if snapshot and snapshot.measured_at < time.time() - self.ttl_seconds:
            snapshot = None
        try:
            yield snapshot
        except BaseException:
            self.snapshots.pop(key, None)
            raise
        finally:
            self.held.discard(key)

    def save(self, key: str, snapshot: Snapshot) -> None:
        self.snapshots.pop(key, None)
        self.snapshots[key] = snapshot
        expired_before = time.time() - self.ttl_seconds
        _drop_front_older_than(self.snapshots, expired_before, lambda saved: saved.measured_at)
        _drop_front_older_than(self.invalidations, expired_before, lambda invalidated_at: invalidated_at)


def _drop_front_older_than(entries: dict, cutoff: float, timestamp: Callable[[Any], float]) -> None:
    while entries:
        oldest = next(iter(entries))
        if timestamp(entries[oldest]) >= cutoff:
            return
        del entries[oldest]
