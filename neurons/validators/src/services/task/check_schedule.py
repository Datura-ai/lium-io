"""When a check's last measurement could stand in for the next run, and the in-process store that keeps it."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from typing import Any

# A node nobody validated for a week is gone; its snapshot is not kept.
SNAPSHOT_TTL = timedelta(days=7)


class Action(StrEnum):
    RUN = "run"
    SKIP = "skip"


class Reason(StrEnum):
    NOTHING_TO_REUSE = "nothing_to_reuse"
    NOT_REUSABLE_THIS_CYCLE = "not_reusable_this_cycle"
    INVALIDATED = "invalidated"
    INTERVAL_EXPIRED = "interval_expired"
    FRESH_SUCCESS = "fresh_success"
    BUSY = "busy"
    IN_PROGRESS = "in_progress"


@dataclass(frozen=True)
class Measurement:
    """What a check's pass keeps for a later cycle to publish in place of a live run; each check declares its own."""


@dataclass(frozen=True)
class Snapshot:
    measured_at: float
    measurement: Measurement


@dataclass(frozen=True)
class DecisionInput:
    snapshot: Snapshot | None
    now: float
    invalidated_at: float
    # the check can publish the snapshot's measurement on this cycle's context
    reusable: bool


@dataclass(frozen=True)
class Decision:
    action: Action
    reason: Reason


@dataclass(frozen=True)
class CheckSchedule:
    # how long a measured pass stands for the check
    interval: timedelta

    def decide(self, decision_input: DecisionInput) -> Decision:
        # only a fresh measurement, with nothing rented since, may stand for this run
        previous = decision_input.snapshot
        if previous is None:
            return Decision(Action.RUN, Reason.NOTHING_TO_REUSE)
        if decision_input.invalidated_at > previous.measured_at:
            return Decision(Action.RUN, Reason.INVALIDATED)
        if decision_input.now - previous.measured_at >= self.interval.total_seconds():
            return Decision(Action.RUN, Reason.INTERVAL_EXPIRED)
        if not decision_input.reusable:
            return Decision(Action.RUN, Reason.NOT_REUSABLE_THIS_CYCLE)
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

    def drop(self, key: str) -> None:
        self.snapshots.pop(key, None)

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
