"""Scheduling policy and the single, versioned snapshot of a check."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import timedelta
from enum import StrEnum
from functools import cached_property
from typing import Any, Protocol

import orjson

from services.matrix_validation_service import AllCardsProbe

from .messages import MessageTemplate, render_message
from .pipeline import CheckResult, Context

# A node nobody validated for a week is gone; its snapshot is not kept.
SNAPSHOT_TTL = timedelta(days=7)
_RESTORED = MessageTemplate("Saved check result", "SAVED_CHECK_RESULT", "info", "validation", "")


class Action(StrEnum):
    RUN = "run"
    SKIP = "skip"


class Reason(StrEnum):
    NEVER_CHECKED = "never_checked"
    PREVIOUSLY_FAILED = "previously_failed"
    NO_VERDICT = "no_verdict"
    CONFIGURATION_CHANGED = "configuration_changed"
    INTERVAL_EXPIRED = "interval_expired"
    INVALIDATED = "invalidated"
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
    configuration: str
    status: Status
    last_success_at: float | None
    last_failure_at: float | None
    updates: dict[str, Any]

    @classmethod
    def from_result(cls, inputs: DecisionInput, status: Status, updates: dict[str, Any]) -> Snapshot:
        previous = inputs.snapshot
        now = inputs.now
        return cls(
            measured_at=now,
            configuration=inputs.configuration,
            status=status,
            last_success_at=now if status == Status.PASS else (previous and previous.last_success_at),
            last_failure_at=now if status == Status.FAIL else (previous and previous.last_failure_at),
            updates=updates,
        )

    def restore(self, ctx: Context, check_id: str) -> CheckResult:
        # Rebuild only the declared outputs on this run's context. Never replay log context or commands.
        event = render_message(_RESTORED, ctx=ctx, check_id=check_id, what={"measured_at": self.measured_at})
        if "all_cards" in self.updates:
            proof = AllCardsProbe(**self.updates["all_cards"])
            return CheckResult(passed=self.status == Status.PASS, event=event, all_cards=proof)
        fields = dict(self.updates["state"])
        if "verified_port_pairs" in fields:
            fields["verified_port_pairs"] = [tuple(pair) for pair in fields["verified_port_pairs"]]
        specs = {**ctx.state.specs, **self.updates["specs"]}
        if "network" in self.updates["specs"]:
            specs["network"] = {**(ctx.state.specs.get("network") or {}), **specs["network"]}
        state = replace(ctx.state, **fields, specs=specs)
        return CheckResult(passed=self.status == Status.PASS, event=event, updates={"state": state})


@dataclass(frozen=True)
class DecisionInput:
    snapshot: Snapshot | None
    now: float
    configuration: str
    invalidated_at: float


@dataclass(frozen=True)
class Decision:
    action: Action
    reason: Reason


class Rule(Protocol):
    def evaluate(self, decision_input: DecisionInput) -> Reason | None: ...


class NeverChecked:
    def evaluate(self, decision_input: DecisionInput) -> Reason | None:
        if decision_input.snapshot is None:
            return Reason.NEVER_CHECKED
        return None


class PreviousOutcome:
    def evaluate(self, decision_input: DecisionInput) -> Reason | None:
        previous = decision_input.snapshot
        if previous and previous.status == Status.FAIL:
            return Reason.PREVIOUSLY_FAILED
        if previous and previous.status == Status.UNKNOWN:
            return Reason.NO_VERDICT
        return None


class ConfigurationChanged:
    def evaluate(self, decision_input: DecisionInput) -> Reason | None:
        previous = decision_input.snapshot
        if previous and previous.configuration != decision_input.configuration:
            return Reason.CONFIGURATION_CHANGED
        return None


class Invalidated:
    def evaluate(self, decision_input: DecisionInput) -> Reason | None:
        previous = decision_input.snapshot
        if previous and decision_input.invalidated_at > previous.measured_at:
            return Reason.INVALIDATED
        return None


@dataclass(frozen=True)
class IntervalExpired:
    interval: timedelta

    def evaluate(self, decision_input: DecisionInput) -> Reason | None:
        previous = decision_input.snapshot
        if previous and decision_input.now - previous.measured_at >= self.interval.total_seconds():
            return Reason.INTERVAL_EXPIRED
        return None


@dataclass(frozen=True, kw_only=True)
class CheckSchedule(ABC):
    interval: timedelta | None = None
    extra_rules: tuple[Rule, ...] = ()
    state_fields: tuple[str, ...] = ()
    spec_keys: tuple[str, ...] = ()
    network_keys: tuple[str, ...] = ()
    measurement_id: str | None = None

    @abstractmethod
    def configuration(self, ctx: Context) -> tuple | None: ...

    @abstractmethod
    def status(self, ctx: Context, result: CheckResult) -> Status: ...

    def updates(self, measured: CheckResult) -> dict[str, Any]:
        # A measured False is evidence even when the scrape also said False.
        if measured.all_cards is not None:
            return {"all_cards": measured.all_cards}
        state = measured.updates["state"]
        selected = {name: getattr(state, name) for name in self.state_fields}
        specs = {key: state.specs[key] for key in self.spec_keys}
        if self.network_keys:
            network = state.specs["network"]
            specs["network"] = {key: network[key] for key in self.network_keys if key in network}
        return {"state": selected, "specs": specs}

    @cached_property
    def rules(self) -> tuple[Rule, ...]:
        rules = (
            NeverChecked(),
            PreviousOutcome(),
            ConfigurationChanged(),
            Invalidated(),
            *self.extra_rules,
        )
        return (*rules, IntervalExpired(self.interval)) if self.interval else rules

    def decide(self, decision_input: DecisionInput) -> Decision:
        for rule in self.rules:
            if reason := rule.evaluate(decision_input):
                return Decision(Action.RUN, reason)
        return Decision(Action.SKIP, Reason.FRESH_SUCCESS)


@dataclass(frozen=True)
class Reservation:
    key: str
    previous: Snapshot | None
    invalidated_at: float


class SnapshotStore:
    # In process for the observation phase: a restart only makes every check run as never measured.
    # Only a fresh measurement is saved, at the end, so the front holds the oldest and expires first.
    def __init__(self, ttl: timedelta = SNAPSHOT_TTL):
        self.ttl_seconds = ttl.total_seconds()
        self.snapshots: dict[str, tuple[float, bytes]] = {}
        self.invalidated_at: dict[str, float] = {}
        self.held: set[str] = set()

    def invalidate(self, node: str) -> None:
        self.invalidated_at.pop(node, None)
        self.invalidated_at[node] = time.time()

    @contextmanager
    def reserve(self, key: str, node: str, invalidated_at: float) -> Iterator[Reservation | None]:
        # None while another run measures the key. A run that raises drops the snapshot it held.
        if key in self.held:
            yield None
            return
        self.held.add(key)
        measured_at, encoded = self.snapshots.get(key, (0.0, b""))
        if measured_at < time.time() - self.ttl_seconds:
            encoded = b""
        try:
            yield Reservation(key, _parse_snapshot(encoded), max(invalidated_at, self.invalidated_at.get(node, 0.0)))
        except BaseException:
            self.snapshots.pop(key, None)
            raise
        finally:
            self.held.discard(key)

    def save(self, reservation: Reservation, snapshot: Snapshot) -> None:
        self.snapshots.pop(reservation.key, None)
        self.snapshots[reservation.key] = (snapshot.measured_at, orjson.dumps(snapshot))
        expired_before = time.time() - self.ttl_seconds
        _drop_front_older_than(self.snapshots, expired_before, lambda entry: entry[0])
        _drop_front_older_than(self.invalidated_at, expired_before, lambda invalidated_at: invalidated_at)


def _drop_front_older_than(entries: dict, cutoff: float, timestamp: Callable[[Any], float]) -> None:
    while entries:
        oldest = next(iter(entries))
        if timestamp(entries[oldest]) >= cutoff:
            return
        del entries[oldest]


def _parse_snapshot(encoded: bytes) -> Snapshot | None:
    if not encoded:
        return None
    fields = orjson.loads(encoded)
    fields["status"] = Status(fields["status"])
    return Snapshot(**fields)
