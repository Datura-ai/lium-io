"""Scheduling policy and the single, versioned snapshot of a check."""

from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import timedelta
from enum import StrEnum
from functools import cached_property
from typing import Any, Protocol
from uuid import uuid4

import orjson
from redis.asyncio import Redis

from .messages import MessageTemplate, render_message
from .pipeline import CheckResult, Context

logger = logging.getLogger(__name__)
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
    UNAVAILABLE = "unavailable"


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
    def from_result(
        cls,
        inputs: DecisionInput,
        schedule: CheckSchedule,
        measured: CheckResult,
        verdict: CheckResult,
    ) -> Snapshot:
        previous = inputs.snapshot
        now = inputs.now
        status = schedule.status(measured, verdict)
        return cls(
            measured_at=now,
            configuration=inputs.configuration,
            status=status,
            last_success_at=now if status == Status.PASS else (previous and previous.last_success_at),
            last_failure_at=now if status == Status.FAIL else (previous and previous.last_failure_at),
            updates=schedule.updates(measured) if status == Status.PASS else {},
        )

    def restore(self, ctx: Context, check_id: str) -> CheckResult:
        # Rebuild only the declared outputs on this run's context. Never replay log context or commands.
        event = render_message(_RESTORED, ctx=ctx, check_id=check_id, what={"measured_at": self.measured_at})
        if "all_cards" in self.updates:
            return CheckResult(passed=self.status == Status.PASS, event=event, all_cards=self.updates["all_cards"])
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
    verdict_check_id: str | None = None
    measurement_id: str | None = None

    @abstractmethod
    def configuration(self, ctx: Context) -> tuple | None: ...

    @abstractmethod
    def status(self, measured: CheckResult, verdict: CheckResult) -> Status: ...

    def cached_status(self, ctx: Context, cached: CheckResult) -> Status:
        return Status.PASS if cached.passed else Status.FAIL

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

    def snapshot_to_save(
        self, inputs: DecisionInput, actual: Snapshot, verdict: CheckResult, decision: Decision
    ) -> Snapshot:
        if decision.action == Action.SKIP and inputs.snapshot:
            return inputs.snapshot
        return actual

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


# Take the previous snapshot out of circulation until the owner commits. A crash
# cannot resurrect a prior pass, and an expired owner cannot overwrite its successor.
_RESERVE = """
if not redis.call('set', KEYS[2], ARGV[1], 'NX', 'EX', 900) then return nil end
local previous = redis.call('get', KEYS[1])
redis.call('del', KEYS[1])
return {previous or '', redis.call('get', KEYS[3]) or '0', redis.call('get', KEYS[4]) or '0'}
"""
_COMMIT = """
if redis.call('get', KEYS[2]) ~= ARGV[1] then return 0 end
if ARGV[2] ~= '' then redis.call('set', KEYS[1], ARGV[2], 'EXAT', ARGV[3]) end
redis.call('del', KEYS[2])
return 1
"""


@dataclass(frozen=True)
class Reservation:
    key: str
    token: str
    previous: Snapshot | None
    invalidated_at: float


class SnapshotStore:
    def __init__(self, redis: Redis):
        self.redis = redis

    async def invalidate(self, node: str) -> None:
        async with asyncio.timeout(0.1):
            await self.redis.set(node + ":invalidated", time.time(), ex=604800)

    @asynccontextmanager
    async def reserve(self, key: str, node: str, create_key: str) -> AsyncIterator[Reservation | None]:
        # Redis may own the token even when the read reply never arrives.
        token = uuid4().hex
        try:
            yield await self._read(key, node, create_key, token)
        except BaseException:
            try:
                await self.commit(Reservation(key, token, None, 0), None)
            except Exception:
                logger.warning("Schedule reservation cleanup failed")
            raise

    async def _read(self, key: str, node: str, create_key: str, token: str) -> Reservation | None:
        async with asyncio.timeout(0.1):
            stored = await self.redis.eval(_RESERVE, 4, key, key + ":owner", node + ":invalidated", create_key, token)
        if stored is None:
            return None
        raw, rental, created = stored
        previous = None
        if raw:
            fields = orjson.loads(raw)
            fields["status"] = Status(fields["status"])
            previous = Snapshot(**fields)
        return Reservation(key, token, previous, max(float(rental), float(created)))

    async def commit(self, reservation: Reservation, snapshot: Snapshot | None) -> bool:
        key = reservation.key
        encoded = orjson.dumps(snapshot) if snapshot else b""
        expires_at = int(snapshot.measured_at) + 7 * 86400 if snapshot else 0
        async with asyncio.timeout(0.1):
            saved = await self.redis.eval(_COMMIT, 2, key, key + ":owner", reservation.token, encoded, expires_at)
        return bool(saved)
