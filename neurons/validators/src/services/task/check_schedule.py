"""Scheduling policy and the single, versioned snapshot of a check."""

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from functools import cached_property
from typing import Any, Protocol
from uuid import uuid4

import orjson
from redis.asyncio import Redis

logger = logging.getLogger(__name__)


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
class CheckSchedule:
    interval: timedelta | None = None
    extra_rules: tuple[Rule, ...] = ()
    state_fields: tuple[str, ...] = ()
    spec_keys: tuple[str, ...] = ()
    network_keys: tuple[str, ...] = ()
    verdict_check_id: str | None = None
    measurement_id: str | None = None

    @cached_property
    def rules(self) -> tuple[Rule, ...]:
        rules = (NeverChecked(), PreviousOutcome(), ConfigurationChanged(), Invalidated(), *self.extra_rules)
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

    async def reserve(self, key: str, node: str, create_key: str) -> Reservation | None:
        # The server can have acquired the lease even if its reply never arrives.
        token = uuid4().hex
        try:
            return await self._read(key, node, create_key, token)
        except BaseException:
            await self.release(Reservation(key, token, None, 0))
            raise

    async def release(self, reservation: Reservation | None) -> None:
        if reservation is None:
            return
        try:
            await self.commit(reservation, None)
        except Exception:
            logger.warning("Schedule reservation cleanup failed")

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
            saved = await self.redis.eval(
                _COMMIT, 2, key, key + ":owner", reservation.token, encoded, expires_at
            )
        return bool(saved)
