"""Replay proposed schedules after validation. Nothing here feeds the pipeline or its events."""

import asyncio
import logging
import time
from dataclasses import asdict, dataclass
from enum import StrEnum
from hashlib import sha256

import orjson
from core.log_message import _m
from services.matrix_validation_service import ProofTiming

from .checks.capability import CapabilityCheck
from .checks.port_connectivity import PortConnectivityCheck
from .checks.port_count import PortCountCheck
from .checks.rental_owner import rental_of_this_node
from .checks.verifyx import VerifyXCheck
from .messages import (
    CapabilityMessages,
    PortConnectivityMessages,
    PortCountMessages,
    VerifyXMessages,
)
from .models import ValidationEvent
from .pipeline import Context

logger = logging.getLogger(__name__)


class CheckName(StrEnum):
    PORTS = "ports"
    VERIFYX = "verifyx"
    ALL_CARDS = "matmul.all_cards"


class Outcome(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


class Reason(StrEnum):
    FIRST = "first"
    CHANGED = "changed"
    RETRY = "retry"
    EXPIRED = "expired"
    RENTAL = "rental"
    EXPRESS = "express"
    REUSE = "reuse"


@dataclass(frozen=True)
class Measurement:
    name: CheckName
    target: str
    outcome: Outcome
    elapsed_ms: int


@dataclass(frozen=True)
class Snapshot:
    target: str
    observed_at_ms: int
    scheduled_at_ms: int | None
    last_success_ms: int | None
    last_failure_ms: int | None
    outcome: Outcome


@dataclass(frozen=True)
class Schedule:
    interval_ms: int | None

    def reason(self, previous: Snapshot | None, target: str, now: int) -> Reason:
        if previous is None:
            return Reason.FIRST
        if previous.target != target:
            return Reason.CHANGED
        if previous.scheduled_at_ms is None:
            return Reason.RETRY
        if self.interval_ms is not None and now - previous.scheduled_at_ms >= self.interval_ms:
            return Reason.EXPIRED
        return Reason.REUSE


SCHEDULES = {
    CheckName.PORTS: Schedule(2 * 3600_000),
    CheckName.VERIFYX: Schedule(2 * 3600_000),
    CheckName.ALL_CARDS: Schedule(None),
}


def next_snapshot(previous: Snapshot | None, sample: Measurement, now: int, reason: Reason) -> Snapshot:
    # A real pass on a hypothetical skip must not keep sliding the proposed run date.
    if previous and previous.target != sample.target:
        previous = None
    success = previous.last_success_ms if previous else None
    failure = previous.last_failure_ms if previous else None
    scheduled = previous.scheduled_at_ms if previous and reason == Reason.REUSE else now
    return Snapshot(
        target=sample.target,
        observed_at_ms=now,
        scheduled_at_ms=scheduled if sample.outcome == Outcome.PASS else None,
        last_success_ms=now if sample.outcome == Outcome.PASS else success,
        last_failure_ms=now if sample.outcome == Outcome.FAIL else failure,
        outcome=sample.outcome,
    )


def fingerprint(*values: object) -> str:
    return sha256(orjson.dumps(values)).hexdigest()


def port_outcome(probe: ValidationEvent, count: ValidationEvent | None, ctx: Context) -> Outcome:
    if ctx.state.specs.get("port_verify_first_miss") or ctx.state.port_probe_connection_lost:
        return Outcome.UNKNOWN
    if probe.reason_code == PortConnectivityMessages.VERIFY_FAILED.reason:
        return Outcome.FAIL
    if count is None:
        return Outcome.UNKNOWN
    if count.reason_code == PortCountMessages.PORT_COUNT_RECORDED.reason and not count.what_we_saw.get("listing_hidden"):
        return Outcome.PASS
    return Outcome.FAIL


def port_measurement(ctx: Context, events: dict[str, ValidationEvent]) -> Measurement | None:
    probe = events.get(PortConnectivityCheck.check_id)
    if not probe or probe.reason_code not in (
        PortConnectivityMessages.VERIFY_OK.reason, PortConnectivityMessages.VERIFY_FAILED.reason
    ):
        return None
    target = fingerprint(
        PortConnectivityCheck._port_setup_fingerprint(ctx), ctx.state.gpu_count,
        ctx.state.supports_gpu_splitting, ctx.state.gpu_splitting_min_count,
    )
    outcome = port_outcome(probe, events.get(PortCountCheck.check_id), ctx)
    return Measurement(CheckName.PORTS, target, outcome, probe.context["execution_time_ms"])


def verifyx_measurement(ctx: Context, events: list[ValidationEvent]) -> Measurement | None:
    # The liumd consumer's duration does not include its remote run.
    readings = [event for event in events if event.check_id == VerifyXCheck.check_id]
    if not readings or ctx.state.liumd_verifyx is not None:
        return None
    verify = readings[-1]
    if verify.what_we_saw.get("cold_sample_retry") == "pending" or ctx.state.verifyx_cold_retry:
        outcome = Outcome.UNKNOWN
    elif verify.reason_code == VerifyXMessages.VERIFY_SUCCESS.reason:
        outcome = Outcome.PASS
    elif verify.reason_code.startswith("VERIFYX_FAILED"):
        outcome = Outcome.FAIL
    else:
        return None
    elapsed = sum(reading.context.get("execution_time_ms", 0) for reading in readings)
    return Measurement(CheckName.VERIFYX, fingerprint(ctx.executor.address, ctx.state.gpu_uuids), outcome, elapsed)


def proof_measurement(ctx: Context, proof: ProofTiming) -> Measurement | None:
    if proof.passed is None:
        return None
    gpu = ctx.state.specs["gpu"]
    cards = sorted((card.get("name") or "", card.get("uuid") or "") for card in gpu["details"])
    outcome = Outcome.PASS if proof.passed else Outcome.FAIL
    return Measurement(CheckName.ALL_CARDS, fingerprint(gpu["count"], cards), outcome, proof.elapsed_ms)


def elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 3)


# A delayed worker may not overwrite another pipeline's newer snapshot.
_SAVE = """
if (redis.call('GET', KEYS[1]) or '') ~= ARGV[1] then return 0 end
redis.call('SET', KEYS[1], ARGV[2], 'EX', 604800)
return 1
"""


class ScheduleObserver:
    def __init__(self):
        self.pending: set[asyncio.Task] = set()
        self.slots = asyncio.Semaphore(4)

    def submit(self, ctx: Context, events: list[ValidationEvent], proof: ProofTiming, started_ms: int) -> None:
        # Do not queue unbounded work or wait for Redis on an executor's deadline.
        if len(self.pending) >= 32:
            logger.warning("Check schedule observer saturated")
            return
        task = asyncio.create_task(self.record(ctx, events, proof, started_ms))
        self.pending.add(task)
        task.add_done_callback(self.pending.discard)

    async def record(self, ctx: Context, events: list[ValidationEvent], proof: ProofTiming, started_ms: int) -> None:
        started = time.perf_counter()
        try:
            async with asyncio.timeout(1), self.slots:
                report = await self.compare(ctx, events, proof, started_ms)
            if report:
                logger.info(_m("Validation schedule observation", extra={
                    "pipeline_id": ctx.pipeline_id, "executor_uuid": ctx.executor.uuid,
                    "job_batch_id": ctx.config.job_batch_id, "schedule_ms": elapsed_ms(started),
                    **report,
                }))
        except Exception as exc:
            logger.warning(_m("Check schedule observation failed", extra={"error_type": type(exc).__name__}))

    async def compare(self, ctx: Context, events: list[ValidationEvent], proof: ProofTiming, now: int) -> dict:
        # A rental may end without this node running a single monitored check while it is busy.
        rentals = ctx.state.rented_data
        if rentals is None or ctx.config.first_pass:
            return {}
        rental = rental_of_this_node(ctx)
        busy = ctx.rented or bool(rental and rental.pods) or bool(rentals.get_filler_container(ctx.executor.uuid))
        by_check = {event.check_id: event for event in events}
        capability = by_check.get(CapabilityCheck.check_id)
        invalidate = capability is not None and capability.reason_code != CapabilityMessages.VERIFY_OK.reason
        samples = [] if busy else [
            port_measurement(ctx, by_check), verifyx_measurement(ctx, events), proof_measurement(ctx, proof)
        ]
        if not any(samples) and not busy and not invalidate:
            return {}
        key = f"validator:schedule:v1:{ctx.miner_hotkey}:{ctx.executor.uuid}"
        redis = ctx.services.redis.redis
        started = time.perf_counter()
        raw = await redis.get(key)
        read_ms = elapsed_ms(started)
        stored = orjson.loads(raw) if raw else {}
        if stored.get("started_ms", 0) >= now:
            return {"stale": True}
        snapshots = {} if busy else stored.get("checks", {})
        override = Reason.RENTAL if stored.get("busy") else None
        if ctx.deadline_monotonic is not None:
            override = Reason.EXPRESS
        cycle = Cycle(now, override, invalidate)
        report = cycle.simulate(snapshots, samples)
        encoded = orjson.dumps({"started_ms": now, "busy": busy, "checks": snapshots})
        started = time.perf_counter()
        saved = await redis.eval(_SAVE, 1, key, raw or b"", encoded)
        return {
            "checks": report, "busy": busy, "saved": bool(saved), "snapshot_bytes": len(encoded),
            "read_ms": read_ms, "write_ms": elapsed_ms(started), "gpu_count": ctx.state.gpu_count,
        }


@dataclass(frozen=True)
class Cycle:
    started_ms: int
    override: Reason | None
    invalidate_proof: bool

    def simulate(self, snapshots: dict, samples: list[Measurement | None]) -> dict:
        # An unsuccessful primary requires another proof even if the full proof passed or was absent.
        report = {}
        for sample in filter(None, samples):
            saved = snapshots.get(sample.name)
            previous = Snapshot(**saved) if saved else None
            reason = self.override or SCHEDULES[sample.name].reason(previous, sample.target, self.started_ms)
            snapshot = next_snapshot(previous, sample, self.started_ms, reason)
            snapshots[sample.name.value] = asdict(snapshot)
            report[sample.name.value] = {
                "reason": reason, "actual": sample.outcome, "elapsed_ms": sample.elapsed_ms,
                "would_reuse": reason == Reason.REUSE,
                "would_miss_failure": reason == Reason.REUSE and sample.outcome == Outcome.FAIL,
            }
        if self.invalidate_proof and CheckName.ALL_CARDS in snapshots:
            snapshots[CheckName.ALL_CARDS]["scheduled_at_ms"] = None
        return report
