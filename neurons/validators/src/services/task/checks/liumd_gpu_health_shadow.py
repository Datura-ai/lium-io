"""The GPU health collection-parity domain: `liumd collect gpu-health` against the NVML-only read.

Log-only, sampled, off by default (`LIUMD_GPU_HEALTH_SHADOW_ENABLED`). `GpuMemoryHealthCheck`
already read the cards over SSH and wrote `ctx.state.memory_health`; on a sampled cycle this
check calls `liumd collect gpu-health` on the same SSH channel and records one JSON line per
compared field with `match`, `different`, `missing_old` or `missing_new`. It never scores, never
emits a failure event and never changes a verdict.

Static health counters are the parity set: identity, the volatile uncorrected ECC count, remapped
rows, the NVML recovery action, the boot id and the kernel log's Xid lines. The rest of the static
block (ECC modes, corrected counts, the aggregate uncorrected count) and the live readings
(temperature, power, utilization, PCIe, NVLink) are recorded with `scope="new"` and
`missing_old`: the old report does not carry them, so they are evidence for the next consumer,
not parity. `xid_faults` is baseline-relative (the validator's stored last-judged kernel time), so
it is logged as the old path's derived judgement and never compared.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from services.executor_api_client import (
    COLLECT_DOMAIN_GPU_HEALTH,
    LiumdUnavailable,
    build_collect_intent,
    executor_deadline_s,
)
from services.liumd_exec_client import LiumdCollectClient, LiumdGpuHealthSnapshot

from core.config import settings

from ..messages import LiumdGpuHealthMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context

logger = logging.getLogger(__name__)

SHADOW_EVENT = "liumd_gpu_health_shadow"
PARITY = "parity"
NEW = "new"
# Values are capped like every other peer-controlled string on this path.
VALUE_MAX_CHARS = 300
LIST_MAX_ITEMS = 64
# `lium.collect/1` accepts a deadline in 5..=600 s; the client timeout is the intent deadline plus
# the transport margin, so the intent stays inside the executor's own bound.
COLLECT_DEADLINE_MAX_SECONDS = 600


@dataclass(frozen=True)
class FieldComparison:
    """One field's old value, the snapshot's value, and how they compare."""

    field: str
    old: Any
    new: Any
    status: str
    scope: str = PARITY


def _missing(value: Any) -> bool:
    return value is None or value == ""


def _as_int(value: Any) -> Any:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return value


def _as_ts(value: Any) -> Any:
    try:
        return round(float(value), 6)
    except (TypeError, ValueError):
        return value


def _remapped_rows(value: Any) -> Any:
    """`(corrected, uncorrected, pending, failure)` from the old list or the new object; None when
    the side does not carry a complete row."""
    if isinstance(value, dict):
        rows = [
            value.get("corrected"),
            value.get("uncorrected"),
            value.get("pending"),
            value.get("failure"),
        ]
    elif isinstance(value, (list, tuple)):
        rows = list(value)
    else:
        return None
    if len(rows) < 4 or any(row is None for row in rows[:4]):
        return None
    return [_as_int(rows[0]), _as_int(rows[1]), bool(rows[2]), bool(rows[3])]


def _compare(
    field: str,
    old: Any,
    new: Any,
    *,
    scope: str = PARITY,
    normalise=None,
) -> FieldComparison:
    if _missing(old):
        return FieldComparison(field, old, new, "missing_old", scope)
    if _missing(new):
        return FieldComparison(field, old, new, "missing_new", scope)
    if normalise is not None:
        old = normalise(old)
        new = normalise(new)
        if old is None or new is None:
            return FieldComparison(
                field, old, new, "missing_old" if old is None else "missing_new", scope
            )
    return FieldComparison(field, old, new, "match" if old == new else "different", scope)


def _gpus_by_key(rows: Any) -> dict[str, dict[str, Any]]:
    """One row per card, keyed by UUID; a card without one is keyed by its index so it is still
    compared rather than dropped."""
    keyed: dict[str, dict[str, Any]] = {}
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        uuid = row.get("uuid")
        key = str(uuid) if uuid else f"index-{row.get('index')}"
        keyed.setdefault(key, row)
    return keyed


def _new_xid_lines(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    kernel = snapshot.get("kernel") if isinstance(snapshot.get("kernel"), dict) else {}
    lines = kernel.get("xid_lines")
    return [line for line in lines if isinstance(line, dict)] if isinstance(lines, list) else []


def compare_gpu_health(
    snapshot: dict[str, Any], *, report: dict[str, Any]
) -> list[FieldComparison]:
    """Every compared field, in a stable order: parity fields first, then the new-only ones."""
    comparisons: list[FieldComparison] = []
    nvml = report.get("nvml") if isinstance(report.get("nvml"), dict) else {}
    old_by_key = _gpus_by_key(nvml.get("gpus"))
    snapshot_gpus = snapshot.get("gpus") if isinstance(snapshot.get("gpus"), list) else []
    new_by_key = _gpus_by_key(snapshot_gpus)

    for key, old in old_by_key.items():
        new = new_by_key.get(key)
        field = f"gpu.{key}"
        if new is None:
            for name, old_key in (
                ("index", "index"),
                ("uuid", "uuid"),
                ("pci_bus_id", "pci_bus_id"),
                ("ecc_uncorrected_volatile", "ecc_uncorrected"),
                ("remapped_rows", "remapped_rows"),
                ("recovery_action", "recovery_action"),
            ):
                comparisons.append(
                    FieldComparison(f"{field}.{name}", old.get(old_key), None, "missing_new")
                )
            continue
        comparisons.extend(_card_comparisons(field, old, new))
    for key, new in new_by_key.items():
        if key in old_by_key:
            continue
        empty: dict[str, Any] = {}
        comparisons.extend(_card_comparisons(f"gpu.{key}", empty, new))

    kernel = snapshot.get("kernel") if isinstance(snapshot.get("kernel"), dict) else {}
    old_xid = report.get("xid") if isinstance(report.get("xid"), dict) else {}
    lines = _new_xid_lines(snapshot)
    available = kernel.get("error") is None if kernel else None
    comparisons.extend(
        [
            _compare("kernel.boot_id", report.get("boot_id"), kernel.get("boot_id")),
            _compare("xid.available", old_xid.get("available"), available),
            _compare(
                "xid.count",
                old_xid.get("count"),
                len(lines) if available else None,
                normalise=_as_int,
            ),
            _compare(
                "xid.last_ts",
                old_xid.get("last_ts"),
                (lines[-1].get("timestamp_s") if lines else 0.0) if available else None,
                normalise=_as_ts,
            ),
        ]
    )
    return comparisons


def _card_comparisons(
    field: str, old: dict[str, Any], new: dict[str, Any]
) -> list[FieldComparison]:
    ecc = new.get("ecc") if isinstance(new.get("ecc"), dict) else {}
    live = new.get("utilization") if isinstance(new.get("utilization"), dict) else {}
    pcie = new.get("pcie") if isinstance(new.get("pcie"), dict) else {}
    comparisons = [
        _compare(f"{field}.index", old.get("index"), new.get("index"), normalise=_as_int),
        _compare(f"{field}.uuid", old.get("uuid"), new.get("uuid")),
        _compare(f"{field}.pci_bus_id", old.get("pci_bus_id"), new.get("pci_bus")),
        _compare(
            f"{field}.ecc_uncorrected_volatile",
            old.get("ecc_uncorrected"),
            ecc.get("uncorrected_volatile"),
            normalise=_as_int,
        ),
        _compare(
            f"{field}.remapped_rows",
            old.get("remapped_rows"),
            new.get("remapped_rows"),
            normalise=_remapped_rows,
        ),
        _compare(
            f"{field}.recovery_action",
            old.get("recovery_action"),
            new.get("recovery_action"),
            normalise=_as_int,
        ),
    ]
    comparisons.extend(
        [
            _compare(f"{field}.ecc_mode_current", None, ecc.get("mode_current"), scope=NEW),
            _compare(f"{field}.ecc_mode_pending", None, ecc.get("mode_pending"), scope=NEW),
            _compare(
                f"{field}.ecc_corrected_volatile",
                None,
                ecc.get("corrected_volatile"),
                scope=NEW,
            ),
            _compare(
                f"{field}.ecc_corrected_aggregate",
                None,
                ecc.get("corrected_aggregate"),
                scope=NEW,
            ),
            _compare(
                f"{field}.ecc_uncorrected_aggregate",
                None,
                ecc.get("uncorrected_aggregate"),
                scope=NEW,
            ),
            _compare(f"{field}.temperature_c", None, new.get("temperature_c"), scope=NEW),
            _compare(
                f"{field}.clocks_event_reasons",
                None,
                new.get("clocks_event_reasons"),
                scope=NEW,
            ),
            _compare(f"{field}.power_draw_w", None, new.get("power_draw_w"), scope=NEW),
            _compare(f"{field}.power_limit_w", None, new.get("power_limit_w"), scope=NEW),
            _compare(f"{field}.utilization_gpu_percent", None, live.get("gpu_percent"), scope=NEW),
            _compare(
                f"{field}.utilization_memory_percent",
                None,
                live.get("memory_percent"),
                scope=NEW,
            ),
            _compare(f"{field}.pcie_link_width", None, pcie.get("link_width"), scope=NEW),
            _compare(f"{field}.pcie_link_speed", None, pcie.get("link_speed"), scope=NEW),
            _compare(
                f"{field}.nvlink_active_links",
                None,
                new.get("nvlink_active_links"),
                scope=NEW,
            ),
        ]
    )
    return comparisons


def _capped(value: Any) -> Any:
    """A JSON-safe value for the log line; peer text capped like every other field."""
    if isinstance(value, str):
        return value[:VALUE_MAX_CHARS]
    if isinstance(value, list):
        return value[:LIST_MAX_ITEMS]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:VALUE_MAX_CHARS]


def _collect_client(ctx: Context, timeout_s: float) -> LiumdCollectClient:
    return LiumdCollectClient(ctx.config.validator_keypair, timeout_s=timeout_s)


class LiumdGpuHealthShadowCheck:
    """One sampled `liumd collect gpu-health`, compared field by field, logged only."""

    check_id = "executor.liumd_gpu_health_shadow"
    replays_after_session_drop = True
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        try:
            due = await self._due(ctx)
        except Exception as exc:  # noqa: BLE001 — a cadence read drops the sample, never the node
            return self._skipped(ctx, f"cadence_error: {type(exc).__name__}: {exc}")
        if not due:
            return self._skipped(ctx, "not a sampled cycle")
        read = ctx.state.memory_health
        report = read.report if read is not None and isinstance(read.report, dict) else {}
        if not report:
            return self._skipped(ctx, "no NVML read this cycle")
        collected = ctx.state.gpu_health_snapshot
        if isinstance(collected, dict) and isinstance(collected.get("snapshot"), dict):
            snapshot = collected["snapshot"]
            nonce = str(collected.get("nonce") or "")
            build_sha = str(collected.get("build_sha") or "")
            round_trip_ms = int(collected.get("round_trip_ms") or 0)
        else:
            if ctx.config.validator_keypair is None:
                return self._skipped(ctx, "no validator key")
            timeout_s = float(settings.LIUMD_GPU_HEALTH_TIMEOUT_SECONDS)
            intent = build_collect_intent(
                executor_uuid=ctx.executor.uuid,
                miner_hotkey=ctx.miner_hotkey,
                domain=COLLECT_DOMAIN_GPU_HEALTH,
                deadline_s=min(COLLECT_DEADLINE_MAX_SECONDS, executor_deadline_s(int(timeout_s))),
            )
            try:
                answer = await _collect_client(ctx, timeout_s).collect_gpu_health(ctx.ssh, intent)
            except LiumdUnavailable as exc:
                return self._skipped(ctx, f"unavailable: {exc.reason}: {exc.detail}")
            except Exception as exc:  # noqa: BLE001 — the sample is optional; never fail the cycle
                return self._skipped(ctx, f"failed: {type(exc).__name__}: {exc}")
            if not isinstance(answer, LiumdGpuHealthSnapshot):
                return self._skipped(ctx, f"refused: {answer.error}: {answer.detail}")
            snapshot, nonce = answer.snapshot, answer.nonce
            build_sha, round_trip_ms = answer.build_sha, answer.round_trip_ms
        comparisons = compare_gpu_health(snapshot, report=report)
        for comparison in comparisons:
            self._log_comparison(ctx, nonce, comparison)
        counts = self._counts(comparisons)
        logger.info(
            json.dumps(
                {
                    "event": SHADOW_EVENT,
                    "check_id": self.check_id,
                    "executor_uuid": ctx.executor.uuid,
                    "miner_hotkey": ctx.miner_hotkey,
                    "nonce": nonce,
                    "build_sha": build_sha,
                    "round_trip_ms": round_trip_ms,
                    "summary": counts,
                    # baseline-relative, so recorded rather than compared
                    "derived_old": {
                        "xid_faults": _capped(report.get("xid_faults") or []),
                        "card_faults": _capped(report.get("card_faults") or []),
                    },
                },
                separators=(",", ":"),
                sort_keys=True,
            )
        )
        parity_bad = counts[PARITY]["different"] + counts[PARITY]["missing_new"]
        event = render_message(
            Msg.SHADOW,
            ctx=ctx,
            check_id=self.check_id,
            what={
                "delivery": "liumd_collect_gpu_health",
                "round_trip_ms": round_trip_ms,
                "parity_fields": counts[PARITY]["total"],
                "parity_mismatches": parity_bad,
                "new_fields": counts[NEW]["total"],
                "new_missing_old": counts[NEW]["missing_old"],
            },
        )
        return CheckResult(passed=True, event=event)

    async def _due(self, ctx: Context) -> bool:
        every = max(1, int(settings.LIUMD_GPU_HEALTH_SHADOW_EVERY_N_CYCLES))
        key = f"liumd_gpu_health_shadow_cycle:{ctx.executor.uuid}"
        counter = await ctx.services.redis.incr(key, ex=7 * 24 * 3600)
        return counter % every == 0

    def _log_comparison(self, ctx: Context, nonce: str, comparison: FieldComparison) -> None:
        logger.info(
            json.dumps(
                {
                    "event": SHADOW_EVENT,
                    "check_id": self.check_id,
                    "executor_uuid": ctx.executor.uuid,
                    "miner_hotkey": ctx.miner_hotkey,
                    "nonce": nonce,
                    "field": comparison.field,
                    "scope": comparison.scope,
                    "status": comparison.status,
                    "old": _capped(comparison.old),
                    "new": _capped(comparison.new),
                },
                separators=(",", ":"),
                sort_keys=True,
            )
        )

    @staticmethod
    def _counts(comparisons: list[FieldComparison]) -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = {
            scope: {"total": 0, "match": 0, "different": 0, "missing_old": 0, "missing_new": 0}
            for scope in (PARITY, NEW)
        }
        for comparison in comparisons:
            bucket = counts.setdefault(
                comparison.scope,
                {"total": 0, "match": 0, "different": 0, "missing_old": 0, "missing_new": 0},
            )
            bucket["total"] += 1
            bucket[comparison.status] += 1
        return counts

    def _skipped(self, ctx: Context, reason: str) -> CheckResult:
        event = render_message(
            Msg.SKIPPED,
            ctx=ctx,
            check_id=self.check_id,
            what={"reason": reason[:VALUE_MAX_CHARS]},
        )
        return CheckResult(passed=True, event=event)
