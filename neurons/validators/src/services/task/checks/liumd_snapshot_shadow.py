"""The first collection-parity domain: `liumd collect host` against the cycle's own specs.

Log-only, sampled, off by default (`LIUMD_SNAPSHOT_SHADOW_ENABLED`). The SSH scrape has already
decided and written `ctx.state`; this check runs after it, calls `liumd collect host` on the same
SSH channel, and records one JSON line per compared field with `match`, `different`,
`missing_old` or `missing_new`. It never scores, never emits a failure event and never changes a
verdict.

Only static facts are in the parity set: identity and capacity, not live load. A free-memory or
GPU-utilization reading taken minutes later cannot match its earlier scrape, and comparing it
would only make a real collector difference harder to see. Fields the old path does not carry at
all (DMI, serials, SSH host keys, NVML's own version) are logged with `scope="new"` and
`missing_old`; they become parity fields when their old checks consume the snapshot.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from services.executor_api_client import (
    COLLECT_DOMAIN_HOST,
    DETAIL_MAX_CHARS,
    LiumdUnavailable,
    build_collect_intent,
)
from services.gpu_spec_table import classify_gpu_model
from services.liumd_exec_client import LiumdCollectClient, LiumdRefusal

from core.config import settings
from core.utils import _m, get_extra_info

from ..messages import LiumdSnapshotMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context

logger = logging.getLogger(__name__)

SHADOW_EVENT = "liumd_snapshot_shadow"
PARITY = "parity"
NEW = "new"

# Live readings are not in the parity set; these are the only GPU detail fields compared.
GPU_PARITY_FIELDS = ("name", "capacity", "pci", "minor")
# Values are capped like every other peer-controlled string on this path.
VALUE_MAX_CHARS = 300
LIST_MAX_ITEMS = 64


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
        return int(round(float(value)))
    except (TypeError, ValueError):
        return value


def _as_kb_bytes(value: Any) -> Any:
    try:
        return int(round(float(value) * 1024))
    except (TypeError, ValueError):
        return value


def _as_bytes_to_kb(value: Any) -> Any:
    try:
        return float(value) / 1024
    except (TypeError, ValueError):
        return value


def _as_sorted(value: Any) -> Any:
    return sorted(value) if isinstance(value, list) else value


def _compare(
    field: str,
    old: Any,
    new: Any,
    *,
    scope: str = PARITY,
    normalise=None,
    normalise_new=None,
) -> FieldComparison:
    if _missing(old):
        return FieldComparison(field, old, new, "missing_old", scope)
    if _missing(new):
        return FieldComparison(field, old, new, "missing_new", scope)
    if normalise is not None:
        old = normalise(old)
        new = normalise(new)
    if normalise_new is not None:
        new = normalise_new(new)
    return FieldComparison(field, old, new, "match" if old == new else "different", scope)


def _identity_cards(gpu_identity: Any) -> dict[str, dict[str, Any]]:
    cards = gpu_identity.get("cards") if isinstance(gpu_identity, dict) else None
    return {
        str(card.get("uuid")): card
        for card in cards or []
        if isinstance(card, dict) and card.get("uuid")
    }


def _proc_uuids(gpu_identity: Any) -> list[str] | None:
    cards = gpu_identity.get("cards") if isinstance(gpu_identity, dict) else None
    if not isinstance(cards, list):
        return None
    uuids = []
    for card in cards:
        sources = card.get("sources") if isinstance(card, dict) else None
        proc = sources.get("proc") if isinstance(sources, dict) else None
        uuid = proc.get("uuid") if isinstance(proc, dict) else None
        if isinstance(uuid, str) and uuid:
            uuids.append(uuid)
    return uuids or None


def compare_host_snapshot(
    snapshot: dict[str, Any],
    *,
    specs: dict[str, Any],
    gpu_details: list[dict[str, Any]],
    gpu_uuids: str | None,
    gpu_count: int | None,
    gpu_identity: Any = None,
) -> list[FieldComparison]:
    """Every compared field, in a stable order: parity fields first, then the new-only ones."""
    comparisons: list[FieldComparison] = []
    gpu_info = specs.get("gpu") if isinstance(specs.get("gpu"), dict) else {}
    cpu_info = specs.get("cpu") if isinstance(specs.get("cpu"), dict) else {}
    ram_info = specs.get("ram") if isinstance(specs.get("ram"), dict) else {}
    disk_info = specs.get("hard_disk") if isinstance(specs.get("hard_disk"), dict) else {}

    snapshot_cpu = snapshot.get("cpu") if isinstance(snapshot.get("cpu"), dict) else {}
    snapshot_memory = snapshot.get("memory") if isinstance(snapshot.get("memory"), dict) else {}
    disks = snapshot.get("disks") if isinstance(snapshot.get("disks"), list) else []
    root_disk = disks[0] if disks and isinstance(disks[0], dict) else {}
    snapshot_os = snapshot.get("os") if isinstance(snapshot.get("os"), dict) else {}
    snapshot_drivers = snapshot.get("drivers") if isinstance(snapshot.get("drivers"), dict) else {}
    snapshot_tdx = snapshot.get("tdx") if isinstance(snapshot.get("tdx"), dict) else {}
    snapshot_gpus = snapshot.get("gpus") if isinstance(snapshot.get("gpus"), list) else []
    snapshot_gpus = [gpu for gpu in snapshot_gpus if isinstance(gpu, dict)]

    new_uuids = [str(gpu.get("uuid")) for gpu in snapshot_gpus if gpu.get("uuid")]
    comparisons.append(_compare("gpu_count", gpu_count, len(snapshot_gpus), normalise=_as_int))
    comparisons.append(
        _compare(
            "gpu_uuids",
            gpu_uuids,
            ",".join(new_uuids) if new_uuids else None,
        )
    )

    old_by_uuid = {
        str(card.get("uuid")): card
        for card in gpu_details
        if isinstance(card, dict) and card.get("uuid")
    }
    identity_by_uuid = _identity_cards(gpu_identity)
    new_by_uuid = {str(gpu.get("uuid")): gpu for gpu in snapshot_gpus if gpu.get("uuid")}
    for uuid, old in old_by_uuid.items():
        new = new_by_uuid.get(uuid)
        field = f"gpu_details.{uuid}"
        identity = identity_by_uuid.get(uuid) or {}
        if new is None:
            for name in GPU_PARITY_FIELDS:
                comparisons.append(
                    FieldComparison(f"{field}.{name}", old.get(name), None, "missing_new")
                )
            continue
        comparisons.append(
            _compare(
                f"{field}.name",
                old.get("name"),
                classify_gpu_model(new.get("model"), new.get("vram_mb")),
            )
        )
        comparisons.append(
            _compare(
                f"{field}.capacity",
                old.get("capacity"),
                new.get("vram_mb"),
                normalise=_as_int,
            )
        )
        comparisons.append(_compare(f"{field}.pci", identity.get("pci"), new.get("pci_bus")))
        comparisons.append(
            _compare(
                f"{field}.minor",
                identity.get("minor"),
                new.get("minor"),
                normalise=_as_int,
            )
        )
    for uuid, new in new_by_uuid.items():
        if uuid in old_by_uuid:
            continue
        comparisons.append(
            _compare(
                f"gpu_details.{uuid}.name",
                None,
                classify_gpu_model(new.get("model"), new.get("vram_mb")),
            )
        )
        comparisons.append(
            _compare(
                f"gpu_details.{uuid}.capacity",
                None,
                new.get("vram_mb"),
                normalise=_as_int,
            )
        )

    comparisons.extend(
        [
            _compare("specs.cpu.model", cpu_info.get("model"), snapshot_cpu.get("model")),
            _compare(
                "specs.cpu.count",
                cpu_info.get("count"),
                snapshot_cpu.get("threads"),
                normalise=_as_int,
            ),
            _compare(
                "specs.ram.total",
                ram_info.get("total"),
                snapshot_memory.get("total_bytes"),
                normalise=_as_kb_bytes,
                normalise_new=_as_bytes_to_kb,
            ),
            _compare(
                "specs.hard_disk.total",
                disk_info.get("total"),
                root_disk.get("total_bytes"),
                normalise=_as_kb_bytes,
                normalise_new=_as_bytes_to_kb,
            ),
            _compare("specs.os", specs.get("os"), snapshot_os.get("description")),
            _compare("specs.kernel", specs.get("kernel"), snapshot_os.get("kernel")),
            _compare("specs.machine_arch", specs.get("machine_arch"), snapshot_os.get("arch")),
            _compare("specs.gpu.driver", gpu_info.get("driver"), snapshot_drivers.get("nvidia")),
            _compare(
                "specs.gpu.cuda_driver",
                gpu_info.get("cuda_driver"),
                snapshot_drivers.get("cuda_driver"),
                normalise=_as_int,
            ),
            _compare(
                "specs.tdx_host_supported",
                specs.get("tdx_host_supported"),
                snapshot_tdx.get("cpu_supported"),
                normalise=bool,
            ),
            _compare(
                "kernel_gpu_view.uuids",
                _proc_uuids(gpu_identity),
                snapshot.get("kernel_gpu_view", {}).get("uuids")
                if isinstance(snapshot.get("kernel_gpu_view"), dict)
                else None,
                normalise=_as_sorted,
            ),
        ]
    )

    dmi = snapshot.get("dmi") if isinstance(snapshot.get("dmi"), dict) else {}
    old_dmi = specs.get("dmi") if isinstance(specs.get("dmi"), dict) else {}
    for attribute in (
        "sys_vendor",
        "product_name",
        "product_uuid",
        "board_serial",
        "bios_version",
    ):
        comparisons.append(
            _compare(f"dmi.{attribute}", old_dmi.get(attribute), dmi.get(attribute), scope=NEW)
        )
    comparisons.append(
        _compare(
            "nvml.version",
            None,
            (snapshot.get("nvml") or {}).get("version"),
            scope=NEW,
        )
    )
    ssh_keys = snapshot.get("ssh_host_keys")
    comparisons.append(
        _compare(
            "ssh_host_keys.count",
            None,
            len(ssh_keys) if isinstance(ssh_keys, list) else None,
            scope=NEW,
        )
    )
    for uuid, new in new_by_uuid.items():
        comparisons.append(
            _compare(f"gpu_details.{uuid}.serial", None, new.get("serial"), scope=NEW)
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


class LiumdSnapshotShadowCheck:
    """One sampled `liumd collect host`, compared field by field, logged only."""

    check_id = "executor.liumd_snapshot_shadow"
    replays_after_session_drop = True
    fatal = False

    def __init__(self, client_factory=None):
        self._client_factory = client_factory or self._default_client

    @staticmethod
    def _default_client(ctx: Context, timeout_s: float) -> LiumdCollectClient:
        return LiumdCollectClient(ctx.config.validator_keypair, timeout_s=timeout_s)

    async def run(self, ctx: Context) -> CheckResult:
        if ctx.config.validator_keypair is None:
            return self._skipped(ctx, "no validator key to sign the intent")
        try:
            due = await self._due(ctx)
        except Exception as exc:  # noqa: BLE001 — a cadence read drops the sample, never the node
            return self._skipped(ctx, f"cadence_error: {type(exc).__name__}: {exc}")
        if not due:
            return self._skipped(ctx, "not a sampled cycle")
        budget = float(settings.LIUMD_SNAPSHOT_TIMEOUT_SECONDS)
        intent = build_collect_intent(
            executor_uuid=ctx.executor.uuid,
            miner_hotkey=ctx.miner_hotkey,
            domain=COLLECT_DOMAIN_HOST,
            deadline_s=max(5, min(600, int(budget) - 30)),
        )
        try:
            answer = await self._client_factory(ctx, budget).collect_host(ctx.ssh, intent)
        except LiumdUnavailable as exc:
            return self._unavailable(ctx, exc.reason, exc.detail)
        except Exception as exc:  # noqa: BLE001 — the sample must never fail the cycle
            return self._unavailable(ctx, "internal_error", f"{type(exc).__name__}: {exc}")
        if isinstance(answer, LiumdRefusal):
            return self._unavailable(ctx, answer.error or "refused", answer.detail)

        comparisons = compare_host_snapshot(
            answer.snapshot,
            specs=ctx.state.specs,
            gpu_details=ctx.state.gpu_details,
            gpu_uuids=ctx.state.gpu_uuids,
            gpu_count=ctx.state.gpu_count,
            gpu_identity=ctx.state.gpu_identity,
        )
        for comparison in comparisons:
            self._log_comparison(ctx, answer.nonce, comparison)
        counts = self._counts(comparisons)
        logger.info(
            json.dumps(
                {
                    "event": SHADOW_EVENT,
                    "check_id": self.check_id,
                    "executor_uuid": ctx.executor.uuid,
                    "miner_hotkey": ctx.miner_hotkey,
                    "nonce": answer.nonce,
                    "build_sha": answer.build_sha,
                    "round_trip_ms": answer.round_trip_ms,
                    "summary": counts,
                },
                separators=(",", ":"),
                sort_keys=True,
            )
        )
        parity_bad = counts["parity"]["different"] + counts["parity"]["missing_new"]
        event = render_message(
            Msg.SHADOW,
            ctx=ctx,
            check_id=self.check_id,
            what={
                "delivery": "liumd_collect",
                "round_trip_ms": answer.round_trip_ms,
                "parity_fields": counts["parity"]["total"],
                "parity_mismatches": parity_bad,
                "new_fields": counts["new"]["total"],
                "new_missing_old": counts["new"]["missing_old"],
            },
        )
        return CheckResult(passed=True, event=event)

    async def _due(self, ctx: Context) -> bool:
        every = max(1, int(settings.LIUMD_SNAPSHOT_SHADOW_EVERY_N_CYCLES))
        key = f"liumd_snapshot_shadow_cycle:{ctx.executor.uuid}"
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
            bucket = counts[comparison.scope]
            bucket["total"] += 1
            bucket[comparison.status] += 1
        return counts

    def _unavailable(self, ctx: Context, reason: str, detail: str) -> CheckResult:
        logger.info(
            json.dumps(
                {
                    "event": SHADOW_EVENT,
                    "check_id": self.check_id,
                    "executor_uuid": ctx.executor.uuid,
                    "miner_hotkey": ctx.miner_hotkey,
                    "status": "unavailable",
                    "reason": reason,
                    "detail": (detail or "")[:DETAIL_MAX_CHARS],
                },
                separators=(",", ":"),
                sort_keys=True,
            )
        )
        logger.warning(
            _m(
                "liumd collect host shadow unavailable",
                extra=get_extra_info(
                    {
                        **ctx.default_extra,
                        "reason": reason,
                        "detail": (detail or "")[:DETAIL_MAX_CHARS],
                    }
                ),
            )
        )
        return self._skipped(ctx, reason)

    def _skipped(self, ctx: Context, reason: str) -> CheckResult:
        event = render_message(
            Msg.SKIPPED,
            ctx=ctx,
            check_id=self.check_id,
            what={"reason": reason[:VALUE_MAX_CHARS]},
        )
        return CheckResult(passed=True, event=event)
