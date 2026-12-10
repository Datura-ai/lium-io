"""The network collection-parity domain: `liumd collect network` against the cycle's own facts.

Log-only, sampled, off by default (`LIUMD_NETWORK_SHADOW_ENABLED`). The scrape has already
written `ctx.state.specs`; on a sampled cycle this check calls `liumd collect network` on the
same SSH channel with a signed intent and records one JSON line per compared field with `match`,
`different`, `missing_old` or `missing_new`. It never scores, never emits a failure event and
never changes a verdict.

The old path carries three network facts: the egress address the scrape's probe container saw
(`specs.egress_ip`), the RDMA ports (`specs.infiniband_ports`) and the `specs.network` block,
which holds VerifyX speed readings only. The first two are compared field by field. A private
local address cannot equal the public one a NATed host's probe container saw, so that comparison
is recorded as `uncollected`: the read-only collector names the local source, not the observed
public address, and reproducing the latter needs a container.

Everything the old document does not carry (interfaces, routes, resolvers, the egress device) is
logged with `scope="new"` and `missing_old`; those become parity fields when a check consumes the
snapshot. Port link state and rate are `live`: they can change between two reads seconds apart.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from services.executor_api_client import (
    COLLECT_DOMAIN_NETWORK,
    DETAIL_MAX_CHARS,
    LiumdUnavailable,
    build_collect_intent,
    executor_deadline_s,
)
from services.liumd_exec_client import LiumdCollectClient, LiumdCollectSnapshot, LiumdRefusal

from core.config import settings
from core.utils import _m, get_extra_info

from ..messages import LiumdNetworkMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context

logger = logging.getLogger(__name__)

SHADOW_EVENT = "liumd_network_shadow"
PARITY = "parity"
NEW = "new"
LIVE = "live"
UNCOLLECTED = "uncollected"
SCOPES = (PARITY, NEW, LIVE, UNCOLLECTED)
# Values are capped like every other peer-controlled string on this path.
VALUE_MAX_CHARS = 300
LIST_MAX_ITEMS = 64
# The port fields the scrape carries and a second read reproduces; identity fields first.
IB_PORT_FIELDS = (
    "node_guid",
    "sys_image_guid",
    "link_layer",
    "rate",
    "lid",
    "sm_lid",
    "pkey",
    "gids",
    "driver",
)
# Link state and negotiated rate move between two reads of the same host.
IB_LIVE_FIELDS = ("state", "phys_state")
EGRESS_NOTE = (
    "the scrape's egress is the public address a probe container saw; this read names the "
    "local source address of a kernel route lookup"
)
NETWORK_BLOCK_NOTE = "the scrape's network block carries live speed readings, not host facts"


@dataclass(frozen=True)
class FieldComparison:
    """One field's old value, the snapshot's value, and how they compare."""

    field: str
    old: Any
    new: Any
    status: str
    scope: str = PARITY
    note: str | None = None


def _missing(value: Any, *, allow_empty: bool) -> bool:
    if value is None:
        return True
    return isinstance(value, str) and value == "" and not allow_empty


def _compare(
    field: str,
    old: Any,
    new: Any,
    *,
    scope: str = PARITY,
    allow_empty: bool = False,
    normalise=None,
    note: str | None = None,
) -> FieldComparison:
    if _missing(old, allow_empty=allow_empty):
        return FieldComparison(field, old, new, "missing_old", scope, note)
    if _missing(new, allow_empty=allow_empty):
        return FieldComparison(field, old, new, "missing_new", scope, note)
    if normalise is not None:
        old = normalise(old)
        new = normalise(new)
    return FieldComparison(field, old, new, "match" if old == new else "different", scope, note)


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _rows(value: Any) -> list[dict[str, Any]]:
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def _interface_addresses(interface: dict[str, Any]) -> list[str]:
    addresses = []
    for address in _rows(interface.get("addresses")):
        prefix = address.get("prefix_len")
        addresses.append(f"{address.get('family')} {address.get('address')}/{prefix}")
    return sorted(addresses)


def _port_key(port: dict[str, Any]) -> tuple[str, str]:
    return str(port.get("device")), str(port.get("port"))


def _ports_by_key(value: Any) -> dict[tuple[str, str], dict[str, Any]]:
    ports: dict[tuple[str, str], dict[str, Any]] = {}
    for port in _rows(value):
        if port.get("device") is not None and port.get("port") is not None:
            ports[_port_key(port)] = port
    return ports


def _interface_parity(interfaces: list[dict[str, Any]]) -> list[FieldComparison]:
    comparisons: list[FieldComparison] = []
    named = [interface for interface in interfaces if interface.get("name")]
    comparisons.append(
        FieldComparison(
            "interfaces.names",
            None,
            sorted(str(interface["name"]) for interface in named),
            "missing_old",
            NEW,
        )
    )
    for interface in sorted(named, key=lambda row: str(row["name"])):
        prefix = f"interfaces.{interface['name']}"
        for field in (
            "mac_address",
            "mtu",
            "operstate",
            "speed_mbps",
            "duplex",
            "flags",
        ):
            comparisons.append(
                _compare(f"{prefix}.{field}", None, interface.get(field), scope=NEW)
            )
        comparisons.append(
            FieldComparison(
                f"{prefix}.addresses",
                None,
                _interface_addresses(interface),
                "missing_old",
                NEW,
            )
        )
    return comparisons


def _route_parity(routes: dict[str, Any]) -> list[FieldComparison]:
    comparisons: list[FieldComparison] = []
    for family in ("ipv4", "ipv6"):
        default = _dict(routes.get(f"default_{family}"))
        prefix = f"routes.default_{family}"
        for field in ("gateway", "device", "metric"):
            comparisons.append(
                _compare(f"{prefix}.{field}", None, default.get(field), scope=NEW)
            )
        comparisons.append(
            FieldComparison(
                f"routes.{family}.count",
                None,
                len(_rows(routes.get(family))),
                "missing_old",
                NEW,
            )
        )
    return comparisons


def _dns_parity(dns: dict[str, Any]) -> list[FieldComparison]:
    comparisons: list[FieldComparison] = []
    for field in ("nameservers", "search", "domain", "options"):
        comparisons.append(_compare(f"dns.{field}", None, dns.get(field), scope=NEW))
    comparisons.append(_compare("dns.error", None, dns.get("error"), scope=NEW))
    return comparisons


def _egress_parity(egress: dict[str, Any], specs: dict[str, Any]) -> list[FieldComparison]:
    public_ip = egress.get("public_ip")
    if public_ip:
        comparison = _compare("specs.egress_ip", specs.get("egress_ip"), public_ip)
    elif egress.get("is_private") is True:
        comparison = _compare(
            "specs.egress_ip",
            specs.get("egress_ip"),
            egress.get("local_address"),
            scope=UNCOLLECTED,
            note=EGRESS_NOTE,
        )
    else:
        comparison = _compare(
            "specs.egress_ip", specs.get("egress_ip"), egress.get("local_address")
        )
    return [
        comparison,
        _compare("egress.public_ip", None, public_ip, scope=NEW),
        _compare("egress.is_private", None, egress.get("is_private"), scope=NEW),
        _compare("egress.device", None, egress.get("device"), scope=NEW),
        _compare("egress.destination", None, egress.get("destination"), scope=NEW),
    ]


def _infiniband_parity(
    infiniband: dict[str, Any], specs: dict[str, Any]
) -> list[FieldComparison]:
    comparisons: list[FieldComparison] = []
    old_ports = _ports_by_key(specs.get("infiniband_ports"))
    new_ports = _ports_by_key(infiniband.get("ports"))
    for key in sorted(set(old_ports) | set(new_ports)):
        old = old_ports.get(key)
        new = new_ports.get(key)
        prefix = f"infiniband.ports.{key[0]}.{key[1]}"
        if old is None:
            found = new or {}
            for field in (*IB_PORT_FIELDS, *IB_LIVE_FIELDS):
                comparisons.append(
                    FieldComparison(
                        f"{prefix}.{field}", None, found.get(field), "missing_old", NEW
                    )
                )
            continue
        if new is None:
            for field in (*IB_PORT_FIELDS, *IB_LIVE_FIELDS):
                comparisons.append(
                    FieldComparison(f"{prefix}.{field}", old.get(field), None, "missing_new")
                )
            continue
        for field in IB_PORT_FIELDS:
            comparisons.append(_compare(f"{prefix}.{field}", old.get(field), new.get(field)))
        for field in IB_LIVE_FIELDS:
            comparisons.append(
                _compare(f"{prefix}.{field}", old.get(field), new.get(field), scope=LIVE)
            )
    comparisons.append(
        _compare("infiniband.error", None, infiniband.get("error"), scope=NEW)
    )
    return comparisons


def compare_network_snapshot(
    snapshot: dict[str, Any], *, specs: dict[str, Any]
) -> list[FieldComparison]:
    """Every compared field, in a stable order: parity first, then the new and live facts."""
    interfaces = _rows(snapshot.get("interfaces"))
    routes = _dict(snapshot.get("routes"))
    dns = _dict(snapshot.get("dns"))
    egress = _dict(snapshot.get("egress"))
    infiniband = _dict(snapshot.get("infiniband"))
    network = _dict(specs.get("network"))

    comparisons: list[FieldComparison] = [
        _compare("hostname", None, snapshot.get("hostname"), scope=NEW),
        _compare("domain", None, snapshot.get("domain"), scope=NEW),
    ]
    comparisons.extend(_infiniband_parity(infiniband, specs))
    comparisons.extend(_egress_parity(egress, specs))
    comparisons.extend(_interface_parity(interfaces))
    comparisons.extend(_route_parity(routes))
    comparisons.extend(_dns_parity(dns))
    for key in sorted(network):
        comparisons.append(
            FieldComparison(
                f"specs.network.{key}", network[key], None, "missing_new", LIVE, NETWORK_BLOCK_NOTE
            )
        )
    return comparisons


def _capped(value: Any) -> Any:
    """A JSON-safe value for the log line; peer text capped like every other field."""
    if isinstance(value, str):
        return value[:VALUE_MAX_CHARS]
    if isinstance(value, list):
        return [_capped(item) for item in value[:LIST_MAX_ITEMS]]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:VALUE_MAX_CHARS]


def default_client(ctx: Context, timeout_s: float) -> LiumdCollectClient:
    return LiumdCollectClient(ctx.config.validator_keypair, timeout_s=timeout_s)


class LiumdNetworkShadowCheck:
    """One sampled `liumd collect network`, compared field by field, logged only."""

    check_id = "host.observe.liumd_network_shadow"
    replays_after_session_drop = True
    fatal = False

    def __init__(self, client_factory=None):
        self._client_factory = client_factory or default_client

    async def run(self, ctx: Context) -> CheckResult:
        try:
            due = await self._due(ctx)
        except Exception as exc:  # noqa: BLE001 — a cadence read drops the sample, never the node
            return self._skipped(ctx, f"cadence_error: {type(exc).__name__}: {exc}")
        if not due:
            return self._skipped(ctx, "not a sampled cycle")
        specs = ctx.state.specs
        if not isinstance(specs, dict) or not specs:
            return self._skipped(ctx, "no scraped specs this cycle")
        if ctx.config.validator_keypair is None:
            return self._skipped(ctx, "no validator key to sign the intent")
        if ctx.ssh is None:
            return self._skipped(ctx, "no SSH channel")

        budget = float(settings.LIUMD_NETWORK_SHADOW_TIMEOUT_SECONDS)
        intent = build_collect_intent(
            executor_uuid=ctx.executor.uuid,
            miner_hotkey=ctx.miner_hotkey,
            domain=COLLECT_DOMAIN_NETWORK,
            deadline_s=executor_deadline_s(int(budget)),
        )
        try:
            answer = await self._client_factory(ctx, budget).collect_network(ctx.ssh, intent)
        except LiumdUnavailable as exc:
            logger.warning(
                _m(
                    "liumd network snapshot unavailable",
                    extra=get_extra_info(
                        {
                            **ctx.default_extra,
                            "reason": exc.reason,
                            "detail": exc.detail[:DETAIL_MAX_CHARS],
                        }
                    ),
                )
            )
            return self._skipped(ctx, f"unavailable: {exc.reason}")
        except Exception as exc:  # noqa: BLE001 — the sample must never fail the node
            return self._skipped(ctx, f"error: {type(exc).__name__}: {exc}")
        if isinstance(answer, LiumdRefusal):
            return self._skipped(ctx, f"refused: {answer.error}")
        if not isinstance(answer, LiumdCollectSnapshot):
            return self._skipped(ctx, f"unexpected answer: {type(answer).__name__}")
        snapshot = answer.snapshot
        comparisons = compare_network_snapshot(snapshot, specs=specs)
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
        parity_bad = counts[PARITY]["different"] + counts[PARITY]["missing_new"]
        event = render_message(
            Msg.SHADOW,
            ctx=ctx,
            check_id=self.check_id,
            what={
                "delivery": "liumd_collect_network",
                "round_trip_ms": answer.round_trip_ms,
                "parity_fields": counts[PARITY]["total"],
                "parity_mismatches": parity_bad,
                "new_fields": counts[NEW]["total"],
                "live_fields": counts[LIVE]["total"],
                "uncollected_fields": counts[UNCOLLECTED]["total"],
            },
        )
        return CheckResult(passed=True, event=event)

    async def _due(self, ctx: Context) -> bool:
        every = max(1, int(settings.LIUMD_NETWORK_SHADOW_EVERY_N_CYCLES))
        key = f"liumd_network_shadow_cycle:{ctx.executor.uuid}"
        counter = await ctx.services.redis.incr(key, ex=7 * 24 * 3600)
        return counter % every == 0

    def _log_comparison(self, ctx: Context, nonce: str, comparison: FieldComparison) -> None:
        line = {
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
        }
        if comparison.note:
            line["note"] = comparison.note[:VALUE_MAX_CHARS]
        logger.info(json.dumps(line, separators=(",", ":"), sort_keys=True))

    @staticmethod
    def _counts(comparisons: list[FieldComparison]) -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = {
            scope: {"total": 0, "match": 0, "different": 0, "missing_old": 0, "missing_new": 0}
            for scope in SCOPES
        }
        for comparison in comparisons:
            bucket = counts[comparison.scope]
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
