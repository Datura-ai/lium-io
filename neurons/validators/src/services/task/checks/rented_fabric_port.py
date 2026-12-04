"""RENTED_FABRIC_PORT_DOWN — a rented node lost a fabric port (InfiniBand, RoCE, EFA) it had ACTIVE.

A cluster rental's nodes talk over their fabric ports. A port that drops (cable, switch, driver) leaves the node
rented and its GPUs fine, so no GPU check fires, but the cluster's collective traffic stalls or falls back to TCP,
and nobody is told. The scrape already reads every port each cycle (`infiniband_ports`, MachineSpecScrapeCheck).

Per rented executor a Redis mark `rented_fabric_port:<executor_uuid>` keeps the ports seen ACTIVE while the
rental runs (`active`) and the pods told the current fault (`told`, pod id -> the down ports told). A port in
`active` that is not ACTIVE now, or is gone from the scrape, is down. Each rented pod is posted
`POST /internal/pods/{pod_id}/fabric-port` with `state=down` once per set of down ports, and `state=recovered`
once every port is back; the backend decides whom to tell (a cluster member's renter, and Lium). A backend that
is down, older (404) or answers `notify_failed` is no answer: the next cycle posts again. A scrape that could not
read the ports gives no verdict. The mark goes when the node is no longer rented, so the next rental starts from
its own ports. A dry run judges and logs only. Non-fatal; never changes the score.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

import redis.exceptions

from core.config import settings
from core.utils import _m, get_extra_info

from ..messages import RentedFabricPortMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .rented_gpu_drop import _RENTED_POD_STATUSES

logger = logging.getLogger(__name__)

RENTED_FABRIC_PORT_KEY_PREFIX = "rented_fabric_port"
# a rental outlives no week of silence: a mark left by a validator that stopped goes on its own
MARK_TTL_SECONDS = 7 * 24 * 3600
_REDIS_ERRORS: tuple[type[BaseException], ...] = (redis.exceptions.RedisError, OSError)
# provider-reported: bound what goes into the event and the POST
MAX_PORTS = 32
_RETRY_DELIVERY = "notify_failed"


def port_key(port: dict) -> str:
    return f"{str(port.get('device') or '')[:64]}/{str(port.get('port') or '')[:8]}"


def is_active(port: dict) -> bool:
    # same reading as roce_link_probe._is_active: sysfs gives "4: ACTIVE"
    return str(port.get("state") or "").split(":")[-1].strip().upper() == "ACTIVE"


def down_ports(baseline: list[str], ports: list[dict]) -> list[dict]:
    """Every baseline port not ACTIVE now: its scraped row, or a `gone` row when the scrape lost it."""
    by_key = {port_key(port): port for port in ports if isinstance(port, dict)}
    down = []
    for key in sorted(baseline):
        port = by_key.get(key)
        if port is None:
            device, _, number = key.rpartition("/")
            down.append({"device": device, "port": number, "state": "gone"})
        elif not is_active(port):
            down.append({
                name: str(port.get(name) or "")[:64]
                for name in ("device", "port", "link_layer", "state", "phys_state", "driver")
            })
    return down[:MAX_PORTS]


class RentedFabricPortCheck:
    check_id = "network.validate.rented_fabric_port"
    replays_after_session_drop = False
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        rented_data = ctx.state.rented_data
        rented_executor = rented_data.executors.get(ctx.executor.uuid) if rented_data else None
        # The executor UUID is miner-reported: a rental held under another miner's hotkey is not this node's.
        if rented_executor is not None and rented_executor.miner_hotkey != ctx.miner_hotkey:
            rented_executor = None
        pods = [pod for pod in (rented_executor.pods if rented_executor else []) if pod.status in _RENTED_POD_STATUSES]
        key = f"{RENTED_FABRIC_PORT_KEY_PREFIX}:{ctx.executor.uuid}"
        if not pods:
            if not settings.DRY_RUN:
                await self._redis(ctx, "delete", key)
            return CheckResult(passed=True, event=render_message(Msg.NOT_RENTED, ctx=ctx, check_id=self.check_id))

        specs = ctx.state.specs or {}
        ports = specs.get("infiniband_ports")
        if specs.get("infiniband_scrape_error") or not isinstance(ports, list):
            return CheckResult(passed=True, event=render_message(Msg.UNREAD, ctx=ctx, check_id=self.check_id))

        stored = None if settings.DRY_RUN else await self._redis(ctx, "get", key)
        mark = _load(stored)
        active_now = {port_key(port) for port in ports if isinstance(port, dict) and is_active(port)}
        baseline = sorted(set(mark["active"]) | active_now)[:MAX_PORTS]
        down = down_ports(baseline, ports)
        down_keys = [key_ for key_ in baseline if key_ not in active_now]
        now = datetime.now(UTC).isoformat()
        since = (mark["since"] or now) if down else None
        told: dict[str, list[str]] = {
            pod_id: keys for pod_id, keys in mark["told"].items() if any(pod.pod_id == pod_id for pod in pods)
        }

        outcomes: list[dict[str, Any]] = []
        if not settings.DRY_RUN:
            for pod in pods:
                if down and told.get(pod.pod_id) == down_keys:
                    continue
                if not down and pod.pod_id not in told:
                    continue
                answer = await self._post(
                    ctx, pod.pod_id, "down" if down else "recovered", down, baseline, since or mark["since"], now
                )
                answered = answer is not None and answer.delivery != _RETRY_DELIVERY
                outcomes.append({"pod_id": pod.pod_id, "answered": answered})
                if answered:
                    if down:
                        told[pod.pod_id] = down_keys
                    else:
                        told.pop(pod.pod_id)
            # the fault's start stays until every pod was told the recovery
            new_mark = {"active": baseline, "since": since or (mark["since"] if told else None), "told": told}
            if new_mark != mark:
                await self._redis(ctx, "set", key, json.dumps(new_mark))

        what = {"executor_uuid": ctx.executor.uuid, "active_ports": baseline, "down_ports": down, "pods": outcomes}
        if down:
            logger.warning(_m("RENTED_FABRIC_PORT_DOWN", extra=get_extra_info({**ctx.default_extra, **what})))
            return CheckResult(passed=True, event=render_message(Msg.DOWN, ctx=ctx, check_id=self.check_id, what=what))
        return CheckResult(passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what=what))

    async def _post(self, ctx: Context, pod_id: str, state: str, down: list[dict], baseline: list[str], since, now):
        try:
            return await ctx.services.backend.report_rented_fabric_port(
                pod_id,
                state=state,
                executor_id=ctx.executor.uuid,
                down_ports=down,
                active_port_count=len(baseline) - len(down),
                since=since or now,
                observed_at=now,
            )
        except Exception as e:  # a backend that is down is no answer: the next cycle posts again
            logger.info(_m("RENTED_FABRIC_PORT_POST_FAILED", extra={**ctx.default_extra, "pod_id": pod_id, "error": str(e)}))
            return None

    async def _redis(self, ctx: Context, op: str, key: str, value: str | None = None):
        # never fatal: a Redis outage only delays the post to a later cycle
        try:
            if op == "set":
                return await ctx.services.redis.set(key, value, ex=MARK_TTL_SECONDS)
            return await getattr(ctx.services.redis, op)(key)
        except _REDIS_ERRORS as e:
            logger.info(_m("RENTED_FABRIC_PORT_REDIS_UNAVAILABLE", extra={**ctx.default_extra, "op": op, "error": str(e)}))
            return None


def _load(raw) -> dict[str, Any]:
    try:
        data = json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    active = data.get("active")
    told = data.get("told")
    return {
        "active": [k for k in active if isinstance(k, str)] if isinstance(active, list) else [],
        "since": data.get("since") if isinstance(data.get("since"), str) else None,
        "told": {
            str(pod_id): keys for pod_id, keys in told.items() if isinstance(keys, list)
        } if isinstance(told, dict) else {},
    }
