"""RENTED_FABRIC_PORT_DOWN — a rented node lost a fabric port (InfiniBand, RoCE, EFA) it had ACTIVE.

A cluster rental's nodes talk over their fabric ports. A port that drops (cable, switch, driver) leaves the node
rented and its GPUs fine, so no GPU check fires, but the cluster's collective traffic stalls or falls back to TCP,
and nobody is told. The scrape already reads every port each cycle (`infiniband_ports`, MachineSpecScrapeCheck).

Per rented executor a Redis mark `rented_fabric_port:<executor_uuid>` (FabricMark) keeps the rental's pods, the
ports seen ACTIVE while it runs (`active_port_keys`), when the current fault started (`since`) and the pods posted
the fault (`notified_down_ports_by_pod`, pod id -> the down ports the backend answered for). A port in
`active_port_keys` that is not ACTIVE now, or is gone from the scrape, is down; a scrape that lists no device at all
loses every port. A port whose state could not be read is neither down nor back (one already posted down stays down
until it reads ACTIVE), and the Redis mark unread gives no verdict. Each rented pod is posted `POST /internal/pods/{pod_id}/fabric-port` with `state=down` once per
set of down ports, and `state=recovered` once every port is back; the backend decides whom to tell (a cluster
member's renter, and Lium). A backend that is down, older (404) or answers `notify_failed` is no answer: the next
cycle posts the fault again. A pod enters `notified_down_ports_by_pod` before its first `down` post, answered or
not, since the backend may have recorded the fault (and alerted Lium) without an answer reaching us: so a port that
comes back before the retry is still posted its recovery, which clears that record. Any other scrape error gives no
verdict. A mark none of whose pods is still rented belongs to an earlier rental and is dropped, so a new rental
starts from its own ports. A dry run reads the mark and judges, but writes and posts nothing. Non-fatal; never
changes the score.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime

import redis.exceptions
from pydantic import BaseModel, ValidationError
from protocol.vc_protocol.compute_requests import FabricPort, RentedFabricPortResponse, RentedPod
from services.roce_link_probe import is_active

from core.config import settings
from core.utils import _m, get_extra_info

from ..messages import RentedFabricPortMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .rented_gpu_drop import RENTED_POD_STATUSES

logger = logging.getLogger(__name__)

RENTED_FABRIC_PORT_KEY_PREFIX = "rented_fabric_port"
# a rental outlives no week of silence: a mark left by a validator that stopped goes on its own
MARK_TTL_SECONDS = 7 * 24 * 3600
_REDIS_ERRORS: tuple[type[BaseException], ...] = (redis.exceptions.RedisError, OSError)
# provider-reported: bound what goes into the event and the POST
MAX_PORTS = 32
MAX_PORT_TEXT_LENGTH = 64
_RETRY_DELIVERY = "notify_failed"
# machine_scrape.get_infiniband_ports' error when the last RDMA device is gone: with a baseline, every port is lost
NO_DEVICES_ERROR = "lists no devices"


class FabricMark(BaseModel):
    pods: list[str] = []
    active_port_keys: list[str] = []
    since: str | None = None
    notified_down_ports_by_pod: dict[str, list[str]] = {}

    @classmethod
    def load(cls, raw: bytes | str | None) -> FabricMark:
        try:
            return cls.model_validate_json(raw) if raw else cls()
        except ValidationError:
            return cls()


@dataclass
class PodNotice:
    pod_id: str
    answered: bool


def port_key(port: dict) -> str:
    return f"{str(port.get('device') or '')[:MAX_PORT_TEXT_LENGTH]}/{str(port.get('port') or '')[:8]}"


@dataclass
class PortVerdict:
    baseline: list[str]  # the port keys seen ACTIVE during this rental
    down: list[FabricPort]

    @property
    def down_keys(self) -> list[str]:
        return [f"{port.device}/{port.port}" for port in self.down]


def _state_unread(port: dict) -> bool:
    # the scrape lists the port but could not read its sysfs state: no verdict on it, neither down nor back
    return not str(port.get("state") or "").strip()


def down_ports(baseline: list[str], ports: list[dict], was_down: frozenset[str] = frozenset()) -> list[FabricPort]:
    """Every baseline port read and not ACTIVE now: its scraped row, or a `gone` row when the scrape lost it. A port
    already posted down stays down while its state is unread: only a read ACTIVE brings it back."""
    by_key = {port_key(port): port for port in ports if isinstance(port, dict)}
    down = []
    for key in sorted(baseline):
        port = by_key.get(key)
        device, _, number = key.rpartition("/")
        if port is None:
            down.append(FabricPort(device=device, port=number, state="gone"))
        elif _state_unread(port) and key in was_down:
            down.append(FabricPort(device=device, port=number, state="unread"))
        elif not is_active(port) and not _state_unread(port):
            text = {
                name: str(port.get(name) or "")[:MAX_PORT_TEXT_LENGTH] or None
                for name in ("link_layer", "phys_state", "driver")
            }
            state = str(port.get("state") or "")[:MAX_PORT_TEXT_LENGTH]
            down.append(FabricPort(device=device, port=number, state=state, **text))
    return down[:MAX_PORTS]


class RentedFabricPortCheck:
    check_id = "network.validate.rented_fabric_port"
    replays_after_session_drop = False
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        rented_data = ctx.state.rented_data
        rented_executor = rented_data.executors.get(ctx.executor.uuid) if rented_data else None
        # The executor UUID is miner-reported: a rental held under another miner's hotkey is not this node's, and the
        # mark under that UUID is the rented node's, so it is left alone.
        held_by_other_hotkey = rented_executor is not None and rented_executor.miner_hotkey != ctx.miner_hotkey
        if held_by_other_hotkey:
            rented_executor = None
        pods = [pod for pod in (rented_executor.pods if rented_executor else []) if pod.status in RENTED_POD_STATUSES]
        key = f"{RENTED_FABRIC_PORT_KEY_PREFIX}:{ctx.executor.uuid}"
        if not pods:
            if not settings.DRY_RUN and not held_by_other_hotkey:
                await self._delete_mark(ctx, key)
            return CheckResult(passed=True, event=render_message(Msg.NOT_RENTED, ctx=ctx, check_id=self.check_id))

        unread = CheckResult(passed=True, event=render_message(Msg.UNREAD, ctx=ctx, check_id=self.check_id))
        mark = await self._read_mark(ctx, key)
        if mark is None:
            # no baseline to judge against; nothing is written, so the baseline and the pods owed a recovery survive
            return unread
        pod_ids = [pod.pod_id for pod in pods]
        if not set(mark.pods) & set(pod_ids):
            mark = FabricMark()  # an earlier rental's ports, or none yet
        verdict = self._judge_ports_against_mark(ctx, mark)
        if verdict is None:
            return unread
        baseline, down = verdict.baseline, verdict.down
        now = datetime.now(UTC).isoformat()
        since = (mark.since or now) if down else None
        notified = {pod_id: keys for pod_id, keys in mark.notified_down_ports_by_pod.items() if pod_id in pod_ids}

        outcomes: list[PodNotice] = []
        if not settings.DRY_RUN:
            outcomes = await self._tell_pods(
                ctx, pods, down, verdict.down_keys, baseline, since or mark.since or now, now, notified
            )
            # the fault's start stays until every pod was posted the recovery. Saved every cycle, so the TTL never
            # runs out under a long fault.
            kept_since = since or (mark.since if notified else None)
            await self._save_mark(ctx, key, FabricMark(
                    pods=pod_ids, active_port_keys=baseline, since=kept_since, notified_down_ports_by_pod=notified
                ))

        what = {
            "executor_uuid": ctx.executor.uuid,
            "active_ports": baseline,
            "down_ports": [port.model_dump(exclude_none=True) for port in down],
            "pods": [asdict(outcome) for outcome in outcomes],
        }
        if down:
            logger.warning(_m("RENTED_FABRIC_PORT_DOWN", extra=get_extra_info({**ctx.default_extra, **what})))
            return CheckResult(passed=True, event=render_message(Msg.DOWN, ctx=ctx, check_id=self.check_id, what=what))
        return CheckResult(passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what=what))

    @staticmethod
    def _judge_ports_against_mark(ctx: Context, mark: FabricMark) -> PortVerdict | None:
        """The rental's ports and those down now, or None when the scrape gives no verdict."""
        specs = ctx.state.specs or {}
        ports = specs.get("infiniband_ports")
        error = str(specs.get("infiniband_scrape_error") or "")
        if error and NO_DEVICES_ERROR in error and mark.active_port_keys:
            ports = []
        elif error or not isinstance(ports, list):
            return None
        rows = [port for port in ports if isinstance(port, dict)]
        baseline = sorted(set(mark.active_port_keys) | {port_key(port) for port in rows if is_active(port)})[:MAX_PORTS]
        was_down = frozenset(key for keys in mark.notified_down_ports_by_pod.values() for key in keys)
        down = down_ports(baseline, rows, was_down)
        # with no read port down, an unread one could be down or back: no fault and no recovery this cycle
        if not down and any(_state_unread(port) and port_key(port) in baseline for port in rows):
            return None
        return PortVerdict(baseline, down)

    async def _tell_pods(
        self,
        ctx: Context,
        pods: list[RentedPod],
        down: list[FabricPort],
        down_keys: list[str],
        baseline: list[str],
        since: str,
        now: str,
        notified: dict[str, list[str]],
    ) -> list[PodNotice]:
        """Post each pod the fault the backend has not answered for yet, or the recovery it is owed; `notified` is
        updated in place."""
        outcomes = []
        for pod in pods:
            if (down and notified.get(pod.pod_id) == down_keys) or (not down and pod.pod_id not in notified):
                continue
            if down:
                # owed a recovery from the first try on: the backend may have recorded the fault without an answer
                notified.setdefault(pod.pod_id, [])
            else:
                # the backend may close the fault without its answer reaching us: drop the old down ports, so the
                # same ports failing again before the retry are posted down, not taken as already told
                notified[pod.pod_id] = []
            answer = await self._post(ctx, pod.pod_id, "down" if down else "recovered", down, baseline, since, now)
            answered = answer is not None and answer.delivery != _RETRY_DELIVERY
            outcomes.append(PodNotice(pod.pod_id, answered))
            if answered and down:
                notified[pod.pod_id] = down_keys
            elif answered:
                notified.pop(pod.pod_id)
        return outcomes

    async def _post(
        self, ctx: Context, pod_id: str, state: str, down: list[FabricPort], baseline: list[str], since: str, now: str
    ) -> RentedFabricPortResponse | None:
        try:
            return await ctx.services.backend.report_rented_fabric_port(
                pod_id,
                state=state,
                executor_id=ctx.executor.uuid,
                down_ports=down,
                active_port_count=len(baseline) - len(down),
                since=since,
                observed_at=now,
            )
        except Exception as e:  # a backend that is down is no answer: the next cycle posts again
            logger.info(
                _m("RENTED_FABRIC_PORT_POST_FAILED", extra={**ctx.default_extra, "pod_id": pod_id, "error": str(e)})
            )
            return None

    # Redis is never fatal: an outage only delays the post to a later cycle

    async def _read_mark(self, ctx: Context, key: str) -> FabricMark | None:
        """The stored mark (empty when there is none), or None when Redis could not be read."""
        try:
            return FabricMark.load(await ctx.services.redis.get(key))
        except _REDIS_ERRORS as e:
            self._redis_unavailable(ctx, "get", e)
            return None

    async def _save_mark(self, ctx: Context, key: str, mark: FabricMark) -> None:
        try:
            await ctx.services.redis.set(key, mark.model_dump_json(), ex=MARK_TTL_SECONDS)
        except _REDIS_ERRORS as e:
            self._redis_unavailable(ctx, "set", e)

    async def _delete_mark(self, ctx: Context, key: str) -> None:
        try:
            await ctx.services.redis.delete(key)
        except _REDIS_ERRORS as e:
            self._redis_unavailable(ctx, "delete", e)

    @staticmethod
    def _redis_unavailable(ctx: Context, op: str, error: BaseException) -> None:
        logger.info(
            _m("RENTED_FABRIC_PORT_REDIS_UNAVAILABLE", extra={**ctx.default_extra, "op": op, "error": str(error)})
        )
