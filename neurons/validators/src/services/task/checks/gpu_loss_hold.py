"""GPU_LOST — a node whose GPU dropped out is hidden and takes no new rentals until every card reads clean again and
passes a load test on every card.

A card that falls out of NVML ('Unknown Error', lost, fallen off the bus) can read clean on the next scrape and drop
out again an hour later, while a renter's container on it keeps failing. The fatal GPU checks after the scrape
(GpuModelValidCheck's DETAILS_MISMATCH, GpuFingerprintCheck) judge only the scrape in front of them, so such a node
was listed again on its first clean scrape, and a rented one passed the rented check with score 1 in between.

Every cycle this check judges the scrape with `judge_rented_gpus` (the rental's GPU count, the driver's count, the
anchored UUID set, the NVML error code; an idle node counts as renting one GPU). A full set of other cards
(`full_set_changed`) is no fault, rented or idle: it is judged without the anchor, a hold an earlier dropout left
is dropped when no anchored card is left (a partial swap keeps it and still owes the load test below), and
GpuFingerprintCheck re-anchors it the same cycle. Under a rental, a pod whose container was made
for the old cards (the host's docker record of it names GPUs the host no longer lists) has no GPU: the cycle fails
here with a GPU_LOST entry (POD_GPUS_GONE), so the node is hidden, scores 0 and is not re-anchored, until the pod is
recreated on the new cards or the rental ends. That cycle also resets the verified job (as a missing card does), so the
backend marks the node inactive and a rental that ends on it is judged for a penalty. A container that cannot be read (the backend may be recreating it right
then) gives no verdict on its GPUs: the cycle stops on GPU_LOST_POD_UNREAD, not GPU_LOST, and is checked again.
A container docker says is gone holds no GPU: it is reported absent and does not stop the cycle. A fault (fewer cards, a card missing, an NVML error) puts the node on a hold; weak
evidence (`confirm_first`) starts it only when the cycle before also showed a fault. Every held cycle carries a
GPU_LOST availability entry: the backend hides the node and refuses new rentals, and (except for POD_GPUS_GONE)
leaves `active`, billing and a rental already on the node alone.

No timer ends the hold. The first unrented cycle whose scrape reads clean ends it and owes the every-card load test
(PostRentalGpuRecheckCheck: the all-cards matmul and the kernel-fault probe), which runs later in that same cycle: a
pass lists the node; a failure, a cycle that skips the test (a filler) or gets no verdict fails the cycle and keeps
the test owed for the next one, and a card that drops again
starts a new hold. A clean cycle under a live rental keeps the node hidden (the test cannot run beside the renter's
pod) until a clean unrented cycle.

The check's own verdict: a cycle that shows the fault goes on (the fatal GPU checks after it judge it as before,
verification reset included), except an NVML loss code over a full card list, which no later check fails: that is
fatal here on an idle node. Under a live rental a held cycle is not fatal, as BannedGpuCheck, so the renter's pod
keeps being verified and billed.

The hold is keyed by miner hotkey and executor UUID (the UUID is the miner's word, so one miner cannot hold another's
node). A dry run reads it and writes nothing. A Redis that cannot be read is no hold: the verdict never rests on Redis
being up.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shlex
from dataclasses import dataclass, replace
from datetime import UTC, datetime

import asyncssh
from protocol.vc_protocol.validator_requests import ContainerState, PodContainerState
from services.check_requests import CheckRequestReason, CheckRequestRecorder
from services.gpu_reset import container_gpu_uuids
from services.redis_service import GPU_ANCHOR_KEY

from core.config import settings
from core.docker_utils import reports_missing_container
from core.utils import _m, get_extra_info

from ..availability import ReachSource, ReachTarget
from ..messages import GpuLossHoldMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .gpu_attestation_identity import new_cards_withheld
from .gpu_fingerprint import cards_taken_out, full_set_changed, split_uuids
from .post_rental_gpu_recheck import SOURCE_GPU_LOSS_HOLD, RecheckMarker, record_marker
from .rented_gpu_drop import (
    FAULT_NVML_ERROR,
    GPU_DROP_REDIS_ERRORS,
    GpuDrop,
    _listed_uuids,
    _rented_gpu_count,
    judge_rented_gpus,
    missing_gpus_under_reset,
)
from .task_time import task_seconds_left

logger = logging.getLogger(__name__)

# cycle time kept after the kernel read, to record the hold, reset the node and report the result
KERNEL_READ_RESERVE_SECONDS = 30


async def _with_kernel_gpu_uuids(ctx: Context) -> Context:
    """The cycle's kernel GPU view (/proc/driver/nvidia, read once per cycle), in the specs this report sends.

    A POD_GPUS_GONE cycle ends here, before BannedProviderCheck puts the list in the specs, so its report would
    carry none. The read only gets the time left after the reserve: a slow read must not let the task deadline
    cancel the cycle before the hold is reported, so without that time the report goes out without the list."""
    from .banned_provider import kernel_gpu_view_with_source

    budget = task_seconds_left(ctx) - KERNEL_READ_RESERVE_SECONDS
    if budget <= 0:
        return ctx
    try:
        async with asyncio.timeout(budget):
            views = await kernel_gpu_view_with_source(ctx)
    except TimeoutError:
        logger.warning(
            _m("GPU_LOSS_HOLD_KERNEL_READ_CUT", extra=get_extra_info({**ctx.default_extra, "budget": budget}))
        )
        return ctx
    specs = ctx.state.specs
    if views.view.uuids is not None:
        specs = {**specs, "kernel_gpu_uuids": views.view.uuids}
    state = replace(
        ctx.state,
        kernel_gpu_uuids=views.view.uuids,
        kernel_gpu_uuids_read_attempted=True,
        kernel_gpu_foreign_mounts=views.view.foreign_mounts,
        kernel_gpu_view_source=views.source,
        container_kernel_gpu_uuids=views.container.uuids,
        container_kernel_gpu_foreign_mounts=views.container.foreign_mounts,
        host_all_kernel_gpu_uuids=views.host_all_uuids,
        kernel_gpu_minors=views.view.minors,
        kernel_gpu_pcis=views.view.pcis,
        specs=specs,
    )
    return ctx.model_copy(update={"state": state})


def _with_state(result: CheckResult, ctx: Context) -> CheckResult:
    return result.model_copy(update={"updates": {**result.updates, "state": ctx.state}})


def _with_pod_states(result: CheckResult, ctx: Context, pod_states: list[PodContainerState]) -> CheckResult:
    if not pod_states:
        return result
    state = replace(ctx.state, pod_states=[*ctx.state.pod_states, *pod_states])
    return result.model_copy(update={"updates": {**result.updates, "state": state}})

# docker statuses of a container that is down; paused, restarting and removing are docker still acting on a live
# container (the rented-pod check's `docker ps` lists them as up), so they are not an exited reading
_STOPPED_STATUSES = frozenset({"exited", "dead", "created"})

GPU_LOSS_HOLD_KEY_PREFIX = "gpu_loss_hold"
# A weak first sighting waits this long for the next cycle (15 min apart) to confirm it.
GPU_LOSS_CONFIRM_SECONDS = 45 * 60
# DAH-6355: a held mark has no TTL (None), like the load-test marker: the hold ends only on a clean read, also for a
# node that no cycle sees for days
GPU_LOSS_MARK_TTL_SECONDS = None
# DAH-6137: at most one early recheck per node in this window while a pod is left on the old cards.
POD_GPUS_GONE_RECHECK_SECONDS = 30 * 60


def _key(ctx: Context) -> str:
    return f"{GPU_LOSS_HOLD_KEY_PREFIX}:{ctx.miner_hotkey}:{ctx.executor.uuid}"


@dataclass(frozen=True)
class DropMark:
    """The hold as kept in Redis; stored as {"held", "since", "last_seen", "replaced"}."""

    is_held: bool
    since: str
    last_seen: str
    # a hold the retired set-replaced rule started: no hold any more (a full set change is no fault)
    replaced: bool = False

    @classmethod
    def load(cls, raw: object) -> DropMark | None:
        loaded = json.loads(raw) if raw else None
        if not isinstance(loaded, dict) or not loaded.get("last_seen"):
            return None
        last_seen = loaded["last_seen"]
        return cls(
            bool(loaded.get("held")), loaded.get("since") or last_seen, last_seen, bool(loaded.get("replaced"))
        )

    def dump(self) -> str:
        return json.dumps(
            {"held": self.is_held, "since": self.since, "last_seen": self.last_seen, "replaced": self.replaced}
        )


def rented_pods(ctx: Context) -> list:
    """This miner's pods on the executor; a rental under another hotkey is not this node's."""
    rented_data = ctx.state.rented_data
    rented = rented_data.executors.get(ctx.executor.uuid) if rented_data else None
    if rented is None or rented.miner_hotkey != ctx.miner_hotkey:
        return []
    return list(rented.pods)


def judge_scrape(ctx: Context, pods: list, taken_out: bool = False) -> GpuDrop | None:
    """The GPU fault this cycle's scrape shows, judged as RentedGpuDropCheck judges a rented node."""
    specs = ctx.state.specs or {}
    gpu_details = list(ctx.state.gpu_details or [])
    nvml_count = ctx.state.gpu_count
    if nvml_count is None:
        nvml_count = (specs.get("gpu") or {}).get("count", 0) or 0
    anchor = split_uuids((ctx.verified or {}).get(GPU_ANCHOR_KEY) or "")
    if taken_out or full_set_changed(anchor, sorted(set(_listed_uuids(gpu_details)))):
        anchor = []  # other cards, or fewer on the provider's word, not lost ones: GpuFingerprintCheck re-anchors them
    return judge_rented_gpus(
        rented_gpu_count=_rented_gpu_count(pods),
        anchor_uuids=anchor,
        nvml_count=nvml_count,
        listed_uuids=_listed_uuids(gpu_details),
        listed_count=len(gpu_details),
        scrape_error=specs.get("gpu_scrape_error"),
    )


class GpuLossHoldCheck:
    """Hide a node whose GPU dropped out, until its cards read clean and pass the every-card load test.

    See the module docstring for the rule. Runs right after the scrape, before the fatal GPU checks and the
    rented short-circuit, so rented and idle nodes are judged alike.
    """

    check_id = "gpu.validate.loss_hold"
    # a replay would read this cycle's scrape against the mark it just wrote: one dropout would count twice
    replays_after_session_drop = False
    fatal = True

    async def run(self, ctx: Context) -> CheckResult:
        pods = rented_pods(ctx)
        gpu_details = list(ctx.state.gpu_details or [])
        # DAH-4658: the cards leave nvidia-smi while the renter resets them; that cycle neither starts nor clears a hold.
        # Cards missing then are held as a zero-GPU scrape is (the score carries); GpuFingerprintCheck would zero it.
        anchored_missing = set(split_uuids((ctx.verified or {}).get(GPU_ANCHOR_KEY) or "")) - set(_listed_uuids(gpu_details))
        if await missing_gpus_under_reset(ctx, gpu_details):
            if not anchored_missing:
                return CheckResult(
                    passed=True, event=render_message(Msg.GPU_RESET_IN_PROGRESS, ctx=ctx, check_id=self.check_id)
                )
            event = render_message(
                Msg.MISSING_GPUS_UNDER_RESET,
                ctx=ctx,
                check_id=self.check_id,
                what={"missing_uuids": sorted(anchored_missing)},
            )
            return CheckResult(passed=False, event=event)
        listed = sorted(set(_listed_uuids(gpu_details)))
        anchor = split_uuids((ctx.verified or {}).get(GPU_ANCHOR_KEY) or "")
        drop = judge_scrape(ctx, pods, await cards_taken_out(ctx, anchor, listed))
        set_changed = full_set_changed(anchor, listed)
        # a complete replacement (no anchored card left) ends a dropout hold; a partial swap still owes the load test
        replaced_all = set_changed and not set(anchor) & set(listed)
        key = _key(ctx)
        mark: DropMark | None = None
        try:
            mark = DropMark.load(await ctx.services.redis.get(key))
        except (*GPU_DROP_REDIS_ERRORS, TypeError, ValueError):
            self._log_redis_unavailable(ctx, "read")
        now = datetime.now(UTC)

        if drop is not None:
            mark = DropMark(
                is_held=mark is not None or not drop.confirm_first,
                since=mark.since if mark else now.isoformat(),
                last_seen=now.isoformat(),
            )
            await self._save(
                ctx,
                key,
                mark,
                GPU_LOSS_MARK_TTL_SECONDS if mark.is_held else GPU_LOSS_CONFIRM_SECONDS,
            )
            what = {
                "faults": drop.faults,
                "missing_uuids": drop.missing_uuids,
                "nvml_error_code": drop.nvml_error_code,
                "expected_gpu_count": drop.expected,
                "visible_gpu_count": drop.visible,
            }
            if not mark.is_held:
                event = render_message(Msg.PENDING, ctx=ctx, check_id=self.check_id, what=what)
                return CheckResult(passed=True, event=event)
            # the fatal GPU checks after this one judge the faulty scrape itself, as before; an NVML
            # loss code over a full card list fails none of them, so on an idle node it is fatal here
            nvml_only = drop.faults == [FAULT_NVML_ERROR]
            return self._lost(ctx, mark, what, fatal=nvml_only and not pods)

        pod_states: list[PodContainerState] = []
        if set_changed and pods:
            # the node may take its new cards, but a pod made for the old ones has no GPU: it stays unavailable
            stranded, pod_states = await self._pods_without_their_gpus(ctx, pods, listed)
            if stranded is not None:
                # only for the reset decision below: renter pod ids stay out of the event
                affected = stranded.pop("affected_pod_ids", [])
                await self._recheck_soon(ctx)
                if not stranded["missing_uuids"]:
                    # no container read names an old GPU: no verdict on the pod, not a GPU loss. Fatal all the same,
                    # so nothing re-anchors past a pod that may still be on the old cards; the rerun looks again.
                    event = render_message(
                        Msg.POD_UNREAD, ctx=ctx, check_id=self.check_id, what={"faults": ["pod_unread"], **stranded}
                    )
                    return _with_pod_states(CheckResult(passed=False, event=event, fatal=True), ctx, pod_states)
                fault = await new_cards_withheld(ctx)
                if not fault:
                    ctx = await _with_kernel_gpu_uuids(ctx)
                    # the move is published on this clearance: re-confirmed after the bounded read, right before it goes
                    fault = await new_cards_withheld(ctx)
                if fault:
                    # the backend moves a pod onto the scraped cards on pod_gpus_gone: not onto cards the identity
                    # check refuses or could not judge. Fatal, nothing re-anchors; judged again next cycle, nothing kept.
                    logger.warning("%s: new GPUs not accepted, pod not moved onto them", fault, extra=ctx.default_extra)
                    event = render_message(
                        Msg.CARDS_WITHHELD,
                        ctx=ctx,
                        check_id=self.check_id,
                        what={"faults": [fault], **stranded},
                    )
                    # the run ends on the withheld reason, a partial report: the stored restrictions this run never
                    # rechecked stay (the backend prorates it as a GPU loss). The pod's lost cards ride along as
                    # GPU_LOST; its fault is not pod_gpus_gone, so it moves no pod onto the withheld cards
                    stamp = now.isoformat()
                    loss = self._lost(ctx, DropMark(True, stamp, stamp), {"faults": [fault], **stranded}, fatal=True)
                    result = CheckResult(passed=False, event=event, fatal=True, extra_events=[loss.event])
                    return _with_pod_states(result, ctx, pod_states)
                # the hold ends only once the new set cleared the identity check: an unread or refused set keeps it
                if mark is not None and replaced_all:
                    await self._forget(ctx, key)
                stamp = now.isoformat()
                # fatal: the cycle scores 0 (no passing report for a pod with no GPU) and nothing re-anchors yet
                lost = self._lost(
                    ctx,
                    DropMark(True, stamp, stamp),
                    {"faults": ["pod_gpus_gone"], **stranded},
                    fatal=True,
                    template=Msg.POD_GPUS_GONE,
                )
                if set(affected) != {pod.pod_id for pod in pods}:
                    # a mixed node: a healthy rental shares it, so no node-wide reset (it would stop the healthy
                    # pod's billing); the GPU_LOST hold above still stands for the affected pod
                    return _with_pod_states(_with_state(lost, ctx), ctx, pod_states)
                # every rental on the node lost the GPUs it was made for: a reset, as GPU_MISSING, so the backend
                # marks the node inactive and the rental ending on it is judged for a penalty (a pod recreated on
                # the new cards is excused there)
                lost = lost.model_copy(
                    update={
                        "updates": {
                            "clear_verified_job_info": True,
                            "clear_verified_job_evidence": {
                                "pod_id": affected[0],
                                "rented_pod_ids": affected,
                                "missing_uuids": stranded["missing_uuids"],
                            },
                        }
                    }
                )
                return _with_pod_states(_with_state(lost, ctx), ctx, pod_states)
        # a pod whose container docker no longer has still reports it absent, so the backend acts on the pod
        return _with_pod_states(await self._settle(ctx, key, mark, replaced_all, pods), ctx, pod_states)

    async def _settle(
        self, ctx: Context, key: str, mark: DropMark | None, replaced_all: bool, pods: list
    ) -> CheckResult:
        """The verdict of a cycle whose scrape shows no fault and no pod left on the old cards."""
        if mark is None:
            return CheckResult(
                passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id)
            )
        if not mark.is_held or mark.replaced or replaced_all:
            # a weak sighting the next cycle did not confirm, a hold for a changed set (no fault), or a hold an
            # earlier dropout left on a node now back with a full set of other cards: it re-anchors and lists.
            # A partial swap goes on below: its remaining old cards still owe the load test.
            dropout = mark.is_held and not mark.replaced
            # a dropout hold ends only once the full other set cleared the identity check: a refused or unread set
            # keeps it, so returning cards still owe the load test, and reports GPU_LOST so the node stays unlisted
            fault = await new_cards_withheld(ctx) if dropout else None
            if fault:
                await self._save(ctx, key, mark, GPU_LOSS_MARK_TTL_SECONDS)
                return self._lost(ctx, mark, {"faults": [fault]}, fatal=False)
            await self._forget(ctx, key)
            return CheckResult(
                passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id)
            )
        if pods:
            # clean, but the load test cannot run beside the renter's pod: hidden until an unrented clean cycle
            await self._save(ctx, key, mark, GPU_LOSS_MARK_TTL_SECONDS)
            return self._lost(ctx, mark, {"faults": []}, fatal=False)
        # the first clean unrented read ends the hold; the every-card load test later in this cycle lists it or not
        await record_marker(ctx, RecheckMarker(source=SOURCE_GPU_LOSS_HOLD, verdict="gpu_lost"))
        await self._forget(ctx, key)
        return CheckResult(
            passed=True,
            event=render_message(
                Msg.CLEAN_AGAIN, ctx=ctx, check_id=self.check_id, what={"since": mark.since}
            ),
        )

    @staticmethod
    async def _pods_without_their_gpus(
        ctx: Context, pods: list, listed: list[str]
    ) -> tuple[dict | None, list[PodContainerState]]:
        """The pods whose container still names GPUs the host no longer lists (None when every one is served), and
        the container state the same read saw for each pod.

        The host's own docker record of each container (as the GPU reset reads it), never the inside of a pod.
        A container that cannot be read is not served either way (`pods_unread`, with docker's exit status and stderr):
        the backend may be recreating it on the new cards right now. A container docker says it no longer has is read:
        it holds no GPU, so it strands nothing and never pins the node (a recreate lands on the cards the host lists);
        it is reported absent, so the backend retries or ends the pod (9 Dec: a node held at 0 for hours).
        """
        names = [pod.container_name for pod in pods if pod.container_name]
        if not names:
            return None, []
        try:
            res = await ctx.ssh.run(
                "/usr/bin/docker inspect --format "
                "'{{json .Name}} {{json .State.Status}} {{json .HostConfig.DeviceRequests}}' "
                + " ".join(shlex.quote(name) for name in names),
                timeout=30,
            )
        except (asyncssh.Error, OSError) as exc:
            return {"missing_uuids": [], "pods_unread": names, "inspect_error": str(exc)[:300]}, []
        read: dict[str, list] = {}
        status: dict[str, str] = {}
        for line in (getattr(res, "stdout", "") or "").splitlines():
            name, _, rest = line.partition(" ")
            state, _, requests = rest.partition(" ")
            try:
                name = json.loads(name).lstrip("/")
                read[name] = json.loads(requests) or []
                status[name] = json.loads(state)
            except (ValueError, AttributeError):
                continue
        stderr = str(getattr(res, "stderr", "") or "")
        unread = [name for name in names if name not in read and not reports_missing_container(stderr, name)]
        # each pod judged on its own container's GPU requests: one pod's lost card is not its neighbour's
        missing = {name: set(container_gpu_uuids(requests, [])) - set(listed) for name, requests in read.items()}
        gone = sorted(set().union(*missing.values()))
        # the cycle may stop here, before the rented-pod check reads the containers: without these the backend never
        # learns the pod's container is down, and a REBOOT_FAILED pod is never retried
        # (DAH-6228 needs a fresh exited or absent reading; DAH-7308)
        pod_states = GpuLossHoldCheck._observed_states(pods, status, stderr)
        if not gone and not unread:
            return None, [state for state in pod_states if state.container_state == ContainerState.ABSENT]
        affected = [pod.pod_id for pod in pods if missing.get(pod.container_name)]
        stranded = {"missing_uuids": gone, "pods_unread": unread, "affected_pod_ids": affected}
        if unread:
            stranded["inspect_exit_status"] = getattr(res, "exit_status", None)
            stranded["inspect_stderr"] = stderr[:300]
        return stranded, pod_states

    @staticmethod
    def _observed_states(pods: list, status: dict[str, str], stderr: str) -> list[PodContainerState]:
        observed_at = datetime.now(UTC)
        pod_states = []
        for pod in pods:
            name = pod.container_name
            if status.get(name) == "running":
                seen = ContainerState.RUNNING
            elif status.get(name) in _STOPPED_STATUSES:
                seen = ContainerState.EXITED
            elif name and reports_missing_container(stderr, name):
                seen = ContainerState.ABSENT
            else:
                continue  # not observed: say nothing rather than unknown over an earlier reading
            pod_states.append(PodContainerState(pod_id=pod.pod_id, container_state=seen, observed_at=observed_at))
        return pod_states

    def _lost(self, ctx: Context, mark: DropMark, what: dict, *, fatal: bool, template=Msg.LOST) -> CheckResult:
        event = render_message(
            template,
            ctx=ctx,
            check_id=self.check_id,
            what={
                "reach_source": str(ReachSource.VALIDATOR),
                "reach_target": str(ReachTarget.GPU),
                "executor_uuid": ctx.executor.uuid,
                **what,
                "since": mark.since,
                "last_seen": mark.last_seen,
            },
        )
        return CheckResult(passed=False, event=event, fatal=fatal)

    async def _recheck_soon(self, ctx: Context) -> None:
        """DAH-6137: the backend recreates the pod on the new cards within a minute; the express lane checks the node
        again then instead of a cycle later. Once per window, so a pod that is never recreated starts no loop."""
        if settings.DRY_RUN:
            return
        try:
            is_queued = await ctx.services.redis.request_executor_recheck_once(
                ctx.executor.uuid, POD_GPUS_GONE_RECHECK_SECONDS
            )
        except GPU_DROP_REDIS_ERRORS:
            self._log_redis_unavailable(ctx, "recheck request")
            return
        if is_queued:
            CheckRequestRecorder(ctx.services.redis).open(
                ctx.executor.uuid, CheckRequestReason.POD_GPUS_REPLACED, datetime.now(UTC)
            )

    async def _save(self, ctx: Context, key: str, mark: DropMark, ttl: int | None) -> None:
        # A dry run shares Redis with the live validator, so it leaves the live hold alone.
        if settings.DRY_RUN:
            return
        try:
            await ctx.services.redis.set(key, mark.dump(), ex=ttl)
        except GPU_DROP_REDIS_ERRORS:
            self._log_redis_unavailable(ctx, "write")

    async def _forget(self, ctx: Context, key: str) -> None:
        if settings.DRY_RUN:
            return
        try:
            await ctx.services.redis.delete(key)
        except GPU_DROP_REDIS_ERRORS:
            self._log_redis_unavailable(ctx, "delete")

    @staticmethod
    def _log_redis_unavailable(ctx: Context, on: str) -> None:
        logger.warning(
            _m(
                "GPU_LOSS_HOLD_REDIS_UNAVAILABLE",
                extra=get_extra_info({**ctx.default_extra, "on": on}),
            ),
            exc_info=True,
        )
