"""RENTED_GPU_DROP — a rented node shows fewer GPUs than it rents, or NVML failed listing them.

A card that falls off the bus on a rented node breaks the renter's workload, and without this check nobody
is told until the next fatal cycle is investigated. The scrape's per-device loop skips a card NVML errors
on and reads the rest, so `gpu.count` keeps the driver's count while `gpu.details` lacks only the failed
cards and `gpu_scrape_error` carries the first NVML error.

The fatal checks after the scrape (GpuModelValidCheck's DETAILS_MISMATCH, GpuFingerprintCheck) halt such a
cycle long before TenantEnforcementCheck, so this check runs right after MachineSpecScrapeCheck and never
fails the cycle. For a rented executor it compares what the scrape listed with:

- the GPUs the rental holds (sum of the pods' `gpu_count`, when the backend sent every one; at least one,
  so a scrape that lists no card at all is a fault on any rented node; such a scrape fails
  MachineSpecScrapeCheck, which runs this check on it before the cycle halts),
- the driver's own count (`gpu.count`),
- the anchored UUID set of the verified-job record (`missing_uuids` is the anchor minus the listed set),
  so a rented node that came back with a full set of other cards posts `anchored_gpu_missing` on that cycle:
  the renter's incident for the swap. The new cards ride along (`gpu_details`) only when the GPU identity check would
  accept them as the node's anchor (gpu_attestation_identity.new_cards_withheld); otherwise the post carries no cards
  and the event names the fault (`withheld_fault`: `cards_withheld` refused, `identity_unread` not judged),

and reads the NVML error code out of `gpu_scrape_error`. A GPU-loss code (NVML_GPU_LOSS_CODES) is a fault
on its own; any other NVML code only rides along with a count fault, and a scrape error with no NVML code
adds no `nvml_error` label. A card NVML still lists but reports its memory broken (uncorrected ECC or a
failed row remap: its NVML read, done here first on a rented node) is `ecc_uncorrected`, even when every
card is listed; its UUID goes into `missing_uuids` on a part-rented node too: the backend knows which cards
each pod holds, and a fault naming no card is refused there. A card NVML still asks to reset on the read where
GpuMemoryHealthCheck's reset streak fails it is `gpu_reset_required`, named the same way; the incident mark
keeps its UUID, so it stays named until a read of its recovery action finds none pending.
DAH-5869: a card NVML still lists but that logged a new hardware Xid (the same memory read) is
`gpu_hw_fault`, its UUID named the same way, and stays so until a read proves it healed
(gpu_memory_health._held_fault_proof). The pod is never touched.

The scrape is the host's view. A host can list every card while the container runtime gave a pod none, so each
RUNNING pod's GPU device nodes (/dev/nvidiaN in its container) are also counted from the host through the pod's init
PID's root. A pod holding fewer than its `gpu_count`, two cycles in a row, is its own `below_rented_count` drop, its
missing cards taken off the node's visible count and named (the cards docker gave it that none of its device nodes
is). A pod whose devices could not be read gets no verdict, and its open incident is not recovered by that cycle.

The counts are executor-wide, and a fault is posted for every RUNNING pod on the executor; each post
carries that pod's own `gpu_count` next to the executor totals so the backend can tell which renters of
a split node are affected.

Per RUNNING pod a Redis mark `rented_gpu_drop:<pod_id>` holds the incident: `first_seen_at`,
`consecutive_cycles`, `reported` (the backend answered the last report with a delivery that needs no retry), `evidence`
(the counts, fault names, missing UUIDs and NVML code of that acknowledged report), `recorded` (the backend accepted a
report), `unanswered` (a report got no answer, so the backend may hold it) and `recovering` (a recovery
was posted). The first faulty cycle posts `POST /internal/pods/{pod_id}/gpu-drop` with `state=fault`;
later cycles post again while `reported` is False or the evidence changed (on a split node another
renter's card can go next). A fault that rests only on detail rows cut short by a non-loss NVML error,
while the driver's count still covers the rental and the anchor, or on an anchored UUID missing from a
scrape that lists another card twice while its rows still cover every card (`confirm_first`), posts from
its second consecutive cycle instead. The first clean cycle after an incident the backend recorded or
never answered posts `state=recovered` (after the unanswered fault, when there is one) and deletes the
mark once the backend answered with a delivery that needs no retry; a fault after a posted recovery starts a new incident that still owes the recovery
the backend did not acknowledge, and keeps in `earlier` a healed incident whose fault it did not record: that one's
fault and recovery go out before anything of the new one. A mark nothing was posted
for is deleted without a post. A backend that is down or older (404) is no answer: the next cycle asks
again. A dry run judges and logs only: it
posts nothing and reads and writes no mark. Every mark is also kept in this process and preferred to
the Redis copy while Redis is unreadable or missed this process's write (a failed write or delete), so an
incident that spans a Redis outage is still posted once and recovered; the fault itself never depends on
Redis, but the new cards are withheld while the identity check cannot read its record.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shlex
import time
import weakref
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import asyncssh
import redis.exceptions
from protocol.vc_protocol.compute_requests import (
    GPU_DROP_DELIVERY_DISABLED,
    GPU_DROP_DELIVERY_NOT_RENTED,
    RentedGpuDropResponse,
    RentedPod,
)
from services.gpu_reset import renter_gpu_reset_recent_mark, renter_gpu_resets
from clients.backend_client import BackendClient
from services.redis_service import GPU_ANCHOR_KEY, RedisService

from core.config import settings
from core.utils import _m, get_extra_info

from ..messages import RentedGpuDropMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context, ContextState
from .gpu_attestation_identity import new_cards_withheld
from .gpu_fingerprint import split_uuids
from .gpu_memory_health import (
    card_fault_uuids,
    card_recovery_asking_uuids,
    flagged_uuids,
    read_memory_health,
    reset_cleared_uuids,
    reset_required_uuids,
    reset_unread_streaks,
)

logger = logging.getLogger(__name__)

RENTED_GPU_DROP_KEY_PREFIX = "rented_gpu_drop"

# The one pod status that holds a renter's cards; a backend that predates the field sends none.
POD_STATUS_RUNNING = "RUNNING"
# A pod whose reboot is pending or failed still holds the renter's cards, so a drop under it is reported too.
RENTED_POD_STATUSES = (None, POD_STATUS_RUNNING, "REBOOT_PENDING", "REBOOT_FAILED")
# What a failing Redis raises through RedisService: the client's errors and the socket errors under them.
GPU_DROP_REDIS_ERRORS: tuple[type[BaseException], ...] = (redis.exceptions.RedisError, OSError)

FAULT_BELOW_RENTED = "below_rented_count"
FAULT_DETAILS_SHORT = "details_short_of_count"
FAULT_ANCHORED_MISSING = "anchored_gpu_missing"
FAULT_NVML_ERROR = "nvml_error"
FAULT_ECC_UNCORRECTED = "ecc_uncorrected"
FAULT_GPU_HW = "gpu_hw_fault"
# DAH-7421: a card NVML keeps asking to reset, with no uncorrected ECC (the backend gives it its own notice text)
FAULT_GPU_RESET_REQUIRED = "gpu_reset_required"

# The host can list every card while the container runtime gave the pod none (dogfood 2 Dec 2026: nvidia-smi in the
# pod listed 0 GPUs and its /dev held no nvidiaN through 8 rented cycles that passed on the host's scrape). Each running
# pod's GPU device nodes are counted from the host through its init PID's root, never by running anything in the pod;
# a pod whose root cannot be read prints nothing and gets no verdict. Each line is `name|count|present uuids|requests`:
# the UUIDs of the cards its device nodes are (the driver's minor -> UUID table) and the GPUs docker was asked to give it,
# so a pod short on a split node names its own missing cards and the backend credits that renter's share.
_POD_DEVICES_READ = (
    "m=$(cat /proc/driver/nvidia/gpus/*/information 2>/dev/null | "
    "awk '/^GPU UUID/{{u=$NF}} /^Device Minor/{{print $NF\"=\"u}}'); "
    "for n in {names}; do "
    'set -- $(/usr/bin/docker inspect --format "{{{{.State.Pid}}}} {{{{json .HostConfig.DeviceRequests}}}}" "$n" '
    '2>/dev/null); p=$1; r=$2; '
    '[ "${{p:-0}}" -gt 0 ] 2>/dev/null && [ -d "/proc/$p/root/dev" ] || continue; c=0; u=""; '
    'for f in /proc/$p/root/dev/nvidia[0-9]*; do [ -c "$f" ] || continue; c=$((c+1)); '
    'u="$u $(echo "$m" | sed -n "s/^${{f##*nvidia}}=//p")"; done; echo "$n|$c|$u|$r"; done'
)
POD_DEVICES_READ_TIMEOUT_SECONDS = 30

# NVML return codes that mean a card is gone or unusable: DRIVER_NOT_LOADED, GPU_IS_LOST, RESET_REQUIRED,
# GPU_NOT_FOUND, UNKNOWN (what a card that fell off the bus answers). Any other code (NOT_SUPPORTED on
# an optional query, say) is not a fault unless a card is also missing.
NVML_GPU_LOSS_CODES = frozenset({9, 15, 16, 28, 999})
_NVML_ERROR_CODE = re.compile(r"NVMLError\w*\((\d{1,6})\)")

# The scrape and the anchor are provider-reported: bound what goes into the event and the POST.
MAX_MISSING_UUIDS = 16
MAX_UUID_CHARS = 64
MAX_SCRAPE_ERROR_CHARS = 120
# The backend refuses (422) a GPU count above this; this check runs before GpuCountCheck, so the
# scrape's counts are unbounded here.
MAX_REPORTED_GPU_COUNT = 64

STATE_FAULT = "fault"
STATE_RECOVERED = "recovered"

# A delivery that needs no retry of the report (any other, unknown ones included, is retried next cycle), and
# one that means the backend did not write the incident.
_NO_RETRY_DELIVERIES = frozenset({None, "notified", "recorded", GPU_DROP_DELIVERY_NOT_RENTED})
_NOT_RECORDED_DELIVERIES = frozenset({GPU_DROP_DELIVERY_DISABLED, GPU_DROP_DELIVERY_NOT_RENTED})

# key -> (mark, monotonic expiry, Redis missed the write): the marks as this process last wrote them, read when Redis
# cannot be or is behind.
_LOCAL_MARKS: dict[str, tuple[DropMark, float, bool]] = {}
_POD_LOCKS: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()


@dataclass(frozen=True)
class GpuDrop:
    """What the scrape shows against what the rental should see; only built when there is a fault."""

    expected: int
    visible: int
    nvml_count: int
    missing_uuids: list[str]
    nvml_error_code: int | None
    faults: list[str]
    # the fault may be a one-off glitch, so the report waits for a second faulty cycle: the detail rows
    # are short only because a non-loss NVML error (a timeout, say) cut the scrape's loop, or an anchored
    # UUID is missing only from a scrape that lists another card twice, while the rows (or the driver)
    # still cover every rented and anchored card
    confirm_first: bool
    # the GPU device nodes the pod's own container holds, when this drop is that read's and not the scrape's
    pod_devices: int | None = None
    # the cards named for uncorrected ECC and for a hardware fault: the mark keeps them named while their read is unread
    ecc_uuids: list[str] = field(default_factory=list)
    hw_uuids: list[str] = field(default_factory=list)
    # the listed cards are not posted as the pod's new ones: the fault new_cards_withheld named (refused or unjudged)
    withheld_fault: str | None = None
    has_replacements: bool = False

    def evidence(self, rented_total: int | None, pod_gpu_count: int | None) -> list[Any]:
        """What the report tells the backend about this pod; a change is reported again."""
        return [
            self.expected,
            self.visible,
            self.faults,
            self.missing_uuids,
            self.nvml_error_code,
            self.nvml_count,
            rented_total,
            pod_gpu_count,
            # only when set, so an incident recorded before this field is not posted again; cleared, it posts the cards
            *([self.withheld_fault] if self.withheld_fault else []),
        ]


def nvml_error_code(scrape_error: object) -> int | None:
    """The NVML return code in the scrape's `gpu_scrape_error` (`repr` of the exception), else None."""
    if not isinstance(scrape_error, str):
        return None
    match = _NVML_ERROR_CODE.search(scrape_error)
    return int(match.group(1)) if match else None


def judge_rented_gpus(
    *,
    rented_gpu_count: int | None,
    anchor_uuids: list[str],
    nvml_count: int,
    listed_uuids: list[str],
    listed_count: int,
    scrape_error: object,
    broken_uuids: list[str] | None = None,
    hw_fault_uuids: list[str] | None = None,
    reset_uuids: list[str] | None = None,
) -> GpuDrop | None:
    """The fault this scrape shows on a rented node, or None when every rented card is there.

    The count faults read the number of detail rows: a scrape can list one card twice (`split_uuids`,
    GpuFingerprintCheck's `duplicate_uuid`), so the distinct UUID set can be one short on a healthy node.
    Only `anchored_gpu_missing` reads the distinct set, and it waits for a second cycle when the listed
    UUIDs repeat one while the rows still cover every rented, anchored and driver-counted card.
    """
    listed = set(listed_uuids)
    visible = listed_count
    anchor = set(anchor_uuids)
    # a rented node holds at least one GPU, even when a pod predates `gpu_count`
    rented = rented_gpu_count or 1
    code = nvml_error_code(scrape_error)
    missing = sorted(anchor - listed)[:MAX_MISSING_UUIDS] if listed or not listed_count else []
    broken_set = set(broken_uuids or ())
    hw_set = set(hw_fault_uuids or ())
    reset_set = set(reset_uuids or ()) - broken_set
    # named on a part rental too: the backend maps each UUID to the pod renting it (or to none)
    named_broken = [uuid for uuid in sorted(broken_set | hw_set | reset_set) if uuid not in missing]

    faults: list[str] = []
    if visible < rented:
        faults.append(FAULT_BELOW_RENTED)
    if visible < nvml_count:
        faults.append(FAULT_DETAILS_SHORT)
    if missing:
        faults.append(FAULT_ANCHORED_MISSING)
    if code in NVML_GPU_LOSS_CODES or (code is not None and faults):
        faults.append(FAULT_NVML_ERROR)
    if broken_set:
        faults.append(FAULT_ECC_UNCORRECTED)
    if hw_set:
        faults.append(FAULT_GPU_HW)
    if reset_set:
        faults.append(FAULT_GPU_RESET_REQUIRED)
    if not faults:
        return None
    expected = max(rented, len(anchor), nvml_count)
    cut_short = (
        bool(scrape_error)
        and FAULT_DETAILS_SHORT in faults
        and nvml_count >= max(rented, len(anchor))
    )
    duplicate_listed = (
        FAULT_ANCHORED_MISSING in faults
        and len(listed) < len(listed_uuids)
        and listed_count >= expected
    )
    return GpuDrop(
        expected=expected,
        visible=visible,
        nvml_count=nvml_count,
        missing_uuids=[
            uuid[:MAX_UUID_CHARS] for uuid in (missing + named_broken)[:MAX_MISSING_UUIDS]
        ],
        nvml_error_code=code,
        faults=faults,
        confirm_first=code not in NVML_GPU_LOSS_CODES and (cut_short or duplicate_listed),
        ecc_uuids=sorted(broken_set),
        hw_uuids=sorted(hw_set),
    )


@dataclass(frozen=True)
class DropMark:
    """One pod's open incident, as kept in Redis between cycles."""

    first_seen_at: str
    consecutive_cycles: int = 1
    reported: bool = False
    recorded: bool = False
    unanswered: bool = False
    recovering: bool = False
    evidence: list[Any] | None = None
    # the incident named a card with uncorrected ECC, which only the memory read can call healed
    ecc: bool = False
    # DAH-5869: the incident named a card with a hardware fault, which only an NVML read can call healed
    hw: bool = False
    # the incident is a pod short of GPU device nodes, which only a read of that pod's devices can call healed
    devices: bool = False
    # DAH-7421: the cards NVML asked to reset; each stays reported until a read of its recovery action clears it
    reset_uuids: list[str] = field(default_factory=list)
    # the cards the incident named for uncorrected ECC and for a hardware fault: an unread read keeps them named;
    # None only on a mark saved before they were kept (a fault always stores a list, even an empty one)
    ecc_uuids: list[str] | None = None
    hw_uuids: list[str] | None = None
    # when the clean cycle that owes the recovery was seen: a retried recovery reports this, not its retry time
    observed_at: str | None = None
    # latest fault observation: first_seen_at stays the incident's identity, so it cannot fence a renewed loss
    fault_seen_at: str | None = None
    # the fault reports the backend has not recorded, oldest first, one per change of the fault: each is delivered in
    # order before the recovery, so every part of the incident is credited at its own lost count
    unsent: list[dict[str, Any]] = field(default_factory=list)
    # the mark of this pod's previous incident when its card failed again before the backend recorded that one's fault:
    # its fault and recovery are delivered before anything of this incident
    earlier: dict[str, Any] | None = None

    @classmethod
    def load(cls, raw: object) -> DropMark | None:
        if raw is None:
            return None
        try:
            return cls(**json.loads(raw))
        except (TypeError, ValueError):
            return None

    def dump(self) -> str:
        return json.dumps(asdict(self))

    @property
    def needs_recovery(self) -> bool:
        return self.recorded or self.unanswered

    @property
    def last_seen(self) -> str:
        return self.fault_seen_at or self.first_seen_at

    def after_answer(self, answer: RentedGpuDropResponse | None, evidence: list[Any] | None) -> DropMark:
        if answer is None:
            return replace(self, reported=False, unanswered=True)
        reported = answer.delivery in _NO_RETRY_DELIVERIES
        return replace(
            self,
            reported=reported,
            recorded=self.recorded or answer.delivery not in _NOT_RECORDED_DELIVERIES,
            evidence=evidence if reported else self.evidence,
            unsent=self.unsent[1:] if _taken(answer) else self.unsent,
        )


def _taken(answer: RentedGpuDropResponse | None) -> bool:
    return answer is not None and (answer.recorded or answer.delivery in _NO_RETRY_DELIVERIES)


def _key(pod_id: str) -> str:
    return f"{RENTED_GPU_DROP_KEY_PREFIX}:{pod_id}"


def _current_mark(key: str, stored: DropMark | None, redis_read: bool) -> DropMark | None:
    entry = _LOCAL_MARKS.get(key)
    if entry is None or entry[1] <= time.monotonic():
        _LOCAL_MARKS.pop(key, None)
        return stored
    mark, _, redis_behind = entry
    # Redis missed this process's last write, but the renter's reset in the connector may have saved a newer fault since
    if not redis_read or (redis_behind and (stored is None or stored.last_seen <= mark.last_seen)):
        return mark
    return stored


def _gpus(count: int | None) -> int | None:
    return None if count is None else min(max(count, 0), MAX_REPORTED_GPU_COUNT)


def _count(value) -> int | None:
    """A scraped count as the backend takes it: a positive whole number, else None (not sent)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 1:
        return None
    return int(value)


def _listed_uuids(gpu_details: list[dict]) -> list[str]:
    return [
        str(detail["uuid"])
        for detail in gpu_details
        if isinstance(detail, dict) and detail.get("uuid")
    ]


async def missing_gpus_under_reset(ctx: Context, gpu_details: list[dict]) -> bool:
    """DAH-4658: a GPU missing while the renter resets it (or a moment after) is the renter's doing, but only when
    every missing GPU is one being reset (as GpuUsageCheck). An in-progress mark that names no GPU covers the node;
    a recent mark that names none (written before it named them) is no mark. A dry run reads no Redis."""
    if settings.DRY_RUN:
        return False
    resets = await renter_gpu_resets(ctx.services.redis, ctx.miner_hotkey, ctx.executor.uuid)
    recent = await renter_gpu_reset_recent_mark(ctx.services.redis, ctx.miner_hotkey, ctx.executor.uuid)
    if recent is not None and recent.gpu_uuids:
        resets = [*resets, {"pod_id": recent.pod_id, "gpu_uuids": recent.gpu_uuids}]
    if not resets:
        return False
    missing = set(split_uuids((ctx.verified or {}).get(GPU_ANCHOR_KEY) or "")) - set(_listed_uuids(gpu_details))
    return not all(mark.get("gpu_uuids") for mark in resets) or bool(
        missing and missing <= {uuid for mark in resets for uuid in mark["gpu_uuids"]}
    )


def _rented_gpu_count(pods: list[RentedPod]) -> int | None:
    counts = [pod.gpu_count for pod in pods]
    return sum(counts) if counts and all(counts) else None


@dataclass(frozen=True)
class PodDevices:
    """One running pod's GPU device nodes read from the host, and the cards it was given that are not among them."""

    count: int
    # empty when docker gave the pod no named cards (`--gpus all`) or a node's card could not be named
    missing_uuids: list[str]


def _pod_devices(fields: list[str]) -> PodDevices | None:
    """A `count|present uuids|requests` reading; None when the count is unreadable."""
    if not fields or not fields[0].isdigit():
        return None
    count = int(fields[0])
    present = set(fields[1].split()) if len(fields) > 1 else set()
    try:
        requests = json.loads(fields[2]) if len(fields) > 2 and fields[2] else None
    except ValueError:
        requests = None
    given = [
        uuid
        for request in (requests if isinstance(requests, list) else [])
        if isinstance(request, dict)
        for uuid in (request.get("DeviceIDs") or [])
        if isinstance(uuid, str) and uuid.startswith("GPU-")
    ]
    # only a reading that named every device node it counted can say which given card is not there
    missing = [uuid for uuid in given if uuid not in present] if len(present) == count else []
    return PodDevices(count, [uuid[:MAX_UUID_CHARS] for uuid in missing[:MAX_MISSING_UUIDS]])


async def read_pod_gpu_devices(ctx: Context, pods: list[RentedPod]) -> dict[str, PodDevices] | None:
    """container name -> that running pod's GPU device nodes, for the pods whose root was read; None when the read
    itself failed. A pod missing from the answer has no reading."""
    names = [pod.container_name for pod in pods if pod.container_name and pod.status in (None, POD_STATUS_RUNNING)]
    if not names or ctx.ssh is None:
        return {} if not names else None
    try:
        res = await ctx.ssh.run(
            _POD_DEVICES_READ.format(names=" ".join(shlex.quote(name) for name in names)),
            timeout=POD_DEVICES_READ_TIMEOUT_SECONDS,
        )
    except (asyncssh.Error, OSError):
        return None
    stdout = getattr(res, "stdout", None)
    if not isinstance(stdout, str):
        return None
    readings: dict[str, PodDevices] = {}
    for line in stdout.splitlines():
        name, *fields = line.strip().split("|")
        reading = _pod_devices(fields) if name in names else None
        if reading is not None:
            readings[name] = reading
    return readings


def pod_devices_short(
    pod: RentedPod, devices: PodDevices | None, *, rented_total: int | None, nvml_count: int
) -> GpuDrop | None:
    """A drop for a pod whose container holds fewer GPU device nodes than the GPUs it rents, else None.

    The counts stay node-wide as the backend reads them: the node serves the pod's missing cards to nobody. The pod's
    own missing cards are named, so on a split node the backend ties the shortfall to this renter's share."""
    if devices is None or not pod.gpu_count or devices.count >= pod.gpu_count:
        return None
    expected = min(max(rented_total or pod.gpu_count, nvml_count), MAX_REPORTED_GPU_COUNT)
    return GpuDrop(
        expected=expected,
        visible=max(expected - (pod.gpu_count - devices.count), 0),
        nvml_count=nvml_count,
        missing_uuids=devices.missing_uuids,
        nvml_error_code=None,
        faults=[FAULT_BELOW_RENTED],
        # a container being restarted right then can read short once
        confirm_first=True,
        pod_devices=devices.count,
    )


@dataclass(frozen=True)
class BrokenCardsRead:
    """The UUIDs of the cards the memory read names broken (None when NVML gave no full reading), and
    the state update that keeps the read for GpuMemoryHealthCheck."""

    uuids: list[str] | None
    updates: dict[str, Any]
    # DAH-5869: the cards with a hardware Xid not yet proven healed
    hw_uuids: list[str] | None = None
    # DAH-7421: the cards NVML still asks to reset after GpuMemoryHealthCheck's streak, and the cards whose recovery
    # action this read cleared
    reset_uuids: list[str] = field(default_factory=list)
    reset_cleared: frozenset[str] = frozenset()
    # the cards whose own ECC counter this read gave: only these can drop out of an incident that named them for ECC
    ecc_read: frozenset[str] = frozenset()


async def _read_broken_uuids(ctx: Context) -> BrokenCardsRead:
    try:
        read = await read_memory_health(ctx)
    except Exception:
        # never fatal: GpuMemoryHealthCheck reads again
        return BrokenCardsRead(None, {})
    updates = {"state": replace(ctx.state, memory_health=read)}
    status = read.report.get("status")
    if status not in ("ok", "flagged"):
        return BrokenCardsRead(None, updates)
    hw_uuids = card_fault_uuids(read.report)
    uuids = sorted(flagged_uuids(read.report))
    # DAH-7421: a card NVML still asks to reset after GpuMemoryHealthCheck's streak is broken here too, as there; one
    # with uncorrected ECC is reported as that
    reset_uuids = sorted(set(reset_required_uuids(ctx, read.report)) - set(uuids))
    gpus = (read.report.get("nvml") or {}).get("gpus") or []
    ecc_unread = not gpus or any(
        isinstance(gpu, dict) and gpu.get("ecc_uncorrected") is None for gpu in gpus
    )
    # one NVML still asks to reset before the streak names it, or a card with a reset run whose recovery action NVML
    # could not read, is no proof a card asked to reset healed (lio#2548 review: never an unread ECC counter); only the
    # actions reset_required_uuids reports count, so a card never reported holds no other card's incident open
    unhealed = card_recovery_asking_uuids(read.report) | set(
        reset_unread_streaks(ctx, read.report, card_recovery_only=True)
    )
    reset_unread = bool(unhealed)
    # per card: its own ECC counter read, and the card not still asking to reset; a flag or a reset warning naming no
    # card could be any card's, so then no card counts as read
    ecc_read = frozenset(
        gpu["uuid"]
        for gpu in gpus
        if isinstance(gpu, dict)
        and isinstance(gpu.get("uuid"), str)
        and gpu.get("ecc_uncorrected") is not None
        and gpu["uuid"] not in unhealed
    ) if (uuids or status != "flagged") and "None" not in unhealed else frozenset()
    # a flag naming no card, a card whose ECC NVML could not read, or one still asking to reset, is no proof a card
    # with uncorrected ECC healed; an incident that kept its ECC cards (DropMark.ecc_uuids) is held per card instead
    if not uuids and (status == "flagged" or ecc_unread or reset_unread):
        uuids = None
    return BrokenCardsRead(
        uuids, updates, hw_uuids, reset_uuids, frozenset(reset_cleared_uuids(read.report)), ecc_read
    )


class RentedGpuDropCheck:
    """Report a rented node that lost a GPU on the cycle it is seen, once per incident per pod.

    Non-fatal and never changes the score: it runs before the fatal GPU checks so a cycle those checks halt
    still reports. See the module docstring for the rule and the Redis mark.
    """

    check_id = "gpu.validate.rented_gpu_drop"
    # a replay would count this cycle's observation twice toward consecutive_cycles
    replays_after_session_drop = False
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        rented_data = ctx.state.rented_data
        rented_executor = rented_data.executors.get(ctx.executor.uuid) if rented_data else None
        # The executor UUID is miner-reported: a rental held under another miner's hotkey is not this node's.
        if rented_executor is not None and rented_executor.miner_hotkey != ctx.miner_hotkey:
            rented_executor = None
        all_pods = list(rented_executor.pods) if rented_executor else []
        pods = [pod for pod in all_pods if pod.status in RENTED_POD_STATUSES]
        if not pods:
            event = render_message(
                Msg.NOT_RENTED, ctx=ctx, check_id=self.check_id, what={"listed_pods": len(all_pods)}
            )
            return CheckResult(passed=True, event=event)
        specs = ctx.state.specs or {}
        gpu_details = list(ctx.state.gpu_details or [])
        if await missing_gpus_under_reset(ctx, gpu_details):
            event = render_message(Msg.GPU_RESET_IN_PROGRESS, ctx=ctx, check_id=self.check_id)
            return CheckResult(passed=True, event=event)

        nvml_count = ctx.state.gpu_count
        if nvml_count is None:
            nvml_count = (specs.get("gpu") or {}).get("count", 0) or 0
        scrape_error = specs.get("gpu_scrape_error")
        rented_total = _rented_gpu_count(all_pods)
        memory = await _read_broken_uuids(ctx)
        broken_uuids, hw_uuids, updates = memory.uuids, memory.hw_uuids, memory.updates
        reset_uuids = memory.reset_uuids
        anchor_uuids = split_uuids((ctx.verified or {}).get(GPU_ANCHOR_KEY) or "")
        listed = set(_listed_uuids(gpu_details))
        anchored = set(anchor_uuids)
        has_replacements = bool(anchored - listed and listed - anchored)
        # the post below hands the listed cards to the backend's pod move before GpuAttestationIdentityCheck's turn:
        # that check judges them now, as a re-anchor, and cards it would refuse or could not read are not handed over
        withheld = await new_cards_withheld(ctx) if has_replacements else None

        def judge(reset: list[str], held_ecc: list[str] | None = None, held_hw: list[str] | None = None) -> GpuDrop | None:
            found = judge_rented_gpus(
                rented_gpu_count=rented_total,
                anchor_uuids=anchor_uuids,
                nvml_count=nvml_count,
                listed_uuids=_listed_uuids(gpu_details),
                listed_count=len(gpu_details),
                scrape_error=scrape_error,
                broken_uuids=sorted({*(broken_uuids or ()), *(held_ecc or ())}),
                hw_fault_uuids=sorted({*(hw_uuids or ()), *(held_hw or ())}),
                reset_uuids=reset,
            )
            return replace(found, withheld_fault=withheld, has_replacements=has_replacements) if found else None

        drop = judge(reset_uuids)

        devices = await read_pod_gpu_devices(ctx, pods)
        # a node-wide fault covers every pod; else a pod whose own container lacks its GPUs is its own drop
        pod_drops = {
            pod.pod_id: drop
            or pod_devices_short(
                pod, (devices or {}).get(pod.container_name), rented_total=rented_total, nvml_count=nvml_count
            )
            for pod in pods
        }

        now = datetime.now(UTC)
        now_iso = now.isoformat()
        cycle_started_iso = (now - timedelta(seconds=time.monotonic() - ctx.started_at_monotonic)).isoformat()
        # A dry run shares Redis with the live validator, so it leaves the live incidents alone.
        outcomes: list[dict[str, Any]] = []
        shown = drop
        if not settings.DRY_RUN:
            for pod in pods:
                outcome = await self._track_pod(
                    ctx,
                    pod,
                    pod_drops[pod.pod_id],
                    rented_total,
                    nvml_count,
                    now_iso,
                    cycle_started_iso,
                    broken_uuids is None,
                    hw_uuids is None,
                    devices_unread=devices is None or pod.container_name not in devices,
                    judge=judge,
                    reset_now=reset_uuids,
                    reset_cleared=memory.reset_cleared,
                    ecc_read=memory.ecc_read,
                    anchor=frozenset(split_uuids((ctx.verified or {}).get(GPU_ANCHOR_KEY) or "")),
                )
                if outcome is not None:
                    # a pod whose mark still names an uncleared reset card was judged with it
                    pod_drop = outcome.pop("drop", None)
                    if pod_drop and (not shown or pod_drop.withheld_fault):
                        shown = pod_drop
                    outcomes.append(outcome)
        drop = shown

        drop = drop or next((pod_drop for pod_drop in pod_drops.values() if pod_drop), None)
        if drop is not None:
            what = {
                "executor_uuid": ctx.executor.uuid,
                "expected_gpu_count": drop.expected,
                "visible_gpu_count": drop.visible,
                "rented_gpu_count": rented_total,
                "nvml_gpu_count": drop.nvml_count,
                "missing_uuids": drop.missing_uuids,
                "nvml_error_code": drop.nvml_error_code,
                "gpu_scrape_error": scrape_error[:MAX_SCRAPE_ERROR_CHARS]
                if isinstance(scrape_error, str)
                else None,
                "faults": drop.faults,
                "withheld_fault": drop.withheld_fault,
                "pod_gpu_devices": None if devices is None else {name: asdict(d) for name, d in devices.items()},
                "pods": outcomes,
            }
            logger.warning(
                _m("RENTED_GPU_DROP", extra=get_extra_info({**ctx.default_extra, **what}))
            )
            return CheckResult(
                passed=True,
                event=render_message(Msg.DROP, ctx=ctx, check_id=self.check_id, what=what),
                updates=updates,
            )

        if outcomes:
            what = {"executor_uuid": ctx.executor.uuid, "pods": outcomes}
            logger.info(
                _m("RENTED_GPU_RECOVERED", extra=get_extra_info({**ctx.default_extra, **what}))
            )
            return CheckResult(
                passed=True,
                event=render_message(Msg.RECOVERED, ctx=ctx, check_id=self.check_id, what=what),
                updates=updates,
            )

        event = render_message(
            Msg.OK,
            ctx=ctx,
            check_id=self.check_id,
            what={"visible_gpu_count": len(gpu_details), "nvml_gpu_count": nvml_count},
        )
        return CheckResult(passed=True, event=event, updates=updates)

    async def _track_pod(
        self,
        ctx: Context,
        pod: RentedPod,
        drop: GpuDrop | None,
        rented_total: int | None,
        nvml_count: int,
        now_iso: str,
        cycle_started_iso: str,
        memory_unread: bool = False,
        hw_unread: bool = False,
        redis_required: bool = False,
        devices_unread: bool = False,
        judge: Callable[..., GpuDrop | None] | None = None,
        reset_now: list[str] | None = None,
        reset_cleared: frozenset[str] = frozenset(),
        anchor: frozenset[str] = frozenset(),
        ecc_read: frozenset[str] = frozenset(),
    ) -> dict[str, Any] | None:
        # the Redis lock spans processes; the local one still serialises this process while Redis is down
        async with (
            _POD_LOCKS.setdefault(pod.pod_id, asyncio.Lock()),
            ctx.services.redis.rented_gpu_drop_lock(pod.pod_id) as locked,
        ):
            if locked is False or (redis_required and not locked):
                return None
            key = _key(pod.pod_id)
            redis_ok = True
            stored = None
            try:
                stored = DropMark.load(await ctx.services.redis.get(key))
            except GPU_DROP_REDIS_ERRORS:
                redis_ok = False
                self._log_redis_unavailable(ctx, pod.pod_id, "read")
                if redis_required:
                    return None
            mark = _current_mark(key, stored, redis_ok)
            # DAH-7421: the incident's reset cards stay reported until a read of their recovery action clears them; a
            # restart forgets GpuMemoryHealthCheck's streak, the mark in Redis does not. A GPU set re-anchored without
            # a card drops it whatever this read saw.
            pending = sorted(
                u for u in (mark.reset_uuids if mark else ()) if u not in reset_cleared and (not anchor or u in anchor)
            )
            reduced = mark is not None and pending != mark.reset_uuids
            if reduced:
                mark = replace(mark, reset_uuids=pending)
            reset_cards = sorted(set(reset_now or ()) | set(pending))
            # a card the incident named stays named while its own reading is missing (its ECC counter, or the whole card
            # state, which is read for every card at once), so the backend does not lower the lost GPU count for it
            # a card the GPU set was re-anchored without is no longer the pod's, as for `pending`
            held_ecc = [
                u for u in ((mark and mark.ecc_uuids) or ()) if u not in ecc_read and (not anchor or u in anchor)
            ]
            held_hw = [u for u in ((mark and hw_unread and mark.hw_uuids) or ()) if not anchor or u in anchor]
            if judge is not None and (
                not set(pending) <= set(reset_now or ()) or (drop is not None and (held_ecc or held_hw))
            ):
                # the node-wide re-judge cannot see a pod short of its own GPU devices, so that drop stands
                drop = judge(reset_cards, held_ecc, held_hw) or (drop if drop and drop.pod_devices is not None else None)

            if drop is None:
                if mark is None:
                    return None
                if mark.last_seen > cycle_started_iso:
                    # a renter's reset reported this fault after this cycle began: its clean listing may predate the fault
                    return None
                # held per card: only a card this incident named for ECC, unread this cycle, keeps it open; a mark saved
                # before it kept those cards (ecc_uuids None) still goes by the whole read
                ecc_open = bool(held_ecc) if mark.ecc_uuids is not None else memory_unread and mark.ecc
                if ecc_open or (hw_unread and mark.hw) or (devices_unread and mark.devices):
                    # no memory reading is no proof the broken card healed: keep the incident open, and its
                    # mark alive past the TTL
                    await self._save(ctx, pod.pod_id, mark, redis_ok)
                    return None
                return await self._recover(ctx, pod, mark, rented_total, nvml_count, redis_ok, now_iso, reduced)

            if mark is None:
                mark = DropMark(now_iso)
            elif mark.recovering and mark.unsent:
                mark = DropMark(now_iso, earlier=asdict(mark))
            elif mark.recovering:
                # A recovery the backend has not acknowledged is still owed: a held fault posts nothing, so the
                # next clean cycle must still find it.
                mark = DropMark(now_iso, recorded=mark.recorded, unanswered=mark.unanswered)
            else:
                mark = replace(mark, consecutive_cycles=mark.consecutive_cycles + 1)
            mark = replace(
                mark,
                ecc=mark.ecc or FAULT_ECC_UNCORRECTED in drop.faults,
                hw=mark.hw or FAULT_GPU_HW in drop.faults,
                devices=mark.devices or drop.pod_devices is not None,
                reset_uuids=reset_cards,
                # a cycle with no read (the renter-reset report) keeps the incident's unread ECC and hardware cards
                ecc_uuids=sorted({*drop.ecc_uuids, *held_ecc}),
                hw_uuids=sorted({*drop.hw_uuids, *held_hw}),
                fault_seen_at=now_iso,
            )
            answer: RentedGpuDropResponse | None = None
            posted = False
            held = drop.confirm_first and mark.consecutive_cycles < 2
            if drop.has_replacements and not drop.withheld_fault:
                drop = replace(drop, withheld_fault=await new_cards_withheld(ctx))
            evidence = drop.evidence(rented_total, pod.gpu_count)
            due = not mark.reported or mark.evidence != evidence
            if due and not held:
                report = {**asdict(drop), "observed_at": now_iso, "rented_total": rented_total}
                same = [{**queued, "observed_at": now_iso} == report for queued in mark.unsent[-2:]]
                # only this cycle's own report carries the new cards, so with cards a repeat is queued too, at most once
                if not (same and same[-1]) or (drop.has_replacements and not drop.withheld_fault):
                    kept = mark.unsent[:-1] if same == [True, True] else mark.unsent
                    mark = replace(mark, unsent=[*kept, report])
                if redis_ok:
                    # saved before the post: a restart during it, or the recovery's cycle in another process, finds the
                    # incident only in Redis
                    try:
                        await ctx.services.redis.set(
                            key, replace(mark, unanswered=True).dump(), ex=settings.RENTED_GPU_DROP_STATE_TTL_SECONDS
                        )
                    except GPU_DROP_REDIS_ERRORS:
                        self._log_redis_unavailable(ctx, pod.pod_id, "write")
                        if redis_required:
                            return None
                mark = await self._deliver_earlier(ctx, pod, mark, rented_total, nvml_count)
                if mark.earlier:
                    mark = mark.after_answer(None, evidence)
                else:
                    mark, answer = await self._deliver_unsent(ctx, pod, mark, evidence, now_iso)
                    posted = True
            await self._save(ctx, pod.pod_id, mark, redis_ok)
            return {
                "pod_id": pod.pod_id,
                "state": STATE_FAULT,
                "first_seen_at": mark.first_seen_at,
                "consecutive_cycles": mark.consecutive_cycles,
                "posted": posted,
                "delivery": answer.delivery if answer else None,
                "reported": mark.reported,
                "gpu_count": pod.gpu_count,
                "held": held,
                "drop": drop,
            }

    async def _recover(
        self,
        ctx: Context,
        pod: RentedPod,
        mark: DropMark,
        rented_total: int | None,
        nvml_count: int,
        redis_ok: bool,
        now_iso: str,
        changed: bool = False,
    ) -> dict[str, Any] | None:
        if mark.earlier and not mark.needs_recovery:
            # a held fault that posted nothing: only the earlier incident is owed
            mark, changed = DropMark(**mark.earlier), True
        if not mark.needs_recovery:
            await self._forget(ctx, pod.pod_id, mark)
            return None
        owed = replace(
            mark,
            recovering=True,
            observed_at=(mark.recovering and mark.observed_at) or now_iso,
        )
        if changed or owed != mark:
            # before the posts: a restart during them must not move the recovery to a later cycle
            await self._save(ctx, pod.pod_id, owed, redis_ok)
        saved = owed
        owed, answer = await self._deliver(ctx, pod, owed, rented_total, nvml_count)
        done = answer is not None and answer.delivery in _NO_RETRY_DELIVERIES
        if done:
            await self._forget(ctx, pod.pod_id, mark)
        elif owed != saved:
            await self._save(ctx, pod.pod_id, owed, redis_ok)
        return {
            "pod_id": pod.pod_id,
            "state": STATE_RECOVERED,
            "first_seen_at": mark.first_seen_at,
            "consecutive_cycles": mark.consecutive_cycles,
            "posted": True,
            "delivery": answer.delivery if answer else None,
            "reported": done,
            "gpu_count": pod.gpu_count,
        }

    async def _deliver(
        self, ctx: Context, pod: RentedPod, owed: DropMark, rented_total: int | None, nvml_count: int
    ) -> tuple[DropMark, RentedGpuDropResponse | None]:
        """Post what a healed incident owes, oldest first, up to the first report the backend did not take."""
        owed = await self._deliver_earlier(ctx, pod, owed, rented_total, nvml_count)
        if owed.earlier:
            return owed, None
        owed, answer = await self._deliver_unsent(ctx, pod, owed, owed.evidence)
        if owed.unsent:
            return owed, answer
        return owed, await self._post(
            ctx, pod, STATE_RECOVERED, owed, None, rented_total, nvml_count, owed.observed_at
        )

    async def _deliver_unsent(
        self, ctx: Context, pod: RentedPod, mark: DropMark, evidence: list[Any] | None, now_iso: str | None = None
    ) -> tuple[DropMark, RentedGpuDropResponse | None]:
        """Post the owed fault reports, oldest first, up to the first one the backend did not take. Only the report of
        this cycle (`now_iso`) carries the new cards: the cards listed now are not the ones an older report saw."""
        answer = None
        for report in mark.unsent:
            fault = dict(report)
            seen_at, rented_total = fault.pop("observed_at"), fault.pop("rented_total")
            drop = GpuDrop(**fault)
            cards = seen_at == now_iso and drop.has_replacements and not drop.withheld_fault
            if cards and await new_cards_withheld(ctx):
                # refused while the older reports went out: no evidence kept, so the next cycle reports again
                cards, evidence = False, None
            answer = await self._post(
                ctx, pod, STATE_FAULT, mark, drop, rented_total, drop.nvml_count, seen_at, cards=cards
            )
            mark = mark.after_answer(answer, evidence)
            if not _taken(answer):
                break
        return mark, answer

    async def _deliver_earlier(
        self, ctx: Context, pod: RentedPod, mark: DropMark, rented_total: int | None, nvml_count: int
    ) -> DropMark:
        if not mark.earlier:
            return mark
        earlier, answer = await self._deliver(ctx, pod, DropMark(**mark.earlier), rented_total, nvml_count)
        # recorded is enough: a refused "recovered" notice is not retried once the card has failed again
        return replace(mark, earlier=None if _taken(answer) else asdict(earlier))

    async def _save(self, ctx: Context, pod_id: str, mark: DropMark, redis_ok: bool) -> None:
        key = _key(pod_id)
        ttl = settings.RENTED_GPU_DROP_STATE_TTL_SECONDS
        now = time.monotonic()
        for stale in [k for k, (_, expires, _) in _LOCAL_MARKS.items() if expires <= now]:
            del _LOCAL_MARKS[stale]
        _LOCAL_MARKS[key] = (mark, now + ttl, True)
        if redis_ok:
            try:
                await ctx.services.redis.set(key, mark.dump(), ex=ttl)
                _LOCAL_MARKS[key] = (mark, now + ttl, False)
            except GPU_DROP_REDIS_ERRORS:
                self._log_redis_unavailable(ctx, pod_id, "write")

    async def _forget(self, ctx: Context, pod_id: str, mark: DropMark) -> None:
        # Deleted even when this cycle's read failed: a mark left in Redis would pass the next incident off as this one.
        key = _key(pod_id)
        _LOCAL_MARKS.pop(key, None)
        try:
            await ctx.services.redis.delete(key)
        except GPU_DROP_REDIS_ERRORS:
            self._log_redis_unavailable(ctx, pod_id, "delete")
            # Redis still holds the closed incident: remember it as closed so a new fault starts a new one. Its time lets
            # a fault the connector saves later win over this entry.
            closed = DropMark(first_seen_at="", recovering=True, fault_seen_at=mark.last_seen)
            _LOCAL_MARKS[key] = (
                closed,
                time.monotonic() + settings.RENTED_GPU_DROP_STATE_TTL_SECONDS,
                True,
            )

    async def _post(
        self,
        ctx: Context,
        pod: RentedPod,
        state: str,
        mark: DropMark,
        drop: GpuDrop | None,
        rented_total: int | None,
        nvml_count: int,
        observed_at: str,
        cards: bool = False,
    ) -> RentedGpuDropResponse | None:
        # Never fatal: a backend that is down, older (404) or raising is no answer, and the next cycle asks again.
        specs = ctx.state.specs or {}
        # cards: the anchored ones are gone, so the cards the node lists now, for the pod to move onto, and the host's
        # counts, so its recreate fits the host it is on now (DAH-7143)
        try:
            answer = await ctx.services.backend.report_rented_gpu_drop(
                pod.pod_id,
                state=state,
                executor_id=ctx.executor.uuid,
                first_seen_at=mark.first_seen_at,
                consecutive_cycles=mark.consecutive_cycles,
                expected_gpu_count=_gpus(drop.expected if drop else 0),
                visible_gpu_count=_gpus(drop.visible if drop else 0),
                missing_uuids=drop.missing_uuids if drop else [],
                nvml_error_code=drop.nvml_error_code if drop else None,
                faults=drop.faults if drop else [],
                pod_gpu_count=_gpus(pod.gpu_count),
                rented_gpu_count=_gpus(rented_total),
                nvml_gpu_count=_gpus(nvml_count),
                observed_at=observed_at,
                gpu_details=(specs.get("gpu") or {}).get("details") if cards else None,
                cpu_count=_count((specs.get("cpu") or {}).get("count")) if cards else None,
                ram_total=_count((specs.get("ram") or {}).get("total")) if cards else None,
            )
        except Exception:
            logger.warning(
                _m(
                    "RENTED_GPU_DROP_REPORT_FAILED",
                    extra=get_extra_info(
                        {**ctx.default_extra, "pod_id": pod.pod_id, "state": state}
                    ),
                ),
                exc_info=True,
            )
            return None
        return answer if isinstance(answer, RentedGpuDropResponse) else None

    @staticmethod
    def _log_redis_unavailable(ctx: Context, pod_id: str, on: str) -> None:
        logger.warning(
            _m(
                "RENTED_GPU_DROP_REDIS_UNAVAILABLE",
                extra=get_extra_info({**ctx.default_extra, "pod_id": pod_id, "on": on}),
            ),
            exc_info=True,
        )


async def report_gpus_lost_on_reset(
    redis: RedisService,
    backend: BackendClient,
    *,
    miner_hotkey: str,
    executor_id: str,
    pod_id: str,
    default_extra: dict[str, Any],
) -> None:
    # The check's own mark, so its next clean cycle posts the recovery. Only this pod: the scrape judges the others.
    if settings.DRY_RUN:
        return
    report_failed_log_message = _m(
        "RENTED_GPU_DROP_REPORT_FAILED", extra=get_extra_info({**default_extra, "state": STATE_FAULT})
    )
    # awaited from the reset's `finally` before its pending mark is removed: a raise here would lose the answer
    try:
        rented = await backend.get_rented_executors_now()
        if rented is None:
            logger.warning(report_failed_log_message)
            return
        executor = rented.executors.get(executor_id)
        if executor is None or executor.miner_hotkey != miner_hotkey:
            return
        pod = next((p for p in executor.pods if p.pod_id == pod_id and p.status in RENTED_POD_STATUSES), None)
        if pod is None:
            return
        drop = judge_rented_gpus(
            rented_gpu_count=pod.gpu_count,
            anchor_uuids=[],
            nvml_count=0,
            listed_uuids=[],
            listed_count=0,
            scrape_error=None,
        )
        # the fault path reads only these fields of a pipeline Context
        ctx = SimpleNamespace(
            services=SimpleNamespace(redis=redis, backend=backend),
            executor=SimpleNamespace(uuid=executor_id),
            default_extra=default_extra,
            state=ContextState(),
        )
        now_iso = datetime.now(UTC).isoformat()
        # nothing was read here: ecc_read stays empty and hw_unread is set, so the incident's cards stay named
        await RentedGpuDropCheck()._track_pod(
            ctx, pod, drop, _rented_gpu_count(list(executor.pods)), 0, now_iso, now_iso, hw_unread=True,
            redis_required=True,
        )
    except Exception:
        logger.warning(report_failed_log_message, exc_info=True)
