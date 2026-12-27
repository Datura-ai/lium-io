import asyncio
import json
import logging
import math
import re
import time
from contextlib import asynccontextmanager, suppress
from contextvars import ContextVar
from typing import Awaitable, Callable, Iterable, Literal, NamedTuple

import redis.asyncio as aioredis
import redis.exceptions
from datura.requests.miner_requests import ExecutorSSHInfo
from payload_models.payloads import WorkloadKind
from protocol.vc_protocol.compute_requests import ExecutorUptimeResponse, RentedMachine
from protocol.vc_protocol.validator_requests import ResetVerifiedJobReason
from pydantic import BaseModel, ValidationError
from redis.asyncio.retry import Retry  # NOT redis.retry.Retry: the sync one silently never retries
from redis.backoff import ExponentialBackoff
from services.const import GPU_MODEL_RATES, MAX_ROLLOUT_GRACE_CYCLES, SECONDS_PER_BLOCK

from core.config import settings
from core.utils import _m

MACHINE_SPEC_CHANNEL = "MACHINE_SPEC_CHANNEL"
STREAMING_LOG_CHANNEL = "STREAMING_LOG_CHANNEL"
INSPECTOR_EVENT_CHANNEL = "INSPECTOR_EVENT_CHANNEL"
RESET_VERIFIED_JOB_CHANNEL = "RESET_VERIFIED_JOB_CHANNEL"
# DAH-3338: one message per PodStatesReport chunk, published right after the cycle's spec
POD_STATES_CHANNEL = "POD_STATES_CHANNEL"
RENTED_MACHINE_PREFIX = "rented_machines_prefix"
# set with every rebuild of the hash above: before the first one a missing machine proves nothing
RENTED_MACHINES_SYNCED_KEY = "rented_machines_synced"
PENDING_PODS_PREFIX = "pending_pods_prefix"
# + executor uuid: hash of the rental probe's pod ids whose container may still be on the node. Written before
# the probe's create, cleared only once the container is gone; no TTL and kept across a restart (unlike
# PENDING_PODS_PREFIX), so the stale sweep can remove a probe container a killed teardown left behind
RENTAL_PROBE_PODS_PREFIX = "rental_probe_pods:"
# epoch seconds of the node's latest create (add_pending_pod), so a check sees a create whose pending-pod marker
# came and went between two of its reads
CREATE_STARTED_AT_PREFIX = "create_started_at"
CREATE_STARTED_AT_TTL_SECONDS = 900
# set on the pending-pod entry of a renter's create (not a filler's, a probe's or a GPU operation's)
PENDING_RENTER_CREATE = "renter"
GPU_RESET_PENDING_KIND = "gpu_reset"
GPU_RESET_RECOVERY_PREFIX = "recovery:"
# DAH-4663: a renter's own GPU clock lock in progress (a second lock, reset or create is declined meanwhile)
GPU_CLOCKS_PENDING_KIND = "gpu_clocks"
# DAH-4658: the pod of a renter GPU reset that ended a moment ago, per node, for a short TTL
GPU_RESET_RECENT_PREFIX = "gpu_reset_recent"
# DAH-4658: a rented node's last scored result, carried into a cycle where the renter's own GPU reset hides the cards
LAST_SCORED_RESULT_PREFIX = "last_scored_result"
LAST_SCORED_RESULT_TTL_SECONDS = 60 * 60
# DAH-4698: creates the backend sent that are running in this connector right now, by pod id; what is left when a
# connector starts was cut off by the restart (a redeploy recreates the connector mid-create)
INFLIGHT_BACKEND_CREATES_KEY = "inflight_backend_creates"
# DAH-5380: a renter's ContainerCreated sent but not yet answered by the backend's rent-finished, by pod id; resent
# after a reconnect, since a backend restart can drop it after the send and leave the pod PENDING
UNACKED_CONTAINER_CREATED_KEY = "unacked_container_created"
# lium-io#1952: per pod, its creates' command ids in the order the backend's messages were accepted; the last one is
# the pod's current dispatch, whichever node each runs on
CREATE_DISPATCH_ORDER_PREFIX = "create_dispatch_order:"
CREATE_DISPATCH_ORDER_TTL_SECONDS = 24 * 3600
CREATE_DISPATCH_ORDER_KEPT = 20
BACKEND_COMMAND_PREFIX = "backend_command:"
# a pod's GPU reset answers kept until their receipt (command ids), so the pod's delete drops them too
KEPT_RESET_ANSWERS_PREFIX = "kept_reset_answers:"
# DAH-5592: a create's replies that failed it for a host fault (the backend stops billing on these), by command id; sent
# again on every backend socket for HOST_FAULT_FAILURE_RESEND_SECONDS, since one the backend lost (its database and
# broker down, then a restart) is not otherwise sent again. The backend ignores a copy of one it already has.
HOST_FAULT_FAILURES_KEY = "host_fault_create_failures"
DUPLICATED_MACHINE_SET = "duplicated_machines"
RENTAL_SUCCEED_MACHINE_SET = "rental_succeed_machines"
AVAILABLE_PORT_MAPS_PREFIX = "available_port_maps"
RENTAL_PROBE_OK_PREFIX = "rental_probe_ok"
RENTAL_PROBE_FAILED_PREFIX = "rental_probe_failed"
# executor uuid -> the backend's last VerifyX EMA; the backend sends it for active and filler nodes only
VERIFYX_LAST_EMA_PREFIX = "verifyx_last_ema"
VERIFYX_LAST_EMA_TTL_SECONDS = 30 * 24 * 3600
# filler container name -> JSON list of the image digests (bare sha256) the validator started it from
FILLER_IMAGE_DIGESTS_PREFIX = "filler_image_digests:"
FILLER_IMAGE_DIGESTS_TTL_SECONDS = 30 * 24 * 3600
# filler container name -> the image repository the validator was asked to start it from (same TTL)
FILLER_IMAGE_REPOSITORY_PREFIX = "filler_image_repository:"
# A pod edit parks the pod's container under another name; the exact name this validator parked is
# recorded per executor (key + parked name) so the GPU checks never take a self-named parked
# container as ours. The edit's end shortens it to one GPU check's span; the TTL only backstops a
# validator killed mid-edit.
EDIT_PARKED_CONTAINER_PREFIX = "edit_parked_container:"
EDIT_PARKED_CONTAINER_TTL_SECONDS = 30 * 60
EDIT_PARKED_CONTAINER_AFTER_EDIT_SECONDS = 5 * 60
# executor uuid:pod id -> this validator began a kept-layer recreate of the pod there (DAH-8672). Only with it does a
# journal found on the node mean that our own recreate stopped the pod. Deleted when that recreate or the
# node check ends it; else it expires
KEPT_LAYER_SWAP_PREFIX = "kept_layer_swap:"
KEPT_LAYER_SWAP_TTL_SECONDS = 7 * 24 * 3600
# pod id -> set by the rented-pod recovery when it stops a pod or before it renames one back, cleared
# once the pod is started again (no expiry: it is the only evidence the stop was ours): a stopped
# pod_<id> it marked is its own to start next cycle, even when the rename's reply and its cleanup
# were lost with the SSH transport
STOPPED_BY_RECOVERY_PREFIX = "stopped_by_recovery:"
# its values: RENAMING only makes the pod restartable (the rename may not have applied, so the pod is
# still judged down); STOPPED also means the recovery itself stopped the pod
STOPPED_BY_RECOVERY_RENAMING = "renaming"
STOPPED_BY_RECOVERY_STOPPED = "stopped"
# executor uuid -> hash of pod id -> the run a failed start left up, set when its stop and kill both failed, so the pod
# may still run without its mount (F-31/F-37/F-15). Record and index are one field, written and dropped in one command,
# so no record exists that the node check cannot find. No expiry: dropped only once that run is confirmed stopped or
# changed. Every node check retries them, rented or not, so a pod deleted or reassigned since never strands one
HALF_STARTED_STOP_INDEX_PREFIX = "half_started_stop_index:"
# the executor uuids whose index above holds a record: written and dropped with the record, so one read a cycle tells
# every node check whether it has a pending stop, instead of one index read per node in the cycle's Redis burst
HALF_STARTED_STOP_EXECUTORS_KEY = "half_started_stop_executors"
# DAH-5904: "<executor uuid>:<filler container name>" while the cycle snapshot lists that filler on that node
RECENT_FILLER_PREFIX = "recent_filler:"
# a filler stopped for a customer rent leaves the snapshot at once but stays on the host until its delete lands:
# one cycle (~17 min) plus RENTAL_TEARDOWN_GRACE_MINUTES, with margin, from its create or the last cycle that listed it
RECENT_FILLER_TTL_SECONDS = 45 * 60
# "<executor uuid>:<filler container name>" -> set just before the validator removes that filler itself (GPU recheck,
# failed sshd), running or already stopped, and dropped if the removal fails. The backend closes the run only after
# ~30 min of missing reports; until then that container's absence is not a host kill (see filler_removed_by_validator_key).
FILLER_REMOVED_BY_VALIDATOR_PREFIX = "filler_removed_by_validator:"
FILLER_REMOVED_BY_VALIDATOR_TTL_SECONDS = 2 * 3600
# the mark's value when the host had already stopped that filler before our removal: the stop is the host's and books
FILLER_STOPPED_BY_HOST_BEFORE_REMOVAL = "stopped_by_host"
# set by a filler create whose sshd never came up in the container, cleared by one where it did or by
# SshdBootstrapCheck's re-probe in a fresh container of the same image
SSHD_BOOTSTRAP_FAILED_PREFIX = "sshd_bootstrap_failed"
# prod, 24 h: failed filler creates on a broken node came 5 min to 2.7 h apart, so 6 h outlives the
# longest gap about twice over; a stale stamp ends by itself
SSHD_BOOTSTRAP_FAILED_TTL_SECONDS = 6 * 3600


def filler_removed_by_validator_key(executor_uuid: str, filler_container: str) -> str:
    # the node plus the filler's own container (filler_<run id>, new for every run): a later filler is never covered
    return f"{FILLER_REMOVED_BY_VALIDATOR_PREFIX}{executor_uuid}:{filler_container}"


def create_started_at_key(miner_hotkey: str, executor_id: str) -> str:
    return f"{CREATE_STARTED_AT_PREFIX}:{miner_hotkey}:{executor_id}"


# VerifyX runs the validator cut off and could not clean up: hash of run_dir -> epoch, reaped before the next run
VERIFYX_STALE_RUNS_PREFIX = "verifyx_stale_runs"
VERIFYX_STALE_RUNS_TTL_SECONDS = 7 * 24 * 3600


def verifyx_stale_runs_key(miner_hotkey: str, executor_uuid: str) -> str:
    return f"{VERIFYX_STALE_RUNS_PREFIX}:{miner_hotkey}:{executor_uuid}"


def sshd_bootstrap_failed_key(miner_hotkey: str, executor_uuid: str) -> str:
    # the UUID is the miner's word: keyed with the hotkey, a node copying it cannot set or clear the owner's stamp
    return f"{SSHD_BOOTSTRAP_FAILED_PREFIX}:{miner_hotkey}:{executor_uuid}"


def sshd_bootstrap_failed_stamp(image: str, sysbox: bool) -> str:
    """The stamp's value: the failed filler create's image and runtime, which SshdBootstrapCheck re-probes each cycle."""
    return json.dumps({"image": image, "sysbox": sysbox})


async def get_or_adopt_legacy(redis, key: str, legacy_key: str):
    """`key`'s value; on a miss, the pre-hotkey `legacy_key`'s, saved under `key` with the TTL it had left
    (a deploy keeps open state, and a carried-over stamp expires when it would have)."""
    raw = await redis.get(key)
    if raw is not None:
        return raw
    raw = await redis.get(legacy_key)
    if raw is None:
        return None
    pttl_ms = await redis.pttl(legacy_key)
    if pttl_ms == -2:  # expired between the two reads
        return None
    # NX: a value written under `key` meanwhile (a newer hold or reading) is never replaced by the older legacy one
    if await redis.set(key, raw, ex=None if pttl_ms < 0 else max(1, math.ceil(pttl_ms / 1000)), nx=True):
        return raw
    return await redis.get(key)


# sshd_bootstrap.sh's verify_sshd line: sshd is installed but not running or listening
SSHD_VERIFY_FAILED_MARKER = "sshd verification failed"
# where the sshd bootstrap script is copied in a filler container
IN_CONTAINER_SSH_BOOTSTRAP_PATH = "/tmp/lium-ssh-bootstrap.sh"
VERIFIED_JOB_COUNT_KEY = "verified_job_counts"
# "hotkey:executor" -> a counter every write of that record bumps in the same transaction: a watch on a record is a watch
# on its version key, so a write to one record never aborts a transaction that read only others
VERIFIED_RECORD_VERSION_PREFIX = "verified_job_version"
# The anchor: the GPU UUID set of the executor's first successful verification, kept by every later write.
GPU_ANCHOR_KEY = "uuids"
# GPU UUID -> the verified record ("hotkey:executor") whose anchor holds the card; written with the anchor itself, so
# a card stays bound to its node for as long as that node keeps it anchored
GPU_ANCHOR_HOLDER_PREFIX = "gpu_anchor:holder"
GPU_ANCHOR_HOLDERS_BUILT_KEY = (
    "gpu_anchor:holders_built"  # the anchors recorded before the index are indexed
)
GPU_ANCHOR_HOLDERS_BUILT = (
    "1"  # the marker's value once the build is complete ("building" while it runs)
)
# "hotkey:executor" -> when its GPU identity check last passed, kept GPU_HOLDER_RELEASE_SECONDS: a holder whose key is
# gone is released, under any hotkey
GPU_IDENTITY_PASS_PREFIX = "gpu_identity:pass"
# "hotkey:executor" -> the cards (comma-separated) its last passing GPU identity check verified by NVIDIA attestation,
# written with the pass mark: only these hold against a claim under another hotkey
GPU_IDENTITY_ATTESTED_PREFIX = "gpu_identity:attested"

EXECUTORS_UPTIME_PREFIX = "executors_uptime"
NORMALIZED_SCORE_CHANNEL = "normalized_score_channel"
REVENUE_PER_GPU_TYPE_SET = "revenue_per_gpu_type"
BANNED_GUIDS = "banned_guids"
PORTION_PER_GPU_TYPE_SET = "portion_per_gpu_type"
GPU_ESTIMATES_CHANNEL = "gpu_estimates_channel"
GPU_ESTIMATES_KEY = "gpu_estimates"
INCENTIVE_SNAPSHOT_KEY = "incentive_snapshot"
# DAH-1932: every executor UUID the stale-container cleanup has run for. A UUID not in this set
# gets one cycle without container removal (see StaleContainerCleanupCheck).
CLEANUP_SEEN_EXECUTORS_SET = "cleanup_seen_executors"
# Written by the connector process, read by the validator process: they share no memory, so
# this key is how an operator's request for a cycle crosses between them.
FORCED_VALIDATION_CYCLE_KEY = "forced_validation_cycle"
# DAH-3597: one key per executor while a DinD probe miss is on record (expires with the grace TTL).
DIND_PROBE_MISS_PREFIX = "dind_probe_miss"
# DAH-3698: a port verification that failed once inside the window (first-miss grace, as DAH-3597)
PORT_VERIFY_MISS_PREFIX = "port_verify_miss"
# DAH-4537: one key per executor while an outside port probe failure is on record (a second one in a row fails it)
EXTERNAL_PROBE_MISS_PREFIX = "external_probe_miss"
# ticket-0494: one key per executor while its last DinD probe that reached the container found sysbox.
SYSBOX_VERIFIED_PREFIX = "sysbox_verified"
# DAH-5244: one key per executor with the port pairs its last completed port check verified, under which
# address/range/mappings, so a cycle deferred for disk pressure can republish them.
VERIFIED_PORTS_PREFIX = "verified_ports"
# DAH-6376: external ports a port check is probing on an executor, and ports a pod was just given there
PROBE_HELD_PORTS_PREFIX = "probe_held_ports"
POD_PORTS_PENDING_PREFIX = "pod_ports_pending"


def _pending_port_member(port: int, pod_id: str) -> str:
    return f"{port}:{pod_id}" if pod_id else str(port)


def _parse_pending_port_member(member: bytes | str) -> tuple[int, str]:
    """(port, pod id); a member written before pod ids (a bare port) has no pod."""
    port, _, pod_id = (member.decode() if isinstance(member, bytes) else member).partition(":")
    return int(port), pod_id

# DAH-5244: one key per executor counting port checks deferred in a row (":shadow" for the simulated count).
DISK_PRESSURE_DEFERRALS_PREFIX = "disk_pressure_deferrals"
# One key per executor: when this validator first found it without its recommended default image
# (epoch seconds). Opens CachedTemplateVerificationCheck's fresh-node grace.
CACHED_TEMPLATE_FIRST_UNCACHED_PREFIX = "cached_template_first_uncached"
# One key per recommended image ref: the target judged against (ref, plus digest when known) and when it
# became current. Opens CachedTemplateVerificationCheck's pre-pull window for a new or re-pushed image.
CACHED_TEMPLATE_TARGET_SINCE_PREFIX = "cached_template_target_since"
# kept while the image is a default: cycle setup renews it every cycle
CACHED_TEMPLATE_TARGET_TTL_SECONDS = 30 * 24 * 3600


class TargetSince(NamedTuple):
    since: float
    target: str
    # when the registry was read for `target`: a write from an older read never replaces it
    observed_at: float


def _parse_target_since(raw: bytes | str | None) -> TargetSince | None:
    parts = (raw.decode() if isinstance(raw, bytes) else raw or "").split(" ")
    try:
        if len(parts) == 2:  # written before observed_at was kept
            return TargetSince(float(parts[0]), parts[1], 0.0)
        if len(parts) == 3:
            return TargetSince(float(parts[0]), parts[1], float(parts[2]))
    except ValueError:
        pass
    return None


def is_same_switch_target(image_ref: str, held: str, target: str) -> bool:
    """One image: equal targets, or the same tag judged once without a digest (the registry did not answer)."""
    return held == target or image_ref in (held, target) and held.startswith(image_ref) and target.startswith(image_ref)


# The default image refs of the last job cycle: a change of the list resets every target_since key.
CACHED_TEMPLATE_DEFAULT_REFS_KEY = "cached_template_default_refs"
# One key per (miner hotkey, executor): what the rented GPU health read flagged and when (DAH-4482).
POST_RENTAL_GPU_RECHECK_PREFIX = "post_rental_gpu_recheck"
# One scheduled window is 75 blocks, about 15 minutes. A request older than a couple of sync
# ticks is stale: the operator has moved on, or the scheduled cycle covered them anyway.
FORCED_VALIDATION_CYCLE_TTL_SECONDS = 60
SCHEDULED_WINDOW_SECONDS = settings.BLOCKS_FOR_JOB * SECONDS_PER_BLOCK
# A holder keeps its cards while its pass mark lasts: longer than an active node's longest gap between passes, the
# rollout's withheld cycles plus a cycle each side.
# shortcut: cycle overrun has not been measured in prod; upgrade once the prod cycle-length line shows a cycle overrunning by more than one window.
GPU_HOLDER_RELEASE_SECONDS = (MAX_ROLLOUT_GRACE_CYCLES + 3) * SCHEDULED_WINDOW_SECONDS
# a GPU identity pin (UUID <-> identity, hardware, serial) lasts this long after the last passing anchor write
GPU_IDENTITY_PIN_TTL_SECONDS = 180 * 24 * 3600
# GPU UUID -> the card's NVML hardware fields: a description of the card, not a binding between two keys
GPU_IDENTITY_HW_KEY = "gpu_identity:hw"
GPU_IDENTITY_UUID_KEY = "gpu_identity:uuid"  # GPU UUID -> device identity
GPU_IDENTITY_ID_KEY = "gpu_identity:id"  # device identity -> GPU UUID, across executors and hotkeys
# DAH-2958: every executor uuid this validator has ever published a spec for. The express lane
# treats anything in the portal snapshot that is NOT here as never validated. Seeded by every
# cycle's publish, so one completed cycle after deploy is enough to know the whole fleet.
EXPRESS_LANE_VALIDATED_SET = "express_lane_validated_executors"
# DAH-5716: executor ids a provider asked to have checked again; the express lane pops each one
# it picks. Written by the connector process, read by the validator process.
EXPRESS_LANE_RECHECK_REQUESTS_SET = "express_lane:recheck_requests"
# shortcut: one TTL for the whole set, refreshed per request; per-id expiry if requests pile up.
EXPRESS_LANE_RECHECK_REQUESTS_TTL_SECONDS = 30 * 60
# DAH-6137: a node a check asked to recheck itself, so it asks once per window.
EXPRESS_LANE_RECHECK_ONCE_PREFIX = "express_lane:recheck_once"
# executor id -> how many times it was requested; a run ends only the request it started from (review 4510532999)
EXPRESS_LANE_RECHECK_GENERATIONS_HASH = "express_lane:recheck_generations"
RECHECK_POP_ATTEMPTS = 5
# a watched write that keeps aborting applies nothing and raises ReadChanged rather than retrying forever
WRITE_ATTEMPTS = 5


class ReadChanged(Exception):
    """A watched write found a key its caller decided on changed, or kept aborting: nothing was applied. Once the
    caller's own retries are spent it ends the run as a validator Redis fault (VALIDATOR_REDIS_UNAVAILABLE): the verdict
    is withheld, never scored, and the next cycle checks the node again."""
# When the express lane first saw a never-validated executor (epoch s), kept across validator restarts:
# an in-memory stamp restarted with every rollout and logged discovery waits of up to 25 min (5 Nov).
EXPRESS_LANE_FIRST_SEEN_PREFIX = "express_lane:first_seen"
EXPRESS_LANE_FIRST_SEEN_TTL_SECONDS = 2 * 3600
# every node's in-container reading of each endpoint, scored by time: the fleet control for that endpoint
ENDPOINT_SPEED_FLEET_PREFIX = "endpoint_speed_fleet"

# Distributed lock settings
EXECUTOR_LOCK_TIMEOUT = 30  # TTL for lock auto-release (seconds)
EXECUTOR_LOCK_BLOCKING_TIMEOUT = 10  # Time to wait for lock acquisition (seconds)
# a pod's start/remount and its pending stop's retry (pod_start_stop_lock): renewed while held, so only a dead
# holder's lock lapses, this long after it died
POD_START_STOP_LOCK_TTL = 30
# DAH-3436 (review): the per-executor CREATE lock. `create_container` sweeps every `pod_*` container it
# is not told about, so two creates on one node must not overlap: a renter's create holds this lock from
# before its call until create_container returns (executor_create_exclusion); the rental probe takes it
# without waiting, skips the node when it is held, and holds it for at most its idleness re-read budget
# plus its create deadline (rental_probe.py: 30 s + _CREATE_DEADLINE_SECONDS 300 s). The TTL outlasts
# that whole hold, so the lock cannot lapse while the probe's create is still to sweep, and a renter's
# create waits as long: the wait ends when the probe's create returns, in practice tens of seconds, and
# at the deadline on a host where the renter's own create would hang the same way. Distinct from
# `lock:executor:` (port allocation), which create_container takes itself and would deadlock on if it
# shared the key.
EXECUTOR_CREATE_LOCK_TIMEOUT = 360  # TTL (seconds)
EXECUTOR_CREATE_LOCK_BLOCKING_TIMEOUT = 360  # a renter's create waits at most this long


# DAH-7077: one sorted set of holder tokens per volume, each scored by its own deadline: a token whose holder
# died (a validator crash or restart) lapses and is dropped before the next decision; a wipe's token starts
# with "wipe:" and holds the volume alone
_ADD_VOLUME_HOLD = """
local now = tonumber(ARGV[4])
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)
for _, holder in ipairs(redis.call('ZRANGE', KEYS[1], 0, -1)) do
  if holder ~= ARGV[1] and (ARGV[2] == '1' or string.sub(holder, 1, 5) == 'wipe:') then return 0 end
end
redis.call('ZADD', KEYS[1], now + tonumber(ARGV[3]), ARGV[1])
redis.call('EXPIRE', KEYS[1], ARGV[3])
return 1
"""


def _executor_create_lock_key(executor_id: str) -> str:
    return f"lock:executor-create:{executor_id}"


# the connector's id of the create execution being run (InflightBackendCreate.create_id), set around the create
renter_create_id: ContextVar[str] = ContextVar("renter_create_id", default="")
# DAH-6992: the create being run is the backend's re-send of one a connector restart cut off (it never replied), so a
# container under the pod's name is that cut-off attempt's, started or not, and nobody was handed it
resumed_create: ContextVar[bool] = ContextVar("resumed_create", default=False)


# when the receive loop took the backend command being run, on the clock of accept_create_dispatch
command_accepted_ns: ContextVar[float] = ContextVar("command_accepted_ns", default=float("inf"))


def _renter_create_lock_token(pod_id: str, create_id: str = "") -> str:
    # names the create EXECUTION holding the lock: a late release by an earlier create of the same pod whose lock
    # lapsed must not free a retry's lock, and a restarted connector releases exactly its cut-off creates' locks
    return f"create:{pod_id}:{create_id}" if create_id else f"create:{pod_id}"

# DAH-2475: connection-pool resilience. The client used to be built with no options at all, which
# meant an UNBOUNDED pool and no retries: a wave of concurrent container creates each grabbed a fresh
# connection, and the resulting thundering herd of new TCP connects timed out ("Timeout connecting to
# server", 51/min at the 2026-07-22 08:35 wave). With no retry configured, every operation caught in
# that window failed outright — which failed the creates and put healthy nodes into launch backoff.
# Bounding the pool makes a burst QUEUE on an existing connection instead of opening a new one, and
# the retry rides out a blip that lasts less than a second.
REDIS_MAX_CONNECTIONS = 64
# Subscriptions get their own small pool. `pubsub.listen()` is a BLOCKING read on channels that are
# idle most of the time, and redis-py falls back to the connection's socket_timeout when the caller
# passes no deadline — so a subscription sharing the command pool is torn down after
# REDIS_SOCKET_TIMEOUT_SECONDS of silence, which for these channels is normal. Separate pool, no
# socket_timeout: commands still fail fast, subscriptions are allowed to wait.
REDIS_PUBSUB_MAX_CONNECTIONS = 8
# Seconds a caller waits for a pooled connection once all of them are busy. The pool MUST be a
# BlockingConnectionPool for this: the default pool raises MaxConnectionsError instead of waiting,
# and it raises from get_connection() BEFORE the retry wrapper is reached, so a bounded default pool
# would convert an overload burst into exactly the hard failures this hardening exists to remove.
# DAH-5805: since commands no longer queue on the process-wide lock (DAH-5723), a wave's burst queues
# here instead; 10 s turned that wait into ~500 "No connection available" failures an hour (whole runs
# among them). The old lock waited without limit; this waits up to a minute, still well inside a task.
REDIS_POOL_WAIT_TIMEOUT_SECONDS = 60
REDIS_SOCKET_TIMEOUT_SECONDS = 10
REDIS_CONNECT_TIMEOUT_SECONDS = 5
REDIS_RETRY_ATTEMPTS = 3
# Validate a pooled connection that has been idle this long, so a silently-dropped connection is
# discovered by the health check rather than by failing a caller's operation.
REDIS_HEALTH_CHECK_INTERVAL_SECONDS = 30

logger = logging.getLogger(__name__)

# Set by the express lane for a new node's first pass (core/express_lane.py). Every RedisService command
# runs under one process-wide lock; after a wave send hundreds of wave pipelines queue on it, and a new
# node's few reads waited behind them (69 s before one rental probe's create, 4 Nov). The first pass gets
# its own slot: its commands queue only behind other first passes.
EXPRESS_REDIS_SLOT: ContextVar[bool] = ContextVar("express_redis_slot", default=False)
_HELD_SLOT: ContextVar[asyncio.Lock] = ContextVar("redis_held_slot")


class _CommandLock:
    """The command lock: one slot for the express lane's first passes, one for everything else."""

    def __init__(self):
        self._default = asyncio.Lock()
        self._express = asyncio.Lock()

    def _slot(self) -> asyncio.Lock:
        return self._express if EXPRESS_REDIS_SLOT.get() else self._default

    async def __aenter__(self) -> None:
        lock = self._slot()
        await lock.acquire()
        _HELD_SLOT.set(lock)  # released by the slot it took, even if the flag changed meanwhile

    async def __aexit__(self, *exc) -> None:
        _HELD_SLOT.get().release()



class ConnectorLeadLost(Exception):
    """A start-up write found the lead key no longer holding this connector's token."""


class ConnectorLeadLapsed(ConnectorLeadLost):
    """The lead key expired and nobody took it: the lead keeper may still take it again (_renew_or_retake_lead)."""


class BackendCommand(BaseModel):
    state: Literal["running", "finished"]
    owner: str = ""
    responses: list[str] = []
    kept: bool = False  # a reset whose answer is kept until the backend's receipt
    # Older connectors discard every "running" record at startup. They must
    # see an empty finished answer until the current connector settles the run.
    active_reset: bool = False

    # a kept reset's request JSON: what an interrupted run's host check needs to reach the pod
    request: str | None = None

    @property
    def running(self) -> bool:
        return self.state == "running" or self.active_reset


# A kept reset's run a connector start found running: its result is unknown, so it is never run again. Stored as a
# finished command of this owner, keeping the run's request, with no responses until the host shows no step of the run
# still active; then a failed answer with the container state the host shows is stored here and replayed (compute_client).
CUT_OFF_OWNER = "cut-off"
# A copy of an acknowledged reset that waited for its claim replays the answer for this long; one that waited longer is
# dropped by RedisService.retired_resets
RETIRED_RESET_ANSWER_TTL_SECONDS = 7 * 24 * 3600

# KEYS: the command, the connector lead; ARGV: the claim, the lead token. The lead's ms left while both are held, else 0;
# -2: nobody leads
HOLDS_BACKEND_COMMAND = """
local lead = redis.call('GET', KEYS[2])
if not lead then
    return -2
end
if lead == ARGV[2] and redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('PTTL', KEYS[2])
end
return 0
"""

# KEYS: the command, the connector lead; ARGV: the claim, the lead token. -1: the lead is another connector's; -2: nobody's; 0: claimed;
# else the value already held (this claim itself when an earlier try's reply was lost)
CLAIM_BACKEND_COMMAND = """
local lead = redis.call('GET', KEYS[2])
if lead ~= ARGV[2] then
    return lead and -1 or -2
end
local held = redis.call('GET', KEYS[1])
if not held then
    if KEYS[3] then
        redis.call('SADD', KEYS[3], ARGV[3])
    end
    redis.call('SET', KEYS[1], ARGV[1])
    return 0
end
return held
"""


# KEYS: the connector lead, who led last; ARGV: the lead token. A delayed acquire may outlive its lease.
RECORD_CONNECTOR_LEAD = """
if redis.call('GET', KEYS[1]) ~= ARGV[1] then
    return 0
end
redis.call('SET', KEYS[2], ARGV[1])
return 1
"""


# KEYS: the connector lead, who led last; ARGV: the lead token, the lease in ms. Takes the vacant lead again only when no
# other connector led since: that one's claims and records need the full startup sweep
RETAKE_CONNECTOR_LEAD = """
local last = redis.call('GET', KEYS[2])
if last and last ~= ARGV[1] then
    return 0
end
return redis.call('SET', KEYS[1], ARGV[1], 'NX', 'PX', ARGV[2]) and 1 or 0
"""


class InflightBackendCreate(BaseModel):
    miner_hotkey: str
    executor_id: str
    workload_kind: WorkloadKind
    started_at_unix_seconds: int
    # which execution wrote it; each execution has its own record
    create_id: str = ""
    # DAH-5437: how many connector restarts this create has already been resumed after. The request itself is never
    # stored (it carries the renter's environment and credentials); the backend re-sends it from its own records.
    resumes: int = 0
    resume_on_restart: bool | None = None
    declined: bool = False
    completed: bool = False

    @property
    def reboot_command(self) -> str:
        return self.create_id.removeprefix("reboot:") if self.create_id.startswith("reboot:") else ""


def _inflight_create_field(pod_id: str, create_id: str) -> str:
    # one field per execution, so overlapping creates of a pod each keep their own record
    return f"{pod_id}|{create_id}" if create_id else pod_id


def _pod_of_inflight_create_field(field: str | bytes) -> str:
    if isinstance(field, bytes):
        field = field.decode()
    return field.split("|", 1)[0]


def _completed_reboot_command(raw: str | bytes) -> str:
    """The command of a recorded reboot that completed; "" for any other record, an unreadable one included."""
    try:
        record = InflightBackendCreate.model_validate_json(raw)
    except ValidationError:
        return ""
    return record.reboot_command if record.completed else ""


class RedisWrite(NamedTuple):
    """One queued write of a `RedisWrites` batch."""

    command: str
    args: tuple[str | int, ...]
    kwargs: dict[str, int | None]


class RedisWrites:
    """Writes that apply together or not at all: `RedisService.write_atomically` runs them as one
    MULTI/EXEC. A state kept in several keys (a mark and a streak, a hash and its TTL) is moved in one
    step, so a connection lost between two writes cannot leave half of it behind (DAH-2870: a
    healthy SET followed by a failed DELETE kept the old streak next to a fresh ok mark).
    Only the write commands the validator uses are offered; the methods chain."""

    def __init__(self):
        self.ops: list[RedisWrite] = []
        self.read: dict[str, str | None] = {}

    def unchanged(self, read: dict[str, str | None]) -> "RedisWrites":
        """The keys the caller decided on, as it read them: the commit applies nothing if one changed since."""
        self.read.update(read)
        return self

    def set(self, key: str, value: str, ex: int | None = None, keepttl: bool = False) -> "RedisWrites":
        self.ops.append(RedisWrite("set", (key, value), {"keepttl": True} if keepttl else {"ex": ex}))
        return self

    def delete(self, key: str) -> "RedisWrites":
        self.ops.append(RedisWrite("delete", (key,), {}))
        return self

    def hset(self, key: str, field: str, value: str) -> "RedisWrites":
        self.ops.append(RedisWrite("hset", (key, field, value), {}))
        return self

    def hdel(self, key: str, field: str) -> "RedisWrites":
        self.ops.append(RedisWrite("hdel", (key, field), {}))
        return self

    def sadd(self, key: str, elem: str) -> "RedisWrites":
        self.ops.append(RedisWrite("sadd", (key, elem), {}))
        return self

    def expire(self, key: str, seconds: int) -> "RedisWrites":
        self.ops.append(RedisWrite("expire", (key, seconds), {}))
        return self

    def __len__(self) -> int:
        return len(self.ops)


class RecentGpuReset(BaseModel):
    """DAH-4658: a renter GPU reset that ended a moment ago; a mark written before it named its GPUs has none."""

    pod_id: str
    gpu_uuids: list[str] = []


def last_scored_result_key(miner_hotkey: str, executor_id: str) -> str:
    return f"{LAST_SCORED_RESULT_PREFIX}:{miner_hotkey}:{executor_id}"


def last_scored_result_vouch_key(miner_hotkey: str, executor_id: str) -> str:
    """The job block of the last cycle that kept the node's last scored result eligible (DAH-5933)."""
    return f"{LAST_SCORED_RESULT_PREFIX}_vouch:{miner_hotkey}:{executor_id}"


def _verified_job_field(miner_hotkey: str, executor_id: str) -> str:
    """The verified record is per (miner hotkey, executor id): an executor id is unique only per hotkey, so a
    hotkey that lists another's executor id writes, resets and marks only its own record."""
    return f"{miner_hotkey}:{executor_id}"


def verified_record_version_key(field: str) -> str:
    return f"{VERIFIED_RECORD_VERSION_PREFIX}:{field}"


def queue_record_write(pipe, field: str, data: str | None) -> None:
    """The only way a verified record is written: the record (hdel when `data` is None) and its version bump in the
    same transaction, so every write watching that version aborts on it."""
    if data is None:
        pipe.hdel(VERIFIED_JOB_COUNT_KEY, field)
    else:
        pipe.hset(VERIFIED_JOB_COUNT_KEY, field, data)
    pipe.incr(verified_record_version_key(field))


def anchor_holder(miner_hotkey: str, executor_id: str) -> str:
    """The name the GPU anchor index gives a node: its verified record's field."""
    return _verified_job_field(miner_hotkey, executor_id)


def holder_executor(holder: str) -> str:
    return holder.rpartition(":")[2]


def holder_still_held(
    holder: str, last_pass: str | None, claimant: str, card: str, attested: str | None, claimed_identity: str | None
) -> bool:
    """Whether another record's anchor still holds `card` against `claimant`'s claim: while its own pass mark is there,
    and, for a claimant under another hotkey, only when the holder's last pass attested that card as the same physical
    card the claimant's attestation shows under it (`attested`, the holder's GPU_IDENTITY_ATTESTED_PREFIX value, JSON
    UUID -> identity; `claimed_identity`, the claimant's): the host picks which UUID it shows with an attested card, so
    a UUID alone is not proof the two nodes list the same card. Only the
    holder's own passes renew the mark and it lapses only by its TTL (GPU_HOLDER_RELEASE_SECONDS), so no other node's run
    releases a holder. A bare executor id (a record from before the per-hotkey key) holds none; get_verified_job_info
    moves it to its listed owner."""
    if ":" not in holder or not pass_covers(last_pass, card):
        return False
    if holder.rpartition(":")[0] == claimant.rpartition(":")[0]:
        return True
    return bool(claimed_identity) and _proof(attested, time.time()).get(card) == claimed_identity


def pass_mark(cards) -> str:
    """A holder's pass mark: the cards that pass anchored, so a later write that takes other cards gets no hold on them."""
    return json.dumps({"at": time.time(), "cards": sorted({gpu_uuid_key(u) for u in cards})})


def pass_covers(mark: str | None, card: str) -> bool:
    """Whether a holder's pass mark holds `card`. A plain timestamp (a mark from before the cards were recorded) holds
    every card until its TTL."""
    if mark is None:
        return False
    try:
        value = json.loads(mark)
    except ValueError:
        return True
    return not isinstance(value, dict) or gpu_uuid_key(card) in value.get("cards", [])


def _proof(raw: str | None, now: float) -> dict[str, str]:
    """A holder's proof (JSON UUID -> [identity, expires_at]) as the identities still in force at `now`."""
    try:
        entries = json.loads(raw or "{}")
    except ValueError:
        return {}
    if not isinstance(entries, dict):
        return {}
    return {
        u: e[0]
        for u, e in entries.items()
        if isinstance(e, list) and len(e) == 2 and isinstance(e[0], str) and isinstance(e[1], (int, float)) and e[1] > now
    }


def carried_proof(previous: str | None, attested: dict[str, str], cards, seen: dict[str, str] | None = None) -> str:
    """The proof a holder writes for `cards`: a card attested this cycle with a fresh expiry, any other with its last
    proof until that proof's own expiry, so a cycle that cannot attest a card never ends its hold sooner. A last proof
    this cycle's verified identity for the card (`seen`: UUID -> identity) contradicts is dropped, not carried."""
    now = time.time()
    try:
        old = json.loads(previous or "{}")
    except ValueError:
        old = {}
    kept = {u: i for u, i in _proof(previous, now).items() if (seen or {}).get(u, i) == i}
    return json.dumps(
        {
            u: [attested[u], int(now) + GPU_HOLDER_RELEASE_SECONDS] if u in attested else old[u]
            for u in sorted(cards)
            if u in attested or u in kept
        }
    )


def gpu_uuid_key(gpu_uuid: str) -> str:
    """A GPU UUID as the index and the anchor comparisons read it: one spelling per card."""
    return gpu_uuid.strip().lower()


def pin_spellings(prefix: str, gpu_uuid: str) -> list[str]:
    """A per-UUID pin's key (gpu_uuid_key), and the spellings a pin written before that may be under: the listed one
    and NVML's own (`GPU-` and lower-case hex), whatever spelling this node lists."""
    key = gpu_uuid_key(gpu_uuid)
    nvml = f"GPU-{key[4:]}" if key.startswith("gpu-") else key
    return list(dict.fromkeys([f"{prefix}:{key}", f"{prefix}:{gpu_uuid}", f"{prefix}:{nvml}"]))


def pin_card(key: str, value: str) -> str:
    """The card (gpu_uuid_key) a binding pin is about: the key's UUID for a UUID or hardware pin, the value for an
    identity or serial pin (those map onto a UUID)."""
    for prefix in (GPU_IDENTITY_UUID_KEY, GPU_IDENTITY_HW_KEY):
        if key.startswith(f"{prefix}:"):
            return gpu_uuid_key(key[len(prefix) + 1 :])
    return gpu_uuid_key(value)


def gpu_anchor_holder_key(gpu_uuid: str) -> str:
    return f"{GPU_ANCHOR_HOLDER_PREFIX}:{gpu_uuid_key(gpu_uuid)}"


def gpu_identity_pass_key(holder: str) -> str:
    return f"{GPU_IDENTITY_PASS_PREFIX}:{holder}"


def gpu_identity_attested_key(holder: str) -> str:
    return f"{GPU_IDENTITY_ATTESTED_PREFIX}:{holder}"


_HEX32 = re.compile(r"[0-9a-f]{32}")
_UUID_PREFIXES = re.compile(r"^(?:(?:mig|gpu)-)+")


def placeholder_uuid(gpu_uuid: str) -> bool:
    """A UUID whose 32 hex digits are all one, in any case and spacing, with or without GPU-/MIG- prefixes (in any
    order) and the dashes: a filler value, never a card's."""
    digits = _UUID_PREFIXES.sub("", "".join(gpu_uuid.split()).lower())
    digits = digits.split("/")[0].replace("-", "")
    return bool(_HEX32.fullmatch(digits)) and len(set(digits)) == 1


def anchor_uuids(record: dict | None) -> list[str]:
    listed = ((record or {}).get(GPU_ANCHOR_KEY) or "").split(",")
    return [gpu_uuid_key(u) for u in listed if u.strip() and not placeholder_uuid(u)]


def _decoded(raw) -> str | None:
    return raw.decode() if isinstance(raw, bytes) else raw


class VerifiedPortsMemory(NamedTuple):
    pairs: list[tuple[int, int]]
    measured_at: float


def _dispatch_order(raw: str | bytes | None) -> list[list]:
    """[command_id, accepted_ns] pairs, oldest acceptance first"""
    try:
        order = json.loads(raw) if raw else []
    except ValueError:
        return []
    return [e for e in order if isinstance(e, list) and len(e) == 2] if isinstance(order, list) else []


def _current_dispatch(order: list[list]) -> str:
    return order[-1][0] if order else ""


def _kept_failure(raw: str | bytes) -> dict | None:
    """a kept host-fault failure entry, or None when it is not one ({"at": seconds, "responses": [str, ...]})"""
    try:
        entry = json.loads(raw)
        at, responses = float(entry["at"]), entry["responses"]
    except (ValueError, TypeError, KeyError):
        return None
    if not isinstance(responses, list) or not all(isinstance(r, str) for r in responses):
        return None
    return {"at": at, "responses": responses}


def _saved_command_id(saved: str) -> str:
    """the command_id of a saved ContainerCreated report; "" when unreadable or not a string (never resent anyway)"""
    try:
        command_id = json.loads(saved).get("command_id")
    except (ValueError, AttributeError):
        return ""
    return command_id if isinstance(command_id, str) else ""


def _parse_pending_pods(data) -> list[dict]:
    if not data:
        return []
    data = json.loads(data)
    if isinstance(data, dict):
        return [data]
    if not isinstance(data, list):
        logger.warning(f"Unexpected data type in get_pending_pods: {type(data)}")
        return []
    return data


def _after_held_reset(cleared: dict, prev_info: dict, current_info: dict) -> dict:
    """DAH-6951: a reset held to its cycle's end, sent after later runs of the node wrote the record from the same
    `prev_info`: the reset happened first, so their writes stand on the cleared record, as when it was sent at once.
    A later run only adds to the counts and sets spec/anchor, so what it added is the difference to `prev_info`."""
    if any(current_info.get(k, 0) < prev_info.get(k, 0) for k in ("count", "failed")):
        # a later reset already landed (sent at once): the record is already as it is after both
        return current_info
    return {
        "count": current_info.get("count", 0) - prev_info.get("count", 0),
        "failed": current_info.get("failed", 0) - prev_info.get("failed", 0),
        **{
            k: current_info.get(k, "") if current_info.get(k, "") != prev_info.get(k, "") else cleared[k]
            for k in ("spec", GPU_ANCHOR_KEY)
        },
    }


def _after_pass(data: dict, prev_info: dict, current_info: dict) -> dict:
    """A pass's write, `data` (computed from `prev_info`), applied to the record as it is now: its count increment
    lands on the current counts and it sets only the spec/anchor it changed, so a write committed after `prev_info`
    was read (a reset) is never undone by the stale snapshot."""
    return {
        **{k: current_info.get(k, 0) + data[k] - prev_info.get(k, 0) for k in ("count", "failed")},
        **{
            k: data[k] if data[k] != prev_info.get(k, "") else current_info.get(k, "")
            for k in ("spec", GPU_ANCHOR_KEY)
        },
    }


class RedisService:
    def __init__(self):
        self.redis = aioredis.Redis(
            connection_pool=aioredis.BlockingConnectionPool.from_url(
                settings.get_redis_connection_url(),
                max_connections=REDIS_MAX_CONNECTIONS,
                timeout=REDIS_POOL_WAIT_TIMEOUT_SECONDS,
                socket_timeout=REDIS_SOCKET_TIMEOUT_SECONDS,
                socket_connect_timeout=REDIS_CONNECT_TIMEOUT_SECONDS,
                socket_keepalive=True,
                health_check_interval=REDIS_HEALTH_CHECK_INTERVAL_SECONDS,
                retry=Retry(ExponentialBackoff(cap=1.0, base=0.1), REDIS_RETRY_ATTEMPTS),
                retry_on_error=[redis.exceptions.ConnectionError, redis.exceptions.TimeoutError],
            )
        )
        self.pubsub_redis = aioredis.Redis(
            connection_pool=aioredis.BlockingConnectionPool.from_url(
                settings.get_redis_connection_url(),
                max_connections=REDIS_PUBSUB_MAX_CONNECTIONS,
                timeout=REDIS_POOL_WAIT_TIMEOUT_SECONDS,
                # No socket_timeout on purpose — see REDIS_PUBSUB_MAX_CONNECTIONS.
                socket_connect_timeout=REDIS_CONNECT_TIMEOUT_SECONDS,
                socket_keepalive=True,
                retry=Retry(ExponentialBackoff(cap=1.0, base=0.1), REDIS_RETRY_ATTEMPTS),
                retry_on_error=[redis.exceptions.ConnectionError, redis.exceptions.TimeoutError],
            )
        )
        # DAH-5723: only for the few methods that send two commands (SET NX then EXPIRE, INCR then EXPIRE, SET NX
        # then GET, SCAN then DEL). A single command is atomic on the server; locking each one queued every Redis
        # call of the process behind one another, 5-12 s per call during a wave.
        self.lock = _CommandLock()
        # resets whose answer this process let go (_retire_reset_answer), kept until it exits; resets are few
        self.retired_resets: set[str] = set()

    @asynccontextmanager
    async def acquire_executor_lock(
        self,
        executor_id: str,
        timeout: int = EXECUTOR_LOCK_TIMEOUT,
        blocking_timeout: int = EXECUTOR_LOCK_BLOCKING_TIMEOUT,
    ):
        """Distributed lock for executor operations to prevent race conditions."""
        lock = aioredis.lock.Lock(
            self.redis,
            f"lock:executor:{executor_id}",
            timeout=timeout,
            blocking_timeout=blocking_timeout,
        )

        try:
            async with lock:
                yield lock
        except (redis.exceptions.LockError, redis.exceptions.LockNotOwnedError) as e:
            logger.error(
                _m(
                    f"Lock error for executor {executor_id}",
                    extra={"error": str(e)},
                )
            )
            raise

    def executor_create_lock(
        self, executor_id: str, ttl_seconds: float = EXECUTOR_CREATE_LOCK_TIMEOUT
    ) -> aioredis.lock.Lock:
        """The per-executor create lock (DAH-3436, review); see EXECUTOR_CREATE_LOCK_TIMEOUT.

        Not taken here: a renter's create takes it through `executor_create_exclusion`, the rental probe
        with `acquire(blocking=False)` so it never makes a renter wait.
        """
        return aioredis.lock.Lock(
            self.redis,
            _executor_create_lock_key(executor_id),
            timeout=ttl_seconds,
            blocking_timeout=EXECUTOR_CREATE_LOCK_BLOCKING_TIMEOUT,
        )

    @asynccontextmanager
    async def executor_create_exclusion(self, executor_id: str, pod_id: str):
        """Hold the per-executor create lock around a renter's create_container (DAH-3436, review).

        The lock keeps the rental probe off a node whose rent is being created (the probe's sweep would
        remove the renter's `pod_*` container) and makes a renter's create wait while the probe's create
        is on the host, at most EXECUTOR_CREATE_LOCK_BLOCKING_TIMEOUT (a second renter create on the same
        executor waits behind the first the same way). A lock that cannot be taken (Redis unreachable, or
        still held at the deadline) is logged and the create goes ahead: the validator's own housekeeping
        never refuses a renter. Yields whether the lock is held. A release after the TTL passed
        (LockNotOwnedError) is expected for a slow create and ignored.
        """
        lock = self.executor_create_lock(executor_id)
        held = False
        try:
            held = bool(await lock.acquire(token=_renter_create_lock_token(pod_id, renter_create_id.get())))
            if not held:
                logger.warning(
                    _m(f"Create lock for executor {executor_id} still held at the deadline; creating without it")
                )
        except Exception as e:
            logger.warning(
                _m(
                    f"Create lock for executor {executor_id} could not be taken; creating without it",
                    extra={"error": str(e)},
                )
            )
        try:
            yield held
        finally:
            if held:
                try:
                    await lock.release()
                except Exception as e:
                    logger.debug(
                        _m(
                            f"Create lock for executor {executor_id} was not released",
                            extra={"error": str(e)},
                        )
                    )

    @asynccontextmanager
    async def pod_start_stop_lock(self, slot: str):
        """Held by every start and remount of one pod and by its pending half-started stop's retry, in the validator
        and the connector alike (separate processes), so their work on one pod runs in turn. Waits while another
        holder has it. Yields False when Redis is unreachable: a start goes ahead (it never refuses a renter), a stop's
        retry stays pending. Not the safety of the stop itself, which a lapsed lease cannot break: that is the pod's
        host start lock, which the retry's fenced stop must take (docker_service._fenced_stop_command)."""
        lock = aioredis.lock.Lock(self.redis, f"lock:pod_start_stop:{slot}", timeout=POD_START_STOP_LOCK_TTL, sleep=0.2)
        try:
            held = bool(await lock.acquire())
        except (redis.exceptions.RedisError, OSError) as e:
            logger.warning(_m(f"Pod start/stop lock {slot} could not be taken", extra={"error": str(e)}))
            held = False
        renewer = asyncio.create_task(self._renew_pod_start_stop_lock(lock, slot)) if held else None
        try:
            yield held
        finally:
            if renewer is not None:
                renewer.cancel()
            if held:
                with suppress(redis.exceptions.RedisError, OSError):  # lapsed: no longer ours to release
                    await lock.release()

    async def _renew_pod_start_stop_lock(self, lock: aioredis.lock.Lock, slot: str) -> None:
        while True:
            await asyncio.sleep(POD_START_STOP_LOCK_TTL / 3)
            try:
                await lock.reacquire()
            except redis.exceptions.LockNotOwnedError:
                logger.error(_m(f"Pod start/stop lock {slot} lapsed while held"))
                return
            except (redis.exceptions.RedisError, OSError) as e:
                logger.warning(_m(f"Pod start/stop lock {slot} renewal failed", extra={"error": str(e)}))

    @asynccontextmanager
    async def rented_gpu_drop_lock(self, pod_id: str):
        # The validator's cycle and the connector's renter reset both write the pod's drop mark: a recovery whose
        # reply lands after a renewed fault was saved would delete that fault.
        # yields True (held), False (another holder kept it past the wait) or None (Redis unreachable)
        lock = aioredis.lock.Lock(self.redis, f"lock:rented_gpu_drop:{pod_id}", timeout=60, blocking_timeout=30)
        held: bool | None = None
        try:
            held = bool(await lock.acquire())
        except (redis.exceptions.RedisError, OSError) as e:
            logger.warning(_m(f"Rented GPU drop lock for pod {pod_id} could not be taken", extra={"error": str(e)}))
        try:
            yield held
        finally:
            if held:
                with suppress(redis.exceptions.RedisError, OSError):  # past its TTL the lock is no longer ours
                    await lock.release()

    async def release_cut_off_create_lock(
        self, executor_id: str, pod_id: str, create_id: str, lead_key: str, lead_token: bytes | str
    ) -> None:
        """The create lock a create cut off by a connector restart still holds, released if it is that create's.

        The connector that held it is gone, so nothing releases it before its TTL: the backend's re-send of the
        same create would wait out the rest of EXECUTOR_CREATE_LOCK_TIMEOUT (up to 6 min) and renters deleted the
        pod first. A lock with another token (the rental probe's, another pod's create, or another create of this pod)
        is left alone.
        """
        key = _executor_create_lock_key(executor_id)
        try:
            async with self.redis.pipeline(transaction=True) as pipe:
                while True:
                    try:
                        await self._watch_connector_lead(pipe, lead_key, lead_token)
                        await pipe.watch(key)
                        token = _renter_create_lock_token(pod_id, create_id)
                        if await pipe.get(key) not in (token, token.encode()):
                            return
                        pipe.multi()
                        pipe.delete(key)
                        await pipe.execute()
                        return
                    except redis.exceptions.WatchError:
                        # Renewal changes the lead key too. Recheck both owners.
                        continue
        except ConnectorLeadLost:
            raise
        except Exception as e:
            # the lock lapses at its TTL as before; the re-send only waits longer
            logger.warning(_m("Could not release a cut-off create's lock", extra={"pod_id": pod_id, "error": str(e)}))

    async def publish(self, channel: str, message: dict) -> int:
        """Publish a message to a Redis channel; returns how many subscribers received it."""
        return await self.redis.publish(channel, json.dumps(message))

    async def subscribe(self, *channel: str):
        """Subscribe to a Redis channel. Caller MUST `await pubsub.aclose()` when it stops reading —
        the connection returns to the pool only then, and the pool is bounded."""
        pubsub = self.pubsub_redis.pubsub()
        try:
            await pubsub.subscribe(*channel)
        except BaseException:
            # SUBSCRIBE acquires the pooled connection before it sends, and the caller never receives
            # this pubsub, so nothing else can return the connection to the bounded pool.
            await pubsub.aclose()
            raise
        return pubsub

    async def request_forced_validation_cycle(self) -> None:
        # The TTL is the backstop, not the normal path: the request is cleared when a cycle
        # starts. It bounds a request that outlives its purpose -- a validator that is down,
        # or a stale replica still serving the key after the delete.
        await self.redis.set(
            FORCED_VALIDATION_CYCLE_KEY, "1", ex=FORCED_VALIDATION_CYCLE_TTL_SECONDS
        )

    async def mark_executors_validated(self, executor_ids: list[str]) -> None:
        """DAH-2958: remember that a spec was published for these executors (one round-trip)."""
        if executor_ids:
            await self.redis.sadd(EXPRESS_LANE_VALIDATED_SET, *executor_ids)

    async def get_validated_executors(self) -> set[str]:
        members = await self.smembers(EXPRESS_LANE_VALIDATED_SET)
        return {m.decode() if isinstance(m, bytes) else m for m in members}

    async def request_executor_recheck(self, executor_id: str) -> None:
        async with self.lock:
            await self.redis.hincrby(EXPRESS_LANE_RECHECK_GENERATIONS_HASH, executor_id, 1)
            await self.redis.sadd(EXPRESS_LANE_RECHECK_REQUESTS_SET, executor_id)
            for key in (EXPRESS_LANE_RECHECK_REQUESTS_SET, EXPRESS_LANE_RECHECK_GENERATIONS_HASH):
                await self.redis.expire(key, EXPRESS_LANE_RECHECK_REQUESTS_TTL_SECONDS)

    async def request_executor_recheck_once(self, executor_id: str, ttl_seconds: int) -> bool:
        """Queue a recheck unless this one already queued one in the last ttl_seconds; True when queued."""
        async with self.lock:
            key = f"{EXPRESS_LANE_RECHECK_ONCE_PREFIX}:{executor_id}"
            fresh = await self.redis.set(key, "1", ex=ttl_seconds, nx=True)
        if fresh:
            await self.request_executor_recheck(executor_id)
        return bool(fresh)

    async def get_executor_recheck_requests(self) -> set[str]:
        members = await self.smembers(EXPRESS_LANE_RECHECK_REQUESTS_SET)
        return {m.decode() if isinstance(m, bytes) else m for m in members}

    async def get_executor_recheck_generation(self, executor_id: str) -> int:
        return int(await self.redis.hget(EXPRESS_LANE_RECHECK_GENERATIONS_HASH, executor_id) or 0)

    async def pop_executor_recheck_request(self, executor_id: str, generation: int | None = None) -> None:
        """Ends the request; with a generation, only if no newer request for the node came in since it was read.
        The check and the removal are one WATCH/MULTI transaction: a request landing in between aborts it. Raises
        when neither the removal nor a newer request could be confirmed, so the caller keeps its own state."""
        for _ in range(RECHECK_POP_ATTEMPTS):
            try:
                async with self.redis.pipeline(transaction=True) as pipe:
                    if generation is not None:
                        await pipe.watch(EXPRESS_LANE_RECHECK_GENERATIONS_HASH)
                        current = await pipe.hget(EXPRESS_LANE_RECHECK_GENERATIONS_HASH, executor_id)
                        if int(current or 0) != generation:
                            return  # a newer request came in: it stays for the next run
                    pipe.multi()
                    pipe.srem(EXPRESS_LANE_RECHECK_REQUESTS_SET, executor_id)
                    pipe.hdel(EXPRESS_LANE_RECHECK_GENERATIONS_HASH, executor_id)
                    await pipe.execute()
                    return
            except redis.exceptions.WatchError:
                continue  # review 4523252183: the hash is shared, so another node's request aborts it too: re-read
        raise RuntimeError(f"recheck request of {executor_id} not ended after {RECHECK_POP_ATTEMPTS} attempts")

    async def express_first_seen(self, executor_ids: list[str], now: float) -> dict[str, float]:
        """When the express lane first saw each executor (epoch s): SET NX keeps the first sighting,
        so a restarted validator reads the stamp the previous process wrote. One round trip."""
        keys = [f"{EXPRESS_LANE_FIRST_SEEN_PREFIX}:{executor_id}" for executor_id in executor_ids]
        async with self.redis.pipeline(transaction=False) as pipe:
            for key in keys:
                pipe.set(key, repr(now), ex=EXPRESS_LANE_FIRST_SEEN_TTL_SECONDS, nx=True)
            pipe.mget(keys)
            *_, values = await pipe.execute()
        return {
            executor_id: float(value)
            for executor_id, value in zip(executor_ids, values, strict=True)
            if value is not None
        }

    async def record_endpoint_speed(self, endpoint: str, member: str, now: float, window_seconds: float) -> None:
        """One node's reading of an endpoint into that endpoint's fleet window; older readings drop out."""
        key = f"{ENDPOINT_SPEED_FLEET_PREFIX}:{endpoint}"
        async with self.redis.pipeline(transaction=False) as pipe:
            pipe.zadd(key, {member: now})
            pipe.zremrangebyscore(key, "-inf", now - window_seconds)
            pipe.expire(key, int(window_seconds * 2))
            await pipe.execute()

    async def endpoint_speeds_since(self, endpoint: str, since: float) -> list[str]:
        members = await self.redis.zrangebyscore(f"{ENDPOINT_SPEED_FLEET_PREFIX}:{endpoint}", since, "+inf")
        return [m.decode() if isinstance(m, bytes) else m for m in members]

    async def is_forced_validation_cycle_requested(self) -> bool:
        return await self.get(FORCED_VALIDATION_CYCLE_KEY) is not None

    async def clear_forced_validation_cycle_request(self) -> None:
        await self.delete(FORCED_VALIDATION_CYCLE_KEY)

    @staticmethod
    def _dind_probe_miss_key(miner_hotkey: str, executor_id: str) -> str:
        return f"{DIND_PROBE_MISS_PREFIX}:{miner_hotkey}:{executor_id}"

    async def record_dind_probe_miss(self, miner_hotkey: str, executor_id: str, ttl_seconds: int) -> bool:
        """Record a DinD probe miss; True when none was on record (the first inside the window).

        SET NX EX records and answers in one call, so two cycles cannot both read "first".
        """
        return bool(
            await self.redis.set(
                self._dind_probe_miss_key(miner_hotkey, executor_id), "1", ex=ttl_seconds, nx=True
            )
        )

    async def clear_dind_probe_miss(self, miner_hotkey: str, executor_id: str) -> None:
        """Forget the recorded miss: the probe reached its container again."""
        await self.delete(self._dind_probe_miss_key(miner_hotkey, executor_id))

    async def record_port_verify_miss(self, miner_hotkey: str, executor_id: str, ttl_seconds: int) -> bool:
        """Record a failed port verification; True when none was on record (the first inside the window).
        A repeat restarts the window, so a miss that persists earns no fresh grace when it would have expired.
        A passing verification does not clear it: only the window running out does."""
        key = f"{PORT_VERIFY_MISS_PREFIX}:{miner_hotkey}:{executor_id}"
        async with self.lock:
            if await self.redis.set(key, "1", ex=ttl_seconds, nx=True):
                return True
            await self.redis.expire(key, ttl_seconds)
            return False

    async def record_external_probe_miss(self, miner_hotkey: str, executor_id: str, ttl_seconds: int) -> bool:
        """Record an outside port probe failure; True when none was on record (the first in a row).
        A repeat restarts the window, so a failure that persists never earns a fresh first reading."""
        key = f"{EXTERNAL_PROBE_MISS_PREFIX}:{miner_hotkey}:{executor_id}"
        async with self.lock:
            if await self.redis.set(key, "1", ex=ttl_seconds, nx=True):
                return True
            await self.redis.expire(key, ttl_seconds)
            return False

    async def clear_external_probe_miss(self, miner_hotkey: str, executor_id: str) -> None:
        """The outside prober reached the node: forget the failure on record."""
        await self.delete(f"{EXTERNAL_PROBE_MISS_PREFIX}:{miner_hotkey}:{executor_id}")

    @staticmethod
    def _sysbox_verified_key(miner_hotkey: str, executor_id: str) -> str:
        return f"{SYSBOX_VERIFIED_PREFIX}:{miner_hotkey}:{executor_id}"

    async def record_sysbox_verified(self, miner_hotkey: str, executor_id: str, ttl_seconds: int) -> None:
        """A DinD probe reached its container and sysbox worked; remembered for ttl_seconds."""
        await self.redis.set(self._sysbox_verified_key(miner_hotkey, executor_id), "1", ex=ttl_seconds)

    async def clear_sysbox_verified(self, miner_hotkey: str, executor_id: str) -> None:
        """A DinD probe reached its container and sysbox did not work: forget the earlier pass."""
        await self.delete(self._sysbox_verified_key(miner_hotkey, executor_id))

    async def is_sysbox_verified(self, miner_hotkey: str, executor_id: str) -> bool:
        return await self.get(self._sysbox_verified_key(miner_hotkey, executor_id)) is not None

    async def hold_probe_ports(self, executor_id: str, external_ports: set[int], ttl_seconds: int) -> None:
        """A port check binds these external ports on the executor until it releases them (or the TTL ends)."""
        key = f"{PROBE_HELD_PORTS_PREFIX}:{executor_id}"
        await self.redis.delete(key)
        if external_ports:
            await self.redis.sadd(key, *external_ports)
            await self.redis.expire(key, ttl_seconds)

    async def release_probe_ports(self, executor_id: str) -> None:
        await self.redis.delete(f"{PROBE_HELD_PORTS_PREFIX}:{executor_id}")

    async def probe_held_ports(self, executor_id: str) -> set[int]:
        return {int(port) for port in await self.redis.smembers(f"{PROBE_HELD_PORTS_PREFIX}:{executor_id}")}

    async def record_pending_pod_ports(
        self, executor_id: str, external_ports: list[int], ttl_seconds: int, pod_id: str = ""
    ) -> None:
        """A pod was just given these external ports; the backend's rental list may not show them yet.
        Each port expires on its own (sorted-set score = expiry time), so a later pod never extends an earlier one's.
        A member is `port:pod_id`, so the pod's own create skips none of them and failure releases them early."""
        if not external_ports:
            return
        key = f"{POD_PORTS_PENDING_PREFIX}:{executor_id}"
        expires_at = time.time() + ttl_seconds
        await self.redis.zadd(key, {_pending_port_member(port, pod_id): expires_at for port in external_ports})
        await self.redis.expire(key, ttl_seconds)

    async def pending_pod_ports(self, executor_id: str) -> set[int]:
        return {port for port, _ in await self.pending_pod_port_claims(executor_id)}

    async def pending_pod_port_claims(self, executor_id: str) -> list[tuple[int, str]]:
        """(port, pod id) of every claim that has not expired."""
        key = f"{POD_PORTS_PENDING_PREFIX}:{executor_id}"
        now = time.time()
        await self.redis.zremrangebyscore(key, "-inf", now)
        return [_parse_pending_port_member(m) for m in await self.redis.zrangebyscore(key, now, "+inf")]

    async def release_pending_pod_ports(
        self, executor_id: str, pod_id: str, lead: tuple[str, bytes | str] | None = None
    ) -> None:
        """Release ports from a failed create."""
        key = f"{POD_PORTS_PENDING_PREFIX}:{executor_id}"

        async def claimed() -> list:
            return [m for m in await self.redis.zrange(key, 0, -1) if _parse_pending_port_member(m)[1] == pod_id]

        if lead is not None:
            await self._remove_under_lead(lead, "zrem", key, claimed)
        elif mine := await claimed():
            await self.redis.zrem(key, *mine)

    @staticmethod
    def _verified_ports_key(miner_hotkey: str, executor_id: str) -> str:
        return f"{VERIFIED_PORTS_PREFIX}:{miner_hotkey}:{executor_id}"

    async def record_verified_ports(
        self, miner_hotkey: str, executor_id: str, identity: str, pairs: list[tuple[int, int]], ttl_seconds: int
    ) -> None:
        """What a completed port check verified (an empty list included: a known failure is never replaced by an
        older success), under `identity` (address, range, mappings); a republish never refreshes it."""
        payload = {"identity": identity, "pairs": [list(p) for p in pairs], "measured_at": time.time()}
        await self.set(self._verified_ports_key(miner_hotkey, executor_id), json.dumps(payload), ex=ttl_seconds)

    async def last_verified_ports(
        self, miner_hotkey: str, executor_id: str, identity: str
    ) -> VerifiedPortsMemory | None:
        """The last completed check's pairs when they were measured under the same identity, else None."""
        raw = await self.get(self._verified_ports_key(miner_hotkey, executor_id))
        if raw is None:
            return None
        try:
            data = json.loads(raw)
            if data["identity"] != identity:
                return None
            return VerifiedPortsMemory(
                pairs=[(int(i), int(e)) for i, e in data["pairs"]], measured_at=float(data["measured_at"])
            )
        except (TypeError, ValueError, KeyError):
            return None

    @staticmethod
    def _disk_pressure_deferrals_key(miner_hotkey: str, executor_id: str, shadow: bool) -> str:
        suffix = ":shadow" if shadow else ""
        return f"{DISK_PRESSURE_DEFERRALS_PREFIX}{suffix}:{miner_hotkey}:{executor_id}"

    async def disk_pressure_deferrals(self, miner_hotkey: str, executor_id: str, *, shadow: bool) -> int:
        raw = await self.get(self._disk_pressure_deferrals_key(miner_hotkey, executor_id, shadow))
        try:
            return int(raw) if raw is not None else 0
        except (TypeError, ValueError):
            return 0

    async def record_disk_pressure_deferral(
        self, miner_hotkey: str, executor_id: str, *, shadow: bool, ttl_seconds: int
    ) -> int:
        """One more port check deferred (or, shadow, one that would have been); the new count. INCR, so two
        cycles never take the same slot of the bounded streak."""
        key = self._disk_pressure_deferrals_key(miner_hotkey, executor_id, shadow)
        async with self.lock:
            count = await self.redis.incr(key)
            await self.redis.expire(key, ttl_seconds)
        return int(count)

    async def clear_disk_pressure_deferrals(self, miner_hotkey: str, executor_id: str, *, shadow: bool) -> None:
        """A port check completed: the streak of deferrals ends."""
        await self.delete(self._disk_pressure_deferrals_key(miner_hotkey, executor_id, shadow))

    async def first_uncached_at(self, executor_id: str, now: float, ttl_seconds: int) -> float:
        """When this validator first found the executor without its recommended image (epoch s).

        SET NX keeps the first sighting, so every later cycle inside the TTL reads the same instant.
        """
        return await self._first_seen(f"{CACHED_TEMPLATE_FIRST_UNCACHED_PREFIX}:{executor_id}", now, ttl_seconds)

    async def target_current_since(
        self, image_ref: str, target: str, now: float, ttl_seconds: int, observed_at: float | None = None
    ) -> float:
        """When `target` became the recommended image this validator judges `image_ref` against (epoch s).

        Cycle setup calls it once per image with the cycle's registry snapshot (`observed_at` = when that was
        read); a check calls it only for a missing key or a change it read from the registry mid-cycle. A tag
        moved away and back is current again from its return. A target read before the held one never replaces
        it: that caller gets `now`, so a check judged on older data is pending, never zeroed. WATCH makes the
        read and the write one step; no network call runs inside it.
        """
        observed_at = now if observed_at is None else observed_at
        key = f"{CACHED_TEMPLATE_TARGET_SINCE_PREFIX}:{image_ref}"
        while True:
            async with self.redis.pipeline(transaction=True) as pipe:
                await pipe.watch(key)
                held = _parse_target_since(await pipe.get(key))
                if held is not None and is_same_switch_target(image_ref, held.target, target):
                    since = held.since
                    stored = held.target if "@" in held.target else target
                    if stored == held.target and observed_at <= held.observed_at:
                        return since
                    observed_at = max(observed_at, held.observed_at)
                elif held is not None and held.observed_at > observed_at:
                    return now
                else:
                    since, stored = now, target
                pipe.multi()
                pipe.set(key, f"{since!r} {stored} {observed_at!r}", ex=ttl_seconds)
                try:
                    await pipe.execute()
                except redis.exceptions.WatchError:
                    continue
                return since

    async def held_target_since(self, image_ref: str) -> TargetSince | None:
        """The target the switch window of `image_ref` runs for, and when it started; a plain read."""
        return _parse_target_since(await self.redis.get(f"{CACHED_TEMPLATE_TARGET_SINCE_PREFIX}:{image_ref}"))

    async def note_default_image_refs(self, refs: Iterable[str]) -> None:
        """Record this cycle's default image refs. When the list changes, every ref loses its target_since key and
        gets a new window: a ref that left can return, and nodes that recommended it now get another default."""
        current = set(refs)
        if not current:
            return
        async with self.lock:
            previous = {r.decode() if isinstance(r, bytes) else r for r in await self.redis.smembers(CACHED_TEMPLATE_DEFAULT_REFS_KEY)}
            async with self.redis.pipeline(transaction=True) as pipe:
                for ref in (previous | current) if previous and previous != current else ():
                    pipe.delete(f"{CACHED_TEMPLATE_TARGET_SINCE_PREFIX}:{ref}")
                pipe.delete(CACHED_TEMPLATE_DEFAULT_REFS_KEY)
                pipe.sadd(CACHED_TEMPLATE_DEFAULT_REFS_KEY, *current)
                await pipe.execute()

    async def _first_seen(self, key: str, now: float, ttl_seconds: int) -> float:
        # SET NX keeps the first sighting, so every later cycle inside the TTL reads the same instant.
        async with self.lock:
            await self.redis.set(key, repr(now), ex=ttl_seconds, nx=True)
            value = await self.redis.get(key)
        return float(value) if value is not None else now

    async def set(self, key: str, value: str, ex: int | None = None, nx: bool = False) -> bool:
        """Set a key-value pair in Redis; `ex` is the key's lifetime in seconds (none = no expiry). With `nx`
        the write happens only when `key` does not exist; returns whether it was written."""
        return bool(await self.redis.set(key, value, ex=ex, nx=nx))

    async def add_volume_hold(self, key: str, token: str, exclusive: bool, ex: int, now: float | None = None) -> bool:
        """Adds `token` with a deadline `ex` seconds on (or renews its own) in one atomic step and returns True,
        unless another live token that is a wipe holds the volume, or `exclusive` is asked and any other live
        token does. Tokens past their deadline are dropped first."""
        now = time.time() if now is None else now
        return bool(await self.redis.eval(_ADD_VOLUME_HOLD, 1, key, token, "1" if exclusive else "0", ex, now))

    async def remove_volume_hold(self, key: str, token: str) -> None:
        """Drops only this token: the other holders keep the volume."""
        await self.redis.zrem(key, token)

    async def get(self, key: str):
        """Get a value by key from Redis."""
        return await self.redis.get(key)

    async def incr(self, key: str, ex: int | None = None) -> int:
        """Increment a counter and return its new value; `ex` is a lifetime in seconds."""
        async with self.lock:
            value = await self.redis.incr(key)
            if ex is not None:
                await self.redis.expire(key, ex)
            return int(value)

    async def pttl(self, key: str) -> int:
        """Milliseconds `key` has left; -1 with no expiry, -2 when it does not exist."""
        return await self.redis.pttl(key)

    async def mset(self, values: dict[str, str]) -> None:
        await self.redis.mset(values)

    async def mget(self, keys: list[str]) -> list:
        """Several GETs in one round trip; None for a missing key."""
        if not keys:
            return []
        return await self.redis.mget(keys)

    async def read_and_take(self, key: str, taken_key: str) -> tuple:
        """`key` and `taken_key` read in one MULTI that also deletes `taken_key`: a value read is never read again."""
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.get(key)
            pipe.get(taken_key)
            pipe.delete(taken_key)
            value, taken, _ = await pipe.execute()
        return value, taken

    async def delete(self, key: str):
        """Remove a key from Redis."""
        await self.redis.delete(key)

    async def expire(self, key: str, seconds: int):
        """Set (or refresh) a key's time to live."""
        await self.redis.expire(key, seconds)

    async def persist(self, key: str):
        """Remove a key's time to live, so it stays until deleted."""
        await self.redis.persist(key)

    async def sadd(self, key: str, elem: str) -> int:
        """Add an element to a set in Redis. Returns 1 when it was not there yet, 0 when it was."""
        return await self.redis.sadd(key, elem)

    async def srem(self, key: str, elem: str):
        """Remove an element from a set in Redis."""
        await self.redis.srem(key, elem)

    async def is_elem_exists_in_set(self, key: str, elem: str):
        """Check an element exists or not in a set in Redis."""
        return await self.redis.sismember(key, elem)

    async def smembers(self, key: str):
        return await self.redis.smembers(key)

    async def smembers_many(self, keys: list[str]) -> list:
        """Several SMEMBERS in one round trip, in the order of `keys`."""
        if not keys:
            return []
        async with self.redis.pipeline(transaction=False) as pipe:
            for key in keys:
                pipe.smembers(key)
            return await pipe.execute()

    async def lpush(self, key: str, element: bytes):
        """Add an element to a list in Redis."""
        await self.redis.lpush(key, element)

    async def lrange(self, key: str) -> list[bytes]:
        """Get all elements from a list in Redis in order."""
        return await self.redis.lrange(key, 0, -1)

    async def llen(self, key: str) -> int:
        """Number of elements in a list in Redis."""
        return await self.redis.llen(key)

    async def lrem(self, key: str, element: bytes, count: int = 0):
        """Remove elements from a list in Redis."""
        await self.redis.lrem(key, count, element)

    async def ltrim(self, key: str, max_length: int):
        """Trim the list to maintain a maximum length."""
        await self.redis.ltrim(key, 0, max_length - 1)

    async def lpop(self, key: str) -> bytes:
        """Remove and return the first element (last inserted) from a list in Redis."""
        return await self.redis.lpop(key)

    async def rpop(self, key: str) -> bytes:
        """Remove and return the last element (first inserted) from a list in Redis."""
        return await self.redis.rpop(key)

    async def hset(self, key: str, field: str, value: str):
        await self.redis.hset(key, field, value)

    async def hget(self, key: str, field: str):
        return await self.redis.hget(key, field)

    async def hmget(self, key: str, fields: list[str]) -> list:
        """Several fields of one hash in one round trip; None for a missing field."""
        if not fields:
            return []
        return await self.redis.hmget(key, fields)

    async def hgetall(self, key: str):
        return await self.redis.hgetall(key)

    async def hdel(self, key: str, *fields: str):
        await self.redis.hdel(key, *fields)

    async def _hdel_if_unchanged(self, key: str, field: str | bytes, value: str | bytes) -> None:
        await self.redis.eval(
            "if redis.call('HGET', KEYS[1], ARGV[1]) == ARGV[2] then return redis.call('HDEL', KEYS[1], ARGV[1]) end return 0",
            1,
            key,
            field,
            value,
        )

    async def mark_half_started_stop(self, executor_uuid: str, field: str, record: str) -> None:
        """The pending stop's record and its executor's entry in the pending set, in one MULTI/EXEC."""
        await self.write_atomically(
            RedisWrites()
            .hset(f"{HALF_STARTED_STOP_INDEX_PREFIX}{executor_uuid}", field, record)
            .sadd(HALF_STARTED_STOP_EXECUTORS_KEY, executor_uuid)
        )

    async def forget_half_started_stop(self, executor_uuid: str, field: str | None) -> None:
        """Drops the record (none: only a stale set entry) and, when it was the executor's last one, its set entry.
        Watched: a record written meanwhile aborts the drop of the set entry and the step is redone."""
        index = f"{HALF_STARTED_STOP_INDEX_PREFIX}{executor_uuid}"
        async with self.redis.pipeline(transaction=True) as pipe:
            while True:
                try:
                    await pipe.watch(index)
                    remaining = await pipe.hlen(index) - (1 if field and await pipe.hexists(index, field) else 0)
                    pipe.multi()
                    if field:
                        pipe.hdel(index, field)
                    if remaining == 0:
                        pipe.srem(HALF_STARTED_STOP_EXECUTORS_KEY, executor_uuid)
                    await pipe.execute()
                    return
                except redis.exceptions.WatchError:
                    continue

    async def half_started_stop_executors(self) -> frozenset[str]:
        """The executors with a pending half-started stop, in one round trip; complete only once this process has run
        backfill_half_started_stop_executors."""
        members = await self.redis.smembers(HALF_STARTED_STOP_EXECUTORS_KEY)
        return frozenset(m.decode() if isinstance(m, bytes) else m for m in members)

    async def backfill_half_started_stop_executors(self) -> None:
        """Adds every executor whose index holds a record to the pending set (records written before the set
        existed or by an earlier release run since, e.g. a rollback). Run once per process, no stored marker: a marker
        would outlive a rollback whose release writes records without set entries. Idempotent: an entry for an index
        emptied meanwhile only costs that node one index read, which drops it."""
        async for key in self.redis.scan_iter(match=f"{HALF_STARTED_STOP_INDEX_PREFIX}*", count=1000):
            key = key.decode() if isinstance(key, bytes) else key
            if await self.redis.hlen(key):
                await self.redis.sadd(HALF_STARTED_STOP_EXECUTORS_KEY, key.removeprefix(HALF_STARTED_STOP_INDEX_PREFIX))

    async def write_atomically(self, writes: RedisWrites) -> None:
        """Apply every write in `writes` as one MULTI/EXEC, or none of them.

        The server applies the queued commands at EXEC as one unit, so a connection lost before EXEC
        reaches it applies nothing, and one lost after it applies all of it (the client raises either
        way; the caller sees "this transition did not happen" or the whole transition). The server
        refusing one command is a bug in the batch, not a Redis state.

        The keys the caller decided on (`writes.unchanged`) are watched and re-read first: if one changed since the
        caller read it, nothing is applied and ReadChanged is raised, so the caller decides again on what is there
        now. A change before the commit aborts it and the retry re-reads; after WRITE_ATTEMPTS aborts, ReadChanged.
        """
        if not (writes or writes.read):
            return
        async with self.redis.pipeline(transaction=True) as pipe:
            for _ in range(WRITE_ATTEMPTS):
                try:
                    if writes.read:
                        await pipe.watch(*writes.read)
                        now = [_decoded(v) for v in await pipe.mget(list(writes.read))]
                        if now != list(writes.read.values()):
                            raise ReadChanged("a key the write was decided on changed since it was read")
                        # with nothing to write too: only EXEC confirms the watched keys held until now
                        pipe.multi()
                    for write in writes.ops:
                        getattr(pipe, write.command)(*write.args, **write.kwargs)
                    await pipe.execute()
                    return
                except redis.exceptions.WatchError:
                    continue
        raise ReadChanged(f"the decided keys kept changing: {WRITE_ATTEMPTS} commits aborted")

    async def clear_by_pattern(self, pattern: str):
        async with self.lock:
            async for key in self.redis.scan_iter(match=pattern):
                await self.redis.delete(key.decode())

    async def keep_host_fault_failure(self, command_id: str, responses: list[str]) -> None:
        await self.hset(HOST_FAULT_FAILURES_KEY, command_id, json.dumps({"at": time.time(), "responses": responses}))

    async def saved_command_failures(self, command_id: str, max_age_seconds: float) -> list[str]:
        raw = await self.hget(HOST_FAULT_FAILURES_KEY, command_id)
        entry = _kept_failure(raw) if raw else None
        if entry is None:
            return []
        return entry["responses"] if time.time() - entry["at"] <= max_age_seconds else []

    async def recent_host_fault_failures(self, max_age_seconds: float) -> list[str]:
        """The kept replies younger than `max_age_seconds`, oldest command first; older ones are dropped, and so is
        an unreadable one: left in place it would fail every read and hold back every valid one with it. Only the
        entry that was read goes: a reply saved for the command meanwhile stays for the next read."""
        kept, now = [], time.time()
        for command_id, raw in (await self.hgetall(HOST_FAULT_FAILURES_KEY)).items():
            entry = _kept_failure(raw)
            if entry is None:
                logger.error(_m("Dropping an unreadable kept host-fault create failure", extra={"command_id": str(command_id)}))
                await self._hdel_if_unchanged(HOST_FAULT_FAILURES_KEY, command_id, raw)
            elif now - entry["at"] > max_age_seconds:
                await self._hdel_if_unchanged(HOST_FAULT_FAILURES_KEY, command_id, raw)
            else:
                kept.append(entry)
        return [response for entry in sorted(kept, key=lambda e: e["at"]) for response in entry["responses"]]

    async def add_rented_pod(self, executor: ExecutorSSHInfo, pod_id: str, container_name: str, miner_hotkey: str = ""):
        # The rental's identity goes on its own container: writing it on the entry would re-attribute the
        # entry's other pods (and legacy containers that carry none) to this one's executor and miner.
        container = {"name": container_name, "pod_id": pod_id, "executor_id": str(executor.uuid)}
        if miner_hotkey:
            container["miner_hotkey"] = miner_hotkey
        rented_machine = await self.get_rented_machine(executor)
        if not rented_machine:
            rented_machine = {"owner_flag": False, "containers": [container], "executor_id": container["executor_id"]}
            if miner_hotkey:
                rented_machine["miner_hotkey"] = miner_hotkey
        else:
            rented_machine["containers"].append(container)
        await self.hset(RENTED_MACHINE_PREFIX, f"{executor.address}:{executor.port}", json.dumps(rented_machine))

    async def remove_rented_machine(self, executor: ExecutorSSHInfo, container_name: str | None = None):
        if not container_name:
            await self.hdel(RENTED_MACHINE_PREFIX, f"{executor.address}:{executor.port}")
        else:
            rented_machine = await self.get_rented_machine(executor)
            if not rented_machine:
                return
            rented_machine["containers"] = [item for item in rented_machine["containers"] if item["name"] != container_name]
            if not rented_machine["containers"]:
                await self.hdel(RENTED_MACHINE_PREFIX, f"{executor.address}:{executor.port}")
            else:
                await self.hset(RENTED_MACHINE_PREFIX, f"{executor.address}:{executor.port}", json.dumps(rented_machine))

    async def replace_rented_machines(self, machines: list[RentedMachine]) -> None:
        """Swap in the backend's whole list at once, so a reader never sees the hash half rebuilt."""
        writes = RedisWrites().delete(RENTED_MACHINE_PREFIX)
        for machine in machines:
            writes.hset(
                RENTED_MACHINE_PREFIX, f"{machine.executor_ip_address}:{machine.executor_ip_port}", machine.model_dump_json()
            )
        await self.write_atomically(writes.set(RENTED_MACHINES_SYNCED_KEY, "1"))

    async def rented_machines_synced(self) -> bool:
        return bool(await self.get(RENTED_MACHINES_SYNCED_KEY))

    async def get_rented_machine(self, executor: ExecutorSSHInfo) -> dict | None:
        data = await self.hget(RENTED_MACHINE_PREFIX, f"{executor.address}:{executor.port}")
        if not data:
            return None

        data = json.loads(data)
        
        # check if the data is new structure
        if "containers" in data:
            containers = data.get("containers", [])
            containers = [container for container in containers if container.get("name", "").strip()]
            if not containers:
                return None
            return {**data, "owner_flag": data.get("owner_flag", False), "containers": containers}
        
        # check if the data is old structure
        container_name: str = data.get("container_name", "")
        owner_flag: bool = data.get("owner_flag", False)
        if not container_name or not container_name.strip():
            return None
        return {"owner_flag": owner_flag, "containers": [{"name": container_name}]}

    async def rented_pod_ids(self) -> frozenset[str]:
        """pods whose container the rented-machine cache lists, i.e. a create that finished"""
        return frozenset(await self.rented_pod_executors())

    async def rented_pod_executors(self) -> "dict[str, set[tuple[str, str]]]":
        locations: dict[str, set[tuple[str, str]]] = {}
        for raw in (await self.hgetall(RENTED_MACHINE_PREFIX)).values():
            try:
                machine = json.loads(raw)
                containers = machine.get("containers") or []
            except (ValueError, AttributeError):
                continue
            for container in containers:
                if not isinstance(container, dict):
                    continue
                if container.get("pod_id") and str(container.get("name", "")).strip():
                    # a container's own identity (add_rented_pod) wins; the entry's is only for ones that carry none
                    source = container if "executor_id" in container else machine
                    locations.setdefault(container["pod_id"], set()).add(
                        (str(source.get("miner_hotkey") or ""), str(source.get("executor_id") or ""))
                    )
        return locations

    async def add_executor_uptime(self, machine: ExecutorUptimeResponse):
        await self.hset(EXECUTORS_UPTIME_PREFIX, f"{machine.executor_ip_address}:{machine.executor_ip_port}", str(machine.uptime_in_minutes))

    async def get_executor_uptime(self, executor: ExecutorSSHInfo) -> int:
        try:
            data = await self.hget(EXECUTORS_UPTIME_PREFIX, f"{executor.address}:{executor.port}")
            if not data:
                return 0
            return int(data)
        except Exception as e:
            logger.error(_m("Error getting executor uptime: {e}", extra={"error": e}), exc_info=True)
            return 0

    async def hold_reset_recovery(
        self, miner_hotkey: str, executor_id: str, pod_id: str, recovery_id: str, gpu_uuids: list[str],
        recorded_at: str = "",
    ) -> None:
        """Refresh one delete guard across retries without replacing the original reset's mark."""
        def refresh(marks: list[dict]) -> list[dict]:
            guard = {"pod_id": pod_id, "kind": GPU_RESET_PENDING_KIND, "request_id": recovery_id}
            others = [mark for mark in marks if not guard.items() <= mark.items()]
            return [*others, {**guard, "time": int(time.time()), "gpu_uuids": gpu_uuids, "recorded_at": recorded_at}]

        await self._update_pending_pods(miner_hotkey, executor_id, refresh)

    async def release_reset_recovery(
        self, miner: str, executor: str, pod: str, request: str, recorded_at: str
    ) -> None:
        """A delayed retry must never clear the guard of a newer stop."""
        match = {"pod_id": pod, "kind": GPU_RESET_PENDING_KIND, "request_id": request, "recorded_at": recorded_at}
        await self._update_pending_pods(
            miner, executor, lambda marks: [mark for mark in marks if not match.items() <= mark.items()]
        )

    async def add_pending_pod(
        self,
        miner_hotkey: str,
        executor_id: str,
        pod_id: str,
        kind: str | None = None,
        gpu_uuids: list[str] | None = None,
        command_id: str = "",
        synthetic_probe: bool = False,
        is_filler_create: bool = False,
        request_id: str | None = None,
    ):
        now = int(time.time())
        # a renter's pod being created: the validation cycle on the node stops its GPU and network tests for it
        # (RentedMidCycleCheck); the validator's own probe, a filler and a GPU reset or clock operation are not one
        is_renter_create = kind is None and not synthetic_probe and not is_filler_create

        item: dict = {"time": now, "pod_id": pod_id}
        if is_renter_create:
            item[PENDING_RENTER_CREATE] = True
        if kind:
            # DAH-4658: "gpu_reset" marks a renter's own GPU reset, which the rented GPU checks skip
            item["kind"] = kind
        if gpu_uuids:
            item["gpu_uuids"] = list(gpu_uuids)
        if command_id:
            item["command_id"] = command_id
        if request_id is not None:
            item["request_id"] = request_id

        def stamp() -> RedisWrites:
            # read at each try: a retry after a newer create's EXEC must not write an older time over its stamp
            writes = RedisWrites()
            if is_renter_create:
                # only a renter's create stamps: the validator's own rental probe, a filler and a GPU reset or clock
                # operation keep their marker but leave no stamp, since none is a rental being created
                writes.set(
                    create_started_at_key(miner_hotkey, executor_id), str(time.time()), ex=CREATE_STARTED_AT_TTL_SECONDS
                )
            return writes

        # lium-io#1952: a new dispatch (a reboot, an edit, a retry) supersedes the success saved for an older one;
        # replayed while this one runs, the backend would complete this one with the old container's ports. Read
        # before the mark is published: a newer dispatch's success saved after it is never the one deleted
        superseded = await self.hget(UNACKED_CONTAINER_CREATED_KEY, pod_id) if command_id else None
        # read after the report: a dispatch the backend sent after this one saves only after it is current, so the
        # report read above is never its own. One sent before the current one supersedes nothing: it paused on its
        # way here while the newer one, maybe on another node, saved its success
        if superseded is not None and await self.current_create_dispatch(pod_id) not in ("", command_id):
            superseded = None
        # every entry: a write must not drop a build past 30 min that the orphan sweep still spares. One step with
        # the stamp: a marker written without it would abort the caller before its cleanup and leave the marker behind
        await self._update_pending_pods(miner_hotkey, executor_id, lambda pending_pods: [*pending_pods, item], stamp)
        if superseded is not None and _saved_command_id(superseded) != command_id:
            await self.remove_unacked_container_created(pod_id, superseded)

    async def clear_failed_reboot_marker(
        self, miner_hotkey: str, executor_id: str, pod_id: str, command_id: str, lead_key: str, lead_token: bytes | str
    ) -> None:
        # No rent receipt here. Leave other dispatches, port reservations and reset marks alone.
        def keep(item: dict) -> bool:
            return item.get("pod_id") != pod_id or item.get("command_id") != command_id or bool(item.get("kind"))

        await self._update_pending_pods(
            miner_hotkey, executor_id, lambda items: [i for i in items if keep(i)], lead=(lead_key, lead_token)
        )

    async def remove_pending_pod(
        self,
        miner_hotkey: str,
        executor_id: str,
        pod_id: str,
        command_id: str = "",
        kind: str | None = None,
        *,
        created: bool = False,
        request_id: str | None = None,
        lead: tuple[str, bytes | str] | None = None,
    ):
        """Every pending mark of the pod, or only its marks of `kind` when given. command_id given (a rent-finished
        bound to one dispatch): only that dispatch's flag and saved report go, and ones that carry no id (written
        before ids); a reboot's own create keeps its flag and report. `lead` given (the startup sweep): each write
        holds only while that connector still leads, else ConnectorLeadLost"""

        def other_dispatch(item_command_id: str) -> bool:
            return bool(command_id and item_command_id and item_command_id != command_id)

        def keep(item: dict) -> bool:
            # a gpu_reset/gpu_clocks mark carries no command_id: a bound receipt never clears one
            return (
                item.get("pod_id", "") != pod_id
                or other_dispatch(item.get("command_id", ""))
                or bool(command_id and item.get("kind"))
                or (kind is not None and item.get("kind") != kind)
                or (kind == GPU_RESET_PENDING_KIND and item.get("request_id") != request_id)
            )

        await self._update_pending_pods(
            miner_hotkey, executor_id, lambda pending_pods: [item for item in pending_pods if keep(item)],
            receipt=(pod_id, command_id) if created and kind is None else None, lead=lead,
        )
        # Receipts already retired the saved result atomically above. Successful
        # allocations keep their ports until expiry for offers queued before the receipt.
        if kind is None and not created:
            await self._remove_unacked_container_created_unless(pod_id, other_dispatch, lead)
            await self.release_pending_pod_ports(executor_id, pod_id, lead)

    async def accept_create_dispatch(
        self, pod_id: str, command_id: str, accepted_ns: int, create: InflightBackendCreate | None = None,
        lead: tuple[str, bytes | str] | None = None,
    ) -> None:
        """Records a create the backend sent, placed by `accepted_ns`, the time the receive loop took its message: the
        latest acceptance is the pod's current dispatch, however late its record lands (a write retried after a Redis
        error cannot put an older dispatch above a newer one). A command id seen before (a redelivery) keeps its
        place: a late duplicate of an older dispatch never becomes current again."""
        key = f"{CREATE_DISPATCH_ORDER_PREFIX}{pod_id}"
        async with self.redis.pipeline(transaction=True) as pipe:
            while True:
                try:
                    if lead is not None:
                        await self._watch_connector_lead(pipe, *lead)
                    await pipe.watch(key)
                    order = _dispatch_order(await pipe.get(key))
                    first = command_id not in (e[0] for e in order)
                    if first:
                        order = sorted([*order, [command_id, accepted_ns]], key=lambda e: e[1])
                    pipe.multi()
                    if first and create:
                        pipe.hset(INFLIGHT_BACKEND_CREATES_KEY, _inflight_create_field(pod_id, create.create_id), create.model_dump_json())
                    pipe.set(key, json.dumps(order[-CREATE_DISPATCH_ORDER_KEPT:]), ex=CREATE_DISPATCH_ORDER_TTL_SECONDS)
                    await pipe.execute()
                    return
                except redis.exceptions.WatchError:
                    continue

    async def current_create_dispatch(self, pod_id: str) -> str:
        """The command id of the pod's create the backend sent last; "" when none was recorded."""
        return _current_dispatch(_dispatch_order(await self.get(f"{CREATE_DISPATCH_ORDER_PREFIX}{pod_id}")))

    async def create_accepted_since(self, pod_id: str, accepted_ns: float) -> bool:
        """Whether the backend sent a create (a reboot, an edit) of the pod after the command taken at accepted_ns."""
        order = _dispatch_order(await self.get(f"{CREATE_DISPATCH_ORDER_PREFIX}{pod_id}"))
        return bool(order) and order[-1][1] > accepted_ns

    async def _watch_connector_lead(self, pipe, key: str, token: bytes | str) -> None:
        await pipe.watch(key)
        current = await pipe.get(key)
        encode = self.redis.get_encoder().encode
        if token and current is None:
            raise ConnectorLeadLapsed(key)
        if not token or encode(current) != encode(token):
            raise ConnectorLeadLost(key)

    async def _remove_under_lead(
        self, lead: tuple[str, bytes | str], command: str, key: str, members: Callable[[], Awaitable[list]]
    ) -> None:
        """Removes what `members` reads from `key` in one transaction with the lead check: after a handoff it can be
        the new leader's."""
        async with self.redis.pipeline(transaction=True) as pipe:
            while True:
                try:
                    await self._watch_connector_lead(pipe, *lead)
                    await pipe.watch(key)
                    found = await members()
                    pipe.multi()
                    if found:
                        getattr(pipe, command)(key, *found)
                    else:
                        pipe.ping()  # the lead is checked at EXEC on an empty read too
                    await pipe.execute()
                    return
                except redis.exceptions.WatchError:
                    continue

    async def _update_pending_pods(
        self,
        miner_hotkey: str,
        executor_id: str,
        change: Callable[[list[dict]], list[dict]],
        also: Callable[[], RedisWrites] | None = None,
        *,
        receipt: tuple[str, str] | None = None,
        lead: tuple[str, bytes | str] | None = None,
    ) -> None:
        """Read, change and write one executor's pending list as one WATCH/MULTI transaction: a concurrent add or
        remove makes EXEC fail and the change rerun on the new list, so neither write is lost (lium-io#1952).
        `also()`, built again at each try, is written in the same EXEC."""
        field = f"{miner_hotkey}:{executor_id}"
        async with self.redis.pipeline(transaction=True) as pipe:
            while True:
                try:
                    await pipe.watch(PENDING_PODS_PREFIX)
                    if lead is not None:
                        await self._watch_connector_lead(pipe, *lead)
                    pending_pods = change(_parse_pending_pods(await pipe.hget(PENDING_PODS_PREFIX, field)))
                    # A second startup must see either the replayable success and its
                    # reboot record or neither, even if the receipt loses its EXEC reply.
                    retire = RedisWrites()
                    if receipt:
                        pod, command = receipt
                        await pipe.watch(UNACKED_CONTAINER_CREATED_KEY)
                        saved = await pipe.hget(UNACKED_CONTAINER_CREATED_KEY, pod)
                        saved_id = _saved_command_id(saved) if saved else ""
                        if saved and (not command or not saved_id or command == saved_id):
                            retire.hdel(UNACKED_CONTAINER_CREATED_KEY, pod)
                        completed = {
                            _completed_reboot_command(record)
                            for f, record in (await pipe.hgetall(INFLIGHT_BACKEND_CREATES_KEY)).items()
                            if _pod_of_inflight_create_field(f) == pod
                        }
                        if command:
                            reboot_ids = {command}
                            # a completed reboot whose success a later one replaced has nothing left to deliver: no
                            # receipt of its own comes, and its mark would hold the pod's repair off until it expires
                            replaced = completed - {saved_id, ""}
                            pending_pods = [
                                item for item in pending_pods
                                if item.get("pod_id") != pod or item.get("kind") or item.get("command_id") not in replaced
                            ]
                        else:
                            # an id-less receipt answers the pod's finished reboots, not only the one a saved success
                            # names (it may be gone or carry no id); one accepted and still running keeps its record
                            reboot_ids = {saved_id} | completed
                        for reboot_id in sorted(reboot_ids - {""}):
                            retire.hdel(INFLIGHT_BACKEND_CREATES_KEY, _inflight_create_field(pod, f"reboot:{reboot_id}"))
                    pipe.multi()
                    for write in retire.ops:
                        getattr(pipe, write.command)(*write.args, **write.kwargs)
                    if pending_pods:
                        pipe.hset(PENDING_PODS_PREFIX, field, json.dumps(pending_pods))
                    else:
                        pipe.hdel(PENDING_PODS_PREFIX, field)
                    for write in also().ops if also else ():
                        getattr(pipe, write.command)(*write.args, **write.kwargs)
                    await pipe.execute()
                    return
                except redis.exceptions.WatchError:
                    continue

    async def _remove_unacked_container_created_unless(
        self, pod_id: str, keep: Callable[[str], bool], lead: tuple[str, bytes | str] | None = None
    ) -> None:
        """keep: called with the saved report's command_id. The delete compares the whole saved report, so one a
        newer dispatch saved after the read is never the one deleted."""

        async def removable() -> str | bytes | None:
            saved = await self.hget(UNACKED_CONTAINER_CREATED_KEY, pod_id)
            return None if saved is None or keep(_saved_command_id(saved)) else saved

        if lead is not None:

            async def field() -> list[str]:
                return [pod_id] if await removable() is not None else []

            await self._remove_under_lead(lead, "hdel", UNACKED_CONTAINER_CREATED_KEY, field)
            return
        if (saved := await removable()) is None:
            return
        await self.remove_unacked_container_created(pod_id, saved)

    async def claim_backend_command(
        self, command_id: str, claim: str, lead_key: str, lead_token: bytes | str,
        kept_pod_id: str | None = None,
    ) -> BackendCommand | None:
        """None: claimed (by this call, or by an earlier try of it whose reply was lost). Raises ConnectorLeadLost when
        lead_key no longer holds lead_token: a superseded connector never leaves a claim after the new leader's sweep."""
        # no expiry: a run outlasting any TTL (a frozen process) must never let a resend start a second run; a dead
        # process's claim is cleared on the next connector start
        key = f"{BACKEND_COMMAND_PREFIX}{command_id}"
        # A restart must never find a kept claim without the pod index used to retire it.
        if kept_pod_id is not None:
            held = await self.redis.eval(
                CLAIM_BACKEND_COMMAND, 3, key, lead_key, f"{KEPT_RESET_ANSWERS_PREFIX}{kept_pod_id}",
                claim, lead_token, command_id,
            )
        else:
            held = await self.redis.eval(CLAIM_BACKEND_COMMAND, 2, key, lead_key, claim, lead_token)
        if held == -2:
            raise ConnectorLeadLapsed(lead_key)
        if held == -1:
            raise ConnectorLeadLost(lead_key)
        if held == 0:
            return None
        existing = BackendCommand.model_validate_json(held)
        return None if existing == BackendCommand.model_validate_json(claim) else existing

    async def holds_backend_command(
        self, command_id: str, claim: str, lead_key: str, lead_token: bytes | str
    ) -> float | None:
        """Right before a run: while this connector still leads and the command still holds this run's claim (a new
        leader's start may have cut it off), the time.monotonic() until which that lead surely lasts, else None."""
        # taken before the call: a reply delayed past the lead's expiry then reads as expired, never as still held
        asked_at = time.monotonic()
        lead_ms = await self.redis.eval(
            HOLDS_BACKEND_COMMAND, 2, f"{BACKEND_COMMAND_PREFIX}{command_id}", lead_key, claim, lead_token
        )
        if lead_ms == -2:
            raise ConnectorLeadLapsed(lead_key)
        return asked_at + lead_ms / 1000 if lead_ms > 0 else None

    async def _replace_under_lead(self, command_id, expected, replacement, lead_key, lead_token, ttl=0):
        written = await self.redis.eval(
            """
            local lead = redis.call('GET', KEYS[2])
            if lead ~= ARGV[3] then
                return lead and -1 or -2
            end
            if redis.call('GET', KEYS[1]) == ARGV[1] then
                if ARGV[2] == '' then
                    return redis.call('DEL', KEYS[1])
                end
                if ARGV[4] ~= '0' then
                    return redis.call('SET', KEYS[1], ARGV[2], 'EX', ARGV[4])
                end
                return redis.call('SET', KEYS[1], ARGV[2])
            end
            """,
            2,
            f"{BACKEND_COMMAND_PREFIX}{command_id}",
            lead_key,
            expected,
            replacement,
            lead_token,
            ttl,
        )
        if written == -2:
            raise ConnectorLeadLapsed(lead_key)
        return written

    async def answer_cut_off_reset(
        self, command_id: str, answer: str, lead_key: str, lead_token: bytes | str
    ) -> BackendCommand | None:
        """Stores answer as the only response of a cut-off reset that has none; the command as stored afterwards (None:
        dropped meanwhile). A concurrent resend's answer, stored first, is the one kept."""
        raw = await self.redis.get(f"{BACKEND_COMMAND_PREFIX}{command_id}")
        if raw is None:
            return None
        held = BackendCommand.model_validate_json(raw)
        if held.owner == CUT_OFF_OWNER and not held.responses:
            value = held.model_copy(update={"responses": [answer]}).model_dump_json()
            # compared with the raw value read: written only while nothing changed it
            written = await self._replace_under_lead(command_id, raw, value, lead_key, lead_token)
            if written == -1:
                return None
            if written:
                return BackendCommand.model_validate_json(value)
            raw = await self.redis.get(f"{BACKEND_COMMAND_PREFIX}{command_id}")
            return None if raw is None else BackendCommand.model_validate_json(raw)
        return held

    async def get_backend_command(self, command_id: str) -> BackendCommand | None:
        """the command's claim or cached answer, read without claiming it"""
        existing = await self.redis.get(f"{BACKEND_COMMAND_PREFIX}{command_id}")
        return None if existing is None else BackendCommand.model_validate_json(existing)

    async def update_backend_command(
        self, command_id: str, claim: str, value: str, ttl: int
    ) -> bool:
        """ttl 0 keeps the value until it is deleted. False: the claim was no longer this one, nothing was written. A
        repeat of a write that landed (its reply lost) finds its own value and counts as written."""
        # Compare ownership atomically: a stale job must not touch a retry's claim.
        written = await self.redis.eval(
            """
            if redis.call('GET', KEYS[1]) == ARGV[1] then
                if ARGV[2] == '' then
                    return redis.call('DEL', KEYS[1])
                end
                if ARGV[3] == '0' then
                    return redis.call('SET', KEYS[1], ARGV[2])
                end
                return redis.call('SET', KEYS[1], ARGV[2], 'EX', ARGV[3])
            elseif ARGV[2] ~= '' and redis.call('GET', KEYS[1]) == ARGV[2] then
                return 1
            end
            """,
            1,
            f"{BACKEND_COMMAND_PREFIX}{command_id}",
            claim,
            value,
            ttl,
        )
        return written is not None  # no match returns nil; a DEL or SET returns its reply

    async def save_reset_progress(self, command_id: str, outcomes: str | None, targets: list[str] | None = None) -> None:
        """Keep evidence for exactly the lifetime of the unanswered command, including a lead change."""
        key = f"{BACKEND_COMMAND_PREFIX}{command_id}"
        async with self.redis.pipeline(transaction=True) as pipe:
            while True:
                try:
                    await pipe.watch(key)
                    raw = await pipe.get(key)
                    command = BackendCommand.model_validate_json(raw) if raw else None
                    if not command or not command.kept or command.responses:
                        if outcomes is None:
                            raise RuntimeError("Reset no longer pending")
                        return
                    if outcomes is None and not command.running:
                        raise RuntimeError("Reset no longer running")
                    pipe.multi()
                    if outcomes is None:
                        # The host may be the only witness if the connector exits before saving progress.
                        pipe.set(f"reset_stop_pending:{command_id}", json.dumps(targets) if targets else "1")
                    else:
                        pipe.set(f"reset_progress:{command_id}", outcomes)
                    await pipe.execute()
                    return
                except redis.exceptions.WatchError:
                    continue

    async def drop_kept_reset_answer(self, pod_id: str, command_id: str) -> None:
        """A receipt: the backend has the result, a resend would only replay it."""
        await self._retire_reset_answer(f"{KEPT_RESET_ANSWERS_PREFIX}{pod_id}", command_id)

    async def _retire_reset_answer(
        self, index_key: str, command_id: str, *, deleted: bool = False, lead: tuple[str, bytes | str] | None = None
    ) -> None:
        """Kept on for queued resends (RETIRED_RESET_ANSWER_TTL_SECONDS). A delete or an abandoned check needs only an
        empty answer."""
        while (value := await self.redis.get(f"{BACKEND_COMMAND_PREFIX}{command_id}")) is not None:
            command = BackendCommand.model_validate_json(value)
            if not deleted and command.running:
                return
            self.retired_resets.add(command_id)  # before the write: it can land with its reply lost
            retired = value
            if deleted or (command.owner == CUT_OFF_OWNER and not command.responses):
                retired = BackendCommand(state="finished").model_dump_json()
            if lead is None:
                written = await self.update_backend_command(command_id, value, retired, RETIRED_RESET_ANSWER_TTL_SECONDS)
            else:
                written = await self._replace_under_lead(
                    command_id, value, retired, *lead, ttl=RETIRED_RESET_ANSWER_TTL_SECONDS
                )
                if written == -1:
                    raise ConnectorLeadLost(lead[0])
            if written:
                break
        self.retired_resets.add(command_id)
        await self.redis.delete(f"reset_progress:{command_id}")
        await self.redis.delete(f"reset_stop_pending:{command_id}")
        await self.redis.srem(index_key, command_id)

    async def drop_kept_reset_answers_of_pod(self, pod_id: str) -> None:
        key = f"{KEPT_RESET_ANSWERS_PREFIX}{pod_id}"
        for command_id in await self.redis.smembers(key):
            if isinstance(command_id, bytes):
                command_id = command_id.decode()
            await self._retire_reset_answer(key, command_id, deleted=True)

    async def keep_only_awaited_reset_answers(
        self, awaited: frozenset[str], lead_key: str, lead_token: bytes | str
    ) -> None:
        """The backend's list on connect: an answer it no longer awaits is never resent, so it goes. Only while this
        connector leads: a superseded one's list is older than the resets its successor took."""
        async for key in self.redis.scan_iter(match=f"{KEPT_RESET_ANSWERS_PREFIX}*", count=100):
            for command_id in await self.redis.smembers(key):
                if isinstance(command_id, bytes):
                    command_id = command_id.decode()
                if command_id not in awaited:
                    await self._retire_reset_answer(key, command_id, lead=(lead_key, lead_token))

    async def clear_running_backend_commands(self, lead_key: str, lead_token: bytes | str) -> dict[str, str]:
        """A connector start: a running claim lets its command run again, except a kept reset's. That run may still be
        going in a frozen process the lead passed from, so it is marked cut off (finished, no responses, its request
        kept): it is never rerun, and it is answered once the host shows no step of it still active.

        Each write holds only while lead_key still holds lead_token: a start that lost the lead mid-way (a retry after
        a stall) never touches the claims of the connector leading now. A refused write raises ConnectorLeadLost, so
        the start is retried under the current lead and never counts as done with claims left behind."""
        interrupted = {}
        async for key in self.redis.scan_iter(match=f"{BACKEND_COMMAND_PREFIX}*", count=100):
            value = await self.redis.get(key)
            if value is None:
                continue
            command = BackendCommand.model_validate_json(value)
            command_id = (key.decode() if isinstance(key, bytes) else key).removeprefix(BACKEND_COMMAND_PREFIX)
            if not command.running:
                if command.owner == CUT_OFF_OWNER and not command.responses and command.request:
                    interrupted[command_id] = command.request
                continue
            cut_off = (
                BackendCommand(
                    state="finished", owner=CUT_OFF_OWNER, kept=True, request=command.request
                ).model_dump_json()
                if command.kept
                else ""
            )
            written = await self._replace_under_lead(command_id, value, cut_off, lead_key, lead_token)
            if written == -1:
                raise ConnectorLeadLost(lead_key)
            if written and command.kept and command.request:
                interrupted[command_id] = command.request
        return interrupted

    async def expire_declined_reboot(self, pod_id: str, command_id: str) -> None:
        """Recheck the order after renewal. On connector restart the startup sweep owns the record."""
        field = _inflight_create_field(pod_id, f"reboot:{command_id}")
        key = f"{CREATE_DISPATCH_ORDER_PREFIX}{pod_id}"
        # Check expiry and remove the matching field atomically, including on Redis 6.
        while True:
            remaining = await self.redis.eval(
                """
                local raw = redis.call('HGET', KEYS[1], ARGV[1])
                if not raw then return -2 end
                local record = cjson.decode(raw)
                if not record.declined then
                    record.declined = true
                    redis.call('HSET', KEYS[1], ARGV[1], cjson.encode(record))
                end
                local ttl = redis.call('PTTL', KEYS[2])
                if ttl == -2 then redis.call('HDEL', KEYS[1], ARGV[1]) end
                return ttl
                """,
                2, INFLIGHT_BACKEND_CREATES_KEY, key, field,
            )
            if remaining < 0:
                return
            await asyncio.sleep((remaining + 1) / 1000)

    async def accepted_reboot(self, pod_id: str, command_id: str) -> bool:
        return bool(await self.redis.hexists(INFLIGHT_BACKEND_CREATES_KEY, _inflight_create_field(pod_id, f"reboot:{command_id}")))

    async def add_inflight_backend_create(
        self,
        pod_id: str,
        miner_hotkey: str,
        executor_id: str,
        workload_kind: WorkloadKind,
        create_id: str = "",
        resumes: int = 0,
        resume_on_restart: bool | None = None,
    ) -> None:
        create = InflightBackendCreate(
            miner_hotkey=miner_hotkey,
            executor_id=executor_id,
            workload_kind=workload_kind,
            started_at_unix_seconds=int(time.time()),
            create_id=create_id,
            resumes=resumes,
            resume_on_restart=resume_on_restart,
        )
        await self.hset(INFLIGHT_BACKEND_CREATES_KEY, _inflight_create_field(pod_id, create_id), create.model_dump_json())

    async def resume_backend_create(
        self, pod_id: str, create: InflightBackendCreate, lead_key: str, lead_token: bytes | str
    ) -> bool:
        field = _inflight_create_field(pod_id, create.create_id)
        attempted = None
        async with self.redis.pipeline(transaction=True) as pipe:
            while True:
                try:
                    await self._watch_connector_lead(pipe, lead_key, lead_token)
                    await pipe.watch(INFLIGHT_BACKEND_CREATES_KEY)
                    raw = await pipe.hget(INFLIGHT_BACKEND_CREATES_KEY, field)
                    if not raw:
                        return False
                    current = InflightBackendCreate.model_validate_json(raw)
                    # EXEC can commit and lose its reply. Recheck the lead above
                    # and recognize precisely the record this retry attempted.
                    if current == attempted:
                        # Validate both watches even on the read-only retry.
                        pipe.multi()
                        pipe.ping()
                        await pipe.execute()
                        return True
                    if current != create:
                        return False
                    if attempted is None:
                        attempted = create.model_copy(update={
                            "resumes": create.resumes + 1, "started_at_unix_seconds": int(time.time())
                        })
                    pipe.multi()
                    pipe.hset(INFLIGHT_BACKEND_CREATES_KEY, field, attempted.model_dump_json())
                    await pipe.execute()
                    return True
                except redis.exceptions.WatchError:
                    continue

    async def remove_inflight_backend_create(
        self, pod_id: str, create_id: str = "", lead: tuple[str, bytes | str] | None = None
    ) -> None:
        """Remove one execution's record; the pod's other executions keep theirs."""
        field = _inflight_create_field(pod_id, create_id)
        if lead is None:
            await self.hdel(INFLIGHT_BACKEND_CREATES_KEY, field)
            return

        async def record() -> list[str]:
            return [field]

        await self._remove_under_lead(lead, "hdel", INFLIGHT_BACKEND_CREATES_KEY, record)

    async def add_unacked_container_created(self, pod_id: str, message_json: str) -> None:
        await self.hset(UNACKED_CONTAINER_CREATED_KEY, pod_id, message_json)

    async def retire_unsaved_reboot(self, pod_id: str, command_id: str) -> None:
        saved = await self.hget(UNACKED_CONTAINER_CREATED_KEY, pod_id)
        if not saved or _saved_command_id(saved) != command_id:
            await self.remove_inflight_backend_create(pod_id, f"reboot:{command_id}")

    async def _completed_reboot(self, pipe, pod: str, command: str):
        """Prepare the replay-only record under the same watch as the saved report."""
        if not command:
            return None
        field = _inflight_create_field(pod, f"reboot:{command}")
        await pipe.watch(INFLIGHT_BACKEND_CREATES_KEY)
        raw = await pipe.hget(INFLIGHT_BACKEND_CREATES_KEY, field)
        if raw:
            record = InflightBackendCreate.model_validate_json(raw)
            record.completed = True
            return field, record.model_dump_json()
        return None

    async def restore_reboot_pending(
        self, miner: str, executor: str, pod: str, command: str, saved: str, lead: tuple[str, bytes | str]
    ) -> bool:
        """Restore only an unanswered current reboot, never resurrect a receipt or a superseded result."""
        field = f"{miner}:{executor}"
        order = f"{CREATE_DISPATCH_ORDER_PREFIX}{pod}"
        async with self.redis.pipeline(transaction=True) as pipe:
            while True:
                try:
                    if not lead[1]:
                        raise ConnectorLeadLost(lead[0])
                    await pipe.watch(order, PENDING_PODS_PREFIX, UNACKED_CONTAINER_CREATED_KEY)
                    raw = await pipe.hget(UNACKED_CONTAINER_CREATED_KEY, pod)
                    if isinstance(raw, bytes):
                        raw = raw.decode()
                    if raw != saved or _current_dispatch(_dispatch_order(await pipe.get(order))) != command:
                        return False
                    marks = _parse_pending_pods(await pipe.hget(PENDING_PODS_PREFIX, field))
                    for mark in marks:
                        if mark.get("pod_id") == pod and mark.get("command_id") == command and not mark.get("kind"):
                            now = int(time.time())
                            if now - mark.get("time", 0) >= 30 * 60:
                                mark["time"] = now
                            break
                    else:
                        marks.append({"pod_id": pod, "command_id": command, "time": int(time.time())})
                    completed = await self._completed_reboot(pipe, pod, command)
                    pipe.multi()
                    # Compare ownership at commit without watching routine lease extensions.
                    pipe.eval(
                        """
                        if redis.call('GET', KEYS[1]) ~= ARGV[1] then return 0 end
                        if ARGV[4] ~= '' then redis.call('HSET', KEYS[3], ARGV[4], ARGV[5]) end
                        redis.call('HSET', KEYS[2], ARGV[2], ARGV[3])
                        return 1
                        """,
                        3, lead[0], PENDING_PODS_PREFIX, INFLIGHT_BACKEND_CREATES_KEY,
                        lead[1], field, json.dumps(marks), *(completed or ("", "")),
                    )
                    if not (await pipe.execute())[0]:
                        raise ConnectorLeadLost(lead[0])
                    return True
                except redis.exceptions.WatchError:
                    continue

    async def save_container_created_of_current_dispatch(
        self, miner_hotkey: str, executor_id: str, pod_id: str, command_id: str, message_json: str
    ) -> bool:
        """Saves a create's success only for the pod's current dispatch (the latest accepted, on any node), so a late
        success of an older dispatch cannot overwrite the newer one's only saved report (lium-io#1952). A pod with no
        recorded order falls back to its newest create mark on this node. Both are WATCHed, so a dispatch added
        meanwhile reruns the check."""
        field = f"{miner_hotkey}:{executor_id}"
        order_key = f"{CREATE_DISPATCH_ORDER_PREFIX}{pod_id}"
        async with self.redis.pipeline(transaction=True) as pipe:
            while True:
                try:
                    await pipe.watch(PENDING_PODS_PREFIX, order_key)
                    order = _dispatch_order(await pipe.get(order_key))
                    if command_id and order and _current_dispatch(order) != command_id:
                        await pipe.reset()
                        return False
                    creates = [
                        item
                        for item in _parse_pending_pods(await pipe.hget(PENDING_PODS_PREFIX, field))
                        if item.get("pod_id", "") == pod_id and not item.get("kind")
                    ]
                    newest = creates[-1].get("command_id", "") if creates else ""
                    # the acceptance order decides when there is one: an older dispatch's mark written last on this
                    # node does not make it current; the pending list only stands in for a pod with no order
                    if not order and command_id and newest and newest != command_id:
                        await pipe.reset()
                        return False
                    completed = await self._completed_reboot(pipe, pod_id, command_id)
                    pipe.multi()
                    if completed:
                        pipe.hset(INFLIGHT_BACKEND_CREATES_KEY, *completed)
                    pipe.hset(UNACKED_CONTAINER_CREATED_KEY, pod_id, message_json)
                    await pipe.execute()
                    return True
                except redis.exceptions.WatchError:
                    continue

    async def remove_unacked_container_created(self, pod_id: str, saved: str | bytes) -> None:
        """Deletes the pod's saved report only while it is still `saved`, the one the caller read: a newer
        dispatch's report saved meanwhile stays (lium-io#1952)."""
        async with self.lock:
            await self._hdel_if_unchanged(UNACKED_CONTAINER_CREATED_KEY, pod_id, saved)

    async def unacked_container_created(self) -> dict[str, str]:
        """pod id -> the ContainerCreated JSON the backend has not answered yet"""
        raw = await self.hgetall(UNACKED_CONTAINER_CREATED_KEY)
        return {
            (k.decode() if isinstance(k, bytes) else k): (v.decode() if isinstance(v, bytes) else v)
            for k, v in raw.items()
        }

    async def backend_create_inflight(self, pod_id: str) -> bool:
        """Whether the connector is running any create, reboot or edit of the pod (another process)."""
        fields = await self.hgetall(INFLIGHT_BACKEND_CREATES_KEY)
        for field, raw in fields.items():
            if _pod_of_inflight_create_field(field) != pod_id:
                continue
            # Keep a declined or completed reboot for restart reporting, without vetoing repair.
            record = InflightBackendCreate.model_validate_json(raw)
            if not (record.reboot_command and (record.declined or record.completed)):
                return True
        return False

    async def inflight_backend_creates(self) -> dict[str, list[InflightBackendCreate]]:
        """pod id -> every create the backend sent for it that is still recorded"""
        raw = await self.hgetall(INFLIGHT_BACKEND_CREATES_KEY)
        creates: dict[str, list[InflightBackendCreate]] = {}
        for raw_field, entry in raw.items():
            field = raw_field.decode() if isinstance(raw_field, bytes) else raw_field
            pod_id = _pod_of_inflight_create_field(field)
            try:
                creates.setdefault(pod_id, []).append(InflightBackendCreate.model_validate_json(entry))
            except ValidationError:
                # one bad entry must not block the sweep of the others on every start
                logger.error(_m("Dropping an unreadable inflight backend create", extra={"pod_id": pod_id}))
                await self.hdel(INFLIGHT_BACKEND_CREATES_KEY, field)
                continue
            if set(json.loads(entry)) - set(InflightBackendCreate.model_fields):
                # an entry an earlier build wrote with the whole create request in it: rewritten without
                await self.hset(INFLIGHT_BACKEND_CREATES_KEY, field, creates[pod_id][-1].model_dump_json())
        return {pod_id: pod_creates for pod_id, pod_creates in creates.items() if pod_creates}

    async def get_pending_pods(
        self, miner_hotkey: str, executor_id: str, max_age_seconds: int | None = 30 * 60
    ) -> list[dict]:
        """Pending-pod entries younger than `max_age_seconds` (None: every entry)."""
        data = _parse_pending_pods(await self.hget(PENDING_PODS_PREFIX, f"{miner_hotkey}:{executor_id}"))
        now = int(time.time())
        pending_pods = []
        
        for item in data:
            if (
                max_age_seconds is not None
                and now - item.get('time', 0) >= max_age_seconds
            ):
                continue
            pending_pods.append(item)
        
        return pending_pods

    async def gpu_reset_marks(self, miner_hotkey: str, executor_id: str) -> list[dict]:
        pending_pods: list[dict] = await self.get_pending_pods(miner_hotkey, executor_id)
        # A cleanup guard blocks deletes but is not evidence of an active GPU reset.
        return [
            item for item in pending_pods
            if item.get("kind") == GPU_RESET_PENDING_KIND
            and not str(item.get("request_id")).startswith(GPU_RESET_RECOVERY_PREFIX)
        ]

    async def mark_gpu_reset_recent(
        self, miner_hotkey: str, executor_id: str, pod_id: str, gpu_uuids: list[str], seconds: int
    ) -> None:
        mark = RecentGpuReset(pod_id=pod_id, gpu_uuids=gpu_uuids)
        key = f"{GPU_RESET_RECENT_PREFIX}:{miner_hotkey}:{executor_id}"
        # Keep the last mark readable by older validators. Each member has its own deadline.
        now = time.time()
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.set(key, mark.model_dump_json(), ex=seconds)
            pipe.zremrangebyscore(key + ":window", "-inf", now)
            pipe.zadd(key + ":window", {mark.model_dump_json(): now + seconds})
            pipe.expire(key + ":window", seconds)
            await pipe.execute()

    async def recent_gpu_resets(self, miner_hotkey: str, executor_id: str) -> list[RecentGpuReset]:
        key = f"{GPU_RESET_RECENT_PREFIX}:{miner_hotkey}:{executor_id}:window"
        marks = []
        try:
            values = await self.redis.zrangebyscore(key, f"({time.time()}", "+inf")
        except (redis.exceptions.RedisError, TimeoutError, ConnectionError):
            logger.warning("GPU reset window unavailable, checking legacy mark", exc_info=True)
        else:
            for value in values:
                try:
                    marks.append(RecentGpuReset.model_validate_json(value))
                except ValidationError:
                    logger.warning("Skipping malformed GPU reset window entry")
        try:
            legacy = await self.gpu_reset_recent(miner_hotkey, executor_id)
        except (redis.exceptions.RedisError, TimeoutError, ConnectionError):
            if not marks:
                raise
            logger.warning("Legacy GPU reset mark unavailable, keeping active window", exc_info=True)
            return marks
        if legacy and legacy not in marks:
            marks.append(legacy)
        return marks

    async def gpu_reset_recent(self, miner_hotkey: str, executor_id: str) -> RecentGpuReset | None:
        """The node's renter GPU reset that ended within the mark's TTL, if any."""
        raw = await self.get(f"{GPU_RESET_RECENT_PREFIX}:{miner_hotkey}:{executor_id}")
        if not raw:
            return None
        raw = raw.decode() if isinstance(raw, bytes) else raw
        try:
            return RecentGpuReset.model_validate_json(raw)
        except ValidationError:
            # a mark written before it named its GPUs: the bare pod id
            return RecentGpuReset(pod_id=raw)

    @staticmethod
    def _recovery_guard(mark: dict) -> bool:
        return mark.get("kind") == GPU_RESET_PENDING_KIND and str(mark.get("request_id")).startswith(
            GPU_RESET_RECOVERY_PREFIX
        )

    async def rental_probe_pending(self, miner_hotkey: str, executor_id: str) -> str:
        """Distinguish a deferred probe from a new rental in one pending-list read."""
        marks = await self.get_pending_pods(miner_hotkey, executor_id)
        if any(not self._recovery_guard(mark) for mark in marks):
            return "rented"
        return "recovering" if marks else ""

    async def renting_in_progress(
        self, miner_hotkey: str, executor_id: str, pod_id: str | None = None, except_kind: str | None = None,
        *, exclude_recovery: bool = False,
    ) -> bool:
        """`except_kind`: marks of that kind do not count."""
        pending_pods: list[dict] = await self.get_pending_pods(miner_hotkey, executor_id)
        if exclude_recovery:
            pending_pods = [mark for mark in pending_pods if not self._recovery_guard(mark)]
        if except_kind:
            pending_pods = [item for item in pending_pods if item.get("kind") != except_kind]

        if pod_id:
            pending_pods = [item for item in pending_pods if item.get('pod_id', '') == pod_id]
        
        return len(pending_pods) > 0

    async def set_verified_job_info(
        self,
        miner_hotkey: str,
        executor_id: str,
        prev_info: dict = {},
        success: bool = True,
        spec: str = '',
        uuids: str = '',
        holders_seen: dict | None = None,
        attested: dict | None = None,
        claimed: dict | None = None,
        pins: dict | None = None,
    ):
        count = prev_info.get('count', 0)
        failed = prev_info.get('failed', 0)
        prev_spec = prev_info.get('spec', '')
        prev_uuids = prev_info.get(GPU_ANCHOR_KEY, '')

        if (success):
            count += 1
        else:
            failed += 1

        # if failed * 20 >= count:
        #     return await self.clear_verified_job_info(
        #         miner_hotkey=miner_hotkey,
        #         executor_id=executor_id,
        #         prev_info=prev_info,
        #     )

        listed = frozenset(anchor_uuids({GPU_ANCHOR_KEY: uuids}))
        anchor = prev_uuids if prev_uuids else uuids
        data = {
            "count": count,
            "failed": failed,
            "spec": prev_spec if prev_spec else spec,
            GPU_ANCHOR_KEY: anchor,
        }
        # DAH-3457: the anchor outlives every write to the record; only a new executor id starts clean.
        # DAH-6645: the retired "anchor_broken" mark of older records is dropped here, not carried.

        field = _verified_job_field(miner_hotkey, executor_id)
        # applied to the record as it is now, so a reset committed after `prev_info` was read is kept
        # True when the anchor stayed put because another record holds a card it claimed (the claim was lost)
        return await self._write_record(
            field,
            lambda current: _after_pass(data, prev_info, current),
            holders_seen,
            listed=listed if success else None,
            attested=attested,
            claimed=claimed,
            # checked on every write that can move the anchor; written only with a passing renewal (`listed`)
            pins=pins,
        )

    async def _write_record(
        self,
        field: str,
        after: Callable[[dict], dict],
        holders_seen: dict | None,
        listed: frozenset[str] | None = None,
        attested: dict[str, str] | None = None,
        claimed: dict[str, str] | None = None,
        pins: dict[str, list] | None = None,
    ) -> bool:
        """Writes the verified record as `after(current)` in one watched transaction, together with the GPU anchor
        index: each card the anchor takes on names this record, a card the anchor leaves is released. An anchor moving
        onto a card another record still holds keeps the old anchor, and the write returns True (the claim was lost): a
        holder other than the one the identity check read this cycle (`holders_seen`; None: no identity pass finished
        its reads, so any holder), or that holder still anchoring the card with its pass mark there. A lost claim adds
        nothing to the record's count. So does a pass whose binding pins (`pins`: key -> [value read, value to write])
        now hold a value other than the one it would write: it keeps the old anchor and renews nothing. A hardware pin that now holds another value
        is kept as it is and blocks nothing. The holders' records and pass marks are
        watched with the cards, so a holder renewed before the commit aborts it and the retry sees the renewal. A set
        anchor carries `anchored_at`, the time it took on a card it did not have (the index build ranks by it). A pass (`listed`: the cards it lists) whose
        check finished its reads (`holders_seen` set) renews the record's pass mark in the same transaction when every
        card it anchors after the write is listed (DAH-3457: the anchor keeps every card). That renewal, and any write
        that moves the anchor, also rewrites the record's proof for the cards it anchors then (`attested`: UUID ->
        identity from this cycle's identity check, pin findings left out), so a failed cycle's re-anchor leaves no
        proof for the cards it left. A claim under another hotkey is compared with `claimed` (every identity the check
        verified; `attested` when not given), the check's own hold test. A card another hotkey's live holder still
        anchors keeps that holder's index entry; an entry whose holder is released (pass mark lapsed, or its record no
        longer anchors the card) goes, in the same commit, to an anchor that takes the card or that already had it and passes this cycle with the
        identity check having read that holder for the card. Only the records involved are
        watched (by their version keys); after WRITE_ATTEMPTS aborts nothing is applied and ReadChanged is raised, which
        withholds the run's verdict (VALIDATOR_REDIS_UNAVAILABLE) instead of scoring it."""
        async with self.redis.pipeline(transaction=True) as pipe:
            for _ in range(WRITE_ATTEMPTS):
                try:
                    await pipe.watch(verified_record_version_key(field))
                    raw = await pipe.hget(VERIFIED_JOB_COUNT_KEY, field)
                    current = json.loads(raw) if raw else {}
                    data = after(current)
                    old, new = anchor_uuids(current), anchor_uuids(data)
                    cards = sorted({*old, *new})
                    holders: dict[str, str | None] = {}
                    if cards:
                        keys = [gpu_anchor_holder_key(u) for u in cards]
                        await pipe.watch(*keys)
                        holders = dict(zip(cards, (_decoded(v) for v in await pipe.mget(keys))))
                    seen = holders_seen or {}
                    claims = claimed if claimed is not None else attested or {}
                    # a card the anchor already had is the node's own: never a claim, never taken from its holder
                    taken = [u for u in new if u not in old]
                    # every other holder of a card in either set: the takeover test reads those of the taken cards, the
                    # entry write tells a live one (kept) from a released one (reclaimed) for any card it writes
                    others = sorted({h for h in holders.values() if h and h != field})
                    passes: dict[str, str | None] = {}
                    proofs: dict[str, str | None] = {}
                    records: dict[str, list[str]] = {}
                    if others:
                        pass_keys = [gpu_identity_pass_key(h) for h in others]
                        attested_keys = [gpu_identity_attested_key(h) for h in others]
                        await pipe.watch(*pass_keys, *attested_keys, *map(verified_record_version_key, others))
                        marks = [_decoded(v) for v in await pipe.mget(pass_keys + attested_keys)]
                        passes = dict(zip(others, marks[: len(others)]))
                        proofs = dict(zip(others, marks[len(others) :]))
                        raw_records = await pipe.hmget(VERIFIED_JOB_COUNT_KEY, others)
                        records = {
                            h: anchor_uuids(json.loads(r) if r else {})
                            for h, r in zip(others, raw_records)
                        }
                    # the identity pass's per-card pins as they are now (watched, so a change before the commit re-runs
                    # this): a binding pin (UUID <-> identity, serial -> UUID) bound to anything but what the pass would
                    # write conflicts, whatever the check read, so the anchor never commits against it. A hardware pin
                    # moved from both is only a newer reading of the card (a VBIOS update): kept, and decides nothing
                    pins_moved = False
                    newer_hw: set[str] = set()
                    if pins:
                        await pipe.watch(*pins)
                        pins_now = dict(zip(pins, [_decoded(v) for v in await pipe.mget(list(pins))]))
                        newer_hw = {
                            k for k, v in pins_now.items()
                            if k.startswith(f"{GPU_IDENTITY_HW_KEY}:") and v is not None and v not in pins[k]
                        }
                        pins_moved = any(
                            v is not None and gpu_uuid_key(v) != gpu_uuid_key(pins[k][1])
                            for k, v in pins_now.items()
                            if not k.startswith(f"{GPU_IDENTITY_HW_KEY}:")
                        )
                    # each card the anchor takes is checked against its binding as it is now, with or without the
                    # check's pins (a pass under a finding hands none), by the identity check's own policy
                    # (_reanchor_refused): an attested card pinned under another UUID keeps the old anchor. A UUID pinned
                    # to a card other than the one this pass attested under it, or pinned while this pass could not
                    # attest it (attested_before_unavailable_now: identity_changed), keeps it too on a re-anchor, and on
                    # a first anchor under enforcement, where that finding fails the node. A shadow first anchor listing
                    # a pinned UUID coexists, as the check lets it (watched)
                    # any stored anchor, a placeholder-only one too, makes this a re-anchor (the identity check's view)
                    strict = bool((current.get(GPU_ANCHOR_KEY) or "").strip()) or (
                        settings.GPU_ATTESTATION_IDENTITY_ENFORCEMENT_ENABLED
                    )
                    bound = {}
                    for u in taken:
                        identity = claims.get(u)
                        if identity:
                            bound[f"{GPU_IDENTITY_ID_KEY}:{identity}"] = u
                        if strict:
                            bound.update(dict.fromkeys(pin_spellings(GPU_IDENTITY_UUID_KEY, u), identity))
                    if bound:
                        await pipe.watch(*bound)
                        bound_now = [_decoded(v) for v in await pipe.mget(list(bound))]
                        pins_moved = pins_moved or any(
                            v is not None and (want is None or gpu_uuid_key(v) != gpu_uuid_key(want))
                            for v, want in zip(bound_now, bound.values())
                        )
                    if pins_moved or any(
                        holders[u] is not None
                        and holders[u] != field
                        and (
                            holders[u] != seen.get(u)
                            or (
                                u in records[holders[u]]
                                and holder_still_held(
                                    holders[u], passes[holders[u]], field, u, proofs[holders[u]], claims.get(u)
                                )
                            )
                        )
                        for u in taken
                    ):
                        logger.warning(
                            _m(
                                "GPU anchor not moved: a card of the new set got another holder or binding this cycle",
                                extra={"executor_uuid": holder_executor(field)},
                            )
                        )
                        count = min(data.get("count", 0), current.get("count", 0))
                        data = {**data, "count": count, GPU_ANCHOR_KEY: current.get(GPU_ANCHOR_KEY, "")}
                        new, taken, lost = old, [], True
                    else:
                        lost = False
                    # a stale identity pass renews nothing: the next pass checks the binding as it is now
                    renew = (
                        listed is not None and holders_seen is not None and bool(new) and set(new) <= listed
                        and not pins_moved
                    )
                    # each card's holder entry after this commit: another hotkey's live entry is kept (nx), an own or
                    # free-or-released-and-proved card names this record, an unproved free card's entry stays free
                    holder_nx: dict[str, bool] = {}
                    for u in new:
                        # a free entry, or another hotkey's once released (pass lapsed or record moved off the card),
                        # moves to this anchor only when it proved the card: a taken card passed the takeover test above;
                        # a card it already had needs a passing write whose identity check read that entry as it is
                        # (a failed cycle's write takes none, so an earlier pass mark never holds a card it reclaimed)
                        incumbent = holders.get(u)
                        released = (
                            incumbent not in (None, field)
                            and not (u in records.get(incumbent, []) and pass_covers(passes.get(incumbent), u))
                        )
                        proved = u in taken or (renew and seen.get(u) == incumbent)
                        if incumbent is None and not proved:
                            continue
                        holder_nx[u] = incumbent not in (None, field) and not (released and proved)
                    held_after = {gpu_uuid_key(u) for u, nx in holder_nx.items() if not nx}
                    # the pins go with a passing anchor only, and only for the cards this record holds after the commit:
                    # a coexisting card's pins stay its holder's
                    pin_writes = (
                        {k: v for k, (_, v) in pins.items() if k not in newer_hw and pin_card(k, v) in held_after}
                        if pins and renew and not lost
                        else {}
                    )
                    own_proof = None
                    if renew or set(new) != set(old) or claims:
                        # the proof is rewritten from the one there now: watched, so a write since re-runs this
                        await pipe.watch(gpu_identity_attested_key(field))
                        own_proof = _decoded(await pipe.get(gpu_identity_attested_key(field)))
                    # an entry this cycle's own verified identity contradicts proves nothing: dropped on every write, a
                    # failed one too, or it would hold the card against the node that now attests it
                    contradicted = {u for u, i in _proof(own_proof, time.time()).items() if claims.get(u, i) != i}
                    # an anchor that only dropped cards keeps the time it took the rest with
                    added = bool(set(new) - set(old))
                    anchored_at = (
                        int(time.time()) if added else current.get("anchored_at") if new else None
                    )
                    data = {k: v for k, v in data.items() if k != "anchored_at"}
                    if anchored_at:
                        data["anchored_at"] = anchored_at
                    pipe.multi()
                    queue_record_write(pipe, field, json.dumps(data))
                    for u in sorted(set(old) - set(new)):
                        if holders[u] == field:
                            pipe.delete(gpu_anchor_holder_key(u))
                    for key, value in pin_writes.items():
                        pipe.set(key, value, ex=GPU_IDENTITY_PIN_TTL_SECONDS)
                    if renew:
                        pipe.set(gpu_identity_pass_key(field), pass_mark(new), ex=GPU_HOLDER_RELEASE_SECONDS)
                    if renew or set(new) != set(old):
                        # the proof follows the committed anchor: a re-anchor keeps none for the cards it left, and a
                        # write that renews nothing gives a card it takes no fresh proof (only a pass commits its pins)
                        had = {gpu_uuid_key(u) for u in old}
                        fresh = {u: i for u, i in (attested or {}).items() if renew or gpu_uuid_key(u) in had}
                        pipe.set(
                            gpu_identity_attested_key(field),
                            carried_proof(own_proof, fresh, held_after, claims),
                            ex=GPU_HOLDER_RELEASE_SECONDS,
                        )
                    elif contradicted:
                        # without renewing: the other entries keep their expiries, the key its TTL
                        pipe.set(
                            gpu_identity_attested_key(field),
                            json.dumps({u: e for u, e in json.loads(own_proof).items() if u not in contradicted}),
                            keepttl=True,
                        )
                    for u, nx in holder_nx.items():
                        pipe.set(gpu_anchor_holder_key(u), field, nx=nx)
                    await pipe.execute()
                    return lost
                except redis.exceptions.WatchError:
                    continue
            raise ReadChanged(f"the anchor write of {field} kept aborting: {WRITE_ATTEMPTS} commits, nothing taken")

    async def backfill_gpu_anchor_holders(self) -> bool:
        """Indexes the anchors recorded before the GPU anchor index, once (GPU_ANCHOR_HOLDERS_BUILT_KEY); whether the
        index is complete (False while another call is building it). A card two records anchor is held by the one
        anchored first (`anchored_at`, an anchor without one being older than any with one), else the one verified
        longest (the higher count), and each such pair of records is logged once with the cards they share; an entry a
        live anchor write made since is kept. Each holder starts its release clock now, so a node offline at the build
        keeps its cards for the full release time. An entry whose record moved off the card meanwhile is released when
        it is read."""
        if not await self.redis.set(GPU_ANCHOR_HOLDERS_BUILT_KEY, "building", ex=600, nx=True):
            return _decoded(await self.redis.get(GPU_ANCHOR_HOLDERS_BUILT_KEY) or b"") == GPU_ANCHOR_HOLDERS_BUILT
        candidates: dict[str, list[tuple[float, int, str]]] = {}
        anchored: dict[str, list[str]] = {}
        for raw_field, raw in (await self.redis.hgetall(VERIFIED_JOB_COUNT_KEY)).items():
            try:
                record = json.loads(raw)
            except ValueError:
                continue
            rank = (float(record.get("anchored_at") or 0), -int(record.get("count") or 0), _decoded(raw_field))
            anchored[_decoded(raw_field)] = anchor_uuids(record)
            for gpu_uuid in anchored[_decoded(raw_field)]:
                candidates.setdefault(gpu_uuid, []).append(rank)
        shared: dict[tuple[str, str], list[str]] = {}
        async with self.redis.pipeline(transaction=False) as pipe:
            for gpu_uuid, held in sorted(candidates.items()):
                held.sort()
                holder = held[0][2]
                for *_, other in held[1:]:
                    shared.setdefault((holder, other), []).append(gpu_uuid)
                pipe.set(gpu_anchor_holder_key(gpu_uuid), holder, nx=True)
            # card-scoped like every pass mark: a later failed-cycle write must get no hold on cards this record never had
            for holder in {f for held in candidates.values() for *_, f in held}:
                pipe.set(gpu_identity_pass_key(holder), pass_mark(anchored[holder]), ex=GPU_HOLDER_RELEASE_SECONDS, nx=True)
            pipe.set(GPU_ANCHOR_HOLDERS_BUILT_KEY, GPU_ANCHOR_HOLDERS_BUILT)
            await pipe.execute()
        for (holder, other), cards in shared.items():
            logger.warning(
                _m(
                    "GPU anchored by two nodes",
                    extra={"executor_uuids": [holder_executor(holder), holder_executor(other)], "gpu_uuids": cards},
                )
            )
        return True

    async def clear_verified_job_info(
        self,
        miner_hotkey: str,
        executor_id,
        prev_info: dict = {},
        reason: ResetVerifiedJobReason = ResetVerifiedJobReason.DEFAULT,
        evidence: dict | None = None,
        reanchor_uuids: str = '',
        respec: str = '',
        held: bool = False,
        unrented_only: bool = False,
        holders_seen: dict | None = None,
        attested: dict | None = None,
        claimed: dict | None = None,
        pins: dict | None = None,
    ):
        # a changed model:count is reset once, then verified from scratch as it is now
        spec = respec or prev_info.get('spec', '')
        # a full set of other cards is anchored now, even on a cycle a later check failed
        uuids = reanchor_uuids or prev_info.get(GPU_ANCHOR_KEY, '')

        data = {
            "count": 0,
            "failed": 0,
            "spec": spec,
            GPU_ANCHOR_KEY: uuids,
        }
        field = _verified_job_field(miner_hotkey, executor_id)
        if held:
            lost = await self._write_held_reset(field, data, prev_info, holders_seen, attested, claimed, pins)
        else:
            # without a re-anchor the reset keeps the anchor as it is now, never the one it read (a run may have moved it)
            lost = await self._write_record(
                field,
                lambda current: data if reanchor_uuids else {**data, GPU_ANCHOR_KEY: current.get(GPU_ANCHOR_KEY, "")},
                holders_seen,
                attested=attested,
                claimed=claimed,
                pins=pins,
            )

        # DAH-3386: the check that cleared the job and what it saw ride along; the backend puts them on the
        # penalty row (lium-platform DAH-3385). Optional on the wire: an older backend ignores the keys.
        evidence = dict(evidence or {})
        reason_code = evidence.pop("reason_code", None)
        check_id = evidence.pop("check_id", None)
        await self.publish(
            RESET_VERIFIED_JOB_CHANNEL,
            {
                "miner_hotkey": miner_hotkey,
                "executor_uuid": executor_id,
                "reason": reason.value,
                "reason_code": reason_code,
                "check_id": check_id,
                "evidence": evidence or None,
                # DAH-6784: idle-only reset; an older backend ignores the key
                "unrented_only": unrented_only is True,
            },
        )
        return lost

    async def _write_held_reset(
        self,
        field: str,
        cleared: dict,
        prev_info: dict,
        holders_seen: dict | None = None,
        attested: dict | None = None,
        claimed: dict | None = None,
        pins: dict | None = None,
    ) -> bool:
        """DAH-6951: a held reset reconciled with the record as it is now, read and written in one watched
        transaction: a pass that writes the record (an express pass's new GPU anchor) between the read and the write
        aborts it, and it is redone on that write, so the pass's write is never lost."""
        return await self._write_record(
            field,
            lambda current: _after_held_reset(cleared, prev_info, current) if current != prev_info else cleared,
            holders_seen,
            attested=attested,
            claimed=claimed,
            pins=pins,
        )

    async def get_verified_job_info(self, miner_hotkey: str, executor_id: str, listed_owner_hotkey: str | None = None):
        field = _verified_job_field(miner_hotkey, executor_id)
        if listed_owner_hotkey == miner_hotkey:
            # shortcut: a record from before the per-hotkey key moves to the hotkey the backend lists, and only
            # to it, so no other hotkey with this id inherits its GPU anchor; drop once no bare-id field is left.
            data = await self._move_bare_record(executor_id, field)
        else:
            data = await self.hget(VERIFIED_JOB_COUNT_KEY, field)
        if not data:
            return {}

        return json.loads(data)

    async def _move_bare_record(self, executor_id: str, field: str):
        """`field`'s record; when it has none, the bare-id record moved into it in one watched transaction with the GPU
        anchor index entries and the pass mark (value and remaining time) that name the bare id."""
        bare_pass, own_pass = gpu_identity_pass_key(executor_id), gpu_identity_pass_key(field)
        async with self.redis.pipeline(transaction=True) as pipe:
            while True:
                try:
                    await pipe.watch(verified_record_version_key(executor_id), verified_record_version_key(field))
                    bare, own = await pipe.hmget(VERIFIED_JOB_COUNT_KEY, [executor_id, field])
                    if own or not bare:
                        return own
                    data = bare
                    cards = anchor_uuids(json.loads(bare))
                    keys = [gpu_anchor_holder_key(u) for u in cards]
                    await pipe.watch(bare_pass, *keys)
                    holders = [_decoded(v) for v in await pipe.mget(keys)] if keys else []
                    bare_mark = _decoded(await pipe.get(bare_pass))
                    bare_ttl = await pipe.pttl(bare_pass)
                    pipe.multi()
                    queue_record_write(pipe, field, data)
                    queue_record_write(pipe, executor_id, None)
                    for key, holder in zip(keys, holders):
                        if holder == executor_id:
                            pipe.set(key, field)
                    # PTTL -2 or 0: the mark expired after its value was read, so there is nothing left to carry
                    if bare_mark and (bare_ttl > 0 or bare_ttl == -1):
                        pipe.set(own_pass, bare_mark, px=bare_ttl if bare_ttl > 0 else None)
                    pipe.delete(bare_pass)
                    await pipe.execute()
                    return data
                except redis.exceptions.WatchError:
                    continue

    async def set_portion_per_gpu_type(self, gpu_type: str, portion: float):
        await self.hset(PORTION_PER_GPU_TYPE_SET, gpu_type, str(portion))

    async def get_portion_per_gpu_type(self, gpu_type: str):
        try:
            if gpu_type is None or not isinstance(gpu_type, str):
                return 0
            
            portion = await self.hget(PORTION_PER_GPU_TYPE_SET, gpu_type)
            portion = float(portion) if portion else 0
            if not portion:
                gpu_model_rate = GPU_MODEL_RATES.get(gpu_type, 0)
                return gpu_model_rate

            return portion
        except Exception as e:
            logger.error(_m("Error getting portion per gpu type.", extra={"error": str(e), "gpu_type": gpu_type}), exc_info=True)
            return 0

    async def set_banned_guids(self, guids: list[str]):
        await self.redis.set(BANNED_GUIDS, json.dumps(guids))

    async def get_banned_guids(self) -> list[str]:
        data = await self.redis.get(BANNED_GUIDS)
        if not data:
            return []
        return json.loads(data)

    async def set_gpu_estimates(self, estimates: dict) -> None:
        """Serialize and store precomputed GPU estimates under GPU_ESTIMATES_KEY."""
        serialized: dict[str, dict] = {}
        for gpu_model, data in estimates.items():
            serialized[gpu_model] = {k: v.model_dump() for k, v in data.items()}
        await self.set(GPU_ESTIMATES_KEY, json.dumps(serialized))

    async def get_gpu_estimates(self) -> dict | None:
        """Read and deserialize precomputed GPU estimates from Redis."""
        data = await self.get(GPU_ESTIMATES_KEY)
        if not data:
            return None
        return json.loads(data)

    async def set_incentive_snapshot(self, snapshot) -> None:
        """Serialize and store the incentive snapshot under INCENTIVE_SNAPSHOT_KEY."""
        await self.set(INCENTIVE_SNAPSHOT_KEY, snapshot.model_dump_json())

    async def get_incentive_snapshot(self) -> dict | None:
        """Read and deserialize the incentive snapshot from Redis."""
        data = await self.get(INCENTIVE_SNAPSHOT_KEY)
        if not data:
            return None
        return json.loads(data)
