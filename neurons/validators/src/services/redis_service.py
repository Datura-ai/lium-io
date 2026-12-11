import asyncio
import json
import logging
import math
import time
from contextlib import asynccontextmanager, suppress
from contextvars import ContextVar
from typing import Callable, Literal, NamedTuple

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
# epoch seconds of the node's latest create (add_pending_pod); outlives VERIFYX_COMMAND_TIMEOUT_SECONDS (600) so a
# VerifyX cold retry sees a create whose pending-pod marker came and went between two of its reads
CREATE_STARTED_AT_PREFIX = "create_started_at"
CREATE_STARTED_AT_TTL_SECONDS = 900
# set on the pending-pod entry of a renter's create (not a filler's, a probe's or a GPU operation's)
PENDING_RENTER_CREATE = "renter"
GPU_RESET_PENDING_KIND = "gpu_reset"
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
# filler container name -> set when the validator removed that filler itself (GPU recheck, failed sshd). The backend
# closes the run only after ~30 min of missing reports; until then the container's absence is not a host kill.
FILLER_REMOVED_BY_VALIDATOR_PREFIX = "filler_removed_by_validator:"
FILLER_REMOVED_BY_VALIDATOR_TTL_SECONDS = 2 * 3600
# set by a filler create whose sshd never came up in the container, cleared by one where it did or by
# SshdBootstrapCheck's re-probe in a fresh container of the same image
SSHD_BOOTSTRAP_FAILED_PREFIX = "sshd_bootstrap_failed"
# prod, 24 h: failed filler creates on a broken node came 5 min to 2.7 h apart, so 6 h outlives the
# longest gap about twice over; a stale stamp ends by itself
SSHD_BOOTSTRAP_FAILED_TTL_SECONDS = 6 * 3600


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
    await redis.set(key, raw, ex=None if pttl_ms < 0 else max(1, math.ceil(pttl_ms / 1000)))
    return raw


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
# the order anchors are set and entries taken in: one counter (INCR) gives each anchor write that moves an anchor or
# takes an entry its number; a record keeps its anchor's (`anchor_seq`) and an entry the one it was taken with
GPU_ANCHOR_SEQ_KEY = "gpu_anchor:seq"
GPU_ANCHOR_SINCE_PREFIX = "gpu_anchor:since"  # GPU UUID -> the number its entry was taken with by its holder
GPU_ANCHOR_HOLDERS_BUILT_KEY = "gpu_anchor:holders_built"  # the anchors recorded before the index are indexed
GPU_ANCHOR_HOLDERS_BUILT = "1"  # the marker's value once the build is complete ("building" while it runs)
# "hotkey:executor" -> when its GPU identity check last passed, kept GPU_HOLDER_RELEASE_SECONDS: a holder whose key is
# gone is released, under any hotkey
GPU_IDENTITY_PASS_PREFIX = "gpu_identity:pass"
# GPU UUID -> "<record> <identity>": the record that held the card's index entry when its own passing cycle, with no
# finding, attested the card listed under that UUID, and that card's attested identity (written by the anchor write,
# never for a card the record does not hold). The attestation binds a card, not the UUID string the host pairs it with,
# so the proof holds the entry only against a claim attesting that same card: a UUID alone is no ownership across
# hotkeys. It never takes an entry. Kept as long as a pass mark.
GPU_ATTESTED_PREFIX = "gpu_anchor:attested"
# the card pins GpuAttestationIdentityCheck reads; only the anchor write sets them, for the cards its entry holds
KEY_UUID = "gpu_identity:uuid"  # GPU UUID -> device identity
KEY_IDENTITY = "gpu_identity:id"  # device identity -> GPU UUID, across executors and hotkeys
# Fallback for cards that cannot attest; all of it is NVML text the host reports
KEY_HW = "gpu_identity:hw"  # GPU UUID -> {name, capacity, serial, vbios, pci, board_part}
KEY_SERIAL = "gpu_identity:serial"  # board serial -> GPU UUID, across executors and hotkeys
KEY_TTL_SECONDS = 180 * 24 * 3600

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
# DAH-5244: one key per executor counting port checks deferred in a row (":shadow" for the simulated count).
DISK_PRESSURE_DEFERRALS_PREFIX = "disk_pressure_deferrals"
# One key per executor: when this validator first found it without its recommended default image
# (epoch seconds). Opens CachedTemplateVerificationCheck's fresh-node grace.
CACHED_TEMPLATE_FIRST_UNCACHED_PREFIX = "cached_template_first_uncached"
# One key per recommended image ref: the target judged against (ref, plus digest when known) and when it
# became current. Opens CachedTemplateVerificationCheck's pre-pull window for a new or re-pushed image.
CACHED_TEMPLATE_TARGET_SINCE_PREFIX = "cached_template_target_since"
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



class BackendCommand(BaseModel):
    state: Literal["running", "finished"]
    owner: str = ""
    responses: list[str] = []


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


def _inflight_create_field(pod_id: str, create_id: str) -> str:
    # one field per execution, so overlapping creates of a pod each keep their own record
    return f"{pod_id}|{create_id}" if create_id else pod_id


def _pod_of_inflight_create_field(field: str | bytes) -> str:
    if isinstance(field, bytes):
        field = field.decode()
    return field.split("|", 1)[0]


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

    def set(self, key: str, value: str, ex: int | None = None) -> "RedisWrites":
        self.ops.append(RedisWrite("set", (key, value), {"ex": ex}))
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


def holder_hotkey(holder: str) -> str:
    return holder.rpartition(":")[0]


# the pass mark the one-time index build gives each holder carries this tag; a passing identity check writes a bare time
BUILD_PASS_TAG = "build:"


def attested_proof(holder: str, identity: str) -> str:
    """The proof value (gpu_attested_key): the holding record and the identity its passing cycle attested."""
    return f"{holder} {identity}"


def holder_live(last_pass: str | None) -> bool:
    """Whether a holder still keeps its cards: while its own pass mark is there. Only the holder's own passes renew the
    mark and it lapses only by its TTL (GPU_HOLDER_RELEASE_SECONDS), the same against a node under any hotkey, so no
    other node's run releases a holder."""
    return last_pass is not None


def holder_still_held(
    holder: str,
    last_pass: str | None,
    claimant_hotkey: str,
    proof: str | None,
    claimant_identity: str | None = None,
) -> bool:
    """Whether another record's anchor still holds a card against a claimant under `claimant_hotkey`: while the holder
    is live (holder_live). The holder is compared as the whole record field. Against another hotkey the card is held
    only when the holder's proof (`proof`, gpu_attested_key) names the very card the claimant attests this cycle (`claimant_identity`): the attestation
    authenticates a card, not the UUID the host lists it under, so a UUID alone, unattested or on another card, is no
    ownership across hotkeys. A bare
    executor id (a record from before the per-hotkey key) is no hotkey's and never
    proved a card this way, so it holds none against any claimant; get_verified_job_info moves it to its listed owner."""
    if holder_hotkey(holder) != claimant_hotkey and not (
        claimant_identity and proof == attested_proof(holder, claimant_identity)
    ):
        return False
    return holder_live(last_pass)


def holds_only_the_build_mark(last_pass: str | None) -> bool:
    """Whether a holder's pass mark is still the one the index build gave it: its identity check never passed since."""
    return last_pass is not None and last_pass.startswith(BUILD_PASS_TAG)


def gpu_uuid_key(gpu_uuid: str) -> str:
    """A GPU UUID as the index and the anchor comparisons read it: one spelling per card."""
    return gpu_uuid.strip().lower()


def pin_spellings(prefix: str, gpu_uuid: str) -> list[str]:
    """A per-UUID pin's key (gpu_uuid_key), and the spellings a pin written before that may be under: the listed one
    and NVML's own (`GPU-` and lower-case hex), whatever spelling this node lists."""
    key = gpu_uuid_key(gpu_uuid)
    nvml = f"GPU-{key[4:]}" if key.startswith("gpu-") else key
    return list(dict.fromkeys([f"{prefix}:{key}", f"{prefix}:{gpu_uuid}", f"{prefix}:{nvml}"]))


def gpu_anchor_holder_key(gpu_uuid: str) -> str:
    return f"{GPU_ANCHOR_HOLDER_PREFIX}:{gpu_uuid_key(gpu_uuid)}"


def gpu_anchor_since_key(gpu_uuid: str) -> str:
    return f"{GPU_ANCHOR_SINCE_PREFIX}:{gpu_uuid_key(gpu_uuid)}"


def entry_taken_after_anchor(since: str | None, holder_record: dict, own_record: dict) -> bool:
    """Whether a card's entry holder took the entry after the node's own anchor (which also has the card) was set: by
    the order numbers (`since`, the entry's; `anchor_seq`, the anchor's), which never tie. An entry or anchor from
    before the numbers is older than any with one; with neither, the two anchors' times decide (`anchored_at`)."""
    own_seq = own_record.get("anchor_seq")
    if since is not None and own_seq is not None:
        return int(since) > int(own_seq)
    if since is not None or own_seq is not None:
        return since is not None
    return float(holder_record.get("anchored_at") or 0) > float(own_record.get("anchored_at") or 0)


def gpu_identity_pass_key(holder: str) -> str:
    return f"{GPU_IDENTITY_PASS_PREFIX}:{holder}"


def gpu_attested_key(gpu_uuid: str) -> str:
    return f"{GPU_ATTESTED_PREFIX}:{gpu_uuid_key(gpu_uuid)}"


def anchor_uuids(record: dict | None) -> list[str]:
    return [gpu_uuid_key(u) for u in ((record or {}).get(GPU_ANCHOR_KEY) or "").split(",") if u.strip()]


def _decoded(raw) -> str | None:
    return raw.decode() if isinstance(raw, bytes) else raw


def pin_keys(card: str, identity: str) -> tuple[str, str]:
    return f"{KEY_UUID}:{card}", f"{KEY_IDENTITY}:{identity}"


def pin_free(card: str, identity: str, by_uuid: str | None, by_identity: str | None) -> bool:
    """Whether a card (gpu_uuid_key) may be pinned to `identity`: each pin unset or already this binding, the identity
    pin's card read as the check reads it (gpu_uuid_key). Never overwrites another binding, nor leaves half of one."""
    return by_uuid in (None, identity) and (by_identity is None or gpu_uuid_key(by_identity) == card)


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


def _saved_command_id(saved: str) -> str:
    """the command_id of a saved ContainerCreated report; "" when unreadable (never resent anyway)"""
    try:
        return json.loads(saved).get("command_id", "")
    except (ValueError, AttributeError):
        return ""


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

    def executor_create_lock(self, executor_id: str) -> aioredis.lock.Lock:
        """The per-executor create lock (DAH-3436, review); see EXECUTOR_CREATE_LOCK_TIMEOUT.

        Not taken here: a renter's create takes it through `executor_create_exclusion`, the rental probe
        with `acquire(blocking=False)` so it never makes a renter wait.
        """
        return aioredis.lock.Lock(
            self.redis,
            _executor_create_lock_key(executor_id),
            timeout=EXECUTOR_CREATE_LOCK_TIMEOUT,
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

    async def release_cut_off_create_lock(self, executor_id: str, pod_id: str, create_id: str = "") -> None:
        """The create lock a create cut off by a connector restart still holds, released if it is that create's.

        The connector that held it is gone, so nothing releases it before its TTL: the backend's re-send of the
        same create would wait out the rest of EXECUTOR_CREATE_LOCK_TIMEOUT (up to 6 min) and renters deleted the
        pod first. A lock with another token (the rental probe's, another pod's create, or another create of this pod)
        is left alone.
        """
        key = _executor_create_lock_key(executor_id)
        try:
            async with self.redis.pipeline(transaction=True) as pipe:
                await pipe.watch(key)
                if await pipe.get(key) != _renter_create_lock_token(pod_id, create_id).encode():
                    return
                pipe.multi()
                pipe.delete(key)
                await pipe.execute()
        except redis.exceptions.WatchError:
            pass  # released or taken by someone else meanwhile: no longer the cut-off create's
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

    async def record_pending_pod_ports(self, executor_id: str, external_ports: list[int], ttl_seconds: int) -> None:
        """A pod was just given these external ports; the backend's rental list may not show them yet.
        Each port expires on its own (sorted-set score = expiry time), so a later pod never extends an earlier one's."""
        if not external_ports:
            return
        key = f"{POD_PORTS_PENDING_PREFIX}:{executor_id}"
        expires_at = time.time() + ttl_seconds
        await self.redis.zadd(key, {str(port): expires_at for port in external_ports})
        await self.redis.expire(key, ttl_seconds)

    async def pending_pod_ports(self, executor_id: str) -> set[int]:
        key = f"{POD_PORTS_PENDING_PREFIX}:{executor_id}"
        now = time.time()
        await self.redis.zremrangebyscore(key, "-inf", now)
        return {int(port) for port in await self.redis.zrangebyscore(key, now, "+inf")}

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

    async def target_current_since(self, image_ref: str, target: str, now: float, ttl_seconds: int) -> float:
        """When `target` last became the recommended image this validator judges `image_ref` against (epoch s).

        A tag moved away and back is current again from its return, not from its first sighting. Each read renews
        the key, so a target stays current for as long as it is judged against.
        """
        key = f"{CACHED_TEMPLATE_TARGET_SINCE_PREFIX}:{image_ref}"
        async with self.lock:
            raw = await self.redis.get(key)
            since_text, _, held = (raw.decode() if isinstance(raw, bytes) else raw or "").partition(" ")
            try:
                since = float(since_text) if held == target else now
            except ValueError:
                since = now
            await self.redis.set(key, f"{since!r} {target}", ex=ttl_seconds)
        return since

    async def _first_seen(self, key: str, now: float, ttl_seconds: int) -> float:
        # SET NX keeps the first sighting, so every later cycle inside the TTL reads the same instant.
        async with self.lock:
            await self.redis.set(key, repr(now), ex=ttl_seconds, nx=True)
            value = await self.redis.get(key)
        return float(value) if value is not None else now

    async def set(self, key: str, value: str, ex: int | None = None):
        """Set a key-value pair in Redis; `ex` is the key's lifetime in seconds (none = no expiry)."""
        await self.redis.set(key, value, ex=ex)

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
                        if not writes:  # nothing to write: the read it was decided on still holds
                            return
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

    async def recent_host_fault_failures(self, max_age_seconds: float) -> list[str]:
        """The kept replies younger than `max_age_seconds`, oldest command first; older ones are dropped."""
        kept, now = [], time.time()
        for command_id, raw in (await self.hgetall(HOST_FAULT_FAILURES_KEY)).items():
            entry = json.loads(raw)
            if now - entry["at"] > max_age_seconds:
                await self.hdel(HOST_FAULT_FAILURES_KEY, command_id)
            else:
                kept.append(entry)
        return [response for entry in sorted(kept, key=lambda e: e["at"]) for response in entry["responses"]]

    async def add_rented_pod(self, executor: ExecutorSSHInfo, pod_id: str, container_name: str):
        rented_machine = await self.get_rented_machine(executor)
        if not rented_machine:
            rented_machine = {"owner_flag": False, "containers": [{"name": container_name, "pod_id": pod_id}]}
        else:
            rented_machine["containers"].append({"name": container_name, "pod_id": pod_id})
        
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
            return {"owner_flag": data.get("owner_flag", False), "containers": containers}
        
        # check if the data is old structure
        container_name: str = data.get("container_name", "")
        owner_flag: bool = data.get("owner_flag", False)
        if not container_name or not container_name.strip():
            return None
        return {"owner_flag": owner_flag, "containers": [{"name": container_name}]}

    async def rented_pod_ids(self) -> frozenset[str]:
        """pods whose container the rented-machine cache lists, i.e. a create that finished"""
        pod_ids: set[str] = set()
        for raw in (await self.hgetall(RENTED_MACHINE_PREFIX)).values():
            try:
                containers = json.loads(raw).get("containers") or []
            except (ValueError, AttributeError):
                continue
            for container in containers:
                if not isinstance(container, dict):
                    continue
                if container.get("pod_id") and str(container.get("name", "")).strip():
                    pod_ids.add(container["pod_id"])
        return frozenset(pod_ids)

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

    async def remove_pending_pod(
        self, miner_hotkey: str, executor_id: str, pod_id: str, command_id: str = "", kind: str | None = None
    ):
        """Every pending mark of the pod, or only its marks of `kind` when given. command_id given (a rent-finished
        bound to one dispatch): only that dispatch's flag and saved report go, and ones that carry no id (written
        before ids); a reboot's own create keeps its flag and report"""

        def other_dispatch(item_command_id: str) -> bool:
            return bool(command_id and item_command_id and item_command_id != command_id)

        def keep(item: dict) -> bool:
            # a gpu_reset/gpu_clocks mark carries no command_id: a bound receipt never clears one
            return (
                item.get("pod_id", "") != pod_id
                or other_dispatch(item.get("command_id", ""))
                or bool(command_id and item.get("kind"))
                or (kind is not None and item.get("kind") != kind)
            )

        await self._update_pending_pods(
            miner_hotkey, executor_id, lambda pending_pods: [item for item in pending_pods if keep(item)]
        )
        if kind is None:  # clearing one kind of mark (a GPU reset's) is no create's receipt
            # rent-finished is the ContainerCreated's receipt; nothing is resent for a pod no longer pending
            await self._remove_unacked_container_created_unless(pod_id, other_dispatch)

    async def accept_create_dispatch(self, pod_id: str, command_id: str, accepted_ns: int) -> None:
        """Records a create the backend sent, placed by `accepted_ns`, the time the receive loop took its message: the
        latest acceptance is the pod's current dispatch, however late its record lands (a write retried after a Redis
        error cannot put an older dispatch above a newer one). A command id seen before (a redelivery) keeps its
        place: a late duplicate of an older dispatch never becomes current again."""
        key = f"{CREATE_DISPATCH_ORDER_PREFIX}{pod_id}"
        async with self.redis.pipeline(transaction=True) as pipe:
            while True:
                try:
                    await pipe.watch(key)
                    order = _dispatch_order(await pipe.get(key))
                    if command_id not in (e[0] for e in order):
                        order = sorted([*order, [command_id, accepted_ns]], key=lambda e: e[1])
                    pipe.multi()
                    pipe.set(key, json.dumps(order[-CREATE_DISPATCH_ORDER_KEPT:]), ex=CREATE_DISPATCH_ORDER_TTL_SECONDS)
                    await pipe.execute()
                    return
                except redis.exceptions.WatchError:
                    continue

    async def current_create_dispatch(self, pod_id: str) -> str:
        """The command id of the pod's create the backend sent last; "" when none was recorded."""
        return _current_dispatch(_dispatch_order(await self.get(f"{CREATE_DISPATCH_ORDER_PREFIX}{pod_id}")))

    async def _update_pending_pods(
        self,
        miner_hotkey: str,
        executor_id: str,
        change: Callable[[list[dict]], list[dict]],
        also: Callable[[], RedisWrites] | None = None,
    ) -> None:
        """Read, change and write one executor's pending list as one WATCH/MULTI transaction: a concurrent add or
        remove makes EXEC fail and the change rerun on the new list, so neither write is lost (lium-io#1952).
        `also()`, built again at each try, is written in the same EXEC."""
        field = f"{miner_hotkey}:{executor_id}"
        async with self.redis.pipeline(transaction=True) as pipe:
            while True:
                try:
                    await pipe.watch(PENDING_PODS_PREFIX)
                    pending_pods = change(_parse_pending_pods(await pipe.hget(PENDING_PODS_PREFIX, field)))
                    pipe.multi()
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

    async def _remove_unacked_container_created_unless(self, pod_id: str, keep: Callable[[str], bool]) -> None:
        """keep: called with the saved report's command_id. The delete compares the whole saved report, so one a
        newer dispatch saved after the read is never the one deleted."""
        saved = await self.hget(UNACKED_CONTAINER_CREATED_KEY, pod_id)
        if saved is None or keep(_saved_command_id(saved)):
            return
        await self.remove_unacked_container_created(pod_id, saved)

    async def claim_backend_command(self, command_id: str, claim: str) -> BackendCommand | None:
        key = f"{BACKEND_COMMAND_PREFIX}{command_id}"
        while True:
            if await self.redis.set(
                key, claim, nx=True, ex=settings.BACKEND_COMMAND_CLAIM_TTL_SECONDS
            ):
                return None
            existing = await self.redis.get(key)
            if existing is not None:
                existing = BackendCommand.model_validate_json(existing)
                # Redis may retry SET NX after storing our claim but losing the reply.
                return None if existing == BackendCommand.model_validate_json(claim) else existing

    async def update_backend_command(
        self, command_id: str, claim: str, value: str, ttl: int
    ) -> None:
        """ttl 0 keeps the value until it is deleted."""
        # Compare ownership atomically: a stale job must not touch a retry's claim.
        await self.redis.eval(
            """
            if redis.call('GET', KEYS[1]) == ARGV[1] then
                if ARGV[2] == '' then
                    return redis.call('DEL', KEYS[1])
                end
                if ARGV[3] == '0' then
                    return redis.call('SET', KEYS[1], ARGV[2])
                end
                return redis.call('SET', KEYS[1], ARGV[2], 'EX', ARGV[3])
            end
            """,
            1,
            f"{BACKEND_COMMAND_PREFIX}{command_id}",
            claim,
            value,
            ttl,
        )

    async def index_kept_reset_answer(self, pod_id: str, command_id: str) -> None:
        await self.redis.sadd(f"{KEPT_RESET_ANSWERS_PREFIX}{pod_id}", command_id)

    async def drop_kept_reset_answer(self, pod_id: str, command_id: str) -> None:
        """A receipt: the backend has the result, a resend would only replay it."""
        await self._drop_finished_reset_answer(f"{KEPT_RESET_ANSWERS_PREFIX}{pod_id}", command_id)

    async def _drop_finished_reset_answer(self, index_key: str, command_id: str) -> None:
        """Only a finished answer goes, compared and deleted in one step: a reset still running keeps its claim, so a
        resend of it can never start a second run."""
        value = await self.redis.get(f"{BACKEND_COMMAND_PREFIX}{command_id}")
        if value is not None:
            if BackendCommand.model_validate_json(value).state == "running":
                return
            await self.update_backend_command(command_id, value, "", 0)
        await self.redis.srem(index_key, command_id)

    async def drop_kept_reset_answers_of_pod(self, pod_id: str) -> None:
        """The pod's delete: no reset of it is resent any more."""
        key = f"{KEPT_RESET_ANSWERS_PREFIX}{pod_id}"
        for command_id in await self.redis.smembers(key):
            if isinstance(command_id, bytes):
                command_id = command_id.decode()
            await self.redis.delete(f"{BACKEND_COMMAND_PREFIX}{command_id}")
        await self.redis.delete(key)

    async def keep_only_awaited_reset_answers(self, awaited: frozenset[str]) -> None:
        """The backend's list on connect: an answer it no longer awaits is never resent, so it goes."""
        async for key in self.redis.scan_iter(match=f"{KEPT_RESET_ANSWERS_PREFIX}*", count=100):
            for command_id in await self.redis.smembers(key):
                if isinstance(command_id, bytes):
                    command_id = command_id.decode()
                if command_id not in awaited:
                    await self._drop_finished_reset_answer(key, command_id)

    async def clear_running_backend_commands(self) -> None:
        async for key in self.redis.scan_iter(match=f"{BACKEND_COMMAND_PREFIX}*", count=100):
            value = await self.redis.get(key)
            if value is not None and BackendCommand.model_validate_json(value).state == "running":
                await self.redis.delete(key)

    async def add_inflight_backend_create(
        self,
        pod_id: str,
        miner_hotkey: str,
        executor_id: str,
        workload_kind: WorkloadKind,
        create_id: str = "",
        resumes: int = 0,
    ) -> None:
        create = InflightBackendCreate(
            miner_hotkey=miner_hotkey,
            executor_id=executor_id,
            workload_kind=workload_kind,
            started_at_unix_seconds=int(time.time()),
            create_id=create_id,
            resumes=resumes,
        )
        await self.hset(INFLIGHT_BACKEND_CREATES_KEY, _inflight_create_field(pod_id, create_id), create.model_dump_json())

    async def remove_inflight_backend_create(self, pod_id: str, create_id: str = "") -> None:
        """Remove one execution's record; the pod's other executions keep theirs."""
        await self.hdel(INFLIGHT_BACKEND_CREATES_KEY, _inflight_create_field(pod_id, create_id))

    async def add_unacked_container_created(self, pod_id: str, message_json: str) -> None:
        await self.hset(UNACKED_CONTAINER_CREATED_KEY, pod_id, message_json)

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
                    pipe.multi()
                    pipe.hset(UNACKED_CONTAINER_CREATED_KEY, pod_id, message_json)
                    await pipe.execute()
                    return True
                except redis.exceptions.WatchError:
                    continue

    async def remove_unacked_container_created(self, pod_id: str, saved: str | bytes) -> None:
        """Deletes the pod's saved report only while it is still `saved`, the one the caller read: a newer
        dispatch's report saved meanwhile stays (lium-io#1952)."""
        async with self.lock:
            await self.redis.eval(
                "if redis.call('HGET', KEYS[1], ARGV[1]) == ARGV[2] then return redis.call('HDEL', KEYS[1], ARGV[1]) end return 0",
                1,
                UNACKED_CONTAINER_CREATED_KEY,
                pod_id,
                saved,
            )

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
        return any(_pod_of_inflight_create_field(field) == pod_id for field in fields)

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
        return [item for item in pending_pods if item.get("kind") == GPU_RESET_PENDING_KIND]

    async def mark_gpu_reset_recent(
        self, miner_hotkey: str, executor_id: str, pod_id: str, gpu_uuids: list[str], seconds: int
    ) -> None:
        # ponytail: one pod per node; a second pod's reset in the same window replaces the first
        mark = RecentGpuReset(pod_id=pod_id, gpu_uuids=gpu_uuids)
        await self.set(f"{GPU_RESET_RECENT_PREFIX}:{miner_hotkey}:{executor_id}", mark.model_dump_json(), ex=seconds)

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

    async def renting_in_progress(self, miner_hotkey: str, executor_id: str, pod_id: str | None = None) -> bool:
        pending_pods: list[dict] = await self.get_pending_pods(miner_hotkey, executor_id)
        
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
        attested: dict[str, str] | None = None,
        hw: dict[str, dict] | None = None,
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
            passed=success,
            attested=attested,
            hw=hw,
            listed=listed if success else None,
        )

    async def _write_record(
        self,
        field: str,
        after: Callable[[dict], dict],
        holders_seen: dict | None,
        passed: bool = False,
        attested: dict[str, str] | None = None,
        hw: dict[str, dict] | None = None,
        listed: frozenset[str] | None = None,
    ) -> bool:
        """Writes the verified record as `after(current)` in one watched transaction, together with the GPU anchor
        index: each card of the anchor names this record, a card the anchor leaves is released. An anchor moving onto
        a card that another record still holds keeps the old anchor, and the write returns True (the claim was lost):
        a holder other than the one the identity check read this cycle (`holders_seen`), or that holder still
        anchoring the card and passing again by now. A lost claim adds nothing to the record's count. The holder's
        record and pass mark are watched with the card, so a holder renewed before the commit aborts it and the retry
        sees the renewal. A claim under another hotkey that is not lost never takes the entry of a holder whose pass
        mark is still there and whose record still anchors the card: the two coexist. A pass (`passed`) that is not
        lost, for cards the identity check read this cycle, takes the entry of a card its anchor already had from a
        holder that is not live for this node as a claim judges it (its record off the card, or released by
        holder_live: its pass mark has lapsed), and
        from the node's own other record (same hotkey) that has not passed since the index build; so a node that
        coexisted, or one moving between executor ids under its hotkey, holds its card from its first pass after the
        holder lapses. The cards this pass attested (`attested`, UUID
        -> attested identity) get the proof (gpu_attested_key: this record and that identity) only where the entry
        names this record after the write, with the card's pins (KEY_UUID, KEY_IDENTITY) in the same transaction, and a
        card the anchor leaves loses the proof that names this record. A card whose pin binds another card (pin_free
        does not hold) gets no proof, and when that card is new to the anchor the claim is lost; so is the claim of a card
        new to the anchor that carries a UUID pin this write does not prove, or whose attested identity
        pins another card, and, under the enforcement setting, of one
        whose serial names another card. A
        proof holds a card against a claim under another hotkey only when the claim attests that same identity. The
        hardware the check read with no finding (`hw`, UUID -> {"hw", "serial", "pin": the KEY_HW pin the check read}) is
        pinned (KEY_HW where it is still the pin the check read, and KEY_SERIAL where it is free) in the same way: only
        for a card whose entry names this record after the write. These pins are the
        only per-card pins: no card is pinned before the node's first owned anchor. A write that is not a pass pins
        only cards the record already anchored (renewal), never proves one, and pins nothing when the check handed no
        `hw` (an identity finding or an unfinished read). A set
        anchor carries `anchored_at`, the time it was set, and `anchor_seq`, its order number (GPU_ANCHOR_SEQ_KEY), both
        kept until the anchor takes on a card it did not have; an entry the write takes keeps the same number
        (gpu_anchor_since_key), so which came first never rests on two times in one second. Records and entries written
        before the numbers count as older than any with one; only when neither side has a number do the two times
        still decide, ties included (transitional, until every such anchor has moved). A pass (`listed`: the cards it
        lists) whose check finished its reads (`holders_seen` set) renews the record's pass mark in the same
        transaction when every card it anchors after the write is listed; a pass listing only some of them renews
        nothing, and the anchor keeps every card (DAH-3457). A write with no holders
        read (`holders_seen` None: no identity pass that finished its reads this cycle) takes no card that has a holder. Only the
        records involved are watched (this one and the holders it reads, by their version keys), so a write to any other
        record never aborts it; after WRITE_ATTEMPTS aborts nothing is applied and ReadChanged is raised, which withholds
        the run's verdict (VALIDATOR_REDIS_UNAVAILABLE) instead of scoring it."""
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
                    # a card the anchor already had is the node's own: never a claim, never taken from its holder
                    taken = [u for u in new if u not in old]
                    kept = [u for u in old if u in new] if passed else []
                    others = sorted({holders[u] for u in taken + kept if holders[u] and holders[u] != field})
                    passes: dict[str, str | None] = {}
                    records: dict[str, list[str]] = {}
                    proofs: dict[str, str | None] = {}
                    if others:
                        pass_keys = [gpu_identity_pass_key(h) for h in others]
                        claimed = [u for u in taken if holders[u] and holders[u] != field]
                        attested_keys = [gpu_attested_key(u) for u in claimed]
                        await pipe.watch(*pass_keys, *attested_keys, *map(verified_record_version_key, others))
                        passes = dict(zip(others, (_decoded(v) for v in await pipe.mget(pass_keys))))
                        if claimed:
                            proofs = dict(zip(claimed, (_decoded(v) for v in await pipe.mget(attested_keys))))
                        raw_records = await pipe.hmget(VERIFIED_JOB_COUNT_KEY, others)
                        records = {h: anchor_uuids(json.loads(r) if r else {}) for h, r in zip(others, raw_records)}
                    # no hw: the check had a finding or did not finish, so nothing is pinned this cycle; a write that is
                    # not a pass only renews the pins of cards the record already anchored
                    pinnable = (lambda u: True) if passed else (lambda u: u in old)
                    renew = passed or hw is not None
                    proven = {k: i for u, i in (attested or {}).items() if renew and pinnable(k := gpu_uuid_key(u))}
                    read_hw = {k: v for u, v in (hw or {}).items() if pinnable(k := gpu_uuid_key(u))}
                    # a pin only where pin_free holds; both pins are watched, so a binding written before the commit
                    # aborts it and the retry keeps it
                    pin_cards = [u for u in new if u in proven]
                    pins_free: set[str] = set()
                    if pin_cards:
                        keys = [k for u in pin_cards for k in pin_keys(u, proven[u])]
                        await pipe.watch(*keys)
                        pinned = [_decoded(v) for v in await pipe.mget(keys)]
                        pins_free = {
                            u
                            for u, by_uuid, by_identity in zip(pin_cards, pinned[::2], pinned[1::2])
                            if pin_free(u, proven[u], by_uuid, by_identity)
                        }
                    # the hardware pins are watched too; a serial is pinned only where it names no other card
                    hw_cards = [u for u in new if u in read_hw]
                    serials = {u: s for u in hw_cards if (s := read_hw[u].get("serial"))}
                    serials_free: set[str] = set()
                    hw_free: set[str] = set()
                    if hw_cards:
                        serial_keys = [f"{KEY_SERIAL}:{s}" for s in serials.values()]
                        hw_keys = [f"{KEY_HW}:{u}" for u in hw_cards]
                        await pipe.watch(*serial_keys, *hw_keys)
                        # a hardware pin is renewed only while it is what the check read (`pin`): one written since
                        # is kept, and the node's next check reads it and reports hardware_changed_under_uuid
                        stored_hw = [_decoded(v) for v in await pipe.mget(hw_keys)]
                        hw_free = {u for u, v in zip(hw_cards, stored_hw) if v == read_hw[u].get("pin")}
                        if serial_keys:
                            by_serial = [_decoded(v) for v in await pipe.mget(serial_keys)]
                            serials_free = {
                                u for u, v in zip(serials, by_serial) if v is None or gpu_uuid_key(v) == u
                            }
                    # the serial of every card the anchor takes is read and watched whether or not this write is a pass
                    # (only the pins above are limited to `pinnable`): a write that is not a pass moves the anchor too
                    hw_serial = {gpu_uuid_key(u): v.get("serial") for u, v in (hw or {}).items()}
                    claim_serials = {u: s for u in taken if u not in serials and (s := hw_serial.get(u))}
                    claim_serials_free: set[str] = set()
                    if claim_serials:
                        claim_keys = [f"{KEY_SERIAL}:{s}" for s in claim_serials.values()]
                        await pipe.watch(*claim_keys)
                        claim_serials_free = {
                            u
                            for u, raw in zip(claim_serials, await pipe.mget(claim_keys))
                            if (v := _decoded(raw)) is None or gpu_uuid_key(v) == u
                        }
                    # a card new to the anchor that this write does not prove must carry no UUID pin: one pinned to an
                    # attested card is another card's identity
                    unproven = [u for u in taken if u not in proven]
                    uuid_bound: set[str] = set()
                    if unproven:
                        # under every spelling a pin may be under, as the check reads it (a pin written before the
                        # normalized key is under the listed spelling)
                        as_listed = {gpu_uuid_key(u): u.strip() for u in (data.get(GPU_ANCHOR_KEY) or "").split(",")}
                        spellings = {u: pin_spellings(KEY_UUID, as_listed.get(u, u)) for u in unproven}
                        uuid_keys = [k for u in unproven for k in spellings[u]]
                        await pipe.watch(*uuid_keys)
                        stored_uuid = dict(zip(uuid_keys, (_decoded(v) for v in await pipe.mget(uuid_keys))))
                        uuid_bound = {u for u in unproven if any(stored_uuid[k] is not None for k in spellings[u])}
                    # and the identity the check attested for such a card must pin no other card: a write that is not a
                    # pass proves nothing, yet the attested card it takes may already be anchored under another UUID
                    claimed_ids = {
                        k: i for u, i in (attested or {}).items() if (k := gpu_uuid_key(u)) in unproven and i
                    }
                    identity_bound: set[str] = set()
                    if claimed_ids:
                        id_keys = [f"{KEY_IDENTITY}:{i}" for i in claimed_ids.values()]
                        await pipe.watch(*id_keys)
                        identity_bound = {
                            u
                            for u, raw in zip(claimed_ids, await pipe.mget(id_keys))
                            if (v := _decoded(raw)) is not None and gpu_uuid_key(v) != u
                        }
                    # a card new to the anchor whose pin binds another card is a lost claim too: the old anchor stays.
                    # So, under the enforcement setting (a serial is NVML's word, not proof), is one whose serial names
                    # another card
                    serial_bound = settings.GPU_ATTESTATION_IDENTITY_ENFORCEMENT_ENABLED and any(
                        (u in serials and u not in serials_free) or (u in claim_serials and u not in claim_serials_free)
                        for u in taken
                    )
                    if uuid_bound or identity_bound or serial_bound or any(u in proven and u not in pins_free for u in taken) or any(
                        holders[u] is not None
                        and holders[u] != field
                        and (
                            holders[u] != seen.get(u)
                            or (
                                u in records[holders[u]]
                                and holder_still_held(
                                    holders[u], passes[holders[u]], holder_hotkey(field), proofs.get(u), proven.get(u)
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
                    # a card the anchor already had whose holder is not live for this node, as a claim judges it (its
                    # record left the card, or holder_live's release; the proof only matters for claims), or is the
                    # node's own other record (same hotkey) that has not passed since the index build: this pass takes
                    # the entry, as a claim of that card would
                    retaken = set() if lost else {
                        u
                        for u in kept
                        if (h := holders[u]) not in (None, field)
                        and seen.get(u) == h
                        and (
                            u not in records[h]
                            or not holder_live(passes[h])
                            or (holder_hotkey(h) == holder_hotkey(field) and holds_only_the_build_mark(passes[h]))
                        )
                    }
                    # a live holder under another hotkey keeps its entry, proved or not: the claim only coexists
                    coexist = {
                        u
                        for u in taken
                        if (h := holders[u]) not in (None, field)
                        and holder_hotkey(h) != holder_hotkey(field)
                        and u in records[h]
                        and passes[h] is not None
                    }
                    ours = [
                        u
                        for u in new
                        if holders[u] in (None, field)
                        or (u in taken and u not in coexist)
                        or u in retaken
                    ]
                    left = sorted(set(old) - set(new))
                    stale: list[str] = []
                    if left:
                        left_keys = [gpu_attested_key(u) for u in left]
                        await pipe.watch(*left_keys)
                        stale = [
                            u
                            for u, v in zip(left, await pipe.mget(left_keys))
                            if (_decoded(v) or "").split(" ")[0] == field
                        ]
                    # the entries this write takes, and the anchor it sets, get the next order number, set with the
                    # commit: the counter is watched, so a write that took a number between this read and this commit
                    # aborts it, and the numbers follow commit order
                    acquired = [u for u in ours if holders[u] != field]
                    # an anchor that only dropped cards keeps the time and number it took the rest with
                    added = bool(set(new) - set(old))
                    seq = None
                    if acquired or added:
                        await pipe.watch(GPU_ANCHOR_SEQ_KEY)
                        seq = int(_decoded(await pipe.get(GPU_ANCHOR_SEQ_KEY)) or 0) + 1
                    anchored_at = int(time.time()) if added else current.get("anchored_at") if new else None
                    anchor_seq = seq if added else current.get("anchor_seq") if new else None
                    data = {k: v for k, v in data.items() if k not in ("anchored_at", "anchor_seq")}
                    if anchored_at:
                        data["anchored_at"] = anchored_at
                    if anchor_seq:
                        data["anchor_seq"] = anchor_seq
                    pipe.multi()
                    queue_record_write(pipe, field, json.dumps(data))
                    if seq:
                        pipe.set(GPU_ANCHOR_SEQ_KEY, seq)
                    for u in left:
                        if holders[u] == field:
                            pipe.delete(gpu_anchor_holder_key(u), gpu_anchor_since_key(u))
                    for u in acquired:
                        pipe.set(gpu_anchor_since_key(u), seq)
                    if listed is not None and holders_seen is not None and new and set(new) <= listed:
                        pipe.set(gpu_identity_pass_key(field), str(time.time()), ex=GPU_HOLDER_RELEASE_SECONDS)
                    for u in stale:
                        pipe.delete(gpu_attested_key(u))
                    for u in new:
                        # a card new to the anchor takes its entry, as does one retaken; any other only fills a gap
                        take = (u in taken and u not in coexist) or u in retaken
                        pipe.set(gpu_anchor_holder_key(u), field, nx=not take)
                    for u in ours:
                        # a card whose pin binds another card gets no proof: the node's next check pass reads the pin
                        # and reports the conflict. With the proof, a card taken here is pinned from this write
                        if u in pins_free:
                            if passed:
                                proof = attested_proof(field, proven[u])
                                pipe.set(gpu_attested_key(u), proof, ex=GPU_HOLDER_RELEASE_SECONDS)
                            uuid_key, identity_key = pin_keys(u, proven[u])
                            pipe.set(uuid_key, proven[u], ex=KEY_TTL_SECONDS)
                            pipe.set(identity_key, u, ex=KEY_TTL_SECONDS)
                        if u in hw_free:
                            pipe.set(f"{KEY_HW}:{u}", json.dumps(read_hw[u]["hw"]), ex=KEY_TTL_SECONDS)
                        if u in serials_free:
                            pipe.set(f"{KEY_SERIAL}:{serials[u]}", u, ex=KEY_TTL_SECONDS)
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
        for raw_field, raw in (await self.redis.hgetall(VERIFIED_JOB_COUNT_KEY)).items():
            try:
                record = json.loads(raw)
            except ValueError:
                continue
            rank = (float(record.get("anchored_at") or 0), -int(record.get("count") or 0), _decoded(raw_field))
            for gpu_uuid in anchor_uuids(record):
                candidates.setdefault(gpu_uuid, []).append(rank)
        shared: dict[tuple[str, str], list[str]] = {}
        now = f"{BUILD_PASS_TAG}{time.time()}"
        async with self.redis.pipeline(transaction=False) as pipe:
            for gpu_uuid, held in sorted(candidates.items()):
                held.sort()
                holder = held[0][2]
                for *_, other in held[1:]:
                    shared.setdefault((holder, other), []).append(gpu_uuid)
                pipe.set(gpu_anchor_holder_key(gpu_uuid), holder, nx=True)
            for holder in {f for held in candidates.values() for *_, f in held}:
                pipe.set(gpu_identity_pass_key(holder), now, ex=GPU_HOLDER_RELEASE_SECONDS, nx=True)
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
        hw: dict[str, dict] | None = None,
        attested: dict[str, str] | None = None,
    ):
        """`hw` and `attested`: the identity check's hardware read and attested identities, for a re-anchor, so the
        write checks the serials and identity pins of the cards it takes as every anchor write does."""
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
            lost = await self._write_held_reset(field, data, prev_info, holders_seen, hw, attested)
        else:
            lost = await self._write_record(field, lambda current: data, holders_seen, attested=attested, hw=hw)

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
        hw: dict | None = None,
        attested: dict | None = None,
    ) -> bool:
        """DAH-6951: a held reset reconciled with the record as it is now, read and written in one watched
        transaction: a pass that writes the record (an express pass's new GPU anchor) between the read and the write
        aborts it, and it is redone on that write, so the pass's write is never lost."""
        return await self._write_record(
            field,
            lambda current: _after_held_reset(cleared, prev_info, current) if current != prev_info else cleared,
            holders_seen,
            attested=attested,
            hw=hw,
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
        """`field`'s record, after moving the bare-id record into it in one watched transaction with the GPU anchor
        index entries and the pass mark that name the bare id. A record `field` already has (a cycle that ran before
        the backend listed this hotkey) is merged with it: the counts add up, and its own anchor stands unless it has
        none; a copy identical to it (a move that wrote but never deleted) is dropped, not added. Only the entries of
        cards the merged anchor holds move to `field`; the others are released. The moved cards keep the bare
        record's pass mark as it was (value and remaining time) unless `field` has its own."""
        bare_pass, own_pass = gpu_identity_pass_key(executor_id), gpu_identity_pass_key(field)
        async with self.redis.pipeline(transaction=True) as pipe:
            while True:
                try:
                    await pipe.watch(verified_record_version_key(executor_id), verified_record_version_key(field))
                    bare, own = await pipe.hmget(VERIFIED_JOB_COUNT_KEY, [executor_id, field])
                    if not bare:
                        return own
                    data = bare
                    if own and json.loads(own) == json.loads(bare):
                        data = own
                    elif own:
                        moved_in, kept = json.loads(bare), json.loads(own)
                        merged = {**moved_in, **kept}
                        for key in ("count", "failed"):
                            merged[key] = int(moved_in.get(key) or 0) + int(kept.get(key) or 0)
                        merged["spec"] = kept.get("spec") or moved_in.get("spec", "")
                        # the anchor's order number goes with the anchor it numbers
                        merged.pop("anchor_seq", None)
                        if "anchor_seq" in kept and anchor_uuids(kept):
                            merged["anchor_seq"] = kept["anchor_seq"]
                        if not anchor_uuids(kept):
                            merged.pop("anchored_at", None)
                            merged.update(
                                {k: moved_in[k] for k in (GPU_ANCHOR_KEY, "anchored_at", "anchor_seq") if k in moved_in}
                            )
                        data = json.dumps(merged)
                    cards = anchor_uuids(json.loads(bare))
                    keys = [gpu_anchor_holder_key(u) for u in cards]
                    await pipe.watch(bare_pass, own_pass, *keys)
                    holders = [_decoded(v) for v in await pipe.mget(keys)] if keys else []
                    bare_mark, own_mark = (_decoded(v) for v in await pipe.mget([bare_pass, own_pass]))
                    bare_ttl = await pipe.pttl(bare_pass)
                    anchored = set(anchor_uuids(json.loads(data)))
                    pipe.multi()
                    queue_record_write(pipe, field, data)
                    queue_record_write(pipe, executor_id, None)
                    moved = False
                    for u, key, holder in zip(cards, keys, holders):
                        if holder != executor_id:
                            continue
                        if u in anchored:
                            pipe.set(key, field)
                            moved = True
                        else:
                            pipe.delete(key, gpu_anchor_since_key(u))
                    # PTTL -2 or 0: the mark expired after its value was read, so there is nothing left to carry
                    if moved and bare_mark and not own_mark and (bare_ttl > 0 or bare_ttl == -1):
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
