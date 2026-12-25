import asyncio
import contextlib
import contextvars
import dataclasses
import enum
import ipaddress
import json
import logging
import math
import os
import posixpath
import random
import re
import secrets
import shlex
import threading
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Iterator, Sequence
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import cache, partial
from pathlib import Path
from typing import Annotated, Any, NamedTuple, TypeVar
from uuid import UUID, uuid4

import asyncssh
import bittensor
import redis.exceptions
from clients.backend_client import BackendClient
from core.docker_utils import (
    ALPINE_HELPER_IMAGE,
    ContainerDeathDiagnostics,
    DockerCommand,
    bound_host_port,
    collect_container_death_diagnostics,
    df_available_bytes,
    df_command,
    parse_df_available_bytes,
    reports_missing_container,
)
from datura.rental_egress import (
    HELPER_TIMEOUT_SECONDS,
    NO_BOOT_UNIT,
    RULES_MISSING_STEP_DETAIL,
    apply_rules,
    verify_rules,
)
from datura.requests.miner_requests import ExecutorSSHInfo
from fastapi import Depends
from payload_models.payloads import (
    PARALLEL_PROFILER_STEP_NAMES,
    storage_repository_spec,
    AddSshPublicKeyRequest,
    BootstrapRestoreSpec,
    CacheVolume,
    ContainerBaseRequest,
    ContainerCreated,
    ContainerCreateRequest,
    ContainerDeleted,
    ContainerStarted,
    ContainerStopped,
    ContainerDeleteOnNodeLeftRequest,
    ContainerDeleteRequest,
    ContainerStartRequest,
    ContainerStopRequest,
    ContainerWarningCode,
    CustomOptions,
    ExternalVolumeInfo,
    FailedContainerErrorCodes,
    FailedContainerErrorTypes,
    FailedContainerRequest,
    GpuResetErrorCode,
    InstallJupyterServerRequest,
    JupyterInstallationFailed,
    JupyterServerInstalled,
    LockPodGpuClocksRequest,
    PayloadPortMapping,
    PodGpuClocksResult,
    PodGpuResetResult,
    ProfilerStep,
    ProfilerStepName,
    RemoveSshPublicKeysRequest,
    ResetPodGpuRequest,
    SshPubKeyAdded,
    SshPubKeyRemoved,
    VolumeEncryptionStatus,
    WorkloadKind,
    now_ms,
)
from daos.recovery_stop import UnmarkedRecoveryStopDao
from services.attestation_service import AttestationError, AttestationService
from services import build_context as build_context_service
from services import executor_payload, s3fs_cache_disk
from services.const import (
    EDIT_PARKED_SUFFIX,
    PARKED_SUFFIXES,
    RECOVERY_STOPPED_SUFFIX,
    unparked_name,
    KEPT_UNMOUNTED_PREFIX,
    LIUM_POD_ID_LABEL,
    LIUM_CREATE_COMMAND_LABEL,
    LEGACY_LOOPBACK_PLUGIN_ALIAS,
    LOOPBACK_PLUGIN_ALIAS,
    FILLER_CACHE_VOLUME_PREFIXES,
    DPHN_CACHE_FREE_MARGIN_GB,
    DPHN_CACHE_LISTING_FLOOR_GB,
    DPHN_RUNTIME_CACHE_SIZE_GB,
    DPHN_WEIGHTS_CACHE_SIZE_GB,
    DPHN_WEIGHTS_CACHE_VOLUME_PREFIX,
    ENGY_CACHE_VOLUME_PREFIX,
    JOB_CACHE_VOLUME_PREFIX,
    is_cache_volume,
    FILLER_CACHE_MAX_FREE_DISK_SHARE,
    FILLER_RUN_VOLUME_GB_BESIDE_ENGY_CACHE,
    ENGY_CACHE_COMPLETE_SHARE,
    FILLER_CACHE_MIN_FREE_BESIDE_GB,
    CACHE_SWEEP_CONTAINER_NAME,
    DPHN_CACHE_VOLUME_PREFIX,
    FILLER_CONTAINER_PREFIX,
    GPU_WEDGE_SWEEP_SETTLE_SECONDS,
    MAX_POD_PORT_MAPPINGS,
    MIN_POD_PORT_COUNT,
    POD_CONTAINER_PREFIX,
    POD_PORTS_PENDING_TTL_SECONDS,
    PREFERRED_POD_PORTS,
)
from services.container_cleanup import (
    NO_EXEC_FILLER_IMAGE_REPOSITORIES,
    REMOVE_CACHE_SWEEP_CONTAINER,
    evict_cache_volumes_oldest_first,
    idle_filler_images_size_command,
    image_repository,
    rented_list_unknown_reason,
)
from services.cvm_quote_broker import ensure_quote_broker, quote_socket_pod_mount
from services.node_host import node_owner, node_ssh_connect
from services.default_docker_image_digest_service import fetch_docker_hub_digest
from services.gpu_power_limit import (
    NVIDIA_SMI_TIMEOUT_SECONDS,
    POWER_LIMIT_SET_CONCURRENCY,
    GpuPowerCapResult,
    GpuPowerRestoreStateError,
    _query_power_state,
    apply_filler_gpu_power_limits,
    clear_filler_pod_applied_caps,
    raise_low_power_limits_to_default,
    restore_filler_pod_applied_caps,
    restore_all_host_gpu_power_limits,
    restore_filler_pod_gpu_power_limits,
    restore_tracked_gpu_power_limits,
)
from services.prerun_host_probe import (
    DOCKER_MOUNTED_VOLUME_NAMES_CMD,
    DOCKER_PS_ALL_NAMES_IDS_CMD,
    DOCKER_VOLUME_LS_NAME_DRIVER_CMD,
    IMAGE_CONFIG_MISSING,
    PrerunHostProbe,
    image_label_command,
    parse_container_listing,
    parse_prerun_host_probe,
    port_check_container_filters,
    port_check_containers_command,
    prerun_host_probe_command,
)
from services.gpu_clocks import (
    GpuClocksReport,
    lock_filler_gpu_clocks,
    lock_pod_gpu_clocks,
    reset_leftover_clock_locks,
    reset_pod_clock_locks,
)
from services.gpu_reset import (
    RECENT_RENTER_GPU_RESET_SECONDS,
    GpuResetRefused,
    GpuResetReport,
    container_gpu_uuids,
    reset_pod_gpus,
)
from services.gpu_wedge import cure_wedged_gpus, query_wedged_gpu_uuids
from services.hung_gpu_reset import HungGpuResult, reset_hung_pod_gpus
from services.host_memory_guard import TIMEOUT_SECONDS as HOST_MEMORY_GUARD_TIMEOUT_SECONDS
from services.host_memory_guard import (
    EMPTY_GPU_PAGE_POOL,
    apply_host_memory_guard,
    host_ram_reserve_kib,
    parse_guard_output,
)
from services.host_pid_max import (
    MIN_RENTAL_PIDS_LIMIT as _MIN_RENTAL_PIDS_LIMIT,
    READ_HOST_PID_MAX_COMMAND,
    parse_host_pid_max,
    pid_max_refused,
)
from services.image_flatten import (
    FLATTEN_NO_DISK_RENTER_SENTENCE,
    FLATTEN_SIZING_SLACK_BYTES,
    FlattenLockTimedOut,
    FlattenMeasureFailed,
    ImageDiskFacts,
    ImageFlattenNoDisk,
    ImageFlattenRefused,
    flatten_copy_bytes,
    flatten_image_on_host,
    flatten_lease_release_command,
    flatten_sized_mark_command,
    wait_for_node_flatten,
)
from services.loopback_plugin_setup import (
    LOOPBACK_PLUGIN_BUILDS,
    current_loopback_plugin_alias,
    loopback_plugin_build,
    loopback_plugin_probe_marker_path,
    loopback_plugin_setup_command,
    pinned_loopback_plugin_digests,
)
from services.nvidia_devices import (
    COUNTED_HOST_GPU_LIST_CMD,
    build_gpu_docker_config_for_executor,
    parse_complete_counted_gpu_list,
)
from services.cluster_fabric import WIREGUARD_LISTEN_PORT, cluster_pod_networking
from services.overlay_path_probe import REMOVE_CONTAINER_AND_WAIT as REMOVE_OVERLAY_PROBE
from services.redis_service import (
    GPU_CLOCKS_PENDING_KIND,
    GPU_RESET_PENDING_KIND,
    HALF_STARTED_STOP_INDEX_PREFIX,
    EDIT_PARKED_CONTAINER_AFTER_EDIT_SECONDS,
    EDIT_PARKED_CONTAINER_PREFIX,
    EDIT_PARKED_CONTAINER_TTL_SECONDS,
    KEPT_LAYER_SWAP_PREFIX,
    KEPT_LAYER_SWAP_TTL_SECONDS,
    FILLER_IMAGE_DIGESTS_PREFIX,
    FILLER_IMAGE_DIGESTS_TTL_SECONDS,
    FILLER_IMAGE_REPOSITORY_PREFIX,
    IN_CONTAINER_SSH_BOOTSTRAP_PATH,
    RECENT_FILLER_PREFIX,
    RECENT_FILLER_TTL_SECONDS,
    RENTAL_PROBE_FAILED_PREFIX,
    RENTAL_PROBE_OK_PREFIX,
    SSHD_BOOTSTRAP_FAILED_TTL_SECONDS,
    SSHD_VERIFY_FAILED_MARKER,
    STOPPED_BY_RECOVERY_PREFIX,
    STOPPED_BY_RECOVERY_RENAMING,
    STOPPED_BY_RECOVERY_STOPPED,
    STREAMING_LOG_CHANNEL,
    RedisService,
    resumed_create,
    sshd_bootstrap_failed_key,
    sshd_bootstrap_failed_stamp,
)
from services.rental_docker_observability import (
    exec_logged_rental_docker_sdk_operation,
    rental_run_spec_log_fields,
    run_logged_rental_docker_sdk_operation,
)
from services.executor_api_client import ExecutorApiClient, applies_rental_egress
from services.pod_layer_keep import (
    LAYER_START_TIMEOUT_SECONDS,
    KeptLayer,
    LayerNotKept,
    LayerSession,
    finish_layer_swap,
    journal_check_command,
)
from services.rental_docker_sdk import (
    DEFAULT_DOCKER_PULL_TIMEOUT_SECONDS,
    FILLER_VOLUME_LABELS,
    HOST_KILL_EXIT_CODES,
    PULL_STALL_MIN_BYTES,
    PULL_STALL_WINDOW_SECONDS,
    ContainerCreateRefused,
    ContainerExecSpec,
    ContainerNameHeldByOtherCreate,
    ContainerNameTakenOnRetry,
    ContainerGoneBeforeExec,
    ContainerRunSpec,
    ContainerStateSnapshot,
    docker_size,
    ContainerUlimit,
    DeviceMount,
    DriverVolumeMount,
    PortBinding,
    rental_network_for,
    HostDockerUnresponsive,
    RentalDockerConnectionError,
    RentalDockerContainerRestartingError,
    RentalDockerOperationError,
    RentalDockerPullStalled,
    RentalPodBridgeGone,
    created_container_id,
    RentalPodNetworkMoveFailed,
    RentalDockerSdkClient,
    RentalDockerSdkClientFactory,
    VolumeMount,
    build_authorized_keys_exec_spec,
    build_container_command_argv,
    keep_alive_command_for,
    is_docker_container_not_running_error,
    is_docker_not_found_error,
    is_transport_not_reopened,
    is_rental_docker_start_timeout,
    is_rental_docker_transport_drop,
    build_environment_exec_spec,
    build_remove_authorized_keys_exec_spec,
    pull_progress_text,
    rental_docker_error_class,
    require_rental_docker_ssh_host_key,
)
from services.ssh_connect_timing import connect_with_phase_timing
from services import static_sshd
from services.storage_operations import (
    REMOTE_OPERATION_DIRECTORY,
    StorageOperationLaunchError,
    forget_storage_helper,
    new_wipe_token,
    release_storage_volume_lock,
    take_storage_volume_lock,
    note_started_storage_helper,
    run_job_with_secrets,
    remove_finished_helpers_mounting,
    report_storage_operation_failed,
    start_storage_operation,
    supports_bootstrap_restore,
    supports_storage_operation,
    wait_for_storage_operation,
)
from services.task.runner import SSHCommandRunner
from services.task.checks.rented_gpu_drop import report_gpus_lost_on_reset
from services.task.checks.rented_pod_ssh import tcp_connect_fault
from protocol.vc_protocol.validator_requests import PodSshResult
from tenacity import RetryError

from core.config import settings
from core.utils import _m, _StructuredMessage, get_extra_info, retry_ssh_command
from services.ssh_service import SSHService
from services.pod_ssh_host_key import derive_pod_ssh_host_key
from services.volume_keys import VolumeKeyDeriver

logger = logging.getLogger(__name__)
# the report a pod GPU operation (reset or clock lock) returns; each caller gets its own type back
_PodGpuReport = TypeVar("_PodGpuReport", GpuResetReport, GpuClocksReport)

REPOSITORIES = [
    "daturaai/compute-subnet-executor:latest",
    "daturaai/compute-subnet-executor-runner:latest",
    "nickfedor/watchtower",
    "daturaai/pytorch",
    "daturaai/ubuntu",
]

LOG_STREAM_INTERVAL = 0.5  # 500ms — keeps build-log p95 emit→publish under AC-3's
# 2000ms budget (DAH-2211). Was 5s; that was fine for slow `docker pull` lines
# but build phases emit dense progress (one line per layer) and a 5s batch
# would violate the SSE latency requirement.

# Each batch goes to the backend as one LogStreamRequest frame, and its validator socket takes at most 1 MiB per
# frame (lium-platform F-29). A batch is budgeted by the JSON bytes of its entries, fields included, which leaves
# half the frame for the envelope; one line (a renter's Dockerfile prints what it likes) is cut at 16 Ki characters,
# at most 96 KiB once escaped.
LOG_BATCH_MAX_BYTES = 512 * 1024
LOG_LINE_MAX_CHARS = 16 * 1024


def log_batches(
    logs: list[dict], max_bytes: int = LOG_BATCH_MAX_BYTES, line_max_chars: int = LOG_LINE_MAX_CHARS
) -> list[list[dict]]:
    """The queued log entries in order, split so no batch serializes to more than max_bytes; long lines are cut."""
    batches: list[list[dict]] = []
    batch: list[dict] = []
    size = 0
    for log in logs:
        text = log["log_text"]
        if len(text) > line_max_chars:
            # the mark fits inside the cap, so the cut line is no longer than the cap
            mark = f" [cut from {len(text)} chars]"
            log = {**log, "log_text": text[: line_max_chars - len(mark)] + mark}
        entry_bytes = len(json.dumps(log)) + 2  # ASCII-escaped, so never smaller than the frame's UTF-8; + ", "
        if batch and size + entry_bytes > max_bytes:
            batches.append(batch)
            batch, size = [], 0
        batch.append(log)
        size += entry_bytes
    if batch:
        batches.append(batch)
    return batches

# DAH-2364: SIGTERM grace window (docker stop -t semantics) given to a container before
# forced removal. SIGKILL-only removal of GPU-heavy workloads repeatedly triggered a
# containerd/sysbox wedge ("could not kill container ... did not receive an exit event";
# root cause: sysbox-fs FUSE deadlock, fixed separately), leaving orphaned containers
# that hold GPUs and brick the executor.
CONTAINER_STOP_GRACE_SECONDS = 30

# DAH-3467: dockerd answers a force-remove only once the rw layer is unlinked, and that can outlive
# the Docker SDK's 60 s read timeout (prod, 12-14 Sep: 13 deletes, all of them gone by the time the
# backend retried 9-19 min later). A read timeout therefore says "no answer yet", not "failed": the
# container is inspected by name for up to REMOVE_CONFIRM_TIMEOUT_SECONDS; only a 404 counts as gone.
REMOVE_CONFIRM_TIMEOUT_SECONDS = 60.0
REMOVE_CONFIRM_POLL_SECONDS = 5.0
# one inspect over the same Docker-over-SSH client; shorter than the SDK's own 60 s read timeout
REMOVE_CONFIRM_INSPECT_TIMEOUT_SECONDS = 15.0
# dockerd's State.Status while it tears the container down (kill is bounded to ~20 s inside dockerd
# and fails loudly with "did not receive an exit event", so a >60 s remove is in this phase)
_DOCKER_REMOVING_STATUS = "removing"
# The inspect 404 can arrive before dockerd has released the container's named-volume references,
# so the volume removes that follow can fail with "volume is in use" while the backend closes the
# pod on our success. On that path a named volume still in use is retried this many times, this far
# apart. Still in use after that, the volume is left on the host and logged, as any other volume
# error is: the container is gone, and a DeletionInProgress here would count against the backend's
# three delete attempts (POD_DELETE_MAX_ATTEMPTS) and end in a penalty for a node that did remove
# the container (review round 4).
REMOVE_CONFIRM_VOLUME_ATTEMPTS = 6
REMOVE_CONFIRM_VOLUME_RETRY_SECONDS = 5.0
_DOCKER_VOLUME_IN_USE_PHRASE = "volume is in use"
# How long a pod stays in pending_deletions with no delete completing for it. The backend re-asks a
# DeletionInProgress from its retry sweep every 10 min and gives up after three attempts, so a marker
# older than this has no re-ask coming; a probe pod's delete (rental_probe._teardown, a fresh pod id
# each run) is never re-asked at all. Evicted on the next mark or lookup.
PENDING_DELETION_TTL_SECONDS = 3600.0

# Fillers get a shorter grace window than customer workloads. The backend preempts a filler
# before a customer rent with a total budget of FILLER_STOP_WAIT_TIMEOUT_SECONDS (30s in
# the backend) and starts the rent anyway on timeout. This grace must stay strictly below that
# budget with room for the forced removal and the stopped-callback, so a SIGTERM-ignoring filler
# can never burn the whole budget inside docker stop and hold the GPUs into the customer rent.
# Half the budget leaves ~15s of headroom while still letting a well-behaved filler exit cleanly
# and avoid the containerd/sysbox wedge. Keep in sync with the backend FILLER_STOP_WAIT_TIMEOUT_SECONDS.
FILLER_CONTAINER_STOP_GRACE_SECONDS = 15

# DAH-3706: typed event written when a `filler_*` container is still on the host after a
# customer create's `docker rm -fv`. Same name as the backend's FILLER_STILL_RUNNING_EVENT so one
# log query counts both halves. Join key: `executor_uuid` (the validator-side id; the backend's rent
# path writes it too -- its `executor_id` is the backend's DB row id), plus pod_name, container_names, reason.
FILLER_STILL_RUNNING_EVENT = "FILLER_STILL_RUNNING"

# In-container port the cache-template images' start.sh hardcodes for Jupyter
# (`jupyter lab --port=8888`). It reads no port from the environment, so the
# image-managed Jupyter path is only safe while the mapped docker port is this one.
IMAGE_JUPYTER_DOCKER_PORT = 8888

# our build of the s3fs volume plugin (s3fs_volume_plugin/, .github/workflows/s3fs_volume_plugin.yml): the published
# mochoa/s3fs-volume-plugin carries s3fs 1.86, whose retried requests go out unsigned, so S3 refuses a renter's read
# after a network blip and it fails with an I/O error
S3FS_PLUGIN_IMAGE = "daturaai/compute-subnet-validator:s3fs-volume-plugin"
# the same build for ARM nodes (GB10): the x86 one installs there but never starts
S3FS_PLUGIN_IMAGE_ARM64 = f"{S3FS_PLUGIN_IMAGE}-arm64"
S3FS_PLUGIN_INSTALL_RETRIES = 2
S3FS_PLUGIN_INSTALL_RETRY_WAIT_SECONDS = 5


LEGACY_S3FS_PLUGIN_ALIAS = "s3fs"


def _published_ports(
    port_maps: list[tuple[int, int, int]],
    cluster_udp_ports: tuple[int, ...],
) -> tuple[PortBinding, ...]:
    """The rental's own TCP ports, plus the UDP ports a cluster node needs on top.

    WireGuard's handshake is UDP and the fleet publishes only TCP by default, so a cluster node that
    got no UDP port here would raise its interface and never complete a handshake (DAH-2620).
    """
    return (
        *(
            PortBinding(container_port=docker_port, host_port=internal_port)
            for docker_port, internal_port, _ in port_maps
        ),
        *(
            PortBinding(container_port=udp_port, host_port=udp_port, protocol="udp")
            for udp_port in cluster_udp_ports
        ),
    )


def _s3fs_plugin_is_current(reference: str, plugin_image: str) -> bool:
    # `docker plugin create` records the name without the registry, a pull with it
    return reference.removeprefix("docker.io/") == plugin_image


def _s3fs_plugin_alias(volume_name: str) -> str:
    """DAH-2512: one plugin instance per volume.

    A shared instance holds a single credential pair and dies on `plugin disable`,
    so attaching or detaching one pod's volume breaks every other pod on the host.
    """
    return f"s3fs-{volume_name}"

# DAH-2496: sysbox installers reserve one 65536-wide subuid slice per host and map
# every container's root to its base. A wider range is handed out per container.
SYSBOX_SUBUID_SLICE_SIZE = 65536

# DAH-3521: the iptables comment on every DNS ACCEPT a custom build adds to the host
# DOCKER-USER chain. One word, no spaces: `iptables -S` then prints it unquoted and
# `_egress_filter_script` can purge every tagged rule for a DinD IP by text match,
# whatever resolver the rule names.
DIND_DNS_RULE_TAG = "lium-dind-dns"
# Bound on one readiness probe (`docker exec <dind> docker info`) of the custom-build
# DinD; the number of probes is CUSTOM_DOCKERFILE_DIND_READY_TIMEOUT_SECONDS.
DIND_READY_PROBE_MAX_SECONDS = 10

# DAH-1991: tolerate concurrent health_check_* / container_* on the executor.
# Probe TTL is short (~30s); same-command retry within a 90s budget covers the
# documented race without regenerating port mappings.
_PORT_ALLOCATED_PHRASES = ("port is already allocated", "address already in use", "failed to bind host port")
_PORT_ALLOCATED_RETRY_BUDGET_SEC = 90
_PORT_ALLOCATED_RETRY_SLEEP_SEC = 5

PORT_COLLISION_ERROR_CLASS = "port_collision"
_PORT_COLLISION_CANDIDATE_CAP = 3
# Bound on remaps within one create: a second bind refusal (e.g. a filler holding two ports of the
# range) moves that mapping too instead of failing the create.
_PORT_COLLISION_REMAP_CAP = 5
_PORT_COLLISION_PROBE_TIMEOUT_SEC = 10
# SSH and Jupyter are what the renter connects through: never dropped when no free pair is left
_PORT_COLLISION_KEPT_DOCKER_PORTS = frozenset({22, 8888})
# `ss -Hltn` (iproute2) first, `netstat -ltn` where only net-tools is installed; either prints one
# listening socket per line with the local address in one column. Then the host ports running
# containers publish (`0.0.0.0:10071->9101/tcp`): with docker's iptables publishing and no
# userland-proxy those never show as a listening socket.
_LISTENING_PORTS_COMMAND = (
    "{ ss -Hltn 2>/dev/null || netstat -ltn 2>/dev/null; docker ps --format '{{.Ports}}' 2>/dev/null; } || true"
)
# docker ps prints a published block as a range: `0.0.0.0:20040-20049->20040-20049/tcp`
_PUBLISHED_HOST_PORT_RE = re.compile(r":(\d{1,5})(?:-(\d{1,5}))?->[\d-]+/tcp")


class RentalPortCollisionError(RuntimeError):
    """`docker run` could not bind a host port and no free mapped port of the executor's range took
    the pod: the create fails as the `port_collision` class."""

    error_class = PORT_COLLISION_ERROR_CLASS


def _port_allocated_phrase(exc: BaseException) -> str | None:
    """The `_PORT_ALLOCATED_PHRASES` entry the daemon's refusal carries, or None."""
    text = str(exc)
    return next((phrase for phrase in _PORT_ALLOCATED_PHRASES if phrase in text), None)


def port_collision_error_class(exc: BaseException) -> str | None:
    """`port_collision` when the create died on a host port bind, for the failure event's counter.

    A typed `RentalPortCollisionError`, or any refusal text in the exception's
    cause chain that names an already-bound host port.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, RentalPortCollisionError) or _port_allocated_phrase(current):
            return PORT_COLLISION_ERROR_CLASS
        current = current.__cause__ or current.__context__
    return None


def _bound_host_port_from_error(exc: BaseException) -> int | None:
    """The host port dockerd could not bind, read from its refusal text; None when the text has none."""
    return bound_host_port(str(exc))


def _spare_port_pairs(
    advertised: list[PayloadPortMapping] | None,
    port_maps: list[tuple[int, int, int]],
) -> list[PayloadPortMapping]:
    """The executor's advertised (internal, external) pairs the pod is not using, by host port."""
    used_internal = {internal for _, internal, _ in port_maps}
    used_external = {external for _, _, external in port_maps}
    spare = [
        pair
        for pair in advertised or ()
        if pair.internal_port not in used_internal and pair.external_port not in used_external
    ]
    spare.sort(key=lambda pair: pair.internal_port)
    return spare


def _port_collision_candidates(
    spare: list[PayloadPortMapping], *, after_host_port: int, cap: int = _PORT_COLLISION_CANDIDATE_CAP
) -> list[PayloadPortMapping]:
    """The next free pairs after the colliding host port, wrapping to the range's start; at most `cap`."""
    later = [pair for pair in spare if pair.internal_port > after_host_port]
    earlier = [pair for pair in spare if pair.internal_port <= after_host_port]
    return (later + earlier)[:cap]


def _parse_listening_ports(output: str) -> set[int]:
    """Local ports out of `ss -Hltn` / `netstat -ltn` lines (`0.0.0.0:9101`, `[::]:22`, `*:8888`),
    plus the host ports of `docker ps` Ports lines (`0.0.0.0:10071->9101/tcp, :::10071->9101/tcp`, ranges too)."""
    # A difference array over 1..65535: any number of published ranges costs O(matches + 65535), never a set per range.
    delta = [0] * 65537
    for match in _PUBLISHED_HOST_PORT_RE.finditer(output):
        first, last = int(match[1]), int(match[2] or match[1])
        first, last = max(first, 1), min(last, 65535)
        if first <= last:
            delta[first] += 1
            delta[last + 1] -= 1
    ports: set[int] = set()
    covered = 0
    for port in range(1, 65536):
        covered += delta[port]
        if covered:
            ports.add(port)
    for line in output.splitlines():
        for column in line.split():
            if column.endswith("*") or ":" not in column:
                continue
            _, _, port_text = column.rpartition(":")
            if port_text.isdigit() and 0 < int(port_text) <= 65535:
                ports.add(int(port_text))
    return ports


_DPHN_CACHE_EMPTY_KB = 1024
_CACHE_SIZE_IN_NAME = re.compile(rf"^(?:{ENGY_CACHE_VOLUME_PREFIX}hf_|{JOB_CACHE_VOLUME_PREFIX})(\d+)gb_")


def _cache_download_gb(volume_name: str) -> float:
    # DAH-5014: an Engy checkpoint's size is in its name (engy_cache_hf_<N>gb_...), and so is a provider job
    # cache's (DAH-6406); one without it is never afforded. A Dolphin name carries no size: its weights and
    # runtime volumes have fixed sizes.
    if volume_name.startswith(DPHN_WEIGHTS_CACHE_VOLUME_PREFIX):
        return DPHN_WEIGHTS_CACHE_SIZE_GB
    if volume_name.startswith(DPHN_CACHE_VOLUME_PREFIX):
        return DPHN_RUNTIME_CACHE_SIZE_GB
    match: re.Match[str] | None = _CACHE_SIZE_IN_NAME.match(volume_name)
    return int(match.group(1)) if match else math.inf


def _filler_run_volume_gb(volume_limit_gb: int | None, cache_volumes: list[CacheVolume] | None) -> int | None:
    # DAH-5192: with the Engy checkpoint in its mounted cache, the run volume would only hold it a second time.
    if volume_limit_gb is None or not any(v.name.startswith(ENGY_CACHE_VOLUME_PREFIX) for v in cache_volumes or []):
        return volume_limit_gb
    return min(volume_limit_gb, FILLER_RUN_VOLUME_GB_BESIDE_ENGY_CACHE)


_VLOOPBACK_MOUNT_ERROR_PHRASES = (
    "VolumeDriver.Mount",
    "cannot create mount point dir",
    "file exists",
)
_VLOOPBACK_DRIVER_PREFIX = "vloopback"
# Shared with core.docker_utils so exactly one helper image lands on nodes.
_VLOOPBACK_REPAIR_IMAGE = ALPINE_HELPER_IMAGE
_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC = 30
# DAH-5101: a rental's volume files are unlinked before the stop and once more before the kill when
# the pod outlives the SIGTERM grace, so the unmount at the stop flushes only what the pod wrote
# after the last wipe. The host ends the rm at this many seconds. The wipe and the SIGTERM wait each
# run on their own SSH connection, which ends _OWN_SSH_CONNECTION_MARGIN_SEC after the host timeout.
# A filler is never wiped: its delete must answer inside the backend's FILLER_STOP_WAIT_TIMEOUT_SECONDS
# (30 s), which the FILLER_CONTAINER_STOP_GRACE_SECONDS and the removal already fill.
_VOLUME_WIPE_TIMEOUT_SEC = 30
_OWN_SSH_CONNECTION_MARGIN_SEC = 5
# dockerd's default data-root; the repair reads the real one from `docker info` and uses this only
# when that lookup fails (DAH-3217).
_DEFAULT_DOCKER_ROOT_DIR = "/var/lib/docker"
_ANONYMOUS_VOLUME_NAME_RE = re.compile(r"[0-9a-f]{64}")
_DOCKER_VOLUME_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
# a clamp within 5% is listing drift (the scrape is ~15 min old and a filler download may still be writing);
# below it the renter is short-changed, so the create fails and the backend's rent retry moves the pod to another node
RENTAL_VOLUME_MIN_SHARE_OF_ORDER = 0.95
RENTAL_DISK_SHORT_STEP = "rental_disk_short"
# The fail-closed host reads, named apart from the old `host_pid_max`/`host_ram_kib`/`host_gpu_count` steps: those also
# failed when an early probe held a one-session sshd, so the backend counts only these as the node's own miss
# (review on lium-platform#3256).
HOST_READ_PID_MAX_STEP = "host_read_pid_max"
HOST_READ_RAM_KIB_STEP = "host_read_ram_kib"
HOST_READ_GPU_COUNT_STEP = "host_read_gpu_count"
# the host memory guard that ends the host reads; its step only names a channel it may still hold
HOST_MEMORY_GUARD_STEP = "host_memory_guard"
# each fail-closed host read, on the validator side: its open, then its command
_HOST_READ_TIMEOUT_SECONDS = 15
# a create whose host dockerd gives no answer (HostDockerUnresponsive: its version request at the Docker SDK connect, or
# `docker version` once a filler's rm timed out) fails here at once as the host's fault, instead of waiting on it
HOST_DOCKER_UNRESPONSIVE_STEP = "host_docker_unresponsive"
HOST_DOCKER_LIVENESS_COMMAND = "docker version --format '{{.Server.Version}}'"
# DAH-5260: `docker volume rm` of the 1561 GB kimi-k3 cache unlinks ~1.5 TB; ext4 frees ~180 GB/s of
# extents (22 GB in 0.12 s measured), so ~10 s. The bound only stops a wedged dockerd holding the create.
CACHE_VOLUME_REMOVE_TIMEOUT_SECONDS = 600
# the helper's `du` has `timeout 60`; this bounds the whole size read, `docker rm -f` included
CACHE_SIZE_READ_TIMEOUT_SECONDS = 90
_KIB_PER_GIB = 1024 * 1024
_LOCAL_VOLUME_TIMEOUT_THRESHOLD_GB = 100
_LOCAL_VOLUME_TIMEOUT_BASE_SEC = 30
_LOCAL_VOLUME_TIMEOUT_GB_PER_SEC = 10
_LOCAL_VOLUME_TIMEOUT_MAX_SEC = 180
_FILLER_EXTERNAL_PORT_OFFSET = 20
_LIUM_CIPHER_MOUNT = "/lium-cipher"
_ENOTCONN_TEXT = "Transport endpoint is not connected"
# gocryptfs ignores names that start with gocryptfs.longname. and end with .name in readdir and
# fsck. The plain model cache lives under that name so it never shows in the decrypted view.
_MODEL_CACHE_DIR_NAME = (
    "gocryptfs.longname.758139df67d8fdd832288937f3845209c042538d94ae796615edad405a4c32d9.name"
)
_MODEL_CACHE_ROOT = f"{_LIUM_CIPHER_MOUNT}/{_MODEL_CACHE_DIR_NAME}"
# a wedged dockerd must not hold the create: every model-cache probe and exec is bounded
_MODEL_CACHE_COMMAND_TIMEOUT_SECONDS = 30
# each command of the encrypted volume setup (the gocryptfs init or mount exec, the image USER read, the workspace
# chown and write probe) ends on the host by then: a wedged dockerd or FUSE mount must not hold a start, and with it
# the pod's start lock, forever. The mount exec is the longest, a key derivation and a mount: seconds.
_VOLUME_SETUP_COMMAND_TIMEOUT_SECONDS = 60
_START_AFTER_MOUNT_LIMIT_SECONDS = _VOLUME_SETUP_COMMAND_TIMEOUT_SECONDS + 30
_ENCRYPTED_VOLUME_IMAGE_LABEL = "lium.volume_encryption.enable"
DOCKER_FILLER_VOLUME_LS_NAME_DRIVER_CMD = DOCKER_VOLUME_LS_NAME_DRIVER_CMD.replace(
    "volume ls",
    "volume ls " + " ".join(f"--filter label={key}={value}" for key, value in FILLER_VOLUME_LABELS.items()),
    1,
)
# Where the gocryptfs passphrase and the script that carries it live for the second they exist
# inside the rental container. /dev/shm is the tmpfs Docker (and sysbox) mount into every
# container; /tmp is part of the container's writable layer, i.e. a directory on the provider's
# disk, where an unlinked file stays recoverable until its blocks are reused.
_VOLUME_SETUP_TMPFS = "/dev/shm"
# DAH-3274 (review, 14 Sep): the create-time restore into an encrypted volume runs through the
# pod's own mount while the image's entrypoint is already running, so the entrypoint and the
# restore write under /root at the same time. Until the workload can be held stopped for the
# whole restore, the create refuses an encrypted `--restore-backup` before the volume and the
# pod exist. Not a setting: nothing in config can lift it. The follow-up that holds the workload
# removes this constant; the probes and the post-mount restore below it are the path it holds back.
_ENCRYPTED_BOOTSTRAP_RESTORE_ON_HOLD = True
# the path comes from a customer-authored template and the backend only requires a leading slash,
# so anything that is not a plain absolute path is refused here rather than mounted over
_PLAINTEXT_PATH_RE = re.compile(r"^(?:/(?!\.{1,2}(?:/|$))[A-Za-z0-9._-]+)+$")


class _VolumeEncryptionState(enum.Enum):
    ENCRYPTED = "encrypted"
    PLAIN = "plain"
    UNKNOWN = "unknown"


_DOCKER_REMOVAL_IN_PROGRESS_PHRASES = ("409", "removal", "already in progress")
_DOCKER_READ_TIMEOUT_PHRASE = "read timed out"
_DOCKER_READ_TIMEOUT_EXCEPTION_NAMES = frozenset({"ReadTimeout", "ReadTimeoutError"})
# DAH-2991: dockerd sent SIGKILL but containerd never reported the task gone — the process is wedged
# (uninterruptible I/O). `docker rm -f` fails the same way on every retry; only a direct kill of the
# init and its shim over SSH gets past it (ticket-0287: 4 backend deletes, 5 h at score 0).
_DOCKER_COULD_NOT_KILL_PHRASES = ("could not kill", "did not receive an exit event")
HOST_KEY_REQUIRED_EXTRA = {
    "ssh_host_key_missing": True,
    "docker_sdk_host_key_required": True,
}
# Keep the rental create_container SSH session alive while long docker pulls
# are quiet. With 30s/4, AsyncSSH declares a dead peer after about 2 minutes.
_CREATE_CONTAINER_SSH_KEEPALIVE_INTERVAL_SEC = 30
_CREATE_CONTAINER_SSH_KEEPALIVE_COUNT_MAX = 4
_DOCKER_PULL_TIMEOUT_SECONDS = DEFAULT_DOCKER_PULL_TIMEOUT_SECONDS
_INSPECTOR_LIFECYCLE_TIMEOUT_SECONDS = 30
# DAH-3257: the pre-run probe carries one nvidia-smi query plus seven docker/procfs listings that
# take milliseconds, so its bound is the one the per-command path puts on that nvidia-smi query
# (30 s); a probe slower than this is a hung host, and the per-command path takes over.
_PRERUN_HOST_PROBE_TIMEOUT_SECONDS = NVIDIA_SMI_TIMEOUT_SECONDS
# DAH-3980: a forced rm of a few containers takes about a second; a hung dockerd must fail the
# customer's create at the cleanup step instead of hanging it
_CUSTOMER_CONTAINER_REMOVAL_TIMEOUT_SECONDS = 60
# DAH-5392: bounds the backend's rental-active answers for a create's whole sweep of unlisted pods; no answer keeps the pod
_POD_RENTAL_ACTIVE_TIMEOUT_SECONDS = 15
# a provider could leave thousands of stopped pod_<uuid> containers: one sweep asks about at most this many,
# and keeps the rest unchecked (a later create's sweep asks again)
MAX_UNLISTED_POD_LOOKUPS = 20
# the names come from the provider's docker ps: read their rentals this many at a time, never all at once
_POD_RENTAL_READS_AT_ONCE = 16
# DAH-5012: after that rm times out on fillers only, one host command kills their processes directly and
# reads whether each is exiting; bounded on its own, since the rm's deadline is spent by then
_STUCK_FILLER_PROBE_TIMEOUT_SECONDS = 15
# a filler the probe found not exiting may still be removed by dockerd before the cleanup deadline: re-list this often
_STUCK_FILLER_RELIST_SECONDS = 3
# DAH-5019: a filler's rm takes 1-2 s, but on some hosts its killed processes take 12-60 s to exit (GPU teardown)
# and dockerd waits for that; the customer needs only that they are exiting, so the settle step reads it this soon
_FILLER_ONLY_RM_TIMEOUT_SECONDS = 5
# DAH-6249: removing a 1 TB run volume took under 1 s in prod (23 Dec); a hung dockerd must not hold the create
_KILLED_FILLER_VOLUME_RM_TIMEOUT_SECONDS = 10
# failure_step of a customer create whose filler (our own container) is still alive after the kill:
# not `container_cleanup`, which the backend counts against the provider's node
FILLER_REMOVAL_STUCK_STEP = "filler_removal_stuck"
# Linux task flag set by do_exit(): the process was killed and is tearing down (/proc/<pid>/stat field 9)
_PF_EXITING = 0x4


def _missing_rental_docker_host_key_log_text(
    default_extra: dict[str, Any],
    exc: RentalDockerConnectionError,
):
    return _m(
        "Missing executor SSH host key for rental Docker SDK operation",
        extra=get_extra_info({**default_extra, **HOST_KEY_REQUIRED_EXTRA, "error": str(exc)}),
    )


class _BoundLog:
    # structured logger bound to a default_extra, so a call site stays one line
    def __init__(self, base_extra: dict[str, Any]):
        self.base_extra = base_extra

    def _message(self, message: str, **fields: Any) -> _StructuredMessage:
        return _m(message, extra=get_extra_info({**self.base_extra, **fields}))

    # stacklevel=2 keeps the logged file/function/line pointing at the call site
    # rather than at this wrapper
    def info(self, message: str, **fields: Any) -> None:
        logger.info(self._message(message, **fields), stacklevel=2)

    def warning(self, message: str, **fields: Any) -> None:
        logger.warning(self._message(message, **fields), stacklevel=2)

    def error(self, message: str, *, exc_info: bool = False, **fields: Any) -> None:
        logger.error(self._message(message, **fields), exc_info=exc_info, stacklevel=2)


def _delete_container_log_extra(
    payload: ContainerDeleteRequest,
    executor_info: ExecutorSSHInfo,
) -> dict[str, Any]:
    return {
        "miner_hotkey": payload.miner_hotkey,
        "executor_uuid": payload.executor_id,
        "pod_id": payload.pod_id,
        "workload_kind": payload.workload_kind.value,
        "executor_ip_address": executor_info.address,
        "executor_port": executor_info.port,
        "executor_ssh_username": executor_info.ssh_username,
        "executor_ssh_port": executor_info.ssh_port,
    }


def _validate_delete_volume_names(payload: ContainerDeleteRequest) -> None:
    # raise ValueError on an unsafe volume name; the quoted result is unused, these names
    # reach the Docker SDK rather than a shell
    if payload.local_volume:
        _quote_safe_docker_volume_name(payload.local_volume, field_name="local_volume")
    if payload.external_volume:
        _quote_safe_docker_volume_name(payload.external_volume, field_name="external_volume")


@contextlib.contextmanager
def _best_effort_delete_step(log: _BoundLog, step: str, **fields: Any) -> Iterator[None]:
    # swallow a post-removal teardown failure: the container is already gone, so failing the
    # request here would make the backend retry a doomed undeploy and penalize the miner
    try:
        yield
    except Exception as exc:
        # DAH-3593: a volume or container that was already gone is INFO (the delete is idempotent
        # by design, DAH-2345). Any other step failing here — Redis, the inspector stop, a GPU
        # sweep — is still a WARNING: nothing else logs it.
        if is_docker_not_found_error(exc):
            log.info(
                "delete_container post-teardown step failed (non-fatal)",
                step=step,
                reason="already_gone",
                error=str(exc),
                **fields,
            )
        else:
            log.warning(
                "delete_container post-teardown step failed (non-fatal)",
                step=step,
                error=str(exc),
                **fields,
            )


# DAH-2183: fresh vloopback sizing — compute effective volume/storage limits
# from on-host disk state when the backend sends disk_share.
_FRESH_SIZING_OVERHEAD_GB = 20   # reserved for system/docker overhead when reconstructing the pool
_FRESH_SIZING_HEADROOM_GB = 10   # min free space left on the fs after volume allocation
_FRESH_SIZING_GB_BYTES = 1024 ** 3
# The loopback plugin backs a volume with one sparse file and ext4 caps a file at 16 TiB.
_FRESH_SIZING_MAX_VOLUME_GB = 16 * 1024 - 1


def rental_volume_is_sparse(disk_share: float | None, storage_limit_gb: int | None) -> bool:
    """A rental's loop volume is sparse only for a full-node rental whose container disk has a limit."""
    return disk_share is not None and disk_share >= 1.0 and storage_limit_gb is not None
_VOLUME_SIZE_OPTION_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([kmgt]?)b?", re.IGNORECASE)
_VOLUME_SIZE_SUFFIX_MULTIPLIERS = {
    "": 1,
    "k": 1024,
    "m": 1024 ** 2,
    "g": 1024 ** 3,
    "t": 1024 ** 4,
}


class VolumeMinSizeError(Exception):
    """Fresh vloopback sizing produced a volume smaller than the requested minimum."""


@dataclass
class VolumeSizingResult:
    volume_limit_gb: int | None    # -> docker volume create -o size=
    storage_limit_gb: int | None   # -> docker run --storage-opt size=
    path: str                      # "fresh" | "legacy" | "fresh_fallback"
    capped_by: str | None = None   # "pool" | "request_cap" | "df_guard" (fresh path only)
    df_avail_bytes: int | None = None
    existing_volumes_bytes: int | None = None


# New volumes go to a second plugin installed beside the old one under the same name with a tag:
# `_is_vloopback_driver` matches both. The untagged name resolves to the old `vloopback:latest`,
# whose volumes live inside its rootfs, so only `_fall_back_to_old_loopback_plugin` may name it.
_LOOPBACK_PLUGIN_INSTALL_TIMEOUT_SECONDS = 60
_LOOPBACK_PLUGIN_UNAME_TIMEOUT_SECONDS = 10
# the direct-I/O generation also mounts a probe volume (volume create + mkfs, a helper-image run that
# may pull, a sync) before it writes its marker; on a host whose dockerd starts containers slowly the
# install budget alone cut the probe short, and every new-volume rental re-ran it until one finished
_LOOPBACK_PLUGIN_PROBED_SETUP_TIMEOUT_SECONDS = 150
# how much longer than the host's `timeout` the validator waits: for a connection that stops answering
_HOST_TIMEOUT_VALIDATOR_MARGIN_SECONDS = 10
_PROBE_OUTPUT_LOG_CAP = 512
# the volume host probe (with its df helper container) ends on the host by then; a probe that
# does not answer returns None and the create takes the per-command path
_VOLUME_HOST_PROBE_TIMEOUT_SECONDS = 30
# a missing plugin makes `docker plugin inspect` print a blank stdout line before it fails,
# so only the last line is the state: true / false / absent
def _loopback_plugin_state_command(loopback_plugin_alias: str) -> str:
    plugin_state_command = (
        "( /usr/bin/docker plugin inspect --format '{{.Enabled}}' "
        f"{shlex.quote(loopback_plugin_alias)} 2>/dev/null || echo absent) | tail -n 1"
    )
    marker_path = loopback_plugin_probe_marker_path(loopback_plugin_alias)
    if marker_path is None:
        return plugin_state_command
    # "true" only once the setup script's probe volume mounted on this installation of this pinned
    # build (the marker holds its digest and the plugin's ID and settings, printed as the script
    # prints them); an enabled plugin still being probed, whose probe was cut short, probed as an
    # earlier build, installed again or set to another data directory reads "unverified" and goes
    # through setup
    installation_command = (
        "/usr/bin/docker plugin inspect --format '{{.Id}} {{json .Settings.Env}}' "
        f"{shlex.quote(loopback_plugin_alias)} 2>/dev/null"
    )
    # a marker of any pinned build of this alias counts: the setup wrote it for the build of this host's CPU
    marker_differs = " && ".join(
        f'[ "$(cat {shlex.quote(marker_path)} 2>/dev/null)" != "{digest} $({installation_command})" ]'
        for digest in pinned_loopback_plugin_digests(loopback_plugin_alias)
    )
    return (
        f'state="$( {plugin_state_command})"; '
        f'if [ "$state" = true ] && {marker_differs}; '
        'then echo unverified; else echo "$state"; fi'
    )


def _current_loopback_plugin_state_command() -> str:
    return _loopback_plugin_state_command(current_loopback_plugin_alias())


# the failure_step of a restart whose kept workspace volume Docker no longer has: retrying cannot bring it back
WORKSPACE_VOLUME_MISSING_STEP = "workspace_volume_missing"


class WorkspaceVolumeMissingError(RuntimeError):
    """Docker answered that the pod's kept workspace volume does not exist on the host."""


class NoUsableLoopbackPluginError(Exception):
    """The current plugin cannot be used and no fallback plugin can be: the validator never installs
    or enables the legacy plugin, so the rent fails naming the fallbacks' states."""

    def __init__(self, current_plugin_unusable_reason: str, current_alias: str, old_plugin_states: dict[str, str]):
        # "plugin vloopback" + "disabled" is what the stats classifier files as volume.plugin_disabled
        states = ", ".join(f"plugin {alias} state {state}" for alias, state in old_plugin_states.items())
        generation = LOOPBACK_PLUGIN_BUILDS[current_alias].generation
        super().__init__(
            f"no usable vloopback plugin on host ({generation}: {current_plugin_unusable_reason}; old {states})"
        )


@dataclass
class VolumeHostProbe:
    """What one SSH round trip learns about the host before a local volume is created
    (DAH-3240). The same facts the fresh-sizing path collected over
    three commands, plus the loopback plugin state that lets `create_local_volume` skip
    `docker plugin install` — a Docker Hub round trip — when the plugin is already enabled."""

    docker_root_dir: str
    df_avail_bytes: int | None          # None when the probe was asked not to measure df
    vloopback_volume_names: list[str]   # names only; sizes still need `docker volume inspect`
    loopback_plugin_enabled: bool       # `docker plugin inspect --format {{.Enabled}}` said true (v3: and its probe marker is there)
    loopback_plugin_installed: bool = False  # said true or false (installed, maybe disabled)
    root_error: str = ""  # why `docker info` gave no root, when docker_root_dir is ""
    docker_root_fs_type: str = ""  # `stat -f -c %T` of the root ("ext2/ext3", "xfs", "btrfs", ...), "" when unknown
    docker_root_free_bytes: int | None = None  # free disk of that filesystem, None when unknown


# DAH-7683: a loop volume needs this under it. On btrfs a full host disk shuts down the volume's filesystem;
# ZFS refuses the plugin's direct I/O, so the volume does not mount.
_LOOP_VOLUME_DOCKER_ROOT_FS_TYPES = ("ext2/ext3", "xfs")
# Free disk that stays beside a preallocated volume: the backend's own system reserve in calc_volume_storage_limit.
_FREE_GB_BESIDE_PREALLOCATED_VOLUME = 20


def docker_disk_takes_preallocated_loop_volume(
    host_probe: VolumeHostProbe | None, volume_limit_gb: int, flatten_copy_bytes: int | None
) -> bool:
    """DAH-7683: True when the Docker root is on ext4 or XFS and has room for the whole volume file beside the system
    reserve and the one-layer copy that a many-layer image on Sysbox needs (`flatten_copy_bytes`). The backend sized
    the volume before the image pull; the probe reads the disk after it."""
    if host_probe is None or host_probe.docker_root_fs_type not in _LOOP_VOLUME_DOCKER_ROOT_FS_TYPES:
        return False
    if host_probe.docker_root_free_bytes is None:
        return False
    needed_bytes = (volume_limit_gb + _FREE_GB_BESIDE_PREALLOCATED_VOLUME) * 1024**3 + (flatten_copy_bytes or 0)
    return host_probe.docker_root_free_bytes >= needed_bytes


@dataclass
class ContainerCleanupReport:
    """What `clean_existing_containers` vouches for about its removal, filled in when passed."""

    # one `docker rm -fv` exited 0, the re-read `docker ps -a` lists no filler, no `docker volume rm` ran
    removed_cleanly_without_volume_rm: bool = False


def _remove_and_list_containers_command(targets: list[str], volume_names: list[str]) -> str:
    """One shell line for a customer create's removal (DAH-3980): `docker rm -fv` of the ``targets``
    (a listed ID, or the name when no ID was listed), its exit status, the `docker ps -a` names and
    full IDs left after it, that listing's exit status, then `docker volume rm` of the unprotected
    volumes, if any. Every output line is tagged so the parser never guesses."""
    names = " ".join(shlex.quote(target) for target in targets)
    command = (
        f"/usr/bin/docker rm -fv {names} >/dev/null; rm_rc=$?; printf 'RM\\t%s\\n' \"$rm_rc\"; "
        "/usr/bin/docker ps -a --no-trunc --format 'NAME\\t{{.Names}} {{.ID}}'; ps_rc=$?; "
        "printf 'PS\\t%s\\n' \"$ps_rc\""
    )
    if volume_names:
        volumes = " ".join(shlex.quote(volume) for volume in volume_names)
        command += f"; /usr/bin/docker volume rm {volumes} >/dev/null 2>&1 || true"
    return command


# `docker ps -a` as parse_container_listing reads it: the names, and name -> full ID
ContainerListing = tuple[tuple[str, ...], dict[str, str]]


def _killed_filler_volumes_rm_command(volume_names: list[str]) -> str:
    volumes = " ".join(shlex.quote(name) for name in volume_names)
    return f"timeout -k 2 {_KILLED_FILLER_VOLUME_RM_TIMEOUT_SECONDS} /usr/bin/docker volume rm {volumes}"


def _docker_rm_command(targets: list[str]) -> str:
    return "/usr/bin/docker rm -fv " + " ".join(shlex.quote(target) for target in targets)


class RentalDiskFit(NamedTuple):
    """What a customer rental needs free beside the filler caches (DAH-5260)."""

    own_gb: float  # its volume (unless already on disk); the container storage is a quota, not disk
    existing_gb: float  # pod volumes already on disk less the sizing overhead (fresh sizing only)
    disk_share: float
    fresh_sizing: bool
    needs_free_gb: float


class CustomerContainerRemoval(NamedTuple):
    first_rm_exited_zero: bool
    listing_after_rm: ContainerListing | None


class FillerRemovalAtSshConnect(NamedTuple):
    # every filler it removed (or tried to); "" when the listing carried no ID
    listed_id_by_filler_name: dict[str, str]
    removed_cleanly_without_volume_rm: bool


class RemoveAndListContainersOutput(NamedTuple):
    rm_exit_status: int | None
    listing_after_rm: ContainerListing | None


# DAH-3980: a customer create's running check lists every container in the same exec, tagged as the
# removal's listing is, then that listing's exit status
_RUNNING_CHECK_LISTING_CMD = (
    "/usr/bin/docker ps -a --no-trunc --format 'NAME\\t{{.Names}} {{.ID}}'; printf 'PS\\t%s\\n' \"$?\""
)


def _parse_running_check_with_listing(stdout: str) -> tuple[bool, ContainerListing | None]:
    """(the container is running, the host's listing): an untagged line is the running container's ID;
    the listing is None unless it exited 0."""
    running = False
    names: list[str] = []
    ps_statuses: list[str] = []
    for line in stdout.splitlines():
        tag, _, value = line.partition("\t")
        if tag == "NAME":
            if value:
                names.append(value)
        elif tag == "PS":
            ps_statuses.append(value)
        elif line.strip():
            running = True
    return running, parse_container_listing(names) if ps_statuses == ["0"] else None


def _parse_remove_and_list_containers(stdout: str) -> RemoveAndListContainersOutput:
    """(rm exit status, the listing after the rm). The status is None when its line is missing,
    repeated or not a number; the listing is None unless it exited 0 -- an untagged line makes both
    None, so an ambiguous output never reads as a clean removal."""
    rm_statuses: list[str] = []
    ps_statuses: list[str] = []
    names: list[str] = []
    for line in stdout.splitlines():
        tag, _, value = line.partition("\t")
        if tag == "RM":
            rm_statuses.append(value)
        elif tag == "PS":
            ps_statuses.append(value)
        elif tag == "NAME":
            if value:
                names.append(value)
        else:
            return RemoveAndListContainersOutput(None, None)
    rm_exit_status = int(rm_statuses[0]) if len(rm_statuses) == 1 and rm_statuses[0].isdigit() else None
    return RemoveAndListContainersOutput(
        rm_exit_status, parse_container_listing(names) if ps_statuses == ["0"] else None
    )


def _docker_root_dir_shell() -> str:
    """Sets $root to Docker's data root, printing `ROOTERR\t<exit status> <stderr>` when `docker info`
    gives none. Some hosts' `docker info` prints no DockerRootDir while the volume API answers in the
    same trip, so the root is then read from a local volume's Mountpoint (<root>/volumes/<name>/_data).
    shortcut: a host with no local volume stays unknown (its reason names docker info's error); read the
    root from a throwaway volume if the reasons show such hosts.
    One `docker info` call with stdout and stderr together, the root on its own tagged line: no temporary
    file (a host without a writable /tmp lost the root to it) and no second call (a slow failing docker info
    would cost its time twice)."""
    return (
        "info=\"$(/usr/bin/docker info --format 'DOCKERROOT={{.DockerRootDir}}' 2>&1)\"; info_status=$?; "
        "root=\"$(printf '%s\\n' \"$info\" | sed -n 's/^DOCKERROOT=//p' | head -n 1)\"; "
        'case "$root" in /*) ;; *) '
        "info_err=\"$(printf '%s\\n' \"$info\" | grep -v '^DOCKERROOT=' | head -c 300 | tr '\\n' ' ')\"; "
        "printf 'ROOTERR\\t%s %s\\n' \"$info_status\" \"$info_err\"; "
        "mount=\"$(/usr/bin/docker volume ls -q --filter driver=local | head -n 1 "
        "| xargs -r /usr/bin/docker volume inspect --format '{{.Mountpoint}}')\"; "
        # the name holds no "/", so the last /volumes/ is the one before it
        'case "$mount" in /*/volumes/*/_data) root="${mount%/volumes/*}" ;; *) root="" ;; esac ;; esac; '
    )


def _parse_root_error(line: str) -> str:
    # a ROOTERR line's `<exit status> <stderr>`, as the reason names it
    exit_status, _, stderr = line.partition("\t")[2].strip().partition(" ")
    return (f"docker info exit {exit_status}" + (f": {stderr.strip()}" if stderr.strip() else ""))[:_PROBE_OUTPUT_LOG_CAP]


def _parse_docker_root_dir(stdout: str) -> tuple[str, str]:
    """The output of _docker_root_dir_shell then the root on its own line: the root ("" when unknown)
    and why `docker info` gave none ("" when it did)."""
    lines = [line for line in stdout.split("\n") if line.strip()]
    errors = [_parse_root_error(line) for line in lines if line.startswith("ROOTERR\t")]
    roots = [line.strip() for line in lines if not line.startswith("ROOTERR\t")]
    return (roots[-1] if roots else ""), (errors[-1] if errors else "")


def _volume_host_probe_command(*, with_df: bool) -> str:
    """One shell line: DockerRootDir, (optionally) df through the helper container, the volume
    list and the loopback plugin state, each output line tagged so the parser never guesses.
    Sections are joined with `;` — a failing section leaves its tag out (the volume list, whose
    empty output is legitimate, is followed by a `VOLS\\t<exit status>` line) and the parser raises."""
    df_cmd = df_command('"$root"')
    df_part = (
        # df prints two lines; fold them onto one tagged line (\n → \r) so every record stays one line
        f"case \"$root\" in /*) printf 'DF\\t%s\\n' \"$({df_cmd} | tr '\\n' '\\r')\" ;; esac; "
        if with_df
        else ""
    )
    return (
        _docker_root_dir_shell()
        + "printf 'ROOT\\t%s\\n' \"$root\"; "
        f"{df_part}"
        "/usr/bin/docker volume ls --format 'VOL\\t{{.Name}}\\t{{.Driver}}'; "
        "printf 'VOLS\\t%s\\n' \"$?\"; "
        # the executor shares the host's PIDs: pid 1's root is the host's filesystem
        "case \"$root\" in /*) printf 'ROOTFS\\t%s\\n' \"$(stat -f -c '%T %a %S' \"/proc/1/root$root\" 2>/dev/null)\" ;; esac; "
        # the space keeps `$( (` from reading as arithmetic `$((`
        f"printf 'PLUGIN\\t%s\\n' \"$( {_current_loopback_plugin_state_command()})\""
    )


def _parse_volume_host_probe(stdout: str, *, with_df: bool) -> VolumeHostProbe:
    docker_root_dir: str | None = None
    root_error = ""
    df_avail_bytes: int | None = None
    volume_names: list[str] = []
    volume_ls_status: str | None = None
    plugin_state: str | None = None
    docker_root_fs_type = ""
    docker_root_free_bytes: int | None = None
    # the echoed output is host-controlled: cap what reaches the log
    shown = stdout[:_PROBE_OUTPUT_LOG_CAP]
    # split on "\n" only: str.splitlines() would also split at the "\r" the DF record uses
    for raw_line in stdout.split("\n"):
        tag, _, rest = raw_line.partition("\t")
        if tag == "ROOT":
            docker_root_dir = rest.strip()
        elif tag == "ROOTERR":
            root_error = _parse_root_error(raw_line)
        elif tag == "DF":
            # the multi-line df output travels on one line with \r in place of \n
            try:
                df_avail_bytes = parse_df_available_bytes(rest.replace("\r", "\n"))
            except Exception as exc:
                raise Exception(f"volume host probe: unexpected df output in {shown!r}") from exc
        elif tag == "VOL":
            name, _, driver = rest.partition("\t")
            if _is_reserved_vloopback_volume(name, driver.strip()):
                volume_names.append(name)
        elif tag == "VOLS":
            volume_ls_status = rest.strip()
        elif tag == "PLUGIN":
            plugin_state = rest.strip()
        elif tag == "ROOTFS":
            # "<type> <free blocks> <block size>"; the type of an unknown filesystem has a space in it
            fs_type, _, block_size = rest.strip().rpartition(" ")
            fs_type, _, free_blocks = fs_type.rpartition(" ")
            if free_blocks.isdigit() and block_size.isdigit():
                docker_root_fs_type = fs_type[:_PROBE_OUTPUT_LOG_CAP]
                docker_root_free_bytes = int(free_blocks) * int(block_size)
    if docker_root_dir is None:
        raise Exception(f"volume host probe: no ROOT line in {shown!r}")
    # an empty root is an answer (docker info gave none, root_error says why): re-asking would cost its time again
    if with_df and docker_root_dir and df_avail_bytes is None:
        raise Exception(f"volume host probe: no df output in {shown!r}")
    if volume_ls_status != "0":
        # an empty volume list is legitimate, a failed `docker volume ls` is not: without this the
        # probe would report zero existing volumes and the fresh sizing would overstate the pool
        raise Exception(f"volume host probe: docker volume ls exit status {volume_ls_status!r} in {shown!r}")
    if plugin_state is None:
        raise Exception(f"volume host probe: no plugin state in {shown!r}")
    return VolumeHostProbe(
        docker_root_dir=docker_root_dir,
        df_avail_bytes=df_avail_bytes,
        vloopback_volume_names=volume_names,
        loopback_plugin_enabled=plugin_state == "true",
        loopback_plugin_installed=plugin_state in ("true", "false"),
        root_error=root_error,
        docker_root_fs_type=docker_root_fs_type,
        docker_root_free_bytes=docker_root_free_bytes,
    )


def _parse_volume_size_to_bytes(value: str | None) -> int | None:
    """Parse a docker volume size into bytes.

    Accepts raw byte counts (vloopback ``Status.size-max``) and human size
    strings like ``19g`` / ``1t`` (vloopback ``Options.size``).
    """
    text = (value or "").strip()
    if not text:
        return None
    match = _VOLUME_SIZE_OPTION_RE.fullmatch(text)
    if not match:
        return None
    number, suffix = match.groups()
    return int(float(number) * _VOLUME_SIZE_SUFFIX_MULTIPLIERS[suffix.lower()])


def _exception_texts(exc: Exception) -> list[str]:
    texts = [str(exc)]
    if isinstance(exc, RetryError):
        last_exception = exc.last_attempt.exception()
        if last_exception is not None:
            texts.append(str(last_exception))
    return texts


# DAH-2211 follow-up: how much of a failed custom build's output travels with the failure. The renter
# wrote the Dockerfile, so its build output is theirs to see; the cap keeps the wire message small.
CUSTOM_BUILD_LOG_TAIL_LINES = 25
CUSTOM_BUILD_LOG_TAIL_MAX_CHARS = 2000
# How many non-blank lines the node sends back. More than the renter's tail, because buildx can print a
# Go stack trace after the ERROR line; custom_build_log_tail drops it before cutting to 25.
CUSTOM_BUILD_LOG_SHIPPED_LINES = 200
# The build command's own exit-code marker on stderr (`echo BUILD_FAILED_RC=$rc >&2`): the streamer's
# failure signal, not a build line, so it never counts toward the renter's tail.
CUSTOM_BUILD_FAILED_MARKER = "BUILD_FAILED_RC="
# What execute_and_stream_logs returns as stderr when asyncio.wait_for fires — that text alone: the
# process's own stderr is dropped with the cancelled stream. A failed build that PRINTED "process timed
# out" comes back with its tail and the BUILD_FAILED_RC= marker around it, so it is not a timeout.
STREAM_TIMEOUT_STDERR = "Process timed out"
# `docker save | docker load` fails on the HOST daemon's side (its paths, its disk); that stderr is
# for ops, the renter's tail gets this fixed line.
CUSTOM_BUILD_EXPORT_FAILED_REASON = "built image could not be loaded onto the executor"
# stderr with no BUILD_FAILED_RC= marker: the build script never finished and the text is the host
# daemon's `docker exec` error, so the renter gets this fixed line.
CUSTOM_BUILD_INTERRUPTED_REASON = "build container stopped before the build finished"
# The SSH connection to the node dropped mid-build: not the renter's Dockerfile, so its own step.
CUSTOM_BUILD_SSH_LOST_REASON = "the connection to the node was lost during the build; please retry"
# The build's exit code round-trips through a file in the DinD container's /tmp. When that file
# cannot be written or read (the overlay is full or read-only) the build is treated as failed and
# this line ends its tail, so the renter and the tests see WHY rather than `[: Illegal number:`.
CUSTOM_BUILD_RC_UNREADABLE_REASON = (
    "build exit code could not be read back (the build container could not write to /tmp); "
    "the build is treated as failed"
)
# Paths inside the DinD container. Tests patch these; production keeps them under /tmp, outside /build.
CUSTOM_BUILD_LOG_FILE = "/tmp/lium-build.log"
CUSTOM_BUILD_RC_FILE = "/tmp/lium-build.rc"


class CustomBuildOutcome(NamedTuple):
    """What `_custom_build_image` returns: `ok`, the `failure_step` name and the renter-facing `log_tail`
    (None, None on success)."""

    ok: bool
    failure_step: str | None
    log_tail: str | None


# A Go stack trace buildx prints after its `ERROR: failed to solve: ...` line on some failures: a frame
# (`sync.(*Once).Do`), its file (`/usr/local/go/src/sync/once.go:67`) and the `<pid> <version> <binary>` header of
# each goroutine dump. Kept, they push the one line that names the renter's mistake out of the tail.
_GO_STACK_FRAME_RE = re.compile(r"^[\w.\-/@*()]+:?\d*$")
_GO_STACK_HEADER_RE = re.compile(r"^\d+ (?:v\S+ )?/\S+")


def _is_go_stack_line(line: str) -> bool:
    text = line.strip()
    return bool(
        _GO_STACK_HEADER_RE.match(text)
        or (
            "." in text
            and ("/" in text or "(" in text or text.startswith("runtime."))
            and _GO_STACK_FRAME_RE.match(text)
        )
    )


def custom_build_log_tail(output: str | None) -> str | None:
    """The last CUSTOM_BUILD_LOG_TAIL_LINES non-empty lines of a build's output, cut to
    CUSTOM_BUILD_LOG_TAIL_MAX_CHARS from the end (the error is at the bottom). The BUILD_FAILED_RC=
    marker line and buildx's Go stack trace are dropped before the cap, so a failed build yields 25 build lines,
    not 24 and the marker. None when there is nothing."""
    lines = [
        line.rstrip()
        for line in (output or "").splitlines()
        if line.strip()
        and not line.lstrip().startswith(CUSTOM_BUILD_FAILED_MARKER)
        and not _is_go_stack_line(line)
    ]
    if not lines:
        return None
    tail = "\n".join(lines[-CUSTOM_BUILD_LOG_TAIL_LINES:])
    return tail[-CUSTOM_BUILD_LOG_TAIL_MAX_CHARS:]


def custom_build_export_timeout(
    size_bytes: int | None, floor_s: int, elapsed_s: float, min_bytes_per_s: int, budget_s: int
) -> int:
    """Seconds the image export may take: the image's size at `min_bytes_per_s`, at least
    `floor_s` (the build timeout), but never past what is left of `budget_s` after `elapsed_s`
    (the backend fails a pod still PENDING after 1 h): the budget wins over the floor."""
    scaled = math.ceil(size_bytes / min_bytes_per_s) if size_bytes else 0
    # at least 1: the streamer reads a 0 timeout as no timeout
    return max(1, min(max(floor_s, scaled), int(budget_s - elapsed_s)))


def stream_timed_out(err: str | None) -> bool:
    """True only when stderr is the streamer's own timeout sentinel and nothing else."""
    return (err or "").strip().lower() == STREAM_TIMEOUT_STDERR.lower()


def custom_build_inner_command(image_tag: str, ctx: str) -> str:
    """The `sh -c` body that runs `docker build` inside the DinD container. Build output goes to
    stdout (the streamer's success lines) and to CUSTOM_BUILD_LOG_FILE; on a non-zero exit the last
    CUSTOM_BUILD_LOG_SHIPPED_LINES non-blank lines of that file go to stderr, then the
    BUILD_FAILED_RC=<rc> marker; the exit code is the build's (no pipefail needed: it is read
    back from CUSTOM_BUILD_RC_FILE). An rc file that cannot be written or read makes the build a
    failure (rc 1) whose tail ends with CUSTOM_BUILD_RC_UNREADABLE_REASON — never a bare `exit`
    that reads as success. No single quotes, so the caller's shlex.quote keeps the text verbatim."""
    return (
        f"{{ docker build --progress=plain --pull "
        f"-t {shlex.quote(image_tag)} {shlex.quote(ctx)} 2>&1; echo $? > {CUSTOM_BUILD_RC_FILE}; }} "
        f"| tee {CUSTOM_BUILD_LOG_FILE}; rc=$(cat {CUSTOM_BUILD_RC_FILE} 2>/dev/null); "
        'if [ -z "$rc" ]; then rc=1; rc_lost=1; fi; '
        f'if [ "$rc" -ne 0 ]; then grep -v "^[[:space:]]*$" {CUSTOM_BUILD_LOG_FILE} '
        f"| tail -n {CUSTOM_BUILD_LOG_SHIPPED_LINES} >&2; "
        f'if [ -n "$rc_lost" ]; then echo "{CUSTOM_BUILD_RC_UNREADABLE_REASON}" >&2; fi; '
        f"echo {CUSTOM_BUILD_FAILED_MARKER}$rc >&2; fi; exit $rc"
    )


# DAH-3505: the create steps whose exception text is the Docker daemon's own reason for the
# volume (size, plugin, disk, or the SDK's transport) and carries no executor host data.
VOLUME_STEP_NAMES = frozenset({"volume_sizing", "volume_creation"})
VOLUME_STEP_DETAIL_MAX_CHARS = 300
# docker-py's SSH transport stack (urllib3 over a paramiko channel) raises these once the session
# under the Docker SDK client is gone; the text alone reads like a code bug, so the detail says what
# it means.
DEAD_DOCKER_SSH_SESSION_MARKERS = (
    "has no attribute 'settimeout'",
    "SSH session not active",
    "Socket is closed",
)
DEAD_DOCKER_SSH_SESSION_HINT = (
    "the Docker connection to the executor dropped while the pod was being prepared"
)


def _exception_text_on_one_line(exc: BaseException) -> str:
    """The exception's text on one line, whitespace collapsed."""
    return " ".join(str(exc).split())


def _is_dead_docker_ssh_session(exc: BaseException) -> bool:
    text = _exception_text_on_one_line(exc)
    return any(marker in text for marker in DEAD_DOCKER_SSH_SESSION_MARKERS)


def volume_step_detail(exc: BaseException) -> str | None:
    """One bounded line saying why the volume step failed, or None when the exception has no text.
    A dead Docker SDK transport gets a plain-language hint in front of the raw error."""
    text = _exception_text_on_one_line(exc)
    if not text:
        return None
    if _is_dead_docker_ssh_session(exc):
        text = f"{DEAD_DOCKER_SSH_SESSION_HINT}: {text}"
    return text[:VOLUME_STEP_DETAIL_MAX_CHARS]


# A create that fails here failed on the node itself: its storage refused the volume, or a GPU it
# advertises is gone. Such a failure stands like a failed rental probe, so the node scores 0 until a
# probe on it passes instead of going to the next renter. docker_run is left out: runc echoes the
# renter's command in its start error, so no text there is the node's alone.
_HOST_FAULT_CREATE_STEPS = frozenset({"volume_creation", "gpu_flags", HOST_DOCKER_UNRESPONSIVE_STEP})
# a recreate that must keep the pod's files (DAH-8672): refused for now, or for as long as the pod is as it is
LAYER_NOT_KEPT_STEP = "container_layer_not_kept"
LAYER_CANNOT_BE_KEPT_STEP = "container_layer_cannot_be_kept"
# rental_probe.STEP_CONTAINER_START: the stamp reads as that probe step failing at the create step
_RENTAL_PROBE_CONTAINER_START_STEP = "container_start"


# create_container steps before the validator reached the host: a drop there is the validator's own route
# (rental_probe._CREATE_STEPS_BEFORE_THE_HOST)
_CREATE_STEPS_BEFORE_THE_HOST = frozenset({"ssh_connect", "docker_sdk_ssh_host_key"})


class RentalEgressGuardRefused(RuntimeError):
    """The host's link-local egress drop could not be applied to a pod's bridge, so the pod was not started.

    A host fault: its reply carries ExecutorUnreachable (the backend's no-billing code for a failed reboot) whenever no
    original of the pod is running; ``pod_running`` is set by a start of an already running container."""

    pod_running = False


# the pod's guarded bridge lost before `docker start` (DAH-6737): gone, or Docker refusing to move the stopped pod onto
# it. Our reaper, in every validator process, keeps every bridge a create or start holds (_pod_bridge_held), so only
# the host removes it: a host fault, never PodDownNotHostFault (review on lium-platform#3246)
_BRIDGE_LOST = (RentalPodBridgeGone, RentalPodNetworkMoveFailed)


# the pod's pre-start egress guard, all of it (DAH-6737)
PRE_START_GUARD_SECONDS = 180
GPU_PAGE_POOL_SECONDS = 20
# a guard inside a caller's deadline (an edit's undo) ends this long before it, so its refusal is what the caller sees
_PRE_START_GUARD_DEADLINE_MARGIN_SECONDS = 5
# one renewal or release of a bridge reservation: dial, command and close, well inside the renewal period
BRIDGE_HOLD_COMMAND_SECONDS = 30


@dataclasses.dataclass
class _PodBridgeHold:
    """A pod bridge's host-side reservation (DAH-6737): taken by its guard before the bridge is ensured, released when
    the create or start that holds it ends, after its container references the bridge."""

    network: str
    # opens an SSH connection of the hold's own (the node's pinned host key): the guard, the renewals and the release
    # never take a session of the connection the create or undo runs its other commands on (MaxSessions=1)
    connect: Callable[[], Any] | None = None
    token: str = dataclasses.field(default_factory=lambda: secrets.token_hex(8))
    # set by the guard once the drop is confirmed on the reserved bridge. Only then is the reservation renewed and
    # released; a refused guard's reservation, which may never have been written, is left to expire unrenewed
    guarded: bool = False
    # the connection the guard ran on, for a hold with no `connect` of its own
    borrowed: Any = None
    # the caller's deadline (event loop time, an edit's undo): the release ends before it, so a stalled release never
    # turns the undo's own result into its timeout
    deadline: float | None = None


async def _empty_gpu_page_pool(ssh, own_session: bool, guard_ends: float, default_extra: dict) -> None:
    """Right before a pod starts on a GB10: see EMPTY_GPU_PAGE_POOL. Best-effort: a failure is logged, the start goes on."""
    # the helper takes up to three times its timeout: a quarter of the time left ends before the guard's deadline
    seconds = min(GPU_PAGE_POOL_SECONDS, max(0.0, guard_ends - asyncio.get_running_loop().time()) / 4)
    try:
        done = await _run_closing_channel_on_timeout(ssh, EMPTY_GPU_PAGE_POOL, seconds)
        failed = parse_guard_output(done.stdout or "")["failed"]
    except SshSessionMayStillBeTakenError as exc:
        if not own_session:
            raise  # the caller's next commands need this connection's only session
        ssh.abort()
        failed = [repr(exc)[:300]]
    except Exception as exc:  # noqa: BLE001 — best-effort: logged below, the pod start goes on
        failed = [repr(exc)[:300]]
    if failed:
        logger.warning(_m("GPU_PAGE_POOL_NOT_EMPTIED", extra=get_extra_info({**default_extra, "failed": failed})))


async def _on_own_ssh(connect: Callable[[], Any], work: Callable[[Any], Awaitable[Any]]) -> Any:
    """``work`` on a connection ``connect`` opens, aborted on any exit but a return: a command cancelled at its
    deadline never keeps the connection's only session, and the close never waits on a host that stopped answering."""
    async with connect() as own_ssh:
        try:
            return await work(own_ssh)
        except BaseException:
            if (abort := getattr(own_ssh, "abort", None)) is not None:
                abort()
            raise


def _hold_command_seconds(hold: _PodBridgeHold) -> float:
    if hold.deadline is None:
        return BRIDGE_HOLD_COMMAND_SECONDS
    left = hold.deadline - asyncio.get_running_loop().time() - _PRE_START_GUARD_DEADLINE_MARGIN_SECONDS
    return max(0.0, min(BRIDGE_HOLD_COMMAND_SECONDS, left))


async def _on_hold_session(hold: _PodBridgeHold, command: Callable[..., Awaitable[None]]) -> None:
    async with asyncio.timeout(_hold_command_seconds(hold)):
        if hold.connect is None:
            await command(hold.borrowed, hold.network, hold.token)
        else:
            await _on_own_ssh(hold.connect, lambda ssh: command(ssh, hold.network, hold.token))


async def _renew_pod_bridge_hold(hold: _PodBridgeHold) -> None:
    """Keeps the hold's reservation from expiring while its create or start is live: one that stops (this process
    restarted) lets the bridge be reaped once no container references it."""
    from services.task.checks.rental_egress_guard import BRIDGE_RESERVATION_RENEW_SECONDS, renew_pod_bridge

    while True:
        await asyncio.sleep(BRIDGE_RESERVATION_RENEW_SECONDS)
        if not hold.guarded:
            continue
        try:
            await _on_hold_session(hold, renew_pod_bridge)
        except Exception as exc:  # noqa: BLE001 — the next renewal tries again before the reservation expires
            logger.warning(_m("Pod bridge reservation not renewed", extra={"network": hold.network, "error": str(exc)}))


@contextlib.asynccontextmanager
async def _pod_bridge_held(
    network: str | None, connect: Callable[[], Any] | None = None, deadline: float | None = None
):
    """``connect`` opens a connection of the hold's own; without it (a caller with no pinned host key to dial
    with) the hold uses the connection its guard ran on. ``deadline``: the caller's, which the release ends before."""
    from services.task.checks.rental_egress_guard import release_pod_bridge

    hold = _PodBridgeHold(network, connect, deadline=deadline) if network else None
    renewal = asyncio.create_task(_renew_pod_bridge_hold(hold)) if hold is not None else None
    try:
        yield hold
    finally:
        if renewal is not None:
            renewal.cancel()  # not awaited: a renewal mid-flight can at most leave a reservation that then expires
        # no time left before the caller's deadline: the reservation expires, unrenewed
        if hold is not None and hold.guarded and _hold_command_seconds(hold) > 0:
            try:
                await _on_hold_session(hold, release_pod_bridge)
            except Exception as exc:  # noqa: BLE001 — a reservation left behind expires, unrenewed
                logger.warning(_m("Pod bridge reservation not released", extra={"network": network, "error": str(exc)}))


def failed_create_error_code(
    last_exc: BaseException | None,
    *,
    container_vanished: bool,
    filler_refused: bool,
    undo_guard_refused: bool,
    pod_left_down: bool,
    undo_bridge_lost: bool = False,
) -> FailedContainerErrorCodes:
    """The error code of a failed create, edit or reboot (DAH-6737). `pod_left_down`: Docker reported no container of
    the pod running afterwards (nothing was there to restore counts as down); a running or unread pod stays billed.

    Down after the host's egress guard refused the replacement (or its rules read back missing), or after the pod's guarded bridge was lost (removed
    on the host, or Docker refusing to move the stopped pod onto it, at the start or at the undo): ExecutorUnreachable,
    the host's. Down after the undo's own guard was refused or read the rules back missing, the one refusal the
    validator can prove is its own: PodDownNotHostFault, not billed and not the host's, whatever the replacement failed
    on, a vanished replacement included (F-26)."""
    if pod_left_down and (isinstance(last_exc, (RentalEgressGuardRefused, *_BRIDGE_LOST)) or undo_bridge_lost):
        return FailedContainerErrorCodes.ExecutorUnreachable
    if pod_left_down and undo_guard_refused:
        return FailedContainerErrorCodes.PodDownNotHostFault
    # rules read back missing: no host fault was proven, so the undo's own refusal above decides first
    if pod_left_down and isinstance(last_exc, _RentalEgressRulesMissing):
        return FailedContainerErrorCodes.ExecutorUnreachable
    if container_vanished:
        return FailedContainerErrorCodes.ContainerVanished
    if filler_refused:
        return FailedContainerErrorCodes.RentingInProgress
    return FailedContainerErrorCodes.UnknownError


def is_host_fault_create_failure(current_step: str | None, error: BaseException | None = None) -> bool:
    """A failure on the node itself, or the node's Docker connection over SSH dropping on a step past the connect
    (after the SDK call's own retry, where it has one): a node whose link keeps dropping fails every create,
    renter's or filler's, while its checks pass. The probe this stamps decides: one clean create clears it."""
    if current_step in _HOST_FAULT_CREATE_STEPS or isinstance(error, (RentalEgressGuardRefused, *_BRIDGE_LOST)):
        return True
    return (
        error is not None
        and current_step not in _CREATE_STEPS_BEFORE_THE_HOST
        and is_rental_docker_transport_drop(error)
    )


# DAH-5118: once an image has more layers than fit in one page of overlayfs mount options (no fixed count:
# it depends on the data-root path length, ~50 layers with a long root), Docker passes them as relative paths, and Sysbox 0.7.1 cannot ID-map them: `l/<id>` on the classic
# overlay2 store (nestybox/sysbox#725, fixed in sysbox-runc main 90a493b, not in a release yet), `<n>/fs`
# on the containerd store with Sysbox 0.6.6 and older. The same image starts on other nodes.
_SYSBOX_RELATIVE_LAYER_RE = re.compile(r"setting up ID-mapped mount on path (?:l/[A-Z0-9]+|\d+/fs) ")
SYSBOX_MANY_LAYERS_RENTER_SENTENCE = (
    "this image has too many layers for this node's storage driver; "
    "rent another node or flatten the image into fewer layers"
)


def _flatten_reserved_bytes(
    storage_limit_gb: int | None, volume_limit_gb: int | None, disk_share: float | None
) -> int | None:
    """Disk the pod's limits granted but have not taken yet, or None (no flatten).

    A full-node pod: its storage allowance and sparse volume. A split pod: its storage allowance only, as its volume
    is preallocated. The storage allowance is the writable layer and, on a Sysbox pod, its inner-Docker volume. A sibling sized meanwhile marks the node sized (wait_for_node_flatten), so the flatten refuses; one
    sized later sizes on the disk left beside the copy; a sibling's container counts by its unwritten layer.
    None for a legacy rental (backend-sized, it marks nothing) and for a split pod with no layer quota (unbounded)."""
    if disk_share is None:
        return None
    if disk_share >= 1.0:
        # DAH-7683: a volume beside an uncapped container is preallocated: it has taken its disk already
        sparse_volume_gb = (volume_limit_gb or 0) if rental_volume_is_sparse(disk_share, storage_limit_gb) else 0
        return ((storage_limit_gb or 0) + sparse_volume_gb) * 1024**3
    if storage_limit_gb is None:
        return None
    return storage_limit_gb * 1024**3


# name, full ID, whether it runs, its restart policy, --storage-opt size (empty without one), bytes written and the
# volume at /var/lib/docker (a Sysbox pod's sparse inner-Docker volume; empty without one), for every container on the
# node. Every field is a Go field of the CLI's typed container (`.ID`, not the JSON key `.Id`): one unknown field makes
# the CLI re-run the whole template on the raw JSON, where `index` of a null StorageOpt fails and SizeRw prints as a
# float.
_WRITABLE_LAYERS_COMMAND = (
    "/usr/bin/docker ps -aq | xargs -r /usr/bin/docker inspect --size "
    "--format '{{.Name}} {{.ID}} {{.State.Running}} {{.HostConfig.RestartPolicy.Name}} "
    "{{index .HostConfig.StorageOpt \"size\"}} {{.SizeRw}} "
    "{{range .Mounts}}{{if eq .Destination \"" + _DEFAULT_DOCKER_ROOT_DIR + "\"}}{{.Name}}{{end}}{{end}}'"
)


def _writable_layers_command() -> str:
    """_WRITABLE_LAYERS_COMMAND, first turning off the restart policy of each filler a customer create killed
    (fillers_exiting_after_kill): the validator never starts a filler, so one the listing then shows stopped with no
    policy stays down through the flatten."""
    if not fillers_exiting_after_kill:
        return _WRITABLE_LAYERS_COMMAND
    ids = " ".join(shlex.quote(container_id) for container_id in sorted(fillers_exiting_after_kill))
    # one already removed fails its update alone; the listing below shows the state of the rest
    return f"/usr/bin/docker update --restart=no {ids} >/dev/null 2>&1; {_WRITABLE_LAYERS_COMMAND}"


def _neighbours_unwritten_bytes(inspect_stdout: str, container_name: str) -> int:
    """What the node's other containers may still write: each one's layer cap less what it wrote, plus, for a Sysbox
    pod, its whole sparse inner-Docker volume (sized as its layer cap, the other half of its storage allowance; counted
    in full, so a partly written one is over-kept). Their preallocated volumes already took their disk. The pod's own
    container and its parked ones (PARKED_SUFFIXES) are skipped: the pod's reserve holds that allowance. So is a
    filler a customer create killed whose every process was exiting (fillers_exiting_after_kill), once this listing
    shows it stopped with no restart policy (_writable_layers_command turned it off): it can write nothing more while
    dockerd finishes its removal. Running again, or with a policy left, it counts like any neighbour. Raises
    ValueError on a line it cannot read and on a rental container with no layer cap (its writes are unbounded)."""
    own = {container_name, *(container_name + suffix for suffix in PARKED_SUFFIXES)}
    total = 0
    for line in inspect_stdout.splitlines():
        if not line.strip():
            continue
        name, container_id, running, restart_policy, cap, written, *inner_docker = line.split(" ")
        name = name.lstrip("/")
        if name in own:
            continue  # the pod's own allowance (its container, or the one an edit or reboot parked) is in its reserve
        if container_id in fillers_exiting_after_kill and running == "false" and restart_policy in ("", "no"):
            continue
        if not cap:
            if name.startswith((POD_CONTAINER_PREFIX, FILLER_CONTAINER_PREFIX)):
                raise ValueError(f"no storage size on {name}")
            continue  # not a rental (the executor, a helper): no grant to keep free
        cap_bytes = _parse_volume_size_to_bytes(cap)
        if cap_bytes is None:
            raise ValueError(f"unreadable storage size {cap!r} on {name}")
        total += max(cap_bytes - int(written or 0), 0) + (cap_bytes if any(inner_docker) else 0)
    return total


async def _flatten_sizing_budget(
    ssh_client: asyncssh.SSHClientConnection, image: str, container_name: str, facts: ImageDiskFacts | None = None,
    *, is_custom_build: bool = False,
) -> int | None:
    """The disk a full-node create's sizing keeps free for a flatten it may need: the copy (`flatten_copy_bytes`)
    and, as the flatten's own check does, what the node's other containers may still write. None: no copy."""
    # Built images share a placeholder reference. Size this build without publishing facts for that reference.
    copy = await flatten_copy_bytes(ssh_client, image, None if is_custom_build else facts)
    if copy is None:
        return None
    try:
        layers = await ssh_client.run(_writable_layers_command(), check=True, timeout=120)
        return copy + _neighbours_unwritten_bytes(str(layers.stdout or ""), container_name)
    except Exception:  # the copy alone: the flatten's own disk check still guards
        return copy


def sysbox_many_layers_sentence(exc: Exception) -> str | None:
    """The renter sentence when `docker run` died on Sysbox's ID-mapping of a many-layer image, else None."""
    if any(_SYSBOX_RELATIVE_LAYER_RE.search(text) for text in _exception_texts(exc)):
        return SYSBOX_MANY_LAYERS_RENTER_SENTENCE
    return None


# flatten_wait: the backend tells the renter to wait only on the lock timeout; any other failure (the command
# crashing, the SSH link dropping) is the node failing the step, so the renter is told to pick another node
FLATTEN_LOCK_TIMEOUT_STEP_DETAIL = "an image copy on the node held its disk lock past the wait"
FLATTEN_WAIT_FAILED_STEP_DETAIL = "the node failed the disk lock wait"


def failure_step_detail(exc: BaseException, current_step: str | None) -> str | None:
    """Volume steps return the daemon reason via volume_step_detail; flatten_wait says whether its lock timed out.
    Other steps return DEAD_DOCKER_SSH_SESSION_HINT on a dead Docker SSH session, else None."""
    if current_step in VOLUME_STEP_NAMES:
        return volume_step_detail(exc)
    if current_step == "flatten_wait":
        if isinstance(exc, FlattenLockTimedOut):
            return FLATTEN_LOCK_TIMEOUT_STEP_DETAIL
        return FLATTEN_WAIT_FAILED_STEP_DETAIL
    if isinstance(exc, CustomBuildFailed):
        return None
    if isinstance(exc, _RentalEgressRulesMissing):
        return RULES_MISSING_STEP_DETAIL
    if _is_dead_docker_ssh_session(exc):
        return DEAD_DOCKER_SSH_SESSION_HINT
    return None


class CustomBuildFailed(Exception):
    """A custom-Dockerfile build did not produce an image. `failure_step` is the CCF step
    (docker_build, build_timeout, build_dind_start, ...); `log_tail` is what the build printed last,
    or a one-line reason for the setup steps, so the failure says WHY and not only WHERE.

    `str()` carries the step only. The tail is renter-controlled output and the backend classifies
    the CCF `detail` for GPU quarantine (`classify_gpu_runtime_error(msg.detail or msg.msg)`), so it
    travels in `build_log_tail` alone; the validator's own log line carries its size, not its text
    (a build line can hold a credential the renter wrote)."""

    def __init__(self, failure_step: str, log_tail: str | None):
        self.failure_step = failure_step
        self.log_tail = log_tail
        super().__init__(f"Custom dockerfile build failed (failure_step={failure_step})")


def _last_attempt_exception(exc: Exception) -> BaseException:
    """The exception itself, or the last attempt's when tenacity wrapped it in a RetryError."""
    if isinstance(exc, RetryError):
        last_exception = exc.last_attempt.exception()
        if last_exception is not None:
            return last_exception
    return exc


class _CreateCancelledByDelete(ContainerCreateRefused):
    """Raised at a create checkpoint when this pod's delete has already reported it gone; also by the run spec's
    `before_start_call`, so the container is never started."""


class _SameNameContainerKept(Exception):
    """A re-sent create met the pod's own container already running (or unreadable): it is the renter's, never removed."""


class _FillerRefusedForCustomerCreate(ContainerCreateRefused):
    """Raised at a filler's `docker run` while a customer create runs on the same executor."""


class _FillerRemovalStuck(Exception):
    """DAH-5012: a customer create's `docker rm -fv` of the node's fillers timed out and a filler process is
    still alive, not exiting, after the validator's direct SIGKILL (or the host could not show it)."""


class _FillerBesideCustomerContainer(Exception):
    """Raised by a customer create's running check: a `filler_*` on the host survived its removal, or the host
    could not be listed to confirm there is none."""


class _FillerRestoreStateUnavailable(Exception):
    """A customer final check could not confirm platform GPU power restore state."""


class _FillerPowerRestoreFailed(Exception):
    """A customer final check could not restore or read the removed filler's GPU power on the host (nvidia-smi):
    the host's failure, reported at `gpu_power_restore` so a known filler run does not excuse it."""


class _FillerRefusedBesideUnlistedPod(_FillerRefusedForCustomerCreate):
    """Raised by a filler create that finds a `pod_*` its active_container_names do not name; the
    backend gets #1518's refusal, the log names the pods."""


class ImageExitedDuringKeyInjection(Exception):
    """The SSH-key exec failed because the image's default command had already exited (DAH-2624)."""

    def __init__(
        self, message: str, *, state: ContainerStateSnapshot | None = None, log_tail: str = ""
    ) -> None:
        super().__init__(message)
        self.state = state
        self.log_tail = log_tail


KILLED_DURING_BOOTSTRAP_STEP = "killed_during_bootstrap"
# failure_step of an OOM kill during bootstrap: the renter's container ran out of memory, not the host's
# failure, so it stays out of killed_during_bootstrap (lium-platform counts that step's OOM against the host)
OOM_DURING_BOOTSTRAP_STEP = "oom_during_bootstrap"
# failure_step of a create whose container another create on this node swept: not the host's failure
CANCELLED_BY_CREATE_STEP = "cancelled_by_create"
KILLED_DURING_BOOTSTRAP_EVENT = "KILLED_DURING_BOOTSTRAP"


def container_gone_cause(state: ContainerStateSnapshot | None) -> str:
    """`oom`, `killed` (an exit code in HOST_KILL_EXIT_CODES while `removing` or `dead`), `removed`
    (already gone, or `removing`/`dead` without a host-signal exit code: `dead` is a removal the
    daemon could not finish, never the image's own exit) — the three kills — `signaled`, or
    `exited`, the image's own command ending.

    `signaled` is a plain `exited` State with a signal exit code (`docker stop` 143, `docker kill`
    137): the exit code alone cannot tell a stop on the node from an image whose CMD exits 137 or
    143 itself, so it keeps its own cause and neutral wording, apart from the node-kill counts.

    `restarting` is `exited` whatever the exit code: Docker's restart policy reruns only a command
    that ended on its own (`docker kill` and `docker stop` turn the restart off)."""
    if state is None or (state.status in ("removing", "dead") and not state.killed_by_host):
        return "removed"
    if state.oom_killed:
        return "oom"
    if state.restarting or state.status == "restarting":
        return "exited"
    if state.exit_code in HOST_KILL_EXIT_CODES:
        return "signaled" if state.status == "exited" else "killed"
    return "exited"


def _killed_after_exec(state: ContainerStateSnapshot) -> bool:
    return not state.running and container_gone_cause(state) != "exited"


async def _raise_if_killed_after_exec(
    docker_client: RentalDockerSdkClient, *, container_name: str, exit_status: int | None = None,
    failure: str | None = None,
) -> None:
    """A kill mid-exec ends the exec with a status (137) rather than a refused exec: read the State
    now and raise the ContainerGoneBeforeExec the create path records as killed_during_bootstrap.
    A 404 there means the node already removed it: the same error, with no State to carry.
    ``failure`` names an exec that failed some other way (a shell `docker exec` over SSH)."""
    failure = failure or f"exec exit_status={exit_status}"
    try:
        state = await docker_client.inspect_container_state(container_name=container_name)
    except Exception as inspect_exc:  # noqa: BLE001 — otherwise the exec result is the one to report
        if is_docker_not_found_error(inspect_exc):
            raise ContainerGoneBeforeExec(
                f"{failure} and the container is gone",
                container_name=container_name,
                state=None,
            ) from inspect_exc
        return
    if _killed_after_exec(state):
        raise ContainerGoneBeforeExec(
            f"{failure} and the container has stopped ({state.describe()})",
            container_name=container_name,
            state=state,
        )


FINAL_STATE_INSPECT_ATTEMPTS = 3
FINAL_STATE_INSPECT_RETRY_DELAY_S = 1.0
# DAH-5618: how long a new or rebooted pod gets to answer on its mapped SSH port before the create fails
POD_SSH_ANSWER_DEADLINE_S = 60.0
POD_SSH_ANSWER_ATTEMPT_TIMEOUT_S = 5.0
POD_SSH_ANSWER_RETRY_DELAY_S = 3.0


async def _raise_unless_pod_ssh_answers(host: str, port: int, *, log_extra: dict | None = None) -> None:
    """DAH-5618: the renter's SSH reaches the pod at host:port, so the create succeeds only once that port sends an
    SSH identification line (the per-cycle pod SSH probe's check). A host that drops SSH sessions or does not
    forward the port fails the create, and a reboot then ends REBOOT_FAILED instead of RUNNING. Retried for a
    while, since an image that starts its own sshd may not be listening yet."""
    loop = asyncio.get_running_loop()
    started = loop.time()
    deadline = started + POD_SSH_ANSWER_DEADLINE_S
    attempts = 0
    while True:
        attempts += 1
        outcome = await tcp_connect_fault(host, port, POD_SSH_ANSWER_ATTEMPT_TIMEOUT_S)
        answered = outcome.result == PodSshResult.BANNER
        if answered or loop.time() + POD_SSH_ANSWER_RETRY_DELAY_S >= deadline:
            # the time to the first SSH line on real creates, to size the budget from
            logger.info(
                _m(
                    "pod SSH answer before ContainerCreated",
                    extra=get_extra_info({
                        **(log_extra or {}),
                        "answered": answered,
                        "result": outcome.result.value,
                        "attempts": attempts,
                        "elapsed_s": round(loop.time() - started, 2),
                    }),
                )
            )
        if answered:
            return
        if loop.time() + POD_SSH_ANSWER_RETRY_DELAY_S >= deadline:
            raise RuntimeError(
                f"the pod's SSH port {port} did not answer on {host} ({outcome.result.value}); "
                "the host may be dropping SSH connections or not forwarding the port"
            )
        await asyncio.sleep(POD_SSH_ANSWER_RETRY_DELAY_S)


async def _raise_unless_running_before_created(
    docker_client: RentalDockerSdkClient, *, container_name: str, container_id: str | None = None
) -> None:
    """The last State read before the pod is cached as rented. Unlike _raise_if_killed_after_exec,
    no exec result stands behind it: an inspect that keeps failing fails the create (the backend can
    rent elsewhere), and a container that has stopped for any reason — the image's own exit, code 0
    included — raises ContainerGoneBeforeExec, whose cause decides between a kill and the step's own
    failure."""
    failure = "the bootstrap's last exec ended"
    # by this create's own ID: a concurrent retry can sweep it and start another under the same name
    target = container_id or container_name
    for attempt in range(1, FINAL_STATE_INSPECT_ATTEMPTS + 1):
        try:
            state = await docker_client.inspect_container_state(container_name=target)
            break
        except Exception as inspect_exc:  # noqa: BLE001 — retried, then the create fails
            if is_docker_not_found_error(inspect_exc):
                raise ContainerGoneBeforeExec(
                    f"{failure} and the container is gone",
                    container_name=container_name,
                    state=None,
                ) from inspect_exc
            if attempt == FINAL_STATE_INSPECT_ATTEMPTS:
                if is_transport_not_reopened(inspect_exc):
                    raise  # the node stopped answering: that is the diagnosis, not an unread State
                raise RuntimeError(
                    f"could not read the container State before caching the pod "
                    f"({FINAL_STATE_INSPECT_ATTEMPTS} attempts): {inspect_exc}"
                ) from inspect_exc
            await asyncio.sleep(FINAL_STATE_INSPECT_RETRY_DELAY_S)
    # mid-restart (unless-stopped after an OOM kill, say) Docker reports Running=True with Restarting=True
    # and can keep OOMKilled until the next start; a paused container is Running=True too
    if not state.running or state.restarting or state.status != "running":
        raise ContainerGoneBeforeExec(
            f"{failure} and the container has stopped ({state.describe()})",
            container_name=container_name,
            state=state,
        )


# Every marker is several words, which no hostname, port or URL can be, so the registry's name in the error
# (SDK label, DNS lookup, x509 certificate names) never matches; the text is matched as it is. The bare word
# "unauthorized" is no marker: a single-label host of that name reads "lookup unauthorized: no such host".
# The daemon's own errors reaching the registry (Go net/http), never a validator->daemon read timeout
_LOGIN_REGISTRY_TIMEOUT_MARKERS = (
    "context deadline exceeded",
    "i/o timeout",
    "tls handshake timeout",
    "timeout awaiting response headers",
)
# Only an explicit refusal by the registry is a credential problem; a 5xx or anything else is not
_LOGIN_REFUSED_MARKERS = (
    "401 client error",
    "incorrect username or password",
    "authentication required",
)


class DockerLoginFailed(RentalDockerOperationError):
    """The login failed and the anonymous pull after it failed too. ``renter_sentence`` is the wire `msg`:
    the backend's renter-facing error, so it names the reason only and no registry or host text."""

    def __init__(self, text: str, login_error: str):
        lowered = login_error.lower()
        if any(marker in lowered for marker in _LOGIN_REFUSED_MARKERS):
            self.renter_sentence = (
                "Docker login refused by the image registry: check the template's registry credentials"
            )
        elif any(marker in lowered for marker in _LOGIN_REGISTRY_TIMEOUT_MARKERS):
            self.renter_sentence = "Docker login timed out while contacting the image registry"
        else:
            self.renter_sentence = "Docker login to the image registry failed"
        super().__init__(text)


PULL_STALLED_SENTENCE = (
    f"The image download on this node stopped making progress (under {PULL_STALL_MIN_BYTES // (1024 * 1024)} MB in "
    f"{PULL_STALL_WINDOW_SECONDS // 60} minutes), so the pod was not created; another node may pull this image faster"
)
IMAGE_ACCESS_UNCONFIRMED_SENTENCE = (
    "The image registry did not confirm access to this image; check the template's registry credentials and retry"
)
IMAGE_REGISTRY_NO_ANSWER_SENTENCE = (
    "The image registry did not answer for this image (busy or unreachable); retry in a few minutes"
)
# failure_step of a create the image registry did not answer for: the registry's outcome, not the node's
REGISTRY_ACCESS_UNCONFIRMED_STEP = "registry_access_unconfirmed"


def registry_failure_class(exc: BaseException) -> str:
    """The registry's answer to a digest ask, as one word with no URL or credential text: what `detail` carries."""
    seen: BaseException | None = exc
    while seen is not None:
        if isinstance(seen, (TimeoutError, asyncio.TimeoutError)):
            return "timeout"
        status = getattr(seen, "status_code", None)
        if isinstance(status, int):
            if status == 429:
                return "rate_limited"
            if status in (401, 403):
                return "refused"
            if status == 404:
                return "not_found"
            return f"http_{status}"
        seen = seen.__cause__ or seen.__context__
    return "unreachable"


class RequestedCapabilityUnavailable(RuntimeError):
    """A fresh create refused itself because this node cannot give what the rental asked for (a Volume that
    did not mount, sysbox that cannot own the Volume, an image the registry did not confirm this rent can read).
    ``renter_sentence`` is the wire `msg`, like ContainerKilledDuringBootstrap's: it names the cause and carries
    no host detail. ``diagnosis`` (one sanitized word) rides in the exception text, which becomes `detail`, and in
    the failure detail's own `registry_diagnosis` key, which the backend reads."""

    def __init__(self, renter_sentence: str, diagnosis: str | None = None):
        self.renter_sentence = renter_sentence
        self.diagnosis = diagnosis
        super().__init__(f"{renter_sentence} (registry: {diagnosis})" if diagnosis else renter_sentence)


class ContainerKilledDuringBootstrap(Exception):
    """The container `docker run` started was killed before the bootstrap finished, and no delete of
    ours was in flight (that case is _CreateCancelledByDelete). ``cause`` is `oom`, `killed`,
    `removed` or `signaled` (see container_gone_cause); an image's own exit is never this.
    """

    def __init__(
        self,
        *,
        container_name: str,
        bootstrap_step: str,
        state: ContainerStateSnapshot | None,
        detail: str,
    ):
        self.container_name = container_name
        self.bootstrap_step = bootstrap_step
        self.status = state.status if state else None
        self.exit_code = state.exit_code if state else None
        self.oom_killed = bool(state.oom_killed) if state else False
        self.signal = state.kill_signal if state else None
        self.cause = container_gone_cause(state)
        # the wire `msg`: the backend builds the renter-facing error from it, so it carries no diagnosis
        self.renter_sentence = self._sentence()
        self.failure_step = OOM_DURING_BOOTSTRAP_STEP if self.cause == "oom" else KILLED_DURING_BOOTSTRAP_STEP
        super().__init__(
            f"{self.failure_step}: {self.renter_sentence} during {bootstrap_step} "
            f"(cause={self.cause} oom_killed={str(self.oom_killed).lower()} exit_code={self.exit_code!r} "
            f"signal={self.signal!r} status={self.status!r}). {detail}"
        )

    def _sentence(self) -> str:
        # Renter-facing text once the backend shows failure_step first; until then the renter's text
        # is unchanged (the backend picks its message from `detail`).
        if self.cause == "oom":
            return "the container was killed for lack of memory before it was ready"
        if self.cause == "killed":
            if self.signal == "SIGKILL":
                return "the container was stopped by the node before it was ready: it was killed (SIGKILL)"
            return f"the container was stopped by the node before it was ready: it was stopped ({self.signal})"
        if self.cause == "signaled":
            return (
                f"the container stopped before it was ready: its command ended on {self.signal} "
                f"(exit {self.exit_code}), from a stop on the node or from the image itself"
            )
        return "the container was stopped by the node before it was ready: it was removed"


def _refused_exec_kill_detail(cause: Exception, state_after: str) -> str | None:
    """A kill's detail for an exec Docker refused with 409 "is not running", without that text: the backend reads
    it as the image exiting. None for any other exec error, whose own text is the detail."""
    if not is_docker_container_not_running_error(cause):
        return None
    return f"Docker refused the exec; {state_after}"


class AuthorizedKeysWriteFailed(RuntimeError):
    """The volume setup exec mounted the encrypted volume but could not write the renter's keys."""


class VolumeSetupExecFailed(RuntimeError):
    """`docker exec` itself failed for the volume setup (no status of the script's own): the image may have exited."""


# DAH-5037: a default job's own last output rides as `container_logs_tail` in the failure detail, so a
# provider whose image exits at start sees why; the backend's GPU-fault check skips that field. Filler
# (default-job) containers only: a renter's container output is never read.
CONTAINER_LOG_TAIL_LINES = 20
CONTAINER_LOG_TAIL_MAX_CHARS = 1500
# shorter env values ('1', 'yes') are not secrets, and masking them would garble every number in the log
LOG_TAIL_REDACT_MIN_CHARS = 4


async def _container_log_tail_or_empty(
    docker_client: RentalDockerSdkClient,
    *,
    container_name: str,
    environment: dict[str, str] | None,
    log_extra: dict,
) -> str:
    try:
        tail = await docker_client.container_log_tail(
            container_name=container_name, lines=CONTAINER_LOG_TAIL_LINES
        )
    except Exception as exc:
        logger.warning(
            _m(
                "Could not read the log of a container that exited at start",
                extra=get_extra_info({**log_extra, "container_name": container_name, "error": str(exc)}),
            )
        )
        return ""
    # a printed env value (e.g. an API key) must not reach the provider; redact before the cut so no half survives.
    # Each line of a multi-line value too: docker's line tail can keep only the value's last lines.
    secret_values: set[str] = {
        part
        for value in (environment or {}).values()
        for part in (value, *value.splitlines())
        if len(part) >= LOG_TAIL_REDACT_MIN_CHARS
    }
    for secret_value in sorted(secret_values, key=len, reverse=True):
        tail = tail.replace(secret_value, "***")
    # strip only now: a trimmed first line would no longer match its secret
    return tail.strip()[-CONTAINER_LOG_TAIL_MAX_CHARS:]


async def _attach_filler_log_tail(
    explained_failure: Exception,
    docker_client: RentalDockerSdkClient,
    *,
    container_name: str,
    workload_kind: WorkloadKind,
    environment: dict[str, str] | None,
    log_extra: dict,
) -> None:
    if isinstance(explained_failure, ImageExitedDuringKeyInjection) and workload_kind == WorkloadKind.FILLER:
        explained_failure.log_tail = await _container_log_tail_or_empty(
            docker_client, container_name=container_name, environment=environment, log_extra=log_extra
        )


# a restarting image's output can land seconds after the first read: re-read a bounded few seconds before cleanup
FILLER_LOG_TAIL_REREAD_DELAYS_S = (1, 2, 2)


async def _reread_empty_filler_log_tail(
    explained_failure: Exception,
    docker_client: RentalDockerSdkClient,
    *,
    container_name: str,
    workload_kind: WorkloadKind,
    environment: dict[str, str] | None,
    log_extra: dict,
) -> None:
    if not (
        isinstance(explained_failure, ImageExitedDuringKeyInjection)
        and not explained_failure.log_tail
        and workload_kind == WorkloadKind.FILLER
    ):
        return
    for delay_s in FILLER_LOG_TAIL_REREAD_DELAYS_S:
        await asyncio.sleep(delay_s)
        explained_failure.log_tail = await _container_log_tail_or_empty(
            docker_client, container_name=container_name, environment=environment, log_extra=log_extra
        )
        if explained_failure.log_tail:
            return


async def _explain_add_public_keys_failure(
    docker_client: RentalDockerSdkClient,
    *,
    container_name: str,
    image: str,
    cause: Exception,
    log_extra: dict,
) -> Exception:
    """The exception to raise for a failed `add_public_keys` step: the DAH-2624 explanation when the
    container has exited or restarted since `docker run`, otherwise `cause` unchanged.

    DAH-3678: the backend picks the renter-facing "image has no long-running process" text from
    markers in this failure text (`is not running`, `is restarting`, `status='exited'` …). Only the
    failures whose exec happened to hit Docker's 409 or the readiness poll carried one; an exec that
    the exit itself killed (non-zero exit_status, empty stderr) read as the generic step failure —
    6 of 8 on 19 Sep for one renter's `nvidia/cuda` templates. Every failure of the step now looks
    at the container, which cleanup has not removed yet — through the State a ContainerGoneBeforeExec
    already carries when it has one (a second inspect can 404 on a container being removed and would
    turn an own-exit at the key step into a kill). A gone container whose cause is a kill is returned
    unchanged, and a failed exec whose container now reads as killed becomes one, so the create path
    records both as killed_during_bootstrap.
    """
    if isinstance(cause, ContainerGoneBeforeExec):
        if container_gone_cause(cause.state) != "exited":
            return cause
        state = cause.state
    else:
        try:
            state = await docker_client.inspect_container_state(container_name=container_name)
        except Exception as inspect_exc:
            if is_docker_not_found_error(inspect_exc):
                return ContainerGoneBeforeExec(
                    str(cause),
                    container_name=container_name,
                    state=None,
                    kill_detail=_refused_exec_kill_detail(cause, "the container is gone"),
                )
            logger.warning(
                _m(
                    "Could not inspect the container after a failed SSH-key injection",
                    extra=get_extra_info({
                        **log_extra,
                        "container_name": container_name,
                        "error": str(inspect_exc),
                    }),
                )
            )
            return cause
        if _killed_after_exec(state):
            return ContainerGoneBeforeExec(
                str(cause),
                container_name=container_name,
                state=state,
                kill_detail=_refused_exec_kill_detail(
                    cause, f"container state after the refused exec: {state.describe()}"
                ),
            )
    if not state.exited_since_start or (state.killed_by_host and container_gone_cause(state) != "exited"):
        # the create path reads it to keep an OOM out of ContainerVanished
        cause.observed_state = state
        return cause
    if state.running:
        # Docker's restart policy already brought it back; the exec landed in the gap.
        situation = f"Docker is restarting it ({state.describe()})"
    else:
        situation = f"the container is not running ({state.describe()})"
    return ImageExitedDuringKeyInjection(
        f"Failed to add SSH public keys: image {image!r} has no long-running command — its default "
        f"command exited right after start (exit_code={state.exit_code!r}) and {situation} while the "
        "SSH keys were being installed; a pod needs a long-running process, for example a start "
        f"command such as `sleep infinity`. Exec error: {cause}",
        state=state,
    )


# after `docker kill`, park() re-reads the container state every _PARK_KILL_SETTLE_SECONDS for up to
# _PARK_KILL_WAIT_SECONDS: a stuck DinD pod can take most of a minute to exit (prod 22 Oct: two reboots a
# minute apart failed, the third worked)
_PARK_KILL_SETTLE_SECONDS = 2
_PARK_KILL_WAIT_SECONDS = 30
# each SSH command of the edit swap (stop -t 10 included); exit 124 when the host ends it
_PARK_COMMAND_TIMEOUT_SECONDS = 60
_EDIT_PARKED_RECORD_TIMEOUT_SECONDS = 2
# the undo's bring-up (start, gocryptfs remount, sshd bootstrap) is several SDK and SSH steps, not one command
_RESTORE_BRING_UP_TIMEOUT_SECONDS = 300
# copying the renter files of a parked layer onto the pod's kept copy: a renter may have written gigabytes unmounted
_KEPT_COPY_TIMEOUT_SECONDS = 900
# the kept copy's exit when the parked layer has no readable upper dir; set before its pipeline runs
_PARKED_LAYER_UNREADABLE_EXIT = 86


def _seconds_left(deadline: float) -> int:
    # a host-side `timeout 0` means no limit, so never below one second
    return max(1, math.floor(deadline - time.monotonic()))


# an undo or a delete left by an earlier recreate; past it the step goes on on the node and the caller tries again later
LAYER_FINISH_TIMEOUT_SECONDS = 300
LAYER_DELETE_TIMEOUT_SECONDS = 60


class KeptContainersNotRemoved(RuntimeError):
    """The pod's kept containers were found but `docker rm -fv` failed: they stay until a delete removes them."""


def _kept_container_prefix(container_name: str) -> str:
    # kept_unmounted_<pod id>_<time>: the trailing "_" keeps one pod's prefix from matching another's
    return f"{KEPT_UNMOUNTED_PREFIX}{container_name.removeprefix(POD_CONTAINER_PREFIX)}_"


_NOT_THE_NODE_LEFT_EXIT = 97


def _node_left_delete_command(payload: ContainerDeleteOnNodeLeftRequest) -> str:
    """Exits 97 when the pod's container there is not labelled with this pod and `create_command_id` (a later
    placement of the pod on this node has another create id); 0 once the left placement's container is gone, removed
    by the inspected ID. Kept or parked edit containers are never touched, and no volume is removed: no `-v`, so an
    image-declared anonymous volume stays like the pod's named one, as before this delete."""
    if not payload.create_command_id:
        raise ValueError("the delete names no placement")
    if payload.container_name != DockerService.get_container_name(payload):
        raise ValueError("the delete names another pod's container")
    name = shlex.quote(payload.container_name)
    # the pod's files may be at either of its containers while a kept-layer recreate is unfinished
    lines = [f'[ -z "$({journal_check_command(payload.pod_id)})" ] || exit 1']
    found = f'{{{{.Id}}}} {{{{index .Config.Labels "{LIUM_POD_ID_LABEL}"}}}} {{{{index .Config.Labels "{LIUM_CREATE_COMMAND_LABEL}"}}}}'
    lines += [
        # a failed inspect is absence only when a listing that succeeded shows no container under the name
        f"found=$(/usr/bin/docker inspect --type container -f {shlex.quote(found)} {name} 2>/dev/null) "
        f'|| {{ named=$(/usr/bin/docker ps -aq --no-trunc --filter name=^{name}$) && [ -z "$named" ] && exit 0; exit 1; }}',
        f'[ "${{found#* }}" = {shlex.quote(f"{payload.pod_id} {payload.create_command_id}")} ] '
        f"|| exit {_NOT_THE_NODE_LEFT_EXIT}",
        'id="${found%% *}"',
        '/usr/bin/docker rm -f "$id" >/dev/null 2>&1',
        # done only when a listing that succeeded no longer shows it
        'left=$(/usr/bin/docker ps -aq --no-trunc) || exit 1',
        'case "$left" in *"$id"*) exit 1;; esac',
    ]
    return "\n".join(lines)


async def _remove_kept_containers(ssh_client: asyncssh.SSHClientConnection, container_name: str) -> list[str]:
    """Remove the pod's kept containers by ID; they still reference the pod's volume, so its removal needs them gone."""
    prefix = _kept_container_prefix(container_name)
    listed = await _run_with_host_timeout(
        ssh_client,
        f'/usr/bin/docker ps -a --no-trunc --format "{{{{.Names}}}} {{{{.ID}}}}" --filter name=^{shlex.quote(prefix)}',
        _PARK_COMMAND_TIMEOUT_SECONDS,
    )
    if listed.exit_status != 0:
        raise Exception(f"docker ps exited {listed.exit_status}: {(listed.stderr or '').strip()}")
    ids = [
        fields[1]
        for fields in (line.split() for line in (listed.stdout or "").splitlines())
        if len(fields) == 2 and fields[0].startswith(prefix)
    ]
    if ids:
        rm = f"/usr/bin/docker rm -fv {' '.join(map(shlex.quote, ids))}"
        # once kept containers are found, only an rm that answered 0 removed them: a step that timed out or failed
        # leaves them in place, and nothing but a re-asked delete ever removes them
        try:
            removed = await _run_with_host_timeout(ssh_client, rm, _PARK_COMMAND_TIMEOUT_SECONDS)
            if removed.exit_status != 0:
                # a parked container whose exit event dockerd lost (an edit's direct kill cut off by this delete)
                # fails `rm -f` forever: kill its init and shim directly and try once more, as container_cleanup
                # does (DAH-2991)
                for container_id in ids:
                    killed = await _run_with_host_timeout(
                        ssh_client, DockerCommand.kill_container_processes(container_id), _PARK_COMMAND_TIMEOUT_SECONDS
                    )
                    if DockerCommand.processes_left(killed.stdout):
                        # its processes still run: removing the container would hide them from every later delete
                        raise KeptContainersNotRemoved(f"processes outlived the direct kill: {killed.stdout.strip()}")
                removed = await _run_with_host_timeout(ssh_client, rm, _PARK_COMMAND_TIMEOUT_SECONDS)
        except KeptContainersNotRemoved:
            raise
        except Exception as exc:
            raise KeptContainersNotRemoved(f"docker rm did not answer: {exc!r}") from exc
        if removed.exit_status != 0:
            raise KeptContainersNotRemoved(f"docker rm exited {removed.exit_status}: {(removed.stderr or '').strip()}")
    return ids
_DROP_MARK = "drop"
# The image's entrypoint writes under the plaintext path before each gocryptfs mount. Only a start the validator
# itself made (the create, or a start of a stopped container) and then mounted counts as startup, from that start to
# the end of its mount, as recorded under _VALIDATOR_STARTS_DIR (one "start end" line per start in nanoseconds, keyed
# by container id). Any other file, a Docker restart's included, keeps the copy.
# on the host disk: the executor container (and its /var/tmp) is recreated on every executor release
_VALIDATOR_STARTS_DIR = "/proc/1/root/var/lib/lium_validator_starts"


def _layer_data_check(
    container_name: str, plaintext_path: str, upper_dir: str | None = None, startup_shortcut: bool = True
) -> str:
    """Prints _DROP_MARK only when the container is safe to remove: no encrypted volume, or no file its layer
    added or changed under the plaintext path (``docker diff``). Any other output, an error included, keeps it.

    The layer is read, not the mounts: files written while unmounted stay in the layer after a remount.
    When the host can read the overlay upper dir, only files changed outside every recorded validator start count
    (ctime, which a renter cannot set back); otherwise ``docker diff`` decides. The upper dir is the
    overlay2 one, else (containerd store) the running container's root mount's, else ``upper_dir``, read through
    /proc/1/root: the SSH session is the executor's container, which runs with the host's PIDs. A line
    ``upper <dir>`` names the one it used, so a read of the stopped container can be handed it.
    Without ``startup_shortcut`` only ``docker diff`` decides: a copy already kept (possibly by docker diff alone,
    when no upper dir was readable) is never released by a startup window."""
    name = shlex.quote(container_name)
    under = shlex.quote(f"{plaintext_path.rstrip('/')}/")
    awk = (
        '$0 == "diff-failed" {f=1} ($1 == "A" || $1 == "C") && index(substr($0, 3), p) == 1 {k=1} '
        f'END {{if (!f && !k) print "{_DROP_MARK}"}}'
    )
    # A readable upper dir decides either way: docker diff walks the whole layer (minutes on a DinD pod) and holds the
    # container meanwhile, so the next docker inspect of the park timed out too and every reboot of the pod failed
    shortcut = (
        f"{_layer_upper_scope(name, plaintext_path, upper_dir)} && {{ [ -d \"$x\" ] || {{ echo {_DROP_MARK}; exit 0; }}; "
        "f=$(find \"$x\" -mindepth 1 \\( -type f -o -type l \\) $w -print -quit 2>/dev/null) "
        "&& { [ -n \"$f\" ] || echo " + _DROP_MARK + "; exit 0; }; }; "
    )
    return (
        f"m=$(/usr/bin/docker inspect -f '{{{{range .Mounts}}}}{{{{println .Destination}}}}{{{{end}}}}' {name}) || exit 1; "
        f"printf '%s\\n' \"$m\" | grep -qxF {_LIUM_CIPHER_MOUNT} || {{ echo {_DROP_MARK}; exit 0; }}; "
        f"{shortcut if startup_shortcut else ''}"
        f"{{ /usr/bin/docker diff {name} || echo diff-failed; }} | awk -v p={under} {shlex.quote(awk)}"
    )


def _layer_upper_scope(name: str, plaintext_path: str, upper_dir: str | None) -> str:
    """Shell that sets ``x`` to the container layer's own copy of the plaintext path (its overlay upper dir, see
    ``_layer_data_check``) and ``w`` to the find tests that leave out every recorded validator start window; it
    fails when no upper dir is readable. ``name`` is shell-quoted."""
    upper_under = shlex.quote(plaintext_path.rstrip("/"))
    root_mount_upper = (
        "awk '$5 == \"/\" {for (i = 7; i < NF; i++) if ($i == \"-\") {n = split($(i + 3), o, \",\"); "
        "for (j = 1; j <= n; j++) if (o[j] ~ /^upperdir=/) print substr(o[j], 10); exit}}' \"/proc/$p/mountinfo\""
    )
    # a sysbox (DinD) pod on the containerd store shows its root as a bind mount with no upperdir: the host's mount
    # table holds the overlay the store mounted for its rootfs, at a mount point named after the container's full id
    host_mount_upper = (
        "[ -n \"$k\" ] && "
        "awk -v k=\"/$k\" 'substr($5, length($5) - length(k) + 1) == k {for (i = 7; i < NF; i++) if ($i == \"-\") "
        "{n = split($(i + 3), o, \",\"); for (j = 1; j <= n; j++) if (o[j] ~ /^upperdir=/) {print substr(o[j], 10); "
        "exit}}}' /proc/1/mountinfo"
    )
    given = f"u={shlex.quote(upper_dir)}; d=$(v \"$u\")" if upper_dir else "false"
    return (
        'v() { [ -n "$1" ] || return 1; [ -d "/proc/1/root$1" ] && { echo "/proc/1/root$1"; return 0; }; '
        '[ -d "$1" ] && echo "$1"; }; '
        f"c=$(/usr/bin/docker inspect -f '{{{{.State.Pid}}}} {{{{.Id}}}}' {name} 2>/dev/null) "
        f"&& p=\"${{c%% *}}\" && k=\"${{c#* }}\" "
        # Docker 29's default API omits GraphDriver and a template naming it fails: read it on its own, may be empty
        f"&& {{ u=$(/usr/bin/docker inspect -f '{{{{with .GraphDriver}}}}{{{{.Data.UpperDir}}}}{{{{end}}}}' {name} "
        "2>/dev/null) || u=; } "
        f"&& {{ d=$(v \"$u\") || {{ u=$({root_mount_upper} 2>/dev/null) && d=$(v \"$u\"); }} "
        f"|| {{ u=$({host_mount_upper} 2>/dev/null) && d=$(v \"$u\"); }} || {{ {given}; }}; }} "
        f"&& echo \"upper $u\" && x=\"$d\"{upper_under} "
        # one window per recorded start, cut short by a later start of Docker's own: its files are the renter's
        f"&& {{ i=$(/usr/bin/docker inspect -f '{{{{.Id}}}} {{{{.State.StartedAt}}}}' {name} 2>/dev/null); "
        "g=$(date -d \"${i#* }\" +%s%N 2>/dev/null) || g=0; w=; "
        "n() { printf '@%d.%09d' $(($1 / 1000000000)) $(($1 % 1000000000)); }; "
        "while read -r s e; do [ -n \"$e\" ] || continue; case \"$s$e\" in *[!0-9]*) continue;; esac; "
        "[ \"$g\" -gt \"$s\" ] && [ \"$g\" -lt \"$e\" ] && e=$g; "
        "w=\"$w ! ( -newerct $(n $s) ! -newerct $(n $e) )\"; "
        f"done 2>/dev/null < {_VALIDATOR_STARTS_DIR}/\"${{i%% *}}\"; true; }}"
    )


async def _container_id_to_start(
    docker_client: RentalDockerSdkClient, container_name: str, expected_id: str | None = None
) -> str:
    """The id a start of ``container_name`` runs and a failed start's cleanup stops. Raises when the container is gone:
    starting by name could then run another container that took the name, which the cleanup could not follow.
    ``expected_id``: the caller checked that container; any other one under the name is refused too."""
    identity = await docker_client.container_identity(container_name=container_name)
    if not identity:
        raise RentalDockerOperationError(f"container {container_name} no longer exists")
    container_id = identity.partition("@")[0]
    if expected_id and container_id != expected_id:
        raise RentalDockerOperationError(f"container {container_name} is not the one this start is for")
    return container_id


async def _record_validator_start(ssh_client: asyncssh.SSHClientConnection, container_name: str) -> None:
    """Record [the container's current start, now] as the validator's start window, just after its mount: the layer
    read counts files changed in it as the entrypoint's. Call only for a start the validator verifiably made itself.
    RestartCount above 0 means Docker restarted it since that start: nothing is recorded. Nanoseconds: a whole-second
    end padded up a second would cover a restart of Docker's own later in that second."""
    name = shlex.quote(container_name)
    with contextlib.suppress(asyncssh.Error, OSError, TimeoutError):  # without it the read keeps, never drops
        await ssh_client.run(
            "i=$(/usr/bin/docker inspect -f "
            f"'{{{{.Id}}}} {{{{.RestartCount}}}} {{{{.State.StartedAt}}}}' {name}) "
            f"&& r=\"${{i#* }}\" && [ \"${{r%% *}}\" = 0 ] && s=$(date -d \"${{r#* }}\" +%s%N) && mkdir -p "
            f"{_VALIDATOR_STARTS_DIR} && echo \"$s $(date +%s%N)\" >> {_VALIDATOR_STARTS_DIR}/\"${{i%% *}}\"",
            check=False,
            timeout=30,
        )


# written by run_jupyter.sh when the validator installs Jupyter; absent on a pod without platform Jupyter
_JUPYTER_RESTART_CMD = "[ -f /tmp/lium-jupyter-restart.sh ] || exit 0; exec sh /tmp/lium-jupyter-restart.sh"


class _UnkillableParkedContainer(Exception):
    """Park could not end the container even by killing its processes directly: a wedged host process (F-1633)."""


class _ParkedLayerUnreadable(Exception):
    """The parked layer has no readable upper dir (a container already stopped on the containerd store)."""


class EncryptedVolumeNotRemountable(Exception):
    """The running pod's encrypted volume lacks a file gocryptfs reads only at mount: once an edit or reboot stopped the
    pod, neither the replacement nor the undo could mount it again, so the park refuses first. ``missing`` None: those
    files could not be checked. ``renter_sentence`` is the wire `msg`, like ContainerKilledDuringBootstrap's."""

    def __init__(self, missing: list[str] | None):
        self.renter_sentence = (
            f"This pod's encrypted volume is missing {' and '.join(missing)}, so it could not be mounted again after a "
            "restart. The edit or reboot was refused and your running pod was left untouched"
            if missing
            else "This pod's encrypted volume files gocryptfs.conf and gocryptfs.diriv could not be checked, so it was "
            "not restarted. The edit or reboot was refused and your running pod was left untouched"
        )
        super().__init__(f"[park_current_container] {self.renter_sentence}")


def _encrypted_volume_files_check(container: str) -> str:
    """Prints `plain` for a pod without an encrypted volume, else `missing:` followed by the files a remount needs that
    are gone from the running pod's ciphertext dir (none: nothing after the colon). Read from the host through the
    pod's /proc/<pid>/root, so nothing starts inside the pod: a paused pod, one at its pids or memory limit, or one with
    a broken shell is still checked. Not `docker cp`: dockerd refuses every copy from a sysbox pod with a volume at
    /var/lib/docker ("mkdirat var/lib/docker: file exists"), so a healthy pod read as unknown."""
    name = shlex.quote(container)
    return (
        f"m=$(/usr/bin/docker inspect --format '{{{{range .Mounts}}}}{{{{println .Destination}}}}{{{{end}}}}' {name}) "
        f"|| exit 3; printf '%s\\n' \"$m\" | grep -qxF {_LIUM_CIPHER_MOUNT} || {{ echo plain; exit 0; }}; "
        f"p=$(/usr/bin/docker inspect --format '{{{{.State.Pid}}}}' {name}) || exit 3; d=/proc/$p/root{_LIUM_CIPHER_MOUNT}; "
        # a link would resolve against the host's root here, not the pod's: one the check cannot follow is unknown
        "{ [ \"$p\" != 0 ] && [ -d \"$d\" ] && [ ! -L \"$d\" ]; } || exit 4; r=missing:; "
        # present is not enough: gocryptfs reads both at mount, so a file whose read fails leaves the answer unknown
        "for f in gocryptfs.conf gocryptfs.diriv; do [ -L \"$d/$f\" ] && exit 4; "
        "if [ -f \"$d/$f\" ]; then cat -- \"$d/$f\" >/dev/null 2>&1 || exit 4; else r=\"$r $f\"; fi; done; "
        "echo \"$r\""
    )


class _EditSwap:
    """DAH-2740: keep the customer's container until its replacement runs, so a failed edit can be undone.

    The edit path used to force-remove the pod's own container in the stale sweep and only then
    create the new one, so anything that failed after the sweep — an unkillable container, a
    gocryptfs EPERM — left the customer with neither the old pod nor a new one (8 of 88 edits in
    one week). Now the container is renamed aside (instant, kills nothing) and stopped to free its
    ports and GPUs; the replacement is created under the original name; on success the parked one
    is removed, on any failure the half-built replacement is removed and the parked one is renamed
    back and started. If the container cannot even be stopped, the edit fails before anything was
    destroyed. Entered together with the SSH connection so the undo still has a live session.
    """

    keeps_layer = False

    def __init__(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        container_name: str,
        default_extra: dict,
        docker_client=None,
        redis: RedisService | None = None,
        executor_id: str | None = None,
        deleted: Callable[[], Awaitable[None]] | None = None,
    ):
        self.ssh_client = ssh_client
        # returns once the pod's delete cancels this edit: a wait on dockerd gives way to it (DAH-7025 review)
        self.deleted = deleted
        # the delete arrived while the parked container was being stopped: it removes the pod's kept containers itself
        self.left_to_delete = False
        # the wait after `docker kill` ended with Docker answering that the container still runs
        self.running_after_kill = False
        # the create's Docker SDK connection, independent of the SSH session: stops a renamed pod a dead SSH lost track of
        self.docker_client = docker_client
        self.container_name = container_name
        self.redis = redis
        self.executor_id = executor_id
        # the key that marks this edit's parked name as ours for the GPU checks; set when parking
        self.parked_record_key: str | None = None
        self.parked_recorded = False
        self.parked_name: str | None = None
        # the parked container's own Docker ID: its removal after the reply can land after a later edit
        # of the pod parked another container under the same name, and removing by name would delete that one
        self.parked_id: str | None = None
        self.default_extra = default_extra
        # How restore() brings the parked container back up. Set by the create path once it knows
        # the pod's volume path: a bare `docker start` drops the gocryptfs plaintext mount and the
        # sshd, so the restore goes through the same steps as start_existing_container
        # (start, remount with allow_init=False, sshd bootstrap). None falls back to `docker start`.
        # (container name, remount the encrypted volume, the undo's deadline in event loop time)
        self.bring_up: Callable[[str, bool, float | None], Awaitable[None]] | None = None
        # set once the reply went to the backend: from then on the edit stands, whatever ends the
        # steps after the reply (a delete's wait timing out cancels them)
        self.replacement_is_up = False
        # what Docker reports for the pod after a failed edit's undo (DAH-6737): "running", "down" or "unknown". Only
        # "down" lets the failure reply carry the no-billing host-fault code; set by __aexit__
        self.pod_state_after_undo = "unknown"
        # the undo's own guard, or its move onto the pod's bridge, refused to start the parked original: the pod may be
        # down whatever the edit failed on
        self.undo_guard_refused = False
        # the pod is down for the host's reason, whatever the edit failed on: a GPU of it is gone, or its start failed
        self.host_left_it_down = False
        # the undo's bridge-lost refusal (the host's), kept to hold the node on it
        self.undo_bridge_lost: BaseException | None = None
        # a kept-layer undo did not end: the pod's files may not be back yet, or our own limit cut its start off while
        # Docker had reported no error. Never the host's fault (DAH-8672)
        self.put_back_failed = False
        # why the failed edit's undo did not bring the pod back, None when it did: the failure reason says so, never the park
        self.undo_error: str | None = None
        # The replacement's own Docker ID, once `docker run` returned it. The undo removes by this ID:
        # a concurrent retry may hold the pod name by then, and removing by name would delete it.
        self.replacement_id: str | None = None
        # the run kept a same-name container this edit did not make (_SameNameContainerKept): the undo never removes by name
        self.name_held_by_other = False
        # set when `docker kill` got no exit event and killing the processes directly did not stop it either
        self.unkillable = False
        # the pod's plaintext volume path, set with bring_up: the keep check reads the layer under it
        self.plaintext_path: str | None = None
        # the parked container's layer holds renter files under the plaintext path: kept, never removed, after a successful edit
        self.keep_parked = False
        # DAH-6226: those files were copied onto the pod's one earlier kept copy, so the parked one goes like a clean one
        self.copied_to_kept = False
        # the overlay upper dir the last layer read used
        self._upper_dir: str | None = None
        # the plaintext path was mounted when parked (None: unknown); a failed edit restores that, kept or not
        self.was_mounted: bool | None = None

    async def __aenter__(self) -> "_EditSwap":
        return self

    async def _run(self, command: str, timeout: float | None = None) -> asyncssh.SSHCompletedProcess:
        # a wedged dockerd can hang `docker stop`/`kill`/`inspect` forever (a reboot hung until the
        # connector pod was replaced): the host ends each command (exit 124), the validator bounds the rest
        return await _run_with_host_timeout(self.ssh_client, command, timeout or _PARK_COMMAND_TIMEOUT_SECONDS)

    async def park(self) -> str | None:
        """Rename the running container aside and stop it. None when there is nothing to park."""
        try:
            return await self._park()
        except Exception as exc:
            # the validator logs nothing else for a failed park, so the next one is diagnosable from Loki
            logger.warning(
                _m("Parking the current container failed", extra=get_extra_info({**self.default_extra, "error": repr(exc)}))
            )
            raise

    async def _park(self) -> str | None:
        parked = f"{self.container_name}{EDIT_PARKED_SUFFIX}"
        kept_prefix = _kept_container_prefix(self.container_name)
        pod_id = self.container_name.removeprefix(POD_CONTAINER_PREFIX)
        listing_command = (
            f"{journal_check_command(pod_id)}; "
            f'/usr/bin/docker ps -a --no-trunc --format "{{{{.Names}}}} {{{{.ID}}}}" '
            f"--filter name=^{shlex.quote(self.container_name)}$ --filter name=^{shlex.quote(parked)}$ "
            f"--filter name=^{shlex.quote(kept_prefix)}"
        )
        listed = await self._run(listing_command)
        if (listed.stdout or "").startswith("unfinished"):
            # what a cut-off kept-layer recreate left is put back before anything else touches the pod
            await finish_layer_swap(self.ssh_client, pod_id, timeout=LAYER_FINISH_TIMEOUT_SECONDS)
            listed = await self._run(listing_command)
        if listed.exit_status != 0:
            # a host timeout (exit 124) prints nothing: read as "no container", the sweep would remove the pod
            raise Exception(f"[park_current_container] docker ps exited {listed.exit_status}; the pod was left as it was")
        listing = [line.split() for line in (listed.stdout or "").splitlines() if line.strip()]
        names = {fields[0] for fields in listing}
        ids_by_name = {fields[0]: fields[1] for fields in listing if len(fields) > 1}
        kept = sorted(name for name in names if name.startswith(kept_prefix))
        names -= set(kept)
        # a crashed edit that parked under the kept name: the newest kept one is then the pod's only copy
        recover_kept = kept[-1] if self.container_name not in names and parked not in names and kept else None
        # the container this edit parks: the pod's, or the one recovered from a crashed edit below
        container_id = ids_by_name.get(
            self.container_name if self.container_name in names else recover_kept or parked
        )
        if (names or recover_kept) and container_id is None:
            # its removal after the reply could only go by name, and a later edit may park another container under it
            raise Exception("[park_current_container] docker ps listed the pod without its container ID; the pod was left as it was")
        if self.container_name not in names:
            if parked in names or recover_kept:
                # An earlier edit crashed between park and restore: the parked container is the
                # customer's only copy; never remove it. A kept one is reused under its kept name,
                # so it is never without protection; a __prev one gets its name back.
                if not recover_kept:
                    renamed = await self._run(
                        f"/usr/bin/docker rename {shlex.quote(parked)} {shlex.quote(self.container_name)}"
                    )
                    if renamed.exit_status != 0:
                        raise Exception(
                            f"[park_current_container] a parked container from an earlier edit could not be "
                            f"renamed back: {(renamed.stderr or '').strip()}"
                        )
                logger.warning(
                    _m(
                        "Recovered a parked container from an earlier edit",
                        extra=get_extra_info({**self.default_extra, "parked": recover_kept or parked}),
                    )
                )
            else:
                return None
        elif parked in names:
            # Both exist: the earlier edit's replacement is the pod now and its cleanup did not run;
            # the leftover parked one is stale and must not block the rename. Its layer may hold renter
            # files (the earlier edit could not rename it to the kept name): then it stays and the edit stops.
            if not await self._layer_safe_to_remove(ids_by_name.get(parked) or parked):
                raise Exception(
                    f"[park_current_container] a parked container from an earlier edit ({parked}) holds renter "
                    "files under the volume path; the pod was left as it was"
                )
            await self._run(f"/usr/bin/docker rm -fv {shlex.quote(parked)} 2>/dev/null || true")
        if recover_kept:
            kept.remove(recover_kept)
        for leftover in list(kept):
            # every edit parks under the kept name, so a clean one is an earlier edit's copy whose removal failed
            if await self._layer_safe_to_remove(ids_by_name.get(leftover) or leftover, already_kept=True):
                # Detached: removing a DinD pod's layer outlasts the command timeout (exit 124 failed every reboot of the
                # pod, 19 Nov), and this park takes a new kept name, so nothing waits on it. A copy Docker still refuses
                # is listed and removed again by the next edit, and by the pod's delete.
                started = await self._run(
                    f"nohup /usr/bin/docker rm -fv {shlex.quote(ids_by_name.get(leftover) or leftover)} >/dev/null 2>&1 &"
                )
                if started.exit_status != 0:
                    logger.warning(
                        _m(
                            "Removal of a clean container from an earlier edit could not be started; the next edit retries",
                            extra=get_extra_info({**self.default_extra, "leftover": leftover, "exit": started.exit_status}),
                        )
                    )
                kept.remove(leftover)
        # the layer, not the current mount state: a copy written unmounted and since remounted is still kept.
        # Unknown path or an unreadable diff keeps it.
        self.keep_parked = not await self._layer_safe_to_remove(
            recover_kept or self.container_name, already_kept=bool(recover_kept)
        )
        # the containerd store names the upper dir only in a running container's mounts: the stopped read reuses it
        upper_dir = self._upper_dir
        # every candidate is parked under the protected kept name, before the stop: no later rename can fail and leave
        # renter files written during the shutdown to a sweep; a clean one is removed by ID after the edit
        parked = recover_kept or f"{kept_prefix}{int(time.time())}"
        if not recover_kept:
            self.was_mounted = await self._plaintext_mounted(self.container_name)
            mounted = self.was_mounted
        else:
            # a crashed edit's kept copy may run again with its volume mounted: the stop below drops that mount too
            mounted = await self._plaintext_mounted(recover_kept)
        if mounted is None and self.plaintext_path:
            # unknown, an undo could not tell whether to remount the workspace: the running pod stays as it is
            raise Exception("[park_current_container] the pod's volume mount could not be read; the pod was left as it was")
        if mounted:
            # the stop below drops the live mount: only a volume that can be mounted again may be stopped
            await self._refuse_unless_volume_remountable(recover_kept or self.container_name)
        # a recovered kept container is recorded again too: its earlier edit's record may have expired
        if self.redis is not None and self.executor_id:
            self.parked_record_key = f"{EDIT_PARKED_CONTAINER_PREFIX}{self.executor_id}:{parked}"
        await self._record_parked(True)
        if self.parked_record_key is not None and not self.parked_recorded:
            # unrecorded, the GPU check would judge the renter's own load as the provider's while it is parked
            raise Exception("[park_current_container] the parked container could not be recorded; the pod was left as it was")
        if not recover_kept:
            await self._rename_aside(container_id, parked)
        self.parked_name = parked
        self.parked_id = container_id
        stopped = await self._run(f"/usr/bin/docker stop -t 10 {shlex.quote(parked)}")
        if stopped.exit_status != 0 and not await self._killed_after_failed_stop(parked, stopped):
            # The container cannot be stopped: give it its name back and fail the edit with the
            # pod exactly as it was. This is the wedge that used to surface as RetryError[...]
            # after a destructive `docker rm -fv`. If even the rename back fails, parked_name
            # stays set so __aexit__ tries the full restore once more. The kill can still land after
            # the wait, so rename back only while Docker still says it runs; a stopped or unreadable
            # container stays parked for __aexit__ to restore. The wait's own last read decides: no new read, so the
            # park ends inside the budget a cancelling delete waits for.
            if self.running_after_kill:
                # a write keeps the full timeout: cut short after dockerd applied it, the restore would remove the pod
                renamed_back = await self._run(
                    f"/usr/bin/docker rename {shlex.quote(parked)} {shlex.quote(self.container_name)}"
                )
                if renamed_back.exit_status == 0:
                    self.parked_name = None
            raise (_UnkillableParkedContainer if self.unkillable else Exception)(
                "[park_current_container] the running container could not be stopped, the pod was left "
                f"as it was: {(stopped.stderr or '').strip() or f'exit {stopped.exit_status}'}"
            )
        if not self.keep_parked and not await self._layer_safe_to_remove(
            container_id, upper_dir, already_kept=bool(recover_kept)
        ):
            # a write between the running read and the stop (or by its shutdown) shows only on the stopped layer:
            # decided here, before the replacement exists; a failed edit brings it back unmounted
            self.keep_parked = True
        if self.keep_parked and kept and not recover_kept:
            # one rolling kept copy per pod while the layer is readable: an earlier one takes these files too. A
            # recovered one stays as it is: it was judged with the start windows counted, the copy leaves their files out
            try:
                await self._copy_into_kept(parked, ids_by_name.get(kept[-1]) or kept[-1], upper_dir)
            except _ParkedLayerUnreadable:
                # its files are unknown, so it stays as another kept copy; the pod's delete removes them all
                logger.warning(
                    _m(
                        "Parked layer unreadable; kept as another copy",
                        extra=get_extra_info(
                            {**self.default_extra, "parked": parked, "kept": kept[-1], "kept_copies": len(kept) + 1}
                        ),
                    )
                )
        logger.info(_m("Parked current container for edit", extra=get_extra_info({**self.default_extra, "parked": parked})))
        return parked

    async def _copy_into_kept(self, parked: str, kept: str, upper_dir: str | None) -> None:
        """Copy the files the parked layer itself added or changed under the plaintext path, outside the validator start
        windows (the ones its layer check counts), onto the earlier kept copy, newer over older. Read from the upper dir:
        the stopped container's merged path would carry image files over older renter files. No readable upper dir
        raises _ParkedLayerUnreadable; any other failure fails the edit, which the undo then reverses."""
        if not self.plaintext_path:
            raise Exception("[park_current_container] the pod's volume path is unknown")
        path = self.plaintext_path.rstrip("/")
        copy = (
            f"set -o pipefail; {_layer_upper_scope(shlex.quote(parked), path, upper_dir)} "
            f"|| {{ echo 'the parked layer could not be read' >&2; exit {_PARKED_LAYER_UNREADABLE_EXIT}; }}; [ -d \"$x\" ] || exit 0; "
            "cd \"$x\" && find . -mindepth 1 \\( -type f -o -type l \\) $w -print0 | tar --null -T - -cf - "
            f"| /usr/bin/docker cp - {shlex.quote(f'{kept}:{path}')}"
        )
        copied = await _run_with_host_timeout(self.ssh_client, f"bash -c {shlex.quote(copy)}", _KEPT_COPY_TIMEOUT_SECONDS)
        if copied.exit_status == _PARKED_LAYER_UNREADABLE_EXIT:
            raise _ParkedLayerUnreadable(parked)
        if copied.exit_status != 0:
            raise Exception(
                f"[park_current_container] the renter files could not be copied onto the pod's kept copy ({kept}): "
                f"{(copied.stderr or '').strip() or f'exit {copied.exit_status}'}"
            )
        self.copied_to_kept = True

    async def _plaintext_mounted(self, container: str) -> bool | None:
        """Whether the container has a mount at the plaintext path, or its own /lium-cipher gocryptfs mount wherever that
        sits (a stopped one has none); None when that cannot be read. The kernel lists a mount at the path's target, so a
        workspace that is a link inside the pod shows its encrypted mount under another path: the mount's source and type
        name it, not where the link points."""
        if not self.plaintext_path:
            return None
        read = await self._run(
            f"p=$(/usr/bin/docker inspect -f '{{{{.State.Pid}}}}' {shlex.quote(container)}) && "
            f"{{ [ \"$p\" = 0 ] && echo unmounted || {{ [ -r /proc/$p/mountinfo ] && awk -v m={shlex.quote(self.plaintext_path.rstrip('/'))} "
            f"-v c={_LIUM_CIPHER_MOUNT} "
            "'{t=\"\"; s=\"\"; for (i = 7; i < NF; i++) if ($i == \"-\") {t=$(i+1); s=$(i+2); break}} "
            "$5 == m || (t == \"fuse.gocryptfs\" && s == c) {f=1} END {print f ? \"mounted\" : \"unmounted\"}' /proc/$p/mountinfo; }; }"
        )
        out = (read.stdout or "").strip() if read.exit_status == 0 else ""
        return {"mounted": True, "unmounted": False}.get(out)

    async def _refuse_unless_volume_remountable(self, container: str) -> None:
        """Raise before the stop when the running pod's encrypted volume could not be mounted again, or is unreadable."""
        read = await self._run(_encrypted_volume_files_check(container))
        out = (read.stdout or "").strip() if read.exit_status == 0 else ""
        if out == "plain":
            return
        if not out.startswith("missing:"):
            raise EncryptedVolumeNotRemountable(None)
        missing = out.removeprefix("missing:").split()
        if missing:
            raise EncryptedVolumeNotRemountable(missing)

    async def _rename_aside(self, container_id: str, parked: str) -> None:
        """Rename the pod to ``parked``. A failed or timed-out rename may still have been applied: the name Docker
        now has for the container's ID decides, never the reply."""
        error = None
        try:
            renamed = await self._run(f"/usr/bin/docker rename {shlex.quote(self.container_name)} {shlex.quote(parked)}")
            if renamed.exit_status == 0:
                return
            error = (renamed.stderr or "").strip() or f"exit {renamed.exit_status}"
        except Exception as exc:  # noqa: BLE001 — a lost reply: the state below decides
            error = f"{type(exc).__name__}: {exc}"
        name = None
        with contextlib.suppress(Exception):
            named = await self._run(f"/usr/bin/docker inspect -f '{{{{.Name}}}}' {shlex.quote(container_id)}")
            name = (named.stdout or "").strip().lstrip("/") if named.exit_status == 0 else None
        if name == parked:
            return
        if name != self.container_name:
            # unknown: give it the pod name back by ID (a no-op error when it was never renamed); still running
            back = None
            with contextlib.suppress(Exception):
                back = await self._run(f"/usr/bin/docker rename {shlex.quote(container_id)} {shlex.quote(self.container_name)}")
            if (back is None or back.exit_status != 0) and self.docker_client is not None:
                # maybe renamed out of every delete's reach and still running: stop it by ID (its layer stays)
                with contextlib.suppress(Exception):
                    await self.docker_client.stop(container_name=container_id)
        raise Exception(f"[park_current_container] docker rename failed: {error}")

    async def _layer_safe_to_remove(self, container: str, upper_dir: str | None = None, already_kept: bool = False) -> bool:
        """True only when the layer check says the container holds no renter files under the plaintext path.
        A copy already under the kept name is read by ``docker diff`` alone: the startup-age bound never releases it.
        Sets ``_upper_dir`` to the overlay upper dir the read used, or None."""
        self._upper_dir = None
        if not self.plaintext_path:
            return False
        checked = await self._run(
            _layer_data_check(container, self.plaintext_path, upper_dir, startup_shortcut=not already_kept)
        )
        lines = (checked.stdout or "").strip().splitlines()
        if lines and lines[0].startswith("upper "):
            self._upper_dir = lines.pop(0).removeprefix("upper ").strip() or None
        return lines == [_DROP_MARK]

    async def _killed_after_failed_stop(self, parked: str, stopped) -> bool:
        """DinD (sysbox) pods often fail the first `docker stop` while a retry seconds later works (prod 15-21 Oct
        2026: 12 park failures on 10 hosts, all on dind-lium1). Kill it once; True when Docker reports it stopped within _PARK_KILL_WAIT_SECONDS."""
        killed = await self._run(f"/usr/bin/docker kill {shlex.quote(parked)}")
        # every wait after the kill shares one budget: a delete waits CANCELLED_CREATE_ABORT_TIMEOUT_SECONDS for
        # the edit it cancels, so a slow dockerd must not stretch the park past it (DAH-7025 review)
        deadline = time.monotonic() + _PARK_KILL_WAIT_SECONDS
        direct, is_stopped = await self._unless_deleted(self._wait_after_kill(parked, killed, deadline))
        if direct is not None:
            # the host's fault (counted against the node) only when Docker still reports it running and the process
            # was not seen gone: a teardown dockerd has not finished yet is not a wedge, and its retry parks (DAH-7025)
            self.unkillable = not is_stopped and "init=gone" not in direct
        logger.warning(
            _m(
                "docker stop failed while parking the current container; tried docker kill",
                extra=get_extra_info(
                    {
                        **self.default_extra,
                        "parked": parked,
                        "stop_stderr": (stopped.stderr or "").strip(),
                        "kill_stderr": (killed.stderr or "").strip(),
                        "stopped_after_kill": is_stopped,
                        "direct_kill": direct.strip() if direct is not None else None,
                    }
                ),
            )
        )
        return is_stopped

    async def _wait_after_kill(self, parked: str, killed, deadline: float) -> tuple[str | None, bool]:
        direct = None
        if _DOCKER_COULD_NOT_KILL_PHRASES[1] in (killed.stderr or "").lower():
            # dockerd lost the exit event (F-1633), so waiting for it to report one first waits for nothing:
            # kill init + shim directly now, as the delete path does (DAH-2991)
            direct = (await self._run(DockerCommand.kill_container_processes(parked), _seconds_left(deadline))).stdout or ""
        # init=alive waits too: a pid-namespace init still reaping its dying children reads alive for a moment,
        # so init is re-read with each State.Running read and the verdict uses the last reading (DAH-7025 review)
        probe = DockerCommand.init_state(direct) if direct else None
        stopped, init_gone = await self._docker_reports_stopped(parked, deadline, probe)
        if init_gone:
            direct = re.sub(r"init=\w+", "init=gone", direct)
        # processes of the container that outlived the direct kill (or a kill that verified no id) fail the park,
        # whatever Docker reports of the container
        return direct, stopped and not DockerCommand.processes_left(direct)

    async def _unless_deleted(self, work: Awaitable):
        """The work's result, unless the pod's delete cancels this edit first: a delete waits
        CANCELLED_CREATE_ABORT_TIMEOUT_SECONDS for it, so the edit then ends at once and leaves the parked container
        to the delete, which removes the pod's kept containers (DAH-5773)."""
        if self.deleted is None:
            return await work
        working, deleted = asyncio.ensure_future(work), asyncio.ensure_future(self.deleted())
        try:
            done, _ = await asyncio.wait({working, deleted}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for pending in (working, deleted):
                if not pending.done():
                    pending.cancel()
        if working in done:
            return working.result()
        self.left_to_delete = True
        raise _CreateCancelledByDelete("the pod's delete arrived while its container was being stopped for the edit")

    async def _docker_reports_stopped(self, parked: str, deadline: float, init_probe: str | None = None) -> tuple[bool, bool]:
        """Re-read the container's state every _PARK_KILL_SETTLE_SECONDS until the deadline; each read ends by it.
        Leaves running_after_kill set when the last read answered that the container still runs. With init_probe,
        init is re-read after each read that still finds it running; returns (stopped, init seen gone)."""
        self.running_after_kill = False
        init_gone = False
        for _ in range(max(1, _PARK_KILL_WAIT_SECONDS // max(_PARK_KILL_SETTLE_SECONDS, 1))):
            await asyncio.sleep(_PARK_KILL_SETTLE_SECONDS)
            if time.monotonic() >= deadline:
                break
            running = await self._run(
                f"/usr/bin/docker inspect -f '{{{{.State.Running}}}}' {shlex.quote(parked)}", _seconds_left(deadline)
            )
            answered = (running.stdout or "").strip() if running.exit_status == 0 else None
            if answered == "false":
                return True, init_gone
            self.running_after_kill = answered == "true"
            if init_probe is not None and not init_gone and time.monotonic() < deadline:
                read = await self._run(init_probe, _seconds_left(deadline))
                init_gone = (read.stdout or "").strip() == "init=gone"
        return False, init_gone

    async def _record_parked(self, parked: bool) -> None:
        """Best effort: unrecorded, a parked container's GPU load counts as the provider's."""
        if self.parked_record_key is None or parked == self.parked_recorded:
            return
        try:
            async with asyncio.timeout(_EDIT_PARKED_RECORD_TIMEOUT_SECONDS):
                if parked:
                    await self.redis.set(self.parked_record_key, "1", ex=EDIT_PARKED_CONTAINER_TTL_SECONDS)
                else:
                    # not deleted: a GPU check that read the parked container's processes before the edit ended
                    # still asks about it afterwards
                    await self.redis.expire(self.parked_record_key, EDIT_PARKED_CONTAINER_AFTER_EDIT_SECONDS)
            self.parked_recorded = parked
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                _m("Edit-parked container record not updated", extra=get_extra_info({**self.default_extra, "error": repr(exc)}))
            )

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        try:
            return await self._finish(exc)
        finally:
            # after the parked container is gone or renamed back, never before
            await self._record_parked(False)
            # read only where it decides the reply's code: a guard refusal (the replacement's or the undo's) or the pod's
            # bridge lost before its start are the failures that can leave the pod down
            ours_may_leave_it_down = (
                self.keeps_layer
                or isinstance(
                    _last_attempt_exception(exc), (RentalEgressGuardRefused, _RentalEgressRulesMissing, *_BRIDGE_LOST)
                )
                or self.undo_guard_refused
                or self.undo_bridge_lost is not None
            )
            if ours_may_leave_it_down and not self.replacement_is_up:
                self.pod_state_after_undo = await self._observed_pod_state()

    async def _observed_pod_state(self) -> str:
        """What Docker reports for the pod after a failed edit, by its own name and its parked name: "running" when
        a container of the pod runs, restarts or is paused (a fenced stop's freeze it may undo), "down" when Docker answered and none does, "unknown" when it
        could not be read. Read, not inferred from the undo's steps: a stop that could not be confirmed leaves it
        maybe running, and an entrypoint can exit after Docker acknowledged the start (DAH-6737)."""
        names = [n for n in (self.container_name, self.parked_name) if n]
        filters = " ".join(f"--filter name=^{shlex.quote(n)}$" for n in names)
        try:
            listed = await self._run(
                f"/usr/bin/docker ps --format '{{{{.Names}}}}' --filter status=running --filter status=restarting --filter status=paused {filters}"
            )
        except Exception:  # noqa: BLE001 — unread is unknown, never down
            return "unknown"
        if listed.exit_status != 0:
            return "unknown"
        return "running" if (listed.stdout or "").strip() else "down"

    async def _finish(self, exc) -> bool:
        # Nothing here may change the create's own outcome: the cleanup and the undo are best effort,
        # and an SSH session that died (the very thing that fails an edit) must not turn the create's
        # error into a ChannelOpenError from the undo.
        if self.parked_name is None:
            return False
        try:
            if self.left_to_delete:
                # a wedged `docker rm` here would hold the delete that is waiting for this edit
                return False
            if exc is None or self.replacement_is_up or isinstance(exc, _CreateCancelledByDelete):
                # Replacement is up (or the pod was deleted meanwhile): the old container is now the
                # stale one. Best effort — a wedged remove is left to the next edit's clean-leftover removal.
                if self.keep_parked and not self.copied_to_kept:
                    # the renter's files written while the volume was unmounted live only in this container's layer
                    logger.error(
                        _m("PARKED_CONTAINER_KEPT_VOLUME_UNMOUNTED", extra=get_extra_info({**self.default_extra, "kept_as": self.parked_name}))
                    )
                    return False
                removed = await self._run(f"/usr/bin/docker rm -fv {shlex.quote(self.parked_id)}")
                if removed.exit_status != 0:
                    logger.warning(
                        _m(
                            "Parked container could not be removed after edit; the next edit removes it",
                            extra=get_extra_info({**self.default_extra, "parked": self.parked_name, "error": (removed.stderr or "").strip()}),
                        )
                    )
            else:
                await self.restore(start=not await self._parked_gpus_missing_from_node())
        except Exception as cleanup_exc:  # noqa: BLE001 — logged; the create's own result stands
            logger.error(
                _m(
                    "Edit swap cleanup raised; the pod may need a hand",
                    extra=get_extra_info({**self.default_extra, "parked": self.parked_name, "error": f"{type(cleanup_exc).__name__}: {cleanup_exc}"}),
                )
            )
        return False

    async def _parked_gpus_missing_from_node(self) -> bool:
        # the parked container's requested GPUs against a completely read kernel GPU list: Docker refuses its start
        # with `unknown device` if any one is gone. Unread, partial or empty lists, and `--gpus all`, read as present
        try:
            inspected = await self._run(
                f"/usr/bin/docker inspect -f '{{{{json .HostConfig.DeviceRequests}}}}' {shlex.quote(self.parked_id)}"
            )
            if inspected.exit_status != 0:
                return False
            requested = container_gpu_uuids(json.loads((inspected.stdout or "").strip() or "null"), [])
            if not requested:
                return False
            listed = await self._run(COUNTED_HOST_GPU_LIST_CMD)
        except Exception:  # noqa: BLE001 — unknown keeps the start the undo always attempted
            return False
        if listed.exit_status != 0:
            return False
        node_gpus = parse_complete_counted_gpu_list(listed.stdout or "")
        if node_gpus is None:
            return False
        return not set(requested) <= node_gpus.keys()

    async def restore(self, start: bool = True) -> None:
        """Undo the edit: drop the half-built replacement, give the parked container its name back and
        bring it up — start, gocryptfs remount (``allow_init=False``) and sshd, the way
        ``start_existing_container`` does. Park stopped it, so the FUSE mount is gone; a bare
        ``docker start`` would hand the customer ciphertext in the workspace.

        ``start=False``: a GPU its device request names is no longer on the node, so it cannot start;
        the container gets its name back, stopped. A kept one (``keep_parked``)
        is brought up the same way, remounted only if it was mounted when parked, and takes the pod name only once it is seen running."""
        q_name, q_parked = shlex.quote(self.container_name), shlex.quote(self.parked_name)
        # replaced by the outcome below; stays if the undo raises before it
        self.undo_error = "the undo did not finish"
        if self.replacement_id:
            # A restarting replacement may still own the name after a failed removal. Retry
            # once by the same Docker ID. A sibling that took the name must survive the undo.
            remove = f"/usr/bin/docker rm -fv {shlex.quote(self.replacement_id)}"
            removed = await self._run(remove)
            if removed.exit_status != 0 and "no such container" not in (removed.stderr or "").lower():
                retry = await self._run(remove)
                if retry.exit_status != 0:
                    logger.warning(
                        _m(
                            "Failed edit replacement removal failed twice",
                            extra=get_extra_info({
                                **self.default_extra,
                                "first_error": (removed.stderr or "").strip()[:512],
                                "error": (retry.stderr or "").strip()[:512],
                            }),
                        )
                    )
        elif not self.name_held_by_other:
            await self._run(f"/usr/bin/docker rm -fv {q_name} 2>/dev/null || true")
        error: str | None = None
        if self.keep_parked and start:
            # a kept one comes back mounted or not as it was parked, and keeps its kept name until it runs:
            # stopped, it keeps the kept name's protection
            try:
                if self.bring_up is not None:
                    async with asyncio.timeout(_RESTORE_BRING_UP_TIMEOUT_SECONDS) as budget:
                        # mounted when parked: remounted (its older layer files stay, hidden, in the kept copy)
                        await self.bring_up(self.parked_name, self.was_mounted is True, budget.when())
                elif (started := await self._run(f"/usr/bin/docker start {q_parked}")).exit_status != 0:
                    raise RuntimeError(f"docker start: {(started.stderr or '').strip()}")
                # a start can return 0 while the entrypoint has already exited; Status is "restarting", not
                # "running", in restart backoff, where .State.Running still reads true
                running = await self._run(f"/usr/bin/docker inspect -f '{{{{.State.Status}}}}' {q_parked}")
                if running.exit_status != 0 or (running.stdout or "").strip() != "running":
                    raise RuntimeError("started, but it is not running")
                if (renamed := await self._run(f"/usr/bin/docker rename {q_parked} {q_name}")).exit_status != 0:
                    raise RuntimeError(f"docker rename: {(renamed.stderr or '').strip()}")
            except Exception as exc:  # noqa: BLE001 — the undo is best effort; the error is what we log
                error = f"{type(exc).__name__}: {exc}"
                self.undo_guard_refused = isinstance(_last_attempt_exception(exc), _GUARD_REFUSALS)
                if isinstance(_last_attempt_exception(exc), _BRIDGE_LOST):
                    self.undo_bridge_lost = _last_attempt_exception(exc)
                # left running under its kept name, nothing would ever stop it or free the pod's GPUs: stopped,
                # the next edit recovers it as the crashed-edit kept copy
                stopped = await self._run(f"/usr/bin/docker stop -t 10 {q_parked}")
                if stopped.exit_status != 0:
                    # a wedged DinD stop (no exit event): the park path's kill and direct-process fallback
                    await self._killed_after_failed_stop(self.parked_name, stopped)
        elif not self.keep_parked and (renamed := await self._run(f"/usr/bin/docker rename {q_parked} {q_name}")).exit_status != 0:
            error = f"docker rename: {(renamed.stderr or '').strip()}"
        else:
            await self._start_restored(start)
            return
        self._report_undo(error)

    async def _start_restored(self, start: bool) -> None:
        """Bring the pod's container up again once it has its name back."""
        if not start:
            # a kept one stays stopped under its kept name, out of every sweep
            self.host_left_it_down = True
            self.undo_error = "not started: the pod's GPUs are no longer on the node"
            logger.warning(
                _m(
                    "Edit failed; restore skipped: pod GPUs no longer on node",
                    extra=get_extra_info({**self.default_extra, "parked": self.parked_name, "restored": False}),
                )
            )
            return
        error: str | None = None
        if self.bring_up is not None:
            limit = _RESTORE_BRING_UP_TIMEOUT_SECONDS + (LAYER_START_TIMEOUT_SECONDS if self.keeps_layer else 0)
            try:
                async with asyncio.timeout(limit) as budget:
                    # its deadline goes in: the guard inside ends before it, so a stall there is the guard's refusal
                    await self.bring_up(self.container_name, True, budget.when())
            except Exception as exc:  # noqa: BLE001 — the undo is best effort; the error is what we log
                error = f"{type(exc).__name__}: {exc}"
                self.put_back_failed = self.keeps_layer and (budget.expired() or is_rental_docker_start_timeout(exc))
                self.undo_guard_refused = isinstance(_last_attempt_exception(exc), _GUARD_REFUSALS)
                if isinstance(_last_attempt_exception(exc), _BRIDGE_LOST):
                    self.undo_bridge_lost = _last_attempt_exception(exc)
        else:
            started = await self._run(f"/usr/bin/docker start {shlex.quote(self.container_name)}")
            if started.exit_status != 0:
                error = f"docker start: {(started.stderr or '').strip()}"
        self.host_left_it_down = error is not None and not (self.undo_guard_refused or self.put_back_failed)
        self._report_undo(error)

    def _report_undo(self, error: str | None) -> None:
        self.undo_error = error
        extra = get_extra_info({**self.default_extra, "parked": self.parked_name, "restored": error is None})
        if error is None:
            logger.warning(_m("Edit failed; the pod's previous container was restored", extra=extra))
        else:
            logger.error(
                _m("Edit failed and the previous container could not be restored", extra={**extra, "error": error})
            )


class _KeepLayerSwap(_EditSwap):
    """DAH-8672: a recreate the platform started keeps the pod's files. The helper on the node (pod_layer_keep) parks the
    pod's container, gives its writable layer to the replacement and puts all of it back on a failure; no other code
    removes or renames either container meanwhile. The helper holds the pod's start lock until the session closes."""

    keeps_layer = True

    def __init__(self, *args, connect: Callable[[], Any], pod_id: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.pod_id = pod_id
        self.layer = LayerSession(connect, pod_id)
        self.create_token = uuid4().hex
        # what the session's first step put back after an earlier recreate: stopped, so it is started if this one fails
        self.recovered_id: str | None = None
        self.nothing_unfinished = False  # the first step ended: no earlier recreate holds the pod's files
        self.disk_limit_gb: float | None = None

    async def find(self) -> str | None:
        """The image of the pod's container, or None when the node has no container of the pod."""
        self.recovered_id = await self._unless_deleted(self.layer.open())
        self.nothing_unfinished = True
        return await self._prepare()

    async def _prepare(self) -> str | None:
        found = await self._unless_deleted(
            self.layer.ask(
                "prepare",
                names=self._pod_names,
                kept_prefix=_kept_container_prefix(self.container_name),
                token=self.create_token,
            )
        )
        self.parked_id = found["container"]
        limit_bytes = _parse_volume_size_to_bytes(found.get("disk_limit"))
        self.disk_limit_gb = limit_bytes and limit_bytes / 1024**3
        return found.get("image")

    async def _park(self) -> str | None:
        if self.parked_id is None:
            return None
        mounted = await self._plaintext_mounted(self.parked_id)
        if mounted is None and self.plaintext_path:
            raise LayerNotKept("volume_mount_unreadable")
        if mounted:
            await self._refuse_unless_volume_remountable(self.parked_id)
        parked = f"{_kept_container_prefix(self.container_name)}{int(time.time())}"
        if self.redis is not None and self.executor_id:
            self.parked_record_key = f"{EDIT_PARKED_CONTAINER_PREFIX}{self.executor_id}:{parked}"
            self.parked_recorded = False
            try:
                async with asyncio.timeout(_EDIT_PARKED_RECORD_TIMEOUT_SECONDS):
                    await self.redis.set(self._own_swap_key, "1", ex=KEPT_LAYER_SWAP_TTL_SECONDS)
            except Exception as exc:
                raise LayerNotKept("park_not_recorded") from exc
        await self._record_parked(True)
        if self.parked_record_key is not None and not self.parked_recorded:
            raise LayerNotKept("park_not_recorded")
        if self.redis is not None:
            # the undo ends the node's journal before the pod runs again: until it does, the node check may start it
            try:
                async with asyncio.timeout(_EDIT_PARKED_RECORD_TIMEOUT_SECONDS):
                    await self.redis.set(
                        self._restart_key, STOPPED_BY_RECOVERY_RENAMING, ex=KEPT_LAYER_SWAP_TTL_SECONDS, nx=True
                    )
            except Exception as exc:
                raise LayerNotKept("park_not_recorded") from exc
        self.parked_name = parked
        await self._unless_deleted(self.layer.ask("park", aside=parked))
        return parked

    @property
    def _own_swap_key(self) -> str:
        return f"{KEPT_LAYER_SWAP_PREFIX}{self.executor_id}:{self.pod_id}"

    @property
    def _restart_key(self) -> str:
        return f"{STOPPED_BY_RECOVERY_PREFIX}{self.pod_id}"

    async def _forget(self, key: str) -> None:
        if self.redis is not None:
            with contextlib.suppress(Exception):  # it expires
                async with asyncio.timeout(_EDIT_PARKED_RECORD_TIMEOUT_SECONDS):
                    await self.redis.delete(key)

    async def park_again(self) -> None:
        """Before the run is tried once more: the failed replacement goes, the pod gets its files back and is parked anew."""
        await self._put_back()
        await self._prepare()
        await self.park()

    async def _put_back(self) -> None:
        try:
            await self.layer.ask("undo")
        except LayerNotKept as exc:
            if exc.reason != "connection_lost":
                raise
            await self.layer.open()  # a new helper's first step is the undo

    @property
    def _pod_names(self) -> list[str]:
        return [self.container_name, *(f"{self.container_name}{suffix}" for suffix in PARKED_SUFFIXES)]

    async def _container_on_node(self) -> str:
        filters = " ".join(f"--filter name=^{shlex.quote(name)}$" for name in self._pod_names)
        kept = f"--filter name=^{shlex.quote(_kept_container_prefix(self.container_name))}"
        listed = await self._run(f"/usr/bin/docker ps -aq --no-trunc {filters} {kept}")
        return (listed.stdout or "").partition("\n")[0].strip()

    async def _is_there(self, container: str) -> bool:
        found = await self._run(f"/usr/bin/docker inspect -f '{{{{.Id}}}}' {shlex.quote(container)}")
        return found.exit_status == 0 and (found.stdout or "").strip() == container

    async def commit(self) -> None:
        """The replacement is the pod from here on; the old container goes."""
        try:
            left = (await self.layer.ask("commit")).get("left")
        except LayerNotKept as exc:
            # the answer was lost: a new helper finishes a commit it finds, and undoes the swap otherwise
            if exc.reason != "connection_lost":
                raise
            pod = await self.layer.open()
            if pod is None and await self._is_there(self.replacement_id):
                pod = self.replacement_id  # the first helper had finished the commit; an undo removes the replacement
            if pod != self.replacement_id:
                raise
            left = None
        if left:
            logger.warning(
                _m("Old container not removed yet; the node check does it", extra=get_extra_info({**self.default_extra, "error": left}))
            )
        await self._forget(self._own_swap_key)
        await self._forget(self._restart_key)
        await self.layer.close()

    async def _finish(self, exc) -> bool:
        cause = _last_attempt_exception(exc)
        try:
            if (
                self.replacement_is_up
                or self.left_to_delete
                or isinstance(exc, _CreateCancelledByDelete)  # that delete removes both containers
                or inflight_creates.is_cancelled(self.pod_id)
                or (exc is not None and not isinstance(exc, Exception))  # this process ends: the node check undoes it
                or (isinstance(cause, LayerNotKept) and cause.reason == "still_starting")  # as above, once Docker answers
            ):
                return False
            stopped_by_us = self.recovered_id is not None or self.parked_name is not None
            if stopped_by_us:
                self.undo_error = "the undo did not finish"  # stays if the undo raises
            if self.parked_id is not None:
                self.put_back_failed = True
                await self._put_back()
                self.put_back_failed = False
                await self._forget(self._own_swap_key)
            await self.layer.close()  # its start lock would refuse the start below
            if stopped_by_us:
                # by name: the undo keeps the replacement as the pod when somebody removed the old container
                self.parked_id = self.container_name
                await self._start_restored(start=not await self._parked_gpus_missing_from_node())
                if self.undo_error is None:
                    await self._forget(self._restart_key)
            elif self.nothing_unfinished and isinstance(cause, LayerNotKept):
                # refused before the park: a pod that was down already, for a lost GPU, is the host's too
                self.parked_id = self.parked_id or await self._container_on_node()
                self.host_left_it_down = await self._parked_gpus_missing_from_node()
        except Exception as undo_exc:  # noqa: BLE001 — logged; the create's own result stands
            logger.error(
                _m(
                    "Kept-layer undo did not finish; the node check tries it again",
                    extra=get_extra_info({**self.default_extra, "error": f"{type(undo_exc).__name__}: {undo_exc}"}),
                )
            )
        finally:
            await self.layer.close()
        return False


@dataclass
class _InflightCreate:
    # A retried rent can put a second create on the same pod while the first still runs, so the
    # entry outlives any single one of them and only the last to leave clears it.
    running: int = 0
    cancelled_by_delete: bool = False
    # attempts in their run step, which removes its own container after a delete (`removes_own_container`)
    removing_own: int = 0
    # set once a delete need not wait for this create: every attempt left, or each is in its run step
    done: asyncio.Event = field(default_factory=asyncio.Event)

    def settle(self) -> None:
        if self.running <= 0 or self.removing_own >= self.running:
            self.done.set()
        else:
            self.done.clear()
    cancelled: asyncio.Event = field(default_factory=asyncio.Event)


# (miner hotkey, executor id): an executor id is unique only within its miner
ExecutorKey = tuple[str, str]


def executor_key(payload) -> ExecutorKey:
    return (payload.miner_hotkey, payload.executor_id)


class _InflightCreateRegistry:
    """Creates running right now, and whether a delete has already cancelled them.

    DAH-2728: a delete that lands while the create for the same pod is still in flight finds no
    container yet ("No such container"), reports the pod deleted, and the create goes on to bind
    the host ports minutes later. That orphan then blocks the next paying rental with "port is
    already allocated". Only the create can undo itself, so the delete flips the flag here and the
    create tears itself down at its next checkpoint.

    DAH-6540: keyed by pod and executor. A rent moved to another node keeps its pod id, so a delete sent to the
    node it left must not cancel, or wait for, the pod's create on the new node. A create's own reads name no
    executor and take the one its `track` holds.
    """

    def __init__(self) -> None:
        self._creates: dict[tuple[str, ExecutorKey], _InflightCreate] = {}
        # Pods this task's create already holds, with their executor: the job runner and the miner handler both
        # register one create, and that must count once so `running` counts distinct creates.
        self._held: contextvars.ContextVar[dict[str, ExecutorKey]] = contextvars.ContextVar(
            "inflight_create_held_pods", default={}
        )
        # per registration, one list per open `watch_starts`: each create that registers there appends to all
        self._start_watches: dict[tuple[str, ExecutorKey], list[list[bool]]] = {}

    @contextlib.contextmanager
    def watch_starts(self, pod_id: str, executor: ExecutorKey) -> Iterator[list[bool]]:
        """Non-empty once a create of the pod registered on this executor inside the block, even if it already left:
        `is_running` after the block misses a create that started and ended within it."""
        key = (pod_id, executor)
        started: list[bool] = []
        self._start_watches.setdefault(key, []).append(started)
        try:
            yield started
        finally:
            watches = self._start_watches[key]
            # by identity: an overlapping block's list is equal (both [] or both [True]) and must stay
            watches[:] = [watch for watch in watches if watch is not started]
            if not watches:
                del self._start_watches[key]

    @contextlib.contextmanager
    def track(self, pod_id: str, executor: ExecutorKey) -> Iterator[None]:
        held = self._held.get()
        if held.get(pod_id) == executor:
            yield
            return
        token = self._held.set({**held, pod_id: executor})
        key = (pod_id, executor)
        for started in self._start_watches.get(key, ()):
            started.append(True)
        create = self._creates.setdefault(key, _InflightCreate())
        create.running += 1
        create.settle()
        try:
            yield
        finally:
            self._held.reset(token)
            create.running -= 1
            if create.running <= 0:
                self._creates.pop(key, None)
            create.settle()

    @contextlib.contextmanager
    def removes_own_container(self, pod_id: str, executor: ExecutorKey) -> Iterator[None]:
        """The create's run step: dockerd's `containers/create` cannot be cancelled, and the create removes the
        container itself (never started) after a delete, so a delete need not wait for it and answers at once."""
        creates = self._matching(pod_id, executor)
        for create in creates:
            create.removing_own += 1
            create.settle()
        try:
            yield
        finally:
            for create in creates:
                create.removing_own -= 1
                create.settle()

    def _matching(self, pod_id: str, executor: ExecutorKey | None) -> list[_InflightCreate]:
        executor = executor or self._held.get().get(pod_id)
        if executor is not None:
            create = self._creates.get((pod_id, executor))
            return [create] if create is not None else []
        return [create for (pod, _), create in self._creates.items() if pod == pod_id]

    def cancel(self, pod_id: str, executor: ExecutorKey) -> bool:
        """Flag the in-flight create for this pod on this executor. False when no create is running there."""
        creates = self._matching(pod_id, executor)
        for create in creates:
            create.cancelled_by_delete = True
            create.cancelled.set()
        return bool(creates)

    async def wait_cancelled(self, pod_id: str, executor: ExecutorKey | None = None) -> None:
        """Return once a delete cancels this pod's create; never while no create is tracked for it."""
        creates = self._matching(pod_id, executor)
        await (creates[0].cancelled if creates else asyncio.Event()).wait()

    def is_cancelled(self, pod_id: str, executor: ExecutorKey | None = None) -> bool:
        return any(create.cancelled_by_delete for create in self._matching(pod_id, executor))

    def is_running(self, pod_id: str, executor: ExecutorKey | None = None) -> bool:
        return bool(self._matching(pod_id, executor))

    def runs_uncancelled(self, pod_id: str) -> bool:
        """A create of the pod runs on some registration and no delete has cancelled it."""
        return any(not create.cancelled_by_delete for create in self._matching(pod_id, None))

    def is_only_create(self, pod_id: str, executor: ExecutorKey | None = None) -> bool:
        """Exactly one create for this pod is registered (the caller's): no other attempt is live."""
        return sum(create.running for create in self._matching(pod_id, executor)) == 1

    async def wait_until_done(self, pod_id: str, timeout: float, executor: ExecutorKey | None = None) -> bool:
        """Wait for the create(s) on this pod to leave, or to be in the run step that removes its own container
        (`removes_own_container`). False when the wait ran out."""
        creates = self._matching(pod_id, executor)
        if not creates:
            return True
        try:
            await asyncio.wait_for(asyncio.gather(*(create.done.wait() for create in creates)), timeout)
        except asyncio.TimeoutError:
            return False
        return True


# In-process: a pod's create and delete are driven by the same validator event loop. Move it to
# Redis if the two ever land in different processes.
inflight_creates = _InflightCreateRegistry()


class _CreateStepsAfterReplyRegistry:
    """Create steps the backend's reply does not wait for, by pod and executor.

    DAH-3980: the inspector start, the create's session close and the validator key removal run
    after the reply. Held here so the tasks are not collected, and so a delete of the pod waits for
    them first: an inspector start landing after the delete's stop would leave the collector running.
    Each step logs its own failure. DAH-6540: a delete on a node the pod left does not wait for the new node's.
    """

    def __init__(self) -> None:
        self._tasks: dict[tuple[str, ExecutorKey], set[asyncio.Task]] = {}

    def start(self, pod_id: str, executor: ExecutorKey, steps: Awaitable[None]) -> None:
        key = (pod_id, executor)
        task = asyncio.ensure_future(steps)
        self._tasks.setdefault(key, set()).add(task)
        task.add_done_callback(lambda done: self._forget(key, done))

    def _forget(self, key: tuple[str, ExecutorKey], task: asyncio.Task) -> None:
        tasks = self._tasks.get(key, set())
        tasks.discard(task)
        if not tasks:
            self._tasks.pop(key, None)

    async def wait_until_done(self, pod_id: str, executor: ExecutorKey, timeout: float) -> bool:
        """Wait for this pod's steps on this executor; cancel what is left after the timeout and wait for it once
        more as long. False on a cancel."""
        return await self._wait_or_cancel(set(self._tasks.get((pod_id, executor), ())), timeout)

    async def wait_until_all_done(self) -> bool:
        """The same for every pod's steps, bounded as a delete's wait: the connector's shutdown, so it does
        not cut a key removal."""
        return await self._wait_or_cancel(self.pending(), _INSPECTOR_LIFECYCLE_TIMEOUT_SECONDS)

    def pending(self) -> set[asyncio.Task]:
        """Every pod's steps not yet done."""
        return set().union(*self._tasks.values())

    @staticmethod
    async def _wait_or_cancel(tasks: set[asyncio.Task], timeout: float) -> bool:
        if not tasks:
            return True
        _, pending = await asyncio.wait(tasks, timeout=timeout)
        if not pending:
            return True
        for task in pending:
            task.cancel()
        # a cancelled step still closes its sessions before the delete opens its own; bounded, since its
        # cleanup (the parked container's `docker rm`) can hang on a wedged dockerd
        await asyncio.wait(pending, timeout=timeout)
        return False


# In-process like inflight_creates.
create_steps_after_reply = _CreateStepsAfterReplyRegistry()


class _CustomerCreateRegistry:
    """Customer creates this connector runs per executor, and what each filler create saw of them.

    A customer create is counted from before it waits for the executor's create lock, so a filler
    create holding that lock stands down at `docker run` instead of starting a container the
    customer's sweep would remove; if the lock lapsed (its 360 s TTL, Redis unreachable), the filler
    would start beside the renter after that sweep. A customer create can also start and finish
    between two of the filler's checks (a slow create_container, a queued Docker thread), so the
    executor also counts the customer creates that ended after reaching create_container, and a filler create remembers that count
    from its own start: one ended since then refuses the filler like one running now. Keyed by (miner
    hotkey, executor id): an executor id is unique only within its miner, and other executors are not
    affected. Read from the Docker thread too (_refuse_filler_during_customer_create), hence the lock,
    held for one update or read, never across an await.
    """

    def __init__(self) -> None:
        self._running_by_executor: Counter[tuple[str, str]] = Counter()
        # ponytail: never shrinks, one int per executor that had a customer create since the connector
        # started (bounded by the fleet); a filler's snapshot must outlive the customer create it missed.
        self._ended_by_executor: Counter[tuple[str, str]] = Counter()
        # keyed by the payload object, not the pod id: two creates of one pod can overlap (a retry)
        self._ended_seen_by_filler_create: dict[int, int] = {}
        # a customer request that failed before create_container (the miner left the executor out) touched
        # no host: it ends as no create, so a filler that started before it is not refused
        self._customer_create_reached_create_container: dict[int, bool] = {}
        self._lock = threading.Lock()

    @contextlib.contextmanager
    def track(self, payload: ContainerCreateRequest) -> Iterator[None]:
        executor = (payload.miner_hotkey, payload.executor_id)
        if payload.workload_kind == WorkloadKind.FILLER:
            with self._lock:
                self._ended_seen_by_filler_create[id(payload)] = self._ended_by_executor[executor]
            try:
                yield
            finally:
                with self._lock:
                    del self._ended_seen_by_filler_create[id(payload)]
            return
        if payload.workload_kind != WorkloadKind.CUSTOMER_RENTAL:
            yield
            return
        with self._lock:
            self._running_by_executor[executor] += 1
            self._customer_create_reached_create_container[id(payload)] = False
        try:
            yield
        finally:
            with self._lock:
                self._running_by_executor[executor] -= 1
                if self._customer_create_reached_create_container.pop(id(payload)):
                    self._ended_by_executor[executor] += 1
                if self._running_by_executor[executor] <= 0:
                    del self._running_by_executor[executor]

    def reached_create_container(self, payload: ContainerCreateRequest) -> None:
        with self._lock:
            if id(payload) in self._customer_create_reached_create_container:
                self._customer_create_reached_create_container[id(payload)] = True

    def is_running(self, miner_hotkey: str, executor_id: str) -> bool:
        with self._lock:
            return (miner_hotkey, executor_id) in self._running_by_executor

    def others_running(self, payload: ContainerCreateRequest) -> bool:
        """Another customer create than `payload`'s runs on its executor now."""
        with self._lock:
            running = self._running_by_executor[(payload.miner_hotkey, payload.executor_id)]
            return running - (id(payload) in self._customer_create_reached_create_container) > 0

    def ran_since_filler_started(self, filler: ContainerCreateRequest) -> bool:
        # a customer create on the filler's executor running now or ended since the filler's track();
        # one that started after it is running or ended. A filler never tracked: only a running one.
        executor = (filler.miner_hotkey, filler.executor_id)
        with self._lock:
            seen = self._ended_seen_by_filler_create.get(id(filler))
            return executor in self._running_by_executor or (
                seen is not None and seen != self._ended_by_executor[executor]
            )


# In-process like inflight_creates: both creates for one executor go through the connector of the
# validator that owns it.
customer_creates = _CustomerCreateRegistry()


def _is_filler_create_beside_customer_create(payload: ContainerCreateRequest) -> bool:
    return (
        payload.workload_kind == WorkloadKind.FILLER
        and customer_creates.ran_since_filler_started(payload)
    )


class _RentalEgressRulesMissing(ContainerCreateRefused):
    """The rental network's isolation rules were read back missing on the node: the container is never created, or
    an existing one never started; ``pod_running`` as on :class:`RentalEgressGuardRefused`. ``read`` is the
    confirmed read that found them missing."""

    pod_running = False
    read: dict | None = None


# a pre-start guard's own refusal: refused, or a capable executor's rules read back missing; the pod is never started
_GUARD_REFUSALS = (RentalEgressGuardRefused, _RentalEgressRulesMissing)


# DAH-6855: rental probe creates (pod ids) inside the rental_egress step; one left here when the probe's deadline cut
# the create stalled there, on a step whose verdict is the rental egress guard's, not the container start's
_PROBE_CREATES_IN_RENTAL_EGRESS: set[str] = set()


def probe_create_was_in_rental_egress(pod_id: str) -> bool:
    """Whether the rental probe's create for `pod_id` was still in the rental_egress step; forgets it either way."""
    try:
        _PROBE_CREATES_IN_RENTAL_EGRESS.remove(pod_id)
    except KeyError:
        return False
    return True


async def executor_rental_egress_apply(
    executor_info: ExecutorSSHInfo, miner_hotkey: str
) -> Callable[[], Awaitable[bool]] | None:
    """DAH-6855: the executor's own signed apply when it writes the rental egress rules itself (its /version, or its
    last readable one, says so), for a start's pre-start guard to call and then only read back; None for an older
    executor, whose rules the validator writes. For the starts with no keypair of their own: a restart, an edit's undo,
    a parked pod's recovery, a stale mount's recovery and a GPU reset (signed with this validator's hotkey, as every
    other request to it)."""
    timeouts = dict(
        connect_timeout_s=settings.LOCAL_VERIFY_CONNECT_TIMEOUT_SECONDS,
    )
    if not await applies_rental_egress(ExecutorApiClient(None, **timeouts), executor_info):
        return None
    client = ExecutorApiClient(settings.get_bittensor_wallet().get_hotkey(), **timeouts)
    return partial(client.apply_rental_egress, executor_info, miner_hotkey)


async def require_rental_egress_rules(
    connect_ssh: Callable[[], AbstractAsyncContextManager[asyncssh.SSHClientConnection]],
    executor_info: ExecutorSSHInfo,
    keypair,
    miner_hotkey: str,
    *,
    edit: bool = False,
) -> Callable[[], Awaitable[bool]] | None:
    """DAH-6855: no rental is placed on a host whose rental bridges lack the rental egress rules. On an executor that
    writes the rules itself, the create has the executor write them now (synchronously) and reads them back once for
    every rental bridge the host has (the template, every pod's own, a legacy pod's): a read that finds any missing
    refuses the create before anything on the node changes. On an older executor the validator writes them on the same
    connection, then reads them back the same way. A read that cannot run proceeds (fail-open, as the guard) only after
    a write that answered as applied, and never for an edit: its pod is parked next, and only a read-back can start it
    again, so an unread host refuses before the running pod is touched. The pod's own bridge is made and guarded right before its start
    (``_guard_pod_network_before_start``), which binds the container to it by ID. Returns the executor's own apply when
    it writes the rules, for that pre-start guard to call then read back; None for an older executor, whose rules the
    guard writes."""
    client = ExecutorApiClient(
        keypair,
        connect_timeout_s=settings.LOCAL_VERIFY_CONNECT_TIMEOUT_SECONDS,
    )
    executor_apply = None
    applied = False
    if await applies_rental_egress(client, executor_info):
        executor_apply = partial(client.apply_rental_egress, executor_info, miner_hotkey)
        applied = await executor_apply()  # False: a timeout or a non-200 answer, so not applied

    # one connection of its own for the whole read, not one per command (each dial and key exchange cost the create
    # about a second, five times over): an unanswered read still never holds the session the create and its cleanup
    # go on with (MaxSessions=1), as the dial and every command keep their own deadline and the connection is aborted
    bound = HELPER_TIMEOUT_SECONDS + _OWN_SSH_CONNECTION_MARGIN_SEC
    own_ssh = None

    async def run(command: str):
        async with asyncio.timeout(bound):
            result = await own_ssh.run(_host_bounded_command(command, HELPER_TIMEOUT_SECONDS))
            # sshd frees a closed session only on its next loop turn, so on a MaxSessions=1 host the next command's
            # session, opened at once, is refused ("no more sessions"); a request it answers after that turn orders it
            await own_ssh._make_global_request(b"keepalive@openssh.com")
            return result

    try:
        async with contextlib.AsyncExitStack() as stack:
            async with asyncio.timeout(bound):
                own_ssh = await stack.enter_async_context(connect_ssh())
            try:
                if executor_apply is None:  # an older executor: the validator writes them here, before anything changes
                    applied = (await apply_rules(run))[1] is None
                found, error = await verify_rules(run)
            finally:
                own_ssh.abort()  # read or not, nothing more runs on it: no close to wait on
    except Exception as exc:  # noqa: BLE001 - an unanswered or failed read is an unread one, as a read error
        if not applied or edit:  # unread, not a confirmed miss: the guard's refusal, which holds the node
            raise RentalEgressGuardRefused(f"rental egress rules not read: {exc!r}") from exc
        logger.warning("rental egress read did not complete, the create proceeds: %r", exc)
        return executor_apply
    # a boot copy not in place is a miss too, as the pre-start read-back would refuse it; the first confirmed miss
    # refuses, with no second write and read here (the pre-start guard is the one place that writes and reads back)
    if error is None and found is not None and (
        found["missing"] or [b for b in found.get("boot", []) if b != NO_BOOT_UNIT]
    ):
        missing = _RentalEgressRulesMissing(f"rental egress rules missing after the write: {found!r}")
        missing.read = found
        raise missing
    if error is not None and (not applied or edit):
        raise RentalEgressGuardRefused(f"rental egress rules not read: {error}")
    return executor_apply


def _refuse_start_after_delete(payload: ContainerCreateRequest) -> None:
    """In the Docker thread, right before the start: a delete that overtook dockerd's create leaves the container
    unstarted for the create's own removal. The executor is named: the thread does not carry the create's context."""
    if inflight_creates.is_cancelled(payload.pod_id, executor_key(payload)):
        raise _CreateCancelledByDelete(f"delete for pod {payload.pod_id} arrived before its container started")


def _refuse_filler_during_customer_create(payload: ContainerCreateRequest) -> None:
    """Stop a filler create while this connector runs, or since the filler's start ran, a customer
    create on the same executor."""
    if _is_filler_create_beside_customer_create(payload):
        raise _FillerRefusedForCustomerCreate(
            f"a customer create is running on executor {payload.executor_id}; filler {payload.pod_id} not started"
        )


def _refuse_filler_beside_unlisted_pod(payload: ContainerCreateRequest, container_names: Iterable[str]) -> None:
    """Stop a filler create on a host with a `pod_*` its active_container_names do not name.

    The backend builds that list when it sends the filler, so an unlisted pod is a customer's that came
    after it (a late or retried send, a lapsed create lock, a second connector), or one of an ended
    rental. Running or exited alike: the filler does not remove it and is not started beside it. A pod
    created after the last listing, before `start`, is not seen here: that window is the customer
    side's to close. The validator's stale-container reaper removes a pod the backend no longer
    lists. Refused like #1518 (no strike).
    """
    if payload.workload_kind != WorkloadKind.FILLER:
        return
    listed = set(payload.active_container_names or [])
    listed |= {f"{name}{suffix}" for name in listed for suffix in PARKED_SUFFIXES}
    unlisted = sorted({name for name in container_names if name.startswith(POD_CONTAINER_PREFIX)} - listed)
    if unlisted:
        raise _FillerRefusedBesideUnlistedPod(
            f"pod containers the filler was not told of are on executor {payload.executor_id}: "
            f"{', '.join(unlisted)}; filler {payload.pod_id} not started"
        )


class _OwnSweepRegistry:
    """Container IDs this validator sent `docker rm` for in a create's stale sweep (clean_existing_containers)
    or in a customer create's filler removal at SSH connect (remove_fillers_at_ssh_connect).

    A customer's create removes every `filler_*` on the node, including a filler whose own create is
    still bootstrapping. That create then finds its container gone; the validator removed it, so it is
    not a node kill. One rule: an ID is ours from the moment its `rm` is handed to SSH, whatever the
    `rm` answers or a later listing shows (an `rm` can finish after its answer is lost or a listing is
    read). Only an SSH channel that never opened proves the `rm` was not sent, and only that takes the
    ID back (_MarkOwnRemovalsOnSubmit). The sweep removes by full ID, so a retry's new container under
    the same name is never one of them.

    Each `rm` marks under its own token, and taking an ID back drops only that token: two sweeps can
    target one filler, and one sweep's unsent `rm` must not undo the other's sent one. An ID is ours
    while any token remains.
    """

    # Only a create still bootstrapping reads an ID, minutes after its sweep: the cap only bounds memory.
    MAX_IDS = 10_000

    def __init__(self) -> None:
        self._ids: dict[str, set[object]] = {}

    def mark(self, container_ids: Iterable[str], token: object = None) -> None:
        for container_id in container_ids:
            tokens = self._ids.pop(container_id, set())
            tokens.add(token)
            self._ids[container_id] = tokens
        while len(self._ids) > self.MAX_IDS:
            del self._ids[next(iter(self._ids))]

    def unmark(self, container_ids: Iterable[str], token: object = None) -> None:
        for container_id in container_ids:
            tokens = self._ids.get(container_id)
            if tokens is None:
                continue
            tokens.discard(token)
            if not tokens:
                del self._ids[container_id]

    def sent_rm_for(self, container_id: str | None) -> bool:
        return bool(container_id) and container_id in self._ids

    def clear(self) -> None:
        self._ids.clear()


own_sweep_removals = _OwnSweepRegistry()
# DAH-5012: filler IDs whose rm timed out in a customer create while every process of theirs was killed and
# exiting; dockerd finishes that removal, so the running check after `docker run` does not rm them again.
# shortcut: a plain set, only rare stuck removals are added; prune it if that ever stops being rare
fillers_exiting_after_kill: set[str] = set()
# DAH-8174: the fillers this create let exit after the kill, each with its cleanup deadline: an exiting filler
# still holds the GPU, so the rental-start power read waits for it to leave the listing first
_exiting_fillers_of_create: contextvars.ContextVar[dict[str, float] | None] = contextvars.ContextVar(
    "_exiting_fillers_of_create", default=None
)


def _kill_and_read_filler_processes_command(container_ids: list[str]) -> str:
    """DAH-5012: SIGKILL every host process whose cgroup names one of ``container_ids``, wait a second,
    then print `PROC<TAB>id<TAB>pid<TAB>state<TAB>flags<TAB>wchan` and `STACK<TAB>pid<TAB>kernel stack` per process
    still there, then the host's Dirty/Writeback. `HOSTPID` first when dockerd is visible: without the host's
    pid namespace no process line proves anything."""
    ids = " ".join(shlex.quote(container_id) for container_id in container_ids)
    return (
        "pgrep -x dockerd >/dev/null 2>&1 && echo HOSTPID; "
        f"pairs=$(for id in {ids}; do grep -l -- \"$id\" /proc/[0-9]*/cgroup 2>/dev/null | "
        "while read -r f; do p=${f#/proc/}; echo \"$id ${p%/cgroup}\"; done; done); "
        "echo \"$pairs\" | while read -r id p; do [ -n \"$p\" ] && kill -KILL \"$p\" 2>/dev/null; done; "
        "sleep 1; "
        "echo \"$pairs\" | while read -r id p; do [ -n \"$p\" ] || continue; "
        "s=$(sed 's/^.*) //' /proc/$p/stat 2>/dev/null); [ -n \"$s\" ] || continue; set -- $s; "
        "printf 'PROC\\t%s\\t%s\\t%s\\t%s\\t%s\\n' \"$id\" \"$p\" \"$1\" \"$7\" \"$(cat /proc/$p/wchan 2>/dev/null)\"; "
        "printf 'STACK\\t%s\\t%s\\n' \"$p\" \"$(tr '\\n' '|' < /proc/$p/stack 2>/dev/null)\"; done; "
        # a dockerd umount waiting on writeback of a huge dirty page cache shows here (Mikhail, 21 Oct B300)
        "grep -E '^(Dirty|Writeback):' /proc/meminfo"
    )


class StuckFillerProcess(NamedTuple):
    container_id: str
    pid: str
    state: str
    flags: int
    wchan: str

    @property
    def exiting(self) -> bool:
        return self.state in ("Z", "X", "x") or bool(self.flags & _PF_EXITING)


def _parse_stuck_filler_processes(stdout: str) -> tuple[bool, list[StuckFillerProcess]]:
    """(dockerd visible, the processes still there) from _kill_and_read_filler_processes_command."""
    host_pid_view = False
    processes = []
    for line in stdout.splitlines():
        if line == "HOSTPID":
            host_pid_view = True
            continue
        fields = line.split("\t")
        if len(fields) == 6 and fields[0] == "PROC" and fields[4].isdigit():
            processes.append(StuckFillerProcess(fields[1], fields[2], fields[3], int(fields[4]), fields[5]))
    return host_pid_view, processes


class _MarkOwnRemovalsOnSubmit:
    """The SSH client a sweep's `docker rm` is run through: its IDs are marked as ours just before each
    attempt is sent. A channel that never opened (asyncssh.ChannelOpenError) sent nothing; this `rm`'s
    marks are taken back then, unless an earlier attempt got a channel (its outcome is unknown). The marks
    are this `rm`'s own token, so another sweep's mark on the same ID stays."""

    def __init__(self, ssh_client: asyncssh.SSHClientConnection, container_ids: list[str]) -> None:
        self._ssh_client = ssh_client
        self._ids = container_ids
        self._token = object()
        self._channel_opened = False

    async def run(self, command: str, **kwargs: Any) -> Any:
        own_sweep_removals.mark(self._ids, self._token)
        try:
            result = await self._ssh_client.run(command, **kwargs)
        except asyncssh.ChannelOpenError:
            if not self._channel_opened:
                own_sweep_removals.unmark(self._ids, self._token)
            raise
        except BaseException:
            self._channel_opened = True
            raise
        self._channel_opened = True
        return result


class _PendingDeletionRegistry:
    """Pods whose last delete answered DeletionInProgress and has not completed since.

    DAH-3467 (review): the backend re-asks a delete that answered DeletionInProgress (the container
    still removing after the read timeout). The re-ask finds the container already absent ("No such
    container"), which is not the inspect-confirmed path, so without this marker a "volume is in use"
    on the volume remove would get the one best-effort attempt and the pod would close over a volume
    dockerd was about to release. A pod marked here keeps its volume cleanup on the retried path until
    a delete for it completes.

    Entries expire after PENDING_DELETION_TTL_SECONDS (review round 4): a delete the backend gave up
    on, or a probe pod's, is never re-asked, and without the expiry every such pod id stayed for the
    life of the process. Expired entries are dropped on the next ``mark`` or ``is_pending``.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._marked_at: dict[str, float] = {}

    def _evict_expired(self) -> None:
        cutoff = self._clock() - PENDING_DELETION_TTL_SECONDS
        for pod_id in [pod_id for pod_id, at in self._marked_at.items() if at < cutoff]:
            del self._marked_at[pod_id]

    def mark(self, pod_id: str) -> None:
        self._evict_expired()
        self._marked_at[pod_id] = self._clock()

    def is_pending(self, pod_id: str) -> bool:
        self._evict_expired()
        return pod_id in self._marked_at

    def clear(self, pod_id: str) -> None:
        self._marked_at.pop(pod_id, None)

    def __len__(self) -> int:
        self._evict_expired()
        return len(self._marked_at)


# DAH-4663 (review): how long a delete waits for a renter's GPU operation on the same pod before it answers
# DeletionInProgress (the backend re-asks); the operation itself ends by its deadline, so a delete always gets through
POD_GPU_OPERATION_DELETE_WAIT_SECONDS = 120
# the longest a renter's clock lock holds the pod; a GPU reset has none, so its container restart is never cut off
POD_GPU_OPERATION_DEADLINE_SECONDS = 600
# a pod GPU operation's SSH connect, dial (lookup included) through login: asyncssh's own login limit, so a dead address
# no longer waits on the kernel's SYN retries before that limit starts
POD_GPU_SSH_CONNECT_TIMEOUT_SECONDS = 120.0


class _PodGpuOperationLocks:
    """One lock per pod on one executor shared by a renter's GPU operations (reset, clock lock), the pod's delete and the clock
    reset before its (re)create.

    The pending-pod check and its mark are separate steps, and a delete takes no mark, so a clock lock and a
    delete could both run: a -lgc finishing after the delete's clock reset left the GPUs locked with no record
    to undo it. A GPU operation now declines while the lock is held; a delete waits for it, so its clock reset
    runs after any -lgc. In-process like inflight_creates: one validator process owns the executor.
    """

    def __init__(self) -> None:
        self._locks: dict[tuple[str, ExecutorKey], asyncio.Lock] = {}
        self._holders: dict[tuple[str, ExecutorKey], int] = {}
        # pods some caller waited for while the lock was held, until their last holder leaves
        self._waited: set[tuple[str, ExecutorKey]] = set()

    @contextlib.asynccontextmanager
    async def hold(self, pod_id: str, executor: ExecutorKey, wait: float):
        """Yields whether the lock was taken. wait=0: take it only if free, with no await in between.

        DAH-6540 (review): per executor, so a delete on the node a moved pod left never waits for its GPU work on
        the new node."""
        key = (pod_id, executor)
        lock = self._locks.setdefault(key, asyncio.Lock())
        self._holders[key] = self._holders.get(key, 0) + 1
        acquired = False
        try:
            if wait == 0:
                acquired = not lock.locked() and await lock.acquire()
            else:
                if lock.locked():
                    self._waited.add(key)
                try:
                    acquired = await asyncio.wait_for(lock.acquire(), wait)
                except TimeoutError:
                    acquired = False
            yield acquired
        finally:
            if acquired:
                lock.release()
            self._holders[key] -= 1
            if not self._holders[key]:
                del self._holders[key], self._locks[key]
                self._waited.discard(key)

    def waited_on(self, pod_id: str, executor: ExecutorKey) -> bool:
        """True once another caller waited for the held lock (a delete, or a create's clock reset), also after its
        own wait timed out: the holder polls, and a waiter that came and went between two reads still counts."""
        return (pod_id, executor) in self._waited


pod_gpu_operation_locks = _PodGpuOperationLocks()

# In-process like inflight_creates: the backend re-asks the validator that owns the executor. A
# validator restart forgets the marker, and the re-ask then runs the plain best-effort volume remove.
pending_deletions = _PendingDeletionRegistry()

# How long a delete waits for the create it just cancelled. The create reads the flag at its next
# checkpoint, and the only checkpoint gap that can orphan a container is the short one before
# `docker run` — a pull-length wait would hold the customer's delete for nothing.
CANCELLED_CREATE_ABORT_TIMEOUT_SECONDS = 30.0


def _is_missing_docker_container_error(exc: Exception, container_name: str) -> bool:
    return any(reports_missing_container(text, container_name) for text in _exception_texts(exc))


def _is_docker_container_removal_in_progress_error(exc: Exception) -> bool:
    return any(
        all(phrase in text.lower() for phrase in _DOCKER_REMOVAL_IN_PROGRESS_PHRASES)
        for text in _exception_texts(exc)
    )


def _is_docker_read_timeout_error(exc: Exception) -> bool:
    # requests.ReadTimeout / urllib3.ReadTimeoutError, wrapped by RentalDockerOperationError. Only a
    # READ timeout: the request reached dockerd and no reply came back. A connect timeout ("Connection
    # to ... timed out") never reached it and stays a failure.
    cause: BaseException | None = exc
    while cause is not None:
        if cause.__class__.__name__ in _DOCKER_READ_TIMEOUT_EXCEPTION_NAMES:
            return True
        cause = cause.__cause__
    return any(_DOCKER_READ_TIMEOUT_PHRASE in text.lower() for text in _exception_texts(exc))


def _is_docker_volume_in_use_error(exc: Exception) -> bool:
    # dockerd's 409 on `volume rm`: 'remove <name>: volume is in use - [<container id>]'
    return any(_DOCKER_VOLUME_IN_USE_PHRASE in text.lower() for text in _exception_texts(exc))


def _is_docker_could_not_kill_error(exc: Exception) -> bool:
    return any(
        all(phrase in text.lower() for phrase in _DOCKER_COULD_NOT_KILL_PHRASES)
        for text in _exception_texts(exc)
    )


def _is_stale_vloopback_mountpoint_error(error_text: str) -> bool:
    # Takes raw text so it serves both sources: a create-time exception, and the State.Error of a
    # container the host already tried to auto-restart.
    return all(phrase in error_text for phrase in _VLOOPBACK_MOUNT_ERROR_PHRASES)


# a half-started pod's stop, retried until Docker reports it stopped
_HALF_STARTED_STOP_ATTEMPTS = 3
_HALF_STARTED_STOP_RETRY_SEC = 2
# a pod that refused stop and kill is retried in the background this soon, before the next cycle's check (F-31)
_HALF_STARTED_STOP_LATER_DELAYS_SEC = (10, 20, 30)
# executor:pod:container -> that background retry, cancelled by a start that mounted that same container
_HALF_STARTED_STOP_LATER: dict[str, asyncio.Task] = {}


def _half_started_stop_slot(executor_info: ExecutorSSHInfo, pod_id: str) -> str:
    return f"{executor_info.uuid}:{pod_id}"


# job_batch_id -> the cycle's one read of the executors with a pending half-started stop (the last few cycles: the
# wave and the express lane's runs overlap)
_HALF_STARTED_STOP_EXECUTORS_READS: dict[str, asyncio.Future] = {}
_HALF_STARTED_STOP_EXECUTORS_READS_KEPT = 4
# this process's one backfill of the pending set from the indexes (records an earlier release wrote without a set
# entry); redone only after a failure
_HALF_STARTED_STOP_BACKFILL: asyncio.Future | None = None


def _half_started_stop_field(pod_id: str, container_id: str) -> str:
    """One record (and one background retry) per container: a start of another container of the pod neither ends nor
    replaces it."""
    return f"{pod_id}:{container_id}"


def half_started_stop_retry(executor_uuid: str, pod_id: str) -> asyncio.Task | None:
    """The pod's newest background stop retry, still running: it reconnects with the key of the request that started
    it."""
    prefix = f"{executor_uuid}:{pod_id}:"
    return next((task for slot, task in reversed(_HALF_STARTED_STOP_LATER.items()) if slot.startswith(prefix)), None)


# bounds the host-side mount read of a half-started pod before its stop is decided
_ENCRYPTED_MOUNT_PROBE_TIMEOUT_SEC = 30
# the fenced stop: pause, re-read, kill and up to 10 s for Docker to report it stopped
_FENCED_STOP_TIMEOUT_SEC = 60

# retries whose caller was cancelled, kept referenced until their stop is done
_HALF_STARTED_STOPS_IN_FLIGHT: set[asyncio.Task] = set()


def _encrypted_mount_probe(container_id: str, plaintext_path: str) -> str:
    """Host-side read of the container's mount table (kernel-written, nothing run inside the renter's container): exit 0
    when it holds its own /lium-cipher gocryptfs mount at the recorded path, 2 when it has no encrypted volume (no
    /lium-cipher in its mount table, e.g. a plain local volume at that path), 1 for an encrypted volume without that
    mount, anything else unknown. With no recorded path a gocryptfs mount is unknown (3): its destination cannot be
    checked."""
    check = (
        f"awk -v target={shlex.quote(plaintext_path)} -v source={_LIUM_CIPHER_MOUNT} "
        "'$1 == source && $3 == \"fuse.gocryptfs\" {g=1; if ($2 == target) t=1} $2 == source {c=1} "
        "END {exit t ? 0 : (target == \"\" && g ? 3 : (c ? 1 : 2))}' /dev/stdin"
    )
    return (
        f"p=$(/usr/bin/docker inspect -f '{{{{.State.Pid}}}}' {shlex.quote(container_id)}) || exit 3; "
        '[ "$p" -gt 0 ] 2>/dev/null || exit 1; '
        'm=$(cat "/proc/$p/mounts") || exit 3; '
        f"printf '%s\\n' \"$m\" | {check}"
    )


def _pod_start_fence_lock(pod_id: str) -> str:
    """The host-side lock file every start/remount of the pod holds shared and its pending stop's fence and the layer
    helper (miner_jobs/pod_layer_swap.py) take exclusively: exclusion on the host itself, so it holds whether or not
    either side reached Redis, and between two executor containers on one host."""
    return shlex.quote(f"/proc/1/root/run/lock/lium-pod-start.{pod_id}")


def _pod_start_fence_hold_command(pod_id: str) -> str:
    """Held for a whole start/remount (the process lives until the SSH session closes, a dead validator's included):
    prints "held" once the shared lock is taken, "none" on a host without flock or the lock dir, where the fence
    stops nothing (exit 3) either and so no start is let in. "unfinished": a kept-layer recreate was cut off
    (DAH-8672); the lock is not kept, so the caller can finish it and take the lock again."""
    return (
        f"l={_pod_start_fence_lock(pod_id)}; "
        'if command -v flock >/dev/null 2>&1 && touch "$l" 2>/dev/null; then '
        f'exec 9>>"$l"; flock -s -w {_FENCED_STOP_TIMEOUT_SEC + 10} 9 || exit 1; '
        f'if [ -n "$({journal_check_command(pod_id)})" ]; then echo unfinished; exit 0; fi; echo held; '
        "else echo none; fi; exec cat >/dev/null"
    )


def _fenced_stop_command(
    pod_id: str, container_id: str, started_at: str, plaintext_path: str, expected_mount: int
) -> str:
    """One host-side command that stops a pending half-started run only if it is still the run the retry read. It
    first takes the pod's host start lock exclusively without waiting (_pod_start_fence_hold_command): every start
    and remount holds it shared from before its `docker start` until its remount or its own stop is done, whether or
    not it got the Redis pod lock, so a start in progress fails the fence. The container is then paused (a frozen
    container takes no `docker start` or `docker exec`), its StartedAt and mount table re-read, and it is killed only
    when both still match; otherwise it is unpaused.
    Exit 0: stopped (or not running); 4: a start is in progress or landed since the read; 10: now holds its encrypted
    mount; anything else: not proven, nothing stopped."""
    running = '"{{.State.Running}}"'
    return (
        f"l={_pod_start_fence_lock(pod_id)}; "
        'command -v flock >/dev/null 2>&1 && touch "$l" 2>/dev/null || exit 3; '
        'exec 9>>"$l"; flock -n -x 9 || exit 4; '
        f"d=/usr/bin/docker; id={shlex.quote(container_id)}; "
        # a pause fails on a stopped container: not running is nothing to stop, unreadable is unknown
        f'$d pause "$id" >/dev/null 2>&1 || {{ r=$($d inspect -f {running} "$id") || exit 3; '
        '[ "$r" = false ] && exit 0; exit 3; }; '
        # the host timeout's TERM must unpause too, not leave the pod frozen
        "trap '$d unpause \"$id\" >/dev/null 2>&1' EXIT; trap 'exit 3' HUP INT TERM; "
        's=$($d inspect -f "{{.State.StartedAt}}" "$id") || exit 3; '
        f'[ "$s" = {shlex.quote(started_at)} ] || exit 4; '
        f"( {_encrypted_mount_probe(container_id, plaintext_path)} ); c=$?; "
        '[ "$c" = 0 ] && exit 10; '
        f'[ "$c" = {expected_mount} ] || exit 3; '
        '$d kill "$id" >/dev/null || exit 3; '
        # the SIGKILL lands on thaw: the trap unpauses unless Docker already reports it stopped
        f'for i in 1 2 3 4 5 6 7 8 9 10; do [ "$($d inspect -f {running} "$id")" = false ] && {{ trap - EXIT; exit 0; }}; '
        "sleep 1; done; exit 3"
    )


async def _cleanup_to_completion(cleanup: Awaitable[Any]) -> Any:
    """Await recovery cleanup that a cancellation (the recovery deadline) must not cut short: a
    cancel waits for the cleanup to finish and then propagates."""
    task = asyncio.ensure_future(cleanup)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError
    return task.result()


# the recovery mark's write; past it, the stopped pod is parked instead
_STOPPED_BY_RECOVERY_MARK_TIMEOUT_SEC = 5
# a mark whose delete failed is retried until it lands, backing off from the first interval to the cap: left set, it
# would later restart a pod the provider stopped on purpose (a validator restart drops the retry; the rented-machine
# check clears a leftover mark on a pod it sees running)
_STOPPED_BY_RECOVERY_CLEAR_RETRY_SEC = 30
_STOPPED_BY_RECOVERY_CLEAR_RETRY_MAX_SEC = 300
# a failed stop mark's first retry comes at once: until it lands, a validator restart loses the attribution
_STOPPED_BY_RECOVERY_WRITE_RETRY_SEC = 1
# pod_id -> its pending retry, cancelled by the pod's next mark write so it never deletes a later recovery's mark
_RECOVERY_MARK_CLEANUPS: dict[str, asyncio.Task] = {}
# pods this process parked as <name>__stopped because the stop's mark could not be written: the trusted half of
# that attribution, since a container name on the provider's daemon is forgeable (lio#1827 review). Written through
# to the validator DB and loaded from it on first use, so a validator restart before Redis is back keeps it (F-26);
# the mark itself is still retried in the background until it lands.
_UNMARKED_RECOVERY_STOPS: set[str] = set()
_UNMARKED_RECOVERY_STOPS_LOADED = False
# dropped while no load had landed yet: a load whose read predates the drop skips them
_UNMARKED_RECOVERY_STOPS_DROPPED_UNLOADED: set[str] = set()
_unmarked_recovery_stop_dao = UnmarkedRecoveryStopDao()
# each DB read or write of that record; past it the in-process record stands alone
_UNMARKED_RECOVERY_STOP_DB_TIMEOUT_SEC = 5
# pod_id -> outcome of its last unmounted-pod stop, popped by the rented-machine check: only a confirmed stop defers
_UNMOUNTED_STOP_OUTCOMES: dict[str, str] = {}


def _cancel_recovery_mark_cleanup(pod_id: str) -> None:
    task = _RECOVERY_MARK_CLEANUPS.pop(pod_id, None)
    if task:
        task.cancel()


async def _cancel_recovery_mark_cleanup_and_wait(pod_id: str) -> None:
    # awaited, so a retry's Redis write already under way ends before the caller reads or deletes the mark (F-28)
    task = _RECOVERY_MARK_CLEANUPS.pop(pod_id, None)
    if task:
        task.cancel()
        await asyncio.wait([task])


async def _unmarked_recovery_stop_db(operation: Awaitable, pod_id: str):
    """The operation's result (a write's True), or None when it failed or timed out."""
    try:
        return await asyncio.wait_for(operation, timeout=_UNMARKED_RECOVERY_STOP_DB_TIMEOUT_SEC)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.error(
            _m("POD_UNMARKED_RECOVERY_STOP_DB_FAILED", extra=get_extra_info({"pod_id": pod_id, "error": repr(exc)}))
        )
        return None


async def _load_unmarked_recovery_stops() -> None:
    global _UNMARKED_RECOVERY_STOPS_LOADED
    if _UNMARKED_RECOVERY_STOPS_LOADED:
        return
    stored = await _unmarked_recovery_stop_db(_unmarked_recovery_stop_dao.all_pod_ids(), "")
    # a read older than a load that already landed, or than a drop made since, must not bring a retired record back
    if stored is not None and not _UNMARKED_RECOVERY_STOPS_LOADED:
        _UNMARKED_RECOVERY_STOPS.update(stored - _UNMARKED_RECOVERY_STOPS_DROPPED_UNLOADED)
        _UNMARKED_RECOVERY_STOPS_DROPPED_UNLOADED.clear()
        _UNMARKED_RECOVERY_STOPS_LOADED = True


async def _record_unmarked_recovery_stop(pod_id: str) -> bool:
    """True once the record is in the validator DB (F-31)."""
    if not await _unmarked_recovery_stop_db(_unmarked_recovery_stop_dao.add(pod_id), pod_id):
        return False
    _UNMARKED_RECOVERY_STOPS_DROPPED_UNLOADED.discard(pod_id)
    _UNMARKED_RECOVERY_STOPS.add(pod_id)
    return True


async def _drop_unmarked_recovery_stop(pod_id: str) -> None:
    if pod_id not in _UNMARKED_RECOVERY_STOPS:
        await _load_unmarked_recovery_stops()
        # unloaded, the DB may still hold it
        if _UNMARKED_RECOVERY_STOPS_LOADED and pod_id not in _UNMARKED_RECOVERY_STOPS:
            return
    # kept until the delete lands, so the pod stays pending and its next healthy check retries the delete
    if await _unmarked_recovery_stop_db(_unmarked_recovery_stop_dao.remove(pod_id), pod_id):
        _UNMARKED_RECOVERY_STOPS.discard(pod_id)
        if not _UNMARKED_RECOVERY_STOPS_LOADED:
            _UNMARKED_RECOVERY_STOPS_DROPPED_UNLOADED.add(pod_id)


async def _unmarked_recovery_stop_known(pod_id: str) -> bool:
    await _load_unmarked_recovery_stops()
    return pod_id in _UNMARKED_RECOVERY_STOPS


async def recovery_parked(pod_id: str) -> bool | None:
    """Whether this validator parked the pod as <name>__stopped; None while its record cannot be read."""
    if await _unmarked_recovery_stop_known(pod_id):
        return True
    return False if _UNMARKED_RECOVERY_STOPS_LOADED else None


# failed-bootstrap diagnostics in flight, held so they are not collected before they log
_BOOTSTRAP_DIAGNOSTICS: set[asyncio.Task] = set()


def _retry_recovery_mark_in_background(
    pod_id: str, attempt: Callable[[], Awaitable[bool]], failed_event: str, first_delay: float | None = None
) -> None:
    """Retry a mark write or delete until it lands, backing off to the cap; replaces the pod's pending retry."""

    async def retry() -> None:
        delay = _STOPPED_BY_RECOVERY_CLEAR_RETRY_SEC if first_delay is None else first_delay
        while True:
            await asyncio.sleep(delay)
            if await attempt():
                return
            logger.error(_m(failed_event, extra=get_extra_info({"pod_id": pod_id})))
            delay = min(delay * 2, _STOPPED_BY_RECOVERY_CLEAR_RETRY_MAX_SEC)

    _cancel_recovery_mark_cleanup(pod_id)
    task = asyncio.create_task(retry())
    _RECOVERY_MARK_CLEANUPS[pod_id] = task
    task.add_done_callback(
        lambda done: _RECOVERY_MARK_CLEANUPS.get(pod_id) is done and _RECOVERY_MARK_CLEANUPS.pop(pod_id)
    )


def _is_reserved_vloopback_volume(volume_name: str, driver: str) -> bool:
    # an anonymous (64-hex) vloopback volume is a pod's sparse DinD /var/lib/docker: like the pod's
    # writable layer it reserves nothing, df already counts what it wrote
    return (
        _is_vloopback_driver(driver)
        and _is_safe_docker_volume_name(volume_name)
        and not _ANONYMOUS_VOLUME_NAME_RE.fullmatch(volume_name)
    )


# ticket-0729: after a dockerd/containerd restart the old shim still holds the task, and every
# start of the (exited) container fails with this until the shim is gone.
_ORPHANED_TASK_ERROR_RE = re.compile(r"AlreadyExists: task ([0-9a-f]{64}): already exists")


def _orphaned_task_id(error_text: str) -> str | None:
    match = _ORPHANED_TASK_ERROR_RE.search(error_text)
    return match.group(1) if match else None


def _is_stale_container_cgroup_error(error_text: str) -> bool:
    # `docker start` after a host dockerd restart: runc cannot join the old run's leftover cgroup
    return "cgroup.procs" in error_text and "device or resource busy" in error_text


def _is_safe_docker_volume_name(volume_name: str) -> bool:
    return bool(_DOCKER_VOLUME_NAME_RE.fullmatch(volume_name))


def _quote_safe_docker_volume_name(volume_name: str, *, field_name: str) -> str:
    if not _is_safe_docker_volume_name(volume_name):
        raise ValueError(f"Unsafe Docker volume name for {field_name}: {volume_name!r}")
    return shlex.quote(volume_name)


def _validate_cache_volume(cache_volume: CacheVolume) -> None:
    # raise ValueError on an unsafe FILLER cache volume. These mounts come from the backend, but a
    # `/`-prefixed source would be a HOST bind-mount and a `:` would corrupt the `src:target:rw` bind
    # spec — the name regex is the only guard, so validate defensively before it reaches the SDK.
    name = cache_volume.name
    if not _is_safe_docker_volume_name(name):
        raise ValueError(f"Unsafe cache volume name: {name!r}")
    # `volume_` marks the ephemeral run volumes every GC path deletes (clean_existing_containers,
    # clean_stale_vloopback_volumes); a persistent cache volume must never wear that prefix.
    if name.startswith("volume_"):
        raise ValueError(f"Cache volume name must not use the ephemeral 'volume_' prefix: {name!r}")
    target = cache_volume.target
    if not target.startswith("/") or target == "/" or ":" in target or ".." in target.split("/"):
        raise ValueError(f"Unsafe cache volume target: {target!r}")


def _build_cache_volume_mounts(payload: ContainerCreateRequest, occupied_targets: set[str]) -> list[VolumeMount]:
    # Persistent named cache volumes for a FILLER container (DPHN model/runtime cache). Empty for any
    # non-FILLER workload even when the field is set — a customer rental must never receive these
    # mounts. A cache entry whose target collides with an already-mounted path (the run's own volume or
    # /mnt) is skipped, since dockerd rejects a duplicate mount target and would fail the whole create.
    if payload.workload_kind != WorkloadKind.FILLER or not payload.cache_volumes:
        return []
    mounts: list[VolumeMount] = []
    for cache_volume in payload.cache_volumes:
        _validate_cache_volume(cache_volume)
        if cache_volume.target in occupied_targets:
            # Silent here would mean every start re-downloads into the ephemeral volume while the
            # named cache sits unmounted and unswept — indistinguishable from a working cache.
            logger.warning(
                _m(
                    "Cache volume skipped: its target is already mounted",
                    extra=get_extra_info({"volume": cache_volume.name, "target": cache_volume.target}),
                )
            )
            continue
        occupied_targets.add(cache_volume.target)
        mounts.append(VolumeMount(source=cache_volume.name, target=cache_volume.target))
    return mounts


def _wants_quote_socket(payload: ContainerCreateRequest, *, in_cvm: bool) -> bool:
    # customer rentals on a dstack CVM guest; a FILLER (DPHN/PEARL) has no attestation use and a
    # bare-metal node has no guest agent to broker
    return in_cvm and payload.workload_kind == WorkloadKind.CUSTOMER_RENTAL


class PortCheckRemoval(NamedTuple):
    removed: bool
    message: str


class AnswerWithOwnDuration(NamedTuple):
    answer: Any
    own_duration_step: ProfilerStep


async def _with_own_duration(
    operation: Awaitable[Any], step_name: ProfilerStepName
) -> AnswerWithOwnDuration:
    # an early task's own start->end; the caller records it only if it uses the answer
    started_ms = now_ms()
    answer = await operation
    return AnswerWithOwnDuration(answer, ProfilerStep.since(step_name, started_ms))


class SshChannelOpenTimeout(TimeoutError):
    """The SSH channel did not open in time. No command response was awaited."""


class SshSessionMayStillBeTakenError(Exception):
    """A timed-out channel whose open or close was not confirmed in time may still hold the host's
    only SSH session (MaxSessions=1): no further command goes on this connection, the rent fails."""


class ChannelOpenUnanswered(SshSessionMayStillBeTakenError):
    """The remote did not acknowledge the open, even after the late-answer grace period."""


def _close_process_opened_late(opening: asyncio.Future) -> None:
    if not opening.cancelled() and opening.exception() is None:
        opening.result().close()


async def _close_channel_within(process: asyncssh.SSHClientProcess, timeout: float | None) -> None:
    # sshd keeps a closed channel's session while its command still runs (MaxSessions=1)
    process.close()
    try:
        async with asyncio.timeout(timeout):
            await process.wait_closed()
    except TimeoutError:
        raise SshSessionMayStillBeTakenError(f"channel close not confirmed within {timeout} s") from None


async def _run_closing_channel_on_timeout(
    ssh_client: asyncssh.SSHClientConnection, command: str, timeout: float | None, input: str | None = None
) -> asyncssh.SSHCompletedProcess:
    # asyncssh's timeout= bounds neither the channel open nor frees the channel when it fires;
    # closing it lets a host with MaxSessions=1 run the next command. The command's own timeout
    # starts once its channel is open, as a host-side `timeout` does. Raises TimeoutError once the
    # channel is closed, SshSessionMayStillBeTakenError when that could not be confirmed.
    # input: written to the command's stdin, then EOF, as asyncssh's run(input=) does
    opening = asyncio.ensure_future(
        ssh_client.create_process(command, input=input) if input is not None else ssh_client.create_process(command)
    )
    try:
        async with asyncio.timeout(timeout):
            process = await asyncio.shield(opening)
    except TimeoutError:
        # a cancelled open whose answer comes late leaves its session taken: never cancel it;
        # give it one more timeout to answer and close, else close it whenever it answers
        done, _ = await asyncio.wait({opening}, timeout=timeout)
        if not done:
            opening.add_done_callback(_close_process_opened_late)
            raise ChannelOpenUnanswered(
                f"channel open not answered within {2 * timeout} s"
            ) from None
        if opening.exception() is None:
            await _close_channel_within(opening.result(), timeout)
        raise SshChannelOpenTimeout("SSH channel setup timed out") from None
    try:
        async with asyncio.timeout(timeout):
            return await process.wait()
    except TimeoutError:
        await _close_channel_within(process, timeout)
        raise


async def _run_with_host_timeout(
    ssh_client: asyncssh.SSHClientConnection, command: str, host_timeout: float | None, input: str | None = None
) -> asyncssh.SSHCompletedProcess:
    # the host ends the command itself (exit 124), so sshd frees its session before the next
    # command opens one (MaxSessions=1); without a timeout the command runs unbounded, as before
    if not host_timeout:
        return await _run_closing_channel_on_timeout(ssh_client, command, None, input)
    return await _run_closing_channel_on_timeout(
        ssh_client,
        _host_bounded_command(command, host_timeout),
        host_timeout + _HOST_TIMEOUT_VALIDATOR_MARGIN_SECONDS,
        input,
    )


def _host_bounded_command(command: str, host_timeout: float) -> str:
    return f"timeout -k 5 {host_timeout} sh -c {shlex.quote(command)}"


async def _ssh_connect_kwargs(executor_info: ExecutorSSHInfo, pkey: Any, known_hosts_policy: Any) -> dict:
    # node_ssh_connect pins a name to one dialled socket per connection
    return dict(
        host=executor_info.address,
        port=executor_info.ssh_port,
        username=executor_info.ssh_username,
        client_keys=[pkey],
        known_hosts=known_hosts_policy,
    )


@contextlib.asynccontextmanager
async def _connect_own_ssh(executor_info: ExecutorSSHInfo, pkey: Any, known_hosts_policy: Any, **options):
    async with node_ssh_connect(
        **await _ssh_connect_kwargs(executor_info, pkey, known_hosts_policy), **options
    ) as own_ssh:
        yield own_ssh


class _CreateOwnSsh:
    """A create's "own connection" (pod bridge guard, its renewals and release, an edit's undo), dialled once when the
    create connects and lent to one user at a time (MaxSessions=1). The executor removes the validator's uploaded key
    EXECUTOR_UPLOADED_KEY_TTL_S (900 s) after its upload, and an open connection outlives that while a new dial does
    not: a create whose image step ran 17 min was refused its pod bridge's guard (8 Dec, 5e0e8399). Only when the
    connection is gone (a user aborted it after a stall, or it never opened) does a user dial its own."""

    def __init__(self, dial: Callable[..., Any]):
        self._dial = dial
        self._lock = asyncio.Lock()
        self._ready: asyncio.Future = asyncio.get_running_loop().create_future()
        self._holder = asyncio.create_task(self._hold())

    async def _hold(self) -> None:
        try:
            async with self._dial(
                keepalive_interval=_CREATE_CONTAINER_SSH_KEEPALIVE_INTERVAL_SEC,
                keepalive_count_max=_CREATE_CONTAINER_SSH_KEEPALIVE_COUNT_MAX,
            ) as ssh:
                self._ready.set_result(ssh)
                await asyncio.Event().wait()  # until the create ends
        except Exception as exc:  # noqa: BLE001 - its users dial their own, and that dial's error is theirs
            logger.warning(_m("Create's own SSH connection not opened", extra={"error": repr(exc)[:300]}))
        finally:
            if not self._ready.done():
                self._ready.set_result(None)

    async def aclose(self) -> None:
        # its users are done: nothing waits on a close the host may never answer. Never raises: the create's own outcome,
        # a failure included, is what leaves the exit stack this runs in
        ssh = self._ready.result() if self._ready.done() else None
        if (abort := getattr(ssh, "abort", None)) is not None:
            abort()
        self._holder.cancel()
        await asyncio.gather(self._holder, return_exceptions=True)

    @contextlib.asynccontextmanager
    async def __call__(self):
        async with self._lock:
            ssh = await asyncio.shield(self._ready)
            if ssh is not None and not ssh.is_closed():
                yield ssh
                return
        async with self._dial() as own_ssh:
            yield own_ssh


async def _run_on_own_ssh_connection(
    connect_ssh: Callable[[], AbstractAsyncContextManager[asyncssh.SSHClientConnection]],
    command: str,
    host_timeout: float,
) -> asyncssh.SSHCompletedProcess:
    # one deadline for the dial, the command and the close, and the connection is aborted when it
    # fires: a command the host cannot end (rm in D state, a wait on a wedged container) never holds
    # the session (MaxSessions=1) of the connection the forced removal and its kill run on
    own_ssh = result = None
    try:
        async with asyncio.timeout(host_timeout + _OWN_SSH_CONNECTION_MARGIN_SEC):
            async with connect_ssh() as own_ssh:
                try:
                    result = await own_ssh.run(_host_bounded_command(command, host_timeout))
                except BaseException:
                    own_ssh.abort()
                    raise
    except Exception:
        if result is None:
            raise
        # the command already answered: a close that stalls or fails afterwards does not undo what it read
        own_ssh.abort()
    return result


def _is_vloopback_driver(driver: str) -> bool:
    return driver == _VLOOPBACK_DRIVER_PREFIX or driver.startswith(f"{_VLOOPBACK_DRIVER_PREFIX}:")


def _vloopback_repair_helper_cmd(propagated_mount_dir: str, helper_command: str) -> str:
    # the plugin's propagated-mount dir is root-only on the host, so the repair looks at it from a
    # throwaway helper container that bind-mounts the dir at /mnt. `--mount type=bind` refuses a
    # source that does not exist (exit 125) where `-v` would create it: a propagated-mount dir
    # missing under a guessed docker root must read as "helper did not run", not as "volume dir gone".
    return (
        "/usr/bin/docker run --rm "
        f"--mount {shlex.quote(f'type=bind,src={propagated_mount_dir},dst=/mnt')} "
        f"{_VLOOPBACK_REPAIR_IMAGE} {helper_command}"
    )


def _clamp_rental_volume_to_free_disk(
    payload: ContainerCreateRequest, fit: RentalDiskFit, free_now_gb: float
) -> None:
    """Clamp a rental's volume to the disk free after the cache eviction (DAH-5260), as the fit measured it."""
    rental_gets_gb = (free_now_gb + fit.existing_gb) * fit.disk_share
    if fit.fresh_sizing:
        # resolve_volume_sizing's df_guard never sizes past df free less its headroom, whatever other pods' kept
        # volumes add above: without this a stuck cache leaves the rent short yet unclamped, and it goes through
        rental_gets_gb = min(rental_gets_gb, free_now_gb - _FRESH_SIZING_HEADROOM_GB)
    # a clamp only lowers: an unchanged order reads as unclamped and skips the rental_disk_short check
    payload.volume_limit_gb = min(payload.volume_limit_gb, max(int(rental_gets_gb), 1))


_CACHE_EMPTIED_MARK = "cache emptied: "


def _wipe_volume_cmd(local_volume: str, *container_names: str) -> str:
    # unlink the volume's files on the host, through the executor's view of the host root: the
    # pod's open files stay writable until its processes die, and the kernel drops an unlinked
    # file's unwritten pages at that last close instead of writing them. No `docker run`: with
    # gigabytes dirty dockerd takes a minute to start a container (temp-dev, 26.10). The vloopback
    # mount is only visible on the host under the plugin's propagated-mount dir. The path is built
    # from the validated name and each lookup must answer, so a failed or empty answer can never
    # widen the rm to the host root or to the other volumes (review, 27.10). A volume another
    # container still mounts (a running backup's lium-storage-* helper) is left alone: exit 6.
    # Only `container_names` may mount it (docker names never hold a space). A backup or restore
    # on the volume holds it from launch to the wrapper's end, before and after its helper mounts it:
    # its `<op>.volume` marker names it (the spec loses the name once the runner reads it), and a
    # legacy tar job names it on its command line, so exit 7 (DAH-7077).
    volume = shlex.quote(local_volume)
    specs = shlex.quote(str(REMOTE_OPERATION_DIRECTORY))
    allowed = shlex.quote(f" {' '.join(container_names)} ")
    docker = "/usr/bin/docker"
    return (
        f"v={volume}; dm=$({docker} volume inspect -f '{{{{.Driver}}}} {{{{.Mountpoint}}}}' $v) || exit 2; "
        'd=${dm%% *}; m=${dm#* }; '
        f"users=$({docker} ps -a --filter volume=\"$v\" --format '{{{{.Names}}}}') || exit 2; "
        f'ok={allowed}; for u in $users; do case "$ok" in *" $u "*) ;; *) echo "volume in use by $u"; exit 6;; esac; done; '
        f'{{ grep -qsxF -- "$v" {specs}/*.volume || grep -qsF "\\"volume_name\\":\\"$v\\"" {specs}/*.json || '
        'pgrep -f -- "[-]-source-volume $v --" >/dev/null || pgrep -f -- "[-]-target-volume $v --" >/dev/null; } && '
        '{ echo "volume has a storage operation"; exit 7; }; '
        'case "$d" in '
        'local) case "$m" in */volumes/"$v"/_data) p=$m;; *) echo "unexpected mountpoint $m"; exit 5;; esac;; '
        f'vloopback|vloopback:*) [ "$m" = "/mnt/$v" ] || {{ echo "unexpected mountpoint $m"; exit 5; }}; '
        f"root=$({docker} info -f '{{{{.DockerRootDir}}}}') || exit 3; "
        f"id=$({docker} plugin inspect -f '{{{{.Id}}}}' \"$d\") || exit 3; "
        # root and id are the node's own answers: the id must be a plugin id, the root a plain path
        'case "$id" in *[!0-9a-f]*|"") echo "unexpected plugin id"; exit 3;; esac; '
        'case "$root" in /*) ;; *) echo "unexpected docker root"; exit 3;; esac; '
        'p="$root/plugins/$id/propagated-mount/$v";; '
        '*) echo "unexpected driver $d"; exit 5;; esac; '
        '[ -d "/proc/1/root$p" ] || { echo "no dir $p"; exit 4; }; '
        'find "/proc/1/root$p" -mindepth 1 -maxdepth 1 -exec rm -rf {} + && echo "wiped $p"'
    )


def _should_repair_stale_mountpoint(
    exc: Exception,
    local_volume: str | None,
    already_repaired: bool,
) -> bool:
    return (
        bool(local_volume)
        and not already_repaired
        and _is_stale_vloopback_mountpoint_error(str(exc))
    )

_JUPYTER_SCRIPT_COPY_TIMEOUT_SEC = 120


def _should_encrypt_local_volume(
    local_volume: str | None,
    workload_kind: WorkloadKind,
    is_sysbox: bool | None,
    enable_volume_encryption: bool | None,
) -> bool:
    return (
        bool(local_volume)
        and workload_kind != WorkloadKind.FILLER
        and bool(is_sysbox)
        and bool(enable_volume_encryption)
    )


def _opaque_shell_name() -> str:
    return f"_{secrets.token_hex(2)}"


def _xor_wrap_passphrase(passphrase: str) -> tuple[str, str]:
    raw = passphrase.encode("ascii")
    pad = secrets.token_bytes(len(raw))
    wrapped = bytes(a ^ b for a, b in zip(raw, pad, strict=True))
    return pad.hex(), wrapped.hex()


def _pod_volume_path(volumes: list[str] | None, *, existing_volume: bool) -> str:
    """The path the pod's own volume is mounted at (an encrypted volume's plaintext path)."""
    # DAH-5426: a bare template path ("/workspace") places a NEW volume. An existing one (reboot, edit,
    # template switch) never moves: before DAH-5426 a bare path was dropped, so pods made from such a
    # template sit at /root, and the backend names an existing volume's own path as "<volume>:<path>".
    for volume in volumes or []:
        if ':' in volume or not existing_volume:
            return volume.split(':')[-1]
    return '/root'


def _can_remount_encrypted_volume(local_volume_path: str | None) -> bool:
    # whether recovery has everything it needs to put a gocryptfs volume back the way the customer
    # had it. Checked before the container is started, because the remount only happens after
    # `docker start`: a missing piece would leave the pod flapping up and down once a cycle.
    # VOLUME_MASTER_SECRET must be the one the volume was created with — another validator's secret
    # derives a passphrase that simply will not mount. A plaintext path at or under the ciphertext
    # mount is refused as well: mounting the plaintext view inside the ciphertext it is decrypting
    # is not something recovery should attempt on customer data.
    if not (settings.VOLUME_MASTER_SECRET and local_volume_path):
        return False
    if local_volume_path == _LIUM_CIPHER_MOUNT or local_volume_path.startswith(
        f"{_LIUM_CIPHER_MOUNT}/"
    ):
        return False
    return _PLAINTEXT_PATH_RE.fullmatch(local_volume_path) is not None


def _shell_branch_when_gocryptfs_config_missing(allow_init: bool) -> str:
    if allow_init:
        # scrypt N=2^10, not the default 2^16 (0.44 s less per create). The passphrase is HKDF of
        # VOLUME_MASTER_SECRET, so N only slows guessing that secret (2^16 is 64x slower); a random
        # secret of 128 bits or more needs no stretching. A volume keeps the N it was made with.
        # In a subfolder, as -init refuses a folder that is not empty and the start command, already running, may have
        # put files on the volume. gocryptfs.conf moves last: it marks the volume as initialised.
        return (
            f"  _i={_LIUM_CIPHER_MOUNT}/.lium-init\n"
            '  mkdir "$_i"\n'
            '  gocryptfs -init "$_i" -scryptn 10 -passfile "$_pf"\n'
            f'  mv "$_i/gocryptfs.diriv" "$_i/gocryptfs.conf" {_LIUM_CIPHER_MOUNT}/\n'
            '  rmdir "$_i"'
        )
    return (
        f'  echo "gocryptfs.conf missing under {_LIUM_CIPHER_MOUNT};'
        ' refusing to re-initialise an existing rental volume" >&2\n'
        "  exit 1"
    )


def _gocryptfs_mount_listed(plaintext_path: str, mounts_file: str = "/proc/mounts") -> str:
    # the rental's own mount only: /lium-cipher at the path, never another gocryptfs mount there (as
    # encrypted_volume_mount_missing reads it), or a repair would count a foreign mount as the volume
    return (
        f"awk -v target={shlex.quote(plaintext_path)} -v source={_LIUM_CIPHER_MOUNT} "
        "'$1 == source && $2 == target && $3 == \"fuse.gocryptfs\" {found=1} END {exit !found}' "
        f"{shlex.quote(mounts_file)}"
    )


def _start_after_mount(plaintext_path: str, start: str, mounts_file: str = "/proc/mounts") -> tuple[str, ...]:
    """Entrypoint prefix for a start command stored on the pod's encrypted volume, () when ``start`` names no file there.

    The volume is mounted after the container starts. Without the wait such a command exits first, and the mount
    then meets a container Docker restarted. A named path the image itself has starts at once: the mount hides it.
    Bounded, so a restart nobody remounts still runs its command.
    """
    named = set(re.findall(rf"(?<![\w./-]){re.escape(plaintext_path.rstrip('/'))}/[\w./+@-]*\w", start))
    if not named:
        return ()
    in_image = " || ".join(f"[ -e {shlex.quote(path)} ]" for path in sorted(named))
    return (
        "sh",
        "-c",
        f"i=0; until {in_image} || {_gocryptfs_mount_listed(plaintext_path, mounts_file)} "
        # whole seconds: some images' sleep refuses 0.2
        f"|| [ $i -ge {_START_AFTER_MOUNT_LIMIT_SECONDS} ]; do i=$((i + 1)); sleep 1; done; "
        # the working directory may be on the volume: enter it again, now mounted
        'cd "$PWD"; exec "$@"',
        "sh",
    )


def _gocryptfs_mount_check(plaintext_path: str, mounts_file: str = "/proc/mounts") -> str:
    # listed AND answering: a gocryptfs daemon that died leaves its entry in /proc/mounts while every
    # access to the path fails with ENOTCONN, so the entry alone would keep a dead mount forever
    return f"{_gocryptfs_mount_listed(plaintext_path, mounts_file)} && [ -d {shlex.quote(plaintext_path)} ]"


def _gocryptfs_dead_mount_release(plaintext_path: str) -> str:
    # detach the rental's own mount when its daemon is gone, so the path can be mounted again;
    # lazy, as the renter's processes may still hold files open on it
    plaintext = shlex.quote(plaintext_path)
    return (
        f"if {_gocryptfs_mount_listed(plaintext_path)} && ! [ -d {plaintext} ]; then\n"
        f"  fusermount -u -z {plaintext} 2>/dev/null || umount -l {plaintext}\n"
        "fi"
    )


def _build_gocryptfs_setup_and_mount_script(
    plaintext_path: str,
    *,
    pad_hex: str,
    wrapped_hex: str,
    pad_var: str,
    wrapped_var: str,
    passfile_path: str,
    allow_init: bool = True,
    create_model_cache: bool = True,
) -> str:
    # allow_init=False belongs to every start of a container that already exists — stale-mount
    # recovery and the backend's own start_container alike: such a volume was initialised at create
    # time, so a missing gocryptfs.conf means the ciphertext is gone. Re-initialising it there would
    # hand the customer an empty volume, report the start as a success and spare the miner the
    # penalty for data they destroyed. Only pod creation initialises.
    # -kernel_cache: without it every open() of a file drops its page cache, and on kernel 6.8 two such opens racing
    # a backup read of the same file spun forever in invalidate_inode_pages2 and hung the host (DAH-5363). Only this
    # mount writes the ciphertext, so the kept cache cannot go stale.
    plaintext = shlex.quote(plaintext_path)
    cache_root = shlex.quote(_MODEL_CACHE_ROOT)
    passfile = shlex.quote(passfile_path)
    mount_check = _gocryptfs_mount_check(plaintext_path)
    # Random pad XOR'd into the script as hex. Opaque names. The script itself reads nothing from
    # its stdin (no `read -r`); the caller delivers it over the SSH channel's stdin onto tmpfs.
    # ${v%${v#??}} / ${v#??} is portable sh for take/drop first two hex chars.
    return f"""set -e
{pad_var}={pad_hex}
{wrapped_var}={wrapped_hex}
_pf={passfile}
_d() {{ rm -f "$0" "$_pf" 2>/dev/null || true; unset {pad_var} {wrapped_var} _esc _x _y _pf; }}
trap _d EXIT
export PATH="/usr/local/bin:/usr/bin:/bin"
_esc=
while [ -n "${{{pad_var}}}" ]; do
  _x=${{{pad_var}%${{{pad_var}#??}}}}
  _y=${{{wrapped_var}%${{{wrapped_var}#??}}}}
  {pad_var}=${{{pad_var}#??}}
  {wrapped_var}=${{{wrapped_var}#??}}
  _esc=$_esc$(printf '\\\\%03o' $((0x$_x ^ 0x$_y)))
done
printf '%b' "$_esc" > "$_pf"
chmod 600 "$_pf"
unset _esc _x _y {pad_var} {wrapped_var}
{_gocryptfs_dead_mount_release(plaintext_path)}
mkdir -p {_LIUM_CIPHER_MOUNT} {plaintext}
if [ ! -f {_LIUM_CIPHER_MOUNT}/gocryptfs.conf ]; then
{_shell_branch_when_gocryptfs_config_missing(allow_init)}
fi
if ! {mount_check}; then
  gocryptfs {_LIUM_CIPHER_MOUNT} {plaintext} -passfile "$_pf" -kernel_cache -o allow_other -nonempty
fi
""" + (f"mkdir -p {cache_root} 2>/dev/null || true\n" if create_model_cache else "")


def _is_under_plaintext(path: str, plaintext_path: str) -> bool:
    if not path or not path.startswith("/"):
        return False
    normalized = posixpath.normpath(path)
    root = posixpath.normpath(plaintext_path)
    return normalized != root and normalized.startswith(f"{root.rstrip('/')}/")


def _resolve_model_cache_targets(
    plaintext_path: str,
    *,
    home: str,
    ollama_models: str = "",
    hf_home: str = "",
    hf_hub_cache: str = "",
    hf_xet_cache: str = "",
    hf_token_path: str = "",
    protect_credentials: bool = True,
) -> list[tuple[str, str]]:
    """(path the tool writes to, cache subdirectory) pairs that sit inside plaintext_path.

    HF_HOME and the Hugging Face token path are never linked: the token must stay encrypted.
    """
    if not home.startswith("/"):
        return []
    ollama_models = ollama_models or posixpath.join(home, ".ollama/models")
    hf_home = hf_home or posixpath.join(home, ".cache/huggingface")
    protected: tuple[str, ...] = ()
    if protect_credentials and hf_home.startswith("/"):
        token_path = hf_token_path if hf_token_path.startswith("/") else posixpath.join(hf_home, "token")
        protected = (posixpath.normpath(hf_home), posixpath.normpath(token_path))
    candidates = (
        ("ollama-blobs", posixpath.join(ollama_models, "blobs")),
        ("hf-hub", hf_hub_cache or posixpath.join(hf_home, "hub")),
        ("hf-xet", hf_xet_cache or posixpath.join(hf_home, "xet")),
    )
    targets: list[tuple[str, str]] = []
    seen: set[str] = set()
    for subdir, path in candidates:
        if not _is_under_plaintext(path, plaintext_path):
            continue
        normalized = posixpath.normpath(path)
        if any(normalized == path_ or _is_under_plaintext(path_, normalized) for path_ in protected):
            continue
        if normalized in seen:
            continue
        seen.add(normalized)
        targets.append((normalized, subdir))
    return targets


def _build_model_cache_passthrough_script(
    plaintext_path: str,
    targets: Sequence[tuple[str, str]],
    *,
    image_user: str,
    cache_root: str = _MODEL_CACHE_ROOT,
) -> str:
    """Root shell script that creates the plain cache and links the tool paths into it."""
    cache = shlex.quote(cache_root)
    plain = shlex.quote(plaintext_path)
    user = shlex.quote(image_user or "0")
    nonroot = image_user not in ("", "0", "root", "0:0", "root:root")
    lines = [
        "set +e",
        f"_cache={cache}",
        f"_plain={plain}",
        f"_user={user}",
        'mkdir -p "$_cache" 2>/dev/null || exit 0',
        'chmod 700 "$_cache" 2>/dev/null || true',
    ]
    if nonroot:
        lines += [
            'if [ ! -x /lium-cipher ]; then chmod o+x /lium-cipher 2>/dev/null || true; fi',
            'chown "$_user" "$_cache" 2>/dev/null || true',
        ]
    lines += [
        "own_parents() {",
        "  _p=$1",
        '  while [ "$_p" != "$_plain" ] && [ "$_p" != "/" ] && [ -n "$_p" ]; do',
        '    if [ -L "$_p" ]; then return 1; fi',
        '    chown "$_user" "$_p" 2>/dev/null || true',
        '    _p=$(dirname "$_p")',
        "  done",
        "  return 0",
        "}",
        "link_cache() {",
        "  _target=$1",
        "  _dest=$2",
        '  _parent=$(dirname "$_target")',
        '  if [ -L "$_target" ]; then',
        '    _cur=$(readlink "$_target" 2>/dev/null)',
        "    case \"$_cur\" in",
        '      "$_dest"|"$_dest"/*) echo "kept $_target"; return 0;;',
        '      *) echo "skipped $_target existing-link"; return 0;;',
        "    esac",
        "  fi",
        '  if [ -d "$_target" ]; then',
        '    rmdir "$_target" 2>/dev/null || { echo "skipped $_target non-empty"; return 0; }',
        '  elif [ -e "$_target" ]; then',
        '    echo "skipped $_target exists"; return 0',
        "  fi",
        '  _p=$_parent',
        '  while [ "$_p" != "$_plain" ] && [ "$_p" != "/" ] && [ -n "$_p" ]; do',
        '    if [ -L "$_p" ]; then echo "skipped $_target symlink-parent"; return 0; fi',
        '    _p=$(dirname "$_p")',
        "  done",
        '  mkdir -p "$_parent" 2>/dev/null || { echo "skipped $_target no-parent"; return 0; }',
        '  if [ "$_user" != "0" ] && [ "$_user" != "root" ] && [ "$_user" != "0:0" ] && [ "$_user" != "root:root" ]; then',
        '    own_parents "$_parent" || { echo "skipped $_target chown-parent"; return 0; }',
        "  fi",
        '  ln -s "$_dest" "$_target" 2>/dev/null && echo "created $_target" || echo "skipped $_target link-failed"',
        "}",
    ]
    for target, subdir in targets:
        destination = f"{cache_root}/{subdir}"
        lines += [
            f"mkdir -p {shlex.quote(destination)} 2>/dev/null || true",
            f"chmod 700 {shlex.quote(destination)} 2>/dev/null || true",
        ]
        if nonroot:
            lines.append(f'chown "$_user" {shlex.quote(destination)} 2>/dev/null || true')
        lines.append(f"link_cache {shlex.quote(target)} {shlex.quote(destination)}")
    return "\n".join(lines) + "\n"


# Runs in the executor container (privileged, host PID namespace): binds its /dev/fuse over the file of that name in the
# mount namespace of the pod with PID argv[1]. 428 open_tree and 429 move_mount carry the same number on every arch.
_PUT_FUSE_DEVICE_CODE = """
import ctypes, os, sys
libc = ctypes.CDLL(None, use_errno=True)
def ok(result):
    if result < 0:
        sys.exit(os.strerror(ctypes.get_errno()))
    return result
tree = ok(libc.syscall(428, -100, b"/dev/fuse", 1 | os.O_CLOEXEC))
ok(libc.setns(os.open(f"/proc/{sys.argv[1]}/ns/mnt", os.O_RDONLY), 0x20000))
ok(libc.syscall(429, tree, b"", -100, b"/dev/fuse", 4))
"""


def _put_fuse_device_command(container_name: str) -> str:
    """Gives a running pod its /dev/fuse back: Sysbox 0.7.2 drops every `--device` of a container at its second start
    (sysbox-mgr's setupDevices answers a restart with an empty list), so its encrypted volume cannot be mounted."""
    container = shlex.quote(container_name)
    return (
        f"/usr/bin/docker exec -u 0 {container} sh -c ': >> /dev/fuse' && "
        f"python3 -I -S -c {shlex.quote(_PUT_FUSE_DEVICE_CODE)} "
        f"\"$(/usr/bin/docker inspect -f '{{{{.State.Pid}}}}' {container})\""
    )


# exit status of the volume setup exec -> the step that failed and its log message; any other
# status is `docker exec` itself failing, which used to surface at the upload
_VOLUME_SETUP_EXEC_FAILURES: dict[int, tuple[str, str]] = {
    90: ("upload_setup_script", "Failed to upload gocryptfs setup script into container"),
    91: ("setup_or_mount", "Failed to initialize or mount gocryptfs inside container"),
    92: ("verify_mount", "gocryptfs mount did not become visible inside container"),
    93: ("add_public_keys", "Failed to add SSH public keys inside container"),
    124: ("setup_or_mount", "gocryptfs setup did not finish in time inside container"),  # the host's `timeout`
}
_VOLUME_SETUP_UPLOAD_FAILURE = _VOLUME_SETUP_EXEC_FAILURES[90]


def _build_volume_setup_exec_script(
    plaintext_path: str,
    *,
    setup_script_path: str,
    passfile_path: str,
    setup_script_size: int,
    with_authorized_keys: bool,
) -> str:
    # The fixed program of the one volume setup exec; its stdin is the setup script, exactly
    # setup_script_size bytes, then the renter's public keys. `dd bs=1` takes only the script onto
    # tmpfs and leaves the keys to the final `cat`: they stay data, never shell text. Not `head -c`:
    # busybox's reads a whole buffer from the pipe and swallows the keys.
    script = shlex.quote(setup_script_path)
    passfile = shlex.quote(passfile_path)
    mount_check = _gocryptfs_mount_check(plaintext_path)
    lines = [
        f'trap "rm -f {script} {passfile}" EXIT',
        # 0600 from the first byte, and only for the upload: the script's mkdir -p of a volume
        # path's missing parents keeps the exec's default umask, as in separate execs
        f"(umask 077 && dd bs=1 count={setup_script_size} of={script} 2>/dev/null)"
        f" && [ $(wc -c < {script}) -eq {setup_script_size} ] || exit 90",
        f"sh {script} || exit 91",
        f"{mount_check} || {{ echo '--- /proc/mounts ---'; cat /proc/mounts;"
        " echo '--- gocryptfs ps ---'; ps aux | grep '[g]ocryptfs'; exit 92; }",
    ]
    if with_authorized_keys:
        # chmod up front: sshd may already be up and must find the directory private
        lines.append(
            "{ mkdir -p /root/.ssh && chmod 700 /root/.ssh && cat >> /root/.ssh/authorized_keys; } || exit 93"
        )
    return "\n".join(lines)


def _jupyter_root_sed(root: str) -> str:
    # DAH-5426: Jupyter serves the pod volume, wherever it is mounted; the executor's run_jupyter.sh hardcodes
    # /root and older executors refuse an unknown option, so the validator rewrites the line as it copies it.
    # The path lands in a sed program run on the executor host: anything but a plain path could end the expression.
    if not _PLAINTEXT_PATH_RE.fullmatch(root):
        raise ValueError(f"refusing Jupyter root {root!r}: not a plain absolute path")
    return shlex.quote(f"s#--ServerApp.root_dir=/root #--ServerApp.root_dir={root} #")


# the pod gets the validator's own run_jupyter.sh (the image copy, build context executor_setup, then the
# repo's), never the node's: an older executor's script runs apt without the lock the pod's SSH bootstrap holds
# while it installs its tools in the background, so the two collide on dpkg's lock
_RUN_JUPYTER_PATHS = (
    Path("/app/executor_setup/run_jupyter.sh"),
    Path(__file__).resolve().parents[3] / "executor" / "run_jupyter.sh",
)


@cache
def _run_jupyter_script() -> str:
    for path in _RUN_JUPYTER_PATHS:
        try:
            return path.read_text()
        except OSError:
            continue
    raise FileNotFoundError("run_jupyter.sh is not bundled with this validator")


_DIND_STOP_ATTEMPTS = 3


class DockerService:
    def __init__(
        self,
        ssh_service: Annotated[SSHService, Depends(SSHService)],
        redis_service: Annotated[RedisService, Depends(RedisService)],
        attestation_service: Annotated[AttestationService, Depends(AttestationService)],
        rental_docker_client_factory: RentalDockerSdkClientFactory | None = None,
        backend_client: BackendClient | None = None,
    ):
        self.ssh_service = ssh_service
        self.backend_client = backend_client
        self.redis_service = redis_service
        self.attestation_service = attestation_service
        self.rental_docker_client_factory = (
            rental_docker_client_factory
            or RentalDockerSdkClientFactory(pull_timeout_seconds=_DOCKER_PULL_TIMEOUT_SECONDS)
        )
        self.lock = asyncio.Lock()
        self._pods_in_recovery: set[str] = set()
        self.logs_queue: list[dict] = []
        self.log_task: asyncio.Task | None = None
        self.log_stream_finish_requested = asyncio.Event()

    @staticmethod
    def get_container_name(payload: ContainerBaseRequest) -> str:
        if payload.workload_kind == WorkloadKind.FILLER:
            return f"{FILLER_CONTAINER_PREFIX}{payload.pod_id}"
        return f"{POD_CONTAINER_PREFIX}{payload.pod_id}"

    @staticmethod
    def _build_inspector_collector_command(
        executor_info: ExecutorSSHInfo,
        action: str,
    ) -> str:
        flag = {
            "start": "--start-collector",
            "stop": "--stop-collector",
        }[action]
        # the script and interpreter are the validator's (services.executor_payload), not executor_info's paths
        run = f"{executor_payload.run(executor_payload.INSPECTOR)} {flag}"
        if action == "start":
            # the starter exits once the library's collector runs: earlier starters' directories go first
            return (
                f"rm -rf {shlex.quote(executor_payload.service_dir_glob('inspector-collector'))}*; "
                f"{executor_payload.install('inspector-collector', executor_payload.INSPECTOR)}; "
                f"nohup {run} >/dev/null 2>&1 &"
            )
        return executor_payload.run_once("inspector", executor_payload.INSPECTOR, flag)

    async def _run_inspector_collector_lifecycle(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        executor_info: ExecutorSSHInfo,
        action: str,
        default_extra: dict,
    ) -> None:
        command = self._build_inspector_collector_command(executor_info, action)
        log_extra = {
            **default_extra,
            "command": executor_payload.label(executor_payload.INSPECTOR, action),
            "executor_uuid": executor_info.uuid,
            "inspector_action": action,
        }
        try:
            result = await ssh_client.run(
                command,
                timeout=_INSPECTOR_LIFECYCLE_TIMEOUT_SECONDS,
            )
            exit_status = getattr(result, "exit_status", 0)
            stderr = getattr(result, "stderr", "") or ""
            if exit_status != 0:
                raise RuntimeError(f"exit_status={exit_status} stderr={stderr}")
            outcome = "launched" if action == "start" else "succeeded"
            logger.info(
                _m(
                    f"Inspector collector {action} {outcome}",
                    extra=get_extra_info(log_extra),
                ),
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.error(
                _m(
                    f"Inspector collector {action} failed",
                    extra=get_extra_info({**log_extra, "error": str(exc)}),
                ),
            )

    async def _has_rented_containers(
        self,
        executor_info: ExecutorSSHInfo,
    ) -> bool:
        rented_machine = await self.redis_service.get_rented_machine(executor_info)
        return bool(rented_machine and rented_machine.get("containers"))

    def _ssh_bootstrap_script_path(self) -> Path:
        return Path(__file__).resolve().parent / "assets" / "sshd_bootstrap.sh"

    async def _run_docker_create_with_port_retry(
        self,
        ssh_client,
        command: str,
        container_name: str,
        log_tag: str,
        default_extra: dict,
        timeout: int,
        local_volume: str | None = None,
    ) -> None:
        """Run `docker run` with same-command retry on known Docker races.

        DAH-1991: backend-spawned `health_check_*` probes (TTL ~30s) can land
        on a port we already accepted into `port_maps` during the gap inside
        `create_container` (driven by `docker pull` and volume creation; the
        former 10s `clean_existing_containers` sleep was removed in DAH-1524).
        Wait through the probe's natural lifetime by retrying the same command
        on a 90s budget. Non-port-allocated errors propagate immediately.

        DAH-2018: Docker reserves the container name during command parse,
        before port-bind. A port-bind failure therefore leaves a Created-state
        container holding `pod_<id>`, and the next same-command attempt would
        otherwise collide with "container name already in use". Between
        attempts (after the backoff sleep, just before the next `docker run`)
        we issue `docker rm -fv <container_name>` so the rm→run window stays
        tight. Cleanup failures are warning-logged but do not abort the loop.

        DAH-2133: if Docker fails to mount an existing vloopback volume because
        an empty stale plugin mountpoint already exists, repair only that
        empty unmounted mountpoint and retry the same command once.
        """
        deadline = time.monotonic() + _PORT_ALLOCATED_RETRY_BUDGET_SEC
        attempt = 0
        vloopback_mount_repair_attempted = False
        while True:
            try:
                await self.execute_and_stream_logs(
                    ssh_client=ssh_client,
                    command=command,
                    log_tag=log_tag,
                    log_text="Creating docker container",
                    log_extra=default_extra,
                    timeout=timeout,
                )
                return
            except Exception as e:
                # Known Docker races:
                # repair stale vloopback mountpoints once;
                # retry port allocation failures until the short budget expires.
                if _should_repair_stale_mountpoint(e, local_volume, vloopback_mount_repair_attempted):
                    vloopback_mount_repair_attempted = True
                    if await self.repair_stale_vloopback_mountpoint(ssh_client, local_volume, default_extra):
                        logger.info(
                            _m(
                                "VLOOPBACK_STALE_MOUNTPOINT_RETRY",
                                extra=get_extra_info({**default_extra, "local_volume": local_volume}),
                            )
                        )
                        # the mount fails at start, after create: the Created container still holds the
                        # name and the retry would fail on a 409 name conflict
                        await self._remove_failed_container_for_retry(
                            ssh_client=ssh_client,
                            container_name=container_name,
                            default_extra=default_extra,
                            warning_event="STALE_MOUNT_RETRY_RM_FAILED",
                        )
                        continue

                port_allocation_phrase = next((p for p in _PORT_ALLOCATED_PHRASES if p in str(e)), None)
                port_retry_deadline_expired = time.monotonic() >= deadline
                port_retry_needed = bool(port_allocation_phrase) and not port_retry_deadline_expired
                if port_retry_needed:
                    attempt += 1
                    logger.info(
                        _m(
                            "PORT_ALREADY_ALLOCATED_RETRY",
                            extra=get_extra_info({
                                **default_extra,
                                "attempt": attempt,
                                "remaining_sec": int(deadline - time.monotonic()),
                                "sleep_seconds": _PORT_ALLOCATED_RETRY_SLEEP_SEC,
                                "port_allocation_phrase": port_allocation_phrase,
                            }),
                        )
                    )
                    await asyncio.sleep(_PORT_ALLOCATED_RETRY_SLEEP_SEC)
                    await self._remove_failed_container_for_retry(
                        ssh_client=ssh_client,
                        container_name=container_name,
                        default_extra=default_extra,
                        warning_event="PORT_RETRY_STALE_RM_FAILED",
                    )

                    continue

                raise

    async def _run_rental_docker_create_with_port_retry(
        self,
        *,
        docker_client: RentalDockerSdkClient,
        ssh_client: asyncssh.SSHClientConnection,
        run_spec: ContainerRunSpec,
        container_name: str,
        default_extra: dict,
        local_volume: str | None = None,
        log_tag: str = "container_creation",
        port_maps: list[tuple[int, int, int]] | None = None,
        spare_port_pairs: list[PayloadPortMapping] | None = None,
        remove_port_checks_listed_live: Callable[[], Awaitable[PortCheckRemoval]] | None = None,
        flatten_reserved_bytes: int | None = None,
        before_flatten_retry: Callable[[], Awaitable[None]] | None = None,
        flatten_beside_other_create: Callable[[], bool] | None = None,
        pod_id: str | None = None,
        connect_own_ssh: Callable[[], Any] | None = None,
        executor_apply: Callable[[], Awaitable[bool]] | None = None,
        synthetic_probe: bool = False,
    ) -> str | None:
        """`_run_rental_docker_create_attempts`, then the release of the flattened copy's lease (when a
        flatten ran) however the create ended: success (the container now keeps the copy), failure or
        cancel (the copy is free for the next flatten's cleanup)."""
        flatten_lease: list[str] = []
        try:
            # the pod's bridge is guarded inside, then unreferenced until its container exists: kept from our reaper
            # on a connection of its own (`connect_own_ssh`): never a session of ssh_client, which the create's other
            # steps use meanwhile
            async with _pod_bridge_held(run_spec.network, connect_own_ssh) as bridge_hold:
                container_id = await self._run_rental_docker_create_attempts(
                    docker_client=docker_client,
                    ssh_client=ssh_client,
                    run_spec=run_spec,
                    container_name=container_name,
                    default_extra=default_extra,
                    local_volume=local_volume,
                    log_tag=log_tag,
                    port_maps=port_maps,
                    spare_port_pairs=spare_port_pairs,
                    remove_port_checks_listed_live=remove_port_checks_listed_live,
                    flatten_reserved_bytes=flatten_reserved_bytes,
                    before_flatten_retry=before_flatten_retry,
                    flatten_beside_other_create=flatten_beside_other_create,
                    flatten_lease=flatten_lease,
                    pod_id=pod_id,
                    bridge_hold=bridge_hold,
                    executor_apply=executor_apply,
                    synthetic_probe=synthetic_probe,
                )
            return container_id
        finally:
            for lease in flatten_lease:
                try:
                    await ssh_client.run(flatten_lease_release_command(lease), check=False, timeout=60)
                except Exception:  # the lease expires on its own; a failed release only delays the cleanup
                    logger.warning(_m("SYSBOX_FLATTEN_LEASE_RELEASE_FAILED", extra=get_extra_info(default_extra)))

    @staticmethod
    async def _leftover_container_never_started(
        docker_client: RentalDockerSdkClient, container_name: str
    ) -> bool:
        """True only when the same-name container is known to be stopped (created, exited or dead)."""
        try:
            status = await docker_client.container_status(container_name=container_name)
        except Exception:
            return False
        return status in ("created", "exited", "dead")

    async def _guard_pod_network_before_start(
        self,
        *,
        docker_client: RentalDockerSdkClient,
        ssh_client: asyncssh.SSHClientConnection | None,
        network: str,
        default_extra: dict,
        connect: Callable[[], Any] | None = None,
        executor_uuid: str | None = None,
        hold: _PodBridgeHold | None = None,
        deadline: float | None = None,
        executor_apply: Callable[[], Awaitable[bool]] | None = None,
        probe_pod_id: str | None = None,
        executor_info: ExecutorSSHInfo | None = None,
        miner_hotkey: str | None = None,
    ) -> str | None:
        """The pod's own bridge exists and is in the host's link-local egress drop before the pod starts (DAH-6737),
        under the same host lock as the periodic guard. Fail closed: a bridge the drop could not be confirmed on is
        never started on, and the refusal is a host fault (the node holds until a rental probe passes; a restart path,
        which has no create failure handler, passes ``executor_uuid`` and the hold is stamped here; a create or an
        edit's undo leaves the hold to its failure handler). Without ``ssh_client`` it opens its own session with
        ``connect``. Returns the guarded bridge's ID: the pod is created on or moved to that ID only, never a same-name
        bridge made after the drop. With ``hold``, the bridge is reserved on the host before it is ensured, so no
        validator process's reaper removes it until the hold's release; a hold with a connection of its own runs the
        whole guard on one it opens, aborted when the guard's deadline fires, so a stalled command never keeps the
        session the caller's next commands need (MaxSessions=1). ``deadline`` (event loop time): the caller's own, which
        the guard ends before, so a stall in it is the guard's refusal, never the caller's timeout. ``executor_apply``
        (DAH-6855, a create on an executor that writes its own rules): the executor writes them, covering the new bridge,
        and the validator only reads them back, the same fail-closed way. A start with no apply of its own (a restart,
        an edit's undo, a parked pod's recovery, a GPU reset) passes ``executor_info`` and ``miner_hotkey``: the guard
        learns there whether the executor writes its rules and, if so, takes the same read-back route, so a capable
        executor's rules are never written by the validator on any start."""
        from services.rental_docker_sdk import pools_exhausted
        from services.task.checks.rental_egress_guard import (
            apply_rental_egress_guard,
            read_back_rental_egress,
            read_host_ipv4_networks,
            reserve_pod_bridge,
        )

        async def _ensure_and_apply(ssh) -> tuple[str, str | None]:
            if hold is not None:
                await reserve_pod_bridge(ssh, network, hold.token)
            try:
                ensured = await docker_client.ensure_network(network)
            except RentalDockerOperationError as exc:
                if not pools_exhausted(exc):
                    raise
                ensured = await docker_client.ensure_network(network, await read_host_ipv4_networks(ssh))
            if executor_apply is not None:
                # a probe deadline cut from here until the whole guard returned (the signed apply, the read-back, its
                # own connection's close) is the rental egress guard's verdict, as in the preflight; not discarded on a
                # cancel, so the probe still sees it (it forgets it however the create ended)
                if probe_pod_id:
                    _PROBE_CREATES_IN_RENTAL_EGRESS.add(probe_pod_id)
                # its answer is not trusted: the read-back below decides. A stalled answer gets only the part of the
                # guard's deadline the read-back does not need, so rules already in place are still read
                try:
                    async with asyncio.timeout_at(guard_ends - HELPER_TIMEOUT_SECONDS):
                        await executor_apply()
                except Exception as exc:  # noqa: BLE001 - a failed or stalled answer is checked by the read-back too
                    logger.warning(
                        _m("Executor rental egress apply did not answer: reading back", extra={**default_extra, "error": repr(exc)[:300]})
                    )
                _, failed = await read_back_rental_egress(ssh, ensured)
                if not failed:
                    return ensured, failed
                # as require_rental_egress_rules: a missed read falls back to the validator's own apply below
                logger.warning(
                    _m("Rental egress rules read back missing: applying from the validator", extra={**default_extra, "error": failed[:300]})
                )
            # the pod's bridge is required in the applied rules, whatever the host's labels say
            _, failed = await apply_rental_egress_guard(ssh, attempts=None, required_network_id=ensured)
            if not failed:
                # a write that exits zero is not proof the rules took effect: no start without a passing read-back.
                # A probe cut from here is the guard's verdict, as for a capable executor's read-back
                if probe_pod_id:
                    _PROBE_CREATES_IN_RENTAL_EGRESS.add(probe_pod_id)
                _, failed = await read_back_rental_egress(ssh, ensured)
            return ensured, failed

        async def _ready(ssh) -> tuple[str, str | None]:
            ensured, failed = await _ensure_and_apply(ssh)
            if not failed:
                await _empty_gpu_page_pool(ssh, own is not None, guard_ends, default_extra)
            return ensured, failed

        own = hold.connect if hold is not None and hold.connect is not None else connect

        async def _guard() -> tuple[str, str | None]:
            nonlocal executor_apply
            if executor_apply is None and executor_info is not None and miner_hotkey:
                # under the guard's deadline; an unanswered /version keeps the executor's last answer
                executor_apply = await executor_rental_egress_apply(executor_info, miner_hotkey)
            if own is not None:
                # its own session: a start_existing_container (which opens SSH only after the start), or a hold's
                return await _on_own_ssh(own, _ready)
            return await _ready(ssh_client)

        timeout = PRE_START_GUARD_SECONDS
        if deadline is not None:
            left = deadline - asyncio.get_running_loop().time() - _PRE_START_GUARD_DEADLINE_MARGIN_SECONDS
            timeout = max(0.0, min(timeout, left))
        network_id = None
        guard_ends = asyncio.get_running_loop().time() + timeout
        try:
            # one deadline over the whole guard (session, reservation, bridge, rules): a stall anywhere is this
            # guard's refusal, never the caller's own outer timeout
            network_id, error = await asyncio.wait_for(_guard(), timeout=timeout)
            if probe_pod_id and not error:
                # the guard passed (its own connection closed): a later cut is the container start's. A refusal
                # it returned keeps the mark through the failed-create cleanup that follows, as a raised one does
                _PROBE_CREATES_IN_RENTAL_EGRESS.discard(probe_pod_id)
        except Exception as exc:  # noqa: BLE001 — every failure refuses the start
            error = str(exc) or type(exc).__name__
        if error:
            logger.warning(
                _m(
                    "Rental egress guard not applied: pod not started",
                    extra={**default_extra, "network": network, "error": error[:300]},
                )
            )
            refused = RentalEgressGuardRefused(f"rental network guard not applied on this node: {error[:300]}")
            if executor_uuid:
                await self.hold_node_until_probe_passes(executor_uuid, "rental_egress_guard", default_extra, refused)
            raise refused
        if hold is not None:
            # renewed and released from here on; a refused guard's reservation expires
            hold.borrowed = ssh_client
            hold.guarded = True
        return network_id

    async def _run_rental_docker_create_attempts(
        self,
        *,
        docker_client: RentalDockerSdkClient,
        ssh_client: asyncssh.SSHClientConnection,
        run_spec: ContainerRunSpec,
        container_name: str,
        default_extra: dict,
        local_volume: str | None = None,
        log_tag: str = "container_creation",
        port_maps: list[tuple[int, int, int]] | None = None,
        spare_port_pairs: list[PayloadPortMapping] | None = None,
        remove_port_checks_listed_live: Callable[[], Awaitable[PortCheckRemoval]] | None = None,
        flatten_reserved_bytes: int | None = None,
        before_flatten_retry: Callable[[], Awaitable[None]] | None = None,
        flatten_beside_other_create: Callable[[], bool] | None = None,
        flatten_lease: list[str],
        pod_id: str | None = None,
        bridge_hold: _PodBridgeHold | None = None,
        executor_apply: Callable[[], Awaitable[bool]] | None = None,
        synthetic_probe: bool = False,
    ) -> str | None:
        """`docker run` through the SDK with the same-command retry on known Docker races.

        Sysbox many-layer failure: only when `flatten_reserved_bytes` is given (customer rentals sized on the host), the
        image is copied into one layer on the node, keeping free the disk the pod's limits already
        granted (`flatten_reserved_bytes`), and the run is retried once after `before_flatten_retry`
        (the delete-cancellation check, which raises when the pod was deleted meanwhile). The copy also
        keeps free what the node's other containers may still write into their writable layers, and is
        refused while `flatten_beside_other_create` says another create on the node is still sizing.

        Returns the container's ID, or None when the client gave none. A ContainerCreateRefused of
        the spec's `before_create` or `before_start` (checked on every attempt) is raised as is.

        Port collision: when dockerd refuses the bind of a host port
        and `port_maps` / `spare_port_pairs` are given, the colliding mapping moves to the next
        free pair of the executor's advertised range (at most `_PORT_COLLISION_CANDIDATE_CAP`
        candidates, skipping the host's listening sockets and container-published ports read over
        `ssh_client`) and the run is retried with the new mapping; a further refusal moves again, up
        to `_PORT_COLLISION_REMAP_CAP` remaps. `port_maps` is updated in place so the create's answer
        carries the port the pod really got. With no free candidate a refused extra port (not SSH or
        Jupyter) is dropped from the pod and the run retried; otherwise no free candidate, or a refusal
        after the last remap, fails the create as `RentalPortCollisionError`. A refused SSH or Jupyter
        mapping with no free candidate instead takes the pair of the last extra port whose host port is
        not listening, dropping that extra port, and the run is retried; with no such extra port it
        fails as `RentalPortCollisionError`. Each dropped mapping writes a warning to the pod's creation
        log naming its container port.

        `remove_port_checks_listed_live` runs once, on the first bind refusal, before either retry;
        when it removed a port check, the run is retried at once on the same mapping.
        """
        async def clear_failed_container(exc: Exception, warning_event: str) -> None:
            """The failed run's container still holds the pod's name (and a kept layer the pod's files)."""
            if run_spec.keep_layer is not None:
                await run_spec.keep_layer.park_again()
                return
            await self._remove_failed_rental_container_for_retry(
                docker_client=docker_client,
                container_name=created_container_id(exc) or container_name,
                default_extra=default_extra,
                warning_event=warning_event,
            )

        attempt = 0
        vloopback_mount_repair_attempted = False
        image_flattened = False
        remaps = 0
        own_leftover_removed = False
        if run_spec.network:
            run_spec.network_id = await self._guard_pod_network_before_start(
                docker_client=docker_client,
                ssh_client=ssh_client,
                network=run_spec.network,
                default_extra=default_extra,
                hold=bridge_hold,
                executor_apply=executor_apply,
                probe_pod_id=pod_id if synthetic_probe else None,
            )
        # after the guard: its own time never uses up the port retries' budget
        deadline = time.monotonic() + _PORT_ALLOCATED_RETRY_BUDGET_SEC
        while True:
            try:
                container_id = await run_logged_rental_docker_sdk_operation(
                    operation="run_container",
                    log_extra=default_extra,
                    call=lambda: docker_client.run_container(run_spec),
                    attempt=attempt + 1,
                    **rental_run_spec_log_fields(run_spec),
                )
                return container_id if isinstance(container_id, str) else None
            except ContainerCreateRefused:
                raise
            except ContainerNameHeldByOtherCreate as exc:
                # another create's labelled container under the pod's name: kept, resumed or not
                raise _SameNameContainerKept(str(exc)) from exc
            except Exception as exc:
                # A re-sent create for this pod meets its earlier attempt's container under the
                # pod's own (unique) name: 409 "The container name "/pod_<id>" is already in use".
                # Only that exact name is removed, once, and only while no other create for this pod is
                # registered: a live attempt (registered until its own failure cleanup ends) may still own
                # that container, so then the conflict fails as before. Any other name conflict fails too.
                # A container the earlier attempt already started (or one whose state cannot be read) is
                # the renter's pod and is never removed: the conflict then fails as before. DAH-6992: except
                # when this create is the re-send of one a connector restart cut off: that attempt never
                # replied, so its container (started or not) was never handed to anyone and is replaced.
                if (
                    not own_leftover_removed
                    and run_spec.keep_layer is None
                    and pod_id is not None
                    and inflight_creates.is_only_create(pod_id)
                    and (
                        f'"/{container_name}" is already in use' in str(exc)
                        # the SDK's transport retry met the same name on another image (a flattened copy)
                        or isinstance(exc, ContainerNameTakenOnRetry)
                    )
                ):
                    resumed = resumed_create.get()
                    if not resumed and not (
                        await self._leftover_container_never_started(docker_client, container_name)
                        # another create may have registered (and started the pod) during the status read
                        and inflight_creates.is_only_create(pod_id)
                    ):
                        raise _SameNameContainerKept(str(exc)) from exc
                    own_leftover_removed = True
                    attempt += 1
                    # not forced on a fresh create: dockerd itself refuses the removal if the pod was started
                    # meanwhile; a resumed create's leftover may be running, so that one is forced
                    if not await self._remove_failed_rental_container_for_retry(
                        docker_client=docker_client,
                        container_name=container_name,
                        default_extra=default_extra,
                        warning_event="OWN_LEFTOVER_CONTAINER_RM_FAILED",
                        force=resumed,
                    ):
                        raise _SameNameContainerKept(str(exc)) from exc
                    continue
                if _should_repair_stale_mountpoint(
                    exc,
                    local_volume,
                    vloopback_mount_repair_attempted,
                ):
                    vloopback_mount_repair_attempted = True
                    if await self.repair_stale_vloopback_mountpoint(
                        ssh_client,
                        local_volume,
                        default_extra,
                    ):
                        logger.info(
                            _m(
                                "VLOOPBACK_STALE_MOUNTPOINT_RETRY",
                                extra=get_extra_info(
                                    {**default_extra, "local_volume": local_volume}
                                ),
                            )
                        )
                        # the mount fails at start, after create: the Created container still holds the
                        # name and the retry would fail on a 409 name conflict
                        await clear_failed_container(exc, "STALE_MOUNT_RETRY_RM_FAILED")
                        continue

                if flatten_reserved_bytes is not None and not image_flattened and sysbox_many_layers_sentence(exc):
                    # the renter picked this node: start a one-layer copy of the image here (owner, 26 Oct)
                    image_flattened = True
                    flatten_lease.append(secrets.token_hex(8))
                    flat_image = await self._flatten_rental_image(
                        ssh_client=ssh_client,
                        image=run_spec.image,
                        lease=flatten_lease[0],
                        reserved_bytes=flatten_reserved_bytes,
                        default_extra=default_extra,
                        log_tag=log_tag,
                        container_name=container_name,
                        beside_other_create=flatten_beside_other_create,
                    )
                    if before_flatten_retry is not None:
                        await before_flatten_retry()
                    if flat_image is not None:
                        await clear_failed_container(exc, "FLATTEN_RETRY_RM_FAILED")
                        if before_flatten_retry is not None:
                            # a delete can land during the awaited rm: check again right before the run
                            await before_flatten_retry()
                        run_spec = dataclasses.replace(run_spec, image=flat_image)
                        attempt += 1
                        continue

                port_allocation_phrase = _port_allocated_phrase(exc)
                if port_allocation_phrase and remove_port_checks_listed_live is not None:
                    # the pre-run wait used the listing taken at SSH connect; a port check started
                    # since then holds the port and only a live listing sees it
                    port_check_removed, _ = await remove_port_checks_listed_live()
                    remove_port_checks_listed_live = None
                    if port_check_removed:
                        # the removal freed the port: no wait, no remap
                        attempt += 1
                        await clear_failed_container(exc, "PORT_RETRY_STALE_RM_FAILED")
                        continue
                if port_allocation_phrase and remaps >= _PORT_COLLISION_REMAP_CAP:
                    error_text = str(exc)
                    await self.stream_log(error_text, "error", log_tag)
                    raise RentalPortCollisionError(
                        f"docker run could not bind a host port after {remaps} remap(s): {exc}"
                    ) from exc
                if (
                    port_allocation_phrase
                    and port_maps is not None
                    and spare_port_pairs is not None
                ):
                    ssh_port_map_before = self._find_mapping_by_docker_port(port_maps, 22)
                    remapped_spec = await self._remap_colliding_port(
                        exc=exc,
                        ssh_client=ssh_client,
                        run_spec=run_spec,
                        port_maps=port_maps,
                        spare_port_pairs=spare_port_pairs,
                        default_extra=default_extra,
                        log_tag=log_tag,
                    )
                    if remapped_spec is not None:
                        ssh_port_map = self._find_mapping_by_docker_port(port_maps, 22)
                        if ssh_port_map and ssh_port_map != ssh_port_map_before:
                            # the UI's SSH command still names the port dockerd just refused
                            await self.stream_log(f"Port mappings ready: 22->{ssh_port_map[2]}", "success", log_tag)
                        run_spec = remapped_spec
                        remaps += 1
                        attempt += 1
                        await clear_failed_container(exc, "PORT_COLLISION_STALE_RM_FAILED")
                        continue
                port_retry_deadline_expired = time.monotonic() >= deadline
                port_retry_needed = bool(port_allocation_phrase) and not port_retry_deadline_expired
                if port_retry_needed:
                    attempt += 1
                    logger.info(
                        _m(
                            "PORT_ALREADY_ALLOCATED_RETRY",
                            extra=get_extra_info({
                                **default_extra,
                                "attempt": attempt,
                                "remaining_sec": int(deadline - time.monotonic()),
                                "sleep_seconds": _PORT_ALLOCATED_RETRY_SLEEP_SEC,
                                "port_allocation_phrase": port_allocation_phrase,
                            }),
                        )
                    )
                    await asyncio.sleep(_PORT_ALLOCATED_RETRY_SLEEP_SEC)
                    await clear_failed_container(exc, "PORT_RETRY_STALE_RM_FAILED")
                    continue

                error_text = str(exc)
                logger.error(
                    _m(
                        "Docker SDK run container failed",
                        extra=get_extra_info(
                            {
                                **default_extra,
                                "container_name": container_name,
                                "error": error_text,
                            }
                        ),
                    ),
                    exc_info=True,
                )
                await self.stream_log(error_text, "error", log_tag)
                raise

    async def _flatten_rental_image(
        self,
        *,
        ssh_client: asyncssh.SSHClientConnection,
        image: str,
        lease: str,
        reserved_bytes: int,
        default_extra: dict,
        log_tag: str,
        container_name: str = "",
        beside_other_create: Callable[[], bool] | None = None,
    ) -> str | None:
        """The one-layer copy's tag, or None when the flatten failed (the create then fails with
        Sysbox's error). Raises ImageFlattenNoDisk when the node has no room for the copy beside this
        pod's and its neighbours' unwritten grants, or another create on the node has not taken its own yet."""
        await self.stream_log(
            "This image has too many layers for this node's storage driver; "
            "preparing a single-layer copy (a large image takes several minutes)",
            "info",
            log_tag,
        )
        started = time.monotonic()
        try:
            # read before the check: a create that marks the node sized after it makes the flatten refuse
            sized_mark = str((await ssh_client.run(flatten_sized_mark_command(), check=True, timeout=120)).stdout or "")
            if beside_other_create is not None and beside_other_create():
                # its grant is not on the node yet, so the copy cannot keep it free
                raise ImageFlattenNoDisk(FLATTEN_NO_DISK_RENTER_SENTENCE)
            layers = await ssh_client.run(_writable_layers_command(), check=True, timeout=120)
            reserved_bytes += _neighbours_unwritten_bytes(str(layers.stdout or ""), container_name)
            flat_image = await flatten_image_on_host(
                ssh_client, image, lease=lease, reserved_bytes=reserved_bytes, sized_mark=sized_mark.strip()
            )
        except ImageFlattenRefused as exc:
            if isinstance(exc, ImageFlattenNoDisk):
                extra = {**default_extra, "image": image, "short_bytes": exc.short_bytes}
                logger.warning(_m("SYSBOX_FLATTEN_NO_DISK", extra=get_extra_info(extra)))
            else:
                logger.warning(_m("SYSBOX_FLATTEN_REFUSED", extra=get_extra_info({**default_extra, "image": image})))
            await self.stream_log(exc.renter_sentence, "error", log_tag)
            raise
        except Exception as exc:
            logger.warning(
                _m(
                    "SYSBOX_FLATTEN_FAILED",
                    extra=get_extra_info({**default_extra, "image": image, "error": str(exc)[:2000]}),
                ),
                exc_info=True,
            )
            return None
        logger.info(
            _m(
                "SYSBOX_FLATTEN_RETRY",
                extra=get_extra_info({
                    **default_extra,
                    "image": image,
                    "flat_image": flat_image,
                    "seconds": int(time.monotonic() - started),
                }),
            )
        )
        await self.stream_log("Single-layer copy ready; starting the pod", "success", log_tag)
        return flat_image

    async def _remove_failed_rental_container_for_retry(
        self,
        *,
        docker_client: RentalDockerSdkClient,
        container_name: str,
        default_extra: dict,
        warning_event: str,
        force: bool = True,
    ) -> bool:
        """False when the removal failed (logged as `warning_event`)."""
        try:
            await run_logged_rental_docker_sdk_operation(
                operation="remove_failed_container_for_retry",
                log_extra=default_extra,
                call=lambda: docker_client.remove_container(
                    container_name=container_name,
                    force=force,
                    remove_volumes=True,
                ),
                container_name=container_name,
                force=force,
                remove_volumes=True,
            )
            return True
        except asyncio.CancelledError:
            raise
        except Exception as rm_exc:
            logger.warning(
                _m(
                    warning_event,
                    extra=get_extra_info({
                        **default_extra,
                        "container_name": container_name,
                        "rm_error": str(rm_exc),
                    }),
                )
            )
            return False

    async def _stream_port_dropped(self, docker_port: int, log_tag: str) -> None:
        # the renter otherwise only sees the port missing from the pod's mappings
        await self.stream_log(
            f"TCP port {docker_port} is not published: no spare host-port pair was available.", "warning", log_tag
        )

    async def _remap_colliding_port(
        self,
        *,
        exc: Exception,
        ssh_client: asyncssh.SSHClientConnection,
        run_spec: ContainerRunSpec,
        port_maps: list[tuple[int, int, int]],
        spare_port_pairs: list[PayloadPortMapping],
        default_extra: dict,
        log_tag: str = "container_creation",
    ) -> ContainerRunSpec | None:
        """Move the mapping dockerd could not bind, and every other mapping of the pod whose host port the
        host's live listing shows taken, to the next free advertised pairs.

        Returns the run spec with the new host port, having rewritten `port_maps` in place and
        taken the pair out of `spare_port_pairs`; a mapping with no free pair left (not SSH or Jupyter)
        is dropped from both instead, and SSH or Jupyter then takes a free extra port's pair. Returns None when the refusal names no host port
        of this pod (the caller keeps the same-command wait). Raises `RentalPortCollisionError`
        when every candidate (≤ `_PORT_COLLISION_CANDIDATE_CAP`) is already listening on the host.
        """
        bound_port = _bound_host_port_from_error(exc)
        index = next(
            (i for i, (_, internal, _) in enumerate(port_maps) if internal == bound_port),
            None,
        )
        if bound_port is None or index is None:
            logger.warning(
                _m(
                    "PORT_COLLISION_UNMAPPED",
                    extra=get_extra_info({
                        **default_extra,
                        "bound_host_port": bound_port,
                        "host_ports": [internal for _, internal, _ in port_maps],
                    }),
                )
            )
            return None
        listening = await self._listening_host_ports(ssh_client, default_extra)
        # DAH-5797: a pod being removed (deleted seconds ago, its container still up) holds the whole
        # block its ports were in; moving one refused port per retry ran out of remaps on a 10-port block
        to_move = [index] + [
            i for i, (_, internal, _) in enumerate(port_maps) if i != index and listening and internal in listening
        ]
        moved: dict[int, int] = {}
        dropped: set[int] = set()
        dropped_indices: set[int] = set()
        for i in to_move:
            docker_port, old_internal, old_external = port_maps[i]
            candidates = _port_collision_candidates(spare_port_pairs, after_host_port=old_internal)
            chosen = next(
                (pair for pair in candidates if listening is None or pair.internal_port not in listening),
                None,
            )
            if not candidates and docker_port not in _PORT_COLLISION_KEPT_DOCKER_PORTS:
                # DAH-6186: the pod already holds the node's whole range, so nothing is left to move
                # to; one fewer extra port beats failing the rental
                dropped.add(old_internal)
                dropped_indices.add(i)
                logger.warning(
                    _m(
                        "PORT_COLLISION_DROPPED",
                        extra=get_extra_info({
                            **default_extra,
                            "error_class": PORT_COLLISION_ERROR_CLASS,
                            "docker_port": docker_port,
                            "old_host_port": old_internal,
                            "old_external_port": old_external,
                            "candidates": [pair.internal_port for pair in candidates],
                        }),
                    )
                )
                await self._stream_port_dropped(docker_port, log_tag)
                continue
            if chosen is None and not candidates and i == index:
                # SSH or Jupyter with the whole range held: take a free extra port's pair instead of failing
                donor = next(
                    (
                        j
                        for j in reversed(range(len(port_maps)))
                        if j != index
                        and port_maps[j][0] not in _PORT_COLLISION_KEPT_DOCKER_PORTS
                        and (listening is None or port_maps[j][1] not in listening)
                    ),
                    None,
                )
                if donor is not None:
                    donor_docker_port, donor_internal, donor_external = port_maps[donor]
                    chosen = PayloadPortMapping(internal_port=donor_internal, external_port=donor_external)
                    spare_port_pairs.append(chosen)  # the shared path below takes it out again
                    dropped.add(donor_internal)
                    dropped_indices.add(donor)
                    logger.warning(
                        _m(
                            "PORT_COLLISION_DROPPED",
                            extra=get_extra_info({
                                **default_extra,
                                "error_class": PORT_COLLISION_ERROR_CLASS,
                                "docker_port": donor_docker_port,
                                "old_host_port": donor_internal,
                                "old_external_port": donor_external,
                                "given_to_docker_port": docker_port,
                            }),
                        )
                    )
                    await self._stream_port_dropped(donor_docker_port, log_tag)
            if chosen is None:
                if i != index:
                    continue  # docker run refuses it next and the following remap tries again
                raise RentalPortCollisionError(
                    f"docker run could not bind host port {bound_port} and the next "
                    f"{len(candidates)} advertised port(s) "
                    f"{[pair.internal_port for pair in candidates]} are listening too: {exc}"
                ) from exc
            spare_port_pairs.remove(chosen)
            port_maps[i] = (docker_port, chosen.internal_port, chosen.external_port)
            moved[old_internal] = chosen.internal_port
            logger.warning(
                _m(
                    "PORT_COLLISION_REMAPPED",
                    extra=get_extra_info({
                        **default_extra,
                        "error_class": PORT_COLLISION_ERROR_CLASS,
                        "docker_port": docker_port,
                        "old_host_port": old_internal,
                        "old_external_port": old_external,
                        "new_host_port": chosen.internal_port,
                        "new_external_port": chosen.external_port,
                        "candidates": [pair.internal_port for pair in candidates],
                        "probe": "listening" if listening is not None else "inconclusive",
                    }),
                )
            )
        port_maps[:] = [mapping for j, mapping in enumerate(port_maps) if j not in dropped_indices]
        return dataclasses.replace(
            run_spec,
            ports=tuple(
                dataclasses.replace(binding, host_port=moved[binding.host_port])
                if binding.protocol == "tcp" and binding.host_port in moved
                else binding
                for binding in run_spec.ports
                if binding.protocol != "tcp" or binding.host_port not in dropped
            ),
        )

    async def _listening_host_ports(
        self, ssh_client: asyncssh.SSHClientConnection, default_extra: dict
    ) -> set[int] | None:
        """The host's listening TCP ports over the create's SSH session; None when unreadable
        (then `docker run` itself is the probe of the first candidate)."""
        try:
            result = await asyncio.wait_for(
                ssh_client.run(_LISTENING_PORTS_COMMAND, check=False),
                timeout=_PORT_COLLISION_PROBE_TIMEOUT_SEC,
            )
        except asyncio.CancelledError:
            raise
        except Exception as probe_exc:
            logger.warning(
                _m(
                    "PORT_COLLISION_PROBE_FAILED",
                    extra=get_extra_info({**default_extra, "error": str(probe_exc)}),
                )
            )
            return None
        if result.exit_status != 0 or not (result.stdout or "").strip():
            return None
        return _parse_listening_ports(str(result.stdout))

    def _build_rental_container_run_spec(
        self,
        *,
        payload: ContainerCreateRequest,
        container_name: str,
        custom_options: CustomOptions,
        port_maps: list[tuple[int, int, int]],
        local_volume: str,
        local_volume_path: str,
        encrypted_local_volume: bool,
        external_volume_name: str | None,
        gpu_devices,
        effective_storage_limit_gb: int | None,
        cpu_count: int | None,
        host_pid_max: int | None = None,
        host_ram_kib: int | None = None,
        gpu_share: float = 1.0,
        quote_socket: bool = False,
        image_command_fallback: tuple[str, ...] = (),
        docker_data_volume_driver: str | None = None,
        restart_policy: str | None = "unless-stopped",
    ) -> ContainerRunSpec:
        # A sysbox pod's inner dockerd writes /var/lib/docker; without a mount there it lands in an
        # uncapped host volume (the image's VOLUME, or sysbox's own) that can fill the host disk. It
        # takes half the pod's storage allowance, the writable layer the rest, so the two together
        # stay inside it; halves are fractional GiB so a 1 GiB allowance still caps both (0.5g each,
        # an integer split floored DinD to 0 and dropped the mount). The sparse file is held under
        # the ext4 16 TiB file limit. A template whose
        # workspace is /var/lib/docker already caps inner Docker (and a second mount there is a
        # duplicate mount point Docker refuses at create).
        docker_data_volume_gb = (
            min(effective_storage_limit_gb / 2, _FRESH_SIZING_MAX_VOLUME_GB)
            if payload.is_sysbox
            and effective_storage_limit_gb
            and docker_data_volume_driver
            # an encrypted workspace sits at the cipher mount, so /var/lib/docker is still free
            and (
                encrypted_local_volume
                or posixpath.normpath(local_volume_path) != _DEFAULT_DOCKER_ROOT_DIR
            )
            else 0
        )
        memory_gb = self._rental_memory_gb(payload.memory_gb, host_ram_kib, gpu_share)
        # Swap off and the renter-first OOM score need a memory limit to hang on (Docker refuses
        # --memory-swap without --memory).
        swap_off = bool(memory_gb)
        environment = {
            key: str(value)
            for key, value in (custom_options.environment or {}).items()
            if key and value and key.strip() and str(value).strip()
        }
        environment["NVIDIA_DRIVER_CAPABILITIES"] = "all"

        # DAH-2620: a node of a multi-node group rental gets its WireGuard overlay config injected and
        # the WireGuard UDP port published, so NCCL's socket bootstrap can reach the other nodes; the
        # tensors still travel over InfiniBand. Absent on an ordinary rental.
        cluster_udp_ports: tuple[int, ...] = ()
        if payload.cluster_membership is not None:
            cluster_networking = cluster_pod_networking(
                payload.cluster_membership.wireguard_conf,
                payload.cluster_membership.ssh_private_key,
                payload.cluster_membership.ssh_authorized_key,
            )
            environment.update(cluster_networking.environment)
            cluster_udp_ports = cluster_networking.published_udp_ports

        volume_target = _LIUM_CIPHER_MOUNT if encrypted_local_volume else local_volume_path
        volumes = [VolumeMount(source=local_volume, target=volume_target)]
        occupied_targets = {volume_target}
        if external_volume_name:
            volumes.append(VolumeMount(source=external_volume_name, target="/mnt"))
            occupied_targets.add("/mnt")
        # FILLER-only persistent cache volumes (DPHN model/runtime cache). No-op for customer rentals.
        volumes.extend(_build_cache_volume_mounts(payload, occupied_targets))
        # DAH-2828: the quote-only broker socket at the dstack SDK's default path, so a TEE
        # workload on a CVM node can take its own TDX quote from inside the pod.
        if quote_socket:
            volumes.append(quote_socket_pod_mount())

        device_mounts = [DeviceMount(path_on_host="/dev/net/tun", path_in_container="/dev/net/tun")]
        if encrypted_local_volume:
            device_mounts.append(DeviceMount(path_on_host="/dev/fuse", path_in_container="/dev/fuse"))
        device_mounts.extend(gpu_devices.device_mounts)
        devices = tuple(device_mounts)

        return ContainerRunSpec(
            image=payload.docker_image,
            name=container_name,
            command=(
                build_container_command_argv(custom_options.startup_commands)
                or image_command_fallback
            ),
            environment=environment,
            ports=_published_ports(port_maps, cluster_udp_ports),
            volumes=tuple(volumes),
            driver_volumes=(
                (
                    DriverVolumeMount(
                        target=_DEFAULT_DOCKER_ROOT_DIR,
                        driver=docker_data_volume_driver,
                        driver_opts={"size": docker_size(docker_data_volume_gb), "sparse": "true"},
                    ),
                )
                if docker_data_volume_gb
                else ()
            ),
            restart_policy=restart_policy,
            runtime="sysbox-runc" if payload.is_sysbox else None,
            cap_add=self._capabilities_for(devices),
            # A sysbox pod owns its network namespace, so its root (wg-quick) sets this itself; preset by sysbox-runc
            # it is written through sysbox-fs on every start, and a Docker restart where that path is not up yet
            # fails the pod (OCI create "src_valid_mark: no such file"). runc pods cannot write /proc/sys, so keep it.
            sysctls={} if payload.is_sysbox else {"net.ipv4.conf.all.src_valid_mark": "1"},
            ulimits=self._memlock_ulimit_for(devices, memory_gb),
            devices=devices,
            device_requests=gpu_devices.device_requests,
            cpu_count=self._rental_cpu_count(cpu_count),
            memory_gb=memory_gb,
            memory_swap_gb=memory_gb if swap_off else None,
            oom_score_adj=self._rental_oom_score_adj(memory_gb, host_ram_kib),
            storage_limit_gb=(
                effective_storage_limit_gb - docker_data_volume_gb
                if docker_data_volume_gb
                else effective_storage_limit_gb
            ),
            pids_limit=self._rental_pids_limit(cpu_count, host_pid_max),
            shm_size=custom_options.shm_size,
            # Docker's json-file log is unbounded by default and sits outside --storage-opt, so a
            # pod printing to stdout could fill the host disk under the Docker root
            log_opts={"max-size": settings.RENTAL_LOG_MAX_SIZE, "max-file": str(settings.RENTAL_LOG_MAX_FILE)},
            entrypoint=custom_options.entrypoint,
            network=rental_network_for(container_name),
            labels={LIUM_POD_ID_LABEL: payload.pod_id, LIUM_CREATE_COMMAND_LABEL: payload.command_id},
            before_create=lambda: _refuse_filler_during_customer_create(payload),
            # a customer pod created since the cleanup's listing is seen here, before the filler starts
            before_start=(
                (lambda names: _refuse_filler_beside_unlisted_pod(payload, names))
                if payload.workload_kind == WorkloadKind.FILLER
                else None
            ),
            before_start_call=lambda: _refuse_start_after_delete(payload),
        )

    async def _ensure_pod_quote_socket(
        self,
        *,
        docker_client: RentalDockerSdkClient,
        ssh_client: asyncssh.SSHClientConnection,
        default_extra: dict,
        log_tag: str,
    ) -> bool:
        # best-effort: a guest whose broker cannot start still rents, the pod just gets no
        # socket and says so in its own log — a Docker Hub hiccup must not block every CVM rental
        try:
            await ensure_quote_broker(docker_client, ssh_client, log_extra=default_extra)
        except Exception as exc:
            logger.error(
                _m(
                    "CVM quote broker unavailable; creating the pod without /var/run/dstack.sock",
                    extra=get_extra_info({**default_extra, "error": str(exc)}),
                )
            )
            await self.stream_log(
                f"TDX quote socket unavailable in this pod (quote broker failed to start: {exc})",
                "warning",
                log_tag,
            )
            return False
        return True

    @staticmethod
    async def _assert_cluster_overlay_port_free(
        ssh_client: asyncssh.SSHClientConnection, default_extra: dict
    ) -> None:
        """A cluster node publishes the WireGuard port 1:1, so nothing else may hold it.

        Docker's own refusal is `Bind for 0.0.0.0:51820 failed: port is already allocated`, which
        says nothing about the overlay and sends whoever reads it hunting through the rental's TCP
        mappings. Checking first turns that into an answer that names the port and the holder
        (DAH-2620).
        """
        # Our own overlay probe holds the port for seconds; it does not start again once this rent is pending.
        # UDP only: a co-tenant's TCP mapping can hold the same number, and a protocol-agnostic
        # filter would name that container as the holder and refuse a create nothing is blocking.
        result = await ssh_client.run(
            f"{REMOVE_OVERLAY_PROBE}; docker ps --filter publish={WIREGUARD_LISTEN_PORT}/udp --format '{{{{.Names}}}}'"
        )
        holders = [name.strip() for name in result.stdout.splitlines() if name.strip()]
        if not holders:
            return

        message = (
            f"UDP {WIREGUARD_LISTEN_PORT} is taken by {', '.join(holders)}, so the cluster overlay "
            "cannot bind. A node can carry one cluster pod at a time."
        )
        logger.error(_m("Cluster overlay port busy", extra=get_extra_info({**default_extra, "holders": holders})))
        raise RuntimeError(message)

    @staticmethod
    def _forwards_rdma(devices: tuple[DeviceMount, ...]) -> bool:
        return any(device.path_on_host.startswith("/dev/infiniband/") for device in devices)

    @staticmethod
    def _rental_pids_limit(cpu_count: int | None, host_pid_max: int | None = None) -> int | None:
        """cgroup pids.max for a rental container, or None to leave the daemon default.

        A tenant fork bomb otherwise exhausts the host's global PID space, and the executor's own
        daemon and sshd can no longer fork — the validator then reads the node as unreachable
        mid-rental and the provider is penalized. The memory cgroup is not a ceiling here: on a
        whole-host rental mem_limit is host-sized, so a bomb of light tasks exhausts PIDs long
        before RAM. Scaled per allocated CPU (a real workload's thread/process count tracks its
        cores); a rental with no per-pod CPU cap (whole host / CVM) gets the absolute cap.

        The cap must sit below the executor's real kernel.pid_max, or on a host configured with a
        low pid_max (e.g. 32768) the fork bomb exhausts the global PID space before the container
        reaches its cgroup wall and the executor is starved anyway. The cap is clamped to
        ``kernel.pid_max - RENTAL_PIDS_LIMIT_HOST_MARGIN``, never below ``_MIN_RENTAL_PIDS_LIMIT``
        (0 or a negative would read as "unlimited" to Docker). When ``host_pid_max`` is None (it could
        not be read) the scaled cap is returned unclamped; the caller refuses the rental before that
        happens. RENTAL_PIDS_LIMIT_PER_CPU=0 disables the limit for rollback.
        """
        per_cpu = settings.RENTAL_PIDS_LIMIT_PER_CPU
        if per_cpu <= 0:
            return None
        cap = settings.RENTAL_PIDS_LIMIT_CAP
        want = min(per_cpu * cpu_count, cap) if cpu_count and cpu_count > 0 else cap
        if host_pid_max and host_pid_max > 0:
            host_room = max(host_pid_max - settings.RENTAL_PIDS_LIMIT_HOST_MARGIN, _MIN_RENTAL_PIDS_LIMIT)
            want = min(want, host_room)
        return want

    @staticmethod
    async def _require_host_docker_answers(ssh_client) -> None:
        """Raise HostDockerUnresponsive unless the host's dockerd answers `docker version` within the stuck-filler
        probe's own bound, _STUCK_FILLER_PROBE_TIMEOUT_SECONDS (asked only once a filler's rm timed out).

        The host bounds docker version before the validator channel deadline."""
        try:
            res = await _run_with_host_timeout(
                ssh_client, HOST_DOCKER_LIVENESS_COMMAND, _STUCK_FILLER_PROBE_TIMEOUT_SECONDS
            )
        except SshChannelOpenTimeout:
            raise
        except asyncio.TimeoutError:
            # only a read unanswered on a live session is dockerd's; a lost connection or refused channel propagates
            raise HostDockerUnresponsive(
                f"the host's Docker daemon did not answer within {_STUCK_FILLER_PROBE_TIMEOUT_SECONDS} s; "
                "failing the create instead of waiting on it"
            ) from None
        if getattr(res, "exit_status", 1) != 0 or not (getattr(res, "stdout", None) or "").strip():
            raise HostDockerUnresponsive("the host's Docker daemon is not running or did not answer `docker version`")

    async def _read_host_pid_max(self, ssh_client) -> int | None:
        """The executor host's kernel.pid_max, read before `docker run`, or None when unreadable.

        Lets `_rental_pids_limit` keep the rental container's pids cap below the host's global PID
        ceiling so a tenant fork bomb cannot starve sshd/dockerd on a low-pid_max host. Bounded:
        the caller refuses the rental on a miss. The read is a bare `cat` of a /proc file bounded on the validator
        side; it deliberately does not shell out to `timeout`, whose absence would otherwise turn into a miss and
        fail the read. A timed-out read closes its channel before it returns, so the host's only SSH session
        (MaxSessions=1) is free for the next command; when that close is not confirmed it raises
        SshSessionMayStillBeTakenError and the create stops before any host side effect (review on lium-io#2364).
        """
        try:
            res = await _run_closing_channel_on_timeout(ssh_client, READ_HOST_PID_MAX_COMMAND, _HOST_READ_TIMEOUT_SECONDS)
        except (asyncssh.Error, asyncio.TimeoutError, OSError) as e:
            why = f"read failed: {type(e).__name__}"
        else:
            # the parser HostPidMaxCheck shares, so validation lists only a node this read accepts (DAH-7041)
            value, why = parse_host_pid_max(getattr(res, "exit_status", 1), getattr(res, "stdout", None))
            if value is not None:
                return value
        logger.warning(_m(f"Host kernel.pid_max could not be read: {why}"))
        return None

    @staticmethod
    def _dind_build_cpus(cpu_count: int | None) -> str:
        """The custom-Dockerfile build container's --cpus: CUSTOM_DOCKERFILE_DIND_CPUS, but never more than the
        pod's own cores (``_rental_cpu_count``), so the build runs inside the share the pod was rented with and
        a host with fewer CPUs than the setting no longer refuses it at start ("range of CPUs is from 0.01 to
        2.00"). No per-pod count (None) keeps the setting, as before."""
        from core.config import settings

        cpus = float(settings.CUSTOM_DOCKERFILE_DIND_CPUS)
        pod_cpus = DockerService._rental_cpu_count(cpu_count)
        if pod_cpus is not None:
            cpus = min(cpus, pod_cpus)
        return f"{cpus:g}"

    @staticmethod
    def _rental_cpu_count(cpu_count: int | None) -> int | None:
        """The rental's --cpus: exactly the count the backend sent for this pod (DAH-5951).

        The backend is the one source: it holds the host's reserved core back (rentable_cpu_count) before it
        lists the node and before it sizes the pod, so the listing and the pod cannot disagree. A count
        above the host's CPUs is refused by Docker at create, so a malformed count fails the rental closed.
        No per-pod cap (None: the validator's own probe pod, a legacy row) stays uncapped, as before."""
        if cpu_count is None:
            return None
        # a 1-GPU slice of a small host rounds down to 0 cores, and 0 means no --cpus (the whole host)
        return max(cpu_count, 1)

    async def _read_host_ram_kib(self, ssh_client) -> int | None:
        """The executor host's MemTotal in KiB, or None when unreadable. Same bounded read as pid_max."""
        try:
            res = await _run_closing_channel_on_timeout(ssh_client, "cat /proc/meminfo", _HOST_READ_TIMEOUT_SECONDS)
        except (asyncssh.Error, asyncio.TimeoutError, OSError):
            return None
        if getattr(res, "exit_status", 1) != 0:
            return None
        for line in (res.stdout or "").splitlines():
            if line.startswith("MemTotal:"):
                try:
                    value = int(line.split()[1])
                except (IndexError, ValueError):
                    return None
                return value if value > 0 else None
        return None

    async def _read_host_gpu_count(self, ssh_client) -> int | None:
        """The executor host's GPU count, or None when unreadable. Same bounded read as RAM.

        Counts /dev/nvidiaN device nodes, the same host-GPU enumeration the --device flag path uses
        (nvidia_devices.GPU_DEVICE_NODES_CMD). Lets a legacy zero-RAM split rental be sized to its GPU
        share of host RAM; the caller refuses the rental on a miss so the fallback is never larger than
        the renter's share of the host."""
        try:
            res = await _run_closing_channel_on_timeout(
                ssh_client, "ls -1d /dev/nvidia[0-9]* 2>/dev/null | wc -l", _HOST_READ_TIMEOUT_SECONDS
            )
        except (asyncssh.Error, asyncio.TimeoutError, OSError):
            return None
        if getattr(res, "exit_status", 1) != 0:
            return None
        try:
            value = int((res.stdout or "").strip())
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None

    @staticmethod
    def _rental_memory_gb(memory_gb: int | None, host_ram_kib: int | None, gpu_share: float = 1.0) -> int | None:
        """The rental's memory limit: the backend's, or host RAM less the host reserve when it sent none.

        The backend's limit is clamped to the rental's GPU share of host RAM less the reserve: it is sized
        from the specs the pod row was saved with, so a host whose RAM reads lower now would get a limit at
        or above its RAM (or, split, co-tenant limits summing above it) and the renter could take the host
        into a global OOM instead of hitting its own cgroup limit.

        A pod row saved before the backend sized RAM carries ram_total 0, which arrives as memory_gb 0 and
        used to mean no mem_limit: the renter could take every byte and the kernel OOM killer would pick
        sshd or the executor, taking the node offline mid-rental on the provider's account.

        On a split host the fallback follows the backend's own rule (models.executor.pod_ram_total_kib):
        the renter gets (host - reserve) times its GPU share, not the whole host less the reserve. Without
        the share, two legacy zero-RAM pods on different GPUs of one host would each be capped near the
        full host RAM and could together exceed it, re-opening the OOM path this limit exists to close.
        """
        if not host_ram_kib:
            return memory_gb
        reserve_kib = host_ram_reserve_kib(host_ram_kib)
        share = min(max(gpu_share, 0.0), 1.0)
        ceiling_gb = max(int(((host_ram_kib - reserve_kib) * share) // _KIB_PER_GIB), 1)
        return min(memory_gb, ceiling_gb) if memory_gb else ceiling_gb

    @classmethod
    def _rental_oom_score_adj(cls, memory_gb: int | None, host_ram_kib: int | None) -> int | None:
        """The share of host RAM no rental gets, in the kernel's points, at most RENTAL_CONTAINER_OOM_SCORE_ADJ.

        The kernel adds a process's own RAM to this. A renter's process at the limit stays at 1000 points or below, so a
        host-wide OOM picks a storage helper (1000 plus its own RAM) first, however many run. It still scores above
        a host process smaller than that share, and the executor (-900). One value for all pods of a host: between
        them the process with the most RAM goes first.
        """
        if not memory_gb:
            return None
        # a point is total pages // 1000: rounded for 64 KiB pages (Arm), which is also low enough for 4 KiB ones
        point_kib = (host_ram_kib or 0) // 64_000 * 64
        if not point_kib:
            return 1  # RAM unreadable: the lowest score, a storage helper still goes first
        largest_pod_gb = max(memory_gb, cls._rental_memory_gb(None, host_ram_kib))
        kept_points = 1000 - math.ceil(largest_pod_gb * _KIB_PER_GIB / point_kib)
        return max(1, min(settings.RENTAL_CONTAINER_OOM_SCORE_ADJ, kept_points))

    @classmethod
    def _capabilities_for(cls, devices: tuple[DeviceMount, ...]) -> tuple[str, ...]:
        """NET_ADMIN always, plus IPC_LOCK once the container holds verbs devices.

        Registering an RDMA memory region locks pages. Unlimited memlock covers a root process, but
        a workload that drops to an unprivileged user needs the capability as well, and without it
        `ibv_reg_mr` fails where every sysfs read still succeeds (DAH-2620).
        """
        if not cls._forwards_rdma(devices):
            return ("NET_ADMIN",)
        return ("NET_ADMIN", "IPC_LOCK")

    @classmethod
    def _memlock_ulimit_for(
        cls, devices: tuple[DeviceMount, ...], memory_gb: int | None
    ) -> tuple[ContainerUlimit, ...]:
        """Unlimited memlock, for a container that got RDMA devices AND a memory limit.

        RDMA pins the memory it registers and the default 64 KB is far below one queue pair, so the
        forwarded verbs devices are unusable without this (DAH-2571).

        Both conditions matter, though the limit is a bound, not safety. Locked pages are charged to
        the container's memory cgroup, so the tenant can pin at most `memory_gb` — but on a
        whole-host rental that is the machine: `ram_total` is host RAM less ~2 GiB. What the cgroup
        buys is a ceiling the kernel enforces and the OOM killer can act on. Without one —
        `mem_limit` is skipped for a falsy `memory_gb`, and a pod's `ram_total` defaults to 0 —
        there is no ceiling at all, and mlocked pages never reclaim.
        """
        forwards_rdma = any(
            device.path_on_host.startswith("/dev/infiniband/") for device in devices
        )
        if not forwards_rdma or not memory_gb:
            return ()
        return (ContainerUlimit(name="memlock", soft=-1, hard=-1),)

    async def _remove_failed_container_for_retry(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        container_name: str,
        default_extra: dict,
        warning_event: str,
    ) -> None:
        try:
            # Reap the failed container together with its anonymous volumes (dind
            # images declare VOLUME /var/lib/docker); named volumes are unaffected by -v.
            await ssh_client.run(f"/usr/bin/docker rm -fv {shlex.quote(container_name)}")
        except asyncio.CancelledError:
            raise
        except Exception as rm_exc:
            logger.warning(
                _m(
                    warning_event,
                    extra=get_extra_info({
                        **default_extra,
                        "container_name": container_name,
                        "rm_error": str(rm_exc),
                    }),
                )
            )

    async def _driver_of_reused_volume(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        local_volume: str,
    ) -> str | None:
        """The driver of a workspace volume a restart or edit reuses; refuses one Docker no longer has or cannot read,
        since `docker run` would bind its name to a new empty local volume."""
        if not _is_safe_docker_volume_name(local_volume):
            return None
        volume = shlex.quote(local_volume)
        result = await ssh_client.run(
            f"/usr/bin/docker volume inspect {volume} --format '{{{{.Driver}}}}'",
            timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC,
        )
        if getattr(result, "exit_status", 0) != 0:
            # Docker's own answer for a volume it does not have; a plugin or SSH fault reads differently
            if "no such volume" in f"{result.stderr or ''}{result.stdout or ''}".lower():
                raise WorkspaceVolumeMissingError(
                    f"workspace volume {local_volume} is no longer on the host; the pod's kept disk is gone"
                )
            raise RuntimeError(
                f"workspace volume {local_volume} could not be inspected; refusing an empty recreate"
            )
        return (result.stdout or "").strip()

    async def _kept_volume_is_new(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        local_volume: str,
        volume_path: str,
        pod_id: str,
        default_extra: dict,
    ) -> bool:
        """Whether the volume under the pod's name is a new empty one, not the disk the pod had (DAH-8910). Asked only
        when the pod's container is gone too. False whenever that is not certain: the pod then starts as before."""
        if not _is_safe_docker_volume_name(local_volume):
            return False
        volume = shlex.quote(local_volume)
        # not `volume inspect`'s CreatedAt: the loopback plugin answers with the time of the last write
        read = (
            'files=$(ls -A /v) && case "$files" in ""|lost+found) '
            "echo empty $(stat -c %Y /v) $(sed -n 's/^btime //p' /proc/stat);; esac"
        )
        try:
            result = await ssh_client.run(
                f"/usr/bin/docker volume inspect {volume} >/dev/null || exit 3; timeout 60 /usr/bin/docker run --rm "
                f"-v {volume}:/v:ro {ALPINE_HELPER_IMAGE} sh -c {shlex.quote(read)}",
                check=False,
                timeout=90,
            )
            answer = (result.stdout or "").split()
            if result.exit_status != 0 or answer[:1] != ["empty"]:
                return False
            if volume_path == "/root":
                return True  # a pod's /root holds at least its SSH keys
            made_at, booted_at = (datetime.fromtimestamp(int(seconds), timezone.utc) for seconds in answer[1:])
            if made_at <= booted_at or self.backend_client is None:
                return False
            # an unused volume is empty as well: new only if the pod is older than the boot the volume was made after
            rented = await self.backend_client.get_rented_executors_now()
            pods = [pod for node in (rented.executors if rented else {}).values() for pod in node.pods]
            created_at = next((pod.created_at for pod in pods if pod.pod_id == pod_id), None)
            return created_at is not None and created_at.replace(tzinfo=created_at.tzinfo or timezone.utc) < booted_at
        except Exception as exc:
            logger.warning(
                _m(
                    "Could not tell whether the kept volume is new; starting the pod",
                    extra=get_extra_info({**default_extra, "local_volume": local_volume, "error": str(exc)}),
                )
            )
            return False

    async def repair_stale_vloopback_mountpoint(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        local_volume: str,
        default_extra: dict,
    ) -> bool:
        if not _is_safe_docker_volume_name(local_volume):
            return False

        # Get the exact Docker-reported mountpoint path as the repair target.
        volume = shlex.quote(local_volume)
        inspect_result = await ssh_client.run(
            f"/usr/bin/docker volume inspect {volume} --format '{{{{.Driver}}}} {{{{.Mountpoint}}}}'",
            timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC,
        )
        if getattr(inspect_result, "exit_status", 0) != 0:
            return False

        driver, _, target = (inspect_result.stdout or "").strip().partition(" ")
        if not _is_vloopback_driver(driver) or target != f"/mnt/{local_volume}":
            return False
        plugin_result = await ssh_client.run(
            f"/usr/bin/docker plugin inspect {shlex.quote(driver)} --format '{{{{.Id}}}}'",
            timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC,
        )
        plugin_id = (plugin_result.stdout or "").strip()
        if getattr(plugin_result, "exit_status", 0) != 0 or not plugin_id:
            return False
        # The plugin's propagated-mount dir lives under dockerd's data-root, which a provider may
        # move off /var/lib/docker (DAH-3217: `/mnt/lium-xfs/lium-docker` on ticket-0313's host —
        # the hard-coded default made findmnt look at nothing and rmdir fail every cycle).
        log_extra = {**default_extra, "local_volume": local_volume}
        docker_root_dir = await self._docker_root_dir_or_default(ssh_client, log_extra)
        propagated_mount_dir = f"{docker_root_dir}/plugins/{plugin_id}/propagated-mount"
        target = f"{propagated_mount_dir}/{local_volume}"
        log_extra = {**log_extra, "target": target}

        # Recheck that the target is not currently mounted before removing it.
        mounted_result = await ssh_client.run(
            f"/usr/bin/findmnt {shlex.quote(target)} >/dev/null 2>&1",
            timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC,
        )
        mounted_exit_status = getattr(mounted_result, "exit_status", 1)
        if mounted_exit_status == 0:
            logger.warning(
                _m(
                    "VLOOPBACK_STALE_MOUNTPOINT_STILL_MOUNTED",
                    extra=get_extra_info(log_extra),
                )
            )
            return False
        if mounted_exit_status != 1:
            return False

        # Repair by removing only the empty stale mountpoint directory.
        helper_cmd = _vloopback_repair_helper_cmd(
            propagated_mount_dir, f"rmdir /mnt/{shlex.quote(local_volume)}"
        )
        repair_result = await ssh_client.run(helper_cmd, timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC)
        if getattr(repair_result, "exit_status", 0) != 0:
            # A directory that is already gone needs no rmdir: the provider removed it by hand, which
            # is what the ticket replies ask for (DAH-3398 / ticket-0313: the stale dir was gone for
            # 24 h and every cycle still counted the failed rmdir as a failed repair, so the
            # container was never started). Only `test -e` exit 1 means absent; a helper that did
            # not run (125+) stays a skipped repair.
            absence_check_result = await ssh_client.run(
                _vloopback_repair_helper_cmd(
                    propagated_mount_dir, f"test -e /mnt/{shlex.quote(local_volume)}"
                ),
                timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC,
            )
            if getattr(absence_check_result, "exit_status", 0) == 1:
                logger.info(
                    _m(
                        "VLOOPBACK_STALE_MOUNTPOINT_ALREADY_ABSENT",
                        extra=get_extra_info(log_extra),
                    )
                )
                return True
            logger.warning(
                _m(
                    "VLOOPBACK_STALE_MOUNTPOINT_REPAIR_SKIPPED",
                    extra=get_extra_info({
                        **log_extra,
                        "exit_status": getattr(repair_result, "exit_status", None),
                        "stderr": getattr(repair_result, "stderr", ""),
                    }),
                )
            )
            return False

        logger.info(
            _m(
                "VLOOPBACK_STALE_MOUNTPOINT_REPAIRED",
                extra=get_extra_info(log_extra),
            )
        )
        return True

    async def _docker_root_dir_or_default(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        log_extra: dict[str, Any],
    ) -> str:
        # one `docker info` per repair; a lookup that fails falls back to the default root and says
        # so, so the repair runs where it always did. On the create path a raised lookup error would
        # replace the original `docker run` failure with no repair event logged. The `except` below
        # also catches a dead SSH transport (asyncssh's connection and timeout errors): then the
        # fallback event names a broken connection, not a failed `docker info`, through `error`,
        # and the repair commands that follow fail on the same connection with their own events.
        try:
            docker_root_dir = await self.get_docker_root_dir(
                ssh_client, timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # asyncssh's TimeoutError carries an empty str(); the type is the diagnosis then
            docker_root_dir = ""
            error = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
        else:
            error = None if docker_root_dir.startswith("/") else "docker info returned no absolute path"
        if error is not None:
            logger.warning(
                _m(
                    "VLOOPBACK_REPAIR_DOCKER_ROOT_FALLBACK",
                    extra=get_extra_info({
                        **log_extra,
                        "docker_root_dir": docker_root_dir,
                        "fallback": _DEFAULT_DOCKER_ROOT_DIR,
                        "error": error,
                    }),
                )
            )
            return _DEFAULT_DOCKER_ROOT_DIR
        return docker_root_dir.rstrip("/")

    async def _prepare_known_hosts_policy(
        self,
        executor: ExecutorSSHInfo,
        miner_hotkey: str | None,
        log_context: dict,
    ) -> asyncssh.SSHKnownHosts | None:
        """Single chokepoint for every rental-path SSH host-key policy.

        N3 (CVM attestation gap remediation): an unexpected error here fails closed — no host-key policy means no rental
        SSH — instead of silently falling back to unpinned SSH. Rental-path
        freshness rides the most recent validation-cycle attestation; no nonce is
        minted here by design.
        """
        try:
            host_policy = await self.attestation_service.prepare_host_policy(
                executor,
            )
            return host_policy.known_hosts
        except AttestationError:
            raise
        except Exception as exc:
            logger.warning(
                _m(
                    "Unable to prepare known_hosts policy — failing closed (no rental SSH)",
                    extra=get_extra_info({**log_context, "error": str(exc)}),
                )
            )
            raise AttestationError(
                f"Unable to prepare host-key policy for executor "
                f"{executor.address}:{executor.port}; refusing unpinned rental SSH"
            ) from exc

    async def _skip_probe_held_ports(self, executor_id: str, available_ports: dict, required_port_count: int) -> dict:
        """The backend's free ports less those a running port check holds, unless too few would be left."""
        try:
            held = await self.redis_service.probe_held_ports(executor_id)
        except Exception as e:
            logger.warning(f"probe-held ports unknown for executor {executor_id}: {str(e)[:100]}")
            return available_ports
        free = {port: mapping for port, mapping in available_ports.items() if port not in held}
        if len(free) == len(available_ports):
            return available_ports
        if len(free) < required_port_count:
            # shortcut: the pod may then clash with the probe; waiting for the release would delay the rental
            logger.warning(f"executor {executor_id}: a port check holds all but {len(free)} free ports, using them")
            return available_ports
        logger.info(f"executor {executor_id}: skipping {len(available_ports) - len(free)} ports a port check holds")
        return free

    async def _closed_pods_holding_ports(self, executor_id: str, pod_id: str, offered: set[int]) -> set[str]:
        """The other pods that claim an offered port although their rental is closed: a rent that ends a Spot pod sends
        no delete for it, and this create removes its container before `docker run`. Called before the executor lock:
        the backend takes 2 s to answer at p99."""
        try:
            claims = await self.redis_service.pending_pod_port_claims(executor_id)
        except Exception:
            return set()  # the read under the lock logs it
        names = sorted({f"{POD_CONTAINER_PREFIX}{pod}" for port, pod in claims if pod not in ("", pod_id) and port in offered})
        closed = await self._pods_with_closed_rental(names, {"executor_uuid": executor_id})
        return {name.removeprefix(POD_CONTAINER_PREFIX) for name in closed}

    async def _skip_sibling_pending_ports(
        self, executor_id: str, pod_id: str, available_ports: dict, pod_mapping: dict, closed_pods: set[str]
    ) -> dict:
        """The backend's free ports less those this validator gave another pod's create on the node that has not ended.
        The backend lists a pod's ports as busy only once its create reports, so two creates on one node read the same
        offer; SSH takes the highest free port and the rest the lowest, so both would get the same host ports. Not
        skipped when too few are left: those ports are held, and using them fails the bind."""
        try:
            claims = await self.redis_service.pending_pod_port_claims(executor_id)
        except Exception as e:
            logger.warning(f"pending pod ports unknown for executor {executor_id}: {str(e)[:100]}")
            return available_ports
        pending = {port for port, pod in claims if pod != pod_id and pod not in closed_pods}
        own = {mapping["external_port"] for mapping in pod_mapping.values()}
        free = {port: mapping for port, mapping in available_ports.items() if port not in pending or port in own}
        if len(free) < len(available_ports):
            logger.info(
                f"executor {executor_id}: skipping {len(available_ports) - len(free)} ports another pod's create holds"
            )
        return free

    async def _record_pending_pod_ports(self, executor_id: str, pod_id: str, external_ports: list[int]) -> None:
        try:
            await self.redis_service.record_pending_pod_ports(
                executor_id, external_ports, POD_PORTS_PENDING_TTL_SECONDS, pod_id=pod_id
            )
        except Exception as e:
            logger.warning(f"pending pod ports not recorded for executor {executor_id}: {str(e)[:100]}")

    async def generate_portMappings(
        self,
        miner_hotkey: str,
        executor_id: str,
        pod_id: UUID,
        internal_ports: list[int] | None = None,
        initial_port_count: int | None = None,
        enable_jupyter: bool | None = False,
        available_ports_raw: list[PayloadPortMapping] | None = None,
        pod_mapping_raw: list[PayloadPortMapping] | None = None,
        workload_kind: WorkloadKind | None = None,
    ) -> tuple[list[tuple[int, int, int]], tuple[int, int] | None]:
        UUID(executor_id)  # validates the id format, raises ValueError otherwise

        offered = {port.external_port for port in available_ports_raw or []}
        closed_pods = await self._closed_pods_holding_ports(executor_id, str(pod_id), offered)
        try:
            # Use distributed lock to prevent race conditions when allocating ports
            async with self.redis_service.acquire_executor_lock(executor_id):
                # Use port data from backend
                if available_ports_raw is not None and pod_mapping_raw is not None:
                    available_ports, pod_mapping = self._convert_payload_ports(available_ports_raw, pod_mapping_raw)
                    logger.info(f"Using port data from backend: {len(available_ports)} available, {len(pod_mapping)} pod mappings")
                else:
                    # No backend data provided - cannot proceed without port information
                    logger.error(f"No port data provided from backend for executor {executor_id}")
                    available_ports = {}
                    pod_mapping = {}

                # SSH, plus Jupyter when enabled; the renter's other ports take what the backend offered
                required_port_count = MIN_POD_PORT_COUNT + (1 if enable_jupyter else 0)
                # DAH-6376: a running port check binds its ports on the host network, and a pod given one of
                # them fails to bind it ("port is already allocated"). The backend's list does not know them.
                available_ports = await self._skip_probe_held_ports(executor_id, available_ports, required_port_count)
                available_ports = await self._skip_sibling_pending_ports(
                    executor_id, str(pod_id), available_ports, pod_mapping, closed_pods
                )
                if not pod_mapping and len(available_ports) < required_port_count:
                    logger.warning(
                        f"Insufficient ports available ({len(available_ports)}/{required_port_count}) "
                        f"for executor {executor_id}"
                    )
                    return [], None

                mappings = []
                reused_count = 0
                ssh_port = 22
                jupyter_port = 8888
                jupyter_port_map: tuple[int, int] | None = None

                user_defined = bool(internal_ports)
                if initial_port_count is not None and initial_port_count < 0:
                    # unset: a negative count would slice PREFERRED_POD_PORTS from its end; 0 stays SSH only
                    initial_port_count = None
                # a copy: the edits below must not reach the caller's list or the shared PREFERRED_POD_PORTS
                # one mapping per container port: a port listed twice is mapped once (CustomOptions.user_port_count counts the same way)
                docker_internal_ports = list(dict.fromkeys(internal_ports or self._get_preferred_ports(initial_port_count)))
                if ssh_port in docker_internal_ports:
                    docker_internal_ports.remove(ssh_port)
                docker_internal_ports.insert(0, ssh_port)

                if enable_jupyter:
                    if jupyter_port in docker_internal_ports:
                        docker_internal_ports.remove(jupyter_port)
                    docker_internal_ports.insert(1, jupyter_port)

                # Pre-strip every external_port that will be reused so the random.choice
                # / min branch below cannot pick a port still owned by pod_mapping.
                for port in docker_internal_ports:
                    if port in pod_mapping:
                        available_ports.pop(pod_mapping[port]["external_port"], None)

                for port in docker_internal_ports:
                    if port in pod_mapping:
                        port_mapping = pod_mapping[port]
                        mappings.append((port, port_mapping["internal_port"], port_mapping["external_port"]))
                        reused_count += 1
                        continue

                    if not len(available_ports):
                        break

                    filler_external_port = port + _FILLER_EXTERNAL_PORT_OFFSET
                    if (
                        workload_kind == WorkloadKind.FILLER
                        and user_defined
                        and port not in {ssh_port, jupyter_port}
                        and filler_external_port in available_ports
                    ):
                        docker_port = port
                        external_port = filler_external_port
                    elif port in available_ports:
                        docker_port = port
                        external_port = port
                    elif port == ssh_port or port == jupyter_port:
                        docker_port = port
                        external_port = max(available_ports.keys())
                    else:
                        external_port = random.choice(list(available_ports.keys())) if user_defined else min(available_ports.keys())
                        docker_port = port if user_defined else external_port

                    port_mapping = available_ports.pop(external_port)
                    mappings.append((docker_port, port_mapping["internal_port"], external_port))

                allocated_count = len(mappings) - reused_count
                logger.info(
                    f"Generated {len(mappings)} port mappings for pod {pod_id}: "
                    f"reused={reused_count}, allocated={allocated_count}, executor={executor_id}"
                )

                if enable_jupyter:
                    mapping = self._find_mapping_by_docker_port(mappings, jupyter_port)
                    if mapping:
                        jupyter_port_map = (mapping[0], mapping[2])

                # Port reservation now handled by backend; a port check reads these until the backend lists them
                await self._record_pending_pod_ports(executor_id, str(pod_id), [mapping[2] for mapping in mappings])

                return mappings, jupyter_port_map

        except (redis.exceptions.LockError, redis.exceptions.LockNotOwnedError) as e:
            logger.error(
                f"Failed to acquire or maintain lock for executor {executor_id} during port mapping generation: {e}",
                exc_info=True
            )
            # Return empty result to signal failure - caller should handle this case
            return [], None

    def _find_mapping_by_docker_port(self, mappings: list[tuple[int, int, int]], docker_port: int) -> tuple[int, int, int] | None:
        """Find a port mapping by docker port number."""
        return next((m for m in mappings if m[0] == docker_port), None)

    def _convert_payload_ports(
        self,
        available_ports_raw: list[PayloadPortMapping],
        pod_mapping_raw: list[PayloadPortMapping],
    ) -> tuple[dict[int, dict], dict[int, dict]]:
        """
        Convert payload port mappings to the format expected by generate_portMappings.

        Returns:
            - available_ports: dict[external_port, port_info_dict]
            - pod_mapping: dict[docker_port, port_info_dict]
        """
        available_ports: dict[int, dict] = {}
        for p in available_ports_raw:
            # Create a minimal port info dict with required fields
            port_info = {
                "internal_port": p.internal_port,
                "external_port": p.external_port,
                "docker_port": p.docker_port,
            }
            available_ports[p.external_port] = port_info

        pod_mapping: dict[int, dict] = {}
        for p in pod_mapping_raw:
            port_info = {
                "internal_port": p.internal_port,
                "external_port": p.external_port,
                "docker_port": p.docker_port,
            }
            # Use docker_port as key if available, otherwise fallback to external_port
            key = p.docker_port if p.docker_port is not None else p.external_port
            pod_mapping[key] = port_info

        return available_ports, pod_mapping

    async def execute_and_stream_logs(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        command: str,
        log_tag: str,
        log_text: str,
        log_extra: dict = {},
        timeout: int = 0,
        raise_exception: bool = True,
        stdin_data: str | None = None,
        check_exit_status: bool = False,
    ) -> tuple[bool, str]:
        """Run `command` over ssh, streaming its output to the pod log.

        A step fails on stderr output or on the streamer's `timeout`. With
        `check_exit_status=True` it also fails on any non-zero exit status,
        or none at all (the process ended on a signal): a command killed
        silently (`timeout -k` sends SIGKILL, exit 137, nothing on stderr)
        must not read as success. The default stays stderr-only because
        many callers run commands whose exit status is not a verdict.
        """
        logger.info(
            _m(
                log_text,
                extra=get_extra_info({
                    **log_extra,
                    "command": command,
                    "timeout_seconds": timeout,
                }),
            ),
        )

        await self.stream_log(log_text, "success", log_tag)

        status = True
        error = ''
        try:
            async with ssh_client.create_process(command) as process:
                if stdin_data is not None:
                    process.stdin.write(stdin_data)
                    process.stdin.write_eof()
                streamed = self._stream_process_output(
                    process, log_tag, check_exit_status=check_exit_status
                )
                if timeout != 0:
                    status, error = await asyncio.wait_for(streamed, timeout=timeout)
                else:
                    status, error = await streamed
        except TimeoutError:
            status = False
            error = STREAM_TIMEOUT_STDERR
            await self.stream_log(error, "error", log_tag)
            logger.warning(
                _m(
                    "Docker command timed out",
                    extra=get_extra_info({
                        **log_extra,
                        "command": command,
                        "timeout_seconds": timeout,
                        "log_text": log_text,
                    }),
                )
            )

        if not status and raise_exception:
            raise Exception(f"Failed {log_text}. command: {command} error: {error}")

        return status, error

    async def _stream_process_output(self, process, log_tag, check_exit_status: bool = False):
        status = True
        error = ''

        async for line in process.stdout:
            await self.stream_log(line.strip(), "success", log_tag)

        async for line in process.stderr:
            status = False
            error += line.strip() + "\n"
            await self.stream_log(line.strip(), "error", log_tag)

        if check_exit_status:
            # Both streams are at EOF; the exit status arrives with the
            # channel close, so wait for it before reading.
            await process.wait_closed()
            exit_status = process.exit_status
            if exit_status != 0:
                status = False
                if exit_status is None:
                    signal = getattr(process, "exit_signal", None)
                    detail = f"Process ended without an exit status (signal: {signal})"
                else:
                    detail = f"Process exited with status {exit_status}"
                error += detail + "\n"
                await self.stream_log(detail, "error", log_tag)

        return status, error

    async def handle_stream_logs(
        self,
        miner_hotkey,
        executor_id,
        pod_id,
    ):
        default_extra = {
            "miner_hotkey": miner_hotkey,
            "executor_uuid": executor_id,
            "pod_id": pod_id,
        }

        while True:
            finish_requested = self.log_stream_finish_requested.is_set()
            async with self.lock:
                logs_to_process = self.logs_queue[:]
                self.logs_queue.clear()

            if logs_to_process:
                batches = log_batches(logs_to_process)
                published = 0
                try:
                    for batch in batches:
                        await self.redis_service.publish(
                            STREAMING_LOG_CHANNEL,
                            {
                                "logs": batch,
                                "miner_hotkey": miner_hotkey,
                                "executor_uuid": executor_id,
                                "pod_id": pod_id,
                            },
                        )
                        published += 1

                    logger.info(
                        _m(
                            f"Successfully published {len(logs_to_process)} logs",
                            extra=get_extra_info(default_extra),
                        )
                    )

                except Exception as e:
                    # as before batching: a failed publish is not retried and its lines are lost. The rest of the
                    # pass is dropped too, so a Redis outage costs one publish timeout per pass, not one per batch;
                    # a requeue would resend a batch Redis took but did not acknowledge, and nothing dedupes it
                    dropped = sum(len(batch) for batch in batches[published:])
                    logger.error(
                        _m(
                            f"Error publishing log stream; dropped {dropped} log lines",
                            extra=get_extra_info({**default_extra, "error": str(e)}),
                        ),
                        exc_info=True,
                    )

            if finish_requested:
                break
            # publish first, then wait: the first line (the UI's SSH port) goes out at once, and
            # finish_stream_logs cuts the wait short so the last batch does too
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.log_stream_finish_requested.wait(), LOG_STREAM_INTERVAL)

        logger.info(
            _m(
                "Exit handle_stream_logs",
                extra=get_extra_info(default_extra),
            )
        )

    async def finish_stream_logs(self):
        self.log_stream_finish_requested.set()
        if self.log_task:
            await self.log_task

    async def check_container_running(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        container_name: str,
        timeout: int = 10,
        remove_every_filler: bool = False,
        default_extra: dict | None = None,
    ):
        """Check if the container is running.

        DAH-3980: ``remove_every_filler`` (a customer's create) lists the host in the same exec; once the
        container runs, every `filler_*` on that listing is removed and confirmed gone, or the create
        fails (_FillerBesideCustomerContainer). That covers a survivor of the sweep before `docker run`
        and a filler created since it. That exec's command is bounded, its channel open is not; a command
        that does not answer fails the create.
        """
        start_time = time.time()
        name_filter = shlex.quote(f"name={container_name}")
        command = f"/usr/bin/docker ps -q --filter {name_filter}"
        if remove_every_filler:
            command += f"; {_RUNNING_CHECK_LISTING_CMD}"
        while time.time() - start_time < timeout:
            if not remove_every_filler:
                result = await ssh_client.run(command)
                if result.stdout.strip():
                    return True
            else:
                try:
                    # the channel open is not bounded: a cancelled open that the host confirms later stays open,
                    # and a MaxSessions=1 sshd then refuses the failed-run cleanup's channels
                    result = await ssh_client.run(command, timeout=_PRERUN_HOST_PROBE_TIMEOUT_SECONDS)
                except TimeoutError as exc:
                    raise _FillerBesideCustomerContainer(
                        f"the running check's listing did not answer in {_PRERUN_HOST_PROBE_TIMEOUT_SECONDS} s"
                    ) from exc
                running, listing = _parse_running_check_with_listing(result.stdout or "")
                if running:
                    await self._remove_fillers_beside_customer_container(
                        ssh_client, default_extra or {}, container_name, listing
                    )
                    return True
            await asyncio.sleep(1)
        return False

    async def _remove_live_fillers_beside_customer_container(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        default_extra: dict,
        pod_name: str,
        fillers: list[str],
        ids: dict[str, str],
        exiting: set[str],
    ) -> None:
        logger.warning(
            _m(
                "Filler found beside a customer's running container; removing it",
                extra=get_extra_info({
                    **default_extra,
                    "event": FILLER_STILL_RUNNING_EVENT,
                    "reason": "found_after_docker_run",
                    "pod_name": pod_name,
                    "container_names": fillers,
                }),
            )
        )
        filler_ids = [ids[name] for name in fillers if name in ids]
        command = _remove_and_list_containers_command([ids.get(name, name) for name in fillers], [])
        try:
            # its channel open is not bounded, as the running check's
            result = await _MarkOwnRemovalsOnSubmit(ssh_client, filler_ids).run(
                command, check=False, timeout=_CUSTOMER_CONTAINER_REMOVAL_TIMEOUT_SECONDS
            )
        except Exception as exc:
            raise _FillerBesideCustomerContainer(
                f"docker rm -fv of {fillers} failed: {exc.__class__.__name__}"
            ) from exc
        _, listing_after = _parse_remove_and_list_containers(result.stdout or "")
        survivors = self._confirm_fillers_removed(
            default_extra=default_extra,
            pod_name=pod_name,
            removed_fillers=fillers,
            listing_after=listing_after,
        )
        if survivors:
            survivors = {name: survivors[name] for name in survivors if name not in exiting}
        if survivors is None:
            raise _FillerBesideCustomerContainer(f"the removal of {fillers} could not be confirmed")
        if survivors:
            raise _FillerBesideCustomerContainer(f"{sorted(survivors)} still on the host after docker rm -fv")

    async def _remove_fillers_beside_customer_container(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        default_extra: dict,
        pod_name: str,
        listing: ContainerListing | None,
    ) -> None:
        # the `filler_*` on a listing taken while the customer's container runs
        if listing is None:
            # read once more, the channel open unbounded as the running check's (_list_all_containers bounds it)
            try:
                result = await ssh_client.run(
                    _RUNNING_CHECK_LISTING_CMD, timeout=_PRERUN_HOST_PROBE_TIMEOUT_SECONDS
                )
            except Exception as exc:
                raise _FillerBesideCustomerContainer(
                    f"the host listing failed: {exc.__class__.__name__}"
                ) from exc
            _, listing = _parse_running_check_with_listing(result.stdout or "")
            if listing is None:
                raise _FillerBesideCustomerContainer("the host could not be listed to confirm no filler runs")
        names, ids = listing
        fillers = [name for name in names if name.startswith(FILLER_CONTAINER_PREFIX)]
        if not fillers:
            return
        # DAH-5012: a filler killed and exiting before `docker run` is still being removed by dockerd; another
        # rm would only wait on that removal, so it is logged and left to it
        exiting = [name for name in fillers if ids.get(name) in fillers_exiting_after_kill]
        if exiting:
            logger.warning(
                _m(
                    "Killed filler still being removed beside a customer's running container",
                    extra=get_extra_info({
                        **default_extra,
                        "event": FILLER_STILL_RUNNING_EVENT,
                        "reason": "killed_removal_in_progress",
                        "pod_name": pod_name,
                        "container_names": exiting,
                    }),
                )
            )
        to_remove = [name for name in fillers if name not in exiting]
        if to_remove:
            await self._remove_live_fillers_beside_customer_container(
                ssh_client, default_extra, pod_name, to_remove, ids, set(exiting)
            )
        # DAH-2356: a PEARL filler caps its GPUs before its `docker run`, possibly after this create's
        # last power restore; lifted only now that it is confirmed gone
        for name in fillers:
            try:
                await restore_filler_pod_gpu_power_limits(
                    ssh_client,
                    self.redis_service,
                    name.removeprefix(FILLER_CONTAINER_PREFIX),
                    log_extra=default_extra,
                    require_complete=True,
                )
            except GpuPowerRestoreStateError as exc:
                raise _FillerRestoreStateUnavailable(
                    f"GPU power restore state after removing {name} could not be confirmed"
                ) from exc
            except RuntimeError as exc:
                raise _FillerPowerRestoreFailed(
                    f"GPU power restoration after removing {name} could not be confirmed"
                ) from exc

    async def wait_for_port_check_containers(
        self,
        executor_info: ExecutorSSHInfo,
        miner_hotkey: str,
        keypair: bittensor.Keypair,
        private_key: str,
        *,
        ssh_client: asyncssh.SSHClientConnection | None = None,
        probed_container_names: tuple[str, ...] | None = None,
        is_filler_create: bool = False,
    ) -> PortCheckRemoval:
        """Force-remove lingering port-check / probe containers before a rental.

        DAH-6756: a filler (our own Default Job) removes none. Only a customer rental outranks a
        verification probe; a filler that removed the backend's running health_check_* failed that
        check ('sshd binary not found', SSH auth) and the node with it. A port the probe holds makes
        the filler's `docker run` take the port-allocated retry or fail, as a background start may.

        Matches two prefix patterns:
        - 'container_{miner_hotkey}_*' — validator DinD/port-check probes (hotkey-scoped,
          preserved for cross-miner isolation on shared physical hosts)
        - 'health_check_*' — backend executor_health_check probes (hotkey-agnostic,
          backend creates these without a hotkey segment — see DAH-1991)
        - 'port_test_*' — the validator's port verifier (--network=host, so its host ports
          are invisible to the listening-port probe)

        DAH-2272: rentals take priority over background verification. Rather than
        WAITING for a lingering probe to clear (the old max_retries/retry_delay
        sleep loop, which absorbed 60-120s into "Started in subnet"), any match is
        force-removed IMMEDIATELY so the rental never blocks on a probe. Safe
        because:
        - A DinD probe killed mid-flight is tolerated on the verification side:
          ``PortConnectivityCheck`` treats a sysbox downgrade during
          ``renting_in_progress`` as inconclusive and keeps the last known value,
          so the miner is not penalised and the next verification cycle
          re-measures.
        - Any residual port-bind race is caught downstream by the 90s
          "port is already allocated" docker-create retry.

        DAH-2018: when the caller already holds an open SSH connection, pass it in
        via ``ssh_client`` to reuse the session (avoids a second connect and a
        wider TOCTOU gap); ``create_container`` calls it right before ``docker run``. DAH-3980:
        with the pre-run host probe on, it passes the listing the probe took at SSH connect and
        lists live only after ``docker run`` is refused a port.

        Args:
            executor_info: Executor SSH connection info (ignored when
                ``ssh_client`` is provided).
            miner_hotkey: The miner's hotkey used to scope the container_* filter.
            keypair: Bittensor keypair for decrypting private key (ignored when
                ``ssh_client`` is provided).
            private_key: Encrypted SSH private key (ignored when ``ssh_client``
                is provided).
            ssh_client: Optional pre-opened SSH session to reuse.
            probed_container_names: The same listing, already read by the pre-run host probe;
                None runs the listing here.

        Returns:
            PortCheckRemoval(removed, message). Removal is best-effort and the
            rental proceeds regardless:
            - (False, "No port check containers found")
            - (True, "Port check containers forcefully removed")
            - (False, "Port check containers listed but none removed")
            - (False, "Unable to check for port check containers, proceeding")
        """
        if is_filler_create:
            return PortCheckRemoval(False, "Filler create leaves probe containers running")
        listing_command = port_check_containers_command(miner_hotkey)

        async def _run_checks(client: asyncssh.SSHClientConnection) -> PortCheckRemoval:
            if probed_container_names is None:
                result = await client.run(listing_command)
                names = [n for n in (result.stdout or "").strip().split("\n") if n]
            else:
                names = list(probed_container_names)

            if not names:
                return PortCheckRemoval(False, "No port check containers found")

            # Found lingering probe container(s). Force-remove IMMEDIATELY and let
            # the rental proceed — the customer-facing create request must not wait
            # on a verification/health-check probe (DAH-2272). Filter UNCHANGED:
            # targets BOTH container_{hotkey}_* AND health_check_*; do NOT narrow
            # to hotkey-only — the old retry loop could never clear a foreign
            # health_check_*, so removal is the only path that frees the port
            # (see DAH-2272 ADR).
            logger.warning(
                _m(
                    "port_check_force_removed",
                    extra=get_extra_info({
                        "miner_hotkey": miner_hotkey,
                        "context": "wait_for_port_check_containers",
                        "container_names": names,
                    }),
                )
            )

            remove_cmd = (
                f"/usr/bin/docker ps -q {port_check_container_filters(miner_hotkey)} "
                "| xargs -r /usr/bin/docker rm -fv"
            )
            removal = await client.run(remove_cmd)
            # docker rm prints each container it removed; a listed probe that has exited since, or a
            # failed rm, prints nothing, and the caller must not count on a freed port
            if not (removal.stdout or "").strip():
                return PortCheckRemoval(False, "Port check containers listed but none removed")

            logger.info("Forced removal of stale port check containers completed")
            return PortCheckRemoval(True, "Port check containers forcefully removed")

        if ssh_client is not None:
            try:
                return await _run_checks(ssh_client)
            except Exception as e:
                logger.error(f"Error checking for port check containers: {e}")
                return PortCheckRemoval(False, "Unable to check for port check containers, proceeding")

        # No reusable session — open a dedicated SSH connection.
        decrypted_key = self.ssh_service.decrypt_payload(keypair.ss58_address, private_key)
        pkey = asyncssh.import_private_key(decrypted_key)
        try:
            # DAH-2272: this early port-check connect is the one whose stall got
            # absorbed into "Started in subnet"; phase-time it so a future stall
            # is attributable to network (TCP) vs. remote sshd (login).
            async with connect_with_phase_timing(
                log_extra={
                    "miner_hotkey": miner_hotkey,
                    "executor_ip_address": executor_info.address,
                    "context": "wait_for_port_check_containers",
                },
                host=executor_info.address,
                port=executor_info.ssh_port,
                username=executor_info.ssh_username,
                client_keys=[pkey],
                known_hosts=None,
            ) as new_client:
                return await _run_checks(new_client)
        except Exception as e:
            logger.error(f"Error connecting to check for port check containers: {e}")
            # If we can't connect, assume it's safe to proceed
            return PortCheckRemoval(False, "Unable to check for port check containers, proceeding")

    async def remove_fillers_at_ssh_connect(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        default_extra: dict,
        pod_name: str,
        active_volume_names: list[str] | None,
    ) -> FillerRemovalAtSshConnect:
        """DAH-3980: a customer create's `filler_*` removal, started as soon as the SSH session is up
        so the kill overlaps the image inspect and the host probes. The same removal and confirmation
        as the cleanup step's, which skips the instances returned here; a listing that cannot be read
        returns none and leaves every filler to that step."""
        names_on_host, listed_ids = await self._list_all_containers(ssh_client) or ((), {})
        filler_names_on_host = [name for name in names_on_host if name.startswith(FILLER_CONTAINER_PREFIX)]
        if not filler_names_on_host:
            return FillerRemovalAtSshConnect(
                listed_id_by_filler_name={}, removed_cleanly_without_volume_rm=False
            )
        logger.info(
            _m(
                "Removing fillers at SSH connect",
                extra=get_extra_info({**default_extra, "container_names": filler_names_on_host}),
            )
        )
        protected_volumes = set(active_volume_names or [])
        volumes_to_remove = [
            volume_name
            for name in filler_names_on_host
            if (volume_name := f"volume_{name.removeprefix(FILLER_CONTAINER_PREFIX)}") not in protected_volumes
        ]
        removed_cleanly = await self._remove_stale_containers(
            ssh_client,
            default_extra,
            pod_name,
            filler_names_on_host,
            True,
            volumes_to_remove,
            {name: listed_ids[name] for name in filler_names_on_host if name in listed_ids},
        )
        return FillerRemovalAtSshConnect(
            listed_id_by_filler_name={name: listed_ids.get(name, "") for name in filler_names_on_host},
            removed_cleanly_without_volume_rm=removed_cleanly and not volumes_to_remove,
        )

    async def clean_existing_containers(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        default_extra: dict,
        pod_name: str,
        sleep: int = 0,
        clear_volume: bool = True,
        active_container_names: list[str] | None = None,
        active_volume_names: list[str] | None = None,
        host_probe: PrerunHostProbe | None = None,
        remove_every_filler: bool = False,
        keep_every_filler: bool = False,
        report: ContainerCleanupReport | None = None,
        removed_at_ssh_connect: dict[str, str] | None = None,
        refuse_before_removal: Callable[[list[str]], None] | None = None,
    ) -> list[str]:
        """Force-remove stale pod_/filler_ containers (and their volumes); returns the names removed.

        DAH-5392: an unlisted `pod_*` other than ``pod_name`` is removed (with its volume) only when the
        backend confirms its rental closed: a create that waited may sweep after a newer create on the
        same node, whose pod its older ``active_container_names`` do not name.

        DAH-3257: ``host_probe`` supplies the `docker ps -a` listing; the removals still run here.

        ``refuse_before_removal`` gets the listing's names before anything is removed and may raise to
        stop the create there (a filler create on a host with a pod it was not told of).

        DAH-3980: ``removed_at_ssh_connect`` holds the fillers `remove_fillers_at_ssh_connect` already
        removed (or tried to), each with the ID it was listed under: the listing may predate that
        removal, and such an instance is never removed twice; a same-name filler listed under another
        ID was created since, and goes. The host is then listed again rather than read from ``host_probe``:
        a filler created again under that name after the probe would carry the removed ID there and be kept.

        DAH-3706: ``remove_every_filler`` (a customer's create) treats every `filler_*` as stale
        whatever ``active_container_names`` says -- a paying pod never shares the node with a
        filler, and a backend whose stop did not confirm may still list one. The removal is then
        re-read from `docker ps -a`; a filler that survived is reported as FILLER_STILL_RUNNING
        (typed fields, countable) and the create goes on: the running check after `docker run`
        removes it again or fails the create.

        ``keep_every_filler`` (the rental probe beside a filler) treats no `filler_*` as stale,
        listed or not, and so removes neither a filler nor its volume.

        A stale container whose full ID the listing carried is removed by that ID, so a same-name
        container created after the listing is left alone; own_sweep_removals records each such ID
        before its `rm` is sent. A name listed without an ID is removed by name and not recorded.
        """
        if host_probe is not None and host_probe.container_names is not None and not removed_at_ssh_connect:
            all_names: list[str] = list(host_probe.container_names)
            listed_ids = dict(host_probe.container_ids)
        else:
            result = await ssh_client.run(DOCKER_PS_ALL_NAMES_IDS_CMD)
            names, listed_ids = parse_container_listing((result.stdout or "").splitlines())
            all_names = list(names)
        if refuse_before_removal is not None:
            refuse_before_removal(all_names)
        if all_names:
            # Optional pre-GC delay (default 0). DAH-1524 removed the 10s
            # deploy-path sleep; the port-race it hedged is now covered by
            # wait_for_port_check_containers + the 90s docker-run retry budget.
            if sleep:
                await asyncio.sleep(sleep)

            active_set = set(active_container_names) if active_container_names else set()
            if remove_every_filler:
                active_set = {name for name in active_set if not name.startswith(FILLER_CONTAINER_PREFIX)}
            # DAH-2740: a sibling create on the same host sweeps while an edit's parked container is
            # the customer's only copy; the parked twin of every active pod name is protected too
            active_set |= {
                f"{name}{suffix}" for name in active_set if name.startswith(POD_CONTAINER_PREFIX) for suffix in PARKED_SUFFIXES
            }
            active_volume_set = set(active_volume_names) if active_volume_names else set()
            removed_id_by_filler_name = removed_at_ssh_connect or {}
            pod_containers = [
                name for name in all_names
                if name == pod_name
                or name.startswith(POD_CONTAINER_PREFIX)
                or (name.startswith(FILLER_CONTAINER_PREFIX) and not keep_every_filler)
            ]
            stale_containers = []
            for name in pod_containers:
                if name in active_set:
                    continue
                removed_id = removed_id_by_filler_name.get(name)
                # the same instance (or one listed without an ID) was removed at SSH connect
                if removed_id is not None and listed_ids.get(name) in (None, removed_id):
                    continue
                stale_containers.append(name)
            # DAH-5392: an unlisted pod_* may be a newer create's pod on a split node (this create's list was
            # built before it); it goes only when the backend confirms its rental closed
            unlisted_pods = [name for name in stale_containers if name != pod_name and name.startswith(POD_CONTAINER_PREFIX)]
            if unlisted_pods:
                closed = await self._pods_with_closed_rental(unlisted_pods, default_extra)
                closed -= await self._pods_the_backend_retains(closed, default_extra)
                stale_containers = [name for name in stale_containers if name not in unlisted_pods or name in closed]
            container_names = " ".join(shlex.quote(name) for name in stale_containers)
            if not container_names:
                return []

            logger.info(
                _m(
                    "Cleaning existing docker containers",
                    extra=get_extra_info({
                        **default_extra,
                        "container_names": container_names,
                        "active_containers": list(active_set),
                        "remove_every_filler": remove_every_filler,
                    }),
                ),
            )

            volumes_to_remove = []
            if clear_volume:
                for name in stale_containers:
                    volume_id = name
                    for prefix in (POD_CONTAINER_PREFIX, FILLER_CONTAINER_PREFIX):
                        if name.startswith(prefix):
                            volume_id = name.removeprefix(prefix)
                            break
                    volume_name = f"volume_{volume_id}"
                    if volume_name not in active_volume_set:
                        volumes_to_remove.append(volume_name)

            removed_cleanly = await self._remove_stale_containers(
                ssh_client,
                default_extra,
                pod_name,
                stale_containers,
                remove_every_filler,
                volumes_to_remove,
                {name: listed_ids[name] for name in stale_containers if name in listed_ids},
            )
            if report is not None:
                report.removed_cleanly_without_volume_rm = removed_cleanly and not volumes_to_remove
            return stale_containers
        return []

    async def _pods_with_closed_rental(self, names: list[str], default_extra: dict) -> set[str]:
        """The ``names`` whose rental the backend confirms closed, plus names that are not `pod_<uuid>` (the
        backend names every pod it creates after the pod's uuid, so such a name is no newer create's pod).
        No backend client, no answer, an error or a timeout keeps the pod: a removal cannot be undone.
        At most MAX_UNLISTED_POD_LOOKUPS pods are asked about per sweep; the rest are kept unchecked."""
        lookups = skipped = 0

        # one deadline for the whole sweep, so a long list never multiplies a stalled backend's wait on the create
        deadline = asyncio.get_running_loop().time() + _POD_RENTAL_ACTIVE_TIMEOUT_SECONDS

        async def closed(name: str) -> bool:
            nonlocal lookups, skipped
            pod_id = unparked_name(name).removeprefix(POD_CONTAINER_PREFIX)
            try:
                UUID(pod_id)
            except ValueError:
                return True
            # past the deadline no read starts: an expired timeout only cancels on the next loop turn, after the request began
            if self.backend_client is None or asyncio.get_running_loop().time() >= deadline:
                return False
            if lookups >= MAX_UNLISTED_POD_LOOKUPS:
                skipped += 1
                return False
            lookups += 1
            try:
                async with asyncio.timeout_at(deadline):
                    answer = await self.backend_client.get_pod_rental_active(pod_id)
            except Exception as exc:
                logger.warning(
                    _m(
                        "Unlisted pod kept: its rental could not be read",
                        extra=get_extra_info({**default_extra, "container_name": name, "error_type": exc.__class__.__name__}),
                    )
                )
                return False
            return answer is not None and answer.allows_container_cleanup()

        # a fixed number of workers share the list, so tasks and timers stay bounded however many names it holds
        pending = iter(names)
        answer_by_name: dict[str, bool] = {}

        async def read_some() -> None:
            for name in pending:
                answer_by_name[name] = await closed(name)

        await asyncio.gather(*(read_some() for _ in range(min(_POD_RENTAL_READS_AT_ONCE, len(names)))))
        answers = [answer_by_name[name] for name in names]
        if skipped:
            logger.warning(_m("Unlisted pod lookups capped for this sweep; the rest are kept unchecked", extra=get_extra_info({**default_extra, "lookup_cap": MAX_UNLISTED_POD_LOOKUPS, "unchecked_count": skipped})))
        kept = [name for name, is_closed in zip(names, answers) if not is_closed]
        if kept:
            logger.info(_m("Keeping unlisted pods whose rental is not confirmed closed", extra=get_extra_info({**default_extra, "container_names": kept})))
        return {name for name, is_closed in zip(names, answers) if is_closed}

    async def _pods_the_backend_retains(self, names: set[str], default_extra: dict) -> set[str]:
        """The `pod_<uuid>` names in ``names`` the stale sweep must keep although their rental closed: the old
        container of a pod moved off this node, which the backend keeps here until its removal time and lists in
        the fleet snapshot's retained_container_names (the reapers keep the same list). A snapshot that cannot be
        read in time, or one that lists nothing anywhere in the fleet, keeps all of them: a removal cannot be undone."""
        pods = set()
        for name in names:
            try:
                UUID(unparked_name(name).removeprefix(POD_CONTAINER_PREFIX))
            except ValueError:
                continue
            pods.add(name)
        if not pods:
            return set()
        snapshot = None
        try:
            async with asyncio.timeout(_POD_RENTAL_ACTIVE_TIMEOUT_SECONDS):
                snapshot = await self.backend_client.get_rented_executors_now()
        except Exception as exc:
            logger.warning(_m("Retained pod list could not be read", extra=get_extra_info({**default_extra, "error_type": exc.__class__.__name__})))
        # an empty fleet answer is a backend hiccup to the reapers (rented_list_unknown_reason), so it keeps them here too
        if (unknown_reason := rented_list_unknown_reason(snapshot)) is not None:
            if snapshot is not None:
                logger.warning(_m("Retained pod list is untrusted; keeping every closed unlisted pod", extra=get_extra_info({**default_extra, "reason": unknown_reason})))
            kept = pods
        else:
            retained = set(snapshot.retained_container_names)
            kept = {name for name in pods if name in retained or unparked_name(name) in retained}
        if kept:
            logger.info(_m("Keeping unlisted pods the backend retains on this node", extra=get_extra_info({**default_extra, "container_names": sorted(kept)})))
        return kept

    @staticmethod
    async def _remove_volumes(ssh_client: asyncssh.SSHClientConnection, volume_names: list[str]) -> None:
        await retry_ssh_command(ssh_client, DockerCommand.volume_remove(*volume_names), 'clean_existing_containers')

    async def _remove_stale_containers(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        default_extra: dict,
        pod_name: str,
        stale_containers: list[str],
        remove_every_filler: bool,
        volumes_to_remove: list[str],
        listed_ids: dict[str, str],
    ) -> bool:
        """`docker rm -fv` the stale containers (by ``listed_ids``, by name where none was listed), then
        `docker volume rm` the given volumes. A customer create (DAH-3706) uses the tolerant rm and then
        confirms that no filler survived; True only when that rm exited 0 at once and the confirmation
        lists no filler. The listed IDs are marked as ours when their `rm` is sent. After a replacement filler's rm, the
        volume rm runs again."""
        targets = [listed_ids.get(name, name) for name in stale_containers]
        if not remove_every_filler:
            await self._rm_containers(ssh_client, targets, own_ids=listed_ids.values())
            if volumes_to_remove:
                await self._remove_volumes(ssh_client, volumes_to_remove)
            return False

        # one deadline for the whole customer cleanup: the steps after the first removal get what is left of it
        cleanup_deadline = asyncio.get_running_loop().time() + _CUSTOMER_CONTAINER_REMOVAL_TIMEOUT_SECONDS
        removed_at_once, listing_after = await self._remove_stale_containers_tolerantly(
            ssh_client, default_extra, stale_containers, targets, volumes_to_remove, cleanup_deadline,
            own_ids=list(listed_ids.values()),
        )
        removed_fillers = [name for name in stale_containers if name.startswith(FILLER_CONTAINER_PREFIX)]
        if not removed_fillers:
            return False
        survivors = self._confirm_fillers_removed(
            default_extra=default_extra,
            pod_name=pod_name,
            removed_fillers=removed_fillers,
            listing_after=listing_after,
        )
        # a filler retry's new container under a removed filler's name: not the instance listed,
        # but a customer's node keeps no filler, so it goes too, by its own ID
        replacements = {
            name: container_id
            for name, container_id in (survivors or {}).items()
            if container_id and name in listed_ids and container_id != listed_ids[name]
        }
        if replacements:
            await self._remove_replacement_fillers(
                ssh_client, default_extra, pod_name, replacements, cleanup_deadline
            )
            # a replacement mounts its filler's volume_<id>, so the volume rm before its removal found it in use
            if volumes_to_remove:
                try:
                    async with asyncio.timeout_at(cleanup_deadline):
                        await self._remove_volumes(ssh_client, volumes_to_remove)
                except TimeoutError as exc:
                    raise Exception(
                        "[clean_existing_containers] the volume rm after a replacement filler's removal did not "
                        f"finish in {_CUSTOMER_CONTAINER_REMOVAL_TIMEOUT_SECONDS} s"
                    ) from exc
            return False
        return removed_at_once and survivors == {}

    async def _remove_replacement_fillers(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        default_extra: dict,
        pod_name: str,
        replacements: dict[str, str],
        cleanup_deadline: float,
    ) -> None:
        """`docker rm -fv` the replacement fillers by their IDs (one attempt), then confirm again, both within
        the cleanup's ``cleanup_deadline``. Their IDs are ours once the `rm` is handed to SSH, as in the
        sweep, whatever the `rm` answers or the confirmation lists. A timeout fails the create like the
        first removal's; any other failure is logged, a filler that still survives is reported by the
        confirmation, and the create goes on."""
        ids = list(replacements.values())
        try:
            async with asyncio.timeout_at(cleanup_deadline):
                await self._rm_containers(ssh_client, ids, max_attempts=1, own_ids=ids)
        except TimeoutError as exc:
            raise Exception(
                "[clean_existing_containers] docker rm -fv of a replacement filler did not finish in "
                f"{_CUSTOMER_CONTAINER_REMOVAL_TIMEOUT_SECONDS} s"
            ) from exc
        except Exception as exc:
            logger.warning(
                _m(
                    "docker rm -fv of a replacement filler failed",
                    extra=get_extra_info({
                        **default_extra,
                        "container_names": list(replacements),
                        "error_type": exc.__class__.__name__,
                    }),
                )
            )
        try:
            async with asyncio.timeout_at(cleanup_deadline):
                listing_after = await self._list_all_containers(ssh_client)
        except TimeoutError as exc:
            raise Exception(
                "[clean_existing_containers] the listing after a replacement filler's docker rm -fv did not "
                f"finish in {_CUSTOMER_CONTAINER_REMOVAL_TIMEOUT_SECONDS} s"
            ) from exc
        self._confirm_fillers_removed(
            default_extra=default_extra,
            pod_name=pod_name,
            removed_fillers=list(replacements),
            listing_after=listing_after,
        )

    @staticmethod
    def _confirm_fillers_removed(
        default_extra: dict,
        pod_name: str,
        removed_fillers: list[str],
        listing_after: ContainerListing | None,
    ) -> dict[str, str] | None:
        """Check the `docker ps -a` listing read after a customer create's filler removal; log and
        return any surviving filler, each name with the full ID it is listed under ("" when none).

        A listing that could not be read (None: failed, timed out, exited non-zero) is logged as
        well and returns None -- the confirmation never raises; the caller decides.
        """
        if listing_after is None:
            logger.warning(
                _m(
                    "Unable to confirm the filler removal before the customer's create",
                    extra=get_extra_info({
                        **default_extra,
                        "pod_name": pod_name,
                        "container_names": removed_fillers,
                    }),
                )
            )
            return None
        names_after, ids_after = listing_after
        survivors = {
            name: ids_after.get(name, "") for name in names_after if name.startswith(FILLER_CONTAINER_PREFIX)
        }
        if survivors:
            logger.warning(
                _m(
                    "Filler still running on a node a customer rents after docker rm -fv",
                    extra=get_extra_info({
                        **default_extra,
                        "event": FILLER_STILL_RUNNING_EVENT,
                        "reason": "validator_rm_survived",
                        "pod_name": pod_name,
                        "container_names": list(survivors),
                        "removed_fillers": removed_fillers,
                    }),
                )
            )
        return survivors

    async def _remove_stale_containers_tolerantly(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        default_extra: dict,
        stale_containers: list[str],
        targets: list[str],
        volumes_to_remove: list[str],
        cleanup_deadline: float,
        own_ids: Iterable[str] = (),
    ) -> CustomerContainerRemoval:
        """`docker rm -fv` for a customer create (DAH-3706): one attempt, then the host decides.

        DAH-3980: the rm, the listing and the volume rm travel as one command, bounded by
        _CUSTOMER_CONTAINER_REMOVAL_TIMEOUT_SECONDS; a timeout fails the create at the cleanup step.
        A filler whose backend delete landed between the listing and the rm makes `docker rm -f` exit
        non-zero for a name that is already gone; retrying that 5x10 s would stall the customer's create
        for nothing. So on an rm error the listing decides: names already gone are not an error; names
        still there get retry_ssh_command's attempts (and raise as before), and the volume rm runs again
        after them. Those steps, the listings among them, share ``cleanup_deadline``; a timeout fails the
        create too. A listing that cannot be read even on its own re-raises the rm error. A
        listed ID is looked for by that ID: a same-name container created since is not a stale one.
        ``own_ids`` are marked as ours when a command carrying their `rm` is sent.
        """
        own_ids = list(own_ids)
        command = _remove_and_list_containers_command(targets, volumes_to_remove)
        fillers_only = bool(stale_containers) and all(
            name.startswith(FILLER_CONTAINER_PREFIX) for name in stale_containers
        )
        # a volume rm cut short would be left on the host: only a removal without one is settled early
        rm_timeout = (
            _FILLER_ONLY_RM_TIMEOUT_SECONDS
            if fillers_only and not volumes_to_remove
            else _CUSTOMER_CONTAINER_REMOVAL_TIMEOUT_SECONDS
        )
        rm_deadline = min(cleanup_deadline, asyncio.get_running_loop().time() + rm_timeout)
        started = time.monotonic()
        timeout_error: TimeoutError | None = None
        rm_stderr = None
        try:
            # asyncssh's timeout= bounds only the command, not its channel open
            async with asyncio.timeout_at(rm_deadline):
                result = await (_MarkOwnRemovalsOnSubmit(ssh_client, own_ids) if own_ids else ssh_client).run(
                    command, check=False, timeout=rm_timeout
                )
        except TimeoutError as exc:
            timeout_error = exc
            rm_exit_status, listing_after = None, None
        except Exception as exc:
            rm_error: Exception = exc
            rm_exit_status, listing_after = None, None
        else:
            rm_exit_status, listing_after = _parse_remove_and_list_containers(result.stdout or "")
            rm_stderr = (result.stderr or "").strip()[:500]
            rm_error = Exception(
                f"[clean_existing_containers] command: {command} exit_code {rm_exit_status}, "
                f"stderr: {(result.stderr or '').strip()}"
            )
        logger.info(
            _m(
                "customer_container_removal",
                extra=get_extra_info({
                    **default_extra,
                    "removal_ms": int((time.monotonic() - started) * 1000),
                    "rm_exit_status": rm_exit_status,
                    "listing_read": listing_after is not None,
                    "volume_rm": bool(volumes_to_remove),
                }),
            )
        )
        if timeout_error is not None:
            if fillers_only:
                return await self._settle_stuck_filler_removal(
                    ssh_client, default_extra, stale_containers, targets, timeout_error, cleanup_deadline
                )
            raise Exception(
                f"[clean_existing_containers] docker rm -fv did not finish in {_CUSTOMER_CONTAINER_REMOVAL_TIMEOUT_SECONDS} s"
            ) from timeout_error
        if rm_exit_status == 0:
            return CustomerContainerRemoval(True, listing_after)

        try:
            async with asyncio.timeout_at(cleanup_deadline):
                if listing_after is None:
                    listing_after = await self._list_all_containers(ssh_client)
                    if listing_after is None:
                        raise rm_error
                names_on_host, ids_on_host = listing_after
                on_host = set(names_on_host) | set(ids_on_host.values())
                still_present = [target for target in targets if target in on_host]
                if not still_present:
                    logger.info(
                        _m(
                            "docker rm -fv reported an error but every stale container is gone; continuing",
                            extra=get_extra_info({**default_extra, "container_names": stale_containers}),
                        ),
                    )
                else:
                    logger.info(
                        _m(
                            "docker rm -fv failed with containers still on the host; retrying those",
                            # why dockerd refused: a retry that then hangs left no cause (9, 12 Nov)
                            extra=get_extra_info({
                                **default_extra,
                                "container_names": still_present,
                                "rm_stderr": rm_stderr,
                            }),
                        ),
                    )
                    await self._rm_containers(
                        ssh_client, still_present, own_ids=[i for i in own_ids if i in still_present]
                    )
                    listing_after = await self._list_all_containers(ssh_client)
                if volumes_to_remove:
                    await self._remove_volumes(ssh_client, volumes_to_remove)
        except TimeoutError as exc:
            # DAH-5012 (22 Oct 22:32Z, 8x aad247c2): the rm of our filler can also exit 1 and then its retry hang
            if stale_containers and all(name.startswith(FILLER_CONTAINER_PREFIX) for name in stale_containers):
                return await self._settle_stuck_filler_removal(
                    ssh_client, default_extra, stale_containers, targets, exc, cleanup_deadline
                )
            raise Exception(
                "[clean_existing_containers] the steps after a failed docker rm -fv did not finish in "
                f"{_CUSTOMER_CONTAINER_REMOVAL_TIMEOUT_SECONDS} s"
            ) from exc
        return CustomerContainerRemoval(False, listing_after)

    async def _settle_stuck_filler_removal(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        default_extra: dict,
        fillers: list[str],
        targets: list[str],
        timeout_error: TimeoutError,
        cleanup_deadline: float,
    ) -> CustomerContainerRemoval:
        """DAH-5012: a customer create's `docker rm -fv` of our fillers did not finish in time. In prod (22 Oct,
        ENGY_TEE fillers on 8x B300) dockerd kept removing them: one went 62 s after the rm was sent, the
        other's removal was still "in progress" at 66 s. Waiting longer only makes the customer wait (#1809).

        So the filler processes are killed directly and read once (bounded): when dockerd is visible and every
        process left is exiting (PF_EXITING, or a zombie) the filler can run nothing more, dockerd finishes
        the removal, and the create goes on. Otherwise the create fails at its own step,
        FILLER_REMOVAL_STUCK_STEP, not at `container_cleanup`: the stuck container is ours.

        Before failing, `docker rm -fv` is sent again with the listing until ``cleanup_deadline``: a filler gone
        from it is removed (28 Oct, 8x B300: its processes sat in D state on a FUSE lookup, SIGKILL still
        pending). dockerd gives up an rm whose kill does not land in time and never retries it: the killed
        filler stays listed, stopped, until another rm, which then removes it in seconds. A probe that cannot
        be read at all (its SSH exec not answered in time) takes the same re-list: it proves nothing either way."""
        error = (
            f"[clean_existing_containers] docker rm -fv of filler {fillers} did not finish in time"
        )
        # a daemon that no longer answers will not finish the rm: fail now as the host's fault, not at the deadline
        try:
            await self._require_host_docker_answers(ssh_client)
        except (asyncssh.Error, OSError, SshSessionMayStillBeTakenError):
            pass  # a lost connection or no channel says nothing about dockerd: the probe and re-list below decide
        try:
            # asyncssh's timeout= bounds only the command, not its channel open
            async with asyncio.timeout(_STUCK_FILLER_PROBE_TIMEOUT_SECONDS):
                result = await ssh_client.run(
                    _kill_and_read_filler_processes_command(targets),
                    check=False,
                    timeout=_STUCK_FILLER_PROBE_TIMEOUT_SECONDS,
                )
        except Exception as exc:
            logger.warning(
                _m(
                    "Stuck filler removal: the filler processes could not be read",
                    extra=get_extra_info({
                        **default_extra,
                        "container_names": fillers,
                        "error_type": exc.__class__.__name__,
                    }),
                )
            )
            # an unread probe says nothing about the filler: the listing at the deadline decides, as below
            listing = await self._listing_once_gone(ssh_client, targets, cleanup_deadline)
            if listing is None:
                raise _FillerRemovalStuck(f"{error}; its processes could not be read") from timeout_error
            logger.info(
                _m(
                    "Stuck filler removed by dockerd before the customer create's cleanup deadline",
                    extra=get_extra_info({**default_extra, "container_names": fillers}),
                )
            )
            return CustomerContainerRemoval(False, listing)
        lines = (result.stdout or "").splitlines()
        host_pid_view, processes = _parse_stuck_filler_processes(result.stdout or "")
        # a filler listed without an ID cannot be found by its cgroup
        all_found_by_id = not set(targets) & set(fillers)
        exiting = host_pid_view and all_found_by_id and all(process.exiting for process in processes)
        logger.warning(
            _m(
                "Filler removal timed out on a customer create",
                extra=get_extra_info({
                    **default_extra,
                    "event": FILLER_STILL_RUNNING_EVENT,
                    "reason": "rm_timed_out",
                    "container_names": fillers,
                    "host_pid_view": host_pid_view,
                    "processes": [process._asdict() for process in processes[:20]],
                    "stacks": [line.split("\t", 2)[1:] for line in lines if line.startswith("STACK\t")][:20],
                    "dirty_writeback": [line for line in lines if line.startswith(("Dirty:", "Writeback:"))],
                    "exiting": exiting,
                }),
            )
        )
        if not exiting:
            listing = await self._listing_once_gone(ssh_client, targets, cleanup_deadline)
            if listing is None:
                raise _FillerRemovalStuck(f"{error}; a filler process is not exiting after SIGKILL") from timeout_error
            logger.info(
                _m(
                    "Stuck filler removed by dockerd before the customer create's cleanup deadline",
                    extra=get_extra_info({**default_extra, "container_names": fillers}),
                )
            )
            return CustomerContainerRemoval(False, listing)
        fillers_exiting_after_kill.update(targets)
        if (own := _exiting_fillers_of_create.get()) is not None:
            own.update(dict.fromkeys(targets, cleanup_deadline))
        return CustomerContainerRemoval(False, await self._list_all_containers(ssh_client))

    async def _listing_once_gone(
        self, ssh_client: asyncssh.SSHClientConnection, targets: list[str], deadline: float
    ) -> ContainerListing | None:
        """The host listing once none of ``targets`` is on it, `docker rm -fv` of them sent again with each
        listing every few seconds until ``deadline``; None if they are still listed (or the host cannot be
        listed) by then."""
        loop = asyncio.get_running_loop()
        while (remaining := deadline - loop.time()) > 0:
            await asyncio.sleep(min(_STUCK_FILLER_RELIST_SECONDS, remaining))
            try:
                # asyncssh's timeout= bounds only the command, not its channel open
                async with asyncio.timeout_at(deadline):
                    result = await ssh_client.run(
                        _remove_and_list_containers_command(targets, []),
                        check=False,
                        timeout=max(deadline - loop.time(), 0.001),
                    )
            except TimeoutError:
                return None
            except Exception:
                continue
            listing = _parse_remove_and_list_containers(result.stdout or "").listing_after_rm
            if listing is not None and not set(targets) & (set(listing[0]) | set(listing[1].values())):
                return listing
        return None

    async def _wait_for_exiting_fillers_gone(
        self, ssh_client: asyncssh.SSHClientConnection, default_extra: dict
    ) -> None:
        """DAH-8174: the fillers this create killed and let exit (DAH-5012/5019) hold the GPU until dockerd
        finishes them, so the rental-start power read races them; wait for them to leave the listing, within the
        cleanup deadline the kill already had. Past it the create goes on as before."""
        exiting = _exiting_fillers_of_create.get()
        if not exiting:
            return
        listing = await self._listing_once_gone(ssh_client, list(exiting), max(exiting.values()))
        logger.info(
            _m(
                "Waited for the killed fillers to exit before the rental-start power read",
                extra=get_extra_info({**default_extra, "container_names": list(exiting), "gone": listing is not None}),
            )
        )
        if listing is not None:
            exiting.clear()  # the create can wait twice (DAH-6249); the second wait has nothing left to wait for

    @staticmethod
    async def _rm_containers(
        ssh_client: asyncssh.SSHClientConnection,
        targets: list[str],
        max_attempts: int = 5,
        own_ids: Iterable[str] = (),
    ) -> None:
        own_ids = list(own_ids)
        await retry_ssh_command(
            _MarkOwnRemovalsOnSubmit(ssh_client, own_ids) if own_ids else ssh_client,
            _docker_rm_command(targets),
            'clean_existing_containers',
            max_attempts=max_attempts,
        )

    @staticmethod
    async def _list_all_containers(ssh_client: asyncssh.SSHClientConnection) -> ContainerListing | None:
        """`docker ps -a` names and full IDs with the prerun probe's timeout; None when the listing raised,
        timed out or exited non-zero (a wedged dockerd is the very condition a survivor lives under -- the
        caller must not hang or read an empty listing as 'confirmed')."""
        try:
            # asyncssh's timeout= bounds only the command, not its channel open
            async with asyncio.timeout(_PRERUN_HOST_PROBE_TIMEOUT_SECONDS):
                result = await ssh_client.run(
                    DOCKER_PS_ALL_NAMES_IDS_CMD, check=False, timeout=_PRERUN_HOST_PROBE_TIMEOUT_SECONDS
                )
        except Exception as exc:
            # typed fields only: an asyncssh error's text can carry the host's banner
            logger.warning(
                _m("docker ps -a listing failed", extra={"error_type": exc.__class__.__name__, "timeout_s": _PRERUN_HOST_PROBE_TIMEOUT_SECONDS})
            )
            return None
        if result.exit_status != 0 or not isinstance(result.stdout, str):
            logger.warning(
                _m(
                    "docker ps -a listing exited non-zero",
                    extra={"exit_status": result.exit_status, "stderr": (result.stderr or "").strip()[:500]},
                )
            )
            return None
        return parse_container_listing(result.stdout.splitlines())

    async def clean_stale_vloopback_volumes(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        default_extra: dict,
        skip_volume_names: list[str] | set[str] | None = None,
        host_probe: PrerunHostProbe | None = None,
        filler_volumes_only: bool = False,
    ) -> list[str]:
        """Remove vloopback `volume_*` volumes no container mounts (minus ``skip_volume_names``).

        ``filler_volumes_only`` limits it to volumes a filler create labelled (FILLER_VOLUME_LABELS).

        Returns the volumes it asked docker to remove (empty when nothing was stale or the listing
        failed). DAH-3257: ``host_probe`` supplies the volume and mounted-volume listings; the
        caller passes it only while nothing but the fillers it was adjusted for has been
        removed since the probe ran.
        """
        skip_set = {name for name in (skip_volume_names or []) if name}
        list_volumes_cmd = DOCKER_VOLUME_LS_NAME_DRIVER_CMD
        if filler_volumes_only:
            # the host probe's volume listing carries no labels
            host_probe = None if host_probe is None else dataclasses.replace(host_probe, volumes=None)
            list_volumes_cmd = DOCKER_FILLER_VOLUME_LS_NAME_DRIVER_CMD
        mounted_volumes_cmd = DOCKER_MOUNTED_VOLUME_NAMES_CMD

        try:
            if host_probe is not None and host_probe.volumes is not None:
                volume_rows: list[tuple[str, str]] = [
                    (volume.name, volume.driver) for volume in host_probe.volumes
                ]
            else:
                volume_result = await ssh_client.run(list_volumes_cmd)
                if getattr(volume_result, "exit_status", 0) != 0:
                    logger.warning(
                        _m(
                            "Unable to list vloopback volumes",
                            extra=get_extra_info({
                                **default_extra,
                                "stderr": getattr(volume_result, "stderr", ""),
                            }),
                        )
                    )
                    return []
                volume_rows = []
                for line in (volume_result.stdout or "").splitlines():
                    parts = line.strip().split(maxsplit=1)
                    if len(parts) == 2:
                        volume_rows.append((parts[0], parts[1]))

            vloopback_volumes = set()
            for name, driver in volume_rows:
                if not (
                    name.startswith("volume_")
                    and _is_vloopback_driver(driver)
                ):
                    continue
                vloopback_volumes.add(name)
            if not vloopback_volumes:
                return []

            if host_probe is not None and host_probe.mounted_volume_names is not None:
                mounted_volumes = set(host_probe.mounted_volume_names)
            else:
                mounted_result = await ssh_client.run(mounted_volumes_cmd)
                if getattr(mounted_result, "exit_status", 0) != 0:
                    logger.warning(
                        _m(
                            "Unable to inspect mounted Docker volumes",
                            extra=get_extra_info({
                                **default_extra,
                                "stderr": getattr(mounted_result, "stderr", ""),
                            }),
                        )
                    )
                    return []

                mounted_volumes = {
                    name.strip() for name in (mounted_result.stdout or "").splitlines() if name.strip()
                }
            stale_volumes = sorted(vloopback_volumes - mounted_volumes - skip_set)
            if not stale_volumes:
                return []

            logger.info(
                _m(
                    "Cleaning stale vloopback Docker volumes",
                    extra=get_extra_info({
                        **default_extra,
                        "stale_volumes": stale_volumes,
                        "skipped_volumes": sorted(skip_set),
                    }),
                )
            )
            volumes = " ".join(shlex.quote(volume) for volume in stale_volumes)
            await retry_ssh_command(
                ssh_client,
                f"/usr/bin/docker volume rm {volumes} 2>/dev/null || true",
                "clean_stale_vloopback_volumes",
            )
            return stale_volumes
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                _m(
                    "Failed to clean stale vloopback volumes",
                    extra=get_extra_info({**default_extra, "error": str(exc)}),
                ),
                exc_info=True,
            )
            return []

    async def _record_filler_image_best_effort(
        self,
        docker_client: RentalDockerSdkClient,
        container: str,
        container_name: str,
        default_extra: dict,
        docker_image: str = "",
    ) -> None:
        """Remember the image digests a filler was started from, so the GPU usage check can tell it
        from another container later run under the same name, and the image repository it was asked
        to run, which names the filler's workload for the GPU process allowlist. Never fails the create."""
        if docker_image:
            try:
                await self.redis_service.set(
                    f"{FILLER_IMAGE_REPOSITORY_PREFIX}{container_name}",
                    image_repository(docker_image),
                    ex=FILLER_IMAGE_DIGESTS_TTL_SECONDS,
                )
            except Exception as exc:
                logger.warning(
                    _m(
                        "Could not record the filler's image repository; its processes are not judged",
                        extra=get_extra_info({**default_extra, "error": str(exc)}),
                    )
                )
        try:
            # the container's own image, not the tag: the tag can move during the bootstrap
            image_id = await docker_client.container_image_id(container=container)
            repo_digests = (
                await docker_client.local_image_repo_digests(image=image_id) if image_id else None
            )
            digests = sorted(
                {d.split("@", 1)[1] for d in repo_digests or () if "@" in d}
            )
            if digests:
                await self.redis_service.set(
                    f"{FILLER_IMAGE_DIGESTS_PREFIX}{container_name}",
                    json.dumps(digests),
                    ex=FILLER_IMAGE_DIGESTS_TTL_SECONDS,
                )
        except Exception as exc:
            logger.warning(
                _m(
                    "Could not record the filler's image digests; its image is not checked",
                    extra=get_extra_info({**default_extra, "error": str(exc)}),
                )
            )

    async def _remember_new_filler_best_effort(
        self, executor_uuid: str, container_name: str, container_id: str | None
    ) -> None:
        """A filler that starts and stops between two cycle snapshots is never listed there; record it at create
        so its leftover GPU process still counts as our load (DAH-5904)."""
        if not container_id:
            return
        try:
            await self.redis_service.set(
                f"{RECENT_FILLER_PREFIX}{executor_uuid}:{container_name}", container_id, ex=RECENT_FILLER_TTL_SECONDS
            )
        except Exception as exc:
            logger.warning("Recent filler record not written at create for %s: %s", executor_uuid, exc)

    async def _cache_rented_pod_best_effort(
        self,
        executor_info: ExecutorSSHInfo,
        pod_id: str,
        container_name: str,
        default_extra: dict,
    ) -> None:
        """Record the new container in the rented-machine cache; never fail the create over it.

        DAH-2475: this hash is a CACHE, not the source of truth — the backend rebuilds it wholesale
        every ~10 min (RentedMachineRequest -> replace_rented_machines, one MULTI/EXEC) and already
        learns about this container from the ContainerCreated callback. Before this, a Redis blip at
        this last step raised and tripped cleanup_failed_container_creation, destroying a container
        that was already built and running: on 2026-07-22 a "Timeout connecting to server" here tore
        down a finished DPHN container and threw away its ~40 min of model download, then marked the
        run FAILED and put the node into launch backoff for a fault that was neither the node's nor
        the container's.
        """
        try:
            await self.redis_service.add_rented_pod(executor_info, pod_id, container_name)
        except Exception as exc:
            logger.warning(
                _m(
                    "Rented-pod cache write failed after the container was created; keeping the "
                    "container, the backend re-syncs this cache",
                    extra=get_extra_info({
                        **default_extra,
                        "container_name": container_name,
                        "pod_id": pod_id,
                        "error": str(exc),
                    }),
                ),
                exc_info=True,
            )

    async def reclaim_dphn_cache_for_rental(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        payload: ContainerCreateRequest,
        default_extra: dict,
        host_probe: PrerunHostProbe | None = None,
        killed_fillers: Iterable[str] = (),
    ) -> bool:
        """Free filler cache volumes when a customer rental's volume does not fit beside them; True when
        volumes may have been removed.

        DAH-5260: the scrape lists the caches as free disk (liumd: all three families, CACHE_RULES.md), and the
        backend sizes the renter's volume and container storage on that listing. So the caches stay while the
        rental fits beside them, and go oldest first until it does; the listing can also be stale (~15 min old,
        an Engy download writes ~1 GB/s until the filler is removed). With no requested size (no --storage-opt)
        the renter did not ask for the disk, so every cache stays (Rustam, 2 Nov): evicting up front would
        re-download up to 1.5 TB after each such rental. The volume counts here, not the storage quota, plus
        the listing floor for the pod's container writes; `reclaim_dphn_cache_when_disk_is_tight` evicts a kept
        cache mid-rental once those writes push the node under the floor (DAH-6187). Every
        removal is awaited before this returns; a sized rental that still does not fit (a removal failed or
        timed out) has its volume clamped to the disk actually free, so the pod volume is never sized on
        disk that was not freed (create_container refuses a clamp far below the order). A
        re-create (`local_volume`) mounts a volume already on disk: only its container storage is new, and
        there is no volume to clamp. When df cannot be read the clamp is skipped too; the create then fails
        at the volume step instead of short-changing the renter.
        A filler this create just killed can still be exiting and mount its cache, so dockerd refuses the
        `volume rm` (prod 4 Nov, 8x B300 Engy and Dolphin): the cache's files are then unlinked on the host
        (_wipe_volume_cmd), only while every container mounting it is one of ``killed_fillers``; the empty volume
        is swept later, and a filler asking for it again is charged the whole download (_cache_missing_gb).
        Only for CUSTOMER_RENTAL, and best-effort — a failure here must never break the rent.
        """
        if payload.workload_kind != WorkloadKind.CUSTOMER_RENTAL or not payload.volume_limit_gb:
            return False
        try:
            # DAH-5014: the Engy checkpoint cache gives way to the renter too.
            cache_volumes: list[str] | None = await self._find_cache_volumes_to_sweep(
                ssh_client, set(), default_extra, FILLER_CACHE_VOLUME_PREFIXES, host_probe=host_probe
            )
            if not cache_volumes:
                return False

            docker_root_dir = await self.get_docker_root_dir(ssh_client)
            free_gb = await self._get_fs_available_bytes(ssh_client, docker_root_dir) / (1024**3)
            fit = await self._rental_disk_fit(ssh_client, payload)
            rental_needs_free_gb = fit.needs_free_gb
            if free_gb >= rental_needs_free_gb:
                return False
            # DAH-6481: the listing floor is write room, not the renter's volume: a Dolphin cache goes only while the
            # volume itself does not fit with the cache's free margin beside it (the container must start on a disk that is
            # not full); the tight-disk sweep evicts it later if the pod's writes need the room. The Engy cache is
            # listed as free disk, so it still gives way until the floor fits too.
            volume_needs_free_gb = rental_needs_free_gb - DPHN_CACHE_LISTING_FLOOR_GB + DPHN_CACHE_FREE_MARGIN_GB
            engy_volumes: set[str] = {name for name in cache_volumes if name.startswith(ENGY_CACHE_VOLUME_PREFIX)}
            if not engy_volumes and free_gb >= volume_needs_free_gb:
                logger.info(
                    _m(
                        "Keeping the Dolphin cache: the customer rental's volume fits beside it",
                        extra=get_extra_info({
                            **default_extra,
                            "volumes": cache_volumes,
                            "free_gb": round(free_gb, 1),
                            "volume_needs_free_gb": round(volume_needs_free_gb, 1),
                        }),
                    )
                )
                return False

            # Rustam (lio#2272): a rental short by more than every cache holds never fits by deleting them, so a
            # cold start would buy nothing (230 of 281 prod reclaims dropped ~33 GB for a volume ~1 TB short).
            # Unmeasurable caches are removed as before.
            # the eviction removes the idle filler images first, so they count as freeable too (lio#2272 review);
            # the volume alone is the test: the free margin is for a kept cache, and none would be kept
            caches_gb = await self._cache_volumes_held_gb(ssh_client, cache_volumes, payload.docker_image)
            if caches_gb is not None and free_gb + caches_gb < volume_needs_free_gb - DPHN_CACHE_FREE_MARGIN_GB:
                logger.info(
                    _m(
                        "Keeping the filler caches: removing them and the idle filler images cannot free enough for the customer rental",
                        extra=get_extra_info({
                            **default_extra,
                            "volumes": cache_volumes,
                            "free_gb": round(free_gb, 1),
                            "caches_gb": round(caches_gb, 1),
                            "volume_needs_free_gb": round(volume_needs_free_gb, 1),
                        }),
                    )
                )
                return False

            logger.info(
                _m(
                    "Reclaiming filler cache volumes for the customer rental",
                    extra=get_extra_info({
                        **default_extra,
                        "volumes": cache_volumes,
                        "free_gb": round(free_gb, 1),
                        "rental_needs_free_gb": round(rental_needs_free_gb, 1),
                    }),
                )
            )
            # a cache the wipe emptied stays listed but holds no bytes, so it is not a failed removal (lio#2219 review)
            emptied: set[str] = set()

            async def remove(command: str) -> object:
                result = await asyncio.wait_for(
                    retry_ssh_command(ssh_client, command, "reclaim_dphn_cache_for_rental"),
                    CACHE_VOLUME_REMOVE_TIMEOUT_SECONDS,
                )
                for line in (getattr(result, "stdout", None) or "").splitlines():
                    if line.startswith(_CACHE_EMPTIED_MARK):
                        emptied.add(line[len(_CACHE_EMPTIED_MARK):].strip())
                return result

            async def free_now_gb() -> float:
                # the one free-disk reading both the fit and the clamp use, so they never disagree (lio#2219 review)
                return await self._get_fs_available_bytes(ssh_client, docker_root_dir) / (1024**3)

            async def engy_gone() -> bool:
                # `volume rm ... || true` exits 0 either way: an Engy cache is gone only once docker no longer lists it
                # (or the wipe emptied it), so a failed removal never lets the Dolphin cache stay (lio#2272 review)
                try:
                    listed = await ssh_client.run('/usr/bin/docker volume ls --format "{{.Name}}"')
                except asyncio.CancelledError:
                    raise
                except Exception:
                    return False
                return listed.exit_status == 0 and not (set((listed.stdout or "").split()) & engy_volumes) - emptied

            async def rental_fits() -> bool:
                free_now = await free_now_gb()
                if free_now >= rental_needs_free_gb:
                    return True
                return free_now >= volume_needs_free_gb and (not engy_volumes or await engy_gone())

            killed: tuple[str, ...] = tuple(killed_fillers)

            def volume_remove(name: str) -> str:
                if not killed:
                    return DockerCommand.volume_remove(name)
                return (
                    f"/usr/bin/docker volume rm {shlex.quote(name)} 2>/dev/null || "
                    f"( ( {_wipe_volume_cmd(name, *killed)} ) && "
                    # an exiting filler still running keeps the unlinked files open, so their blocks stay allocated:
                    # emptied only once no running container mounts it (lio#2219 review)
                    # a failed `docker ps` prints nothing too: gate on its exit status, not only its output
                    f"holders=$(/usr/bin/docker ps -q --filter volume={shlex.quote(name)}) && "
                    f'[ -z "$holders" ] && '
                    f"echo {shlex.quote(_CACHE_EMPTIED_MARK + name)} ) || true"
                )

            # Oldest first, only as much as the rental needs: a kept Engy checkpoint still restarts fast.
            removal_failed = False
            try:
                await evict_cache_volumes_oldest_first(
                    ssh_client,
                    cache_volumes,
                    remove,
                    rental_fits,
                    evict_first_prefix=ENGY_CACHE_VOLUME_PREFIX,
                    volume_remove=volume_remove,
                    keep_image=payload.docker_image,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                removal_failed = True
                logger.warning(
                    _m(
                        "DPHN cache reclaim for rental failed; continuing with the rent",
                        extra=get_extra_info({**default_extra, "error": str(exc)}),
                    ),
                    exc_info=True,
                )
            # a removal can fail silently (`|| true`) or time out: never size the pod volume on disk not freed.
            # Still short after every removal worked: the cache was not what was missing, so the size stays as ordered.
            # read once: the fit and the clamp must size on the same reading (lio#2219 review)
            free_after_reclaim_gb = await free_now_gb()
            if not payload.local_volume and free_after_reclaim_gb < volume_needs_free_gb:
                if not removal_failed:
                    # a listing that fails cannot show the removals worked, so it counts as a failed removal
                    try:
                        listed = await ssh_client.run('/usr/bin/docker volume ls --format "{{.Name}}"')
                        cache_volumes_still_listed = (
                            set((listed.stdout or "").split()) & set(cache_volumes)
                            if listed.exit_status == 0
                            else None
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        cache_volumes_still_listed = None
                    removal_failed = cache_volumes_still_listed is None or bool(cache_volumes_still_listed - emptied)
                if removal_failed:
                    _clamp_rental_volume_to_free_disk(payload, fit, free_after_reclaim_gb)
            return True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                _m(
                    "DPHN cache reclaim for rental failed; continuing with the rent",
                    extra=get_extra_info({**default_extra, "error": str(exc)}),
                ),
                exc_info=True,
            )
            return True  # the removal may have run before the failure

    async def _free_killed_filler_run_volumes(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        payload: ContainerCreateRequest,
        default_extra: dict,
        killed_fillers: list[str],
    ) -> None:
        """DAH-6249: the machine scrape lists a filler's run volume as free disk, so the renter orders it, but the
        volume outlives the killed filler until the backend's own delete, ~25 s after this create sized the pod.

        A separate command after the containers' rm, so a filler slow to exit still settles in
        _FILLER_ONLY_RM_TIMEOUT_SECONDS. Such a filler still mounts its volume (18 of 74 short pods, 10-24 Dec):
        only a pod short of disk waits for it, within the deadline its kill already had. Best-effort: the
        backend's delete removes what is left."""
        if not killed_fillers:
            return
        run_volumes = [f"volume_{name.removeprefix(FILLER_CONTAINER_PREFIX)}" for name in killed_fillers]
        try:
            if not await self._remove_run_volumes_and_check_in_use(ssh_client, default_extra, run_volumes):
                return
            docker_root_dir = await self.get_docker_root_dir(ssh_client)
            free_gb = await self._get_fs_available_bytes(ssh_client, docker_root_dir) / _FRESH_SIZING_GB_BYTES
            # the two amounts resolve_volume_sizing keeps free beside the volume
            s3_cache_disk_gb = s3fs_cache_disk.CACHE_DISK_GB if payload.external_volume_info else 0
            if free_gb >= payload.volume_limit_gb + _FRESH_SIZING_HEADROOM_GB + s3_cache_disk_gb:
                return
            await self._wait_for_exiting_fillers_gone(ssh_client, default_extra)
            # dockerd can drop the container from its listing before it releases the volume (DAH-3467)
            for attempt in range(REMOVE_CONFIRM_VOLUME_ATTEMPTS):
                if attempt:
                    await asyncio.sleep(REMOVE_CONFIRM_VOLUME_RETRY_SECONDS)
                if not await self._remove_run_volumes_and_check_in_use(ssh_client, default_extra, run_volumes):
                    return
        except Exception as exc:
            logger.warning(
                _m(
                    "Killed fillers' run volumes could not be removed; the backend's delete removes them",
                    extra=get_extra_info({
                        **default_extra, "volumes": run_volumes, "error_type": exc.__class__.__name__, "error": str(exc),
                    }),
                )
            )

    async def _remove_run_volumes_and_check_in_use(
        self, ssh_client: asyncssh.SSHClientConnection, default_extra: dict, run_volumes: list[str]
    ) -> bool:
        """Remove the volumes; True when dockerd refused one because a container still mounts it."""
        # the host ends a hung rm itself: a channel left open would block a one-session sshd (MaxSessions=1)
        async with asyncio.timeout(_KILLED_FILLER_VOLUME_RM_TIMEOUT_SECONDS + _OWN_SSH_CONNECTION_MARGIN_SEC):
            result = await ssh_client.run(_killed_filler_volumes_rm_command(run_volumes), check=False)
        stay_in_use = _DOCKER_VOLUME_IN_USE_PHRASE in (result.stderr or "").lower()
        logger.info(
            _m(
                "Killed fillers' run volume removal finished before the pod is sized",
                extra=get_extra_info({
                    **default_extra, "volumes": run_volumes,
                    "removed_volumes": (result.stdout or "").split(), "stay_in_use": stay_in_use,
                }),
            )
        )
        return stay_in_use

    async def _rental_disk_fit(
        self, ssh_client: asyncssh.SSHClientConnection, payload: ContainerCreateRequest
    ) -> RentalDiskFit:
        """The free disk a customer rental needs to be sized as ordered (DAH-5260).

        DAH-6187: only the volume takes disk; the storage limit is a quota, so the order's storage
        part never forces the Engy cache out (it did at every whole-node rent)."""
        # a re-create's volume is already preallocated, outside df free: counting it again never fits
        own_gb: float = 0 if payload.local_volume else payload.volume_limit_gb
        # a fresh-sized (disk_share) rental's volume gets its share of free disk plus the pod volumes already
        # on it, less the overhead resolve_volume_sizing reserves, so a half-node one needs twice its size there
        fresh_sizing = self.measures_host_for_volume_sizing(payload)
        disk_share: float = payload.disk_share if fresh_sizing and payload.disk_share else 1
        existing_gb: float = (
            await self._get_existing_vloopback_bytes(ssh_client) / (1024**3) - _FRESH_SIZING_OVERHEAD_GB
            if fresh_sizing
            else 0
        )
        needs_free_gb: float = own_gb / disk_share - existing_gb
        if fresh_sizing and not payload.local_volume:
            # resolve_volume_sizing's df_guard caps the volume at df free less its headroom
            needs_free_gb = max(needs_free_gb, payload.volume_limit_gb + _FRESH_SIZING_HEADROOM_GB)
        # the pod's writes take disk too and the reclaim only looks every ~15 min: a cache stays only
        # if the listing floor is still free beside the volume
        needs_free_gb += DPHN_CACHE_LISTING_FLOOR_GB
        if payload.external_volume_info:
            needs_free_gb += s3fs_cache_disk.CACHE_DISK_GB
        return RentalDiskFit(own_gb, existing_gb, disk_share, fresh_sizing, needs_free_gb)

    async def select_affordable_cache_volumes(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        payload: ContainerCreateRequest,
        default_extra: dict,
        host_probe: PrerunHostProbe | None = None,
    ) -> list[CacheVolume]:
        """Which of the requested cache volumes this node can actually take.

        DAH-2475: the backend asks for the cache it WANTS and cannot know whether the host already has
        it — it only sees ~15-min-old telemetry. Deciding there meant charging the download on every
        launch, so a node granted the cache once dropped below the threshold by exactly that download
        and was refused it forever after: ~40 GB parked unmounted while every start re-downloaded it.

        Here the answer is a fact, not a projection. A volume that already exists costs nothing to
        mount, so it needs no check at all — that is what makes the decision idempotent. Only a volume
        that must be downloaded is measured, against live free space, so the node keeps enough room to
        stay in the rental listing (a delisted node is reachable by neither renters nor fillers).
        """
        if payload.workload_kind != WorkloadKind.FILLER or not payload.cache_volumes:
            return []
        requested_names: list[str] = [cache_volume.name for cache_volume in payload.cache_volumes]
        listed: list[str] | None = await self._find_cache_volumes_to_sweep(
            ssh_client,
            set(),
            default_extra,
            self._cache_volume_families(requested_names),
            host_probe=host_probe,
        )
        if listed is None and any(name.startswith(JOB_CACHE_VOLUME_PREFIX) for name in requested_names):
            # unlisted, an existing job cache skips its size check and can be over its size
            logger.warning(
                _m(
                    "Could not list cache volumes; the job cache is not mounted this run",
                    extra=get_extra_info({**default_extra, "volumes": requested_names}),
                ),
            )
            return []
        existing: set[str] = set(listed or [])
        # DAH-5192: a partial checkpoint (an interrupted download) is not "present": what it still lacks is charged.
        missing_gb: dict[str, float] = {
            name: await self._cache_missing_gb(ssh_client, name, default_extra)
            for name in existing.intersection(requested_names)
        }
        present: list[CacheVolume] = [
            volume for volume in payload.cache_volumes if volume.name in existing and not missing_gb.get(volume.name)
        ]
        if len(present) == len(payload.cache_volumes):
            return list(payload.cache_volumes)

        try:
            docker_root_dir: str = await self.get_docker_root_dir(ssh_client)
            free_gb: float = await self._get_fs_available_bytes(ssh_client, docker_root_dir) / (1024**3)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Fail closed on the download, not on the launch: without a reading we cannot promise the
            # new volume fits, but what is already on the host is free to mount either way.
            logger.warning(
                _m(
                    "Could not measure free disk for the DPHN cache; granting only what already exists",
                    extra=get_extra_info({**default_extra, "error": str(exc)}),
                ),
            )
            return present

        floor_gb: int = DPHN_CACHE_LISTING_FLOOR_GB + DPHN_CACHE_FREE_MARGIN_GB
        # One family per launch, charged its largest missing volume: DPHN's weights, an Engy launch's one volume.
        download_gb: float = max(
            missing_gb.get(volume.name) or _cache_download_gb(volume.name)
            for volume in payload.cache_volumes
            if volume.name not in {kept.name for kept in present}
        )
        # DAH-5014: free_gb is real disk, every cache on it counted as used. The pod's own volume is
        # created (preallocated) after this check, so the floor must hold with both on disk.
        # Granted, the cache shrinks the run volume (_filler_run_volume_gb), so the floor is held with that size.
        free_after_gb: float = free_gb - download_gb - (
            _filler_run_volume_gb(payload.volume_limit_gb, payload.cache_volumes) or 0
        )
        # One rule for every cache family (CACHE_RULES.md): at most the share of free disk, or the room beside it.
        over_share: bool = (
            download_gb > free_gb * FILLER_CACHE_MAX_FREE_DISK_SHARE
            and free_gb - download_gb < FILLER_CACHE_MIN_FREE_BESIDE_GB
        )
        if over_share or free_after_gb <= floor_gb:
            logger.info(
                _m(
                    "Node cannot afford the filler cache download; keeping only the volumes it already has",
                    extra=get_extra_info({
                        **default_extra,
                        "free_gb": round(free_gb, 1),
                        "download_gb": download_gb,
                        "kept_volumes": [volume.name for volume in present],
                    }),
                )
            )
            return present
        return list(payload.cache_volumes)

    async def _cache_volumes_held_gb(
        self, ssh_client: asyncssh.SSHClientConnection, volume_names: list[str], keep_image: str | None = None
    ) -> float | None:
        """GB the cache volumes (one `du` in a helper container) and the idle filler images hold together; None when
        it cannot be read."""
        mounts = " ".join(f"-v {shlex.quote(name)}:/cache/{index}:ro" for index, name in enumerate(volume_names))
        paths = " ".join(f"/cache/{index}" for index in range(len(volume_names)))
        try:
            # only `docker run` has its own timeout: a hung `docker rm -f` must not stall the create either
            volumes, images = await asyncio.wait_for(
                asyncio.gather(
                    ssh_client.run(
                        f"{REMOVE_CACHE_SWEEP_CONTAINER}; timeout 60 /usr/bin/docker run --rm "
                        f"--name {CACHE_SWEEP_CONTAINER_NAME} {mounts} {ALPINE_HELPER_IMAGE} du -sk {paths}; "
                        f"{REMOVE_CACHE_SWEEP_CONTAINER}"
                    ),
                    ssh_client.run(idle_filler_images_size_command(keep_image)),
                ),
                CACHE_SIZE_READ_TIMEOUT_SECONDS,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            return None
        sizes_kb = [line.split()[0] for line in (volumes.stdout or "").splitlines() if line.strip()]
        if len(sizes_kb) != len(volume_names) or not all(kb.isdigit() for kb in sizes_kb):
            return None
        image_bytes = [line.strip() for line in (images.stdout or "").splitlines() if line.strip()]
        if images.exit_status != 0 or not all(size.isdigit() for size in image_bytes):
            return None
        return (sum(int(kb) for kb in sizes_kb) * 1024 + sum(int(size) for size in image_bytes)) / 1024**3

    async def _cache_missing_gb(
        self, ssh_client: asyncssh.SSHClientConnection, volume_name: str, default_extra: dict
    ) -> float:
        """GB an existing cache still lacks of the size in its name; 0 when complete, math.inf to never mount it.

        A job cache that cannot be measured, or is over its size and cannot be removed, returns math.inf.

        A Dolphin volume's size on disk moves (the worker keeps old runtimes), so it is not ready only
        when empty, as the reclaim's wipe leaves it (DAH-5664): then its whole download is charged.

        Measured in a helper container that mounts the volume by name (the SSH session lands inside the executor
        container, where the volume's host path does not exist). A checkpoint is a few hundred large files, so
        `du` is quick. An unmeasurable Engy or Dolphin cache reads as complete: mounting what exists costs nothing.
        """
        expected_gb: float = _cache_download_gb(volume_name)
        if math.isinf(expected_gb):
            return 0
        is_dphn_cache: bool = volume_name.startswith(DPHN_CACHE_VOLUME_PREFIX)
        # an unmeasured job cache can be over its size, so it is never mounted
        unmeasured_missing_gb: float = math.inf if volume_name.startswith(JOB_CACHE_VOLUME_PREFIX) else 0
        try:
            result = await ssh_client.run(
                f"{REMOVE_CACHE_SWEEP_CONTAINER}; timeout 60 /usr/bin/docker run --rm --name {CACHE_SWEEP_CONTAINER_NAME} "
                f"-v {shlex.quote(volume_name)}:/cache:ro {ALPINE_HELPER_IMAGE} du -sk /cache; "
                f"{REMOVE_CACHE_SWEEP_CONTAINER}"
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            return unmeasured_missing_gb
        used_kb: str = ((result.stdout or "").split() or [""])[0]
        if not used_kb.isdigit():
            return unmeasured_missing_gb
        held_gb: float = int(used_kb) * 1024 / 10**9
        if is_dphn_cache:
            # du of an empty directory is a few KB
            return expected_gb if int(used_kb) < _DPHN_CACHE_EMPTY_KB else 0
        if held_gb > expected_gb and volume_name.startswith(JOB_CACHE_VOLUME_PREFIX):
            return await self._remove_oversized_job_cache(ssh_client, volume_name, held_gb, expected_gb, default_extra)
        if held_gb >= expected_gb * ENGY_CACHE_COMPLETE_SHARE:
            return 0
        logger.info(
            _m(
                "Cache is below its size; what it still lacks is charged",
                extra=get_extra_info({**default_extra, "volume": volume_name, "held_gb": round(held_gb, 1)}),
            )
        )
        return expected_gb - held_gb

    async def _remove_oversized_job_cache(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        volume_name: str,
        held_gb: float,
        expected_gb: float,
        default_extra: dict,
    ) -> float:
        """Remove a job cache that outgrew its size and return what the launch is charged: its whole size, or inf
        (never mounted) when docker would not remove it.

        A provider job writes its own cache, so it can outgrow the size it was afforded: mounted again it keeps
        growing until the disk is full. It starts again empty and is charged its whole size.
        """
        try:
            removed = await asyncio.wait_for(
                ssh_client.run(DockerCommand.volume_remove_strict(volume_name)), CACHE_VOLUME_REMOVE_TIMEOUT_SECONDS
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            removed = None
        logger.info(
            _m(
                "Job cache is over its size; removed to start again empty",
                extra=get_extra_info({
                    **default_extra,
                    "volume": volume_name,
                    "held_gb": round(held_gb, 1),
                    "removed": bool(removed and removed.exit_status == 0),
                }),
            )
        )
        # one docker would not remove (a container still mounts it) is never granted, so never mounted
        return expected_gb if removed is not None and removed.exit_status == 0 else math.inf

    @staticmethod
    def _cache_volume_families(volume_names: list[str]) -> tuple[str, ...]:
        """The cache prefixes these volume names belong to, e.g. `dphn_cache_` for a DPHN launch.

        DAH-2805: a launch may only sweep its OWN family. sweep_stale_cache_volumes adds the Dolphin
        family to an Engy launch's sweep (DAH-5192); the fit check above stays on the own family.
        """
        return tuple(
            prefix
            for prefix in FILLER_CACHE_VOLUME_PREFIXES
            if any(is_cache_volume(name, (prefix,)) for name in volume_names)
        )

    async def _find_cache_volumes_to_sweep(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        keep_names: set[str],
        default_extra: dict,
        name_prefixes: tuple[str, ...] = (DPHN_CACHE_VOLUME_PREFIX,),
        host_probe: PrerunHostProbe | None = None,
    ) -> list[str] | None:
        # Cache volumes present on the host that this create no longer names, i.e. left by an older
        # model or runtime. None on any listing failure — sweeping is never worth failing a launch.
        if not name_prefixes:
            return []
        if host_probe is not None and host_probe.volume_names is not None:
            # DAH-3257: the pre-run probe's `docker volume ls`, same filter below.
            names: tuple[str, ...] = host_probe.volume_names
        else:
            try:
                listed = await ssh_client.run('/usr/bin/docker volume ls --format "{{.Name}}"')
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    _m(
                        "Failed to list filler cache volumes",
                        extra=get_extra_info({**default_extra, "error": str(exc)}),
                    ),
                    exc_info=True,
                )
                return None
            if listed.exit_status != 0:
                return None
            names = tuple(line.strip() for line in (listed.stdout or "").splitlines())
        # names are the node's `docker volume ls` output and go into `-v` and the wipe: only plain names
        return sorted(
            name
            for name in names
            if is_cache_volume(name, name_prefixes) and name not in keep_names and _is_safe_docker_volume_name(name)
        )

    async def sweep_stale_cache_volumes(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        payload: ContainerCreateRequest,
        default_extra: dict,
        host_probe: PrerunHostProbe | None = None,
    ) -> list[str]:
        """Remove every DPHN cache volume on the host except the ones THIS create asks for.

        The cache volume name carries the model + runtime version, so a Dolphin model update makes the
        backend ask for a different name. Without this sweep the previous ~37 GB set would sit on the
        host forever (a named volume outside the `volume_` prefix is untouched by every other GC path)
        and each update would leak another set — the invariant is at most ONE model's cache per host.

        Returns the volumes it asked docker to remove (empty when nothing was swept).
        """
        if payload.workload_kind != WorkloadKind.FILLER or not payload.cache_volumes:
            # No cache requested -> this is version GC with nothing to compare against, NOT a reclaim.
            # Deleting here would thrash: the backend denies the cache to a node whose free disk sits
            # under its threshold, but a node's free disk is LOWER precisely because the cache is
            # already downloaded — so deny would delete it, free disk would rise back over the
            # threshold, the next cycle would grant it again, and the node would re-download ~37 GB
            # every cycle. Reclaiming a cache the node can no longer afford is the rental/disk-pressure
            # path's job, where the decision is made against real free space.
            return []
        # A live filler SIBLING holds this node's cache and docker cannot remove an in-use volume, so
        # the listing round-trip would be a no-op. The run being created is already STARTING in the
        # backend by the time it builds this request, so its OWN container name is in the list too —
        # counting it made this guard always true and the sweep never ran (caught on staging).
        own_container_name: str = f"{FILLER_CONTAINER_PREFIX}{payload.pod_id}"
        if any(
            name.startswith(FILLER_CONTAINER_PREFIX) and name != own_container_name
            for name in payload.active_container_names or []
        ):
            return []

        keep_names: set[str] = {cache_volume.name for cache_volume in payload.cache_volumes}
        cache_prefixes_to_sweep: tuple[str, ...] = self._cache_volume_families(sorted(keep_names))
        if (
            ENGY_CACHE_VOLUME_PREFIX in cache_prefixes_to_sweep
            and DPHN_CACHE_VOLUME_PREFIX not in cache_prefixes_to_sweep
        ):
            # A node moved to Engy no longer runs Dolphin, so its old Dolphin cache is leftover disk.
            # Only this way round: the Dolphin cache is tens of GB, an Engy checkpoint terabytes.
            cache_prefixes_to_sweep += (DPHN_CACHE_VOLUME_PREFIX,)
        stale_volumes: list[str] | None = await self._find_cache_volumes_to_sweep(
            ssh_client,
            keep_names,
            default_extra,
            cache_prefixes_to_sweep,
            host_probe=host_probe,
        )
        if not stale_volumes:
            return []
        logger.info(
            _m(
                "Sweeping stale filler cache volumes",
                extra=get_extra_info({
                    **default_extra,
                    "stale_volumes": stale_volumes,
                    "kept_volumes": sorted(keep_names),
                }),
            )
        )
        try:
            await retry_ssh_command(
                ssh_client,
                f"{REMOVE_CACHE_SWEEP_CONTAINER}; {DockerCommand.volume_remove(*stale_volumes)}",
                "sweep_stale_cache_volumes",
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Sweeping is never worth failing a launch: this runs inside create_container's try, so a
            # raise here becomes a container-create failure and costs the node a backoff strike for
            # housekeeping. The stale set survives until the next create or the disk-tight reclaim.
            logger.warning(
                _m(
                    "Stale DPHN cache sweep failed; continuing with the launch",
                    extra=get_extra_info({**default_extra, "stale_volumes": stale_volumes, "error": str(exc)}),
                )
            )
        return stale_volumes

    async def capture_failed_container_diagnostics(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        default_extra: dict,
        container_name: str,
    ) -> ContainerDeathDiagnostics:
        """Read why a container died (inspect .State + logs tail + host context) and log it.

        Runs right before the failed container is force-removed: after that the
        OOMKilled/ExitCode verdict and the entrypoint output are gone, and the
        executor host belongs to the miner, so this log line is the only
        evidence left (DAH-2395: DPHN exit-137 deaths were undiagnosable).
        Best-effort — never raises (cancellation excepted), so the cleanup
        itself is never blocked by a diagnostics failure.
        """
        diagnostics = await collect_container_death_diagnostics(ssh_client, container_name)

        # Flat OOMKilled/ExitCode as top-level fields so Loki can filter on them
        # directly (`json | container_oom_killed="true"`); same shape as the
        # run-time pod-death path so both are queryable together.
        logger.warning(
            _m(
                "Failed container diagnostics before cleanup",
                extra=get_extra_info({
                    **default_extra,
                    "container_name": container_name,
                    **diagnostics.to_log_fields(),
                }),
            )
        )
        return diagnostics

    async def cleanup_failed_container_creation(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        default_extra: dict,
        container_name: str,
        volume_name: str | None = None,
        remove_volume: bool = False,
        container_id: str | None = None,
        pod_id: str | None = None,
        keep_container: bool = False,
    ) -> bool:
        """Remove the failed container's artifacts; report whether it was already gone.

        ``container_id``, once the create has one, is what gets read and removed: a concurrent
        retry for the same pod can be running its own container under ``container_name``.
        Without an id, the name is removed only while no other create for ``pod_id`` is live.
        ``keep_container`` leaves the container alone: a re-sent create met the pod already running.

        DAH-2703: unproven cases (SSH dead, diagnostics failed) report False — never accuse a host
        on missing evidence.
        """
        container_missing = False
        # without an id, the container under this name may be another live create's: leave it to that create
        owns_container = not keep_container and (
            container_id is not None or pod_id is None or inflight_creates.is_only_create(pod_id)
        )
        try:
            if owns_container:
                # DAH-2395: read the death evidence before `rm -fv` destroys it —
                # without this line, "why did the container die" (OOM vs entrypoint
                # crash) is unanswerable: the host is the miner's, not ours.
                diagnostics = await self.capture_failed_container_diagnostics(
                    ssh_client=ssh_client,
                    default_extra=default_extra,
                    container_name=container_id or container_name,
                )
                container_missing = diagnostics.container_missing

                container = shlex.quote(container_id or container_name)
                await retry_ssh_command(
                    ssh_client,
                    f"/usr/bin/docker rm -fv {container} 2>/dev/null || true",
                    "cleanup_failed_container_creation",
                )

            # the pod's volume is shared by name too: another live create of the pod may have restored into it (F-78)
            if remove_volume and volume_name and (pod_id is None or inflight_creates.is_only_create(pod_id)):
                volume = shlex.quote(volume_name)
                # a failed bootstrap restore's exited helper still mounts the volume
                await remove_finished_helpers_mounting(ssh_client, volume_name)
                await retry_ssh_command(
                    ssh_client,
                    f"/usr/bin/docker volume rm {volume} 2>/dev/null || true",
                    "cleanup_failed_container_creation",
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                _m(
                    "Failed to clean up failed container creation artifacts",
                    extra=get_extra_info({
                        **default_extra,
                        "container_name": container_name,
                        "volume_name": volume_name,
                        "remove_volume": remove_volume,
                        "error": str(exc),
                    }),
                ),
                exc_info=True,
            )
        return container_missing

    async def probe_prerun_host(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        *,
        docker_image: str,
        with_power: bool,
        miner_hotkey: str,
        log_extra: dict,
        with_label: bool,
    ) -> PrerunHostProbe | None:
        """DAH-3257: the pre-run host listings in one SSH command; None on any failure.

        None means every consumer runs its own listing command, exactly as without the probe; the
        probe is then one extra round trip. It reads the host and writes nothing.
        """
        command = prerun_host_probe_command(
            docker_image=docker_image,
            image_label=_ENCRYPTED_VOLUME_IMAGE_LABEL if with_label else None,
            with_power=with_power,
            miner_hotkey=miner_hotkey,
        )
        started = time.monotonic()
        try:
            # Bounded like the nvidia-smi query it carries (a hung driver must not stall the rent).
            # The host ends a slow listing itself, so sshd frees the only session (MaxSessions=1)
            # and the probe falls back to the per-command path instead of failing the create.
            result = await _run_with_host_timeout(ssh_client, command, _PRERUN_HOST_PROBE_TIMEOUT_SECONDS)
            probe = parse_prerun_host_probe(result.stdout or "", with_power=with_power, with_label=with_label)
        except (asyncio.CancelledError, SshSessionMayStillBeTakenError):
            # a channel that may still hold the host's only session stops the create
            raise
        except Exception as exc:
            logger.warning(
                _m(
                    "prerun_host_probe_fallback",
                    extra=get_extra_info({
                        **log_extra,
                        "error": str(exc),
                        "probe_ms": int((time.monotonic() - started) * 1000),
                    }),
                )
            )
            return None
        logger.info(
            _m(
                "prerun_host_probe",
                extra=get_extra_info({
                    **log_extra,
                    "probe_ms": int((time.monotonic() - started) * 1000),
                    "containers": len(probe.container_names or ()),
                    "volumes": len(probe.volumes or ()),
                    "failed_sections": [
                        name
                        for name, value in (
                            ("ps", probe.container_names),
                            ("volumes", probe.volumes),
                            ("mounted", probe.mounted_volume_names),
                            ("gpu_minor_map", probe.gpu_minor_map_stdout),
                            ("gpu_devices", probe.gpu_device_nodes),
                            ("shared_nodes", probe.shared_nodes),
                            ("shared_nodes_whole_host", probe.shared_nodes_whole_host_only),
                            ("power", probe.power_state_stdout if with_power else ""),
                            ("image_label", probe.image_label_value if with_label else ""),
                            ("port_check", probe.port_check_container_names),
                        )
                        if value is None
                    ],
                }),
            )
        )
        return probe

    async def _image_has_encrypted_volume_label(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        docker_image: str,
        *,
        host_probe: PrerunHostProbe | None = None,
    ) -> bool:
        # a probe that saw no image config may predate the pull's end: read again now, once
        if host_probe is not None and host_probe.image_label_value not in (None, IMAGE_CONFIG_MISSING):
            return host_probe.image_label_value == "1"
        result = await ssh_client.run(
            image_label_command(docker_image, _ENCRYPTED_VOLUME_IMAGE_LABEL),
            check=False,
        )
        if result.exit_status != 0:
            stderr = (result.stderr or "")[:200]
            stdout = (result.stdout or "")[:200]
            raise RuntimeError(
                "docker image inspect failed for volume-encryption label "
                f"(exit_status={result.exit_status}): stderr={stderr!r} stdout={stdout!r}"
            )
        value = (result.stdout or "").strip()
        if value == IMAGE_CONFIG_MISSING:
            # never read as "label absent": that would start an encrypted-volume rental unencrypted
            raise RuntimeError(
                "the image on the node has no image config (an incomplete pull), so its volume-encryption "
                "label cannot be read; the create is refused rather than started on an unencrypted volume"
            )
        return value == "1"

    async def _volume_holds_gocryptfs(
        self, ssh_client: asyncssh.SSHClientConnection, local_volume: str, default_extra: dict | None = None
    ) -> bool:
        """Whether a kept workspace volume is a gocryptfs ciphertext root. Read in a helper container that mounts it by
        name, as the cache sweep does: the SSH session lands in the executor, where the volume's host path is not."""
        if not _is_safe_docker_volume_name(local_volume):
            raise RuntimeError(f"workspace volume name {local_volume!r} is not one Docker accepts")
        volume = shlex.quote(local_volume)
        command = (
            f"/usr/bin/docker volume inspect {volume} >/dev/null || exit 3; "
            f"timeout 60 /usr/bin/docker run --rm -v {volume}:/v:ro {ALPINE_HELPER_IMAGE} test -f /v/gocryptfs.conf"
        )
        result = await ssh_client.run(command, check=False)
        # the helper is this volume's first mount since the stop, so it meets the same left-behind plugin
        # mountpoint the pod's own launch would; repair it the same way, once, before reading again
        if (
            result.exit_status not in (0, 1)
            and _is_stale_vloopback_mountpoint_error(f"{result.stderr or ''}{result.stdout or ''}")
            and await self.repair_stale_vloopback_mountpoint(ssh_client, local_volume, default_extra or {})
        ):
            result = await ssh_client.run(command, check=False)
        if result.exit_status not in (0, 1):
            if "no such volume" in f"{result.stderr or ''}{result.stdout or ''}".lower():
                raise WorkspaceVolumeMissingError(
                    f"workspace volume {local_volume} is no longer on the host; the pod's kept disk is gone"
                )
            # never read as "plain": that would mount an encrypted volume's ciphertext as the renter's files
            raise RuntimeError(
                f"could not read whether workspace volume {local_volume} is encrypted "
                f"(exit_status={result.exit_status}): stderr={(result.stderr or '')[:200]!r}"
            )
        return result.exit_status == 0

    async def _encrypted_local_volume_name(
        self,
        docker_client: RentalDockerSdkClient,
        container_name: str,
    ) -> str | None:
        return await docker_client.mount_source_for_destination(
            container_name=container_name,
            destination=_LIUM_CIPHER_MOUNT,
        )

    async def setup_encrypted_local_volume(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        container_name: str,
        plaintext_path: str,
        volume_name: str,
        pod_id: str,
        log_tag: str,
        log_extra: dict,
        allow_init: bool = True,
        authorized_keys: Sequence[str] = (),
        setup_model_cache: bool = False,
    ) -> None:
        # authorized_keys: the renter's public keys, appended to /root/.ssh once the mount is up
        # setup_model_cache: creation only; a remount of an existing volume leaves its caches as they are
        passphrase = VolumeKeyDeriver.from_settings(settings).material(pod_id).passphrase

        container_q = shlex.quote(container_name)
        setup_script_path = f"{_VOLUME_SETUP_TMPFS}/.x{uuid4().hex[:8]}"
        passfile_path = f"{_VOLUME_SETUP_TMPFS}/.x{uuid4().hex[:8]}"
        pad_hex, wrapped_hex = _xor_wrap_passphrase(passphrase)
        pad_var = _opaque_shell_name()
        wrapped_var = _opaque_shell_name()
        while wrapped_var == pad_var:
            wrapped_var = _opaque_shell_name()

        async def fail_step(step: str, message: str, result: Any | None = None, exec_failed: bool = False) -> None:
            exit_status = getattr(result, "exit_status", None)
            stdout = (getattr(result, "stdout", "") or "")[-2000:] if result else ""
            stderr = (getattr(result, "stderr", "") or "")[-2000:] if result else ""
            await self.stream_log(
                f"Encrypted volume setup failed ({step})",
                "error",
                log_tag,
            )
            logger.error(
                _m(
                    message,
                    extra=get_extra_info({
                        **log_extra,
                        "container_name": container_name,
                        "plaintext_path": plaintext_path,
                        "cipher_mount": _LIUM_CIPHER_MOUNT,
                        "volume_name": volume_name,
                        "pod_id": pod_id,
                        "step": step,
                        "exit_status": exit_status,
                        "stdout": stdout,
                        "stderr": stderr,
                    }),
                )
            )
            error_class = (
                AuthorizedKeysWriteFailed
                if step == "add_public_keys"
                else VolumeSetupExecFailed
                if exec_failed
                else RuntimeError
            )
            raise error_class(
                f"{message} (step={step}, exit_status={exit_status}, stderr={stderr or '<empty>'})"
            )

        await self.stream_log("Setting up encrypted local volume", "info", log_tag)
        logger.info(
            _m(
                "Encrypted volume setup started",
                extra=get_extra_info({
                    **log_extra,
                    "container_name": container_name,
                    "plaintext_path": plaintext_path,
                    "cipher_mount": _LIUM_CIPHER_MOUNT,
                    "volume_name": volume_name,
                    "pod_id": pod_id,
                }),
            )
        )

        setup_script = _build_gocryptfs_setup_and_mount_script(
            plaintext_path,
            pad_hex=pad_hex,
            wrapped_hex=wrapped_hex,
            pad_var=pad_var,
            wrapped_var=wrapped_var,
            passfile_path=passfile_path,
            allow_init=allow_init,
            create_model_cache=setup_model_cache and settings.ENABLE_MODEL_CACHE_PASSTHROUGH,
        )
        key_data = "".join(f"{public_key}\n" for public_key in authorized_keys)
        # The script goes over the SSH channel's stdin, never in the command string: sshd hands
        # the command string to `sh -c`, so a heredoc there is the remote shell's argv, readable
        # by anyone on the host (`/proc/<pid>/cmdline`, execsnoop, auditd) for as long as the
        # exec runs — pad and wrapped passphrase side by side. The keys follow it on the same
        # stdin, so upload, mount, check and keys cost one round trip instead of five.
        setup_command = (
            f"/usr/bin/docker exec -u 0 -i {container_q} sh -c "
            + shlex.quote(
                _build_volume_setup_exec_script(
                    plaintext_path,
                    setup_script_path=setup_script_path,
                    passfile_path=passfile_path,
                    # asyncssh sends a str input as UTF-8; a template path may be non-ASCII
                    setup_script_size=len(setup_script.encode("utf-8")),
                    with_authorized_keys=bool(authorized_keys),
                )
            )
        )
        logger.info(
            _m(
                "Running gocryptfs init/mount",
                extra=get_extra_info({
                    **log_extra,
                    "container_name": container_name,
                    "pod_id": pod_id,
                    "with_authorized_keys": bool(authorized_keys),
                }),
            )
        )
        # `docker inspect` on the host, not `id` in the container: a renter image is not
        # guaranteed to ship coreutils. Read beside the exec, it costs no round trip of its own.
        def run_setup():
            return _run_with_host_timeout(
                ssh_client, setup_command, _VOLUME_SETUP_COMMAND_TIMEOUT_SECONDS, input=setup_script + key_data
            )

        def run_user_inspect():
            return _run_with_host_timeout(
                ssh_client,
                f"/usr/bin/docker inspect -f '{{{{.Config.User}}}}' {container_q}",
                _VOLUME_SETUP_COMMAND_TIMEOUT_SECONDS,
            )

        setup_result, user_inspect_result = await asyncio.gather(
            run_setup(), run_user_inspect(), return_exceptions=True
        )
        # an sshd with MaxSessions=1 refuses whichever channel opens second; nothing ran on it, so it runs
        # again alone once the other one succeeded (after a failure the create fails anyway)
        if isinstance(setup_result, asyncssh.ChannelOpenError) and getattr(user_inspect_result, "exit_status", None) == 0:
            setup_result = await run_setup()
        if isinstance(user_inspect_result, asyncssh.ChannelOpenError) and getattr(setup_result, "exit_status", None) == 0:
            user_inspect_result = await run_user_inspect()
        # both settled: a failed inspect must not leave the setup running beside the failure cleanup
        for outcome in (setup_result, user_inspect_result):
            if isinstance(outcome, BaseException):
                raise outcome
        if setup_result.exit_status == 91 and "fuse device not found" in (setup_result.stderr or ""):
            put = None
            try:
                put = await _run_with_host_timeout(
                    ssh_client, _put_fuse_device_command(container_name), _VOLUME_SETUP_COMMAND_TIMEOUT_SECONDS
                )
            except TimeoutError:
                pass  # reported below as this step, not as a bare timeout
            if put is None or put.exit_status != 0:
                # 124 and 137: the host's own `timeout` ended it and printed nothing
                timed_out = put is None or put.exit_status in (124, 137)
                outcome = "did not finish in time" if timed_out else f"failed: {(put.stderr or '')[-500:].strip()}"
                # with the mount's own result: its output is the diagnostic of the pod
                await fail_step(
                    "restore_fuse_device", f"Pod had no /dev/fuse, putting it back {outcome}", setup_result
                )
            logger.warning(
                _m(
                    "Pod had no /dev/fuse, put it back",
                    extra=get_extra_info({**log_extra, "container_name": container_name, "pod_id": pod_id}),
                )
            )
            setup_result = await run_setup()
        if setup_result.exit_status != 0:
            script_reported_failure = _VOLUME_SETUP_EXEC_FAILURES.get(setup_result.exit_status)
            step, message = script_reported_failure or _VOLUME_SETUP_UPLOAD_FAILURE
            await fail_step(step, message, setup_result, exec_failed=script_reported_failure is None)

        # The mount is created by root, so on an image whose USER is not root the
        # renter's own workload would own nothing inside its workspace and could
        # not write there (allow_other grants traversal, not permission).
        unwritable_workspace_error: str | None = await self._grant_workspace_to_container_user(
            ssh_client=ssh_client,
            container_q=container_q,
            plaintext_path=plaintext_path,
            user_inspect_result=user_inspect_result,
            log_extra={**log_extra, "container_name": container_name, "pod_id": pod_id},
        )
        if unwritable_workspace_error:
            await fail_step("chown_workspace", unwritable_workspace_error)

        if setup_model_cache:
            await self._setup_model_cache_passthrough(
                ssh_client=ssh_client,
                container_q=container_q,
                plaintext_path=plaintext_path,
                image_user=(user_inspect_result.stdout or "").strip(),
                log_tag=log_tag,
                log_extra={**log_extra, "container_name": container_name, "pod_id": pod_id},
            )

        await self.stream_log("Encrypted local volume mounted", "success", log_tag)

        logger.info(
            _m(
                "Encrypted local volume setup finished",
                extra=get_extra_info({
                    **log_extra,
                    "container_name": container_name,
                    "plaintext_path": plaintext_path,
                    "cipher_mount": _LIUM_CIPHER_MOUNT,
                    "volume_name": volume_name,
                    "pod_id": pod_id,
                }),
            ),
        )

    async def _grant_workspace_to_container_user(
        self,
        *,
        ssh_client: asyncssh.SSHClientConnection,
        container_q: str,
        plaintext_path: str,
        user_inspect_result: asyncssh.SSHCompletedProcess,
        log_extra: dict,
    ) -> str | None:
        """Hand the freshly mounted workspace to the image's own user.

        The mount is created by root, so on an image whose USER is not root the
        renter would own nothing inside its own workspace. No-op for a root
        image. Returns an error message when the workspace is still not writable,
        so the caller fails the rental rather than billing for a pod whose
        encrypted volume the renter cannot use.

        The verdict is a real write probe run as the image's user, not a
        permission calculation: chown-ing the mountpoint says nothing about
        whether every parent directory on the way to it is traversable (a mount
        at ``/root/workspace`` under a 0700 ``/root`` is chown-ed and still
        unreachable).
        """
        # a probe we cannot run must not be mistaken for a probe that passed
        if user_inspect_result.exit_status != 0:
            return (
                f"could not read the image USER of the rental container "
                f"(docker inspect exit={user_inspect_result.exit_status}, "
                f"stderr={(user_inspect_result.stderr or '')[-300:]!r})"
            )

        image_user: str = (user_inspect_result.stdout or "").strip()
        if image_user in ("", "0", "root", "0:0", "root:root"):
            return None

        user_q: str = shlex.quote(image_user)
        plaintext_q: str = shlex.quote(plaintext_path)
        chown_result = await _run_with_host_timeout(
            ssh_client,
            f"/usr/bin/docker exec -u 0 {container_q} sh -c {shlex.quote(f'chown {user_q} {plaintext_q}')}",
            _VOLUME_SETUP_COMMAND_TIMEOUT_SECONDS,
        )
        if chown_result.exit_status != 0:
            logger.warning(
                _m(
                    "Failed to chown encrypted workspace; probing writability anyway",
                    extra=get_extra_info({
                        **log_extra,
                        "image_user": image_user,
                        "stderr": (chown_result.stderr or "")[-500:],
                    }),
                )
            )

        # Unique name: the workspace may already hold renter data on a remount, and
        # a fixed probe path would delete a same-named file of theirs.
        probe_path_q: str = shlex.quote(f"{plaintext_path}/.lium-write-probe-{uuid4().hex}")
        probe_script: str = f"touch {probe_path_q} && rm -f {probe_path_q}"
        probe_result = await _run_with_host_timeout(
            ssh_client,
            f"/usr/bin/docker exec -u {user_q} {container_q} sh -c {shlex.quote(probe_script)}",
            _VOLUME_SETUP_COMMAND_TIMEOUT_SECONDS,
        )
        if probe_result.exit_status != 0:
            return (
                f"encrypted workspace at {plaintext_path} is not writable by the image user "
                f"{image_user} (probe exit={probe_result.exit_status}, "
                f"stderr={(probe_result.stderr or '')[-300:]!r})"
            )
        return None

    async def _read_model_cache_paths(
        self,
        *,
        ssh_client: asyncssh.SSHClientConnection,
        container_q: str,
        image_user: str,
    ) -> tuple[str, str, str, str, str, str] | None:
        user_q = shlex.quote(image_user or "0")
        env_probe = (
            '[ -r /etc/environment ] && . /etc/environment 2>/dev/null; '
            'printf "%s\\n" "${HOME-}" "${OLLAMA_MODELS-}" "${HF_HOME-}" '
            '"${HF_HUB_CACHE-}" "${HF_XET_CACHE-}" "${HF_TOKEN_PATH-}"'
        )
        env_result = await ssh_client.run(
            f"/usr/bin/docker exec -u {user_q} {container_q} sh -c {shlex.quote(env_probe)}",
            check=False,
            timeout=_MODEL_CACHE_COMMAND_TIMEOUT_SECONDS,
        )
        if env_result.exit_status != 0:
            return None
        lines = (env_result.stdout or "").splitlines()
        while len(lines) < 6:
            lines.append("")
        return (
            lines[0].strip(),
            lines[1].strip(),
            lines[2].strip(),
            lines[3].strip(),
            lines[4].strip(),
            lines[5].strip(),
        )

    async def _setup_model_cache_passthrough(
        self,
        *,
        ssh_client: asyncssh.SSHClientConnection,
        container_q: str,
        plaintext_path: str,
        log_tag: str,
        log_extra: dict,
        image_user: str | None = None,
    ) -> None:
        """Point the image's Ollama and Hugging Face caches at the plain cipherdir directory.

        Best effort: a failure here leaves the caches where they were, so the rental works
        exactly as before, only slower. It must never fail the create.
        """
        if not settings.ENABLE_MODEL_CACHE_PASSTHROUGH:
            return
        try:
            if image_user is None:
                image_user = await self._container_image_user(
                    ssh_client=ssh_client,
                    container_q=container_q,
                )
            paths = await self._read_model_cache_paths(
                ssh_client=ssh_client,
                container_q=container_q,
                image_user=image_user,
            )
            if paths is None:
                logger.warning(
                    _m(
                        "Model cache passthrough skipped: could not read the image user's cache paths",
                        extra=get_extra_info({**log_extra, "image_user": image_user}),
                    )
                )
                return
            home, ollama_models, hf_home, hf_hub_cache, hf_xet_cache, hf_token_path = paths
            if not home:
                if image_user in ("", "0", "root", "0:0", "root:root"):
                    home = "/root"
                else:
                    logger.info(
                        _m(
                            "Model cache passthrough skipped: image user has no HOME",
                            extra=get_extra_info({**log_extra, "image_user": image_user}),
                        )
                    )
                    return
            targets = _resolve_model_cache_targets(
                plaintext_path,
                home=home,
                ollama_models=ollama_models,
                hf_home=hf_home,
                hf_hub_cache=hf_hub_cache,
                hf_xet_cache=hf_xet_cache,
                hf_token_path=hf_token_path,
            )
            if not targets:
                logger.info(
                    _m(
                        "Model cache passthrough skipped: no cache path inside the encrypted workspace",
                        extra=get_extra_info({
                            **log_extra,
                            "plaintext_path": plaintext_path,
                            "home": home,
                        }),
                    )
                )
                return

            script = _build_model_cache_passthrough_script(
                plaintext_path,
                targets,
                image_user=image_user,
            )
            apply_result = await ssh_client.run(
                f"/usr/bin/docker exec -u 0 {container_q} sh -c {shlex.quote(script)}",
                check=False,
                timeout=_MODEL_CACHE_COMMAND_TIMEOUT_SECONDS,
            )
            if apply_result.exit_status != 0:
                logger.warning(
                    _m(
                        "Model cache passthrough could not create the plain cache",
                        extra=get_extra_info({
                            **log_extra,
                            "stderr": (apply_result.stderr or "")[-500:],
                        }),
                    )
                )
                return

            created = [
                line[len("created "):]
                for line in (apply_result.stdout or "").splitlines()
                if line.startswith("created ")
            ]
            nonroot = image_user not in ("", "0", "root", "0:0", "root:root")
            user_q = shlex.quote(image_user or "0")
            if created and nonroot:
                probes = [f"{target}/.lium-cache-probe-{uuid4().hex}" for target in created]
                probe_script = " && ".join(f"touch {shlex.quote(p)}" for p in probes)
                probe_script += " && rm -f " + " ".join(shlex.quote(p) for p in probes)
                probe_result = await ssh_client.run(
                    f"/usr/bin/docker exec -u {user_q} {container_q} sh -c {shlex.quote(probe_script)}",
                    check=False,
                    timeout=_MODEL_CACHE_COMMAND_TIMEOUT_SECONDS,
                )
                if probe_result.exit_status != 0:
                    cleanup = "rm -f " + " ".join(shlex.quote(target) for target in created)
                    await ssh_client.run(
                        f"/usr/bin/docker exec -u 0 {container_q} sh -c {shlex.quote(cleanup)}",
                        check=False,
                        timeout=_MODEL_CACHE_COMMAND_TIMEOUT_SECONDS,
                    )
                    logger.warning(
                        _m(
                            "Model cache passthrough rolled back: the image user cannot write the plain cache",
                            extra=get_extra_info({
                                **log_extra,
                                "image_user": image_user,
                                "targets": ",".join(created),
                                "stderr": (probe_result.stderr or "")[-500:],
                            }),
                        )
                    )
                    return

            logger.info(
                _m(
                    "Model cache passthrough ready",
                    extra=get_extra_info({
                        **log_extra,
                        "image_user": image_user,
                        "plaintext_path": plaintext_path,
                        "targets": ",".join(target for target, _ in targets),
                        "created": len(created),
                    }),
                )
            )
            await self.stream_log("Model caches are stored unencrypted for speed", "info", log_tag)
        except Exception as exc:  # noqa: BLE001 — cache setup is best effort, never fail the rental
            logger.warning(
                _m(
                    "Model cache passthrough failed; the pod keeps its encrypted caches",
                    extra=get_extra_info({
                        **log_extra,
                        "image_user": image_user,
                        "error": str(exc),
                    }),
                ),
                exc_info=True,
            )

    async def _container_image_user(
        self,
        *,
        ssh_client: asyncssh.SSHClientConnection,
        container_q: str,
    ) -> str:
        result = await ssh_client.run(
            f"/usr/bin/docker inspect -f '{{{{.Config.User}}}}' {container_q}",
            check=False,
            timeout=_MODEL_CACHE_COMMAND_TIMEOUT_SECONDS,
        )
        if result.exit_status != 0:
            return ""
        return (result.stdout or "").strip()

    async def _remove_model_cache_links(
        self,
        *,
        ssh_client: asyncssh.SSHClientConnection,
        container_q: str,
        plaintext_path: str,
        log_tag: str,
        log_extra: dict,
        image_user: str | None = None,
    ) -> None:
        """Remove links this feature created when their plain-cache target is no longer there."""
        if not settings.ENABLE_MODEL_CACHE_PASSTHROUGH:
            return
        try:
            if image_user is None:
                image_user = await self._container_image_user(
                    ssh_client=ssh_client,
                    container_q=container_q,
                )
            paths = await self._read_model_cache_paths(
                ssh_client=ssh_client,
                container_q=container_q,
                image_user=image_user,
            )
            if paths is None:
                return
            home, ollama_models, hf_home, hf_hub_cache, hf_xet_cache, _ = paths
            if not home:
                if image_user in ("", "0", "root", "0:0", "root:root"):
                    home = "/root"
                else:
                    return
            # an unsafe link is exactly the one to delete, so cleanup ignores the credential guard
            targets = _resolve_model_cache_targets(
                plaintext_path,
                home=home,
                ollama_models=ollama_models,
                hf_home=hf_home,
                hf_hub_cache=hf_hub_cache,
                hf_xet_cache=hf_xet_cache,
                protect_credentials=False,
            )
            if not targets:
                return
            cache_q = shlex.quote(_MODEL_CACHE_ROOT)
            lines = ["set +e", f"_plain={shlex.quote(plaintext_path)}"]
            for target, _ in targets:
                target_q = shlex.quote(target)
                parent_q = shlex.quote(posixpath.dirname(target))
                lines += [
                    f"_p={parent_q}",
                    'while [ "$_p" != "$_plain" ] && [ "$_p" != "/" ] && [ -n "$_p" ]; do',
                    '  if [ -L "$_p" ]; then _p=""; break; fi',
                    '  _p=$(dirname "$_p")',
                    "done",
                    f'if [ -n "$_p" ] && [ -L {target_q} ]; then '
                    f'_cur=$(readlink {target_q} 2>/dev/null); '
                    f'case "$_cur" in {cache_q}|{cache_q}/*) rm -f {target_q}; '
                    f'echo {shlex.quote("removed " + target)};; esac; fi',
                ]
            script = "\n".join(lines)
            result = await ssh_client.run(
                f"/usr/bin/docker exec -u 0 {container_q} sh -c {shlex.quote(script)}",
                check=False,
                timeout=_MODEL_CACHE_COMMAND_TIMEOUT_SECONDS,
            )
            if result.exit_status != 0:
                logger.warning(
                    _m(
                        "Could not remove stale model cache links",
                        extra=get_extra_info({
                            **log_extra,
                            "stderr": (result.stderr or "")[-500:],
                        }),
                    )
                )
                return
            removed = [
                line.strip()
                for line in (result.stdout or "").splitlines()
                if line.strip()
            ]
            if removed:
                logger.info(
                    _m(
                        "Removed stale model cache links",
                        extra=get_extra_info({**log_extra, "removed": ",".join(removed)}),
                    )
                )
                await self.stream_log("Removed stale model cache links", "info", log_tag)
        except Exception as exc:  # noqa: BLE001 — best effort, never fail the pod
            logger.warning(
                _m(
                    "Could not remove stale model cache links",
                    extra=get_extra_info({**log_extra, "error": str(exc)}),
                ),
                exc_info=True,
            )

    async def install_open_ssh_server_and_start_ssh_service(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        container_name: str,
        log_tag: str,
        log_extra: dict,
    ) -> bool:
        local_script_path = self._ssh_bootstrap_script_path()
        container_path = IN_CONTAINER_SSH_BOOTSTRAP_PATH
        success = True

        try:
            script_content = local_script_path.read_text()
        except Exception as exc:
            await self.stream_log("Failed to read SSH bootstrap script", "error", log_tag)
            logger.warning(
                _m(
                    "Failed to read SSH bootstrap script",
                    extra=get_extra_info({
                        **log_extra,
                        "container_name": container_name,
                        "local_script_path": str(local_script_path),
                        "error": str(exc),
                    }),
                ),
                exc_info=True,
            )
            return False

        try:
            container_name_quoted = shlex.quote(container_name)
            container_path_quoted = shlex.quote(container_path)
            heredoc = f"__LIUM_SSHD_BOOTSTRAP_{uuid4().hex}__"
            create_script_command = (
                f"/usr/bin/docker exec -i {container_name_quoted} sh -c "
                f"\"cat > {container_path_quoted} && chmod +x {container_path_quoted}\" "
                f"<< '{heredoc}'\n"
                f"{script_content}\n"
                f"{heredoc}"
            )
            logger.info(
                _m(
                    "Creating SSH bootstrap script inside container",
                    extra=get_extra_info({
                        **log_extra,
                        "container_name": container_name,
                        "local_script_path": str(local_script_path),
                        "container_path": container_path,
                    }),
                ),
            )
            create_result = await ssh_client.run(create_script_command)
            if create_result.exit_status != 0:
                await self.stream_log("Failed to create SSH bootstrap script in container", "error", log_tag)
                logger.warning(
                    _m(
                        "Failed to create SSH bootstrap script in container",
                        extra=get_extra_info({
                            **log_extra,
                            "container_name": container_name,
                            "container_path": container_path,
                            "exit_status": create_result.exit_status,
                            "stdout": create_result.stdout,
                            "stderr": create_result.stderr,
                        }),
                    )
                )
                return False
        except Exception as exc:
            await self.stream_log("Failed to create SSH bootstrap script in container", "error", log_tag)
            logger.warning(
                _m(
                    "Failed to create SSH bootstrap script in container",
                    extra=get_extra_info({
                        **log_extra,
                        "container_name": container_name,
                        "container_path": container_path,
                        "error": str(exc),
                    }),
                ),
                exc_info=True,
            )
            return False

        command = f"/usr/bin/docker exec {container_name_quoted} sh {container_path_quoted}"
        status, _ = await self.execute_and_stream_logs(
            ssh_client=ssh_client,
            command=command,
            log_tag=log_tag,
            log_text="Bootstrapping SSH daemon and watchdog",
            log_extra=log_extra,
            raise_exception=False,
        )
        success = success and status

        if not success:
            logger.warning(
                _m(
                    "SSH bootstrap script finished with errors",
                    extra=get_extra_info({**log_extra, "container_name": container_name}),
                )
            )

        return success

    async def register_vulkan_icd_with_rental_docker(
        self, docker_client: RentalDockerSdkClient, *, container_name: str, log_extra: dict
    ) -> None:
        """DAH-4668: the bootstrap's ICD step alone, for an image that starts its own sshd. Best effort."""
        try:
            await exec_logged_rental_docker_sdk_operation(
                docker_client=docker_client,
                operation="exec_register_vulkan_icd",
                exec_spec=ContainerExecSpec(
                    container_name=container_name,
                    # kept on disk: the sshd watchdog it leaves re-runs the script (DAH-6042)
                    argv=(
                        "sh",
                        "-c",
                        f"cat > {shlex.quote(IN_CONTAINER_SSH_BOOTSTRAP_PATH)} "
                        f"&& exec sh {shlex.quote(IN_CONTAINER_SSH_BOOTSTRAP_PATH)} --vulkan-icd-only",
                    ),
                    stdin=self._ssh_bootstrap_script_path().read_text(),
                    idempotent=True,
                ),
                log_extra=log_extra,
            )
        except Exception as exc:
            logger.warning(
                _m(
                    "Failed to register the Vulkan ICD",
                    extra=get_extra_info({**log_extra, "container_name": container_name, "error": str(exc)}),
                )
            )

    async def install_open_ssh_server_and_start_ssh_service_with_rental_docker(
        self,
        docker_client: RentalDockerSdkClient,
        *,
        container_name: str,
        log_tag: str,
        log_extra: dict,
        raise_if_container_gone: bool = False,
        sshd_verdict_key: str | None = None,
        sshd_failed_stamp: str = "1",
        ssh_client: asyncssh.SSHClientConnection | None = None,
    ) -> bool:
        # sshd_verdict_key: a filler create (Lium's own image) records the executor's sshd
        # verdict for SshdBootstrapCheck; a renter's image can break sshd itself, so it records nothing.
        # sshd_failed_stamp: the value a failed verdict saves (sshd_bootstrap_failed_stamp), what the check re-probes.
        # raise_if_container_gone: the create path wants the ContainerGoneBeforeExec (with the
        # State it carries) rather than a False it never read; the start path keeps its
        # "did not complete cleanly" warning for every failure of the first exec.
        local_script_path = self._ssh_bootstrap_script_path()
        container_path = IN_CONTAINER_SSH_BOOTSTRAP_PATH

        try:
            script_content = local_script_path.read_text()
        except Exception as exc:
            await self.stream_log("Failed to read SSH bootstrap script", "error", log_tag)
            logger.warning(
                _m(
                    "Failed to read SSH bootstrap script",
                    extra=get_extra_info({
                        **log_extra,
                        "container_name": container_name,
                        "local_script_path": str(local_script_path),
                        "error": str(exc),
                    }),
                ),
                exc_info=True,
            )
            return False

        # both execs may run twice after a dropped SSH transport: the copy overwrites the file,
        # the script ends with sshd listening on its port whichever run got there first
        create_spec = ContainerExecSpec(
            container_name=container_name,
            argv=(
                "sh",
                "-c",
                f"cat > {shlex.quote(container_path)} "
                f"&& chmod +x {shlex.quote(container_path)}",
            ),
            stdin=script_content,
            idempotent=True,
        )
        try:
            static_dir = (
                await self._copy_static_sshd(
                    docker_client, container_name=container_name, log_extra=log_extra, ssh_client=ssh_client
                )
                if settings.STATIC_SSHD_ENABLED
                else None
            )
        except ContainerGoneBeforeExec:
            if raise_if_container_gone:
                raise
            await self.stream_log("Failed to install the pinned SSH server in container", "error", log_tag)
            return False
        except static_sshd.CopyFailed:
            await self.stream_log("Failed to install the pinned SSH server in container", "error", log_tag)
            return False
        run_spec = ContainerExecSpec(
            container_name=container_name,
            argv=("sh", container_path, *(("--static-dir", static_dir) if static_dir else ())),
            idempotent=True,
        )

        try:
            create_result = await exec_logged_rental_docker_sdk_operation(
                docker_client=docker_client,
                operation="exec_create_ssh_bootstrap_script",
                exec_spec=create_spec,
                log_extra=log_extra,
            )
        except Exception as exc:
            if raise_if_container_gone and isinstance(exc, ContainerGoneBeforeExec):
                # The container has left: nothing below can run, and the create explains the exit.
                raise
            await self.stream_log(
                "Failed to create SSH bootstrap script in container",
                "error",
                log_tag,
            )
            logger.warning(
                _m(
                    "Failed to create SSH bootstrap script in container",
                    extra=get_extra_info({
                        **log_extra,
                        "container_name": container_name,
                        "container_path": container_path,
                        "error": str(exc),
                    }),
                ),
                exc_info=True,
            )
            return False

        if create_result.exit_status != 0:
            if raise_if_container_gone:
                await _raise_if_killed_after_exec(
                    docker_client, container_name=container_name, exit_status=create_result.exit_status
                )
            await self.stream_log(
                "Failed to create SSH bootstrap script in container",
                "error",
                log_tag,
            )
            logger.warning(
                _m(
                    "Failed to create SSH bootstrap script in container",
                    extra=get_extra_info({
                        **log_extra,
                        "container_name": container_name,
                        "container_path": container_path,
                        "exit_status": create_result.exit_status,
                        "stdout": create_result.stdout,
                        "stderr": create_result.stderr,
                    }),
                )
            )
            return False

        run_result = await exec_logged_rental_docker_sdk_operation(
            docker_client=docker_client,
            operation="exec_run_ssh_bootstrap_script",
            exec_spec=run_spec,
            log_extra=log_extra,
        )
        if run_result.exit_status != 0:
            if raise_if_container_gone:
                await _raise_if_killed_after_exec(
                    docker_client, container_name=container_name, exit_status=run_result.exit_status
                )
            await self.stream_log(
                run_result.stderr or run_result.stdout or "SSH bootstrap script failed",
                "error",
                log_tag,
            )
            logger.warning(
                _m(
                    "SSH bootstrap script finished with errors",
                    extra=get_extra_info({
                        **log_extra,
                        "container_name": container_name,
                        "exit_status": run_result.exit_status,
                        "stdout": run_result.stdout,
                        "stderr": run_result.stderr,
                    }),
                )
            )
            # only sshd installed but not serving is the node's fault; a failed apt-get exits before that line
            if SSHD_VERIFY_FAILED_MARKER in f"{run_result.stdout}{run_result.stderr}":
                await self._record_sshd_verdict(
                    sshd_verdict_key, failed=True, stamp=sshd_failed_stamp, log_extra=log_extra
                )
            return False

        await self._record_sshd_verdict(sshd_verdict_key, failed=False, log_extra=log_extra)
        return True

    async def _copy_static_sshd_from_host(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        build: static_sshd.StaticSshdBuild,
        *,
        container_name: str,
        log_extra: dict,
    ) -> bool:
        """Install the build in the container from the executor's copy; the files cross the SSH link once per
        executor and build (the upload), not on every create. False when no copy could be kept there (the caller
        streams the files instead, as before); a failed copy step raises static_sshd.CopyFailed as the streamed copy
        does."""
        command = build.host_install_command(container_name)
        unavailable = None
        try:
            result = await ssh_client.run(command, check=False, timeout=120)
            if result.exit_status == static_sshd.HOST_CACHE_MISSING:
                token = uuid4().hex[:12]
                renamed = False
                try:
                    for step, data in build.host_upload_steps(token):
                        uploaded = await ssh_client.run(step, input=data, encoding=None, check=False, timeout=300)
                        if uploaded.exit_status != 0:
                            unavailable = f"upload exit {uploaded.exit_status}: {uploaded.stderr!r}"
                            break
                    else:
                        renamed = True
                except (asyncssh.Error, OSError, TimeoutError) as exc:
                    # nothing went into the pod yet: a broken upload streams the build, as a failed one does
                    unavailable = f"upload raised: {exc!r}"
                finally:
                    if not renamed:
                        # a step failed (disk full, a corrupt file) or raised: drop this upload's own staging dir,
                        # so the host keeps nothing but the one verified copy per build
                        with contextlib.suppress(asyncssh.Error, OSError, TimeoutError):
                            await ssh_client.run(build.host_discard_command(token), check=False, timeout=60)
                if renamed:
                    result = await ssh_client.run(command, check=False, timeout=120)
                    if result.exit_status == static_sshd.HOST_CACHE_MISSING:
                        unavailable = "the uploaded copy did not verify"
        except (asyncssh.Error, OSError, TimeoutError) as exc:
            error = str(exc)
        else:
            if unavailable is not None:
                # e.g. no space or a read-only dir: the pod still gets the build, streamed as before
                logger.warning(_m(
                    "No copy of the pinned static sshd could be kept on the executor; streaming it into the pod",
                    extra=get_extra_info({**log_extra, "reason": unavailable}),
                ))
                return False
            if result.exit_status == 0:
                return True
            error = f"exit {result.exit_status}: {result.stderr}"
        logger.warning(_m(
            "Copying the pinned static sshd from the host failed",
            extra=get_extra_info({**log_extra, "error": error}),
        ))
        raise static_sshd.CopyFailed("host copy")

    async def _copy_static_sshd(
        self,
        docker_client: RentalDockerSdkClient,
        *,
        container_name: str,
        log_extra: dict,
        ssh_client: asyncssh.SSHClientConnection | None = None,
    ) -> str | None:
        """Copy the pinned static sshd into an image that has none, so no package mirror is needed at rent.
        Returns the in-container dir for the bootstrap's --static-dir; None leaves the image's own sshd (or, with no
        committed build for its arch, the package install). With ``ssh_client`` (the host) the files come from the
        executor's copy of the build instead of through the exec socket, unless no copy can be kept there. A failed copy step raises static_sshd.CopyFailed: the
        files left may be an older build or a mix of two, so the bootstrap must not start them, nor fall back to the
        mirrors."""
        try:
            probe_result = await exec_logged_rental_docker_sdk_operation(
                docker_client=docker_client,
                operation="exec_probe_static_sshd",
                exec_spec=ContainerExecSpec(
                    container_name=container_name, argv=("sh", "-c", static_sshd.PROBE_SCRIPT), idempotent=True
                ),
                log_extra=log_extra,
            )
        except Exception as exc:
            # the bootstrap's own execs report a container that is gone
            logger.warning(_m("Static sshd probe failed", extra=get_extra_info({**log_extra, "error": str(exc)})))
            return None
        probe = static_sshd.parse_probe(probe_result.stdout if probe_result.exit_status == 0 else "")
        if probe.image_sshd:
            return None
        build = static_sshd.load_build(probe.arch)
        if build is None:
            logger.warning(_m(
                "No pinned static sshd for this pod's architecture",
                extra=get_extra_info({**log_extra, "arch": probe.arch}),
            ))
            return None
        if probe.stamp == build.sums.strip():
            # a restarted container keeps the copy it got at create
            return static_sshd.IN_CONTAINER_DIR
        if ssh_client is not None and await self._copy_static_sshd_from_host(
            ssh_client, build, container_name=container_name, log_extra=log_extra
        ):
            return static_sshd.IN_CONTAINER_DIR
        for argv, data in build.copy_steps():
            try:
                result = await exec_logged_rental_docker_sdk_operation(
                    docker_client=docker_client,
                    operation="exec_copy_static_sshd",
                    exec_spec=ContainerExecSpec(container_name=container_name, argv=argv, stdin=data, idempotent=True),
                    log_extra=log_extra,
                )
                failed = result.exit_status != 0
                error = result.stderr
            except ContainerGoneBeforeExec:
                raise
            except Exception as exc:
                failed, error = True, str(exc)
            if failed:
                file = argv[5] if len(argv) > 5 else "SHA256SUMS"
                logger.warning(_m(
                    "Copying the pinned static sshd failed",
                    extra=get_extra_info({**log_extra, "file": file, "error": error}),
                ))
                raise static_sshd.CopyFailed(file)
        return static_sshd.IN_CONTAINER_DIR

    def _pod_ssh_host_key_script_path(self) -> Path:
        return Path(__file__).resolve().parent / "assets" / "pod_ssh_host_key.sh"

    async def install_pod_ssh_host_key(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        *,
        docker_client: RentalDockerSdkClient,
        container_name: str,
        pod_id: str,
        log_extra: dict,
    ) -> None:
        """Give the container the host key derived for this pod, so a recreated container (reboot,
        edit, template switch) presents the key the renter's known_hosts already holds. Best effort:
        on any failure the pod keeps the key its image generated, as before."""
        if not settings.VOLUME_MASTER_SECRET or not pod_id:
            return
        try:
            host_key = derive_pod_ssh_host_key(settings.VOLUME_MASTER_SECRET, pod_id)
            script = self._pod_ssh_host_key_script_path().read_text()
            # The CLI talks to the local daemon: one channel on the create's pinned SSH
            # session replaces the WAN Docker API readiness/exec round trips.
            exec_spec = ContainerExecSpec(
                container_name=container_name,
                argv=("sh", "-c", script, "pod_ssh_host_key", host_key.public_openssh),
                stdin=host_key.private_openssh,
                idempotent=True,
            )
            command = shlex.join(("/usr/bin/docker", "exec", "-i", "-u", "0", container_name, *exec_spec.argv))
            started_ms = now_ms()
            async with asyncio.timeout(60):
                try:
                    result = await ssh_client.run(command, input=host_key.private_openssh, check=False)
                except asyncssh.ChannelOpenError:
                    result = None
                logger.info(_m(
                    "Pod SSH host key installation finished",
                    extra=get_extra_info({**log_extra, "duration_ms": now_ms() - started_ms,
                                          "exit_status": result.exit_status if result else None}),
                ))
                if result is None or result.exit_status != 0:
                    # Keep the SDK readiness/retry path if the cheap attempt failed.
                    # Its output may echo stdin, so log only the status here.
                    fallback = await docker_client.exec_in_container(exec_spec)
                    logger.info(_m(
                        "Pod SSH host key fallback finished",
                        extra=get_extra_info({**log_extra, "duration_ms": now_ms() - started_ms,
                                              "exit_status": fallback.exit_status}),
                    ))
                    if fallback.exit_status != 0:
                        raise RuntimeError("pod SSH host key fallback failed")
        except Exception as exc:
            logger.warning(
                _m(
                    "Failed to install pod SSH host key",
                    extra=get_extra_info({**log_extra, "container_name": container_name, "error": str(exc),
                                         "error_type": type(exc).__name__}),
                ),
            )

    async def _record_sshd_verdict(
        self, key: str | None, *, failed: bool, log_extra: dict, stamp: str = "1"
    ) -> None:
        if not key:
            return
        try:
            if failed:
                await self.redis_service.set(key, stamp, ex=SSHD_BOOTSTRAP_FAILED_TTL_SECONDS)
            else:
                await self.redis_service.delete(key)
        except Exception:  # noqa: BLE001 — the create's own result still goes out
            logger.warning(
                _m(
                    "sshd bootstrap verdict could not be recorded",
                    extra=get_extra_info({**log_extra, "failed": failed}),
                ),
                exc_info=True,
            )

    async def add_ssh_public_keys_with_rental_docker(
        self,
        docker_client: RentalDockerSdkClient,
        *,
        container_name: str,
        public_keys: list[str] | tuple[str, ...],
        log_tag: str,
        log_extra: dict,
    ) -> None:
        exec_spec = build_authorized_keys_exec_spec(
            container_name=container_name,
            public_keys=public_keys,
        )
        result = await exec_logged_rental_docker_sdk_operation(
            docker_client=docker_client,
            operation="exec_add_authorized_keys",
            exec_spec=exec_spec,
            log_extra=log_extra,
        )
        if result.exit_status != 0:
            await self.stream_log(
                result.stderr or result.stdout or "Failed to add SSH public keys",
                "error",
                log_tag,
            )
            logger.warning(
                _m(
                    "Failed to add SSH public keys",
                    extra=get_extra_info({
                        **log_extra,
                        "container_name": container_name,
                        "exit_status": result.exit_status,
                        "stdout": result.stdout,
                        "stderr": result.stderr,
                    }),
                )
            )
            raise Exception(
                "Failed to add SSH public keys: "
                f"exit_status={result.exit_status}; "
                f"stderr={result.stderr}; stdout={result.stdout}"
            )

    async def remove_ssh_public_keys_with_rental_docker(
        self,
        docker_client: RentalDockerSdkClient,
        *,
        container_name: str,
        public_keys: list[str] | tuple[str, ...],
        log_tag: str,
        log_extra: dict,
    ) -> None:
        exec_spec = build_remove_authorized_keys_exec_spec(
            container_name=container_name,
            public_keys=public_keys,
        )
        result = await exec_logged_rental_docker_sdk_operation(
            docker_client=docker_client,
            operation="exec_remove_authorized_keys",
            exec_spec=exec_spec,
            log_extra=log_extra,
        )
        if result.exit_status != 0:
            await self.stream_log(
                result.stderr or result.stdout or "Failed to remove SSH public keys",
                "error",
                log_tag,
            )
            logger.warning(
                _m(
                    "Failed to remove SSH public keys",
                    extra=get_extra_info({
                        **log_extra,
                        "container_name": container_name,
                        "exit_status": result.exit_status,
                        "stdout": result.stdout,
                        "stderr": result.stderr,
                    }),
                )
            )
            raise Exception(
                "Failed to remove SSH public keys: "
                f"exit_status={result.exit_status}; "
                f"stderr={result.stderr}; stdout={result.stdout}"
            )

    async def add_environment_variables_with_rental_docker(
        self,
        docker_client: RentalDockerSdkClient,
        *,
        container_name: str,
        environment: dict[str, str] | None,
        log_tag: str,
        log_extra: dict,
    ) -> str | None:
        # returns the failure cause, or None when the environment was applied
        exec_spec = build_environment_exec_spec(
            container_name=container_name,
            environment=environment,
        )
        if exec_spec is None:
            return None

        try:
            result = await exec_logged_rental_docker_sdk_operation(
                docker_client=docker_client,
                operation="exec_append_environment",
                exec_spec=exec_spec,
                log_extra=log_extra,
            )
        except ContainerGoneBeforeExec:
            # Not a failure of this step: the container has left, and the create explains the exit.
            raise
        except Exception as exc:
            await self.stream_log("Failed to set environment variables", "error", log_tag)
            logger.warning(
                _m(
                    "Failed to set environment variables",
                    extra=get_extra_info({
                        **log_extra,
                        "container_name": container_name,
                        "error": str(exc),
                    }),
                ),
                exc_info=True,
            )
            return str(exc)

        if result.exit_status != 0:
            await _raise_if_killed_after_exec(
                docker_client, container_name=container_name, exit_status=result.exit_status
            )
            await self.stream_log(
                result.stderr or result.stdout or "Failed to set environment variables",
                "error",
                log_tag,
            )
            logger.warning(
                _m(
                    "Failed to set environment variables",
                    extra=get_extra_info({
                        **log_extra,
                        "container_name": container_name,
                        "exit_status": result.exit_status,
                        "stdout": result.stdout,
                        "stderr": result.stderr,
                    }),
                )
            )
            return f"exit_status={result.exit_status}; stderr={result.stderr}; stdout={result.stdout}"

        return None

    async def resolve_sysbox_subuid_base(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        log_extra: dict,
    ) -> int | None:
        """Read the host uid that sysbox maps container root to, None if unusable.

        The SSH session lands inside the executor container, whose own /etc/subuid
        carries no sysbox entry; the executor shares the host PID namespace, so the
        host copy is reachable through the host init's root.
        """
        result = await ssh_client.run("cat /proc/1/root/etc/subuid")
        sysbox_entries: list[str] = [
            line for line in (result.stdout or "").splitlines()
            if line.startswith("sysbox:")
        ]
        if not sysbox_entries:
            return None

        try:
            _, subuid_base_text, slice_size_text = sysbox_entries[0].strip().split(":")
            subuid_base: int = int(subuid_base_text)
            slice_size: int = int(slice_size_text)
        except ValueError:
            return None

        if slice_size != SYSBOX_SUBUID_SLICE_SIZE:
            logger.warning(
                _m(
                    "sysbox subuid range is not a single slice; cannot align s3fs owner",
                    extra=get_extra_info({**log_extra, "slice_size": slice_size}),
                )
            )
            return None

        return subuid_base

    async def create_s3fs_volume(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        log_extra: dict,
        volume_info: ExternalVolumeInfo,
        log_tag: str,
        sysbox_subuid_base: int | None,
    ):
        # The name arrives from the backend and lands in a plugin alias, a volume
        # name and two shell commands — refuse it before any of that.
        if not _is_safe_docker_volume_name(volume_info.name):
            message = f"Unsafe external volume name: {volume_info.name!r}"
            logger.warning(_m(f"s3fs_volume failed. {message}", extra=get_extra_info({**log_extra})))
            return False, message

        plugin_alias: str = _s3fs_plugin_alias(volume_info.name)

        # DAH-2496: the kernel cannot ID-shift a FUSE mount, so under sysbox the
        # pod's root would see the bucket as nobody. s3fs keeps owner in object
        # metadata, so report the objects as owned by the pod's root instead.
        # DAH-4636: s3fs checks access against that forced owner with the stored mode,
        # so a non-root pod user could not reopen its own 0600 file; umask=0000 makes
        # s3fs report and check 0777 for every object.
        mount_options: str = "allow_other,umask=0000"
        if sysbox_subuid_base is not None:
            mount_options = f"allow_other,umask=0000,uid={sysbox_subuid_base},gid={sysbox_subuid_base}"
        if volume_info.endpoint:
            # an S3-compatible store (Hippius) instead of AWS. s3fs calls the signing region `endpoint`. The last two
            # make large files several times faster there (1 GiB from a US pod: 32 to 90-130 MB/s cold read)
            mount_options += f",url={volume_info.endpoint},use_path_request_style,sigv4"
            if volume_info.region:
                mount_options += f",endpoint={volume_info.region}"
            mount_options += ",parallel_count=32,multipart_size=64"

        # an unread CPU, a timed-out read included, gets the x86 build, so an x86 rental never fails on this read
        try:
            uname = await _run_with_host_timeout(ssh_client, "uname -m", _LOOPBACK_PLUGIN_UNAME_TIMEOUT_SECONDS)
            is_arm = (uname.stdout or "").strip() in ("aarch64", "arm64")
        except TimeoutError:
            is_arm = False
        plugin_image = S3FS_PLUGIN_IMAGE_ARM64 if is_arm else S3FS_PLUGIN_IMAGE

        stale = await self._remove_s3fs_plugin_of_another_build(
            ssh_client, plugin_alias, volume_info.name, plugin_image
        )
        if stale is not None:
            logger.warning(_m(f"s3fs_volume failed. {stale}", extra=get_extra_info({**log_extra})))
            return False, stale

        setup_results: list[asyncssh.SSHCompletedProcess] = (
            await self._install_s3fs_plugin_instance(
                ssh_client=ssh_client,
                plugin_alias=plugin_alias,
                plugin_image=plugin_image,
                volume_info=volume_info,
                mount_options=mount_options,
                log_extra=log_extra,
            )
        )

        create_command: str = (
            f"/usr/bin/docker volume create -d {plugin_alias} {volume_info.name}"
        )
        result = await self.execute_and_stream_logs(
            ssh_client=ssh_client,
            command=create_command,
            log_tag=log_tag,
            log_text="Creating docker volume",
            log_extra=log_extra,
            raise_exception=False,
        )
        if not result[0]:
            setup_results.extend(
                await self._drop_legacy_shared_s3fs_volume(ssh_client, volume_info.name)
            )
            result = await self.execute_and_stream_logs(
                ssh_client=ssh_client,
                command=create_command,
                log_tag=log_tag,
                log_text="Creating docker volume",
                log_extra=log_extra,
                raise_exception=False,
            )

        is_success, message = result
        if not is_success:
            responses_text = message
            for i, r in enumerate(setup_results):
                responses_text += f"|Step {i}: exit={r.exit_status}, stdout={r.stdout}, stderr={r.stderr}"
            logger.warning(_m(f"s3fs_volume failed. {responses_text}",extra=get_extra_info({**log_extra})))
        else:
            logger.info(_m("s3fs_volume success", extra=get_extra_info({**log_extra})))

        return result

    async def _install_s3fs_plugin_instance(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        plugin_alias: str,
        plugin_image: str,
        volume_info: ExternalVolumeInfo,
        mount_options: str,
        log_extra: dict,
    ) -> list[asyncssh.SSHCompletedProcess]:
        """Install and configure the plugin instance that serves this one volume."""
        install_command: str = (
            f"/usr/bin/docker plugin install {plugin_image} "
            f"--alias {plugin_alias} --grant-all-permissions --disable"
        )
        # the install pulls the plugin from Docker Hub every time; one TLS timeout there failed the whole rental
        install_result = await ssh_client.run(install_command)
        for _ in range(S3FS_PLUGIN_INSTALL_RETRIES):
            if install_result.exit_status == 0 or "already exists" in (install_result.stderr or ""):
                break
            await asyncio.sleep(S3FS_PLUGIN_INSTALL_RETRY_WAIT_SECONDS)
            install_result = await ssh_client.run(install_command)
        commands: list[str] = [
            f"/usr/bin/docker plugin disable {plugin_alias} -f",
            # backend-sent keys and options: each assignment is one quoted word
            f"/usr/bin/docker plugin set {plugin_alias} "
            f"{shlex.quote(f'AWSACCESSKEYID={volume_info.iam_user_access_key}')} "
            f"{shlex.quote(f'AWSSECRETACCESSKEY={volume_info.iam_user_secret_key}')}",
            f"/usr/bin/docker plugin set {plugin_alias} {shlex.quote(f'DEFAULT_S3FSOPTS={mount_options}')}",
        ]
        results = [install_result] + [await ssh_client.run(command) for command in commands]
        # between disable and enable: disable drops the instance's mounts, enable takes the ones that are there
        cache_disk = await ssh_client.run(s3fs_cache_disk.cache_disk_command(plugin_alias))
        logger.info(_m("s3fs_cache_disk", extra=get_extra_info({**log_extra, "result": (cache_disk.stdout or "").strip()})))
        results.append(await ssh_client.run(f"/usr/bin/docker plugin enable {plugin_alias}"))
        return results

    async def _remove_s3fs_plugin_of_another_build(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        plugin_alias: str,
        volume_name: str,
        plugin_image: str,
    ) -> str | None:
        """Remove this volume's plugin instance when it is of another build (the old s3fs 1.86 one, or the x86 one on
        an ARM node), which the install would only reconfigure ("already exists") and leave serving the rental. None
        when nothing of another build is left; else why it stays, and the rental fails rather than run on it."""
        installed = await ssh_client.run(
            f"/usr/bin/docker plugin inspect --format '{{{{.PluginReference}}}}' {plugin_alias}"
        )
        reference = (installed.stdout or "").strip() if installed.exit_status == 0 else ""
        if not reference or _s3fs_plugin_is_current(reference, plugin_image):
            return None
        # a container that references the volume, running or stopped (an edit/reboot parks the pod's one), keeps the
        # instance in use: disabling it would leave that pod without its Volume, so the old build serves it until no
        # container references the volume. An unreadable list counts as held
        holders = await ssh_client.run(f"/usr/bin/docker ps -aq --filter volume={shlex.quote(volume_name)}")
        if holders.exit_status != 0 or (holders.stdout or "").strip():
            return None
        # its volume handle keeps the instance in use, so `plugin rm` fails until the handle is gone; the data is in the
        # bucket. Docker cannot remove a volume whose driver is disabled, so the instance is enabled first (a no-op
        # error when it already is)
        await ssh_client.run(f"/usr/bin/docker plugin enable {plugin_alias}")
        await ssh_client.run(f"/usr/bin/docker volume rm {volume_name}")
        await ssh_client.run(f"/usr/bin/docker plugin disable {plugin_alias} -f")
        removed = await ssh_client.run(f"/usr/bin/docker plugin rm {plugin_alias}")
        if removed.exit_status == 0:
            return None
        return (
            f"the s3fs plugin instance {plugin_alias} of an older build ({reference}) could not be removed: "
            f"{(removed.stderr or '').strip() or f'exit {removed.exit_status}'}"
        )

    async def _drop_legacy_shared_s3fs_volume(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        volume_name: str,
    ) -> list[asyncssh.SSHCompletedProcess]:
        """Free a volume name still held by the pre-DAH-2512 shared plugin instance.

        Docker refuses both create and rm of the name while that instance is
        disabled — it cannot query it — so enable it first and leave it enabled:
        pods still mounting through it keep working. Dropping the handle is safe,
        the data lives in the bucket.
        """
        return [
            await ssh_client.run(
                f"/usr/bin/docker plugin enable {LEGACY_S3FS_PLUGIN_ALIAS}"
            ),
            await ssh_client.run(f"/usr/bin/docker volume rm {volume_name}"),
        ]

    async def _remove_host_volumes_of_refused_create(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        default_extra: dict,
        local_volume: str | None,
        external_volume_name: str | None,
    ) -> None:
        """Remove what a create made before refusing itself: the local volume it created and
        the external volume with its plugin instance. Best effort; the refusal goes out anyway."""
        try:
            if external_volume_name:
                # The plugin goes only once the volume is gone, as in delete_container: a volume still in use
                # keeps its mount. The rm raises here (so the plugin stays) unless the volume no longer exists.
                quoted = shlex.quote(external_volume_name)
                await retry_ssh_command(
                    ssh_client,
                    f"/usr/bin/docker volume rm {quoted} 2>/dev/null"
                    f" || ! /usr/bin/docker volume inspect {quoted} >/dev/null 2>&1",
                    "drop_refused_create_volumes",
                    max_attempts=1,
                )
                await self.remove_s3fs_volume_plugin(ssh_client, external_volume_name)
            if local_volume:
                await remove_finished_helpers_mounting(ssh_client, local_volume)
                await retry_ssh_command(
                    ssh_client,
                    f"/usr/bin/docker volume rm {shlex.quote(local_volume)} 2>/dev/null || true",
                    "drop_refused_create_volumes",
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                _m(
                    "Failed to remove the volumes of a refused create",
                    extra=get_extra_info({**default_extra, "error": str(exc)}),
                )
            )

    async def remove_s3fs_volume_plugin(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        volume_name: str,
    ) -> None:
        """Drop the plugin instance that served this volume, leaving the rest alone."""
        if not _is_safe_docker_volume_name(volume_name):
            return

        plugin_alias: str = _s3fs_plugin_alias(volume_name)
        await ssh_client.run(f"/usr/bin/docker plugin disable {plugin_alias} -f")
        await ssh_client.run(f"/usr/bin/docker plugin rm {plugin_alias}")

    async def run_jupyter(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        container_name: str,
        jupyter_token: str,
        jupyter_port: int,
        log_tag: str,
        log_extra: dict,
        local_volume: str | None = None,
        local_volume_path: str = '/root',
        encrypted_local_volume: bool = False,
    ):
        # refused before any command runs on the host, not halfway through the copy
        root_sed = _jupyter_root_sed(local_volume_path if local_volume or encrypted_local_volume else "/root")
        script = _run_jupyter_script()
        if local_volume and not encrypted_local_volume:
            temp_container_name = f"temp_jupyter_copy_{uuid4()}"
            try:
                # attached, not -d: a detached copy races the `rm -f` below and a failed write is
                # never seen, so the chmod later fails with "No such file or directory".
                # rm -f first: the volume is the renter's, so whatever sits at the target
                # (a FIFO would block the open forever) is unlinked, not opened; the timeout is the
                # backstop, after which the `rm -fv` below kills the container.
                command = (
                    f"/usr/bin/docker run --rm -i -v "
                    f"{_quote_safe_docker_volume_name(local_volume, field_name='local_volume')}:/mnt "
                    f"--name {temp_container_name} --entrypoint sh "
                    f"daturaai/compute-subnet-executor:latest -c "
                    + shlex.quote(f"rm -f /mnt/run_jupyter.sh && sed {root_sed} > /mnt/run_jupyter.sh")
                )
                await self.execute_and_stream_logs(
                    ssh_client=ssh_client,
                    command=command,
                    log_tag=log_tag,
                    log_text="Creating temporary container for script copy",
                    log_extra=log_extra,
                    timeout=_JUPYTER_SCRIPT_COPY_TIMEOUT_SEC,
                    raise_exception=True,
                    stdin_data=script,
                    # a killed write can leave an empty script and no stderr; only the status shows it
                    check_exit_status=True,
                )
            finally:
                command = f"/usr/bin/docker rm -fv {temp_container_name}"
                await self.execute_and_stream_logs(
                    ssh_client=ssh_client,
                    command=command,
                    log_tag=log_tag,
                    log_text="Removing temporary container",
                    log_extra=log_extra,
                    raise_exception=False,
                )

            # local_volume_path comes from the renter's template, so it reaches the
            # host shell only through shlex.quote — same as the branch below.
            container_q = shlex.quote(container_name)
            script_q = shlex.quote(f"{local_volume_path}/run_jupyter.sh")
            command = (
                f"/usr/bin/docker exec -u 0 {container_q} "
                f"sh -c {shlex.quote(f'chmod +x {script_q}')}"
            )
            await self.execute_and_stream_logs(
                ssh_client=ssh_client,
                command=command,
                log_tag=log_tag,
                log_text="Making run_jupyter.sh executable",
                log_extra=log_extra,
                raise_exception=True,
            )

            command = (
                f"/usr/bin/docker exec -i -u 0 {container_q} sh -c "
                f"{shlex.quote(f'read JUPYTER_PASSWORD; {script_q} --password=$JUPYTER_PASSWORD --port={jupyter_port}')}"
            )
            status, error = await self.execute_and_stream_logs(
                ssh_client=ssh_client,
                command=command,
                log_tag=log_tag,
                log_text="Running jupyter from volume",
                log_extra=log_extra,
                raise_exception=False,
                stdin_data=f"{jupyter_token}\n",
            )
        else:
            target_path = local_volume_path if encrypted_local_volume else "/root"
            container_q = shlex.quote(container_name)
            target_q = shlex.quote(target_path)
            # DAH-3639: `docker cp` into the container's /tmp fails with "Could not
            # find the file /tmp in container" even after the directory exists, because
            # the daemon resolves the destination against the container's rootfs while
            # the container's own exec namespace sees the directory. `docker exec` runs
            # inside that namespace, so the script is piped in from the host instead.
            command = (
                f"/usr/bin/docker exec -u 0 {container_q} "
                f"sh -c {shlex.quote(f'mkdir -p {target_q}')}"
            )
            await self.execute_and_stream_logs(
                ssh_client=ssh_client,
                command=command,
                log_tag=log_tag,
                log_text="Preparing Jupyter script directory",
                log_extra=log_extra,
                raise_exception=True,
            )
            command = (
                f"sed {root_sed} | /usr/bin/docker exec -i -u 0 {container_q} "
                f"sh -c {shlex.quote(f'cat > {target_q}/run_jupyter.sh && chmod +x {target_q}/run_jupyter.sh')}"
            )
            await self.execute_and_stream_logs(
                ssh_client=ssh_client,
                command=command,
                log_tag=log_tag,
                log_text="Installing run_jupyter.sh",
                log_extra=log_extra,
                raise_exception=True,
                stdin_data=script,
            )
            command = (
                f"/usr/bin/docker exec -i -u 0 {container_q} sh -c "
                f"{shlex.quote(f'read JUPYTER_PASSWORD; {target_q}/run_jupyter.sh --password=$JUPYTER_PASSWORD --port={jupyter_port}')}"
            )
            status, error = await self.execute_and_stream_logs(
                ssh_client=ssh_client,
                command=command,
                log_tag=log_tag,
                log_text="Running jupyter",
                log_extra=log_extra,
                raise_exception=False,
                stdin_data=f"{jupyter_token}\n",
            )

        # Only raise exception for actual errors, not warnings or info messages
        if not status and error and any(keyword.lower() in error.lower() for keyword in [
            "Error", "FATAL", "CRITICAL", "Traceback", "Exception",
            "Permission denied", "Address already in use", "No such file or directory",
            "Connection refused", "Port already in use", "Failed to start"
        ]):
            raise Exception(error)

    async def get_docker_root_dir(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        timeout: int | None = None,
    ) -> str:
        """Docker's data root, "" when the host shows none (see _docker_root_dir_shell)."""
        return (await self.read_docker_root_dir(ssh_client, timeout))[0]

    @staticmethod
    async def read_docker_root_dir(
        ssh_client: asyncssh.SSHClientConnection,
        timeout: int | None = None,
    ) -> tuple[str, str]:
        """Docker's data root ("" when unknown) and why `docker info` showed none ("" when it did)."""
        command = _docker_root_dir_shell() + "printf '%s\\n' \"$root\""
        if timeout is None:
            result = await ssh_client.run(command)
        else:
            result = await ssh_client.run(command, timeout=timeout)
        return _parse_docker_root_dir(result.stdout or "")

    @staticmethod
    def _get_local_volume_create_timeout(limit: int | None, requested_timeout: int) -> int:
        if requested_timeout == 0:
            return requested_timeout
        if not limit or limit <= _LOCAL_VOLUME_TIMEOUT_THRESHOLD_GB:
            return requested_timeout

        scaled_timeout = _LOCAL_VOLUME_TIMEOUT_BASE_SEC + (
            (limit + _LOCAL_VOLUME_TIMEOUT_GB_PER_SEC - 1)
            // _LOCAL_VOLUME_TIMEOUT_GB_PER_SEC
        )
        return max(requested_timeout, min(scaled_timeout, _LOCAL_VOLUME_TIMEOUT_MAX_SEC))

    async def _fall_back_to_old_loopback_plugin(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        timeout: int,
        log_extra: dict,
        current_plugin_unusable_reason: str,
        docker_root_dir: str | None,
    ) -> str:
        """An older plugin for one new volume when the current one cannot be used: the previous
        version first (its volumes behave as today), set up as the flag off would when it is not
        enabled yet and the data root is known, then the legacy one only if it is already enabled,
        so a node the current install does not reach keeps renting. With the flag off only the
        legacy plugin, the one RentalVerificationCheck then names to the backend's health check.
        Returns the driver to create on, else raises NoUsableLoopbackPluginError; never installs or
        enables the legacy plugin. The only place a plugin command may name the old plugins; it goes away with them."""
        current_alias = current_loopback_plugin_alias()
        old_plugin_aliases = (
            (LOOPBACK_PLUGIN_ALIAS, LEGACY_LOOPBACK_PLUGIN_ALIAS)
            if settings.LOOPBACK_PLUGIN_V2_ENABLED and current_alias != LOOPBACK_PLUGIN_ALIAS
            else (LEGACY_LOOPBACK_PLUGIN_ALIAS,)
        )
        old_plugin_states: dict[str, str] = {}
        for old_plugin_alias in old_plugin_aliases:
            try:
                state_result = await _run_with_host_timeout(
                    ssh_client, _loopback_plugin_state_command(old_plugin_alias), timeout
                )
                old_plugin_states[old_plugin_alias] = (state_result.stdout or "").strip() or "unknown"
            except TimeoutError:
                old_plugin_states[old_plugin_alias] = "unknown"
            if old_plugin_states[old_plugin_alias] == "true":
                break
            if old_plugin_alias == LOOPBACK_PLUGIN_ALIAS and docker_root_dir is not None:
                # a node that joined with v3 on never had v2: without this a host that refuses the
                # direct-I/O loop lost every size-limited rent (review, 30.10)
                previous_plugin_unusable_reason = await self._set_up_loopback_plugin(
                    ssh_client, docker_root_dir, LOOPBACK_PLUGIN_ALIAS
                )
                if previous_plugin_unusable_reason is None:
                    break
                old_plugin_states[old_plugin_alias] += f" ({previous_plugin_unusable_reason})"
        else:
            raise NoUsableLoopbackPluginError(current_plugin_unusable_reason, current_alias, old_plugin_states)
        logger.warning(
            _m(
                "Loopback plugin unusable; creating this volume on an older plugin",
                extra=get_extra_info(
                    {**log_extra, "loopback_plugin": old_plugin_alias, "reason": current_plugin_unusable_reason}
                ),
            )
        )
        return old_plugin_alias

    @staticmethod
    async def _get_current_loopback_plugin_state(ssh_client: asyncssh.SSHClientConnection, requested_timeout: int) -> str:
        # `plugin inspect` output of the current plugin ("true", "false", empty when absent), "unknown" when the read timed out
        try:
            state_result = await _run_with_host_timeout(
                ssh_client, _current_loopback_plugin_state_command(), requested_timeout
            )
        except TimeoutError:
            return "unknown"
        return (state_result.stdout or "").strip()

    @staticmethod
    async def _set_up_loopback_plugin(
        ssh_client: asyncssh.SSHClientConnection, docker_root_dir: str, alias: str
    ) -> str | None:
        # the pinned build under this alias, installed, verified and enabled on the host (v3: and
        # probed); returns why it cannot be used, None once it can
        generation = LOOPBACK_PLUGIN_BUILDS[alias].generation
        try:
            # the executor's CPU picks the build; bounded like every host command here. An unread CPU gets
            # the x86 build, as every host did before aarch64 ones joined
            uname = await _run_with_host_timeout(ssh_client, "uname -m", _LOOPBACK_PLUGIN_UNAME_TIMEOUT_SECONDS)
            arch = "aarch64" if (uname.stdout or "").strip() in ("aarch64", "arm64") else None
            if loopback_plugin_build(alias, arch) is None:
                return f"{generation} has no published {arch} build"
            setup_timeout_seconds = (
                _LOOPBACK_PLUGIN_PROBED_SETUP_TIMEOUT_SECONDS
                if loopback_plugin_probe_marker_path(alias)
                else _LOOPBACK_PLUGIN_INSTALL_TIMEOUT_SECONDS
            )
            setup_execution = await _run_with_host_timeout(
                ssh_client,
                loopback_plugin_setup_command(docker_root_dir, alias, setup_timeout_seconds, arch),
                setup_timeout_seconds,
            )
            if setup_execution.exit_status == 0:
                return None
            return (
                f"{generation} setup exit {setup_execution.exit_status}: "
                f"{(setup_execution.stderr or '').strip()[:_PROBE_OUTPUT_LOG_CAP]}"
            )
        except (SshSessionMayStillBeTakenError, asyncssh.Error):
            raise
        except TimeoutError:
            return f"{generation} setup timed out"
        except Exception as exc:
            # SSH errors can contain provider banners or credentials. Log only the type.
            return f"{generation} setup error: {type(exc).__name__}"

    async def _pick_loopback_driver_for_new_volume(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        timeout: int,
        log_extra: dict,
        host_probe: VolumeHostProbe | None,
    ) -> str:
        if not settings.LOOPBACK_PLUGIN_V2_ENABLED:
            return await self._fall_back_to_old_loopback_plugin(
                ssh_client, timeout, log_extra, "v2 disabled by LOOPBACK_PLUGIN_V2_ENABLED", None
            )
        current_alias = current_loopback_plugin_alias()
        if host_probe is not None and host_probe.loopback_plugin_enabled:
            return current_alias
        root, root_error = (
            (host_probe.docker_root_dir, host_probe.root_error)
            if host_probe
            else await self.read_docker_root_dir(ssh_client)
        )
        if not root.startswith("/"):
            # An existing enabled plugin remains usable even when DockerRootDir could not be read
            # (a probe already said it is not enabled).
            if host_probe is None and await self._get_current_loopback_plugin_state(ssh_client, timeout) == "true":
                return current_alias
            return await self._fall_back_to_old_loopback_plugin(
                ssh_client,
                timeout,
                log_extra,
                "Docker data root unknown" + (f" ({root_error})" if root_error else ""),
                None,
            )
        reason = await self._set_up_loopback_plugin(ssh_client, root, current_alias)
        if reason is None:
            return current_alias
        return await self._fall_back_to_old_loopback_plugin(ssh_client, timeout, log_extra, reason, root)

    async def create_local_volume(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        docker_client: RentalDockerSdkClient,
        local_volume: str,
        log_tag: str,
        log_text: str,
        log_extra: dict,
        limit: int | None = None,
        timeout: int = 10,
        sparse: bool = False,
        host_probe: VolumeHostProbe | None = None,
        labels: dict[str, str] | None = None,
        folder_volume_without_loop_plugin: bool = False,
    ):
        """Returns the volume's driver, None for a folder volume.

        `folder_volume_without_loop_plugin` (DAH-7683, an uncapped container): a host with no usable loop plugin
        gets a folder volume with no size, as before the sized volume, in place of a failed rent."""
        if limit is not None and limit > _FRESH_SIZING_MAX_VOLUME_GB:
            raise ValueError(
                f"New local volume size {limit} GB exceeds the "
                f"{_FRESH_SIZING_MAX_VOLUME_GB} GB limit"
            )
        requested_timeout = timeout
        _quote_safe_docker_volume_name(
            local_volume,
            field_name="local_volume",
        )
        if limit:
            try:
                loopback_plugin_name = await self._pick_loopback_driver_for_new_volume(
                    ssh_client, requested_timeout, log_extra, host_probe
                )
            except NoUsableLoopbackPluginError as exc:
                if not folder_volume_without_loop_plugin:
                    raise
                logger.warning(_m("folder_volume_without_loop_plugin", extra=get_extra_info({**log_extra, "error": str(exc)})))
                limit = None
        if limit:
            # DAH-2265 Plan 3: the loopback plugin preallocates the whole backing file
            # by default (creation time scales with size). `sparse=true` writes a sparse
            # file (creation ~flat) while still capping the volume at `size`. Gated to
            # full-node rentals only — see the caller — because a sparse partial volume
            # leaves its unwritten space free in df AND still counts its declared size in
            # resolve_volume_sizing(), double-counting the pool and overcommitting host disk.
            volume_driver = loopback_plugin_name
            volume_driver_opts = {"size": f"{limit}g"}
            if sparse:
                volume_driver_opts["sparse"] = "true"
        else:
            loopback_plugin_name = None
            volume_driver = None
            volume_driver_opts = None

        timeout = self._get_local_volume_create_timeout(limit, timeout)
        volume_log_extra = {
            **log_extra,
            "local_volume": local_volume,
            "volume_limit_gb": limit,
            "requested_timeout_seconds": requested_timeout,
            "effective_timeout_seconds": timeout,
            "timeout_scaled": timeout != requested_timeout,
            "loopback_plugin": loopback_plugin_name,
            "sparse": bool(sparse and limit),
        }
        logger.info(
            _m(
                "Preparing local Docker volume creation",
                extra=get_extra_info(volume_log_extra),
            )
        )
        await self.stream_log(log_text, "success", log_tag)
        await run_logged_rental_docker_sdk_operation(
            operation="create_volume",
            log_extra=volume_log_extra,
            call=lambda: docker_client.create_volume(
                volume_name=local_volume,
                driver=volume_driver,
                driver_opts=volume_driver_opts,
                timeout=timeout,
                labels=labels,
            ),
            volume_name=local_volume,
            volume_driver=volume_driver,
            volume_driver_opts=volume_driver_opts,
            timeout_seconds=timeout,
        )
        return volume_driver

    async def _get_fs_available_bytes(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        docker_root_dir: str,
    ) -> int:
        # Delegates to the shared helper so the grant path (here) and the disk-tight reclaim
        # (container_cleanup) can never disagree on how free disk is measured — a df fix landing in
        # one copy only would make the validator grant a cache the backstop immediately reclaims.
        return await df_available_bytes(ssh_client, docker_root_dir)

    async def _get_existing_vloopback_bytes(
        self,
        ssh_client: asyncssh.SSHClientConnection,
    ) -> int:
        list_result = await ssh_client.run(
            '/usr/bin/docker volume ls --format "{{.Name}} {{.Driver}}"'
        )
        if getattr(list_result, "exit_status", 0) != 0:
            raise Exception(
                f"docker volume ls failed: {getattr(list_result, 'stderr', '')}"
            )

        volume_names = []
        for line in (list_result.stdout or "").splitlines():
            parts = line.strip().split(maxsplit=1)
            if len(parts) != 2:
                continue
            name, driver = parts
            if _is_reserved_vloopback_volume(name, driver):
                volume_names.append(name)
        return await self._inspect_vloopback_volumes_bytes(ssh_client, volume_names)

    async def _inspect_vloopback_volumes_bytes(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        volume_names: list[str],
    ) -> int:
        """Sum of the declared sizes of the given vloopback volumes (one `docker volume inspect`);
        0 without a command when there is nothing to inspect."""
        if not volume_names:
            return 0

        names = " ".join(shlex.quote(name) for name in volume_names)
        inspect_result = await ssh_client.run(
            f"/usr/bin/docker volume inspect {names} "
            "--format '{{index .Status \"size-max\"}}|{{index .Options \"size\"}}'"
        )
        if getattr(inspect_result, "exit_status", 0) != 0:
            stderr = getattr(inspect_result, "stderr", "") or ""
            errors = [line for line in stderr.splitlines() if line.strip()]
            if not errors or not all("no such volume" in line.lower() for line in errors):
                raise Exception(f"docker volume inspect failed: {stderr}")
            # A listed volume was removed before this inspect (a renter deleting a pod while creating
            # the next one): it holds no disk now, so size from the volumes that are still there.
            if len(volume_names) == 1:
                return 0
            total_bytes = 0
            for volume_name in volume_names:
                total_bytes += await self._inspect_vloopback_volumes_bytes(ssh_client, [volume_name])
            return total_bytes

        total_bytes = 0
        for volume_name, line in zip(volume_names, (inspect_result.stdout or "").splitlines()):
            line = line.strip()
            if not line:
                continue
            size_max_raw, _, size_option_raw = line.partition("|")
            size_bytes = _parse_volume_size_to_bytes(size_max_raw)
            if size_bytes is None:
                size_bytes = _parse_volume_size_to_bytes(size_option_raw)
            if size_bytes is not None:
                total_bytes += size_bytes
            else:
                # Undercounting existing volumes inflates the reconstructed pool.
                logger.info(
                    _m(
                        "vloopback_fresh_sizing_unparsable_volume_size",
                        extra=get_extra_info({
                            "volume_name": volume_name,
                            "inspect_line": line,
                        }),
                    )
                )
        return total_bytes

    @staticmethod
    def measures_host_for_volume_sizing(payload: ContainerCreateRequest) -> bool:
        """True when `resolve_volume_sizing` will measure the host (the fresh DAH-2183 contract);
        False for the two passthrough contracts it returns without any SSH command."""
        return payload.storage_limit_gb is not None and payload.disk_share is not None

    async def probe_volume_host(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        *,
        with_df: bool,
        log_extra: dict,
    ) -> VolumeHostProbe | None:
        """DAH-3240: the volume-stage host facts in one SSH round trip.

        Replaces `docker info` + the df helper container + `docker volume ls` (fresh sizing) and the
        second `docker info` + the unconditional `docker plugin install` (create) — five serial
        commands, one of them a Docker Hub round trip — with one command and, when vloopback
        volumes exist, the same `docker volume inspect` as before. On any failure it returns None
        and the callers take the per-command path, except when its channel may still hold the
        host's only SSH session: SshSessionMayStillBeTakenError stops the create.
        """
        started = now_ms()
        try:
            result = await _run_with_host_timeout(
                ssh_client,
                _volume_host_probe_command(with_df=with_df),
                _VOLUME_HOST_PROBE_TIMEOUT_SECONDS,
            )
            probe = _parse_volume_host_probe(result.stdout or "", with_df=with_df)
        except (asyncio.CancelledError, SshSessionMayStillBeTakenError):
            raise
        except Exception as exc:
            logger.warning(
                _m(
                    "volume_host_probe_fallback",
                    extra=get_extra_info({**log_extra, "error": str(exc)}),
                ),
            )
            return None
        logger.info(
            _m(
                "volume_host_probe",
                extra=get_extra_info({
                    **log_extra,
                    "docker_root_dir": probe.docker_root_dir,
                    "df_avail_bytes": probe.df_avail_bytes,
                    "vloopback_volumes": len(probe.vloopback_volume_names),
                    "loopback_plugin_enabled": probe.loopback_plugin_enabled,
                    "docker_root_fs_type": probe.docker_root_fs_type,
                    "docker_root_free_bytes": probe.docker_root_free_bytes,
                    "probe_ms": now_ms() - started,
                }),
            )
        )
        return probe

    async def resolve_volume_sizing(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        payload: ContainerCreateRequest,
        log_tag: str,
        log_extra: dict,
        host_probe: VolumeHostProbe | None = None,
        locked_df_avail_bytes: int | None = None,
        locked_df_error: Exception | None = None,
        flatten_copy_bytes: int | None = None,
    ) -> VolumeSizingResult:
        """Resolve effective volume/storage limits for a new pod volume (DAH-2183).

        `flatten_copy_bytes` (a many-layer image on a Sysbox full node) caps the grant so a one-layer copy
        still fits beside it, never below `payload.min_volume_gb` or the ordered `payload.volume_limit_gb`.

        `locked_df_avail_bytes` (wait_for_node_flatten) replaces any other free-disk measure;
        `locked_df_error` (that measure failed) takes the measurement-failure fallback below.

        With `host_probe` (DAH-3240) the fresh path reads DockerRootDir,
        df and the vloopback volume names from the probe instead of running three commands;
        only `docker volume inspect` still goes to the host, and only when volumes exist.

        Legacy contract (payload.disk_share is None): backend-sent
        volume_limit_gb/storage_limit_gb are exact sizes and are returned
        untouched, without any SSH calls.

        Fresh contract (payload.disk_share set): measure fresh on-host disk
        state over the existing ssh_client and compute the pod's slice;
        backend-sent limits act only as upper-bound caps. Measurement
        failures fall back to legacy passthrough (never break the rent);
        a VolumeMinSizeError (effective volume below payload.min_volume_gb)
        propagates to the caller.

        Storage-opt gating: ``payload.storage_limit_gb is None`` is the
        backend's signal that the executor's filesystem cannot enforce
        ``--storage-opt size=`` (e.g. overlay2 without xfs+pquota /
        ext4+prjquota — see ``calc_volume_storage_limit`` in the backend
        which returns ``(None, None)`` in that case). Skip the fresh
        re-derivation entirely and pass the payload's limits through
        untouched; otherwise the fresh path would compute a non-None
        ``storage_limit_gb`` from ``disk_share`` and dockerd would reject
        the run with "supported only for overlay over xfs with 'pquota'".
        """
        if not self.measures_host_for_volume_sizing(payload):
            if (
                payload.storage_limit_gb is None
                and payload.volume_limit_gb
                and not docker_disk_takes_preallocated_loop_volume(host_probe, payload.volume_limit_gb, flatten_copy_bytes)
            ):
                # DAH-7683: no loop volume on such a disk; the folder volume works as before the sized volume
                return VolumeSizingResult(
                    volume_limit_gb=None, storage_limit_gb=None, path="storage_opt_unsupported_folder_volume"
                )
            return VolumeSizingResult(
                volume_limit_gb=payload.volume_limit_gb,
                storage_limit_gb=payload.storage_limit_gb,
                path="storage_opt_unsupported" if payload.storage_limit_gb is None else "legacy",
            )

        try:
            if locked_df_error is not None:
                # never size on another measure: it may predate a copy
                raise locked_df_error
            df_avail_bytes = locked_df_avail_bytes
            if host_probe is not None and host_probe.df_avail_bytes is not None:
                docker_root_dir = host_probe.docker_root_dir
                if df_avail_bytes is None:
                    df_avail_bytes = host_probe.df_avail_bytes
                existing_volumes_bytes = await self._inspect_vloopback_volumes_bytes(
                    ssh_client, host_probe.vloopback_volume_names
                )
            else:
                # a probe's root is the same reading (docker info is not asked twice)
                docker_root_dir = (
                    host_probe.docker_root_dir if host_probe is not None else await self.get_docker_root_dir(ssh_client)
                )
                if df_avail_bytes is None:
                    df_avail_bytes = await self._get_fs_available_bytes(ssh_client, docker_root_dir)
                existing_volumes_bytes = await self._get_existing_vloopback_bytes(ssh_client)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                _m(
                    "vloopback_fresh_sizing_fallback",
                    extra=get_extra_info({**log_extra, "error": str(exc)}),
                ),
                exc_info=True,
            )
            return VolumeSizingResult(
                volume_limit_gb=payload.volume_limit_gb,
                storage_limit_gb=payload.storage_limit_gb,
                path="fresh_fallback",
            )

        if payload.external_volume_info:
            # the Volume's s3fs cache disk is allocated after the pod's volume, from the same free disk (DAH-7320)
            df_avail_bytes -= s3fs_cache_disk.CACHE_DISK_GB * _FRESH_SIZING_GB_BYTES
        # Clamp negative intermediates: a nearly-full disk must degrade to the
        # 1 GB floor (or a min-size rejection), never to a negative candidate
        # winning min().
        pool_bytes = max(
            df_avail_bytes
            + existing_volumes_bytes
            - _FRESH_SIZING_OVERHEAD_GB * _FRESH_SIZING_GB_BYTES,
            0,
        )
        # DAH-6187: the pod's share of the pool bounds its volume, the only part that takes disk; the
        # storage limit is a quota on the shared filesystem
        slice_candidates = [("pool", payload.disk_share * pool_bytes * 1.5)]
        if payload.volume_limit_gb is not None:
            slice_candidates.append(
                ("request_cap", payload.volume_limit_gb * _FRESH_SIZING_GB_BYTES * 1.5)
            )
        slice_candidates.append(
            (
                "df_guard",
                max(
                    (df_avail_bytes - _FRESH_SIZING_HEADROOM_GB * _FRESH_SIZING_GB_BYTES) * 1.5,
                    0,
                ),
            )
        )
        if flatten_copy_bytes is not None:
            # the flatten keeps this grant free on top of the copy: leave the copy room before granting, but never
            # below the ordered volume (the renter gets the disk they rent; a copy that no longer fits is refused)
            floor_gb = max(payload.min_volume_gb or 0, payload.volume_limit_gb or 0)
            min_slice_bytes = floor_gb * _FRESH_SIZING_GB_BYTES * 1.5
            slice_candidates.append(
                (
                    "flatten_copy",
                    max(df_avail_bytes - flatten_copy_bytes - FLATTEN_SIZING_SLACK_BYTES, min_slice_bytes, 0),
                )
            )
        capped_by, slice_bytes = min(slice_candidates, key=lambda item: item[1])

        # -o size= requires a positive integer; floor to at least 1 GB before
        # the min-size check so the check runs against the final value.
        volume_limit_gb = max(math.floor(slice_bytes * 2 / 3 / _FRESH_SIZING_GB_BYTES), 1)
        storage_limit_gb = max(math.floor(slice_bytes / 3 / _FRESH_SIZING_GB_BYTES), 1)
        if volume_limit_gb > _FRESH_SIZING_MAX_VOLUME_GB:
            volume_limit_gb = _FRESH_SIZING_MAX_VOLUME_GB
            capped_by = "max_file_size"

        if payload.min_volume_gb is not None and volume_limit_gb < payload.min_volume_gb:
            logger.error(
                _m(
                    "vloopback_fresh_sizing_below_min",
                    extra=get_extra_info({
                        **log_extra,
                        "requested_volume_limit_gb": payload.volume_limit_gb,
                        "min_volume_gb": payload.min_volume_gb,
                        "computed_volume_limit_gb": volume_limit_gb,
                        "df_avail_bytes": df_avail_bytes,
                        "existing_volumes_bytes": existing_volumes_bytes,
                        "disk_share": payload.disk_share,
                        "docker_root_dir": docker_root_dir,
                    }),
                )
            )
            raise VolumeMinSizeError(
                f"Fresh vloopback sizing produced {volume_limit_gb}GB volume, "
                f"below required minimum {payload.min_volume_gb}GB"
            )

        logger.info(
            _m(
                "vloopback_fresh_sizing_calc",
                extra=get_extra_info({
                    **log_extra,
                    "disk_share": payload.disk_share,
                    "df_avail_bytes": df_avail_bytes,
                    "existing_volumes_bytes": existing_volumes_bytes,
                    "overhead_gb": _FRESH_SIZING_OVERHEAD_GB,
                    "headroom_gb": _FRESH_SIZING_HEADROOM_GB,
                    "pool_bytes": pool_bytes,
                    "slice_bytes": int(slice_bytes),
                    "slice_candidates": {name: int(value) for name, value in slice_candidates},
                    "capped_by": capped_by,
                    "effective_volume_limit_gb": volume_limit_gb,
                    "effective_storage_limit_gb": storage_limit_gb,
                    "requested_volume_limit_gb": payload.volume_limit_gb,
                    "requested_storage_limit_gb": payload.storage_limit_gb,
                    "docker_root_dir": docker_root_dir,
                }),
            )
        )

        if payload.volume_limit_gb is not None and volume_limit_gb < payload.volume_limit_gb:
            shrink_key = (
                "vloopback_fresh_sizing_severe_shrink"
                if volume_limit_gb < payload.volume_limit_gb / 2
                else "vloopback_fresh_sizing_shrink"
            )
            logger.warning(
                _m(
                    shrink_key,
                    extra=get_extra_info({
                        **log_extra,
                        "requested_volume_limit_gb": payload.volume_limit_gb,
                        "effective_volume_limit_gb": volume_limit_gb,
                        "capped_by": capped_by,
                    }),
                )
            )

        return VolumeSizingResult(
            volume_limit_gb=volume_limit_gb,
            storage_limit_gb=storage_limit_gb,
            path="fresh",
            capped_by=capped_by,
            df_avail_bytes=df_avail_bytes,
            existing_volumes_bytes=existing_volumes_bytes,
        )

    # ------------------------------------------------------------------
    # DAH-2211 — custom-dockerfile pod build helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _custom_build_image_tag(pod_id: str) -> str:
        return f"lium-build-{pod_id}"

    @staticmethod
    def _custom_build_scratch_dir(pod_id: str) -> str:
        return f"/tmp/lium-build-{pod_id}"

    @staticmethod
    def _dind_container_name(pod_id: str) -> str:
        return f"lium-dind-build-{pod_id}"

    @staticmethod
    def _dind_firewall_helper_names(dind_name: str) -> tuple[str, str]:
        """Names of the two `--network=host` iptables helpers (apply, remove).

        Named so the teardown can `docker rm -f` a helper that outlived its
        bound: `timeout(1)` kills the `docker run` client, not the container,
        and a helper still inserting rules for this DinD IP after the IP is
        released would firewall whatever build gets the IP next.
        """
        return f"{dind_name}-fw-apply", f"{dind_name}-fw-remove"

    @staticmethod
    def _bounded_helper_command(command: str, bound_s: int, what: str) -> str:
        """`command` under executor-side `timeout -k 5 <bound_s>`, exit 124 made loud.

        `timeout(1)` prints nothing when it kills the command, so the wrapper
        echoes one stderr line on exit 124 (the pod log says why the step
        failed) and exits with the command's status either way. The apply
        step does not rely on that line: it fails on the exit status itself
        (`execute_and_stream_logs(check_exit_status=True)`), 124, 137 or any
        other non-zero.
        """
        return (
            f"timeout -k 5 {int(bound_s)} {command}; rc=$?; "
            f"[ $rc -eq 124 ] && echo {shlex.quote(f'{what} timed out after {int(bound_s)}s')} >&2; "
            f"exit $rc"
        )

    # Build context written inside the throwaway DinD container.
    _DIND_BUILD_CONTEXT = "/build"

    async def _write_dockerfile_into_dind(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        dind_name: str,
        dockerfile_content: str,
        timeout: int | None = None,
    ) -> None:
        """Write the Dockerfile *inside* the DinD container without argv exposure.

        Streams user content via stdin into `cat` (through `docker exec -i`) so
        arbitrary content (`EOF` markers, backticks, `$(...)`) cannot escape into
        the shell. Only the controlled container name reaches argv. `timeout`
        bounds the SSH command (asyncssh raises `asyncio.TimeoutError`).
        """
        ctx = self._DIND_BUILD_CONTEXT
        inner = f"mkdir -p {ctx} && cat > {ctx}/Dockerfile"
        command = (
            f"/usr/bin/docker exec -i {shlex.quote(dind_name)} "
            f"sh -c {shlex.quote(inner)}"
        )
        result = await ssh_client.run(
            command, input=dockerfile_content, check=False, timeout=timeout
        )
        if result.exit_status != 0:
            stderr = (result.stderr or "").strip()
            raise RuntimeError(
                f"Failed to write Dockerfile into {dind_name!r}: "
                f"exit={result.exit_status} stderr={stderr!r}"
            )

    async def _write_build_context_into_dind(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        dind_name: str,
        archive: bytes,
        timeout: int | None = None,
    ) -> None:
        """Unpack the checked build-context archive into the DinD build context, streamed on stdin."""
        ctx = self._DIND_BUILD_CONTEXT
        inner = f"mkdir -p {ctx} && tar -xzf - -C {ctx}"
        command = (
            f"/usr/bin/docker exec -i {shlex.quote(dind_name)} "
            f"sh -c {shlex.quote(inner)}"
        )
        result = await ssh_client.run(
            command, input=archive, encoding=None, check=False, timeout=timeout
        )
        if result.exit_status != 0:
            stderr = result.stderr or b""
            if isinstance(stderr, bytes):
                stderr = stderr.decode("utf-8", "replace")
            raise RuntimeError(
                f"Failed to unpack the build context into {dind_name!r}: "
                f"exit={result.exit_status} stderr={stderr.strip()!r}"
            )

    @staticmethod
    def _parse_egress_block_cidrs(raw: str) -> list[str]:
        """Validate the configured egress-block CIDRs into shell-safe strings.

        Invalid entries are dropped with a warning. 169.254.0.0/16 (cloud
        metadata) is always included so a misconfiguration can never silently
        re-expose the credential-theft vector.
        """
        cidrs: list[str] = []
        for part in (raw or "").split(","):
            part = part.strip()
            if not part:
                continue
            try:
                cidrs.append(str(ipaddress.ip_network(part, strict=False)))
            except ValueError:
                logger.warning(
                    _m(
                        "Ignoring invalid CUSTOM_DOCKERFILE_EGRESS_BLOCK_CIDRS entry",
                        extra=get_extra_info({"entry": part}),
                    )
                )
        metadata = "169.254.0.0/16"
        if metadata not in cidrs:
            cidrs.insert(0, metadata)
        return cidrs

    @staticmethod
    def _dind_nameservers_inside_blocked_cidrs(resolv_conf: str, cidrs: list[str]) -> list[str]:
        """The DinD container's IPv4 nameservers that sit inside a blocked CIDR.

        Docker copies the host's upstream resolvers into the container's
        /etc/resolv.conf. On a host whose resolver is private (a cloud VPC
        resolver at the .2 of a 10/8 or 172.16/12 network, a datacenter
        resolver in 10/8, a router in 192.168/16) that address falls inside
        the egress block, the DROP rules eat every DNS query and
        `docker build --pull` fails on `FROM` after the resolver timeout.
        Those servers get an ACCEPT on port 53 only; a public resolver needs
        no rule and is left out.

        `cidrs` is the output of `_parse_egress_block_cidrs`, already
        normalised through `ip_network`, so every entry parses.
        """
        blocked = [ipaddress.ip_network(c) for c in cidrs]
        servers: list[str] = []
        for raw_line in (resolv_conf or "").splitlines():
            parts = raw_line.split("#", 1)[0].split(";", 1)[0].split()
            if len(parts) < 2 or parts[0] != "nameserver":
                continue
            try:
                addr = ipaddress.ip_address(parts[1])
            except ValueError:
                continue
            if addr.version != 4:
                continue
            if not any(addr in net for net in blocked):
                continue
            if str(addr) not in servers:
                servers.append(str(addr))
        return servers

    @staticmethod
    def _egress_filter_script(
        dind_ip: str, cidrs: list[str], apply: bool, dns_servers: list[str] | tuple[str, ...] = ()
    ) -> str:
        """Backend-agnostic iptables script for the host DOCKER-USER chain.

        Runs inside a `--network=host --cap-add=NET_ADMIN` helper container so it
        edits the *host* netns regardless of where the validator SSH lands. The
        fleet is mixed nft/legacy, so we pick whichever backend actually owns the
        DOCKER-USER chain. Rules are scoped to the DinD container's source IP so
        DinD-internal docker networking (172.x bridges) is never affected.

        `dns_servers` are the DinD's own resolvers inside the blocked ranges
        (see `_dind_nameservers_inside_blocked_cidrs`). Each gets an ACCEPT for udp/tcp port
        53, tagged `-m comment --comment {DIND_DNS_RULE_TAG}`, inserted AFTER
        the DROP rules, so `-I` puts it above them and only DNS to that one
        address passes; port 80 to a metadata service on the same address stays
        dropped. Before the inserts, every tagged rule for this `dind_ip` is
        deleted, whatever resolver it names: a build whose teardown failed
        leaves its ACCEPTs behind, and when the DinD IP is reused by a build
        with a different resolver, a `-C` check or a delete of the current
        resolvers only would keep the old resolver allowed. A tagged rule the
        apply cannot delete aborts the apply (exit 5): the caller then never
        runs the build, so a reused DinD IP cannot build with an old resolver
        still allowed. The teardown runs the same purge, tolerating failures,
        so it never depends on knowing which resolvers the apply saw.

        `dind_ip`, `cidrs` and `dns_servers` are pre-validated via `ipaddress`,
        so they are shell-safe to interpolate.
        """
        lines = [
            "IPT=iptables-nft",
            "$IPT -L DOCKER-USER -n >/dev/null 2>&1 || IPT=iptables-legacy",
        ]
        # Purge every rule tagged for this DinD IP before adding new ones, so an old
        # resolver's ACCEPT never survives an IP reuse. On apply a failed listing or
        # delete aborts (exit 4 / 5) before any DROP is inserted; teardown tolerates both.
        on_list_failure = (
            '{ echo "DOCKER-USER listing failed" >&2; exit 4; }' if apply else 'rules=""'
        )
        on_delete_failure = (
            ' || { echo "tagged DNS rule delete failed" >&2; exit 5; }' if apply else ""
        )
        delete_rule = "$IPT -D $spec || exit 5" if apply else "$IPT -D $spec"
        purge_tagged = (
            f"rules=$($IPT -S DOCKER-USER 2>/dev/null) || {on_list_failure}; "
            f"printf '%s\\n' \"$rules\" | while read -r _a spec; do "
            f'case "$spec" in *"-s {dind_ip}/32 "*"--comment {DIND_DNS_RULE_TAG} "*) '
            f"{delete_rule};; esac; done{on_delete_failure}"
        )
        if apply:
            # No DOCKER-USER chain => egress filtering cannot be guaranteed. Fail
            # loudly so the caller aborts rather than running the build open.
            lines.append(
                '$IPT -L DOCKER-USER -n >/dev/null 2>&1 || '
                '{ echo "DOCKER-USER chain not found" >&2; exit 3; }'
            )
            lines.append(purge_tagged)
            for c in cidrs:
                lines.append(
                    f"$IPT -C DOCKER-USER -s {dind_ip} -d {c} -j DROP 2>/dev/null || "
                    f"$IPT -I DOCKER-USER -s {dind_ip} -d {c} -j DROP"
                )
            for ns in dns_servers:
                for proto in ("udp", "tcp"):
                    # Not `-C || -I`: a stale ACCEPT below the new DROP satisfies
                    # `-C` and the insert is skipped. The purge above removed
                    # every copy; insert one at the top of the chain.
                    lines.append(
                        f"$IPT -I DOCKER-USER -s {dind_ip} -d {ns} -p {proto} --dport 53 "
                        f"-m comment --comment {DIND_DNS_RULE_TAG} -j ACCEPT"
                    )
        else:
            lines.append(purge_tagged)
            for c in cidrs:
                lines.append(
                    f"$IPT -D DOCKER-USER -s {dind_ip} -d {c} -j DROP 2>/dev/null || true"
                )
        return "; ".join(lines)

    async def _fetch_build_context(
        self, payload: ContainerCreateRequest, log_tag: str, default_extra: dict
    ) -> bytes | CustomBuildOutcome:
        """The checked build-context archive of `payload`, or the failed CustomBuildOutcome."""
        from core.config import settings

        context_hosts = build_context_service.allowed_hosts(settings.CUSTOM_DOCKERFILE_BUILD_CONTEXT_HOSTS)
        if not context_hosts:
            return CustomBuildOutcome(False, "build_context", "this validator does not take build contexts yet")
        try:
            build_context = await build_context_service.fetch(
                payload.build_context_url,
                payload.build_context_sha256 or "",
                hosts=context_hosts,
                max_bytes=int(settings.CUSTOM_DOCKERFILE_BUILD_CONTEXT_MAX_BYTES),
                max_unpacked_bytes=int(settings.CUSTOM_DOCKERFILE_BUILD_CONTEXT_MAX_UNPACKED_BYTES),
            )
        except build_context_service.BuildContextError as exc:
            await self.stream_log(str(exc), "error", log_tag)
            logger.error(
                _m(
                    "Custom build context refused",
                    extra=get_extra_info({**default_extra, "error": str(exc)}),
                )
            )
            return CustomBuildOutcome(False, "build_context", str(exc))
        await self.stream_log(f"Fetched build context ({len(build_context)} bytes)", "success", log_tag)
        return build_context

    async def _custom_build_image(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        payload: ContainerCreateRequest,
        log_tag: str,
        default_extra: dict,
    ) -> CustomBuildOutcome:
        """Build a custom image from `payload.dockerfile_content` on the executor.

        Returns a CustomBuildOutcome. On success `ok` is True and the built image tag is
        `_custom_build_image_tag(pod_id)`. On failure the caller raises CustomBuildFailed so the
        CCF `UnknownError` path used by today's pull-failure carries `failure_step` and `log_tail`:
        the last lines the build printed (docker_build), the timeout in seconds (build_timeout),
        or a fixed one-line reason for build_export and the setup steps (never their stderr).
        """
        from core.config import settings

        started = time.monotonic()
        pod_id = payload.pod_id
        image_tag = self._custom_build_image_tag(pod_id)
        dind_name = self._dind_container_name(pod_id)
        ctx = self._DIND_BUILD_CONTEXT
        timeout_s = int(settings.CUSTOM_DOCKERFILE_BUILD_TIMEOUT_SECONDS)
        ready_timeout_s = int(settings.CUSTOM_DOCKERFILE_DIND_READY_TIMEOUT_SECONDS)
        # Bound for each setup command before the build (sysbox preflight, DinD
        # start including its image pull, IP and resolver reads, the firewall
        # helper, the Dockerfile write); the readiness loop keeps its own
        # `ready_timeout_s`. Before this bound a hung `docker run` here kept
        # the renter PENDING until the backend's 1 h stale-pod sweep.
        setup_timeout_s = int(settings.CUSTOM_DOCKERFILE_SETUP_STEP_TIMEOUT_SECONDS)
        dind_image = settings.CUSTOM_DOCKERFILE_DIND_IMAGE
        cidrs = self._parse_egress_block_cidrs(settings.CUSTOM_DOCKERFILE_EGRESS_BLOCK_CIDRS)

        # Defense-in-depth size cap. Route is authoritative; this is a wire-trust guard.
        max_bytes = int(settings.CUSTOM_DOCKERFILE_MAX_BYTES)
        content = payload.dockerfile_content or ""
        if len(content.encode("utf-8")) > max_bytes:
            await self.stream_log(
                f"Dockerfile exceeds {max_bytes} byte cap", "error", log_tag
            )
            logger.error(
                _m(
                    "Custom dockerfile exceeds size cap",
                    extra=get_extra_info({**default_extra, "size_bytes": len(content)}),
                )
            )
            return CustomBuildOutcome(False, "build_input_oversize", f"Dockerfile exceeds {max_bytes} byte cap")

        # The build context is fetched and checked before anything starts on the executor.
        build_context: bytes | None = None
        if payload.build_context_url:
            fetched = await self._fetch_build_context(payload, log_tag, default_extra)
            if isinstance(fetched, CustomBuildOutcome):
                return fetched
            build_context = fetched

        # 1. Preflight: sysbox-runc MUST be available. Never fall back to runc —
        #    a silent fallback would run an internet-enabled build on the host
        #    daemon with no user-namespace containment, defeating the design.
        try:
            info = await ssh_client.run(
                "/usr/bin/docker info --format '{{json .Runtimes}}'",
                check=False,
                timeout=setup_timeout_s,
            )
            if info.exit_status != 0 or "sysbox-runc" not in (info.stdout or ""):
                await self.stream_log(
                    "sysbox-runc runtime unavailable on executor", "error", log_tag
                )
                logger.error(
                    _m(
                        "Custom build aborted: sysbox-runc unavailable",
                        extra=get_extra_info(
                            {**default_extra, "runtimes": (info.stdout or "").strip()}
                        ),
                    )
                )
                return CustomBuildOutcome(False, "build_sysbox_unavailable", "sysbox-runc runtime unavailable on executor")
        except Exception as exc:
            logger.error(
                _m(
                    "Custom build sysbox preflight failed",
                    extra=get_extra_info({**default_extra, "error": str(exc)}),
                ),
                exc_info=True,
            )
            return CustomBuildOutcome(False, "build_sysbox_unavailable", "sysbox-runc preflight failed on executor")

        dind_ip: str | None = None
        dns_servers: list[str] = []
        try:
            # 2. Launch the throwaway DinD build container under sysbox-runc.
            await self.stream_log(
                f"Starting isolated build container {dind_name}", "success", log_tag
            )
            if inflight_creates.is_only_create(pod_id):
                # DAH-5437: a create resumed after a connector restart meets the build container its cut-off
                # attempt left under this pod's name; no other create of this pod runs, so it is ours to replace.
                # The full teardown, so the egress rules of the old DinD's IP go with it.
                old_ip: str | None = None
                try:
                    ip_res = await ssh_client.run(
                        "/usr/bin/docker inspect -f "
                        "'{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' "
                        f"{shlex.quote(dind_name)}",
                        check=False,
                        timeout=setup_timeout_s,
                    )
                    if ip_res.exit_status == 0:
                        old_ip = str(ipaddress.ip_address((ip_res.stdout or "").strip()))
                except (asyncio.TimeoutError, ValueError):
                    pass
                if not await self._teardown_dind_build(
                    ssh_client=ssh_client,
                    dind_name=dind_name,
                    dind_image=dind_image,
                    dind_ip=old_ip,
                    cidrs=cidrs,
                    default_extra=default_extra,
                ):
                    # the old DinD still holds the name, so `docker run --name` would fail; the finally's
                    # teardown tries it once more with its IP, so its rules go only once it is stopped
                    dind_ip = old_ip
                    return CustomBuildOutcome(
                        False, "build_dind_start", "the previous build container could not be stopped"
                    )
            # `timeout(1)` on the executor kills the `docker run` (and so the
            # image pull) when it outlives the bound: asyncssh's own `timeout=`
            # only stops waiting, the remote command would run on. The
            # `docker rm -fv` in the finally removes a container that came up
            # in between.
            run_dind = (
                f"timeout -k 5 {setup_timeout_s} "
                f"/usr/bin/docker run -d --runtime=sysbox-runc "
                f"--name {shlex.quote(dind_name)} "
                f"--cpus={shlex.quote(self._dind_build_cpus(payload.cpu_count))} "
                f"--memory={shlex.quote(str(settings.CUSTOM_DOCKERFILE_DIND_MEMORY))} "
                f"{shlex.quote(dind_image)}"
            )
            try:
                start_res = await ssh_client.run(
                    run_dind, check=False, timeout=setup_timeout_s + 15
                )
            except asyncio.TimeoutError:
                await self.stream_log(
                    f"Build container did not start within {setup_timeout_s}s", "error", log_tag
                )
                logger.error(
                    _m(
                        "Custom build DinD start timed out",
                        extra=get_extra_info(
                            {**default_extra, "setup_timeout_s": setup_timeout_s}
                        ),
                    )
                )
                return CustomBuildOutcome(False, "build_dind_start", "isolated build container failed to start")
            if start_res.exit_status == 124:
                # coreutils `timeout` exit code: the start (usually its image pull) outlived the bound.
                await self.stream_log(
                    f"Build container did not start within {setup_timeout_s}s", "error", log_tag
                )
            if start_res.exit_status != 0:
                logger.error(
                    _m(
                        "Custom build DinD start failed",
                        extra=get_extra_info(
                            {**default_extra, "stderr": (start_res.stderr or "").strip()}
                        ),
                    )
                )
                return CustomBuildOutcome(False, "build_dind_start", "isolated build container failed to start")

            # 3. Wait for the inner dockerd: up to `ready_timeout_s` probes a second apart,
            #    each bounded by `timeout(1)` on the executor so a hung `docker info` is one
            #    "not ready" probe, and each closing its session channel before the next.
            ready = False
            probe_timeout_s = min(ready_timeout_s, DIND_READY_PROBE_MAX_SECONDS)
            probe_cmd = (
                f"timeout -k 2 {probe_timeout_s} "
                f"/usr/bin/docker exec {shlex.quote(dind_name)} docker info"
            )
            for _ in range(ready_timeout_s):
                try:
                    async with ssh_client.create_process(probe_cmd) as probe_process:
                        probe = await probe_process.wait(
                            check=False, timeout=probe_timeout_s + 5
                        )
                except asyncio.TimeoutError:
                    # The backstop fired; the `async with` exit closed the
                    # channel. Not ready yet, and the probe used its bound.
                    continue
                # `timeout(1)` exits 124 when it killed the probe: not ready.
                if probe.exit_status == 0:
                    ready = True
                    break
                await asyncio.sleep(1)
            if not ready:
                logger.error(
                    _m(
                        "Custom build DinD dockerd not ready",
                        extra=get_extra_info(
                            {**default_extra, "ready_timeout_s": ready_timeout_s}
                        ),
                    )
                )
                return CustomBuildOutcome(False, "build_dind_unready", f"isolated build container not ready after {ready_timeout_s} s")

            # 4. Resolve the DinD container IP and firewall its egress host-side
            #    (block cloud metadata + RFC1918; full public internet stays open).
            try:
                ip_res = await ssh_client.run(
                    "/usr/bin/docker inspect -f "
                    "'{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' "
                    f"{shlex.quote(dind_name)}",
                    check=False,
                    timeout=setup_timeout_s,
                )
            except asyncio.TimeoutError:
                logger.error(
                    _m(
                        "Custom build DinD inspect timed out",
                        extra=get_extra_info({**default_extra, "setup_timeout_s": setup_timeout_s}),
                    )
                )
                return CustomBuildOutcome(False, "build_egress_setup", "could not resolve the build container address")
            raw_ip = (ip_res.stdout or "").strip()
            try:
                dind_ip = str(ipaddress.ip_address(raw_ip))
            except ValueError:
                logger.error(
                    _m(
                        "Custom build could not resolve DinD container IP",
                        extra=get_extra_info({**default_extra, "raw_ip": raw_ip}),
                    )
                )
                return CustomBuildOutcome(False, "build_egress_setup", "could not resolve the build container address")

            # The DinD's resolvers that the block would otherwise eat. Read
            # from the container itself: that file is what its dockerd (and
            # so every build step) will query. Unreadable -> no DNS exception,
            # the build runs under today's rules.
            try:
                resolv_res = await ssh_client.run(
                    f"/usr/bin/docker exec {shlex.quote(dind_name)} cat /etc/resolv.conf",
                    check=False,
                    timeout=setup_timeout_s,
                )
            except asyncio.TimeoutError:
                logger.error(
                    _m(
                        "Custom build DinD resolv.conf read timed out",
                        extra=get_extra_info({**default_extra, "setup_timeout_s": setup_timeout_s}),
                    )
                )
                return CustomBuildOutcome(False, "build_egress_setup", "could not read the build container's DNS resolvers")
            if resolv_res.exit_status == 0:
                dns_servers = self._dind_nameservers_inside_blocked_cidrs(resolv_res.stdout or "", cidrs)
            else:
                logger.warning(
                    _m(
                        "Custom build could not read the DinD resolv.conf",
                        extra=get_extra_info(
                            {**default_extra, "stderr": (resolv_res.stderr or "").strip()}
                        ),
                    )
                )
            if dns_servers:
                await self.stream_log(
                    f"Build DNS goes to {', '.join(dns_servers)} (allowed through the egress filter)",
                    "success",
                    log_tag,
                )

            apply_script = self._egress_filter_script(
                dind_ip, cidrs, apply=True, dns_servers=dns_servers
            )
            # The helper runs under the executor's `timeout(1)`, as the DinD
            # start does: the streamer's own `timeout=` only stops reading,
            # the remote `docker run` would go on inserting rules. It is named
            # so the teardown can force-remove it before the DinD IP is
            # released. Any non-zero exit fails the step: the streamer checks
            # the helper's exit status itself (`check_exit_status`), so a
            # helper killed without a word (137 from `timeout -k`, an OOM
            # kill, a `docker run` that never got to iptables) never starts
            # the build; `_bounded_helper_command` adds the stderr line on 124
            # so the pod log says why. The streamer's timeout stays as the
            # backstop, past the executor-side bound.
            apply_helper, _ = self._dind_firewall_helper_names(dind_name)
            egress_cmd = self._bounded_helper_command(
                f"/usr/bin/docker run --rm --network=host --cap-add=NET_ADMIN "
                f"--name {shlex.quote(apply_helper)} "
                f"--entrypoint /bin/sh {shlex.quote(dind_image)} "
                f"-c {shlex.quote(apply_script)}",
                setup_timeout_s,
                "Build egress firewall helper",
            )
            ok, err = await self.execute_and_stream_logs(
                ssh_client=ssh_client,
                command=egress_cmd,
                log_tag=log_tag,
                log_text="Applying build egress firewall",
                log_extra={**default_extra, "dind_ip": dind_ip, "dns_servers": dns_servers},
                timeout=setup_timeout_s + 15,
                raise_exception=False,
                check_exit_status=True,
            )
            if not ok:
                # Cannot guarantee egress filtering -> never run the build open.
                logger.error(
                    _m(
                        "Custom build egress firewall failed",
                        extra=get_extra_info({**default_extra, "error": err}),
                    )
                )
                return CustomBuildOutcome(False, "build_egress_setup", "build egress firewall could not be applied")

            # 5. Write the Dockerfile into the DinD container (stdin, not argv).
            await self.stream_log(
                f"Preparing build context in {dind_name}", "success", log_tag
            )
            try:
                if build_context is not None:
                    # unpacked first, so the request's Dockerfile replaces any the archive holds
                    await self._write_build_context_into_dind(
                        ssh_client, dind_name, build_context, timeout=setup_timeout_s
                    )
                await self._write_dockerfile_into_dind(
                    ssh_client, dind_name, content, timeout=setup_timeout_s
                )
            except Exception as exc:
                logger.error(
                    _m(
                        "Custom build Dockerfile write failed",
                        extra=get_extra_info({**default_extra, "error": str(exc)}),
                    ),
                    exc_info=True,
                )
                return CustomBuildOutcome(False, "build_setup", "could not write the build context or the Dockerfile into the build container")

            # 6. Build INSIDE the DinD container WITH network enabled (no
            #    --network=none). BuildKit streams progress to stderr and
            #    `execute_and_stream_logs` treats any stderr as failure, so we
            #    redirect build output to stdout (streamed as success logs, and
            #    kept in a log file under /tmp inside the DinD container) and
            #    emit to stderr ONLY on non-zero exit — the streamer's signal.
            #    The stderr then carries the last non-blank lines of the build
            #    output, which is the only place the reason for the failure
            #    exists once the DinD container is torn down: the streamer
            #    returns stderr, not stdout. The log and rc files live outside
            #    the build context (/build) so a `COPY .` in the renter's
            #    Dockerfile never picks them up.
            inner_build = custom_build_inner_command(image_tag, ctx)
            build_cmd = (
                f"/usr/bin/docker exec {shlex.quote(dind_name)} "
                f"sh -c {shlex.quote(inner_build)}"
            )
            try:
                ok, err = await self._unless_cancelled_by_delete(
                    ssh_client,
                    payload,
                    default_extra,
                    self.execute_and_stream_logs(
                        ssh_client=ssh_client,
                        command=build_cmd,
                        log_tag=log_tag,
                        log_text=f"Building custom image {image_tag}",
                        log_extra={**default_extra, "build_image_tag": image_tag},
                        timeout=timeout_s,
                        raise_exception=False,
                        # an exec killed with its DinD (exit 137, empty stderr) is a failed build
                        check_exit_status=True,
                    ),
                )
            except _CreateCancelledByDelete:
                raise
            except Exception as exc:
                logger.error(
                    _m(
                        "Custom build invocation failed",
                        extra=get_extra_info({**default_extra, "error": str(exc)}),
                    ),
                    exc_info=True,
                )
                if isinstance(exc, asyncssh.ConnectionLost):
                    return CustomBuildOutcome(False, "build_ssh_lost", CUSTOM_BUILD_SSH_LOST_REASON)
                return CustomBuildOutcome(False, "docker_build", "build command could not be run on the executor")
            if not ok:
                # A build that printed "process timed out" and failed carries BUILD_FAILED_RC= too;
                # only the streamer's bare sentinel is a timeout.
                if stream_timed_out(err):
                    # The build was cut off, so it shipped no tail: read the log file still in the DinD
                    # container, so the renter sees the step that was running when the time ran out.
                    reason = f"docker build exceeded {timeout_s} s"
                    try:
                        res = await ssh_client.run(
                            f"/usr/bin/docker exec {shlex.quote(dind_name)} "
                            f"tail -n {CUSTOM_BUILD_LOG_SHIPPED_LINES} {CUSTOM_BUILD_LOG_FILE}",
                            check=False,
                            timeout=setup_timeout_s,
                        )
                        tail = custom_build_log_tail(res.stdout if res.exit_status == 0 else None)
                    except Exception:
                        tail = None
                    return CustomBuildOutcome(False, "build_timeout", f"{tail}\n{reason}" if tail else reason)
                if CUSTOM_BUILD_FAILED_MARKER not in (err or ""):
                    logger.error(
                        _m(
                            "Custom build interrupted",
                            extra=get_extra_info({**default_extra, "build_image_tag": image_tag, "error": err}),
                        )
                    )
                    return CustomBuildOutcome(False, "docker_build", CUSTOM_BUILD_INTERRUPTED_REASON)
                # cut at the marker: after it comes the streamer's "Process exited with status" line
                return CustomBuildOutcome(
                    False,
                    "docker_build",
                    custom_build_log_tail(err.rsplit(CUSTOM_BUILD_FAILED_MARKER, 1)[0]),
                )

            # 7. Export the image from DinD and load it onto the host daemon so
            #    the rental `docker run` (host-side) can use it. The export takes
            #    longer than the build for big images (a 940 s build did not export
            #    in 1200 s), so its timeout follows the image's size.
            size_bytes = None
            try:
                size_res = await ssh_client.run(
                    f"/usr/bin/docker exec {shlex.quote(dind_name)} "
                    f"docker image inspect -f '{{{{.Size}}}}' {shlex.quote(image_tag)}",
                    check=False,
                    timeout=setup_timeout_s,
                )
                if size_res.exit_status == 0:
                    size_bytes = int((size_res.stdout or "").strip())
            except Exception:
                size_bytes = None  # unknown size: the export keeps the build timeout
            export_timeout_s = custom_build_export_timeout(
                size_bytes,
                timeout_s,
                time.monotonic() - started,
                int(settings.CUSTOM_DOCKERFILE_EXPORT_MIN_BYTES_PER_SECOND),
                int(settings.CUSTOM_DOCKERFILE_TOTAL_BUDGET_SECONDS),
            )
            await self.stream_log(
                f"Loading built image {image_tag} onto host", "success", log_tag
            )
            export_cmd = (
                f"/usr/bin/docker exec {shlex.quote(dind_name)} "
                f"docker save {shlex.quote(image_tag)} | /usr/bin/docker load"
            )
            export_reporter = asyncio.ensure_future(
                self._report_export_progress(image_tag, size_bytes, log_tag)
            )
            try:
                ok, err = await self._unless_cancelled_by_delete(
                    ssh_client,
                    payload,
                    default_extra,
                    self.execute_and_stream_logs(
                        ssh_client=ssh_client,
                        command=export_cmd,
                        log_tag=log_tag,
                        log_text=f"Exporting custom image {image_tag}",
                        log_extra={**default_extra, "build_image_tag": image_tag, "image_size_bytes": size_bytes},
                        timeout=export_timeout_s,
                        raise_exception=False,
                    ),
                )
            finally:
                export_reporter.cancel()
            if not ok:
                if stream_timed_out(err):
                    return CustomBuildOutcome(False, "build_timeout", f"image export exceeded {export_timeout_s} s")
                # The stderr here is the HOST daemon's `docker load` (paths, disk state), not the
                # renter's build: it goes to ops, the renter gets a fixed reason.
                logger.error(
                    _m(
                        "Custom build export failed",
                        extra=get_extra_info(
                            {**default_extra, "build_image_tag": image_tag, "error": err}
                        ),
                    )
                )
                return CustomBuildOutcome(False, "build_export", CUSTOM_BUILD_EXPORT_FAILED_REASON)

            return CustomBuildOutcome(True, None, None)
        finally:
            # Always tear down the throwaway container + its egress rules. The
            # host-loaded image is removed later by _cleanup_custom_build_artifacts.
            # `dind_ip` goes in whenever it is known: an apply that timed out may
            # have inserted some rules before the deadline, and the remove script
            # is idempotent.
            await self._teardown_dind_build(
                ssh_client=ssh_client,
                dind_name=dind_name,
                dind_image=dind_image,
                dind_ip=dind_ip,
                cidrs=cidrs,
                default_extra=default_extra,
            )

    async def _stop_dind_until_confirmed(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        dind_name: str,
        dind_ip: str | None,
        setup_timeout_s: int,
        default_extra: dict,
    ) -> bool:
        """Pause the build DinD (kill it if the pause did not freeze it), retried up to _DIND_STOP_ATTEMPTS.

        True once it is confirmed paused, stopped or gone; a daemon error is none of those."""
        dind_q = shlex.quote(dind_name)
        inspect_state_cmd = f"/usr/bin/docker inspect -f '{{{{.State.Running}}}}{{{{.State.Paused}}}}' {dind_q} 2>&1"
        stop_cmd = (
            f"/usr/bin/docker pause {dind_q} >/dev/null 2>&1; s=$({inspect_state_cmd}); "
            f"[ \"$s\" = truefalse ] && {{ /usr/bin/docker kill {dind_q} >/dev/null 2>&1; s=$({inspect_state_cmd}); }}; "
            f'case "$s" in truetrue|false*|*"No such"*) exit 0;; esac; '
            # Gone, whatever the docker version's error text says; a daemon error fails `ps` and stays unconfirmed.
            f'ids=$(/usr/bin/docker ps -aq --filter {shlex.quote(f"name=^/{dind_name}$")}) && [ -z "$ids" ] && exit 0; exit 1'
        )
        for attempt in range(1, _DIND_STOP_ATTEMPTS + 1):
            try:
                res = await ssh_client.run(stop_cmd, check=False, timeout=setup_timeout_s)
                if res.exit_status == 0:
                    return True
                error = f"exit {res.exit_status}"
            except Exception as exc:  # noqa: BLE001 — best-effort
                error = str(exc)
            logger.warning(
                _m(
                    "Custom build DinD pause before teardown failed",
                    extra=get_extra_info(
                        {**default_extra, "error": error, "dind_name": dind_name, "attempt": attempt}
                    ),
                )
            )
        # Its build may still run: keep its network rules (and the DinD holding its IP).
        logger.error(
            _m(
                "Custom build DinD not confirmed stopped; network rules kept",
                extra=get_extra_info({**default_extra, "dind_name": dind_name, "dind_ip": dind_ip}),
            )
        )
        return False

    async def _teardown_dind_build(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        dind_name: str,
        dind_image: str,
        dind_ip: str | None,
        cidrs: list[str],
        default_extra: dict,
    ) -> bool:
        """Best-effort teardown of the throwaway DinD container + its egress rules. False when the DinD
        was not confirmed stopped, so it (and its rules) were kept.

        The DNS ACCEPTs go by their tag and the DinD IP (`_egress_filter_script`),
        so the teardown never needs to know which resolvers the apply saw.

        Order: `docker pause` of the DinD, the remove helper (bounded on the
        executor, exit 124 logged as a failure), then `docker rm -f` of both
        firewall helpers by name, then the DinD itself. The pause goes first:
        a build still running in the DinD (one a connector restart cut off)
        would otherwise run unfiltered once its rules are gone; a paused
        container keeps its IP. A DinD that is still running unpaused after it
        is killed instead. Nothing else runs until the DinD is confirmed paused,
        stopped or gone; if that cannot be confirmed (the command times out, the
        daemon does not answer) the pause is retried, and after the last attempt
        the rules, helpers and DinD are all kept. The helpers go before the DinD because removing the DinD
        releases its IP: an apply or remove helper that outlived its bound is
        still editing rules for that IP, and the next build to get the IP
        would inherit them.

        Always called from `_custom_build_image`'s finally. Failures are logged,
        never raised — the rental flow must not break on cleanup.
        """
        setup_timeout_s = int(settings.CUSTOM_DOCKERFILE_SETUP_STEP_TIMEOUT_SECONDS)
        apply_helper, remove_helper = self._dind_firewall_helper_names(dind_name)
        if not await self._stop_dind_until_confirmed(ssh_client, dind_name, dind_ip, setup_timeout_s, default_extra):
            return False
        if dind_ip:
            try:
                remove_script = self._egress_filter_script(dind_ip, cidrs, apply=False)
                remove_res = await ssh_client.run(
                    self._bounded_helper_command(
                        f"/usr/bin/docker run --rm --network=host --cap-add=NET_ADMIN "
                        f"--name {shlex.quote(remove_helper)} "
                        f"--entrypoint /bin/sh {shlex.quote(dind_image)} "
                        f"-c {shlex.quote(remove_script)}",
                        setup_timeout_s,
                        "Build egress firewall remove helper",
                    ),
                    check=False,
                    timeout=setup_timeout_s + 15,
                )
                if remove_res.exit_status != 0:
                    # 124: `timeout(1)` killed the helper client; the rules may
                    # still be in the chain and the container is removed below.
                    logger.warning(
                        _m(
                            "Custom build egress rule teardown failed (non-fatal)",
                            extra=get_extra_info(
                                {
                                    **default_extra,
                                    "exit_status": remove_res.exit_status,
                                    "timed_out": remove_res.exit_status == 124,
                                    "stderr": (remove_res.stderr or "").strip(),
                                    "dind_ip": dind_ip,
                                }
                            ),
                        )
                    )
            except Exception as exc:  # noqa: BLE001 — best-effort
                logger.warning(
                    _m(
                        "Custom build egress rule teardown failed (non-fatal)",
                        extra=get_extra_info(
                            {**default_extra, "error": str(exc), "dind_ip": dind_ip}
                        ),
                    )
                )
        try:
            # Both helpers by name, before the DinD IP is released. A helper
            # that finished is already gone (`--rm`); `rm -f` kills one that
            # outlived its `timeout(1)`.
            await ssh_client.run(
                f"/usr/bin/docker rm -f {shlex.quote(apply_helper)} "
                f"{shlex.quote(remove_helper)} 2>/dev/null || true",
                check=False,
                timeout=setup_timeout_s,
            )
        except Exception as exc:  # noqa: BLE001 — best-effort
            logger.warning(
                _m(
                    "Custom build firewall helper teardown failed (non-fatal)",
                    extra=get_extra_info(
                        {**default_extra, "error": str(exc), "dind_name": dind_name}
                    ),
                )
            )
        try:
            await ssh_client.run(
                f"/usr/bin/docker rm -fv {shlex.quote(dind_name)} 2>/dev/null || true",
                check=False,
                timeout=setup_timeout_s,
            )
        except Exception as exc:  # noqa: BLE001 — best-effort
            logger.warning(
                _m(
                    "Custom build DinD container teardown failed (non-fatal)",
                    extra=get_extra_info(
                        {**default_extra, "error": str(exc), "dind_name": dind_name}
                    ),
                )
            )
        return True

    async def _cleanup_custom_build_artifacts(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        pod_id: str,
        default_extra: dict,
        unless_create_runs: bool = False,
    ) -> None:
        """Always-on inline cleanup (Phase 3.4(i)).

        Removes the per-pod built image and scratch directory. Best-effort —
        any failure is logged but never raised. Safe to call for non-custom
        pods (no-op when the artifacts do not exist).

        `unless_create_runs` (a delete's call): both are named by the pod alone, so each removal is skipped once a
        create of the pod runs on any registration; that create removes its own on failure (DAH-6531). A create a
        delete cancelled does not skip it: it may exit without reaching its own removal, and nothing else removes them.
        """
        image_tag = self._custom_build_image_tag(pod_id)
        scratch_dir = self._custom_build_scratch_dir(pod_id)
        try:
            if unless_create_runs and inflight_creates.runs_uncancelled(pod_id):
                return
            await ssh_client.run(
                f"/usr/bin/docker image rm {shlex.quote(image_tag)} 2>/dev/null || true",
                check=False,
            )
            if unless_create_runs and inflight_creates.runs_uncancelled(pod_id):
                return
            await ssh_client.run(
                f"/usr/bin/rm -rf {shlex.quote(scratch_dir)}",
                check=False,
            )
        except Exception as exc:  # noqa: BLE001 — best-effort
            logger.warning(
                _m(
                    "Custom build artifact cleanup failed (non-fatal)",
                    extra=get_extra_info({**default_extra, "error": str(exc), "image_tag": image_tag}),
                )
            )

    async def _abort_if_cancelled_by_delete(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        payload: ContainerCreateRequest,
        default_extra: dict,
        settle_early_probes: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        """Tear this create down when its own delete has already reported the pod gone (DAH-2728)."""
        if not inflight_creates.is_cancelled(payload.pod_id):
            return
        if settle_early_probes is not None:
            # the cleanup's commands need the session a started early probe may hold (MaxSessions=1)
            await settle_early_probes()

        container_name = self.get_container_name(payload)
        logger.warning(
            _m(
                "Create cancelled by an in-flight delete",
                extra=get_extra_info({**default_extra, "container_name": container_name}),
            )
        )
        if payload.workload_kind == WorkloadKind.FILLER:
            # Remove the container BEFORE lifting the cap. The enclosing handler removes it again
            # (both are idempotent), but restoring full power while a filler is still running is
            # the DAH-2356 hard-ban failure — an uncapped PEARL miner.
            await self.cleanup_failed_container_creation(
                ssh_client=ssh_client,
                default_extra=default_extra,
                container_name=container_name,
            )
            # DAH-2356: the cap is applied before `docker run`, and the delete that cancelled us
            # restored nothing — at that point this pod had no record yet.
            await restore_filler_pod_gpu_power_limits(
                ssh_client, self.redis_service, payload.pod_id, log_extra=default_extra
            )
        raise _CreateCancelledByDelete(
            f"delete for pod {payload.pod_id} arrived while {container_name} was being created"
        )

    async def _unless_cancelled_by_delete(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        payload: ContainerCreateRequest,
        default_extra: dict,
        step: Awaitable[Any],
        on_cancel: Callable[[], Awaitable[Any]] | None = None,
        settle_early_probes: Callable[[], Awaitable[None]] | None = None,
    ) -> Any:
        """Run a long create step (image pull, custom build, its export), but stop it as soon as this
        pod's delete cancels the create.

        DAH-5283: the delete only flags the create, and the create looks at the flag after the step. A
        slow pull therefore kept streaming up to its 1 h deadline after the renter had deleted the pod,
        and a custom build went on to build and load its image onto the host, competing with the next
        create on the node (a deleted pod's export filled the disk under the renter's retry). `on_cancel`
        ends the remote side: closing the Docker client ends a pull's SSH stream; a custom build's
        DinD container is removed by `_custom_build_image`'s teardown.
        """
        step_task = asyncio.ensure_future(step)
        cancelled = asyncio.ensure_future(inflight_creates.wait_cancelled(payload.pod_id))
        try:
            await asyncio.wait({step_task, cancelled}, return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            step_task.cancel()
            raise
        finally:
            cancelled.cancel()
        if not step_task.done():
            step_task.cancel()
            if on_cancel is not None:
                with contextlib.suppress(Exception):
                    await on_cancel()
            await asyncio.wait({step_task})
            await self._abort_if_cancelled_by_delete(ssh_client, payload, default_extra, settle_early_probes)
        return await step_task

    def _explain_container_killed_during_bootstrap(
        self,
        gone: ContainerGoneBeforeExec,
        *,
        container_name: str,
        bootstrap_step: str,
        default_extra: dict,
    ) -> ContainerKilledDuringBootstrap:
        """Name the kill a ContainerGoneBeforeExec found, and record it as one typed event so the
        kills on a node can be counted (the backend counts `failure_step == killed_during_bootstrap`)."""
        killed = ContainerKilledDuringBootstrap(
            container_name=container_name,
            bootstrap_step=bootstrap_step,
            state=gone.state,
            detail=gone.kill_detail,
        )
        logger.warning(
            _m(
                "Container killed during bootstrap",
                extra=get_extra_info({
                    **default_extra,
                    "event": KILLED_DURING_BOOTSTRAP_EVENT,
                    "container_name": container_name,
                    "bootstrap_step": bootstrap_step,
                    "cause": killed.cause,
                    "oom_killed": killed.oom_killed,
                    "exit_code": killed.exit_code,
                    "signal": killed.signal,
                    "status": killed.status,
                }),
            )
        )
        return killed

    @staticmethod
    async def _connect_ssh_and_docker(
        connections: AsyncExitStack,
        ssh_connect: AbstractAsyncContextManager[asyncssh.SSHClientConnection],
        docker_connect: AbstractAsyncContextManager[RentalDockerSdkClient],
        on_ssh_connected: Callable[[asyncssh.SSHClientConnection], None] | None = None,
        log_extra: dict | None = None,
    ) -> tuple[asyncssh.SSHClientConnection, RentalDockerSdkClient]:
        """DAH-3004: enter both connection contexts at once on the caller's exit stack.

        ``gather`` waits for both outcomes, so whichever succeeded is already registered on
        ``connections`` when the SSH failure, or the Docker failure if SSH succeeded, is re-raised —
        the stack closes it on the way out and nothing is leaked, which a bare ``gather`` (one
        coroutine still connecting while the exception propagates) would not guarantee.
        ``on_ssh_connected`` runs as soon as the SSH session is up, while Docker still connects.
        DAH-4677: with ``log_extra``, one line gives each leg's own connect time, since the step
        waits for the slower one and only that one is worth making faster (DAH-4210).
        """
        started_ms = now_ms()
        leg_ms: dict[str, int] = {}

        async def enter_ssh() -> asyncssh.SSHClientConnection:
            try:
                ssh_client = await connections.enter_async_context(ssh_connect)
            finally:
                leg_ms["ssh_connect_ms"] = now_ms() - started_ms
            if on_ssh_connected is not None:
                on_ssh_connected(ssh_client)
            return ssh_client

        async def enter_docker() -> RentalDockerSdkClient:
            try:
                return await connections.enter_async_context(docker_connect)
            finally:
                leg_ms["docker_connect_ms"] = now_ms() - started_ms

        ssh_outcome, docker_outcome = await asyncio.gather(enter_ssh(), enter_docker(), return_exceptions=True)
        if log_extra is not None:
            logger.info(
                _m(
                    "Create SSH legs timed",
                    extra=get_extra_info({
                        **log_extra,
                        **leg_ms,
                        "ssh_connected": not isinstance(ssh_outcome, BaseException),
                        "docker_connected": not isinstance(docker_outcome, BaseException),
                    }),
                )
            )
        if isinstance(ssh_outcome, BaseException):
            if isinstance(docker_outcome, BaseException):
                # both sides failed: the SSH error is raised, the Docker one rides along as its cause
                raise ssh_outcome from docker_outcome
            raise ssh_outcome
        if isinstance(docker_outcome, BaseException):
            raise docker_outcome
        return ssh_outcome, docker_outcome

    async def _restore_gpu_power_for_uncapped_pod(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        payload: ContainerCreateRequest,
        host_probe: PrerunHostProbe | None,
        default_extra: dict,
        concurrency: int = POWER_LIMIT_SET_CONCURRENCY,
        record_rental_start: bool = False,
        executor_info: ExecutorSSHInfo | None = None,
    ) -> None:
        # GPUs of a pod that brings no power cap of its own (a customer, an uncapped filler)
        # DAH-2356 safety net: restore any leftover pre-cap records BEFORE a container
        # without its own cap starts, so a customer (or an uncapped filler) never
        # inherits a reduced limit. Best-effort, never blocks the rental.
        if payload.gpu_uuids:
            await restore_tracked_gpu_power_limits(
                ssh_client,
                self.redis_service,
                payload.gpu_uuids,
                log_extra=default_extra,
                host_probe=host_probe,
                concurrency=concurrency,
            )
        else:
            # empty gpu_uuids = whole-node container (--gpus all) → check every host GPU
            await restore_all_host_gpu_power_limits(
                ssh_client,
                self.redis_service,
                log_extra=default_extra,
                host_probe=host_probe,
                concurrency=concurrency,
            )
        # State-free last-resort net: if a pre-cap record was lost, the record-based
        # restore above did nothing — lift anything still below the check's floor back
        # to the GPU's own default, so the customer never starts on a capped GPU.
        # Always a live query: the probe's power state can be minutes old.
        await raise_low_power_limits_to_default(
            ssh_client,
            payload.executor_id,
            payload.gpu_uuids or None,
            log_extra=default_extra,
            concurrency=concurrency,
            # the create's last power read is the limit the rental starts on (DAH-5302)
            redis=self.redis_service if record_rental_start else None,
            pod_id=payload.pod_id if record_rental_start else None,
            pod_on_host=await DockerService._pod_existed_before_create(
                ssh_client, self.redis_service, executor_info, payload.pod_id, host_probe
            )
            if record_rental_start
            else False,
        )

    @staticmethod
    async def _pod_existed_before_create(
        ssh_client: asyncssh.SSHClientConnection,
        redis_service: RedisService,
        executor_info: ExecutorSSHInfo | None,
        pod_id: str,
        host_probe: PrerunHostProbe | None,
    ) -> bool:
        """A reboot or edit of a running rental, so a rental from before the records keeps 90 %. The
        backend's rented-machine cache answers first: the host can hide its containers, not that (F-12)."""
        if executor_info is not None:
            try:
                # marker first: it is never unset and the list swaps atomically, so a list read after a
                # set marker is a synced one; read the other way round a first sync could land between
                synced = await redis_service.rented_machines_synced()
                rented = await redis_service.get_rented_machine(executor_info)
            except Exception as exc:
                # a guess either way records the wrong start for good; the create fails and is retried
                raise GpuPowerRestoreStateError("rented-machine cache could not be read") from exc
            if any(c.get("pod_id") == pod_id for c in (rented or {}).get("containers", [])):
                return True
            if not synced:
                # no backend list yet (fresh Redis): absence proves nothing; the create is retried
                raise GpuPowerRestoreStateError("rented-machine cache not synced from the backend yet")
        return await DockerService._pod_container_on_host(ssh_client, pod_id, host_probe)

    @staticmethod
    async def _pod_container_on_host(
        ssh_client: asyncssh.SSHClientConnection, pod_id: str, host_probe: PrerunHostProbe | None
    ) -> bool:
        """A reboot or edit re-creates a pod whose container is still listed (`ps -a`). Without a probe,
        one `docker inspect` asks, so a rebooted legacy rental is not taken for a new one (F-12)."""
        name = f"{POD_CONTAINER_PREFIX}{pod_id}"
        names = (name, name + EDIT_PARKED_SUFFIX)  # an edit parks the old container before the probe
        kept = f"{KEPT_UNMOUNTED_PREFIX}{pod_id}_"  # an edit may keep the old container under a stamped name
        if host_probe is not None:
            return any(n in names or n.startswith(kept) for n in (host_probe.container_names or ()))
        try:
            # docker's name filter is a substring match, so grep keeps only names that start with the prefix
            result = await ssh_client.run(
                " || ".join(f"/usr/bin/docker container inspect {shlex.quote(n)} >/dev/null 2>&1" for n in names)
                + f" || /usr/bin/docker ps -a --filter name={shlex.quote(kept)} --format '{{{{.Names}}}}'"
                f" | grep -q {shlex.quote('^' + kept)}"
            )
        except Exception:
            return False
        return result.exit_status == 0

    async def _run_create_steps_after_reply(
        self,
        connections: AsyncExitStack,
        *,
        ssh_client: asyncssh.SSHClientConnection,
        executor_info: ExecutorSSHInfo,
        log_extra: dict,
    ) -> None:
        # the create's steps a renter's first login does not need; closes the create's sessions
        try:
            async with connections:
                started_ms = now_ms()
                # logs its own failure as "Inspector collector start failed"
                await self._run_inspector_collector_lifecycle(
                    ssh_client=ssh_client,
                    executor_info=executor_info,
                    action="start",
                    default_extra=log_extra,
                )
                logger.info(
                    _m(
                        "Create step after reply finished",
                        extra=get_extra_info({
                            **log_extra,
                            "step": ProfilerStepName.INSPECTOR_START.value,
                            "duration_ms": now_ms() - started_ms,
                        }),
                    )
                )
        except Exception as exc:
            logger.error(
                _m(
                    "Create steps after reply failed",
                    extra=get_extra_info({**log_extra, "error": str(exc)}),
                ),
                exc_info=True,
            )

    async def create_container(
        self,
        payload: ContainerCreateRequest,
        executor_info: ExecutorSSHInfo,
        keypair: bittensor.Keypair,
        private_key: str,
        *,
        beside_fillers: bool = False,
        synthetic_probe: bool = False,
    ):
        # synthetic_probe: the validator's own rental probe (see RedisService.add_pending_pod)
        # beside_fillers: the rental probe on a node running a Lium filler. The filler keeps running
        # (the validator cannot end its run in the backend, so removing it reads as the provider
        # killing it), so this create removes no filler_*, lifts no GPU power cap (DAH-2356: an
        # uncapped PEARL filler) and reclaims no filler cache.
        # Every step that removes fillers on a customer create (the sweep before `docker run`, any
        # check after it) is gated on this, never on workload_kind alone.
        removes_every_filler = payload.workload_kind == WorkloadKind.CUSTOMER_RENTAL and not beside_fillers
        warnings = []
        vulkan_icd: asyncio.Task | None = None
        local_volume = payload.local_volume
        external_volume_info = payload.external_volume_info

        default_extra = {
            "miner_hotkey": payload.miner_hotkey,
            "pod_id": payload.pod_id,
            "workload_kind": payload.workload_kind.value,
            "executor_uuid": payload.executor_id,
            "executor_ip_address": executor_info.address,
            "executor_port": executor_info.port,
            "executor_ssh_username": executor_info.ssh_username,
            "executor_ssh_port": executor_info.ssh_port,
            "docker_image": payload.docker_image,
            "local_volume": local_volume,
            "edit_pod": True if local_volume else False,
            "external_volume": external_volume_info.name if external_volume_info else None,
            "enable_jupyter": payload.enable_jupyter,
        }

        # Deploy container profiler
        profilers = []
        # DAH-2458: seed with the backend's own pre-dispatch spans (measured before this request
        # reached the subnet, e.g. the filler-preemption wait) so the persisted profile is one
        # ordered backend -> subnet -> backend timeline. Unknown step names are dropped, never fatal.
        for wire_step in payload.pre_dispatch_profilers or []:
            seeded = ProfilerStep.from_wire(wire_step)
            if seeded is not None:
                profilers.append(seeded)
        if payload.timestamp:
            profilers.append(ProfilerStep(name=ProfilerStepName.REQUESTED_FROM_BACKEND, timestamp=payload.timestamp))
            prev_timestamp = payload.timestamp
        else:
            prev_timestamp = now_ms()
        profilers.append(ProfilerStep.since(ProfilerStepName.STARTED_IN_SUBNET, prev_timestamp))
        prev_timestamp = now_ms()

        logger.info(
            _m(
                "Edit Docker Container" if local_volume else "Create Docker Container",
                extra=get_extra_info({**default_extra, "payload": str(payload)}),
            ),
        )

        log_tag = "container_creation"
        current_step = "start"
        _exiting_fillers_of_create.set({})
        # DAH-2703: the container reached the host and then disappeared from it — the host-reaper
        # signature. `container_created` keeps it honest: before `docker run` succeeds there is
        # nothing to remove, so a missing container there is an ordinary create failure.
        container_created = False
        container_id: str | None = None
        container_vanished = False
        edit_swap: _EditSwap | None = None
        # the pulled image's layers and size on disk, sent back on success and failure alike (a later refusal too)
        image_facts = ImageDiskFacts()
        login_error: str | None = None
        volume_encryption_status = VolumeEncryptionStatus.DISABLED

        # DAH-2211: a custom-build payload carries `dockerfile_content` (may be
        # `""`/whitespace if a broken caller bypassed the route XOR). Reject
        # empty/whitespace-only content BEFORE any SSH command runs. We treat
        # `is_custom_build` as truthy only when the field is a non-empty string
        # after strip().
        dockerfile_content_raw = payload.dockerfile_content
        is_custom_build = (
            dockerfile_content_raw is not None
            and dockerfile_content_raw.strip() != ""
        )
        if dockerfile_content_raw is not None and not is_custom_build:
            current_step = "build_input_empty"
            log_text = _m(
                "Custom dockerfile pod requested with empty content",
                extra=get_extra_info(default_extra),
            )
            logger.error(log_text)
            await self.redis_service.remove_pending_pod(
                payload.miner_hotkey, payload.executor_id, payload.pod_id, command_id=payload.command_id
            )
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=str(log_text),
                error_type=FailedContainerErrorTypes.ContainerCreationFailed,
                error_code=FailedContainerErrorCodes.UnknownError,
                failure_step=current_step,
            )

        reserved_paths = CustomOptions.reserved_volume_paths(
            payload.custom_options.volumes if payload.custom_options else None
        )
        if reserved_paths:
            current_step = "reserved_volume_path"
            log_text = _m(
                f"Volume path {reserved_paths[0]} is reserved: /mnt is where an attached Volume mounts and "
                "/lium-cipher holds the encrypted data. Use another folder, such as /workspace.",
                extra=get_extra_info(default_extra),
            )
            logger.error(log_text)
            await self.redis_service.remove_pending_pod(
                payload.miner_hotkey, payload.executor_id, payload.pod_id, command_id=payload.command_id
            )
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=str(log_text),
                error_type=FailedContainerErrorTypes.ContainerCreationFailed,
                error_code=FailedContainerErrorCodes.UnknownError,
                failure_step=current_step,
            )

        user_port_count = CustomOptions.user_port_count(payload.custom_options, payload.enable_jupyter)
        # a reboot or edit sends the pod's own mappings and keeps them whole, however many it already holds; the 8888 one
        # counts too, since the backend may have moved one of the pod's own user mappings onto Jupyter's slot
        held_port_count = len({port.docker_port for port in payload.pod_mapping or []} - {22})
        # a stopped-pod restart sends no pod_mapping; no template exceeds 202 ports (prod 8 Dec) and lium-platform caps new ones at 200
        port_limit = max(MAX_POD_PORT_MAPPINGS, held_port_count)
        if user_port_count > port_limit:
            # refused before any port is taken or command runs, so nothing is left to clean up
            current_step = "port_count"
            log_text = _m(
                f"The pod asks for {user_port_count} ports besides SSH and Jupyter; a pod can have at most "
                f"{port_limit}. Remove ports from the template and try again.",
                extra=get_extra_info(default_extra),
            )
            logger.error(log_text)
            await self.redis_service.remove_pending_pod(
                payload.miner_hotkey, payload.executor_id, payload.pod_id, command_id=payload.command_id
            )
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=str(log_text),
                error_type=FailedContainerErrorTypes.ContainerCreationFailed,
                error_code=FailedContainerErrorCodes.UnknownError,
                failure_step=current_step,
            )

        try:
            current_step = "prepare_request"
            custom_options = CustomOptions.sanitize(payload.custom_options)
            # generate port maps
            current_step = "port_mapping"
            port_maps, jupyter_port_map = await self.generate_portMappings(
                payload.miner_hotkey,
                payload.executor_id,
                UUID(payload.pod_id),
                custom_options.internal_ports,
                custom_options.initial_port_count,
                payload.enable_jupyter,
                payload.available_ports,
                payload.pod_mapping,
                payload.workload_kind,
            )
            # the UI shows the SSH command from this line while the pod is still being built
            ssh_port_map = self._find_mapping_by_docker_port(port_maps, 22)
            if ssh_port_map:
                await self.stream_log(f"Port mappings ready: 22->{ssh_port_map[2]}", "success", log_tag)

            # Add profiler for port mappings generation
            profilers.append(ProfilerStep.since(ProfilerStepName.PORT_MAPPINGS_GENERATED, prev_timestamp))
            prev_timestamp = now_ms()

            if not port_maps:
                log_text = _m(
                    "No port mappings found",
                    extra=get_extra_info(default_extra),
                )
                logger.error(log_text)

                return FailedContainerRequest(
                    miner_hotkey=payload.miner_hotkey,
                    executor_id=payload.executor_id,
                    pod_id=payload.pod_id,
                    workload_kind=payload.workload_kind,
                    msg=str(log_text),
                    error_type=FailedContainerErrorTypes.ContainerCreationFailed,
                    error_code=FailedContainerErrorCodes.NoPortMappings,
                    failure_step=current_step,
                )

            default_extra = {
                **default_extra,
                "jupyter_port_map": jupyter_port_map,
            }

            if payload.enable_jupyter and not jupyter_port_map:
                log_text = _m(
                    "No Jupyter port mapping found",
                    extra=get_extra_info(default_extra),
                )
                logger.error(log_text)

                # Port release now handled by backend

                return FailedContainerRequest(
                    miner_hotkey=payload.miner_hotkey,
                    executor_id=payload.executor_id,
                    pod_id=payload.pod_id,
                    workload_kind=payload.workload_kind,
                    msg=str(log_text),
                    error_type=FailedContainerErrorTypes.ContainerCreationFailed,
                    error_code=FailedContainerErrorCodes.NoJupyterPortMapping,
                    failure_step=current_step,
                )

            current_step = "validate_request"
            # A keyless pod is reached only through Jupyter (keys can be added later), so no keys needs Jupyter.
            if not payload.user_public_keys and not payload.enable_jupyter:
                log_text = _m(
                    "No public keys",
                    extra=get_extra_info(default_extra),
                )
                logger.error(log_text)

                # Port release now handled by backend

                return FailedContainerRequest(
                    miner_hotkey=payload.miner_hotkey,
                    executor_id=payload.executor_id,
                    pod_id=payload.pod_id,
                    workload_kind=payload.workload_kind,
                    msg=str(log_text),
                    error_type=FailedContainerErrorTypes.ContainerCreationFailed,
                    error_code=FailedContainerErrorCodes.NoSshKeys,
                    failure_step=current_step,
                )

            # DAH-3980: started before the host connection, the port line above reaches the backend
            # ~1.5 s earlier; every return from here on calls finish_stream_logs. Cleared here, not
            # in the task: a create failing before the task first runs must keep its finish request.
            self.log_stream_finish_requested.clear()
            self.log_task = asyncio.create_task(
                self.handle_stream_logs(
                    miner_hotkey=payload.miner_hotkey,
                    executor_id=payload.executor_id,
                    pod_id=payload.pod_id,
                )
            )

            # add executor in pending status dict
            current_step = "pending_pod"
            await self.redis_service.add_pending_pod(
                payload.miner_hotkey,
                payload.executor_id,
                payload.pod_id,
                command_id=payload.command_id,
                synthetic_probe=synthetic_probe,
                is_filler_create=payload.workload_kind == WorkloadKind.FILLER,
            )

            current_step = "ssh_key_import"
            private_key = self.ssh_service.decrypt_payload(keypair.ss58_address, private_key)
            pkey = asyncssh.import_private_key(private_key)

            known_hosts_policy: asyncssh.SSHKnownHosts | None = None
            try:
                current_step = "attestation"
                known_hosts_policy = await self._prepare_known_hosts_policy(
                    executor_info,
                    payload.miner_hotkey,
                    default_extra,
                )
            except AttestationError as exc:
                log_text = _m(
                    "Attestation failed",
                    extra=get_extra_info({**default_extra, "error": str(exc)}),
                )
                logger.error(log_text)
                await self.finish_stream_logs()
                return FailedContainerRequest(
                    miner_hotkey=payload.miner_hotkey,
                    executor_id=payload.executor_id,
                    pod_id=payload.pod_id,
                    workload_kind=payload.workload_kind,
                    msg=str(log_text),
                    error_type=FailedContainerErrorTypes.ContainerCreationFailed,
                    error_code=FailedContainerErrorCodes.UnknownError,
                    failure_step=current_step,
                )

            current_step = "docker_sdk_ssh_host_key"
            # Keep this immediately before the guard; the broad except uses it as failure_step.
            require_rental_docker_ssh_host_key(executor_info)

            # DAH-3980: the host probes do not read the image; started as soon as the SSH session is
            # up they run while Docker connects and the image is inspected. Their answers are used
            # only when no pull or build ran in between (the image label, and listings minutes
            # old), and the volume facts only when the cleanup changed nothing; otherwise each
            # probe runs again at its own step.
            early_probes_allowed = not is_custom_build and not local_volume
            measures_host = self.measures_host_for_volume_sizing(payload)
            wants_volume_probe = bool(measures_host or payload.volume_limit_gb)
            brings_own_power_cap = payload.workload_kind == WorkloadKind.FILLER and bool(
                payload.gpu_power_limits
            )
            probe_with_power = not brings_own_power_cap
            # the image's label is read only for an encrypted volume (the same predicate as the volume step)
            probe_with_label = _should_encrypt_local_volume(
                local_volume or f"volume_{payload.pod_id}",
                payload.workload_kind,
                payload.is_sysbox,
                payload.enable_volume_encryption,
            )
            early_host_probe: asyncio.Task[AnswerWithOwnDuration] | None = None
            early_volume_probe: asyncio.Task[AnswerWithOwnDuration] | None = None
            # DAH-3980: a customer's create removes every filler (DAH-3706). The kill is started after the
            # fail-closed host reads below (never before — a refused probe must leave the filler in place),
            # so it still runs beside the image inspect instead of after it. Any other create (a filler
            # create, a restore, a custom build, a local volume) keeps the removal at the cleanup step.
            removes_fillers_at_ssh_connect = (
                early_probes_allowed
                and payload.workload_kind == WorkloadKind.CUSTOMER_RENTAL
                and not payload.bootstrap_restore
                and not beside_fillers
            )
            filler_removal_at_ssh_connect: asyncio.Task[FillerRemovalAtSshConnect] | None = None

            async def settle_filler_removal_at_ssh_connect() -> None:
                # a create that ends before its cleanup step awaited the removal: stop it, log its error
                if filler_removal_at_ssh_connect is None:
                    return
                filler_removal_at_ssh_connect.cancel()
                [removal_outcome] = await asyncio.gather(filler_removal_at_ssh_connect, return_exceptions=True)
                if isinstance(removal_outcome, Exception):
                    # the type only: the error's text carries the executor's stderr or SSH banner
                    logger.warning(
                        _m(
                            "Filler removal at SSH connect failed before the cleanup step",
                            extra=get_extra_info(
                                {**default_extra, "error_type": removal_outcome.__class__.__name__}
                            ),
                        )
                    )

            host_limits_read: asyncio.Task[tuple[int | None, int | None, int | None]] | None = None
            # set once the first delete check passed: a create cancelled before it cleans up with no probe started
            first_delete_check_passed = asyncio.Event()

            host_read_step = HOST_READ_PID_MAX_STEP  # the read in progress, named if its channel stays taken

            async def read_host_limits(
                connected_ssh_client: asyncssh.SSHClientConnection,
            ) -> tuple[int | None, int | None, int | None]:
                nonlocal host_read_step
                # one after another on the session; the GPU count only sizes a split rental's share of the RAM read
                pid_max = await self._read_host_pid_max(connected_ssh_client)
                if pid_max_refused(pid_max):
                    # the create refuses at the PID guard anyway: open no further channel a stalled host may never grant
                    return pid_max, None, None
                host_read_step = HOST_READ_RAM_KIB_STEP
                ram_kib = await self._read_host_ram_kib(connected_ssh_client)
                gpu_count = None
                if ram_kib is not None and payload.gpu_uuids:
                    host_read_step = HOST_READ_GPU_COUNT_STEP
                    gpu_count = await self._read_host_gpu_count(connected_ssh_client)
                # DAH-6379/6916: host-level MemoryMin before any container of this create starts, so a new pod
                # cannot starve the host services during its readiness wait. Here it overlaps the Docker connect
                # and, on this session's serial channel, no other step. Logs what it could not apply; a timed-out
                # guard frees its channel like the reads, and one whose close is not confirmed stops the create
                host_read_step = HOST_MEMORY_GUARD_STEP
                await apply_host_memory_guard(
                    connected_ssh_client,
                    default_extra,
                    run=lambda script: _run_closing_channel_on_timeout(
                        connected_ssh_client, script, HOST_MEMORY_GUARD_TIMEOUT_SECONDS
                    ),
                    reraise=(SshSessionMayStillBeTakenError,),
                )
                return pid_max, ram_kib, gpu_count

            async def after_host_limits_read(
                probe: Callable[[], Awaitable[AnswerWithOwnDuration]],
            ) -> AnswerWithOwnDuration:
                assert host_limits_read is not None
                # waiting does not cancel the shared reads when this probe is cancelled
                await asyncio.wait([host_limits_read])
                if host_limits_read.cancelled() or host_limits_read.exception() is not None:
                    # the create fails at the reads' own step; the probes only run after reads that succeeded
                    raise asyncio.CancelledError
                await first_delete_check_passed.wait()
                return await probe()

            async def settle_early_probes() -> None:
                # wait, never cancel: a started probe frees its channel, or reports the session taken, only as it ends
                started = [task for task in (early_host_probe, early_volume_probe) if task is not None]
                if started:
                    await asyncio.wait(started)
                for task in started:
                    if not task.cancelled() and isinstance(task.exception(), SshSessionMayStillBeTakenError):
                        # no cleanup command and no power restore on a session the probe may still hold
                        raise task.exception()

            def start_early_probes(connected_ssh_client: asyncssh.SSHClientConnection) -> None:
                nonlocal early_host_probe, early_volume_probe, host_limits_read
                # The fail-closed host reads run first and the early probes only once they end: on an sshd with
                # MaxSessions=1 a probe holding the session refused the read's channel, and the create failed as the
                # node's own miss (review on lium-platform#3256). Started here, the reads still overlap the Docker
                # connect, and the probes start a few short reads later.
                host_limits_read = asyncio.create_task(read_host_limits(connected_ssh_client))
                connections.callback(host_limits_read.cancel)
                if not early_probes_allowed:
                    return
                early_host_probe = asyncio.create_task(
                    after_host_limits_read(
                        lambda: _with_own_duration(
                            self.probe_prerun_host(
                                connected_ssh_client,
                                docker_image=payload.docker_image,
                                with_power=probe_with_power,
                                miner_hotkey=payload.miner_hotkey,
                                log_extra=default_extra,
                                with_label=probe_with_label,
                            ),
                            ProfilerStepName.PRERUN_HOST_PROBE_PARALLEL,
                        )
                    )
                )
                connections.callback(early_host_probe.cancel)
                if wants_volume_probe:
                    early_volume_probe = asyncio.create_task(
                        after_host_limits_read(
                            lambda: _with_own_duration(
                                self.probe_volume_host(
                                    connected_ssh_client, with_df=measures_host, log_extra=default_extra
                                ),
                                ProfilerStepName.VOLUME_HOST_PROBE_PARALLEL,
                            )
                        )
                    )
                    connections.callback(early_volume_probe.cancel)

            has_credentials = bool(payload.docker_username and payload.docker_password)
            current_step = "ssh_connect"
            # DAH-2272: connect_with_phase_timing logs the TCP-vs-SSH-login
            # split for this connect (host/network vs. remote sshd) without
            # changing how the connection is established.
            #
            # DAH-3004: the asyncssh session and the Docker-SDK-over-SSH client are two
            # independent SSH handshakes to the same host; opened one after the other they
            # cost p50 2.1 s / p90 4.3 s per rent (container_profiler_events, 7 d). Open them
            # together: same connections, same order of use, roughly half the wait.
            async with AsyncExitStack() as connections:
                # DAH-3980: the registry digest a present image is checked against (DAH-3873), asked
                # from here while the SSH connects; the host's daemon took ~2 s for the same answer
                docker_hub_digest_lookup: asyncio.Task[str | None] | None = None
                # with credentials the image is usually private: an anonymous lookup only gets a 401,
                # and the daemon path below asks the registry with the rent's credentials
                if not is_custom_build and not has_credentials:
                    docker_hub_digest_lookup = asyncio.create_task(fetch_docker_hub_digest(payload.docker_image))
                    # a failed connect or an early return must not leave the lookup running
                    connections.callback(docker_hub_digest_lookup.cancel)
                ssh_client, docker_client = await self._connect_ssh_and_docker(
                    connections,
                    connect_with_phase_timing(
                        log_extra=default_extra,
                        host=executor_info.address,
                        port=executor_info.ssh_port,
                        username=executor_info.ssh_username,
                        client_keys=[pkey],
                        known_hosts=known_hosts_policy,
                        keepalive_interval=_CREATE_CONTAINER_SSH_KEEPALIVE_INTERVAL_SEC,
                        keepalive_count_max=_CREATE_CONTAINER_SSH_KEEPALIVE_COUNT_MAX,
                    ),
                    self.rental_docker_client_factory.connect(
                        executor_info=executor_info,
                        private_key=private_key,
                    ),
                    on_ssh_connected=start_early_probes,
                    log_extra=default_extra,
                )
                # DAH-6737: the pod bridge's guard, renewals and release run on a connection of their own, with the
                # same pinned key, opened now while the key is there (closed after the edit's undo, entered below)
                connect_own_ssh = _CreateOwnSsh(partial(_connect_own_ssh, executor_info, pkey, known_hosts_policy))
                connections.push_async_callback(connect_own_ssh.aclose)
                # an edit's undo holds the pod's host start lock for its whole start, beside the guard's connection:
                # one more connection of its own, opened now for the same reason
                start_lock_ssh = None
                if local_volume:
                    start_lock_ssh = _CreateOwnSsh(partial(_connect_own_ssh, executor_info, pkey, known_hosts_policy))
                    connections.push_async_callback(start_lock_ssh.aclose)
                swap_class = _EditSwap
                if payload.keep_container_layer:
                    if not local_volume:
                        raise LayerNotKept("no_volume", retry=False)
                    layer_ssh = _CreateOwnSsh(partial(_connect_own_ssh, executor_info, pkey, known_hosts_policy))
                    connections.push_async_callback(layer_ssh.aclose)
                    swap_class = partial(_KeepLayerSwap, connect=layer_ssh, pod_id=payload.pod_id)
                # DAH-2740: undoes a failed edit while this SSH session is still open
                edit_swap = await connections.enter_async_context(
                    swap_class(
                        ssh_client,
                        self.get_container_name(payload),
                        default_extra,
                        docker_client=docker_client,
                        redis=self.redis_service,
                        executor_id=str(executor_info.uuid),
                        deleted=lambda: inflight_creates.wait_cancelled(payload.pod_id, executor_key(payload)),
                    )
                )
                # Add profiler for ssh connection
                profilers.append(ProfilerStep.since(ProfilerStepName.SSH_CONNECTION_ESTABLISHED, prev_timestamp))
                prev_timestamp = now_ms()

                # The bounded host reads end, each with its channel closed, before anything else uses this
                # session: on an sshd with MaxSessions=1 a cancelled filler's cleanup below would otherwise get no
                # channel, leave the filler running and then lift its power cap (review on lium-io#2364). A read
                # whose channel close is not confirmed stops the create here, before any host side effect.
                assert host_limits_read is not None  # started as soon as the SSH session was up
                try:
                    host_pid_max, host_ram_kib, read_host_gpu_count = await host_limits_read
                except SshSessionMayStillBeTakenError:
                    current_step = host_read_step
                    raise

                # DAH-2728: cheapest place to notice the delete — the image pull/build below is
                # where a cancelled create spends its minutes, and nothing is on the host yet.
                await self._abort_if_cancelled_by_delete(ssh_client, payload, default_extra)
                first_delete_check_passed.set()

                # Read the host's real limits and decide fail-closed BEFORE any host side-effect —
                # the edit-swap park, the stale-container/filler cleanup (an irreversible rm), the
                # image pull, or the local volume — so a refusal leaves the host exactly as it was
                # (review findings on PR #1531 and #1534: these probes sat after park and cleanup, so
                # a failed probe could strand a host whose filler had already been removed).
                #
                # kernel.pid_max: the limit is enabled unless RENTAL_PIDS_LIMIT_PER_CPU=0; refuse when
                # the host PID margin cannot be guaranteed — the value is unreadable, or so low that
                # even the floored cgroup cap would not reserve RENTAL_PIDS_LIMIT_HOST_MARGIN for the
                # host's own tasks. No fixed fallback is safe on a host whose real pid_max is lower, so
                # a tenant fork bomb would starve sshd/dockerd and take the executor offline mid-rental.
                if settings.RENTAL_PIDS_LIMIT_PER_CPU > 0:
                    current_step = HOST_READ_PID_MAX_STEP
                    if host_pid_max is None:
                        raise RuntimeError(
                            "host kernel.pid_max could not be read; refusing to start a rental without a safe pids limit"
                        )
                    if host_pid_max - settings.RENTAL_PIDS_LIMIT_HOST_MARGIN < _MIN_RENTAL_PIDS_LIMIT:
                        raise RuntimeError(
                            f"host kernel.pid_max ({host_pid_max}) is too low to reserve the host PID "
                            "margin; refusing to start a rental"
                        )

                # host RAM: sizes a rental sent without a memory limit, and clamps one that was sent
                # (_rental_memory_gb) so it never reaches the host's RAM. A miss on a sent limit keeps
                # it as before. Without one — the legacy ram_total 0 pod rows AND the validator's own
                # rental probe, whose _probe_payload sends no memory_gb, so the messages below say "a
                # rental sent without a memory limit", not "legacy" — a miss refuses: under host
                # contention, the exact condition that delays this SSH probe, an unlimited rental lets
                # the renter exhaust host RAM and OOM the executor/sshd.
                current_step = HOST_READ_RAM_KIB_STEP
                rental_gpu_share = 1.0
                if not payload.memory_gb and host_ram_kib is None:
                    raise RuntimeError(
                        "host MemTotal could not be read; refusing to start a rental sent without a memory limit"
                    )
                # A split-host rental gets its GPU share of host RAM, matching the backend's own
                # sizing (models.executor.pod_ram_total_kib), whether it sizes or clamps the limit: two
                # pods on one split host must not each be capped near the whole host. Whole-node
                # rentals keep share 1.0. A miss refuses a limitless rental; a sent limit keeps the
                # host-wide clamp.
                if host_ram_kib is not None and payload.gpu_uuids:
                    current_step = HOST_READ_GPU_COUNT_STEP
                    host_gpu_count = read_host_gpu_count
                    if host_gpu_count and len(payload.gpu_uuids) <= host_gpu_count:
                        rental_gpu_share = len(payload.gpu_uuids) / host_gpu_count
                    elif not payload.memory_gb:
                        raise RuntimeError(
                            "host GPU count could not be read or is below the rented GPU count; "
                            "refusing to start a split rental sent without a memory limit"
                        )

                # DAH-6855: before anything changes the node (a filler removed, an edited pod parked), so a
                # refusal here leaves it as it was
                current_step = "rental_egress"
                if synthetic_probe:
                    _PROBE_CREATES_IN_RENTAL_EGRESS.add(payload.pod_id)
                try:
                    executor_apply = await require_rental_egress_rules(
                        partial(_connect_own_ssh, executor_info, pkey, known_hosts_policy),
                        executor_info,
                        keypair,
                        payload.miner_hotkey,
                        edit=bool(local_volume),
                    )
                except _RentalEgressRulesMissing as missing:
                    # confirmed miss (an unread one is the guard's own refusal): off the rent list until a clean read
                    from services.task.checks.rental_egress_guard import hold_create_miss

                    await hold_create_miss(
                        self.redis_service,
                        (payload.miner_hotkey, executor_info.uuid, executor_info.address, executor_info.ssh_port),
                        missing.read,
                    )
                    raise
                _PROBE_CREATES_IN_RENTAL_EGRESS.discard(payload.pod_id)
                profilers.append(ProfilerStep.since(ProfilerStepName.RENTAL_EGRESS, prev_timestamp))
                prev_timestamp = now_ms()

                container_name = self.get_container_name(payload)
                local_volume_path = _pod_volume_path(custom_options.volumes, existing_volume=bool(local_volume))
                if local_volume:
                    # a failed edit brings the parked container back the way start_container does (remount, sshd), at
                    # the pod's volume path
                    edit_swap.bring_up = lambda name, remount, deadline: self._bring_up_existing_container(
                        executor_info=executor_info,
                        private_key=private_key,
                        docker_client=docker_client,
                        ssh_client=ssh_client,
                        container_name=name,
                        local_volume_path=local_volume_path,
                        pod_id=payload.pod_id,
                        default_extra=default_extra,
                        remount=remount,
                        # the pod's bridge, also when the undo starts the original by its kept name (F-39)
                        network=rental_network_for(container_name),
                        connect_own_ssh=connect_own_ssh,
                        start_lock_ssh=start_lock_ssh,
                        deadline=deadline,
                        executor_apply=executor_apply,
                        start_timeout=LAYER_START_TIMEOUT_SECONDS if edit_swap.keeps_layer else None,
                    )

                # No logout counterpart below: the SDK login is a POST /auth to the executor's
                # Docker daemon and the credential stays in this validator's client, so nothing is
                # written to the executor's ~/.docker/config.json for a `docker logout` to clear.
                #
                # DAH-3246: the login exists for one thing — the pull. When the image is already on
                # the host there is no pull, and the login was a round trip to auth.docker.io for
                # nothing (~1.1 s median in prod, 3.9 s on a far node). So the image probe comes
                # first and the login runs only when a pull will follow and the backend attached
                # credentials — whatever the image. Before this, the skip was keyed on
                # `ships_sshd` (the backend's "default image" signal), which also skipped the login
                # for a default image that still had to be pulled: that pull went anonymous, into
                # Docker Hub's unauthenticated rate limit, while the credentials sat unused. A custom
                # build has no image to probe and keeps the login it always had.
                image_present = False
                if edit_swap.keeps_layer:
                    current_step = "find_kept_layer"
                    if kept_image := await edit_swap.find():
                        # what the pod runs, whatever its template's tag means now: no build, no pull, no login
                        payload.docker_image = kept_image
                        is_custom_build, image_present = False, True
                    else:
                        # an encrypted volume has its own check: a new one holds no gocryptfs.conf
                        if not payload.enable_volume_encryption and await self._kept_volume_is_new(
                            ssh_client, local_volume, local_volume_path, payload.pod_id, default_extra
                        ):
                            current_step = WORKSPACE_VOLUME_MISSING_STEP
                            raise WorkspaceVolumeMissingError(
                                f"workspace volume {local_volume} on the host is new and empty; the pod's kept disk is gone"
                            )
                        # nothing on the node to keep: a fresh start, and the renter is told
                        await edit_swap.layer.close()
                        edit_swap.keeps_layer = False
                        warnings.append(ContainerWarningCode.ContainerLayerGone)
                if not is_custom_build and not image_present:
                    current_step = "docker_image_inspect"
                    local_repo_digests: tuple[str, ...] | None = None
                    try:
                        local_repo_digests = await run_logged_rental_docker_sdk_operation(
                            operation="inspect_image",
                            log_extra=default_extra,
                            call=lambda: docker_client.local_image_repo_digests(
                                image=payload.docker_image
                            ),
                            image=payload.docker_image,
                        )
                    except Exception as exc:
                        logger.warning(
                            _m(
                                "Docker SDK image inspect probe failed; falling back to pull",
                                extra=get_extra_info({**default_extra, "error": str(exc)}),
                            )
                        )
                    image_present = local_repo_digests is not None
                    # DAH-3873: a mutable tag (`:prod`) on the host can be an old build. Pull when the
                    # registry tag moved. The local image is used only on a registry answer for this
                    # rent (anonymous from the connector, or with the rent's own credentials below): a
                    # copy another renter pulled must not reach a renter the registry would refuse.
                    # A digest reference needs that answer even when the host seems not to have it (or
                    # the inspect failed): the daemon can complete its pull from cached content without
                    # asking the registry. A tag pull always asks the registry for the tag.
                    if not image_present and "@" not in payload.docker_image:
                        if docker_hub_digest_lookup is not None:
                            docker_hub_digest_lookup.cancel()
                    elif (
                        docker_hub_digest_lookup is not None
                        and (docker_hub_digest := await docker_hub_digest_lookup) is not None
                    ):
                        image_present = any(
                            repo_digest.endswith(f"@{docker_hub_digest}")
                            for repo_digest in local_repo_digests or ()
                        )
                        logger.info(
                            _m(
                                "Registry digest checked from the connector",
                                extra=get_extra_info({
                                    **default_extra,
                                    "registry_digest": docker_hub_digest,
                                    "local_image_current": image_present,
                                }),
                            )
                        )
                    else:
                        auth_config = (
                            {"username": payload.docker_username, "password": payload.docker_password}
                            if has_credentials
                            else None
                        )
                        try:
                            registry_digest = await docker_client.registry_digest(
                                image=payload.docker_image, auth_config=auth_config
                            )
                        except Exception as exc:
                            if is_rental_docker_transport_drop(exc):
                                # the node's Docker session dropped and its re-open did not recover: the host's
                                # failure at this step, judged like any other, never the registry's verdict
                                raise
                            # a pull cannot stand in for this answer: with the image on the host the daemon can
                            # complete it from its own store without asking the registry, so the create stops here
                            logger.warning(
                                _m(
                                    "Registry did not confirm this rent can read the image on the host; refusing",
                                    extra=get_extra_info({**default_extra, "error": str(exc)}),
                                )
                            )
                            current_step = REGISTRY_ACCESS_UNCONFIRMED_STEP
                            diagnosis = registry_failure_class(exc)
                            # only a refusal speaks to this rent's access; a busy or unreachable registry did not
                            # answer at all, and a public image has no credentials to check
                            refused = diagnosis in ("refused", "not_found") or diagnosis.startswith("http_4")
                            raise RequestedCapabilityUnavailable(
                                IMAGE_ACCESS_UNCONFIRMED_SENTENCE if refused else IMAGE_REGISTRY_NO_ANSWER_SENTENCE,
                                diagnosis=diagnosis,
                            ) from exc
                        image_present = any(
                            repo_digest.endswith(f"@{registry_digest}") for repo_digest in local_repo_digests or ()
                        )
                        if not image_present:
                            logger.info(
                                _m(
                                    "Local image is older than the registry tag; pulling",
                                    extra=get_extra_info(default_extra),
                                )
                            )
                    profilers.append(ProfilerStep.since(ProfilerStepName.DOCKER_IMAGE_INSPECT, prev_timestamp))
                    prev_timestamp = now_ms()

                # DAH-3980 overlaps the filler's irreversible rm with the rest of the create. The rm starts only once
                # every probe that can still fail the create has passed: the fail-closed host reads above, and the
                # prerun probe. With the image present the early probe is that probe (settled below); a pull re-runs
                # the probe afterwards, so a create that pulls leaves the fillers to the cleanup step after it.
                # Otherwise a refused probe would reject the rental with the filler already gone (review on
                # lium-io#2364).
                if removes_fillers_at_ssh_connect and image_present:
                    current_step = "prerun_host_probe"
                    await settle_early_probes()
                    # the wait above can outlast the first check: a delete that arrived meanwhile keeps the filler
                    await self._abort_if_cancelled_by_delete(ssh_client, payload, default_extra)
                    filler_removal_at_ssh_connect = asyncio.create_task(
                        self.remove_fillers_at_ssh_connect(
                            ssh_client,
                            default_extra,
                            self.get_container_name(payload),
                            payload.active_volume_names,
                        )
                    )
                    connections.push_async_callback(settle_filler_removal_at_ssh_connect)

                if early_host_probe is not None and removes_every_filler and not image_present:
                    current_step = "prerun_host_probe"
                    early_probe, _ = await early_host_probe
                    if early_probe is not None and early_probe.power_state_stdout is None:
                        # nvidia-smi failed in the probe: ask once more, so a dead GPU fails before the pull
                        await settle_early_probes()
                        current_step = "gpu_power_restore"
                        await _query_power_state(ssh_client)

                skip_login = not has_credentials or image_present
                if skip_login:
                    if has_credentials:
                        logger.info(
                            _m(
                                "Skipping docker login; image already present, nothing to pull",
                                extra=get_extra_info(default_extra),
                            )
                        )
                else:
                    current_step = "docker_login"
                    try:
                        await run_logged_rental_docker_sdk_operation(
                            operation="login",
                            log_extra=default_extra,
                            call=lambda: docker_client.login(
                                username=payload.docker_username,
                                password=payload.docker_password,
                                image=payload.docker_image,
                            ),
                            username_present=True,
                            username_len=len(payload.docker_username),
                        )
                    except Exception as exc:
                        login_error = str(exc)
                        logger.warning(
                            _m(
                                "Docker registry login failed",
                                extra=get_extra_info({**default_extra, "error": str(exc)}),
                            ),
                            exc_info=True,
                        )

                # Add profiler for docker login
                profilers.append(
                    ProfilerStep.since(
                        ProfilerStepName.DOCKER_LOGIN, prev_timestamp, skipped=skip_login
                    )
                )
                prev_timestamp = now_ms()

                # When `dockerfile_content` is set, build the image on the executor
                # instead of pulling. Otherwise pull the requested image through the
                # rental Docker SDK client.
                if is_custom_build:
                    current_step = "docker_build"
                    build_ok, build_failure_step, build_log_tail = await self._custom_build_image(
                        ssh_client=ssh_client,
                        payload=payload,
                        log_tag=log_tag,
                        default_extra=default_extra,
                    )
                    if not build_ok:
                        # Best-effort scratch dir cleanup; image is most likely
                        # absent on failure but `image rm` is idempotent.
                        await self._cleanup_custom_build_artifacts(
                            ssh_client=ssh_client,
                            pod_id=payload.pod_id,
                            default_extra=default_extra,
                        )
                        # Raise so the existing except-Exception block in
                        # create_container emits the CCF FailedContainerRequest
                        # via the same path as today's pull failure. The tail
                        # stays out of `detail` because the backend runs the
                        # GPU-quarantine classifier on it, and out of this log
                        # line because BuildKit echoes the renter's secrets.
                        current_step = build_failure_step or "docker_build"
                        logger.error(
                            _m(
                                "Custom build failed",
                                extra=get_extra_info({
                                    **default_extra,
                                    "failure_step": current_step,
                                    "build_log_tail_lines": len((build_log_tail or "").splitlines()),
                                    "build_log_tail_chars": len(build_log_tail or ""),
                                }),
                            )
                        )
                        raise CustomBuildFailed(current_step, build_log_tail)
                    # Override docker_image so the downstream `docker run` uses
                    # the locally built tag for this branch only.
                    effective_image = self._custom_build_image_tag(payload.pod_id)
                    default_extra = {**default_extra, "docker_image": effective_image}
                    payload.docker_image = effective_image
                    profilers.append(ProfilerStep.since(ProfilerStepName.CUSTOM_DOCKER_BUILD, prev_timestamp))
                    prev_timestamp = now_ms()
                else:
                    current_step = "docker_pull"
                    if image_present:
                        logger.info(
                            _m(
                                "Skipping docker pull; image already present locally",
                                extra=get_extra_info(default_extra),
                            )
                        )
                        profilers.append(
                            ProfilerStep.since(
                                ProfilerStepName.DOCKER_PULL,
                                prev_timestamp,
                                skipped=True,
                            )
                        )
                        prev_timestamp = now_ms()
                    else:
                        await self.stream_log(
                            f"Pulling docker image {payload.docker_image}",
                            "success",
                            log_tag,
                        )
                        progress_reporter = asyncio.ensure_future(
                            self._report_pull_progress(docker_client, payload.docker_image, log_tag)
                        )
                        try:
                            await self._unless_cancelled_by_delete(
                                ssh_client,
                                payload,
                                default_extra,
                                run_logged_rental_docker_sdk_operation(
                                    operation="pull",
                                    log_extra=default_extra,
                                    call=lambda: docker_client.pull(image=payload.docker_image),
                                    image=payload.docker_image,
                                ),
                                on_cancel=lambda: docker_client.aclose(),
                                settle_early_probes=settle_early_probes,
                            )
                        except _CreateCancelledByDelete:
                            raise
                        except RentalDockerPullStalled as exc:
                            # the renter is told why at once, not left on a pull that cannot finish
                            raise RequestedCapabilityUnavailable(PULL_STALLED_SENTENCE) from exc
                        except Exception as exc:
                            # a node that stopped answering is not the login's fault: report the dead transport
                            if login_error is None or is_transport_not_reopened(exc):
                                raise
                            # docker-py pulls anonymously after a failed login, so the
                            # pull failure is most likely the login's fault — attribute it,
                            # and lead with the login error: the anonymous pull's "may require
                            # 'docker login'" hides a login that timed out reaching the registry
                            current_step = "docker_login"
                            raise DockerLoginFailed(
                                f"Docker login failed: {login_error} (pull without login then failed: {exc})",
                                login_error,
                            ) from exc
                        finally:
                            progress_reporter.cancel()

                        # Add profiler for docker pull
                        profilers.append(ProfilerStep.since(ProfilerStepName.DOCKER_PULL, prev_timestamp))
                        prev_timestamp = now_ms()

                # DAH-2265: default-image / cached-template rentals set `ships_sshd`.
                # Those images run their own start.sh, which starts sshd unconditionally
                # and launches Jupyter itself. Rather than have the validator bootstrap
                # sshd and run run_jupyter post-create (see below), we let the image do
                # both and forward the Jupyter token as a container env var.
                #
                # The image's contract is JUPYTER_PASSWORD and nothing else: start.sh
                # gates on `if [[ $JUPYTER_PASSWORD ]]` and hands it straight to
                # `jupyter lab --ServerApp.token=$JUPYTER_PASSWORD`, with the in-container
                # port hardcoded to 8888. It reads neither ENABLE_JUPYTER nor JUPYTER_PORT
                # (no image in computenet-docker-images does), so forwarding only those
                # left start.sh's gate closed: Jupyter never started, yet the port was
                # still mapped, so the pod came up Running with a Jupyter URL that reset
                # the connection. JUPYTER_PASSWORD is also the name the validator's own
                # run_jupyter.sh takes (`--password=`), so both paths now agree.
                #
                # This MUST be set at `docker run` time — start.sh (the image entrypoint)
                # reads the environment once at container startup, so a post-create
                # /etc/environment write would be too late. It is injected into
                # custom_options.environment here so _build_rental_container_run_spec
                # carries it into the run spec (create-time env), not the post-create
                # add_environment_variables step.
                #
                # The image only runs its own start.sh — and therefore only starts
                # sshd and Jupyter itself — when we let its default CMD/ENTRYPOINT
                # run. A renter-supplied `startup_commands` is passed as the container
                # command and REPLACES the image CMD (`/start.sh`); a renter-supplied
                # `entrypoint` replaces `/pytorch-entrypoint.sh`, which is the script
                # that execs that CMD. In either case start.sh never runs, so the
                # image starts neither sshd nor Jupyter, and the validator must keep
                # managing both even though ships_sshd is set. commit 2345af85 reverted
                # this exact skip for precisely this reason (a custom startup_commands
                # replaces the image CMD); ships_sshd alone is not sufficient. Only take
                # the image-managed path when neither override is present.
                image_manages_services = bool(
                    payload.ships_sshd
                    and not (custom_options.startup_commands and custom_options.startup_commands.strip())
                    and not (custom_options.entrypoint and custom_options.entrypoint.strip())
                )
                # Guard on the mapped docker port: start.sh always binds 8888, so if the
                # mapping ever moved off that port the image's Jupyter would be
                # unreachable. Fall back to the validator's run_jupyter in that case
                # rather than silently serving nothing.
                image_managed_jupyter = bool(
                    image_manages_services
                    and payload.enable_jupyter
                    and jupyter_port_map
                    and jupyter_port_map[0] == IMAGE_JUPYTER_DOCKER_PORT
                )
                image_jupyter_token = (
                    secrets.token_hex(16) if image_managed_jupyter else None
                )
                if image_managed_jupyter:
                    custom_options.environment = {
                        **(custom_options.environment or {}),
                        "JUPYTER_PASSWORD": image_jupyter_token,
                    }
                # DAH-6522: the image's start.sh opens Jupyter, and its login tip points, at the pod volume, the one
                # folder a reboot keeps; only the validator knows where the template put it. Every rental gets it:
                # a renter's startup command may run start.sh itself.
                custom_options.environment = {
                    **(custom_options.environment or {}),
                    "LIUM_VOLUME_PATH": local_volume_path,
                }

                # DAH-3257: one SSH command reads every host listing the steps down to `docker run`
                # need (containers, volumes, mounted volumes, GPU minor map, device nodes, power
                # state, the image's encryption label). Each consumer takes the probe in place of
                # its own listing command; every removal and write below still runs as before.
                # None (the probe failed) leaves every consumer on its own commands. It runs before an edit
                # parks the current container: a probe that stops the create (its channel may still hold the
                # host's only session) then leaves that container running, with nothing to undo.
                host_probe: PrerunHostProbe | None = None
                current_step = "prerun_host_probe"
                if early_host_probe is not None and image_present:
                    host_probe, early_host_probe_step = await early_host_probe
                    profilers.append(early_host_probe_step)
                else:
                    # a pull discards the early probe; on a one-session host it may still hold the channel, so it
                    # ends (or stops the create on an unconfirmed close) before this probe opens another
                    await settle_early_probes()
                    host_probe = await self.probe_prerun_host(
                        ssh_client,
                        docker_image=payload.docker_image,
                        # A PEARL filler caps its GPUs with live nvidia-smi queries of its own
                        # (apply_filler_gpu_power_limits) and never reads the probe's power state.
                        with_power=probe_with_power,
                        miner_hotkey=payload.miner_hotkey,
                        log_extra=default_extra,
                        with_label=probe_with_label,
                    )
                # The probe is a snapshot. Once a step below removes a container or a volume, the
                # container/volume listings are stale (a removed volume would still read as present,
                # a removed container as still mounting its volume), so the later sweeps go back to
                # their own commands. The GPU, power and image-label sections are unaffected by a
                # docker removal and stay in use.
                docker_listing_probe: PrerunHostProbe | None = host_probe

                created_local_volume = False
                protected_volume_names = set(payload.active_volume_names or [])
                if local_volume:
                    protected_volume_names.add(local_volume)

                protected_container_names = list(payload.active_container_names or [])
                if local_volume:
                    # DAH-2740: an edit keeps its current container, parked, until the replacement runs;
                    # the sweep below must not treat the parked name as stale.
                    edit_swap.plaintext_path = local_volume_path
                    current_step = "park_current_container"
                    # DAH-3980: an earlier edit's steps after its reply finish first: its inspector start, and
                    # its removal of the container it parked, by that one's ID (never the one this edit parks)
                    if not await create_steps_after_reply.wait_until_done(
                        payload.pod_id, executor_key(payload), _INSPECTOR_LIFECYCLE_TIMEOUT_SECONDS
                    ):
                        logger.warning(
                            _m(
                                "The earlier create's steps after its reply ran out of time and were cancelled; parking now",
                                extra=get_extra_info(default_extra),
                            )
                        )
                    # a delete that landed during the wait must find the pod as it was, not parked
                    await self._abort_if_cancelled_by_delete(ssh_client, payload, default_extra, settle_early_probes)
                    try:
                        parked_name = await edit_swap.park()
                    except _UnkillableParkedContainer:
                        # the backend reads container_cleanup as the host's fault; park_current_container alone is not
                        current_step = "container_cleanup"
                        raise
                    if parked_name:
                        protected_container_names.append(parked_name)
                    if edit_swap.keeps_layer:
                        # an earlier edit's leftover may hold renter files; the next edit decides on it
                        protected_container_names.append(f"{container_name}{EDIT_PARKED_SUFFIX}")
                    # the park, and the earlier edit's removals waited for above, changed the container listing
                    docker_listing_probe = None

                # the cleanup is irreversible: a delete that landed during the probes or the park stops the create here
                await self._abort_if_cancelled_by_delete(ssh_client, payload, default_extra, settle_early_probes)
                current_step = "container_cleanup"
                # DAH-1524: the GC below (force-removing stale pod_/filler_
                # containers + their volumes that aren't in active_*) stays on the
                # deploy path — it frees ports/volumes the new pod needs. The former
                # `sleep=10` here was a vestigial hedge against the port-allocation
                # race; that race is now handled by explicit, bounded mechanisms
                # (force_remove_health_checks at the probe spawn site,
                # wait_for_port_check_containers just before `docker run`, and the
                # 90s _run_docker_create_with_port_retry budget), so we no longer
                # block the critical path for ~10s. (sleep defaults to 0.)
                # DAH-3980: everything after the cleanup (power restore, cache reclaim, docker run) still
                # waits for the fillers' removal and its confirming listing; an error fails the create here.
                fillers_removed_at_ssh_connect = FillerRemovalAtSshConnect(
                    listed_id_by_filler_name={}, removed_cleanly_without_volume_rm=False
                )
                removal_at_ssh_connect_lost_its_channel = False
                if filler_removal_at_ssh_connect is not None:
                    filler_removal, filler_removal_at_ssh_connect = filler_removal_at_ssh_connect, None
                    try:
                        fillers_removed_at_ssh_connect = await filler_removal
                    except asyncssh.ChannelOpenError:
                        # an sshd with MaxSessions=1, busy with the probes, refused one of its channels: the cleanup
                        # step removes what is left, and an rm that did run freed disk, so the host counts as changed
                        removal_at_ssh_connect_lost_its_channel = True
                cleanup_report = ContainerCleanupReport()
                removed_containers = await self.clean_existing_containers(
                    ssh_client=ssh_client,
                    default_extra=default_extra,
                    pod_name=container_name,
                    clear_volume=False if local_volume else True,
                    active_container_names=protected_container_names,
                    active_volume_names=payload.active_volume_names,
                    host_probe=docker_listing_probe,
                    # DAH-3706: a customer's pod never shares the node with a filler, so its
                    # create removes every filler_* whatever the backend listed; a filler create
                    # keeps protecting its listed sibling bundle (DAH-2465).
                    remove_every_filler=removes_every_filler,
                    keep_every_filler=beside_fillers,
                    report=cleanup_report,
                    removed_at_ssh_connect=fillers_removed_at_ssh_connect.listed_id_by_filler_name,
                    refuse_before_removal=lambda names: _refuse_filler_beside_unlisted_pod(payload, names),
                )
                # DAH-3980: removing only fillers (confirmed gone, their volumes left to the backend's
                # filler delete) changes no listing but the containers and their mounts, so the listings
                # stay; the rm frees disk, so the volume facts are measured again (cleanup_changed_host).
                removed_only_fillers_cleanly = (
                    (cleanup_report.removed_cleanly_without_volume_rm or not removed_containers)
                    and (
                        fillers_removed_at_ssh_connect.removed_cleanly_without_volume_rm
                        or not fillers_removed_at_ssh_connect.listed_id_by_filler_name
                    )
                    and all(name.startswith(FILLER_CONTAINER_PREFIX) for name in removed_containers)
                )
                # a filler created again under a removed name was removed twice: one entry
                removed_containers = list(
                    dict.fromkeys([*fillers_removed_at_ssh_connect.listed_id_by_filler_name, *removed_containers])
                )
                if removed_containers and not removed_only_fillers_cleanly:
                    docker_listing_probe = None
                elif removed_containers and docker_listing_probe is not None:
                    docker_listing_probe = docker_listing_probe.without_containers(
                        removed_containers,
                        [f"volume_{name.removeprefix(FILLER_CONTAINER_PREFIX)}" for name in removed_containers],
                    )

                if payload.workload_kind == WorkloadKind.CUSTOMER_RENTAL and payload.volume_limit_gb and not local_volume:
                    await self._free_killed_filler_run_volumes(
                        ssh_client,
                        payload,
                        default_extra,
                        [name for name in removed_containers if name.startswith(FILLER_CONTAINER_PREFIX)],
                    )

                # A filler sweeps filler volumes only: a customer's fresh volume is unmounted until its
                # `docker run`, and a lapsed create lock or a second connector would let a filler remove it.
                removed_vloopback_volumes = await self.clean_stale_vloopback_volumes(
                    ssh_client=ssh_client,
                    default_extra=default_extra,
                    skip_volume_names=protected_volume_names,
                    host_probe=docker_listing_probe,
                    filler_volumes_only=payload.workload_kind == WorkloadKind.FILLER,
                )
                if removed_vloopback_volumes:
                    docker_listing_probe = None

                # DAH-2475: sweep FIRST, against the names the backend REQUESTED. The stale old-version
                # cache is dead weight (its names will never be requested again), and it is often the
                # very thing that makes the node too tight to afford the new download — so removing it
                # must happen before affordability is judged, or a renamed cache strands the node in a
                # cold-start loop it can never leave. Sweeping requested-but-not-yet-granted names is
                # safe: they either do not exist yet or are the current version worth keeping.
                swept_cache_volumes = await self.sweep_stale_cache_volumes(
                    ssh_client=ssh_client,
                    payload=payload,
                    default_extra=default_extra,
                    host_probe=docker_listing_probe,
                )
                if swept_cache_volumes:
                    docker_listing_probe = None

                # The backend asks for the cache it wants; only the host knows whether those volumes
                # already exist, and therefore whether mounting them costs a download at all.
                payload.cache_volumes = await self.select_affordable_cache_volumes(
                    ssh_client=ssh_client,
                    payload=payload,
                    default_extra=default_extra,
                    host_probe=docker_listing_probe,
                )
                payload.volume_limit_gb = _filler_run_volume_gb(payload.volume_limit_gb, payload.cache_volumes)

                # DAH-5260: the Engy cache is listed as free disk; the caches go only when the rental does not fit
                # beside them, and every removal is awaited here, before the volume is sized and docker run.
                ordered_volume_gb = payload.volume_limit_gb
                reclaimed_cache_volumes = (
                    False
                    if beside_fillers
                    else await self.reclaim_dphn_cache_for_rental(
                        ssh_client=ssh_client,
                        payload=payload,
                        default_extra=default_extra,
                        host_probe=docker_listing_probe,
                        killed_fillers=[name for name in removed_containers if name.startswith(FILLER_CONTAINER_PREFIX)],
                    )
                )
                # the reclaim changes the order only when it clamps it: a cache removal failed or timed out
                clamped_for_cache = bool(ordered_volume_gb) and payload.volume_limit_gb != ordered_volume_gb
                cleanup_changed_host = bool(
                    removal_at_ssh_connect_lost_its_channel
                    or removed_containers
                    or removed_vloopback_volumes
                    or swept_cache_volumes
                    or reclaimed_cache_volumes
                )
                # DAH-3980: a pod without its own power cap gets its GPUs' power back while its volume
                # is sized and created. Only after the cleanup (a PEARL filler must be gone before its
                # cap is lifted) and never before a bootstrap restore (minutes would age the query).
                # Two sessions fewer than alone: the create's steps open one SSH session at a time on
                # this connection, beside the discarded volume probe, so restore 6 + create 1 + probe 1
                # fit an sshd that allows 8. A create step that opens sessions side by side breaks it.
                early_gpu_power_restore = (
                    asyncio.create_task(
                        _with_own_duration(
                            self._restore_gpu_power_for_uncapped_pod(
                                ssh_client,
                                payload,
                                host_probe,
                                default_extra,
                                concurrency=POWER_LIMIT_SET_CONCURRENCY - 2,
                            ),
                            ProfilerStepName.GPU_POWER_RESTORE_PARALLEL,
                        )
                    )
                    if not (brings_own_power_cap or payload.bootstrap_restore or beside_fillers)
                    else None
                )
                if early_gpu_power_restore is not None:
                    connections.callback(early_gpu_power_restore.cancel)

                # Add profiler for docker volume creation
                profilers.append(ProfilerStep.since(ProfilerStepName.CONTAINER_CLEANING, prev_timestamp))
                prev_timestamp = now_ms()

                # Effective limits default to the backend-sent values (legacy /
                # restart-edit path); the fresh-sizing path overrides them below.
                effective_volume_limit_gb = payload.volume_limit_gb
                effective_storage_limit_gb = payload.storage_limit_gb
                local_volume_driver = None

                # Decided before the volume exists so a refusal below leaves nothing behind.
                use_encrypted_volume = _should_encrypt_local_volume(
                    local_volume or f"volume_{payload.pod_id}",
                    payload.workload_kind,
                    payload.is_sysbox,
                    payload.enable_volume_encryption,
                )
                if use_encrypted_volume:
                    current_step = "encrypted_volume_image_inspect"
                    if not await self._image_has_encrypted_volume_label(
                        ssh_client,
                        payload.docker_image,
                        host_probe=host_probe,
                    ):
                        use_encrypted_volume = False
                        volume_encryption_status = VolumeEncryptionStatus.UNSUPPORTED_IMAGE
                        await self.stream_log(
                            "Image missing lium.volume_encryption.enable=1; using plain local volume",
                            "warning",
                            log_tag,
                        )
                        logger.warning(
                            _m(
                                "Image missing volume-encryption label; falling back to plain volume",
                                extra=get_extra_info({
                                    **default_extra,
                                    "container_name": container_name,
                                    "docker_image": payload.docker_image,
                                    "image_label": _ENCRYPTED_VOLUME_IMAGE_LABEL,
                                }),
                            ),
                        )

                # A kept volume stays as it was made: a gocryptfs volume mounted plain shows the renter its
                # ciphertext and backs that up, so a recreate that cannot open it is refused instead.
                if (
                    payload.local_volume
                    and payload.enable_volume_encryption
                    and not use_encrypted_volume
                    and payload.workload_kind != WorkloadKind.FILLER
                ):
                    current_step = "encrypted_volume_check"
                    try:
                        holds_gocryptfs = await self._volume_holds_gocryptfs(
                            ssh_client, payload.local_volume, default_extra
                        )
                    except WorkspaceVolumeMissingError:
                        current_step = WORKSPACE_VOLUME_MISSING_STEP
                        raise
                    if holds_gocryptfs:
                        if payload.is_sysbox:
                            current_step = "encrypted_volume_image_unsupported"
                            raise RuntimeError(
                                "this image cannot open the pod's encrypted volume: it lacks the "
                                f"{_ENCRYPTED_VOLUME_IMAGE_LABEL}=1 label"
                            )
                        current_step = "encrypted_volume_node_unsupported"
                        raise RuntimeError("this node cannot open the pod's encrypted volume: it does not run sysbox")

                if payload.bootstrap_restore and use_encrypted_volume:
                    if _ENCRYPTED_BOOTSTRAP_RESTORE_ON_HOLD:
                        # See the constant: the pod's entrypoint would run while the restore
                        # writes under /root. Refused here, before the volume and the pod exist.
                        current_step = "bootstrap_restore_hold"
                        raise RuntimeError(
                            "an encrypted volume cannot be restored at create time yet: the "
                            "image's entrypoint keeps running while the restore writes under "
                            "/root; create the pod without --restore-backup and run "
                            "`lium bk restore` once it is up"
                        )
                    # The encrypted restore after `docker run` sends `workspace.bootstrap`; an
                    # executor image from before DAH-3274 ignores the key and refuses the target
                    # the entrypoint has already written to, so the create would fail with the
                    # pod half-built. Stop here, before the volume and the pod exist. This is a
                    # hard failure on purpose, unlike the label check above: that one downgrades
                    # because the renter's own image can never encrypt (and the status says so),
                    # while an old executor is the provider's to update — a plain-volume restore
                    # would put the backup's plaintext on a disk the renter asked to encrypt, and
                    # the old encrypted mode would hand the executor the passphrase.
                    current_step = "bootstrap_restore_probe"
                    if not await supports_bootstrap_restore(ssh_client, executor_payload.EXECUTOR_PYTHON):
                        raise RuntimeError(
                            "executor image cannot restore into an encrypted volume at create time "
                            "(no workspace.bootstrap); the provider must update the executor image"
                        )
                    # Same reason, same place: the runner and its engine binary are checked
                    # again inside _run_bootstrap_restore, but by then the pod is built.
                    if not await supports_storage_operation(
                        ssh_client, payload.bootstrap_restore.backup_engine
                    ):
                        raise RuntimeError(
                            "executor does not support bootstrap restore engine "
                            f"{payload.bootstrap_restore.backup_engine}; the provider must update "
                            "the executor image"
                        )
                if not local_volume:
                    # DAH-3240: one round trip for the host facts the sizing and the create need
                    # (a failed probe → None → the per-command path below).
                    volume_probe: VolumeHostProbe | None = None
                    locked_df_avail_bytes: int | None = None
                    locked_df_error: Exception | None = None
                    if measures_host:
                        # a copy (its pod maybe deleted meanwhile) takes disk this sizing would otherwise
                        # grant: size on df measured under the flatten lock, never on a probe that may
                        # predate the copy; after the early probe's channel closed (MaxSessions=1)
                        if early_volume_probe is not None and not early_volume_probe.cancelled():
                            await early_volume_probe
                        current_step = "flatten_wait"
                        try:
                            locked_df_avail_bytes = await wait_for_node_flatten(ssh_client)
                        except FlattenMeasureFailed as exc:
                            # lock held and mark written: the sizing's measurement-failure fallback;
                            # a lock or mark failure propagates and stops the create
                            locked_df_error = exc
                    # probe only when something reads it: the host-measuring sizing (df) or a limited
                    # volume's plugin install (root dir + plugin state); an unlimited volume on a
                    # passthrough contract needs neither, so it pays for no command
                    if wants_volume_probe:
                        current_step = "volume_host_probe"
                        if (
                            early_volume_probe is not None
                            and image_present
                            and not cleanup_changed_host
                        ):
                            volume_probe, early_volume_probe_step = await early_volume_probe
                            profilers.append(early_volume_probe_step)
                        else:
                            # a discarded early probe ends (it is bounded) before the next one opens a
                            # channel (MaxSessions=1), and stops the create as the probe itself would
                            if early_volume_probe is not None and not early_volume_probe.cancelled():
                                await early_volume_probe
                            volume_probe = await self.probe_volume_host(
                                ssh_client,
                                with_df=measures_host,
                                log_extra=default_extra,
                            )

                    flatten_copy: int | None = None
                    preallocates_beside_uncapped_container = payload.storage_limit_gb is None and bool(payload.volume_limit_gb)
                    if (
                        (measures_host or preallocates_beside_uncapped_container)
                        and payload.is_sysbox
                        and payload.workload_kind == WorkloadKind.CUSTOMER_RENTAL
                        # a full node's grant can take the whole disk; a split pod's share leaves the rest
                        and payload.disk_share is not None
                        and payload.disk_share >= 1.0
                    ):
                        flatten_copy = await _flatten_sizing_budget(
                            ssh_client, payload.docker_image, container_name, image_facts, is_custom_build=is_custom_build
                        )

                    # resolve effective sizing, then create docker volume
                    current_step = "volume_sizing"
                    sizing = await self.resolve_volume_sizing(
                        ssh_client=ssh_client,
                        payload=payload,
                        log_tag=log_tag,
                        log_extra=default_extra,
                        host_probe=volume_probe,
                        locked_df_avail_bytes=locked_df_avail_bytes,
                        locked_df_error=locked_df_error,
                        flatten_copy_bytes=flatten_copy,
                    )
                    effective_volume_limit_gb = sizing.volume_limit_gb
                    effective_storage_limit_gb = sizing.storage_limit_gb
                    # only when a cache removal failed (the reclaim clamped the volume): checked on the final size,
                    # within 5% of the order it is created, below it the create fails. The fresh sizing alone
                    # often shrinks a customer volume below 95% with no cache on the node, as it always has.
                    if (
                        clamped_for_cache
                        and effective_volume_limit_gb is not None
                        and effective_volume_limit_gb < ordered_volume_gb * RENTAL_VOLUME_MIN_SHARE_OF_ORDER
                    ):
                        current_step = RENTAL_DISK_SHORT_STEP
                        raise RuntimeError(
                            f"Not enough free disk for the ordered volume: {effective_volume_limit_gb} GB sized "
                            f"of {ordered_volume_gb} GB ordered"
                        )

                    current_step = "volume_creation"
                    local_volume = f"volume_{payload.pod_id}"
                    # DAH-2265 Plan 3: only full-node rentals (disk_share >= 1.0) get a
                    # sparse loopback volume. A full-node pod is sole-tenant, so there is
                    # nothing to overcommit against; partial (< 1.0) and legacy (None)
                    # rentals must stay preallocated to keep the DAH-2183 fresh-sizing
                    # math (df_avail + existing declared sizes) balanced.
                    # DAH-7683: and only beside a capped container disk. Beside an uncapped one the volume and
                    # the container together can take the host disk to zero: the loop device loses writes,
                    # Docker stops and the pod cannot start again. A preallocated volume holds its space.
                    sparse_volume = rental_volume_is_sparse(payload.disk_share, effective_storage_limit_gb)
                    local_volume_driver = await self.create_local_volume(
                        ssh_client=ssh_client,
                        docker_client=docker_client,
                        local_volume=local_volume,
                        log_tag=log_tag,
                        log_text=f"Creating docker volume {local_volume}",
                        log_extra=default_extra,
                        limit=effective_volume_limit_gb,
                        sparse=sparse_volume,
                        host_probe=volume_probe,
                        labels=FILLER_VOLUME_LABELS if payload.workload_kind == WorkloadKind.FILLER else None,
                        folder_volume_without_loop_plugin=effective_storage_limit_gb is None,
                    )
                    if local_volume_driver is None:
                        effective_volume_limit_gb = None
                    created_local_volume = True

                    # DAH-1524: profile local volume sizing + creation on its own;
                    # otherwise this SSH-bound time hides inside the broad
                    # "container creation" bucket and looks like `docker run`.
                    profilers.append(ProfilerStep.since(ProfilerStepName.DOCKER_VOLUME_CREATION, prev_timestamp))
                    prev_timestamp = now_ms()

                external_volume_name = None
                if payload.bootstrap_restore and not use_encrypted_volume:
                    # A plain volume is restored before the container exists: the data is in
                    # place when the image's entrypoint starts. An encrypted volume cannot be:
                    # its plaintext exists only behind the gocryptfs mount inside the running
                    # pod, so that restore runs after setup_encrypted_local_volume below —
                    # through the pod's own mount, never with the passphrase (DAH-3274). That
                    # path is on hold (_ENCRYPTED_BOOTSTRAP_RESTORE_ON_HOLD): the preflight
                    # refused the create before this point.
                    current_step = "bootstrap_restore"
                    await self._run_bootstrap_restore(
                        ssh_client=ssh_client,
                        executor_info=executor_info,
                        payload=payload,
                        restore=payload.bootstrap_restore,
                        local_volume=local_volume,
                        local_volume_path=local_volume_path,
                        encrypted=False,
                    )
                # a fresh rental fails before its container exists rather than start without what it asked for
                is_fresh_create = not payload.local_volume
                if external_volume_info:
                    if is_fresh_create:

                        async def remove_volumes_unless_pod_is_up() -> None:
                            # whatever step fails from here on: a failed rental's delete never reaches this node, so
                            # nothing later removes the Volume, its plugin and the plugin's 20 GB cache disk. An edit
                            # keeps its pod, whose own delete removes them.
                            if edit_swap.replacement_is_up or not inflight_creates.is_only_create(payload.pod_id):
                                return
                            await self._remove_host_volumes_of_refused_create(
                                ssh_client,
                                default_extra,
                                local_volume=local_volume if created_local_volume else None,
                                external_volume_name=external_volume_info.name,
                            )

                        connections.push_async_callback(remove_volumes_unless_pod_is_up)
                    current_step = "external_volume_creation"
                    sysbox_subuid_base: int | None = None
                    if payload.is_sysbox:
                        sysbox_subuid_base = await self.resolve_sysbox_subuid_base(
                            ssh_client=ssh_client, log_extra=default_extra
                        )
                    success, msg = await self.create_s3fs_volume(
                        ssh_client=ssh_client,
                        log_extra=default_extra,
                        volume_info=external_volume_info,
                        log_tag=log_tag,
                        sysbox_subuid_base=sysbox_subuid_base,
                    )
                    if success:
                        # Add profiler for docker volume creation
                        profilers.append(ProfilerStep.since(ProfilerStepName.DOCKER_VOLUME_CREATION, prev_timestamp))
                        prev_timestamp = now_ms()
                        external_volume_name = external_volume_info.name
                        if payload.is_sysbox and sysbox_subuid_base is None:
                            if is_fresh_create:
                                current_step = "external_volume_sysbox_owner"
                                raise RequestedCapabilityUnavailable(
                                    "This node cannot run the pod with its Volume attached (its sysbox uid range "
                                    "cannot own the Volume); rent another node"
                                )
                            # Decided only once the volume is really attached: runc
                            # keeps /mnt writable, sysbox without the base does not.
                            payload.is_sysbox = False
                            warnings.append(ContainerWarningCode.DockerInDockerDisabled)
                            await self.stream_log(
                                "Sysbox disabled: cannot align S3 volume owner with the executor's sysbox uid range",
                                "warning",
                                log_tag,
                            )
                    elif is_fresh_create:
                        raise RequestedCapabilityUnavailable(
                            "The attached Volume could not be mounted on this node; rent again or another node"
                        )
                    else:
                        warnings.append(ContainerWarningCode.ExternalVolumeFailed)
                        profilers.append(ProfilerStep.since(ProfilerStepName.DOCKER_VOLUME_CREATION_FAILED, prev_timestamp))
                        await self.stream_log("S3 volume setup failed", "error", log_tag)

                # DAH-5301: a reboot re-creates the pod; while its old container is parked and stopped,
                # reset a pod GPU that hung. Best-effort: the reboot goes on as before whatever happens.
                if edit_swap.parked_name and payload.gpu_uuids and not executor_info.tdx_quote:
                    hung_gpu_warning = await self._reset_hung_gpus_before_run(ssh_client, payload, default_extra)
                    if hung_gpu_warning is not None:
                        warnings.append(hung_gpu_warning)

                # GPU options. --gpus injects userspace libs (libnvidia-ml.so, nvidia-smi);
                # explicit --device entries persist the device cgroup across systemd
                # daemon-reload (cgroup v2 + systemd cgroup driver wipe the transient
                # nvidia hook program; HostConfig.Devices is reapplied by Docker).
                current_step = "gpu_flags"
                gpu_config = await build_gpu_docker_config_for_executor(
                    ssh_client,
                    payload.gpu_uuids,
                    executor_id=payload.executor_id,
                    default_extra=default_extra,
                    host_probe=host_probe,
                    whole_host=payload.whole_host,
                )

                if payload.cluster_membership is not None:
                    current_step = "cluster_overlay_port"
                    await self._assert_cluster_overlay_port_free(ssh_client, default_extra)

                # DAH-2356: cap GPU power for the Lium PEARL filler (only PEARL carries
                # gpu_power_limits). Fail-closed: apply undoes any partial work on failure, and the
                # raise records this create FAILED (12h backoff) — never run the miner uncapped.
                if payload.workload_kind == WorkloadKind.FILLER and payload.gpu_power_limits:
                    current_step = "gpu_power_cap"
                    cap_result = await apply_filler_gpu_power_limits(
                        ssh_client,
                        payload.gpu_power_limits,
                        self.redis_service,
                        payload.pod_id,
                        payload.executor_id,
                        log_extra=default_extra,
                    )
                    if cap_result is not GpuPowerCapResult.APPLIED:
                        # The backend bans the node only on gpu_power_cap_refused: our own Redis or SSH error
                        # keeps gpu_power_cap, which no backend bans on (old or new).
                        if cap_result is GpuPowerCapResult.HOST_REFUSED:
                            current_step = "gpu_power_cap_refused"
                        raise RuntimeError("GPU power cap could not be applied; refusing to start PEARL filler uncapped")
                else:
                    if early_gpu_power_restore is not None:
                        _, early_gpu_power_restore_step = await early_gpu_power_restore
                        profilers.append(early_gpu_power_restore_step)
                    # Again right before docker run, where main restores power: since the early
                    # restore a filler create may have capped these GPUs (its Redis records) or the
                    # host may have lowered a limit with no record (the live floor raise).
                    if not beside_fillers:
                        await self._wait_for_exiting_fillers_gone(ssh_client, default_extra)
                        current_step = "gpu_power_restore"  # the host's nvidia-smi, unless the state error below
                        try:
                            await self._restore_gpu_power_for_uncapped_pod(
                                ssh_client,
                                payload,
                                host_probe,
                                default_extra,
                                record_rental_start=payload.workload_kind == WorkloadKind.CUSTOMER_RENTAL,
                                executor_info=executor_info,
                            )
                        except GpuPowerRestoreStateError:
                            current_step = "gpu_power_restore_state"  # our Redis, not the host's fault
                            raise

                # DAH-1524: build_gpu_flags issues 2-3 serial SSH probes (proc minor
                # map, shared nodes, and a slow nvidia-smi -q -x fallback). Profile it
                # apart from the docker run so a slow probe doesn't read as a slow run.
                profilers.append(ProfilerStep.since(ProfilerStepName.GPU_DEVICE_PROBE, prev_timestamp))
                prev_timestamp = now_ms()

                # CPU and memory restriction flags
                # --cpus flag isn't working inside cvm. skip to use it when tdx_quote is present
                # TODO: remove this when cvm is fixed
                in_cvm = bool(executor_info.tdx_quote)
                cpu_count = None if in_cvm else payload.cpu_count

                quote_socket = False
                if _wants_quote_socket(payload, in_cvm=in_cvm):
                    current_step = "cvm_quote_broker"
                    quote_socket = await self._ensure_pod_quote_socket(
                        docker_client=docker_client,
                        ssh_client=ssh_client,
                        default_extra=default_extra,
                        log_tag=log_tag,
                    )
                    # the broker cold start (image pull, socket wait) must not read as port-check wait
                    prev_timestamp = now_ms()
                image_command_fallback: tuple[str, ...] = ()
                if not build_container_command_argv(custom_options.startup_commands) and not (
                    custom_options.entrypoint and custom_options.entrypoint.strip()
                ):
                    try:
                        image_command_fallback = keep_alive_command_for(
                            *await docker_client.image_default_command(image=payload.docker_image)
                        )
                    except Exception as exc:
                        logger.warning(
                            _m(
                                "Could not read the image's default command; keeping it",
                                extra=get_extra_info({**default_extra, "error": str(exc)}),
                            )
                        )
                    if image_command_fallback:
                        logger.info(
                            _m(
                                "Image's default command exits at start; running sleep infinity",
                                extra=get_extra_info(default_extra),
                            )
                        )
                if local_volume and not created_local_volume:
                    # restart/edit reuses the workspace volume: checked for every pod before the run spec binds its name
                    current_step = "docker_data_volume_driver"
                    try:
                        reused_driver = await self._driver_of_reused_volume(ssh_client, local_volume)
                    except WorkspaceVolumeMissingError:
                        current_step = WORKSPACE_VOLUME_MISSING_STEP
                        raise
                    if payload.is_sysbox and effective_storage_limit_gb:
                        # inner Docker goes on the same loopback plugin, read from the volume itself
                        if reused_driver and _is_vloopback_driver(reused_driver):
                            local_volume_driver = reused_driver
                        else:
                            logger.warning(
                                _m(
                                    "Reused volume is not on a loopback plugin; sysbox /var/lib/docker stays uncapped",
                                    extra=get_extra_info(
                                        {**default_extra, "local_volume": local_volume, "driver": reused_driver}
                                    ),
                                )
                            )
                # host_pid_max was read and validated fail-closed before any host side-effect above
                # (review finding on PR #1531); here it only sizes the container's pids.max.
                run_spec = self._build_rental_container_run_spec(
                    payload=payload,
                    container_name=container_name,
                    custom_options=custom_options,
                    port_maps=port_maps,
                    local_volume=local_volume,
                    local_volume_path=local_volume_path,
                    encrypted_local_volume=use_encrypted_volume,
                    external_volume_name=external_volume_name,
                    gpu_devices=gpu_config,
                    effective_storage_limit_gb=effective_storage_limit_gb,
                    cpu_count=cpu_count,
                    host_pid_max=host_pid_max,
                    host_ram_kib=host_ram_kib,
                    gpu_share=rental_gpu_share,
                    quote_socket=quote_socket,
                    image_command_fallback=image_command_fallback,
                    docker_data_volume_driver=local_volume_driver,
                    # the validator's own probe pod lives for one check: a host stop that cuts its teardown short
                    # must not bring it back at boot beside the filler on the same GPUs
                    restart_policy=None if synthetic_probe else "unless-stopped",
                )
                if edit_swap.keeps_layer:
                    run_spec.create_token = edit_swap.create_token
                    run_spec.keep_layer = KeptLayer(edit_swap.layer, edit_swap.park_again)
                    # the layer keeps its own limit whatever this request says; the reply adds inner Docker's share to it
                    kept_limit = edit_swap.disk_limit_gb
                    docker_data_gb = (effective_storage_limit_gb or 0) - (run_spec.storage_limit_gb or 0)
                    effective_storage_limit_gb = kept_limit and math.ceil(kept_limit + docker_data_gb)
                    run_spec.storage_limit_gb = kept_limit
                # shortcut: a pod with a variable `sh` cannot hold (`discovery.type`) starts as before, since dash would
                # drop it; needs a small static waiter if such a pod ever keeps its start command on the volume
                if use_encrypted_volume and all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) for key in run_spec.environment):
                    start = " ".join((run_spec.entrypoint or "", *run_spec.command))
                    if wait := _start_after_mount(local_volume_path, start):
                        current_step = "encrypted_volume_image_inspect"
                        entrypoint = (run_spec.entrypoint,) if run_spec.entrypoint else (
                            await docker_client.image_default_command(image=payload.docker_image)
                        )[0]
                        run_spec.entrypoint = (*wait, *entrypoint)

                logger.info(
                    _m(
                        "Creating docker container with SDK",
                        extra=get_extra_info({**default_extra, "container_name": container_name}),
                    )
                )

                # DAH-2018/DAH-2272: force-remove any backend health_check_* /
                # validator port-test container immediately before `docker run`.
                # The early check in miner_service runs before the image pull, but
                # the backend's RentalVerificationCheck can spin up a health_check
                # container during the pull window and grab a host port from the
                # same verified-port pool the rental allocated. Reuse the open
                # ssh_client so we don't pay for a second connect (and don't widen
                # the TOCTOU gap). No wait — the rental takes priority; the
                # port-allocated retry loop + `docker rm -fv` are the backstop for
                # any residual race. DAH-3980: the listing comes from the pre-run host probe
                # (saves its own 2 round trips), unless a removal withdrew the probe's listings.
                current_step = "port_check_wait"
                probed_port_check_names = (
                    docker_listing_probe.port_check_container_names if docker_listing_probe is not None else None
                )
                port_check_removed, wait_msg = await self.wait_for_port_check_containers(
                    executor_info=executor_info,
                    miner_hotkey=payload.miner_hotkey,
                    keypair=keypair,
                    private_key=private_key,
                    ssh_client=ssh_client,
                    probed_container_names=probed_port_check_names,
                    is_filler_create=payload.workload_kind == WorkloadKind.FILLER,
                )
                logger.info(
                    _m(
                        f"Port check container pre-run wait result: {wait_msg}",
                        extra=get_extra_info({**default_extra, "removed": port_check_removed}),
                    )
                )

                # DAH-1524/DAH-2272: keep the pre-run port-check step out of the
                # docker-run measurement. It no longer blocks (force-remove only),
                # but the SSH round-trip is still not docker-run time.
                profilers.append(ProfilerStep.since(ProfilerStepName.PORT_CHECK_WAIT, prev_timestamp))
                prev_timestamp = now_ms()

                container_id = None
                try:
                    # DAH-4663 (review): inside the failed-create cleanup, so a GPU it cannot reset refuses the create
                    # without leaving its new volume or build artifacts behind
                    if not beside_fillers:  # the probe shares its GPUs with a running PEARL, whose clock lock stays
                        current_step = "gpu_clock_reset"
                        await self._reset_leftover_clock_locks_before_create(ssh_client, payload, default_extra)
                    current_step = "gpu_clock_cap"
                    await self._lock_clocks_of_uncapped_filler_gpus(ssh_client, payload)
                    current_step = "docker_run"
                    # DAH-2728: last look before the host ports get bound.
                    await self._abort_if_cancelled_by_delete(ssh_client, payload, default_extra, settle_early_probes)
                    await self.stream_log("Creating docker container", "success", log_tag)
                    # No await between this check and the hand-off to the Docker thread, which checks
                    # again right before the create: a customer create may register while the run
                    # waits for a thread.
                    _refuse_filler_during_customer_create(payload)
                    with inflight_creates.removes_own_container(payload.pod_id, executor_key(payload)):
                        container_id = await self._run_rental_docker_create_with_port_retry(
                            docker_client=docker_client,
                            ssh_client=ssh_client,
                            run_spec=run_spec,
                            container_name=container_name,
                            default_extra=default_extra,
                            local_volume=local_volume,
                            log_tag=log_tag,
                            port_maps=port_maps,
                            spare_port_pairs=_spare_port_pairs(payload.available_ports, port_maps),
                            pod_id=payload.pod_id,
                            connect_own_ssh=connect_own_ssh,
                            executor_apply=executor_apply,
                            synthetic_probe=synthetic_probe,
                            # a filler removes no probe, so it has no live re-removal to run on a bind refusal
                            remove_port_checks_listed_live=(
                                None
                                if probed_port_check_names is None or payload.workload_kind == WorkloadKind.FILLER
                                else lambda: self.wait_for_port_check_containers(
                                    executor_info=executor_info,
                                    miner_hotkey=payload.miner_hotkey,
                                    keypair=keypair,
                                    private_key=private_key,
                                    ssh_client=ssh_client,
                                )
                            ),
                            # fillers keep no RepoDigests on a flattened copy, so their image check would be skipped
                            flatten_reserved_bytes=(
                                _flatten_reserved_bytes(
                                    effective_storage_limit_gb, effective_volume_limit_gb, payload.disk_share
                                )
                                if payload.workload_kind == WorkloadKind.CUSTOMER_RENTAL and not edit_swap.keeps_layer
                                else None
                            ),
                            before_flatten_retry=lambda: self._abort_if_cancelled_by_delete(
                                ssh_client, payload, default_extra, settle_early_probes
                            ),
                            flatten_beside_other_create=lambda: customer_creates.others_running(payload),
                        )
                    edit_swap.replacement_id = container_id
                    # the run waited for dockerd's outcome, which a delete may have overtaken: the handler
                    # below removes the container and its volume
                    await self._abort_if_cancelled_by_delete(ssh_client, payload, default_extra, settle_early_probes)
                    # A customer create that ran while the daemon created this container may have
                    # swept the host before it was listed: remove it by its ID (handler below).
                    _refuse_filler_during_customer_create(payload)
                    if jupyter_port_map:
                        # a port collision may have moved the Jupyter mapping: the URL below
                        # and the answer to the backend read the port the pod really got
                        moved = self._find_mapping_by_docker_port(port_maps, jupyter_port_map[0])
                        if moved is not None:
                            jupyter_port_map = (moved[0], moved[2])

                    container_created = True
                    logger.info("Container creation step finished")

                    # DAH-1524: isolate the bare `docker run` (dominated by the NVIDIA
                    # --gpus prestart hook, +sysbox/storage-opt) from the post-run
                    # running-state poll below.
                    profilers.append(ProfilerStep.since(ProfilerStepName.DOCKER_RUN, prev_timestamp))
                    prev_timestamp = now_ms()

                    # check if the container is running correctly
                    current_step = "container_health_check"
                    try:
                        container_running = await self.check_container_running(
                            ssh_client,
                            container_name,
                            remove_every_filler=removes_every_filler,
                            default_extra=default_extra,
                        )
                    except _FillerRestoreStateUnavailable:
                        current_step = "gpu_power_restore_state"
                        raise
                    except _FillerPowerRestoreFailed:
                        current_step = "gpu_power_restore"  # the host's nvidia-smi, as in the pre-run restore
                        raise
                    except _FillerBesideCustomerContainer:
                        # the sweep's own rm and listing, failed after `docker run`: the backend counts this
                        # step as the node's failure (creation-failure run), as it does before it
                        current_step = "container_cleanup"
                        raise
                    if not container_running:
                        # Capture the failure reason and check whether it points to our
                        # --device flags (DAH-1987). State.Error covers cgroup / device
                        # failures; logs --tail covers entrypoint failures.
                        failure_reason = ""
                        try:
                            container_name_quoted = shlex.quote(container_name)
                            inspect = await ssh_client.run(
                                f"/usr/bin/docker inspect -f '{{{{.State.Error}}}}' {container_name_quoted}"
                            )
                            logs_tail = await ssh_client.run(
                                f"/usr/bin/docker logs --tail 50 {container_name_quoted} 2>&1 || true"
                            )
                            failure_reason = (inspect.stdout or "") + "\n" + (logs_tail.stdout or "")
                        except Exception:
                            failure_reason = "(failure_reason capture failed)"

                        nvidia_signal = any(
                            marker in failure_reason.lower()
                            for marker in ("/dev/nvidia", "device cgroup", "no such device", "operation not permitted")
                        )
                        log_extra = get_extra_info({
                            **default_extra,
                            "container_name": container_name,
                            "gpu_device_mounts": [
                                device.path_on_host for device in gpu_config.device_mounts
                            ],
                            "gpu_device_request_ids": [
                                list(device_request.device_ids)
                                for device_request in gpu_config.device_requests
                            ],
                            "failure_reason": failure_reason[:2000],
                        })
                        if nvidia_signal:
                            logger.error(_m(
                                "docker run failed with NVIDIA-device-related error — "
                                "possible regression from GPU device configuration",
                                extra=log_extra,
                            ))
                        else:
                            logger.error(_m("docker run failed", extra=log_extra))

                        raise Exception("Run docker run command but container is not running")
                except Exception as docker_run_error:
                    edit_swap.name_held_by_other = isinstance(docker_run_error, _SameNameContainerKept)
                    container_missing = await self.cleanup_failed_container_creation(
                        ssh_client=ssh_client,
                        default_extra=default_extra,
                        container_name=container_name,
                        volume_name=local_volume,
                        remove_volume=created_local_volume,
                        container_id=container_id or created_container_id(docker_run_error),
                        pod_id=payload.pod_id,
                        # a pre-start guard refusal comes before this create made any container: one by the pod's
                        # name is a re-sent create's running pod, never removed
                        # with a kept layer the undo removes it
                        keep_container=edit_swap.keeps_layer
                        or isinstance(
                            docker_run_error, (_SameNameContainerKept, RentalEgressGuardRefused, _RentalEgressRulesMissing)
                        ),
                    )
                    container_vanished = container_created and container_missing
                    # DAH-2211: inline cleanup of custom-build artifacts on docker_run failure; named by pod, so
                    # left to another live create of the same pod (F-78)
                    if is_custom_build and inflight_creates.is_only_create(payload.pod_id):
                        await self._cleanup_custom_build_artifacts(
                            ssh_client=ssh_client,
                            pod_id=payload.pod_id,
                            default_extra=default_extra,
                        )
                    if isinstance(
                        docker_run_error, (_FillerRefusedForCustomerCreate, _CreateCancelledByDelete)
                    ) or _is_filler_create_beside_customer_create(payload):
                        # DAH-2356: the PEARL cap applied above must not stay on the GPUs the customer
                        # is about to get; lifted only after the container is removed.
                        await restore_filler_pod_gpu_power_limits(
                            ssh_client, self.redis_service, payload.pod_id, log_extra=default_extra
                        )
                        with _best_effort_delete_step(_BoundLog(default_extra), "reset_filler_gpu_clocks"):
                            await reset_pod_clock_locks(
                                SSHCommandRunner(ssh_client, max_retries=0), self.redis_service, payload.pod_id,
                                payload.miner_hotkey, payload.executor_id,
                            )
                        # A run that failed because the customer's sweep removed the container (create
                        # lock lapsed), before its start or before the running-state check, is that
                        # refusal, not a filler fault: not ContainerVanished, counted against the host.
                        container_vanished = False
                        if not isinstance(docker_run_error, _FillerRefusedBesideUnlistedPod):
                            _refuse_filler_during_customer_create(payload)
                    raise

                # Add profiler for the post-run container running-state poll
                profilers.append(ProfilerStep.since(ProfilerStepName.CONTAINER_RUNNING_CHECK, prev_timestamp))
                prev_timestamp = now_ms()

                logger.info(
                    _m(
                        "Created Docker Container",
                        extra=get_extra_info({**default_extra, "container_name": container_name}),
                    ),
                )

                await self.stream_log("Created Docker Container", "success", log_tag)

                # the keys ride in the encrypted volume setup exec, unless a restore must write
                # /root between the mount and the keys
                keys_in_volume_setup = use_encrypted_volume and not payload.bootstrap_restore
                # DAH-6634: an Engy filler gets no key, no sshd bootstrap and no host key of ours; its image starts
                # its own sshd. A renter of the same image is a rental and gets all three.
                gets_no_key_and_no_sshd_of_ours = (
                    settings.ENGY_FILLER_NO_KEYS_NO_SSHD_ENABLED
                    and payload.workload_kind == WorkloadKind.FILLER
                    and image_repository(payload.docker_image) in NO_EXEC_FILLER_IMAGE_REPOSITORIES
                )
                keys_write_failure: AuthorizedKeysWriteFailed | None = None
                try:
                    if use_encrypted_volume:
                        current_step = "encrypted_volume_setup"
                        try:
                            await self.setup_encrypted_local_volume(
                                ssh_client=ssh_client,
                                container_name=container_name,
                                plaintext_path=local_volume_path,
                                volume_name=local_volume,
                                pod_id=payload.pod_id,
                                log_tag=log_tag,
                                log_extra=default_extra,
                                # a volume the backend handed back (a reboot) was initialised when it was made: if
                                # its gocryptfs.conf is gone, docker run just made it empty, and initialising it
                                # would hand the renter a clean disk as a successful reboot
                                allow_init=created_local_volume,
                                authorized_keys=payload.user_public_keys if keys_in_volume_setup else (),
                                setup_model_cache=created_local_volume,
                            )
                            # docker run's start is the validator's own: its entrypoint's files up to here are startup
                            await _record_validator_start(ssh_client, container_name)
                        except AuthorizedKeysWriteFailed as exc:
                            # the mount is up: fail at add_public_keys below, as a separate keys exec did
                            keys_write_failure = exc
                        except VolumeSetupExecFailed as setup_exc:
                            # An image whose command exits at start breaks the setup exec itself ("OCI runtime
                            # exec failed", prod 3 Nov): name the exiting image as the keys step does. The keys
                            # ride in this exec, and the backend tells the renter only at add_public_keys.
                            explained = await _explain_add_public_keys_failure(
                                docker_client,
                                container_name=container_name,
                                image=payload.docker_image,
                                cause=setup_exc,
                                log_extra=default_extra,
                            )
                            if explained is setup_exc:
                                raise
                            if isinstance(explained, ImageExitedDuringKeyInjection):
                                current_step = "add_public_keys"
                            await _attach_filler_log_tail(
                                explained,
                                docker_client,
                                container_name=container_name,
                                workload_kind=payload.workload_kind,
                                environment=custom_options.environment,
                                log_extra=default_extra,
                            )
                            raise explained from setup_exc
                        volume_encryption_status = VolumeEncryptionStatus.ENABLED
                        profilers.append(ProfilerStep.since(ProfilerStepName.ENCRYPTED_VOLUME_SETUP, prev_timestamp))
                        prev_timestamp = now_ms()

                        if payload.bootstrap_restore:
                            # Reached only once _ENCRYPTED_BOOTSTRAP_RESTORE_ON_HOLD is gone: the
                            # preflight above refuses an encrypted create-time restore today.
                            # DAH-3274: restore into the mounted plaintext through the pod's own
                            # gocryptfs (the executor nsenters the pod's user namespace, as the
                            # online `lium restore` does). The passphrase stays in the
                            # validator→pod channel; the executor never sees it. Runs before the
                            # key injection below: the entrypoint may already have written to the
                            # fresh mount, but the restore comes first, so it cannot erase the
                            # keys the injection puts under /root.
                            current_step = "bootstrap_restore"
                            container_q = shlex.quote(container_name)
                            # A backup may hold real cache dirs from before this feature. Remove our
                            # links first so the restore writes them encrypted, then re-link only
                            # paths the restore left absent or empty.
                            await self._remove_model_cache_links(
                                ssh_client=ssh_client,
                                container_q=container_q,
                                plaintext_path=local_volume_path,
                                log_tag=log_tag,
                                log_extra=default_extra,
                            )
                            await self._run_bootstrap_restore(
                                ssh_client=ssh_client,
                                executor_info=executor_info,
                                payload=payload,
                                restore=payload.bootstrap_restore,
                                local_volume=local_volume,
                                local_volume_path=local_volume_path,
                                encrypted=True,
                                container_name=container_name,
                            )
                            if created_local_volume:
                                await self._setup_model_cache_passthrough(
                                    ssh_client=ssh_client,
                                    container_q=container_q,
                                    plaintext_path=local_volume_path,
                                    log_tag=log_tag,
                                    log_extra=default_extra,
                                )

                    if not use_encrypted_volume and local_volume and payload.bootstrap_restore:
                        # A plain restore runs before the container exists, so the executor cannot
                        # strip a backed-up link: remove it here, in the pod it now names.
                        await self._remove_model_cache_links(
                            ssh_client=ssh_client,
                            container_q=shlex.quote(container_name),
                            plaintext_path=local_volume_path,
                            log_tag=log_tag,
                            log_extra=default_extra,
                        )

                    # DAH-2341: inject the customer's public keys before the sshd
                    # bootstrap. The keys are plain data (mkdir + append) with no
                    # dependency on a running sshd, and the bootstrap may now spend
                    # a grace period waiting for an image-provided sshd — whichever
                    # sshd comes up first must already find the keys in place.
                    current_step = "add_public_keys"
                    try:
                        if keys_write_failure:
                            raise keys_write_failure
                        if not keys_in_volume_setup and not gets_no_key_and_no_sshd_of_ours:
                            await self.add_ssh_public_keys_with_rental_docker(
                                docker_client=docker_client,
                                container_name=container_name,
                                public_keys=payload.user_public_keys,
                                log_tag=log_tag,
                                log_extra=default_extra,
                            )
                    except Exception as keys_exc:
                        # DAH-3678: name the exiting image (DAH-2624) whatever form the exec
                        # failure took; the step and the cleanup below stay as they are.
                        explained = await _explain_add_public_keys_failure(
                            docker_client,
                            container_name=container_name,
                            image=payload.docker_image,
                            cause=keys_exc,
                            log_extra=default_extra,
                        )
                        if explained is keys_exc:
                            raise
                        await _attach_filler_log_tail(
                            explained,
                            docker_client,
                            container_name=container_name,
                            workload_kind=payload.workload_kind,
                            environment=custom_options.environment,
                            log_extra=default_extra,
                        )
                        raise explained from keys_exc

                    # a bootstrap that failed without a kill goes on (inherited soft failure); the final
                    # State check fails the create under this step if the container has stopped since
                    soft_failed_step: str | None = None
                    current_step = "ssh_bootstrap"
                    if gets_no_key_and_no_sshd_of_ours:
                        pass
                    elif image_manages_services:
                        # DAH-2265: the default image / cached template ships and
                        # starts sshd itself (its start.sh runs `service ssh start`
                        # unconditionally). Skip the validator's sshd bootstrap
                        # entirely. The public-key injection above already created
                        # ~/.ssh (mkdir -p /root/.ssh in the authorized_keys exec spec),
                        # so the skip path needs nothing further here.
                        # Note: gated on image_manages_services, not payload.ships_sshd
                        # alone — a renter startup_commands/entrypoint override replaces
                        # the CMD/ENTRYPOINT that runs start.sh, so the image would not
                        # start sshd and we must fall through to the bootstrap below.
                        logger.info(
                            _m(
                                "Skipping SSH-server bootstrap; template ships sshd",
                                extra=get_extra_info({**default_extra, "container_name": container_name}),
                            )
                        )
                        # runs beside the remaining steps (median 1.4 s); awaited before the reply
                        vulkan_icd = asyncio.create_task(
                            self.register_vulkan_icd_with_rental_docker(
                                docker_client, container_name=container_name, log_extra=default_extra
                            )
                        )
                    elif not await self.install_open_ssh_server_and_start_ssh_service_with_rental_docker(
                        docker_client=docker_client,
                        container_name=container_name,
                        log_tag=log_tag,
                        log_extra=default_extra,
                        raise_if_container_gone=True,
                        sshd_verdict_key=(
                            sshd_bootstrap_failed_key(payload.miner_hotkey, payload.executor_id)
                            if payload.workload_kind == WorkloadKind.FILLER
                            else None
                        ),
                        sshd_failed_stamp=sshd_bootstrap_failed_stamp(payload.docker_image, bool(payload.is_sysbox)),
                        ssh_client=ssh_client,
                    ):
                        soft_failed_step = current_step
                    if soft_failed_step is None and not gets_no_key_and_no_sshd_of_ours:
                        await self.install_pod_ssh_host_key(
                            ssh_client,
                            docker_client=docker_client,
                            container_name=container_name,
                            pod_id=payload.pod_id,
                            log_extra=default_extra,
                        )

                    jupyter_url = None
                    if payload.enable_jupyter and jupyter_port_map:
                        current_step = "jupyter_setup"
                        if image_managed_jupyter:
                            # DAH-2265: the image's start.sh already launched Jupyter from
                            # the JUPYTER_PASSWORD forwarded at `docker run` above, and
                            # serves it as that token. Don't run run_jupyter; just build
                            # the URL from the same token.
                            jupyter_token = image_jupyter_token
                        else:
                            jupyter_token = secrets.token_hex(16)
                            try:
                                await self.run_jupyter(
                                    ssh_client=ssh_client,
                                    container_name=container_name,
                                    jupyter_token=jupyter_token,
                                    jupyter_port=jupyter_port_map[0],
                                    log_tag=log_tag,
                                    log_extra=default_extra,
                                    local_volume=local_volume,
                                    local_volume_path=local_volume_path,
                                    encrypted_local_volume=use_encrypted_volume,
                                )
                            except Exception as jupyter_exc:
                                # run_jupyter's shell `docker exec` fails with a plain error when the
                                # container is gone: read the State before cleanup removes it. Docker's
                                # text ("is not running") stays out of a kill's detail: the backend reads
                                # it as the renter's image exiting (creation_failure_run.NOT_THE_HOSTS_MARKERS).
                                logger.warning(
                                    _m(
                                        "Jupyter setup failed",
                                        extra=get_extra_info({
                                            **default_extra,
                                            "container_name": container_name,
                                            "error": str(jupyter_exc),
                                        }),
                                    )
                                )
                                await _raise_if_killed_after_exec(
                                    docker_client,
                                    container_name=container_name,
                                    failure="Jupyter setup's docker exec failed",
                                )
                                raise
                            # run_jupyter's last exec does not check its exit status: a kill mid-exec
                            # returns normally, so read the State here too.
                            await _raise_if_killed_after_exec(
                                docker_client,
                                container_name=container_name,
                                failure="Jupyter setup's docker exec ended",
                            )
                        jupyter_url = f"http://{executor_info.address}:{jupyter_port_map[1]}/lab?token={jupyter_token}"

                    # Add profiler for ssh service installation (covers key
                    # injection + bootstrap + jupyter since the running check)
                    profilers.append(ProfilerStep.since(ProfilerStepName.SSH_SERVICE_INSTALLATION, prev_timestamp))
                    prev_timestamp = now_ms()

                    # add environment variables
                    current_step = "set_environment"
                    environment_error = await self.add_environment_variables_with_rental_docker(
                        docker_client=docker_client,
                        container_name=container_name,
                        environment=custom_options.environment if custom_options else None,
                        log_tag=log_tag,
                        log_extra=default_extra,
                    )
                    if environment_error:
                        raise RuntimeError(f"Failed to set environment variables: {environment_error}")

                    # Historical name — key injection moved before the bootstrap
                    # (DAH-2341), so this step now times the environment setup.
                    profilers.append(ProfilerStep.since(ProfilerStepName.ADDING_PUBLIC_KEYS, prev_timestamp))
                    prev_timestamp = now_ms()

                    await self.finish_stream_logs()

                    if vulkan_icd is not None:
                        # before the running check: a Vulkan app started right after readiness must see the GPU,
                        # and a container that stopped during the registration must not be reported created
                        await vulkan_icd

                    # A kill after the last bootstrap exec leaves nothing failed: with no Jupyter run by
                    # the validator, no environment and ships_sshd, no exec runs after the key step. Read
                    # after the log drain, which awaits, so a kill while it drains is seen too.
                    current_step = soft_failed_step or "finalize"
                    await _raise_unless_running_before_created(
                        docker_client, container_name=container_name, container_id=container_id
                    )
                    # SSH is expected only when our bootstrap left sshd listening or the template starts its own:
                    # an image our bootstrap cannot give sshd still rents (soft failure), and a filler has no renter
                    ssh_expected = soft_failed_step is None
                    # a port collision may have moved port 22 since ssh_port_map was read: probe the port the pod got
                    ssh_mapping = self._find_mapping_by_docker_port(port_maps, 22)
                    if ssh_mapping and ssh_expected and payload.workload_kind != WorkloadKind.FILLER:
                        # the backend's creation-failure classifier knows this gate as ssh_ready
                        current_step = "ssh_ready"
                        await _raise_unless_pod_ssh_answers(
                            executor_info.address, ssh_mapping[2], log_extra=default_extra
                        )
                        current_step = "finalize"

                    # DAH-2728: last call before the pod is cached as rented — a delete that landed
                    # during the run or the bootstrap above is holding ports it could not see.
                    await self._abort_if_cancelled_by_delete(ssh_client, payload, default_extra, settle_early_probes)

                    current_step = "finalize"
                    await self._cache_rented_pod_best_effort(
                        executor_info=executor_info,
                        pod_id=payload.pod_id,
                        container_name=container_name,
                        default_extra=default_extra,
                    )
                    if payload.workload_kind == WorkloadKind.FILLER:
                        await self._record_filler_image_best_effort(
                            docker_client,
                            container_id or container_name,
                            container_name,
                            default_extra,
                            payload.docker_image,
                        )
                        await self._remember_new_filler_best_effort(executor_info.uuid, container_name, container_id)
                    # no duration: the collector starts after the reply, its time is logged there
                    profilers.append(
                        ProfilerStep(
                            name=ProfilerStepName.INSPECTOR_START_AFTER_REPLY,
                        )
                    )
                except Exception as post_run_exc:
                    if vulkan_icd is not None:
                        await vulkan_icd  # best effort, never raises: let its exec end before cleanup removes the pod
                    await _reread_empty_filler_log_tail(
                        post_run_exc,
                        docker_client,
                        container_name=container_id or container_name,
                        workload_kind=payload.workload_kind,
                        environment=custom_options.environment if custom_options else None,
                        log_extra=default_extra,
                    )
                    container_missing = await self.cleanup_failed_container_creation(
                        ssh_client=ssh_client,
                        default_extra=default_extra,
                        container_name=container_name,
                        volume_name=local_volume,
                        remove_volume=created_local_volume,
                        container_id=container_id,
                        pod_id=payload.pod_id,
                        keep_container=edit_swap.keeps_layer,
                    )
                    container_vanished = container_created and container_missing
                    # DAH-2211: inline cleanup of custom-build artifacts on post-run failure.
                    if is_custom_build:
                        await self._cleanup_custom_build_artifacts(
                            ssh_client=ssh_client,
                            pod_id=payload.pod_id,
                            default_extra=default_extra,
                        )
                    if isinstance(post_run_exc, ContainerGoneBeforeExec):
                        # The container left between `docker run` and the end of the bootstrap.
                        # Our own delete (cancel-on-delete) is the first suspect and raises
                        # _CreateCancelledByDelete here; otherwise the failure names the kill
                        # it was, not the exec it broke.
                        await self._abort_if_cancelled_by_delete(ssh_client, payload, default_extra, settle_early_probes)
                        gone_cause = container_gone_cause(post_run_exc.state)
                        if gone_cause == "exited":
                            # The image's own command ended: not a kill, the step keeps its name.
                            raise
                        if gone_cause != "oom" and own_sweep_removals.sent_rm_for(container_id):
                            # Another create on this node swept this very container (a customer's
                            # create removes every filler): the validator removed it, not the node.
                            # A sweep's `rm -f` never sets OOMKilled, so an observed OOM was not our sweep.
                            logger.warning(
                                _m(
                                    "Container removed by another create's sweep during bootstrap",
                                    extra=get_extra_info({
                                        **default_extra,
                                        "container_name": container_name,
                                        "reason": "removed_by_own_sweep",
                                        "bootstrap_step": current_step,
                                    }),
                                )
                            )
                            container_vanished = False
                            current_step = CANCELLED_BY_CREATE_STEP
                            raise
                        if gone_cause == "oom":
                            # The filler-streak consumer reads ContainerVanished on its own, so an
                            # OOM (the renter's own memory limit) must not go out under that code.
                            container_vanished = False
                        killed = self._explain_container_killed_during_bootstrap(
                            post_run_exc,
                            container_name=container_name,
                            bootstrap_step=current_step,
                            default_extra=default_extra,
                        )
                        current_step = killed.failure_step
                        raise killed from post_run_exc
                    last_exc = _last_attempt_exception(post_run_exc)
                    observed = getattr(last_exc, "state", None) or getattr(last_exc, "observed_state", None)
                    if observed is not None and observed.oom_killed:
                        container_vanished = False
                    raise

                # DAH-2458: final step. Stamp the subnet's wall-clock finish time onto it (in
                # addition to its duration) so the backend derives its finalize span directly as
                # pending_finished_at - this timestamp, instead of reconstructing the subnet's
                # finish moment from the sum of every step's duration.
                finished_ms = now_ms()
                profilers.append(
                    ProfilerStep(
                        name=ProfilerStepName.FINISHED_IN_SUBNET,
                        duration=finished_ms - prev_timestamp,
                        timestamp=finished_ms,
                    )
                )

                if payload.workload_kind == WorkloadKind.FILLER:
                    await self.redis_service.remove_pending_pod(
                        payload.miner_hotkey,
                        payload.executor_id,
                        payload.pod_id,
                        command_id=payload.command_id,
                    )

                # DAH-1524: one structured, Loki-queryable summary of the deploy
                # profile. Reuses the `profilers` list (now typed `ProfilerStep`s).
                # Skipped steps appear at ~0ms (with "skipped": true) so before/after
                # is visible. Success path only (per spec). The anchor step has
                # `duration is None`, so it surfaces as `duration_ms: null` and is
                # excluded from the total.
                profile_steps = [
                    {
                        "name": p.name.value,
                        "duration_ms": p.duration,
                        "skipped": p.skipped,
                    }
                    for p in profilers
                ]
                # Sum of every step's duration. When the backend sends
                # `payload.timestamp`, the backend->subnet queue/transit leg is
                # captured inside the "Started in subnet" step (now - timestamp),
                # so this total is end-to-end; otherwise it is subnet-internal time.
                # The "Requested from backend" anchor has no duration and is excluded,
                # and so are the "(parallel)" rows: they overlap the step rows.
                total_duration_ms = sum(
                    p.duration or 0 for p in profilers if p.name not in PARALLEL_PROFILER_STEP_NAMES
                )
                logger.info(
                    _m(
                        "Deployment profile summary",
                        extra=get_extra_info({
                            **default_extra,
                            "container_name": container_name,
                            "profile_steps": profile_steps,
                            "total_duration_ms": total_duration_ms,
                        }),
                    )
                )

                container_created_reply = ContainerCreated(
                    miner_hotkey=payload.miner_hotkey,
                    executor_id=payload.executor_id,
                    pod_id=payload.pod_id,
                    workload_kind=payload.workload_kind,
                    container_name=container_name,
                    volume_name=local_volume,
                    port_maps=[
                        (docker_port, external_port) for docker_port, _, external_port in port_maps
                    ],
                    profilers=profilers,
                    backup_log_id=payload.backup_log_id,
                    restore_path=payload.restore_path,
                    restore_log_id=payload.bootstrap_restore.restore_log_id if payload.bootstrap_restore else None,
                    jupyter_url=jupyter_url,
                    warnings=warnings,
                    storage_limit_gb=effective_storage_limit_gb,
                    volume_limit_gb=effective_volume_limit_gb,
                    local_volume_path=local_volume_path,
                    volume_encryption_status=volume_encryption_status,
                    command_id=payload.command_id,
                    container_id=container_id,
                    image_layers=image_facts.layers,
                    image_size_bytes=image_facts.size_bytes,
                )
                if edit_swap.keeps_layer:
                    current_step = "commit_kept_layer"
                    await edit_swap.commit()
                # Last, so nothing can fail after it: the pod is usable, the reply goes now, and
                # the steps after it take over this create's sessions and close them.
                edit_swap.replacement_is_up = True
                create_steps_after_reply.start(
                    payload.pod_id,
                    executor_key(payload),
                    self._run_create_steps_after_reply(
                        connections.pop_all(),
                        ssh_client=ssh_client,
                        executor_info=executor_info,
                        log_extra={**default_extra, "container_name": container_name},
                    ),
                )
                return container_created_reply
        except Exception as e:
            # DAH-6410: a step that ends in an error after this pod's delete flagged the create (a node flatten
            # wait runs for minutes) is the renter's cancel too, not the step's, the node's or the provider's failure
            if not isinstance(e, _CreateCancelledByDelete) and inflight_creates.is_cancelled(payload.pod_id):
                e = _CreateCancelledByDelete(f"delete for pod {payload.pod_id} arrived during {current_step}: {e}")
            if isinstance(e, _CreateCancelledByDelete):
                current_step = "cancelled_by_delete"
            elif isinstance(e, _FillerRefusedForCustomerCreate):
                current_step = "customer_create_in_flight"
            elif isinstance(e, _FillerRemovalStuck):
                current_step = FILLER_REMOVAL_STUCK_STEP
            elif isinstance(e, LayerNotKept):
                current_step = LAYER_NOT_KEPT_STEP if e.retry else LAYER_CANNOT_BE_KEPT_STEP
            elif isinstance(e, HostDockerUnresponsive):
                current_step = HOST_DOCKER_UNRESPONSIVE_STEP
            # `error_class` (e.g. `port_collision`: dockerd could not bind the pod's host port)
            # rides in the event's detail next to the stage so the backend can count the class
            error_class = rental_docker_error_class(e) or port_collision_error_class(e)
            # DAH-5037: its own field, never in `error`, which the backend's GPU-fault check reads
            last_exc = _last_attempt_exception(e)
            log_tail = last_exc.log_tail if isinstance(last_exc, ImageExitedDuringKeyInjection) else ""
            log_text = _m(
                "Failed create_container",
                extra=get_extra_info({
                    **default_extra,
                    # DAH-2740: a tenacity RetryError says nothing; the last attempt's text is the cause
                    "error": "; ".join(_exception_texts(e)),
                    "failure_step": current_step,
                    **({"error_class": error_class} if error_class else {}),
                    **({"container_logs_tail": log_tail} if log_tail else {}),
                    # the registry's one-word answer as its own key, so the backend reads it without parsing `error`
                    **(
                        {"registry_diagnosis": last_exc.diagnosis}
                        if isinstance(last_exc, RequestedCapabilityUnavailable) and last_exc.diagnosis
                        else {}
                    ),
                    # a failed edit's undo that did not bring the pod back: the reason never reads as restored
                    **({"undo_error": edit_swap.undo_error} if edit_swap is not None and edit_swap.undo_error else {}),
                }),
            )
            # DAH-3593: an expected outcome is one line with a reason and no traceback. The renter
            # deleted the pod while it was being built, or the workload image exits at start on this
            # node; neither is a validator fault. ERROR with the traceback stays for everything else.
            # The restarting case stays an ERROR "Failed create_container" line: lium-platform's
            # pod_creation_failure_events ETL ingests only that message at ERROR (and classifies its
            # "is restarting" error text as container.crash_looping).
            if isinstance(e, _CreateCancelledByDelete):
                logger.info(
                    _m(
                        "create cancelled by delete",
                        extra=get_extra_info({
                            **default_extra,
                            "reason": "cancelled_by_delete",
                            "failure_step": current_step,
                        }),
                    )
                )
            elif isinstance(e, _FillerRefusedBesideUnlistedPod):
                logger.info(
                    _m(
                        "filler create refused: unlisted pod_* on the node",
                        extra=get_extra_info({**default_extra, "reason": "unlisted_pod_on_node", "error": str(e)}),
                    )
                )
            elif isinstance(e, _FillerRefusedForCustomerCreate):
                logger.info(
                    _m(
                        "filler create refused: a customer create is running on this executor",
                        extra=get_extra_info({**default_extra, "reason": current_step}),
                    )
                )
            elif isinstance(
                _last_attempt_exception(e),
                (RentalDockerContainerRestartingError, ImageExitedDuringKeyInjection, ContainerKilledDuringBootstrap),
            ):
                # add_public_keys re-raises the restart error wrapped in ImageExitedDuringKeyInjection
                logger.error(
                    _m(
                        "Failed create_container",
                        extra=get_extra_info({
                            **default_extra,
                            "error": "; ".join(_exception_texts(e)),
                            "failure_step": current_step,
                            "reason": (
                                "image_exited_during_key_injection"
                                if isinstance(_last_attempt_exception(e), ImageExitedDuringKeyInjection)
                                else "killed_during_bootstrap"
                                if isinstance(_last_attempt_exception(e), ContainerKilledDuringBootstrap)
                                else "workload_container_restarting"
                            ),
                        }),
                    )
                )
            else:
                logger.error(log_text, exc_info=True)

            await self.finish_stream_logs()
            # this dispatch's mark and report only: a newer dispatch of the pod may have saved its success (lium-io#1952)
            await self.redis_service.remove_pending_pod(
                payload.miner_hotkey, payload.executor_id, payload.pod_id, command_id=payload.command_id
            )
            error_code = failed_create_error_code(
                last_exc,
                container_vanished=container_vanished,
                filler_refused=isinstance(e, _FillerRefusedForCustomerCreate),
                # a pod left down by keeping its files, or by an undo that did not end, is ours; a lost GPU or a start
                # that fails with the files back is not (DAH-8672)
                undo_guard_refused=edit_swap is not None
                and (
                    (isinstance(last_exc, LayerNotKept) and not edit_swap.host_left_it_down)
                    or edit_swap.undo_guard_refused
                    or edit_swap.put_back_failed
                ),
                undo_bridge_lost=edit_swap is not None and edit_swap.undo_bridge_lost is not None,
                pod_left_down=edit_swap is None or edit_swap.pod_state_after_undo == "down",
            )
            # a pod our own step left down is not the host's fault: no hold (DAH-6737)
            if error_code != FailedContainerErrorCodes.PodDownNotHostFault:
                await self.hold_node_until_probe_passes(
                    payload.executor_id,
                    current_step,
                    default_extra,
                    error=(edit_swap is not None and edit_swap.undo_bridge_lost) or _last_attempt_exception(e),
                )

            # Port release now handled by backend.
            # DAH-2475: msg carries the renter-safe headline; detail carries the FULL text (headline +
            # the extra dict holding the actual error) — it becomes filler_run.failure_reason on the
            # backend, where a bare "Failed create_container" told us nothing about why.
            failure_detail = log_text.to_full_string()
            if (
                current_step == "docker_sdk_ssh_host_key"
                and isinstance(e, RentalDockerConnectionError)
            ):
                failure_detail = f"{failure_detail}: {e}"

            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=(
                    last_exc.renter_sentence
                    if isinstance(
                        last_exc,
                        (
                            ContainerKilledDuringBootstrap,
                            DockerLoginFailed,
                            EncryptedVolumeNotRemountable,
                            ImageFlattenRefused,
                            RequestedCapabilityUnavailable,
                        ),
                    )
                    else sysbox_many_layers_sentence(e) or str(log_text)
                ),
                detail=failure_detail,
                error_type=FailedContainerErrorTypes.ContainerCreationFailed,
                error_code=error_code,
                failure_step=current_step,
                volume_encryption_status=(
                    VolumeEncryptionStatus.FAILED
                    if current_step
                    in {
                        "encrypted_volume_image_inspect",
                        "encrypted_volume_setup",
                    }
                    else None
                ),
                # Renter-safe on its own: the output of the renter's Dockerfile, no executor host data.
                build_log_tail=e.log_tail if isinstance(e, CustomBuildFailed) else None,
                # The Docker daemon's reason for a volume failure; the dead-transport hint alone for
                # any other step it surfaces at (docker_run on a template switch); else None.
                step_detail=failure_step_detail(e, current_step),
                image_layers=image_facts.layers,
                image_size_bytes=image_facts.size_bytes,
            )

    async def hold_node_until_probe_passes(
        self, executor_uuid: str, current_step: str | None, log_extra: dict, error: BaseException | None = None
    ) -> None:
        """Stamp a host-fault create failure as the node's standing rental probe failure.

        The node then scores 0 every cycle until a rental probe passes on it; the probe's interval stamp
        is dropped so that probe runs on the next idle cycle.
        """
        if not is_host_fault_create_failure(current_step, error):
            return
        try:
            await self.redis_service.set(
                f"{RENTAL_PROBE_FAILED_PREFIX}:{executor_uuid}",
                f"{_RENTAL_PROBE_CONTAINER_START_STEP}:{current_step}",
            )
            await self.redis_service.delete(f"{RENTAL_PROBE_OK_PREFIX}:{executor_uuid}")
        except Exception:  # noqa: BLE001 — the create's own failure reply still goes out
            logger.warning(
                _m("Host-fault create failure could not be stamped; the next validation may relist the node",
                   extra=get_extra_info({**log_extra, "failure_step": current_step})),
                exc_info=True,
            )

    async def _run_bootstrap_restore(
        self,
        *,
        ssh_client: asyncssh.SSHClientConnection,
        executor_info: ExecutorSSHInfo,
        payload: ContainerCreateRequest,
        restore: BootstrapRestoreSpec,
        local_volume: str,
        local_volume_path: str,
        encrypted: bool,
        container_name: str | None = None,
    ) -> None:
        if encrypted and not container_name:
            # No mode exists that restores into an encrypted volume without the pod: the
            # only other way is to hand the executor the passphrase, which is the leak this
            # method must never reopen (DAH-3274).
            raise RuntimeError(
                "encrypted bootstrap restore needs the running rental container"
            )
        if not await supports_storage_operation(ssh_client, restore.backup_engine):
            # Legacy archives must remain restorable while executor-image adoption
            # is gradual. Restic has no safe fallback without its pinned binary.
            if restore.backup_engine == "tar_aws_cli" and not encrypted:
                await self._run_legacy_bootstrap_restore(
                    ssh_client=ssh_client,
                    executor_info=executor_info,
                    restore=restore,
                    local_volume=local_volume,
                    local_volume_path=local_volume_path,
                )
                return
            raise RuntimeError(
                f"executor does not support bootstrap restore engine {restore.backup_engine}"
            )
        operation_id = UUID(restore.restore_log_id)
        # The spec carries the repository credentials and password and reaches the runner on stdin; the
        # executor keeps only an empty spec file, the marker that the operation was launched.
        # `encrypted_running` restores through the pod's live gocryptfs mount; the volume passphrase
        # never appears here (DAH-3274 — the former `encrypted_bootstrap` mode put it in the
        # helper's `docker run -e`, i.e. in `docker inspect` for the life of the pod).
        workspace: dict[str, object] = {
            "mode": "encrypted_running" if encrypted else "plain_volume",
            "volume_name": local_volume,
            "volume_path": local_volume_path,
            "requested_path": restore.restore_path or local_volume_path,
        }
        if encrypted:
            workspace["container_name"] = container_name
            # The pod has been running since `docker run`; its entrypoint may already have
            # written under the fresh mount (`.jupyter`, `.bashrc`). At create time nothing
            # there is the customer's, so the executor lets the backup write over it instead
            # of refusing a non-empty target as an online restore would.
            workspace["bootstrap"] = True

        repository = storage_repository_spec(restore.backup_volume_info, restore.repository_password)
        spec: dict[str, object] = {
            "operation_id": restore.restore_log_id,
            "pod_id": payload.pod_id,
            "repository_pod_id": restore.repository_pod_id,
            "action": "restore",
            "engine": restore.backup_engine,
            "repository": repository,
            "workspace": workspace,
            "snapshot_id": restore.snapshot_id,
            "legacy_object_key": restore.legacy_object_key,
            "legacy_object_size_bytes": restore.legacy_object_size_bytes,
            "reporter": {
                "api_url": settings.COMPUTE_REST_API_URL_EXTERNAL,
                "auth_token": restore.auth_token,
                "resource": "restore",
                "failure_timeout_seconds": restore.failure_timeout_seconds,
            },
        }
        await note_started_storage_helper(self.redis_service, executor_info.uuid, operation_id, spec)
        try:
            files = await start_storage_operation(
                ssh_client,
                executor_payload.EXECUTOR_PYTHON,
                operation_id,
                spec,
                retain_terminal_artifacts=True,
            )
            try:
                await wait_for_storage_operation(ssh_client, files)
            except StorageOperationLaunchError as error:
                # a killed or crashed helper could not report; its record is dropped below, so report it now
                await report_storage_operation_failed(operation_id, spec, str(error))
                raise
        finally:
            # the restore ended (or never started) here: its helper is no longer Lium's
            await forget_storage_helper(self.redis_service, executor_info.uuid, operation_id)

    async def _run_legacy_bootstrap_restore(
        self,
        *,
        ssh_client: asyncssh.SSHClientConnection,
        executor_info: ExecutorSSHInfo,
        restore: BootstrapRestoreSpec,
        local_volume: str,
        local_volume_path: str,
    ) -> None:
        # the validator's restore job, staged first; its credentials on stdin (run_job_with_secrets)
        await run_job_with_secrets(
            ssh_client,
            "restore",
            executor_payload.RESTORE_JOB,
            restore.auth_token,
            restore.backup_volume_info,
            [
                "--api-url",
                settings.COMPUTE_REST_API_URL_EXTERNAL,
                "--target-volume",
                local_volume,
                "--restore-path",
                restore.restore_path or local_volume_path,
                "--backup-source-path",
                restore.legacy_object_key or "",
                "--restore-log-id",
                restore.restore_log_id,
                "--backup-volume-name",
                restore.backup_volume_info.name,
                "--target-volume-path",
                local_volume_path,
            ],
        )

    async def _report_pull_progress(self, docker_client, image: str, log_tag: str, every: float = 15) -> None:
        """DAH-6025: a big pull showed one 'Pulling' line for minutes, and renters cancelled pods that were
        still downloading. Tell them how far it has got every `every` seconds until the pull ends."""
        last = None
        while True:
            await asyncio.sleep(every)
            text = pull_progress_text(getattr(docker_client, "pull_progress", None))
            if text and text != last:
                last = text
                await self.stream_log(f"Pulling docker image {image}: {text}", "success", log_tag)

    async def _report_export_progress(
        self, image_tag: str, size_bytes: int | None, log_tag: str, every: float = 30
    ) -> None:
        """DAH-6025: `docker save | docker load` prints nothing until it ends, often minutes for a big
        image; renters cancelled pods mid-export. Say it is still going every `every` seconds."""
        started = time.monotonic()
        size = f"{size_bytes / 1e9:.1f} GB image, " if size_bytes else ""
        while True:
            await asyncio.sleep(every)
            elapsed = int(time.monotonic() - started)
            await self.stream_log(
                f"Still loading built image {image_tag} onto host ({size}{elapsed} s so far)", "success", log_tag
            )

    async def stream_log(self, log_msg:str, log_status: str, log_tag: str):
        async with self.lock:
            self.logs_queue.append(
                {
                    "log_text": log_msg,
                    "log_status": log_status,
                    "log_tag": log_tag,
                }
            )

    async def stop_container(
        self,
        payload: ContainerStopRequest,
        executor_info: ExecutorSSHInfo,
        keypair: bittensor.Keypair,
        private_key: str,
    ):
        default_extra = {
            "miner_hotkey": payload.miner_hotkey,
            "executor_uuid": payload.executor_id,
            "executor_ip_address": executor_info.address,
            "executor_port": executor_info.port,
            "executor_ssh_username": executor_info.ssh_username,
            "executor_ssh_port": executor_info.ssh_port,
        }

        logger.info(
            _m(
                "Stop Docker Container", extra=get_extra_info({**default_extra, "payload": str(payload)})
            ),
        )

        private_key = self.ssh_service.decrypt_payload(keypair.ss58_address, private_key)
        asyncssh.import_private_key(private_key)  # validates the key, raises on a bad payload

        try:
            await self._prepare_known_hosts_policy(
                executor_info,
                payload.miner_hotkey,
                default_extra,
            )
        except AttestationError as exc:
            log_text = _m(
                "Attestation failed",
                extra=get_extra_info({**default_extra, "error": str(exc)}),
            )
            logger.error(log_text)
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=str(log_text),
                error_type=FailedContainerErrorTypes.ContainerStopFailed,
                error_code=FailedContainerErrorCodes.UnknownError,
            )

        try:
            require_rental_docker_ssh_host_key(executor_info)
        except RentalDockerConnectionError as exc:
            log_text = _missing_rental_docker_host_key_log_text(default_extra, exc)
            logger.error(log_text)
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=str(log_text),
                error_type=FailedContainerErrorTypes.ContainerStopFailed,
                error_code=FailedContainerErrorCodes.UnknownError,
            )

        try:
            async with self.rental_docker_client_factory.connect(
                executor_info=executor_info,
                private_key=private_key,
            ) as docker_client:
                await run_logged_rental_docker_sdk_operation(
                    operation="stop_container",
                    log_extra=default_extra,
                    call=lambda: docker_client.stop(container_name=payload.container_name),
                    container_name=payload.container_name,
                )
        except Exception as exc:
            log_text = _m(
                "Failed stop_container",
                extra=get_extra_info(
                    {
                        **default_extra,
                        "container_name": payload.container_name,
                        "error": str(exc),
                    }
                ),
            )
            logger.error(log_text, exc_info=True)
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=str(log_text),
                # DAH-5510: Docker's own error ("No such container") lets the backend tell a gone container
                detail=log_text.to_full_string(),
                error_type=FailedContainerErrorTypes.ContainerStopFailed,
                error_code=FailedContainerErrorCodes.UnknownError,
            )

        logger.info(
            _m(
                "Stopped Docker Container",
                extra=get_extra_info(
                    {**default_extra, "container_name": payload.container_name}
                ),
            ),
        )
        return ContainerStopped(
            miner_hotkey=payload.miner_hotkey,
            executor_id=payload.executor_id,
            pod_id=payload.pod_id,
            workload_kind=payload.workload_kind,
            container_name=payload.container_name,
        )

    async def start_container(
        self,
        payload: ContainerStartRequest,
        executor_info: ExecutorSSHInfo,
        keypair: bittensor.Keypair,
        private_key: str,
    ):
        default_extra = {
            "miner_hotkey": payload.miner_hotkey,
            "executor_uuid": payload.executor_id,
            "executor_ip_address": executor_info.address,
            "executor_port": executor_info.port,
            "executor_ssh_username": executor_info.ssh_username,
            "executor_ssh_port": executor_info.ssh_port,
        }

        logger.info(
            _m(
                "Restart Docker Container",
                extra=get_extra_info({**default_extra, "payload": str(payload)}),
            ),
        )

        private_key = self.ssh_service.decrypt_payload(keypair.ss58_address, private_key)

        known_hosts_policy: asyncssh.SSHKnownHosts | None = None
        try:
            known_hosts_policy = await self._prepare_known_hosts_policy(
                executor_info,
                payload.miner_hotkey,
                default_extra,
            )
        except AttestationError as exc:
            log_text = _m(
                "Attestation failed",
                extra=get_extra_info({**default_extra, "error": str(exc)}),
            )
            logger.error(log_text)
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=str(log_text),
                error_type=FailedContainerErrorTypes.ContainerStartFailed,
                error_code=FailedContainerErrorCodes.UnknownError,
            )

        try:
            require_rental_docker_ssh_host_key(executor_info)
        except RentalDockerConnectionError as exc:
            log_text = _missing_rental_docker_host_key_log_text(default_extra, exc)
            logger.error(log_text)
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=str(log_text),
                error_type=FailedContainerErrorTypes.ContainerStartFailed,
                error_code=FailedContainerErrorCodes.UnknownError,
            )

        try:
            await self.start_existing_container(
                executor_info=executor_info,
                private_key=private_key,
                known_hosts_policy=known_hosts_policy,
                container_name=payload.container_name,
                local_volume_path=payload.local_volume_path,
                pod_id=payload.pod_id,
                default_extra=default_extra,
                miner_hotkey=payload.miner_hotkey,
            )
        except Exception as exc:
            log_text = _m(
                "Failed start_container",
                extra=get_extra_info(
                    {
                        **default_extra,
                        "container_name": payload.container_name,
                        "error": str(exc),
                    }
                ),
            )
            logger.error(log_text, exc_info=True)
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=str(log_text),
                error_type=FailedContainerErrorTypes.ContainerStartFailed,
                error_code=(
                    FailedContainerErrorCodes.ExecutorUnreachable
                    # refused, or a capable executor's rules read back missing (DAH-6855): the pod stays down
                    if isinstance(exc, (RentalEgressGuardRefused, _RentalEgressRulesMissing)) and not exc.pod_running
                    # the bridge guarded for this start was lost on the host: refused on a stopped pod, which the
                    # cleanup keeps down; the host's, not billed (DAH-6737, review on lium-platform#3246)
                    else FailedContainerErrorCodes.ExecutorUnreachable
                    if isinstance(_last_attempt_exception(exc), _BRIDGE_LOST)
                    else FailedContainerErrorCodes.UnknownError
                ),
            )
        return ContainerStarted(
            miner_hotkey=payload.miner_hotkey,
            executor_id=payload.executor_id,
            pod_id=payload.pod_id,
            workload_kind=payload.workload_kind,
            container_name=payload.container_name,
        )

    async def start_existing_container(
        self,
        *,
        executor_info: ExecutorSSHInfo,
        private_key: str,
        known_hosts_policy: asyncssh.SSHKnownHosts | None,
        container_name: str,
        local_volume_path: str | None,
        pod_id: str,
        default_extra: dict[str, Any],
        miner_hotkey: str,
        expected_id: str | None = None,
    ) -> None:
        # start a container that already exists and restore the two things a bare `docker start`
        # drops: the gocryptfs plaintext mount of an encrypted rental volume, and the sshd the
        # customer connects through. A failed remount raises and the caller decides how to report
        # it; a failed sshd bootstrap only warns, because the pod itself is up either way.
        # A falsy local_volume_path means the caller does not know the plaintext path, which is only
        # safe for a pod without an encrypted volume: mounting gocryptfs at a guessed path would
        # leave the customer's real path an ordinary container dir, writing plaintext to the host.
        pkey = asyncssh.import_private_key(private_key)
        # keyed by executor too: a pod id moves between nodes, and a start on one must not touch another's stop
        slot = _half_started_stop_slot(executor_info, pod_id)
        # held through the start, so a pending stop's retry (here or in the other process) can neither act mid-start nor
        # on a run checked before it
        # DAH-6737: the pod bridge is kept from every reaper from its guard until the started container references it
        guard_ssh = partial(_connect_own_ssh, executor_info, pkey, known_hosts_policy)
        async with _pod_bridge_held(rental_network_for(container_name), guard_ssh) as bridge_hold:
            async with self._pod_start_exclusion(executor_info, private_key, pod_id), self.rental_docker_client_factory.connect(
                executor_info=executor_info,
                private_key=private_key,
            ) as docker_client:
                # the id a failed start's pending stop follows (a start keeps it; an edit's park renames the container). Read
                # first, and everything after goes by it: a container that takes the name meanwhile is not this start's
                container_id = await _container_id_to_start(docker_client, container_name, expected_id)
                # an unreadable state fails the request before any start: cleanup could otherwise stop a running pod
                before = await docker_client.inspect_container_state(container_name=container_id)
                stopped_before = not before.running and not before.restarting
                # Docker accepts a start of a running container as a no-op: a failure after it is not this start's to undo
                running_before = not stopped_before
                starts: list[asyncio.Future] = []
                # the start goes through the docker SDK; the SSH session is opened only once it
                # succeeded, for the remount (no shell fallback for a failed start), or for the
                # stale-mountpoint repair below
                async def _start() -> None:
                    # shielded: the SDK call runs in a thread a cancel cannot stop, so cleanup waits for it (below)
                    starts.append(
                        asyncio.ensure_future(
                            run_logged_rental_docker_sdk_operation(
                                operation="start_container",
                                log_extra=default_extra,
                                # a pod created before it had a bridge of its own (DAH-6737) would keep a shared one
                                # across every `docker start`; start moves it onto its own
                                # by id: a container that took the name since the read is not this start's to run
                                call=lambda: docker_client.start(
                                    container_name=container_id,
                                    network=rental_network_for(container_name),
                                    network_id=network_id,
                                ),
                                container_name=container_name,
                            )
                        )
                    )
                    await asyncio.shield(starts[-1])

                # before any start, outside the cleanup: a refused guard leaves the pod as it was (DAH-6737)
                try:
                    network_id = await self._guard_pod_network_before_start(
                        docker_client=docker_client,
                        ssh_client=None,
                        network=rental_network_for(container_name),
                        default_extra=default_extra,
                        connect=guard_ssh,
                        executor_uuid=executor_info.uuid,
                        hold=bridge_hold,
                        executor_info=executor_info,
                        miner_hotkey=miner_hotkey,
                    )
                except (RentalEgressGuardRefused, _RentalEgressRulesMissing) as refused:
                    refused.pod_running = running_before
                    raise
                stale_mount_error: Exception | None = None
                try:
                    # inside the cleanup: the SDK call runs in a thread, so a cancel can land after Docker started the pod
                    try:
                        await _start()
                    except Exception as exc:
                        if not _is_stale_vloopback_mountpoint_error(str(exc)):
                            raise
                        stale_mount_error = exc
                    async with node_ssh_connect(
                        host=executor_info.address,
                        port=executor_info.ssh_port,
                        username=executor_info.ssh_username,
                        client_keys=[pkey],
                        known_hosts=known_hosts_policy,
                    ) as ssh_client:
                        if stale_mount_error is not None:
                            # a GPU reset's restart of a stopped pod hit "file exists" and left the pod down
                            # (5 Nov): the same repair as the edit undo, rmdir only an empty, unmounted
                            # mountpoint, then start once more
                            if not await self._repair_stale_mountpoint_of_container_volume(
                                ssh_client, container_id, default_extra
                            ):
                                raise stale_mount_error
                            await _start()
                        await self._restore_mount_and_sshd_after_start(
                            docker_client=docker_client,
                            ssh_client=ssh_client,
                            container_name=container_id,
                            local_volume_path=local_volume_path,
                            pod_id=pod_id,
                            default_extra=default_extra,
                            record_start=stopped_before,
                        )
                except (asyncio.CancelledError, Exception) as exc:
                    # a pod left up without its plaintext mount writes the renter's data unencrypted into the
                    # container layer: put it back down, even when the start is cancelled
                    if not running_before:
                        await _cleanup_to_completion(
                            self._stop_after_failed_start(
                                docker_client=docker_client,
                                executor_info=executor_info,
                                private_key=private_key,
                                container_id=container_id,
                                container_name=container_name,
                                local_volume_path=local_volume_path,
                                pod_id=pod_id,
                                starts=starts,
                                default_extra=default_extra,
                            )
                        )
                    if isinstance(exc, Exception) and isinstance(_last_attempt_exception(exc), _BRIDGE_LOST):
                        # the bridge guarded for this start was lost on the host after the guard passed: the node's
                        # last passing probe no longer holds, as when the guard itself is refused
                        await self.hold_node_until_probe_passes(executor_info.uuid, "rental_egress_guard", default_extra, exc)
                    raise
                # a start that mounted this container ends only this container's pending stop; another container's (a
                # replacement, an edit's park) stays until its own run is proven stopped, gone or mounted
                if task := _HALF_STARTED_STOP_LATER.pop(f"{slot}:{container_id}", None):
                    task.cancel()
                await self._forget_half_started_stop(executor_info, pod_id, container_id, default_extra)

    async def _stop_after_failed_start(
        self,
        *,
        docker_client: RentalDockerSdkClient,
        executor_info: ExecutorSSHInfo,
        private_key: str,
        container_id: str,
        container_name: str,
        local_volume_path: str | None,
        pod_id: str,
        starts: list[asyncio.Future],
        default_extra: dict[str, Any],
    ) -> None:
        """Put a failed (or cancelled) start's container back down, under the caller's pod lock: the SDK starts run in
        threads a cancel cannot stop, so they are drained first; a stop Docker refused is recorded and retried, by the
        container id read before the start (``container_id``; empty: no container existed, so this start ran none)."""
        await asyncio.gather(*starts, return_exceptions=True)
        if not container_id:
            return
        # read before the stops: its StartedAt lets a later retry tell this run from a pod started again since
        identity = f"{container_id}@"
        with contextlib.suppress(Exception):
            identity = await docker_client.container_identity(container_name=container_id) or identity
        try:
            await self._stop_half_started_container(docker_client, container_id, default_extra)
        except RentalDockerOperationError:
            recorded = (
                container_name,
                identity,
                datetime.now(timezone.utc).isoformat(),
                local_volume_path or "",
            )
            self._stop_half_started_container_later(executor_info, private_key, recorded, pod_id, default_extra)
            await self._mark_half_started_stop_pending(executor_info, pod_id, recorded, default_extra)
            raise

    async def _stop_half_started_container(
        self, docker_client: RentalDockerSdkClient, container_name: str, default_extra: dict[str, Any]
    ) -> None:
        """Stop until Docker's own state says stopped: a stop call that failed or was dropped proves nothing.
        Raises when stop and kill both fail, so the caller reports a pod that may still run unmounted."""
        error = "still running after stop"
        for attempt in range(_HALF_STARTED_STOP_ATTEMPTS):
            if attempt:
                await asyncio.sleep(_HALF_STARTED_STOP_RETRY_SEC)
            try:
                await docker_client.stop(container_name=container_name)
            except Exception as exc:  # noqa: BLE001 — the inspect below decides
                error = str(exc)
            try:
                state = await docker_client.inspect_container_state(container_name=container_name)
            except Exception as exc:  # noqa: BLE001
                error = str(exc)
                continue
            if not state.running and not state.restarting:
                return
        # a host that refused every stop gets a SIGKILL with no grace before we give up
        try:
            await docker_client.kill(container_name=container_name)
            state = await docker_client.inspect_container_state(container_name=container_name)
            if not state.running and not state.restarting:
                return
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
        logger.error(
            _m(
                "POD_HALF_STARTED_STOP_FAILED",
                extra=get_extra_info({**default_extra, "container_name": container_name, "error": error}),
            )
        )
        raise RentalDockerOperationError(
            f"pod {container_name} may still be running without its mount: stop and kill failed ({error})"
        )

    def _stop_half_started_container_later(
        self,
        executor_info: ExecutorSSHInfo,
        private_key: str,
        recorded: tuple[str, str, str, str],
        pod_id: str,
        default_extra: dict[str, Any],
    ) -> None:
        async def retry() -> None:
            for delay in _HALF_STARTED_STOP_LATER_DELAYS_SEC:
                await asyncio.sleep(delay)
                if await self.retry_half_started_stop(
                    executor_info=executor_info,
                    private_key=private_key,
                    pod_id=pod_id,
                    default_extra=default_extra,
                    recorded=recorded,
                ):
                    return

        slot = f"{_half_started_stop_slot(executor_info, pod_id)}:{recorded[1].partition('@')[0]}"
        # a newer failure of the same container replaces its older record's retry
        if earlier := _HALF_STARTED_STOP_LATER.pop(slot, None):
            earlier.cancel()
        task = asyncio.create_task(retry())
        _HALF_STARTED_STOP_LATER[slot] = task
        task.add_done_callback(
            lambda done: _HALF_STARTED_STOP_LATER.get(slot) is done and _HALF_STARTED_STOP_LATER.pop(slot)
        )

    async def _mark_half_started_stop_pending(
        self,
        executor_info: ExecutorSSHInfo,
        pod_id: str,
        recorded: tuple[str, str, str, str],
        default_extra: dict[str, Any],
    ) -> None:
        container_name, identity, recorded_at, plaintext_path = recorded
        slot = _half_started_stop_slot(executor_info, pod_id)
        try:
            # one MULTI/EXEC with its pending-set entry: both or neither, never a record the check misses
            await asyncio.wait_for(
                self.redis_service.mark_half_started_stop(
                    executor_info.uuid,
                    _half_started_stop_field(pod_id, identity.partition("@")[0]),
                    json.dumps(
                        {
                            "container_name": container_name,
                            "identity": identity,
                            "recorded_at": recorded_at,
                            "plaintext_path": plaintext_path,
                        }
                    ),
                ),
                timeout=_STOPPED_BY_RECOVERY_MARK_TIMEOUT_SEC,
            )
        except Exception as exc:  # noqa: BLE001 — the background retry still runs; only a restart loses it
            logger.error(
                _m(
                    "POD_HALF_STARTED_STOP_MARK_FAILED",
                    extra=get_extra_info({**default_extra, "slot": slot, "error": str(exc)}),
                )
            )

    async def _forget_half_started_stop(
        self, executor_info: ExecutorSSHInfo, pod_id: str, container_id: str, default_extra: dict[str, Any]
    ) -> bool:
        slot = _half_started_stop_slot(executor_info, pod_id)
        try:
            await asyncio.wait_for(
                self.redis_service.forget_half_started_stop(
                    executor_info.uuid, _half_started_stop_field(pod_id, container_id)
                ),
                timeout=_STOPPED_BY_RECOVERY_MARK_TIMEOUT_SEC,
            )
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error(
                _m(
                    "POD_HALF_STARTED_STOP_CLEAR_FAILED",
                    extra=get_extra_info({**default_extra, "slot": slot, "error": str(exc)}),
                )
            )
            return False

    async def retry_half_started_stop(
        self,
        *,
        executor_info: ExecutorSSHInfo,
        private_key: str | None,
        pod_id: str,
        default_extra: dict[str, Any],
        recorded: tuple[str, str, str, str] | None = None,
        container_id: str = "",
    ) -> bool | None:
        """The pending stop of one container of the pod: ``recorded``, or the record read under the lock for
        ``container_id``."""
        # under the pod's shared lock from record read to stop: a start (here or in the other process) cannot slip in
        # between the check and the stop
        async def locked() -> bool | None:
            async with self.redis_service.pod_start_stop_lock(_half_started_stop_slot(executor_info, pod_id)) as held:
                if not held:
                    # unlocked, a start elsewhere could remount the pod between the read and the stop: stays pending
                    logger.error(
                        _m(
                            "POD_HALF_STARTED_STOP_STILL_PENDING",
                            extra=get_extra_info({**default_extra, "pod_id": pod_id, "error": "pod lock unavailable"}),
                        )
                    )
                    return False
                return await self._retry_half_started_stop_locked(
                    executor_info=executor_info,
                    private_key=private_key,
                    pod_id=pod_id,
                    default_extra=default_extra,
                    recorded=recorded,
                    container_id=container_id,
                )

        # a cancel (the check's deadline) leaves the lock with the retry until its stop is done: the SDK stop runs on
        # in its thread, and a start let in meanwhile would have its new run stopped by it
        task = asyncio.ensure_future(locked())
        _HALF_STARTED_STOPS_IN_FLIGHT.add(task)
        task.add_done_callback(_HALF_STARTED_STOPS_IN_FLIGHT.discard)
        return await asyncio.shield(task)

    async def _holds_its_encrypted_mount(
        self, executor_info: ExecutorSSHInfo, private_key: str, container_id: str, plaintext_path: str
    ) -> int | None:
        """_encrypted_mount_probe's 0 (mounted), 1 (not mounted) or 2 (no encrypted volume), read on the host over the
        executor's pinned SSH; None when it could not be read."""
        try:
            policy = await self._prepare_known_hosts_policy(executor_info, None, {"container_id": container_id})
            if policy is None:
                # an unpinned endpoint could report the mount present while the real pod runs without it
                return None
            result = await _run_on_own_ssh_connection(
                partial(_connect_own_ssh, executor_info, asyncssh.import_private_key(private_key), policy),
                _encrypted_mount_probe(container_id, plaintext_path),
                _ENCRYPTED_MOUNT_PROBE_TIMEOUT_SEC,
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - unread is unknown, never unmounted
            return None
        return result.exit_status if result.exit_status in (0, 1, 2) else None

    @contextlib.asynccontextmanager
    async def _pod_start_exclusion(
        self,
        executor_info: ExecutorSSHInfo,
        private_key: str | None,
        pod_id: str,
        connect: Callable[[], Any] | None = None,
    ):
        """Held by every start and remount of the pod: the Redis pod lock (orders the two processes' work), and the
        pod's host start lock, held shared over its own SSH session (_pod_start_fence_hold_command). A start goes
        ahead when Redis is unreachable, but never without the host lock: that is what makes a concurrent pending
        stop's fence fail (_fenced_stop_command), whatever the Redis lock's state; a host without it refuses the start."""
        async with self.redis_service.pod_start_stop_lock(_half_started_stop_slot(executor_info, pod_id)):
            if not private_key:  # nothing can be started without the key
                yield
                return
            async with self._hold_pod_start_host_lock(executor_info, private_key, pod_id, connect):
                yield

    @contextlib.asynccontextmanager
    async def _hold_pod_start_host_lock(
        self, executor_info: ExecutorSSHInfo, private_key: str, pod_id: str, connect: Callable[[], Any] | None = None
    ):
        """``connect``: a connection opened earlier (a create's, while its uploaded key was still there), used instead
        of dialling one now."""
        if connect is None:
            policy = await self._prepare_known_hosts_policy(executor_info, None, {"pod_id": pod_id})
            if policy is None:
                raise RentalDockerOperationError("no pinned host key to hold the pod's start lock over")
            connect = partial(_connect_own_ssh, executor_info, asyncssh.import_private_key(private_key), policy)
        async with connect() as own_ssh:
            process = None

            async def take_lock() -> str:
                nonlocal process
                # bounded only while waiting: a pending stop's fence holds the lock for at most its host timeout
                async with asyncio.timeout(_FENCED_STOP_TIMEOUT_SEC + 10 + _OWN_SSH_CONNECTION_MARGIN_SEC):
                    process = await own_ssh.create_process(_pod_start_fence_hold_command(pod_id))
                    taken = (await process.stdout.readline()).strip()
                    if taken == "unfinished":
                        await process.wait_closed()  # frees its session (MaxSessions=1)
                    return taken

            try:
                taken = await take_lock()
                if taken == "unfinished":
                    await finish_layer_swap(own_ssh, pod_id, timeout=LAYER_FINISH_TIMEOUT_SECONDS)
                    taken = await take_lock()
                # "none" (no flock or lock dir) holds nothing a pending stop's fence would see: no start goes ahead
                if taken != "held":
                    raise RentalDockerOperationError("the pod's host start lock could not be taken")
                yield
            finally:
                # a lent connection outlives this hold: end the holder, so the lock does not stay with the connection
                if process is not None:
                    process.close()

    async def _stop_if_still_the_run_read(
        self,
        executor_info: ExecutorSSHInfo,
        private_key: str,
        pod_id: str,
        container_id: str,
        started_at: str,
        plaintext_path: str,
        mount: int,
    ) -> bool:
        """Stop the run the retry read, fenced on the host (_fenced_stop_command): True once stopped, False when it now
        holds its encrypted mount. Raises (record stays pending, nothing stopped) when it cannot be proven the same
        unmounted run, e.g. a start the Redis pod lock did not keep out (Redis down, a lapsed lease) is in progress or
        landed since the read."""
        policy = await self._prepare_known_hosts_policy(executor_info, None, {"container_id": container_id})
        if policy is None:
            raise RentalDockerOperationError("no pinned host key to stop over")
        result = await _run_on_own_ssh_connection(
            partial(_connect_own_ssh, executor_info, asyncssh.import_private_key(private_key), policy),
            _fenced_stop_command(pod_id, container_id, started_at, plaintext_path, mount),
            _FENCED_STOP_TIMEOUT_SEC,
        )
        if result.exit_status == 0:
            return True
        if result.exit_status == 10:
            return False
        raise RentalDockerOperationError(
            "a start is in progress or landed since the read"
            if result.exit_status == 4
            else "not proven the same unmounted run"
        )

    async def _retry_half_started_stop_locked(
        self,
        *,
        executor_info: ExecutorSSHInfo,
        private_key: str | None,
        pod_id: str,
        default_extra: dict[str, Any],
        recorded: tuple[str, str, str, str] | None,
        container_id: str = "",
    ) -> bool | None:
        """Stop a pod whose failed start left it possibly running without its mount (F-31/F-37/F-15).
        The recorded container (by its id, whatever its name) is stopped while its encrypted volume is unmounted, across
        restarts (same id); a removed one is dropped, a mounted one kept, an unread mount stays pending. A pod with no
        encrypted volume is stopped only in the very run recorded. The stop itself is fenced on the host: it happens
        only if the container is still the run read here (_fenced_stop_command), else the record stays pending.
        None when none is pending; True once it is stopped or no longer that run (record dropped); False (logged)
        while it still may run."""
        extra = {**default_extra, "pod_id": pod_id}
        if recorded is None:
            try:
                raw = await asyncio.wait_for(
                    self.redis_service.hget(
                        f"{HALF_STARTED_STOP_INDEX_PREFIX}{executor_info.uuid}",
                        _half_started_stop_field(pod_id, container_id),
                    ),
                    timeout=_STOPPED_BY_RECOVERY_MARK_TIMEOUT_SEC,
                )
                if raw is None:
                    return None
                record = json.loads(raw)
                recorded = (
                    record["container_name"],
                    record["identity"],
                    record["recorded_at"],
                    record.get("plaintext_path", ""),
                )
            except Exception as exc:  # noqa: BLE001
                # an unread record is not an absent one: still pending, retried next check
                logger.error(
                    _m("POD_HALF_STARTED_STOP_MARK_UNREADABLE", extra=get_extra_info({**extra, "error": str(exc)}))
                )
                return False
        container_name, identity, recorded_at, plaintext_path = recorded
        extra["container_name"] = container_name
        recorded_id = identity.partition("@")[0]
        try:
            if not private_key:
                raise RentalDockerOperationError("no executor key to reach Docker")
            # every record carries the id the start read before starting; one without it cannot be followed through a
            # rename (an edit's park) or proven gone, so it is never dropped and never acted on
            if not recorded_id:
                raise RentalDockerOperationError("the record names no container id")
            async with self.rental_docker_client_factory.connect(
                executor_info=executor_info, private_key=private_key
            ) as docker_client:
                # by id, never by name: an edit's park renames the run, and a replacement may take the name
                current = await docker_client.container_identity(container_name=recorded_id)
                # a restart by Docker (unless-stopped) keeps the id and changes StartedAt: the mount decides
                mount = (
                    None
                    if current is None
                    else await self._holds_its_encrypted_mount(executor_info, private_key, recorded_id, plaintext_path)
                )
                # no encrypted volume, nothing it could write unencrypted: only the very run recorded is stopped
                if current is None or (mount == 2 and current != identity):
                    logger.info(
                        _m(
                            "POD_HALF_STARTED_STOP_DROPPED_NOT_SAME_RUN",
                            extra=get_extra_info({**extra, "container_gone": current is None}),
                        )
                    )
                elif mount == 0:
                    # a later start remounted this container (a start of a running pod keeps its id): nothing to stop
                    logger.info(_m("POD_HALF_STARTED_STOP_DROPPED_MOUNTED", extra=get_extra_info(extra)))
                elif mount is None:
                    # unknown is not unmounted: stopping here could stop a restored pod; the record stays for next check
                    raise RentalDockerOperationError("the pod's encrypted mount could not be read")
                elif await self._stop_if_still_the_run_read(
                    executor_info, private_key, pod_id, recorded_id, current.rpartition("@")[2], plaintext_path, mount
                ):
                    logger.info(_m("POD_HALF_STARTED_STOP_CONFIRMED", extra=get_extra_info(extra)))
                else:
                    logger.info(_m("POD_HALF_STARTED_STOP_DROPPED_MOUNTED", extra=get_extra_info(extra)))
        except Exception as exc:  # noqa: BLE001
            logger.error(_m("POD_HALF_STARTED_STOP_STILL_PENDING", extra=get_extra_info({**extra, "error": str(exc)})))
            return False
        await self._forget_half_started_stop(executor_info, pod_id, recorded_id, extra)
        return True

    async def _half_started_stop_executors(self, job_batch_id: str | None) -> frozenset[str] | None:
        """The executors with a pending half-started stop, read once per cycle (job_batch_id) for all of its node
        checks; None (every node reads its own index) until this process has backfilled the set, which this starts.
        Per process, not a stored marker: a record an earlier release wrote (no set entry) before this process started,
        rollback included, is in the set before the set is trusted."""
        global _HALF_STARTED_STOP_BACKFILL
        backfill = _HALF_STARTED_STOP_BACKFILL
        if backfill is None or (backfill.done() and (backfill.cancelled() or backfill.exception() is not None)):
            backfill = _HALF_STARTED_STOP_BACKFILL = asyncio.ensure_future(
                self.redis_service.backfill_half_started_stop_executors()
            )
        if not backfill.done():
            return None
        read = _HALF_STARTED_STOP_EXECUTORS_READS.get(job_batch_id) if job_batch_id else None
        if read is None:
            read = asyncio.ensure_future(
                asyncio.wait_for(
                    self.redis_service.half_started_stop_executors(), timeout=_STOPPED_BY_RECOVERY_MARK_TIMEOUT_SEC
                )
            )
            if job_batch_id:
                _HALF_STARTED_STOP_EXECUTORS_READS[job_batch_id] = read
                while len(_HALF_STARTED_STOP_EXECUTORS_READS) > _HALF_STARTED_STOP_EXECUTORS_READS_KEPT:
                    _HALF_STARTED_STOP_EXECUTORS_READS.pop(next(iter(_HALF_STARTED_STOP_EXECUTORS_READS)))

                def drop_failed(done: asyncio.Future) -> None:
                    # a failed read is not kept for the cycle: the next node check reads again
                    if (done.cancelled() or done.exception() is not None) and (
                        _HALF_STARTED_STOP_EXECUTORS_READS.get(job_batch_id) is done
                    ):
                        _HALF_STARTED_STOP_EXECUTORS_READS.pop(job_batch_id)

                read.add_done_callback(drop_failed)
        # shielded: one node check's deadline does not cancel the read the cycle's other checks share
        return await asyncio.shield(read)

    async def retry_pending_half_started_stops(
        self, *, executor_info: ExecutorSSHInfo, private_key: str | None, default_extra: dict[str, Any]
    ) -> None:
        """Retry every pending stop on this executor, whatever the node's current rental: a pod deleted or reassigned
        since its failed start is no longer listed, but its old run may still write without its mount."""
        flagged = await self._half_started_stop_executors(default_extra.get("job_batch_id"))
        if flagged is not None and executor_info.uuid not in flagged:
            return
        index = f"{HALF_STARTED_STOP_INDEX_PREFIX}{executor_info.uuid}"
        pending = await asyncio.wait_for(self.redis_service.hgetall(index), timeout=_STOPPED_BY_RECOVERY_MARK_TIMEOUT_SEC)
        if flagged is not None and not pending:
            # a stale entry (its last record dropped while the backfill added it): one read, then it is gone
            await asyncio.wait_for(
                self.redis_service.forget_half_started_stop(executor_info.uuid, None),
                timeout=_STOPPED_BY_RECOVERY_MARK_TIMEOUT_SEC,
            )
            return
        # all at once, each under its own pod lock: one slow stop cannot use up the check's budget for the others
        fields = [member.decode() if isinstance(member, bytes) else str(member) for member in pending or {}]
        await asyncio.gather(
            *(
                self.retry_half_started_stop(
                    executor_info=executor_info,
                    private_key=private_key,
                    pod_id=pod_id,
                    container_id=container_id,
                    default_extra=default_extra,
                )
                for pod_id, _, container_id in (field.partition(":") for field in fields)
            )
        )

    async def _bring_up_existing_container(
        self,
        *,
        executor_info: ExecutorSSHInfo,
        private_key: str,
        docker_client: RentalDockerSdkClient,
        ssh_client: asyncssh.SSHClientConnection,
        container_name: str,
        local_volume_path: str | None,
        pod_id: str,
        default_extra: dict[str, Any],
        remount: bool = True,
        network: str | None = None,
        connect_own_ssh: Callable[[], Any] | None = None,
        start_lock_ssh: Callable[[], Any] | None = None,
        deadline: float | None = None,
        executor_apply: Callable[[], Awaitable[bool]] | None = None,
        start_timeout: int | None = None,
    ) -> None:
        """`docker start` plus :meth:`_restore_mount_and_sshd_after_start`, on clients the caller already
        holds — the undo of a failed edit (``_EditSwap.restore``), whose SSH session is open anyway. ``network``: the
        pod's own bridge, named after the pod, never after the kept name the undo starts the container by (F-39).
        ``connect_own_ssh``: the pod bridge's guard, renewals and release run on connections it opens, so the undo's
        own reads (what Docker reports for the pod) keep ``ssh_client``'s session. ``start_lock_ssh``: the connection the
        pod's host start lock is held over (one dialled now without it). ``deadline``: the undo's, which the guard ends
        before. ``executor_apply``: the edit's own, on an executor that writes its rules (DAH-6855), so the undo's guard
        only reads them back, as the edit's create did. ``start_timeout``: Docker's time to answer the start, the
        client's own without it."""
        network = network or rental_network_for(container_name)
        starts: list[asyncio.Future] = []

        async def _start() -> None:
            # shielded: the SDK call runs in a thread a cancel (the undo's deadline) cannot stop; the cleanup drains it
            starts.append(
                asyncio.ensure_future(
                    run_logged_rental_docker_sdk_operation(
                        operation="start_container",
                        log_extra=default_extra,
                        # by id: a container that took the name since the read is not this undo's to run
                        call=lambda: docker_client.start(
                            container_name=container_id,
                            network=network,
                            network_id=network_id,
                            timeout=start_timeout,
                        ),
                        container_name=container_name,
                    )
                )
            )
            await asyncio.shield(starts[-1])

        # under the pod's lock like start_existing_container: a pending stop's retry cannot probe the container
        # unmounted and then stop it after this undo restarted and remounted it
        # kept from every reaper from its guard until the started container references it
        async with _pod_bridge_held(network, connect_own_ssh, deadline) as bridge_hold:
            async with self._pod_start_exclusion(executor_info, private_key, pod_id, start_lock_ssh):
                # unreadable state or id fails the undo before any start, like start_existing_container: a start the
                # cleanup below could not follow by id would leave the pod up without its remount. The id is read first and
                # everything after goes by it, so a container that takes the name meanwhile is neither judged nor remounted
                container_id = await _container_id_to_start(docker_client, container_name)
                before = await docker_client.inspect_container_state(container_name=container_id)
                stopped_before = not before.running and not before.restarting
                # before any start, outside the cleanup: a refused guard leaves the pod as it was (DAH-6737). No hold here:
                # the edit's failure handler decides it with the reply's code (a pod our undo left down is not the host's)
                network_id = await self._guard_pod_network_before_start(
                    docker_client=docker_client,
                    ssh_client=ssh_client,
                    network=network,
                    default_extra=default_extra,
                    hold=bridge_hold,
                    deadline=deadline,
                    executor_apply=executor_apply,
                )
                try:
                    try:
                        await _start()
                    except Exception as exc:
                        # park's `docker stop` can leave the vloopback mountpoint dir behind, so the parked
                        # container's own start fails on "file exists" and the customer's pod stays down
                        # (pod 6577912c, 22 Oct). Same repair as the create retry: rmdir only an empty,
                        # unmounted mountpoint, then start once more.
                        if not _is_stale_vloopback_mountpoint_error(str(exc)):
                            raise
                        if not await self._repair_stale_mountpoint_of_container_volume(
                            ssh_client, container_id, default_extra
                        ):
                            raise
                        await _start()
                    # a failed SSH bootstrap is logged, not undone: the original may still serve its workload or its own
                    # sshd, and billing follows what Docker reports for the pod (_observed_pod_state), not this step
                    await self._restore_mount_and_sshd_after_start(
                        docker_client=docker_client,
                        ssh_client=ssh_client,
                        container_name=container_id,
                        local_volume_path=local_volume_path,
                        pod_id=pod_id,
                        default_extra=default_extra,
                        remount=remount,
                        record_start=stopped_before,
                    )
                except (asyncio.CancelledError, Exception):
                    # a start that lands after the cancel would leave the pod up without its remount: drained and put
                    # back down before the lock is released, like start_existing_container
                    if stopped_before:
                        await _cleanup_to_completion(
                            self._stop_after_failed_start(
                                docker_client=docker_client,
                                executor_info=executor_info,
                                private_key=private_key,
                                container_id=container_id,
                                container_name=container_name,
                                local_volume_path=local_volume_path,
                                pod_id=pod_id,
                                starts=starts,
                                default_extra=default_extra,
                            )
                        )
                    raise

    async def _restore_mount_and_sshd_after_start(
        self,
        *,
        docker_client: RentalDockerSdkClient,
        ssh_client: asyncssh.SSHClientConnection,
        container_name: str,
        local_volume_path: str | None,
        pod_id: str,
        default_extra: dict[str, Any],
        remount: bool = True,
        record_start: bool = False,
    ) -> None:
        """What a bare ``docker start`` drops: the gocryptfs plaintext mount (remounted with
        ``allow_init=False`` — an existing volume is never re-initialised) and the sshd. Shared by
        ``start_existing_container`` and the undo of a failed edit. ``remount=False`` (a kept container that
        ran unmounted, its files in its own layer) skips the remount, which would hide them. ``record_start``: the
        caller saw the container stopped before its own start, so this start is the validator's (a no-op start of a
        running container, or a remount alone, records nothing)."""
        encrypted_volume_name = remount and await self._encrypted_local_volume_name(
            docker_client,
            container_name,
        )
        if encrypted_volume_name:
            if not local_volume_path:
                raise RuntimeError(
                    f"{container_name} holds an encrypted volume but no plaintext path "
                    "was supplied; refusing to remount it at a guessed path"
                )
            await self.setup_encrypted_local_volume(
                ssh_client=ssh_client,
                container_name=container_name,
                plaintext_path=local_volume_path,
                volume_name=encrypted_volume_name,
                pod_id=pod_id,
                log_tag=f"start_container_{pod_id}",
                log_extra=default_extra,
                allow_init=False,
            )
            if record_start:
                await _record_validator_start(ssh_client, container_name)
        ssh_bootstrap_ok = await self.install_open_ssh_server_and_start_ssh_service_with_rental_docker(
            docker_client=docker_client,
            container_name=container_name,
            log_tag=f"start_container_{pod_id}",
            log_extra=default_extra,
            ssh_client=ssh_client,
        )
        if encrypted_volume_name:
            # the executor's start watcher skips encrypted pods (no SSH before the remount): bring the platform
            # Jupyter back here, after it, with the token and port run_jupyter.sh saved (DAH-6379)
            with contextlib.suppress(asyncssh.Error, OSError, TimeoutError):
                await ssh_client.run(
                    f"/usr/bin/docker exec -d -u 0 {shlex.quote(container_name)} sh -c "
                    f"{shlex.quote(_JUPYTER_RESTART_CMD)}",
                    check=False,
                    timeout=30,
                )
        if not ssh_bootstrap_ok:
            # read off this start's time: the start (and a remount) already took, and a caller's deadline cutting a
            # slow read would count as a failed start, which stops a remounted pod
            task = asyncio.create_task(self._log_failed_bootstrap(ssh_client, container_name, default_extra))
            _BOOTSTRAP_DIAGNOSTICS.add(task)
            task.add_done_callback(_BOOTSTRAP_DIAGNOSTICS.discard)
        logger.info(
            _m(
                "Started Docker Container",
                extra=get_extra_info(
                    {**default_extra, "container_name": container_name}
                ),
            ),
        )

    async def recover_pod_after_stale_vloopback_mount(
        self,
        *,
        ssh_client: asyncssh.SSHClientConnection,
        executor_info: ExecutorSSHInfo,
        miner_hotkey: str,
        private_key: str,
        container_name: str,
        pod_id: str,
        container_error: str | None,
        local_volume_path: str | None,
        default_extra: dict[str, Any],
        recorded_id: str | None = None,
    ) -> bool:
        # DAH-2306: bring back a still-rented pod the host could not auto-restart after a reboot.
        # The reboot leaves the vloopback mountpoint dir behind, dockerd's `unless-stopped` restart
        # hits the plugin's "file exists" and the container stays down until the rental ends. Only
        # that exact failure is recovered: a pod stopped on purpose exits with an empty State.Error
        # and never matches, so a customer's stop is never overridden.
        # ticket-0729: the same pod can first be stuck behind an orphaned shim of its own old task;
        # that shim is cleared below, then the stale-mountpoint repair runs as usual.
        # DAH-5834: a start that failed on the old run's leftover cgroup records that error itself,
        # so it opens recovery too; the start below clears the cgroup and tries once more.
        orphaned_task_id = _orphaned_task_id(container_error or "")
        stale_cgroup = _is_stale_container_cgroup_error(container_error or "")
        if not container_error or not (
            orphaned_task_id or stale_cgroup or _is_stale_vloopback_mountpoint_error(container_error)
        ):
            return False
        # one recovery per pod at a time: a second check cycle acting on the same stale verdict
        # could otherwise stop or kill what the first one has just started
        if container_name in self._pods_in_recovery:
            return False
        self._pods_in_recovery.add(container_name)
        try:
            return await self._recover_pod(
                ssh_client=ssh_client,
                executor_info=executor_info,
                miner_hotkey=miner_hotkey,
                private_key=private_key,
                container_name=container_name,
                pod_id=pod_id,
                orphaned_task_id=orphaned_task_id,
                stale_cgroup=stale_cgroup,
                local_volume_path=local_volume_path,
                default_extra=default_extra,
                recorded_id=recorded_id,
            )
        finally:
            self._pods_in_recovery.discard(container_name)

    async def _recover_pod(
        self,
        *,
        ssh_client: asyncssh.SSHClientConnection,
        executor_info: ExecutorSSHInfo,
        miner_hotkey: str,
        private_key: str,
        container_name: str,
        pod_id: str,
        orphaned_task_id: str | None,
        local_volume_path: str | None,
        default_extra: dict[str, Any],
        stale_cgroup: bool = False,
        recorded_id: str | None = None,
    ) -> bool:
        log_extra = {**default_extra, "container_name": container_name}
        # every docker step goes by the recorded id, and the start refuses another container under the name
        pod_name, container_name = container_name, recorded_id or container_name
        try:
            encryption_state = await self._local_volume_encryption_state(
                ssh_client, container_name
            )
            if encryption_state is _VolumeEncryptionState.UNKNOWN or (
                encryption_state is _VolumeEncryptionState.ENCRYPTED
                and not _can_remount_encrypted_volume(local_volume_path)
            ):
                logger.warning(
                    _m(
                        "POD_STALE_MOUNT_RECOVERY_SKIPPED_ENCRYPTED_VOLUME",
                        extra=get_extra_info({
                            **log_extra,
                            "volume_encryption_state": encryption_state.value,
                        }),
                    )
                )
                return False
            if orphaned_task_id and not await self._kill_orphaned_task_shim(
                ssh_client, container_name, orphaned_task_id, log_extra
            ):
                return False
            repaired_volume = await self._repair_stale_mountpoint_of_container_volume(
                ssh_client,
                container_name,
                log_extra,
            )
        except TimeoutError:
            # a command that did not finish in time is not a dead SSH transport: report it here so
            # the check keeps its POD_NOT_RUNNING verdict instead of turning it into
            # EXECUTOR_TRANSPORT_UNREACHABLE and dropping the penalty.
            logger.warning(
                _m(
                    "POD_STALE_MOUNT_RECOVERY_TIMED_OUT",
                    extra=get_extra_info(log_extra),
                )
            )
            return False
        # an orphaned-shim or leftover-cgroup pod may have no stale mountpoint at all; its start is the test
        if not repaired_volume and not orphaned_task_id and not stale_cgroup:
            logger.warning(
                _m(
                    "POD_STALE_MOUNT_RECOVERY_REPAIR_FAILED",
                    extra=get_extra_info(log_extra),
                )
            )
            return False

        log_extra = {**log_extra, "local_volume": repaired_volume}
        try:
            known_hosts_policy = await self._prepare_known_hosts_policy(
                executor_info,
                miner_hotkey,
                log_extra,
            )
            require_rental_docker_ssh_host_key(executor_info)
            start = partial(
                self.start_existing_container,
                executor_info=executor_info,
                private_key=private_key,
                known_hosts_policy=known_hosts_policy,
                container_name=pod_name,
                local_volume_path=local_volume_path,
                pod_id=pod_id,
                default_extra=log_extra,
                miner_hotkey=miner_hotkey,
                expected_id=recorded_id,
            )
            with node_owner(miner_hotkey):  # a hostname node's DNS counts against its miner
                try:
                    await start()
                except Exception as exc:
                    # 5 Nov: after a host Docker restart both pods' starts failed on the old run's
                    # leftover cgroup until a reboot recreated them; clear it and start once more
                    if not _is_stale_container_cgroup_error(str(exc)) or not await self._remove_stale_container_cgroup(
                        ssh_client, container_name, log_extra
                    ):
                        raise
                    await start()
        except asyncio.CancelledError:
            # the whole check runs under an outer timeout, so a cancellation can land between
            # `docker start` and the gocryptfs remount and leave the container up with its
            # plaintext path unmounted — exactly the state the Exception branch below stops. The
            # stop runs to completion even when the deadline cancels it mid-way; the cancellation
            # itself still propagates.
            await _cleanup_to_completion(self._stop_half_recovered_container(ssh_client, container_name))
            raise
        except Exception as exc:
            # read exit code and log tail before the stop: an entrypoint that dies at once makes the
            # remount's `docker exec` fail, and that error alone does not say why the workload died
            try:
                diagnostics = await self._bounded_death_diagnostics(ssh_client, container_name)
            finally:
                container_stopped = await _cleanup_to_completion(
                    self._stop_half_recovered_container(ssh_client, container_name)
                )
            logger.error(
                _m(
                    "POD_STALE_MOUNT_RECOVERY_START_FAILED",
                    extra=get_extra_info({
                        **log_extra,
                        **diagnostics.to_log_fields(),
                        "error": str(exc),
                        "container_stopped": container_stopped,
                    }),
                )
            )
            return False

        # a start that did not stick (pod da05c116, 30 Oct: exit 126, restart loop) is not a
        # recovery: log it truthfully with the container's exit code and logs
        diagnostics = await self._bounded_death_diagnostics(ssh_client, container_name)
        if diagnostics.status is not None and diagnostics.status != "running":
            logger.error(
                _m(
                    "POD_STALE_MOUNT_RECOVERY_NOT_RUNNING",
                    extra=get_extra_info({**log_extra, **diagnostics.to_log_fields()}),
                )
            )
            # A restarting container still returns True: the caller's `docker ps` re-read counts it as
            # running, exactly as before this log existed. Whether a crash loop under the renter's own
            # image is penalised is the penalty owners' call, not this recovery's (lium-io #1534).
            return diagnostics.status == "restarting"

        logger.info(
            _m("POD_STALE_MOUNT_RECOVERED", extra=get_extra_info(log_extra))
        )
        return True

    async def recover_parked_pod_container(
        self,
        *,
        ssh_client: asyncssh.SSHClientConnection,
        executor_info: ExecutorSSHInfo,
        miner_hotkey: str,
        private_key: str,
        container_name: str,
        pod_id: str,
        local_volume_path: str | None,
        default_extra: dict[str, Any],
        stopped_by_recovery: bool = False,
        recorded_id: str | None = None,
    ) -> bool:
        """Give a stranded ``<name>__prev`` its name back and start it. True once renamed and started.

        A reboot or edit whose undo never ran (cancelled, SSH lost, validator restarted) leaves the
        pod's only container parked and stopped with no ``<name>``; only the pod's next create used
        to rename it back (``_EditSwap.park``), so the renter stayed down until then. The caller has
        made sure no create for the pod is in flight and bounds the call well inside the create lock.
        A start that fails leaves the container stopped and parked again, so the next cycle retries;
        only a stale-mount or leftover-cgroup start error keeps the name, for the pod recovery to repair it.
        ``stopped_by_recovery`` (the pod's STOPPED_BY_RECOVERY mark): a lone stopped ``<name>`` is
        started as well, since a recovery of ours stopped it or renamed it back without an answer.
        A lone ``<name>__stopped`` this process parked (a stop whose mark could not be written) gets its
        STOPPED mark before the rename, so the attribution outlives a start that fails and parks it again;
        one it has no record of is treated as any parked pod, since the name alone is forgeable.
        ``recorded_id``: the container created for the pod; any other container found is left as it is.
        """
        parked = f"{container_name}{EDIT_PARKED_SUFFIX}"
        stopped_anchor = f"{container_name}{RECOVERY_STOPPED_SUFFIX}"
        q_name, q_parked = shlex.quote(container_name), shlex.quote(parked)
        log_extra = {**default_extra, "container_name": container_name, "parked": parked}
        try:
            listed = await ssh_client.run(
                f'/usr/bin/docker ps -a --no-trunc --format "{{{{.ID}}}} {{{{.Names}}}}" '
                f"--filter name=^{q_name}$ --filter name=^{q_parked}$ --filter name=^{shlex.quote(stopped_anchor)}$",
                timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC,
            )
            rows = [line.split() for line in (listed.stdout or "").splitlines() if line.strip()]
            expected = [[[parked]], [[stopped_anchor]]] + ([[[container_name]]] if stopped_by_recovery else [])
            if listed.exit_status != 0 or [row[1:] for row in rows] not in expected:
                return False
            container_id, current_name = rows[0][0], rows[0][1]
            if recorded_id and container_id != recorded_id:
                return False
            # from here by its id: a container renamed into its place meanwhile is never read, renamed or started
            encryption_state = await self._local_volume_encryption_state(ssh_client, container_id)
            if encryption_state is _VolumeEncryptionState.UNKNOWN or (
                encryption_state is _VolumeEncryptionState.ENCRYPTED
                and not _can_remount_encrypted_volume(local_volume_path)
            ):
                logger.warning(
                    _m(
                        "POD_PARKED_CONTAINER_RECOVERY_SKIPPED_ENCRYPTED_VOLUME",
                        extra=get_extra_info(
                            {**log_extra, "volume_encryption_state": encryption_state.value}
                        ),
                    )
                )
                return False
            # before the rename: a failure here must leave the container parked, where this
            # recovery finds it again next cycle
            known_hosts_policy = await self._prepare_known_hosts_policy(
                executor_info, miner_hotkey, log_extra
            )
            require_rental_docker_ssh_host_key(executor_info)
            if current_name == parked:
                # before the rename: should its reply and the park-again below both be lost with the
                # SSH transport, the next cycle still knows the stopped <name> is ours to start. Never over
                # a stop's mark (unless a start since cleared it and only its delete is late): it is the
                # only evidence the pod is down by our hand, so a start the renter breaks again and again
                # must not turn it into a failed check of the host
                mark = await asyncio.wait_for(
                    self.redis_service.get(f"{STOPPED_BY_RECOVERY_PREFIX}{pod_id}"),
                    timeout=_STOPPED_BY_RECOVERY_MARK_TIMEOUT_SEC,
                )
                if pod_id in _RECOVERY_MARK_CLEANUPS or (
                    mark.decode() if isinstance(mark, bytes) else mark
                ) != STOPPED_BY_RECOVERY_STOPPED:
                    await self._mark_stopped_by_recovery(pod_id, STOPPED_BY_RECOVERY_RENAMING)
            elif current_name == stopped_anchor:
                # only our own record of the park attributes it (the name is forgeable): this process's set, or the
                # stop's mark once its background retry landed (it survives a restart); an anchor with neither is
                # renamed back like a __prev
                try:
                    mark = await asyncio.wait_for(
                        self.redis_service.get(f"{STOPPED_BY_RECOVERY_PREFIX}{pod_id}"),
                        timeout=_STOPPED_BY_RECOVERY_MARK_TIMEOUT_SEC,
                    )
                    ours = await _unmarked_recovery_stop_known(pod_id) or (
                        mark.decode() if isinstance(mark, bytes) else mark
                    ) == STOPPED_BY_RECOVERY_STOPPED
                    await self._mark_stopped_by_recovery(
                        pod_id, STOPPED_BY_RECOVERY_STOPPED if ours else STOPPED_BY_RECOVERY_RENAMING
                    )
                    await _drop_unmarked_recovery_stop(pod_id)
                except Exception:
                    return False
        except TimeoutError:
            logger.warning(_m("POD_PARKED_CONTAINER_RECOVERY_TIMED_OUT", extra=get_extra_info(log_extra)))
            return False
        if current_name != container_name:
            try:
                renamed = await ssh_client.run(
                    f"/usr/bin/docker rename {shlex.quote(container_id)} {q_name}",
                    timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC,
                )
            except (asyncio.CancelledError, Exception) as exc:
                # the reply is lost, not necessarily the rename: park the container again by its own id
                # (a no-op when the rename never applied), so the next cycle still finds it parked
                parked_again = await _cleanup_to_completion(self._park_by_id(ssh_client, container_id, parked))
                logger.warning(
                    _m(
                        "POD_PARKED_CONTAINER_RENAME_UNANSWERED",
                        extra=get_extra_info({**log_extra, "error": repr(exc), "parked_again": parked_again}),
                    )
                )
                if not isinstance(exc, TimeoutError):
                    raise
                return False
            if renamed.exit_status != 0:
                logger.warning(
                    _m(
                        "POD_PARKED_CONTAINER_RENAME_FAILED",
                        extra=get_extra_info({**log_extra, "error": (renamed.stderr or "").strip()}),
                    )
                )
                return False
            logger.warning(_m("POD_PARKED_CONTAINER_RENAMED_BACK", extra=get_extra_info(log_extra)))
        try:
            # the unclean stop left the volume's mountpoint dir behind; without this the first start
            # fails with "file exists" and waits a cycle for the stale-mount recovery (ticket-0729)
            await self._repair_stale_mountpoint_of_container_volume(ssh_client, container_id, log_extra)
            with node_owner(miner_hotkey):
                await self.start_existing_container(
                    executor_info=executor_info,
                    private_key=private_key,
                    known_hosts_policy=known_hosts_policy,
                    container_name=container_name,
                    local_volume_path=local_volume_path,
                    pod_id=pod_id,
                    default_extra=log_extra,
                    miner_hotkey=miner_hotkey,
                    expected_id=container_id,
                )
        except (asyncio.CancelledError, Exception) as exc:
            # as in the stale-mount recovery: a cancellation between `docker start` and the remount
            # would leave the pod up with its plaintext path unmounted
            cancelled = isinstance(exc, asyncio.CancelledError)
            parked_again = await _cleanup_to_completion(
                self._put_back_parked_container(ssh_client, container_id, parked, None if cancelled else str(exc))
            )
            if cancelled:
                raise
            logger.error(
                _m(
                    "POD_PARKED_CONTAINER_START_FAILED",
                    extra=get_extra_info({**log_extra, "error": str(exc), "parked_again": parked_again}),
                )
            )
            return False
        await self._clear_stopped_by_recovery(pod_id)
        return True

    async def unmarked_stop_parked(
        self, ssh_client: asyncssh.SSHClientConnection, container_name: str, pod_id: str
    ) -> bool:
        """True while a pod this process stopped without its mark is still parked, stopped, as <name>__stopped."""
        if not await _unmarked_recovery_stop_known(pod_id):
            return False
        anchor = await ssh_client.run(
            f"/usr/bin/docker inspect -f '{{{{.State.Running}}}}' {shlex.quote(container_name + RECOVERY_STOPPED_SUFFIX)}",
            timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC,
        )
        return anchor.exit_status == 0 and (anchor.stdout or "").strip() == "false"

    async def _clear_stopped_by_recovery(self, pod_id: str) -> None:
        """Delete the mark, bounded like its write; a failed delete is retried in the background."""
        await _drop_unmarked_recovery_stop(pod_id)
        await _cancel_recovery_mark_cleanup_and_wait(pod_id)  # a pending write retry must not re-mark a pod started since
        key = f"{STOPPED_BY_RECOVERY_PREFIX}{pod_id}"

        async def delete() -> bool:
            try:
                await asyncio.wait_for(self.redis_service.delete(key), timeout=_STOPPED_BY_RECOVERY_MARK_TIMEOUT_SEC)
                return True
            except asyncio.CancelledError:
                raise
            except Exception:
                return False

        if not await delete():
            _retry_recovery_mark_in_background(pod_id, delete, "POD_RECOVERY_MARK_CLEAR_FAILED")

    def _retry_stopped_mark_in_background(self, pod_id: str) -> None:
        # the write that failed before the park, retried until it lands: once in Redis, a validator restart no longer
        # loses the attribution (lio#1827 review). Cancelled by any later mark write or clear of the pod.
        async def write() -> bool:
            try:
                await asyncio.wait_for(
                    self.redis_service.set(f"{STOPPED_BY_RECOVERY_PREFIX}{pod_id}", STOPPED_BY_RECOVERY_STOPPED),
                    timeout=_STOPPED_BY_RECOVERY_MARK_TIMEOUT_SEC,
                )
                return True
            except asyncio.CancelledError:
                raise
            except Exception:
                return False

        _retry_recovery_mark_in_background(
            pod_id, write, "POD_RECOVERY_MARK_WRITE_FAILED", first_delay=_STOPPED_BY_RECOVERY_WRITE_RETRY_SEC
        )

    async def forget_recovery_stop(self, pod_id: str) -> None:
        """Drop this process's pending mark retry and park record of a pod seen running again or gone: either,
        left behind, would attribute a later provider stop to the recovery (lio#1827 review). The caller holds the
        pod's create lock and saw it under that lock, so no recovery of the pod runs between that read and this."""
        await _cancel_recovery_mark_cleanup_and_wait(pod_id)
        await _drop_unmarked_recovery_stop(pod_id)

    async def recovery_stop_pending(self, pod_id: str) -> bool:
        """True while this validator holds a pending mark retry or a park record of the pod."""
        return pod_id in _RECOVERY_MARK_CLEANUPS or await _unmarked_recovery_stop_known(pod_id)

    async def unmounted_stop_outcome(self, pod_id: str) -> str | None:
        """Pop the outcome of this pod's last unmounted-pod stop: "stopped", "failed" (docker refused) or "unknown"."""
        return _UNMOUNTED_STOP_OUTCOMES.pop(pod_id, None)

    async def _mark_stopped_by_recovery(self, pod_id: str, value: str) -> None:
        # bounded: RedisService.set waits on a process-wide lock, and the recovery must end inside
        # the create lock
        _cancel_recovery_mark_cleanup(pod_id)
        await asyncio.wait_for(
            self.redis_service.set(f"{STOPPED_BY_RECOVERY_PREFIX}{pod_id}", value),
            timeout=_STOPPED_BY_RECOVERY_MARK_TIMEOUT_SEC,
        )

    async def _put_back_parked_container(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        container_id: str,
        parked: str,
        start_error: str | None,
    ) -> bool:
        # stop a half-started container, then park it again by its own id so the next cycle's
        # recovery retries; a stale-mount or leftover-cgroup start error keeps the name for the pod recovery,
        # which repairs exactly those
        stopped = await self._stop_half_recovered_container(ssh_client, container_id)
        if not stopped or (
            start_error
            and (_is_stale_vloopback_mountpoint_error(start_error) or _is_stale_container_cgroup_error(start_error))
        ):
            return False
        return await self._park_by_id(ssh_client, container_id, parked)

    async def _park_by_id(
        self, ssh_client: asyncssh.SSHClientConnection, container_id: str, parked: str
    ) -> bool:
        with contextlib.suppress(Exception):
            result = await ssh_client.run(
                f"/usr/bin/docker rename {shlex.quote(container_id)} {shlex.quote(parked)}",
                timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC,
            )
            return getattr(result, "exit_status", 1) == 0
        return False

    async def encrypted_volume_mount_missing(
        self, ssh_client: asyncssh.SSHClientConnection, container_name: str, plaintext_path: str | None
    ) -> bool:
        """True when a running pod container holds an encrypted volume at /lium-cipher but no
        gocryptfs mount of it at ``plaintext_path``: a bare ``docker start`` (by hand, or dockerd's
        restart policy) brought it up, so the renter's workspace is an empty dir and writes to it
        land unencrypted on the host disk. Only a mount of /lium-cipher counts, never another
        gocryptfs mount in the pod; with ``plaintext_path`` unknown, one at any destination does.
        False when it cannot tell."""
        q_name = shlex.quote(container_name)
        probed = await ssh_client.run(
            f"/usr/bin/docker inspect {q_name} "
            "--format '{{range .Mounts}}{{println .Destination}}{{end}}' && echo ---- && "
            f"/usr/bin/docker exec {q_name} cat /proc/mounts",
            timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC,
        )
        if getattr(probed, "exit_status", 1) != 0 or "\n----\n" not in (probed.stdout or ""):
            return False
        destinations, mounts = (probed.stdout or "").split("\n----\n", 1)
        if _LIUM_CIPHER_MOUNT not in destinations.split():
            return False
        expected = os.path.normpath(plaintext_path) if plaintext_path else None
        listed = any(
            len(fields) > 2
            and fields[0] == _LIUM_CIPHER_MOUNT
            and fields[2] == "fuse.gocryptfs"
            and (expected is None or os.path.normpath(fields[1]) == expected)
            for fields in (line.split() for line in mounts.splitlines())
        )
        if not listed or expected is None:
            return not listed
        # a dead gocryptfs daemon keeps its /proc/mounts entry; only the path's own ENOTCONN tells
        stat = await ssh_client.run(
            f"/usr/bin/docker exec {q_name} stat -c %i {shlex.quote(expected)}",
            timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC,
        )
        return _ENOTCONN_TEXT in f"{getattr(stat, 'stdout', '') or ''}{getattr(stat, 'stderr', '') or ''}"

    async def restore_volume_mount_of_running_container(
        self,
        *,
        ssh_client: asyncssh.SSHClientConnection,
        executor_info: ExecutorSSHInfo,
        private_key: str | None,
        container_name: str,
        pod_id: str,
        local_volume_path: str | None,
        default_extra: dict[str, Any],
        container_id: str | None = None,
    ) -> bool:
        """Remount a running pod's encrypted volume (never re-initialised) and its sshd, what
        ``start_existing_container`` adds after a start. True once remounted. Anything else stops the
        container, a cancellation (the recovery deadline) included: left up without its mount, the
        pod takes the renter's writes unencrypted onto the host disk. The stop is marked first
        (STOPPED_BY_RECOVERY, or parked as ``<name>__stopped`` when the mark cannot be written), so the
        next cycle's ``recover_parked_pod_container`` starts the pod with its mount once the
        plaintext path is known. ``container_id``: the container the caller checked, remounted and stopped by it."""
        _UNMOUNTED_STOP_OUTCOMES.pop(pod_id, None)  # only this call's stop is reported
        # under the pod's shared lock, like a start: a pending stop's retry that read the pod unmounted must not stop it
        # once this remount restored it. The two locks of _pod_start_exclusion, the Redis one entered before the try so
        # it is still held by the cleanup's stop below when the host lock cannot be taken
        async with AsyncExitStack() as exclusion:
            redis_held = await exclusion.enter_async_context(
                self.redis_service.pod_start_stop_lock(_half_started_stop_slot(executor_info, pod_id))
            )
            host_held = False
            try:
                # inside the try: a pod whose host start lock cannot be taken is not left up unmounted either
                if private_key:
                    await exclusion.enter_async_context(
                        self._hold_pod_start_host_lock(executor_info, private_key, pod_id)
                    )
                    host_held = True
                # never at a guessed path, and only with the secret the volume was made with
                if not private_key or not _can_remount_encrypted_volume(local_volume_path):
                    raise RuntimeError("no usable plaintext path, master secret or SSH key to remount with")
                async with self.rental_docker_client_factory.connect(
                    executor_info=executor_info,
                    private_key=private_key,
                ) as docker_client:
                    await self._restore_mount_and_sshd_after_start(
                        docker_client=docker_client,
                        ssh_client=ssh_client,
                        container_name=container_id or container_name,
                        local_volume_path=local_volume_path,
                        pod_id=pod_id,
                        default_extra=default_extra,
                    )
            except (asyncio.CancelledError, Exception) as exc:
                # with neither lock held, a start may have remounted the pod meanwhile: no stop by name, only of the
                # run still unmounted with no start holding its host lock
                container_stopped = await _cleanup_to_completion(
                    self._mark_and_stop_unmounted_pod(
                        ssh_client,
                        container_name,
                        pod_id,
                        fence_path=None if redis_held or host_held else (local_volume_path or ""),
                        container_id=container_id,
                    )
                )
                logger.error(
                    _m(
                        "POD_VOLUME_MOUNT_RESTORE_FAILED",
                        extra=get_extra_info({
                            **default_extra,
                            "container_name": container_name,
                            "error": repr(exc),
                            "container_stopped": container_stopped,
                        }),
                    )
                )
                if isinstance(exc, asyncio.CancelledError):
                    raise
                return False
        # a mark left by an earlier stop that did not take would later restart a pod the provider stopped
        await self._clear_stopped_by_recovery(pod_id)
        logger.warning(
            _m(
                "POD_VOLUME_MOUNT_RESTORED",
                extra=get_extra_info({**default_extra, "container_name": container_name}),
            )
        )
        return True

    async def _mark_and_stop_unmounted_pod(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        container_name: str,
        pod_id: str,
        fence_path: str | None = None,
        container_id: str | None = None,
    ) -> bool:
        # marked before the stop (at most the mark's 5 s bound), since no later cycle restarts an
        # unmarked pod stopped under its own name, and a stop whose reply is lost may still have
        # applied. When the mark cannot be written the pod is parked instead, which the next
        # cycle's rename-back finds without any mark; parked before the stop, so a stop whose reply
        # is lost with the SSH transport still leaves that anchor.
        try:
            await self._mark_stopped_by_recovery(pod_id, STOPPED_BY_RECOVERY_STOPPED)
            marked = True
        except Exception:
            marked = False
        # parked under the recovery's own suffix, not an edit's __prev: without the mark, the name is what says we stopped it
        parked = f"{container_name}{RECOVERY_STOPPED_SUFFIX}"
        container_name = container_id or container_name  # parked under the pod's name, renamed or stopped by the id
        is_parked = False
        if not marked:
            # recorded in the validator DB before the park, so a validator restart keeps the attribution (F-31).
            # shortcut: with Redis and the DB both down the record lives in this process only until the mark's
            # background retry lands; a validator restart inside that double outage judges the parked pod down.
            if not await _record_unmarked_recovery_stop(pod_id):
                logger.error(_m("POD_UNMOUNTED_STOP_RECORD_IN_MEMORY_ONLY", extra=get_extra_info({"pod_id": pod_id})))
                _UNMARKED_RECOVERY_STOPS_DROPPED_UNLOADED.discard(pod_id)
                _UNMARKED_RECOVERY_STOPS.add(pod_id)
            is_parked = await self._park_by_id(ssh_client, container_name, parked)
            if not is_parked:
                await _drop_unmarked_recovery_stop(pod_id)
            elif not container_id:
                # only a legacy call without an id stops by the parked name, which another container can take meanwhile
                container_name = parked
        outcome = (
            await self._stop_outcome(ssh_client, container_name)
            if fence_path is None
            else await self._fenced_stop_outcome(ssh_client, container_name, pod_id, fence_path)
        )
        _UNMOUNTED_STOP_OUTCOMES[pod_id] = outcome
        if outcome == "failed":
            # docker said it did not stop: the pod still runs, and neither the mark nor the park record may restart
            # or excuse a later provider stop
            if marked:
                await self._clear_stopped_by_recovery(pod_id)
            elif is_parked:
                await _drop_unmarked_recovery_stop(pod_id)
        elif not marked:
            self._retry_stopped_mark_in_background(pod_id)
        return outcome == "stopped"

    async def _remove_stale_container_cgroup(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        container_name: str,
        log_extra: dict[str, Any],
    ) -> bool:
        inspect_result = await ssh_client.run(
            f"/usr/bin/docker inspect {shlex.quote(container_name)} --format '{{{{.Id}}}}'",
            timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC,
        )
        container_id = (inspect_result.stdout or "").strip()
        if getattr(inspect_result, "exit_status", 0) != 0 or not re.fullmatch(r"[0-9a-f]{64}", container_id):
            return False
        removed = await ssh_client.run(
            DockerCommand.remove_stale_container_cgroup(container_id),
            timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC,
        )
        result = (removed.stdout or "").strip()
        logger.info(
            _m(
                "POD_STALE_CGROUP_REMOVED" if result == "removed" else "POD_STALE_CGROUP_RECOVERY_SKIPPED",
                extra=get_extra_info({**log_extra, "result": result}),
            )
        )
        return result == "removed"

    async def _kill_orphaned_task_shim(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        container_name: str,
        orphaned_task_id: str,
        log_extra: dict[str, Any],
    ) -> bool:
        # only the pod's own task, and only while dockerd reports the container not running: the
        # error must name this container's id, so no other container's shim is ever touched
        inspect_result = await ssh_client.run(
            f"/usr/bin/docker inspect {shlex.quote(container_name)} "
            "--format '{{.Id}} {{.State.Status}}'",
            timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC,
        )
        container_id, _, status = (inspect_result.stdout or "").strip().partition(" ")
        if (
            getattr(inspect_result, "exit_status", 0) != 0
            or container_id != orphaned_task_id
            or status not in ("exited", "created")
        ):
            logger.warning(
                _m(
                    "POD_ORPHANED_SHIM_RECOVERY_SKIPPED",
                    extra=get_extra_info({**log_extra, "container_id": container_id, "status": status}),
                )
            )
            return False
        # the command re-reads the state and pins the shim generation on the host itself, so a pod
        # started again since the inspect above (by its provider or another cycle) is left alone
        killed = await ssh_client.run(
            DockerCommand.kill_orphaned_task_shim(container_id),
            timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC,
        )
        result = (killed.stdout or "").strip()
        cleared = result.startswith(("killed ", "no shim"))
        logger.info(
            _m(
                "POD_ORPHANED_SHIM_KILLED" if cleared else "POD_ORPHANED_SHIM_RECOVERY_SKIPPED",
                extra=get_extra_info({**log_extra, "result": result}),
            )
        )
        return cleared

    async def _local_volume_encryption_state(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        container_name: str,
    ) -> _VolumeEncryptionState:
        # whether the pod's rental volume is gocryptfs-encrypted, which recovery may only touch
        # when it knows the plaintext path. An encrypted volume is mounted as the ciphertext at
        # /lium-cipher and the plaintext path the customer actually uses is recorded nowhere on the
        # host; DAH-2545 carries it in the backend's rental-active response. Remounting at the
        # /root default would silently turn a custom path into an ordinary container dir, so
        # writes to it would land unencrypted on the miner's disk. An inspect that does not answer
        # is UNKNOWN rather than ENCRYPTED: recovery stands down either way, but a pod we could not
        # even look at must not be started on the strength of a path we cannot match to a volume.
        inspect_result = await ssh_client.run(
            f"/usr/bin/docker inspect {shlex.quote(container_name)} "
            '--format \'{{range .Mounts}}{{println .Destination}}{{end}}\'',
            timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC,
        )
        if getattr(inspect_result, "exit_status", 0) != 0:
            return _VolumeEncryptionState.UNKNOWN
        if _LIUM_CIPHER_MOUNT in (inspect_result.stdout or "").split():
            return _VolumeEncryptionState.ENCRYPTED
        return _VolumeEncryptionState.PLAIN

    async def _repair_stale_mountpoint_of_container_volume(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        container_name: str,
        log_extra: dict[str, Any],
    ) -> str | None:
        # the volume whose stale mountpoint kept the container down, read off the container itself.
        # `docker inspect` reports mounts of a stopped container, so the real name is taken from the
        # host instead of guessed from pod_id — a pod created through the edit path carries a
        # backend-supplied volume name that no convention derives. Every mount can be offered
        # blindly: repair_stale_vloopback_mountpoint accepts only a vloopback volume whose stale
        # mountpoint dir is unmounted and either empty (removed here) or already gone.
        inspect_result = await ssh_client.run(
            f"/usr/bin/docker inspect {shlex.quote(container_name)} "
            '--format \'{{range .Mounts}}{{if eq .Type "volume"}}{{println .Name}}{{end}}{{end}}\'',
            timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC,
        )
        if getattr(inspect_result, "exit_status", 0) != 0:
            return None

        # every candidate is visited: a sysbox pod has two vloopback volumes (workspace and DinD
        # /var/lib/docker) and a reboot can leave both stale; an absent dir also counts as repaired
        repaired = [
            candidate_volume
            for candidate_volume in (inspect_result.stdout or "").split()
            if await self.repair_stale_vloopback_mountpoint(
                ssh_client,
                candidate_volume,
                {**log_extra, "local_volume": candidate_volume},
            )
        ]
        return repaired[0] if repaired else None

    async def _log_failed_bootstrap(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        container_name: str,
        default_extra: dict[str, Any],
    ) -> None:
        # a bootstrap killed under us (exit 137) is most often the container itself dying or restarting: its
        # State and restart count are the only record of why, the host being the provider's. Not its log tail: the
        # renter's workload keeps running and whatever it prints is the renter's, not the validator log's
        diagnostics = await self._bounded_death_diagnostics(ssh_client, container_name, read_logs=False)
        logger.warning(
            _m(
                "Docker container started but SSH bootstrap did not complete cleanly",
                extra=get_extra_info(
                    {**default_extra, "container_name": container_name, **diagnostics.to_log_fields()}
                ),
            )
        )

    async def _bounded_death_diagnostics(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        container_name: str,
        read_logs: bool = True,
    ) -> ContainerDeathDiagnostics:
        # a hung `docker logs` on the miner's host must not hold back the recovery's verdict or stop;
        # the state read before the hang is kept, so a dead container is not taken for a recovery
        diagnostics = ContainerDeathDiagnostics()
        try:
            return await asyncio.wait_for(
                collect_container_death_diagnostics(ssh_client, container_name, diagnostics, read_logs=read_logs),
                timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC,
            )
        except TimeoutError:
            diagnostics.capture_error = "diagnostics timed out"
            return diagnostics

    async def _stop_half_recovered_container(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        container_name: str,
    ) -> bool:
        # a start that brought the container up but failed afterwards — a gocryptfs remount that did
        # not take — leaves the customer a running pod with an empty plaintext dir, and no later
        # cycle revisits it because recovery only fires on a stopped container. Put it back down so
        # the POD_NOT_RUNNING verdict keeps matching what the customer sees. A no-op when the start
        # itself was what failed.
        return await self._stop_outcome(ssh_client, container_name) == "stopped"

    async def _fenced_stop_outcome(
        self, ssh_client: asyncssh.SSHClientConnection, container_name: str, pod_id: str, plaintext_path: str
    ) -> str:
        """"stopped" only for the run read here, still without its encrypted mount and with no start holding the pod's
        host lock (_fenced_stop_command); "unknown" otherwise, nothing stopped."""
        try:
            read = await ssh_client.run(
                f"/usr/bin/docker inspect -f '{{{{.Id}}}} {{{{.State.StartedAt}}}}' {shlex.quote(container_name)}",
                timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC,
            )
            container_id, _, started_at = (read.stdout or "").strip().partition(" ")
            if getattr(read, "exit_status", 1) != 0 or not re.fullmatch(r"[0-9a-f]{64}", container_id):
                return "unknown"
            fenced = await ssh_client.run(
                _fenced_stop_command(pod_id, container_id, started_at, plaintext_path, 1),
                timeout=_FENCED_STOP_TIMEOUT_SEC,
            )
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - unproven is not stopped
            return "unknown"
        return "stopped" if getattr(fenced, "exit_status", None) == 0 else "unknown"

    async def _stop_outcome(self, ssh_client: asyncssh.SSHClientConnection, container_name: str) -> str:
        """"stopped", "failed" (the container verifiably still runs) or "unknown" (the stop may have applied)."""
        try:
            stop_result = await ssh_client.run(
                f"/usr/bin/docker stop {shlex.quote(container_name)}",
                timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC,
            )
            stop_exit = getattr(stop_result, "exit_status", 1)
            if stop_exit == 0:
                return "stopped"
            # a non-zero exit is no refusal by itself: a signalled CLI or a killed ssh client reports one after a
            # stop that applied, so the container's own state decides
            inspect_result = await ssh_client.run(
                f"/usr/bin/docker inspect -f '{{{{.State.Running}}}}' {shlex.quote(container_name)}",
                timeout=_VLOOPBACK_REPAIR_COMMAND_TIMEOUT_SEC,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            return "unknown"
        if getattr(inspect_result, "exit_status", 1) != 0:
            return "unknown"
        running = (inspect_result.stdout or "").strip()
        if running == "false":
            return "stopped"
        # only a plain error exit is docker refusing; a signalled or killed CLI (no exit code, -1, 128+n) may have
        # left a stop still in its shutdown grace, so "running" then is no refusal
        refused = isinstance(stop_exit, int) and 0 < stop_exit <= 128
        return "failed" if running == "true" and refused else "unknown"


    def _container_deleted(self, payload: ContainerDeleteRequest) -> ContainerDeleted:
        return ContainerDeleted(
            miner_hotkey=payload.miner_hotkey,
            executor_id=payload.executor_id,
            pod_id=payload.pod_id,
            workload_kind=payload.workload_kind,
        )

    def _failed_delete(
        self,
        payload: ContainerDeleteRequest,
        msg: str,
        error_code: FailedContainerErrorCodes = FailedContainerErrorCodes.UnknownError,
    ) -> FailedContainerRequest:
        return FailedContainerRequest(
            miner_hotkey=payload.miner_hotkey,
            executor_id=payload.executor_id,
            pod_id=payload.pod_id,
            workload_kind=payload.workload_kind,
            msg=msg,
            error_type=FailedContainerErrorTypes.ContainerDeletionFailed,
            error_code=error_code,
        )

    def _delete_never_reached_node(self, payload: ContainerDeleteRequest, detail: str) -> FailedContainerRequest:
        """DAH-7816: the delete stopped before any command reached the node. The backend reads every other failed
        delete as the node answering, so a dark node's connect timeout must not share UnknownError with a docker rm
        that timed out on a live node. The headline is the backend's "Executor unreachable" signature."""
        return FailedContainerRequest(
            miner_hotkey=payload.miner_hotkey,
            executor_id=payload.executor_id,
            pod_id=payload.pod_id,
            workload_kind=payload.workload_kind,
            msg="Error: Executor unreachable",
            detail=detail,
            error_type=FailedContainerErrorTypes.ContainerDeletionFailed,
            error_code=FailedContainerErrorCodes.ExecutorUnreachable,
        )

    @dataclass(frozen=True)
    class _ForcedRemoval:
        """What the forced removal established.

        `failure` is the answer to return instead of going on (the container is not known to be
        gone). `confirmed_by_inspect` (DAH-3467): the remove's reply outlived the read timeout and
        an inspect 404 confirmed the container gone; dockerd may still hold its named-volume
        references for a moment, so the volume removes that follow retry "volume is in use".
        """

        failure: FailedContainerRequest | None = None
        confirmed_by_inspect: bool = False

    def _deletion_in_progress(
        self, payload: ContainerDeleteRequest, msg: str
    ) -> FailedContainerRequest:
        # the backend keeps the pod DELETING and re-asks from its retry sweep; no failure event
        return FailedContainerRequest(
            miner_hotkey=payload.miner_hotkey,
            executor_id=payload.executor_id,
            pod_id=payload.pod_id,
            workload_kind=payload.workload_kind,
            msg=msg,
            error_type=FailedContainerErrorTypes.ContainerDeletionFailed,
            error_code=FailedContainerErrorCodes.DeletionInProgress,
        )

    async def _container_status_after_removal_timeout(
        self,
        docker_client: RentalDockerSdkClient,
        payload: ContainerDeleteRequest,
        log: _BoundLog,
    ) -> str | None:
        """What became of a force-remove whose reply outlived the SDK read timeout.

        Polls ``inspect`` by name for up to REMOVE_CONFIRM_TIMEOUT_SECONDS. Returns None once dockerd
        answers 404 (gone), ``"removing"`` when it is still tearing the container down at the end of
        the window, any other ``State.Status`` as soon as it is seen (the container is not being
        removed), or ``"unknown"`` when the inspect itself fails, times out or carries no state.
        Only None lets the delete report success.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + REMOVE_CONFIRM_TIMEOUT_SECONDS
        while True:
            # the window is checked between inspects, so the last inspect may run past the
            # deadline by up to REMOVE_CONFIRM_INSPECT_TIMEOUT_SECONDS (worst case ~75 s in all)
            try:
                status = await asyncio.wait_for(
                    docker_client.container_status(container_name=payload.container_name),
                    REMOVE_CONFIRM_INSPECT_TIMEOUT_SECONDS,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning(
                    "Could not inspect the container after the remove timed out",
                    container_name=payload.container_name,
                    error=str(exc),
                )
                return "unknown"
            if status == "":
                # an inspect body without State.Status: dockerd knows the name but says nothing
                # usable about it — not proof of anything, the delete fails as before
                log.warning(
                    "Inspect after the remove timed out carried no container state",
                    container_name=payload.container_name,
                )
                return "unknown"
            if status is None or status != _DOCKER_REMOVING_STATUS:
                return status
            remaining = deadline - loop.time()
            if remaining <= 0:
                return status
            await asyncio.sleep(min(REMOVE_CONFIRM_POLL_SECONDS, remaining))

    @staticmethod
    def _wipes_volume_before_stop(payload: ContainerDeleteRequest) -> bool:
        return (
            bool(payload.local_volume)
            and payload.workload_kind != WorkloadKind.FILLER
            and settings.POD_VOLUME_WIPE_BEFORE_STOP_ENABLED
        )

    async def _wipe_volume(
        self,
        connect_ssh: Callable[[], AbstractAsyncContextManager[asyncssh.SSHClientConnection]],
        payload: ContainerDeleteRequest,
        log: _BoundLog,
        token: str,
        stage: str,
    ) -> bool:
        # DAH-5101: a pod whose volume holds gigabytes of unwritten data stalls its delete for as
        # long as a slow disk needs to absorb them: dockerd unmounts the volume when the container
        # stops and the unmount flushes it. The rental is over and the volume is removed below, so
        # its files are unlinked first (_wipe_volume_cmd). Never fatal: a failure leaves the delete
        # as it always was.
        fields = dict(container_name=payload.container_name, local_volume=payload.local_volume, stage=stage)
        # DAH-7077: a backup or restore dispatched on the volume holds it until its marker is on the executor;
        # the command's marker check covers it from there. The wipe's own token, taken only when no dispatch
        # holds the volume, refuses every dispatch from now on.
        try:
            locked = await take_storage_volume_lock(self.redis_service, payload.local_volume, token, exclusive=True)
        except Exception as exc:  # noqa: BLE001
            log.warning("Skipped the volume wipe: its storage lock could not be read", error=f"{type(exc).__name__}: {exc}", **fields)
            return False
        if not locked:
            log.info("Skipped the volume wipe: a backup or restore is starting on it", **fields)
            return False
        wiped = False
        try:
            wiped = await self._run_volume_wipe(connect_ssh, payload, log, fields)
        finally:
            if not wiped:
                # the volume keeps its files: a backup may start on it again
                try:
                    await release_storage_volume_lock(self.redis_service, payload.local_volume, token)
                except Exception as exc:  # noqa: BLE001 -- never fatal; the lock's TTL ends it
                    log.warning("Releasing the volume's storage lock failed", error=f"{type(exc).__name__}: {exc}", **fields)
        return wiped

    async def _run_volume_wipe(
        self,
        connect_ssh: Callable[[], AbstractAsyncContextManager[asyncssh.SSHClientConnection]],
        payload: ContainerDeleteRequest,
        log: _BoundLog,
        fields: dict,
    ) -> bool:
        started = time.monotonic()
        try:
            result = await _run_on_own_ssh_connection(
                connect_ssh,
                _wipe_volume_cmd(payload.local_volume, payload.container_name),
                _VOLUME_WIPE_TIMEOUT_SEC,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning(
                "Wiping the volume failed; the delete will wait for the disk",
                error=f"{type(exc).__name__}: {exc}",
                **fields,
            )
            return False
        fields["duration_ms"] = int((time.monotonic() - started) * 1000)
        fields["result"] = (result.stdout or "").strip()
        if getattr(result, "exit_status", 0) != 0:
            log.warning(
                "Wiping the volume failed; the delete will wait for the disk",
                exit_status=getattr(result, "exit_status", None),
                stderr=(result.stderr or "").strip(),
                **fields,
            )
            return False
        log.info("Wiped the volume's files", **fields)
        return True

    async def _terminate_and_wait(
        self,
        connect_ssh: Callable[[], AbstractAsyncContextManager[asyncssh.SSHClientConnection]],
        payload: ContainerDeleteRequest,
        log: _BoundLog,
    ) -> bool:
        # The stop signal and the same grace as _stop_container_gracefully, without the SIGKILL and
        # the unmount `docker stop` ends with: a workload that outlives the grace is wiped once more
        # before the forced removal kills it, so what it wrote after the first wipe is dropped too.
        # Returns False only when `docker wait` itself reported the exit inside the grace; a wait
        # that timed out (124), failed (a Docker API error, a container already gone) or raised
        # counts as still running, and the second wipe on a gone container is harmless. Never fatal.
        try:
            result = await _run_on_own_ssh_connection(
                connect_ssh,
                DockerCommand.terminate_and_wait(payload.container_name, CONTAINER_STOP_GRACE_SECONDS),
                CONTAINER_STOP_GRACE_SECONDS + _OWN_SSH_CONNECTION_MARGIN_SEC,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning(
                "Graceful termination failed; proceeding to forced removal",
                container_name=payload.container_name,
                error=f"{type(exc).__name__}: {exc}",
            )
            return True
        still_running = result.exit_status != 0
        log.info(
            "Sent the stop signal and waited for the container",
            container_name=payload.container_name,
            still_running=still_running,
            exit_status=result.exit_status,
            result=(result.stdout or "").strip(),
        )
        return still_running

    async def _stop_container_gracefully(
        self,
        docker_client: RentalDockerSdkClient,
        payload: ContainerDeleteRequest,
        log: _BoundLog,
    ) -> bool:
        """True once the container is stopped or absent."""
        # DAH-2364: SIGTERM plus a grace window, so the workload exits cleanly before the forced
        # removal. Never fatal — the forced removal stays the single source of truth for deletion.
        # Called directly rather than through run_logged_rental_docker_sdk_operation so that an
        # expected failure — chiefly an already-absent container — is not logged at ERROR and does
        # not raise a false failed-deletion alert.
        # Fillers use a shorter grace window (see FILLER_CONTAINER_STOP_GRACE_SECONDS) so a
        # SIGTERM-ignoring filler cannot outlast the backend's preemption budget.
        stop_grace_seconds = (
            FILLER_CONTAINER_STOP_GRACE_SECONDS
            if payload.workload_kind == WorkloadKind.FILLER
            else CONTAINER_STOP_GRACE_SECONDS
        )

        stop_started = time.monotonic()
        try:
            await docker_client.stop(
                container_name=payload.container_name,
                stop_grace_seconds=stop_grace_seconds,
            )
        except Exception as exc:
            if _is_missing_docker_container_error(exc, payload.container_name):
                log.info(
                    "Graceful stop skipped: container is already absent",
                    container_name=payload.container_name,
                )
            else:
                log.warning(
                    "Graceful container stop failed; proceeding to forced removal",
                    container_name=payload.container_name,
                    error=str(exc),
                )
                return False
            return True

        log.info(
            "Graceful container stop completed",
            container_name=payload.container_name,
            stop_grace_seconds=stop_grace_seconds,
            duration_ms=int((time.monotonic() - stop_started) * 1000),
        )
        return True

    async def _removal_after_read_timeout(
        self,
        docker_client: RentalDockerSdkClient,
        payload: ContainerDeleteRequest,
        log: _BoundLog,
        exc: Exception,
    ) -> _ForcedRemoval | None:
        """The forced removal's outcome once its reply outlived the SDK read timeout.

        DAH-3467: dockerd took the force-remove and has not answered yet, so the container is
        asked about instead of failing a delete that is most likely completing. Returns the
        removal confirmed by inspect, DeletionInProgress while dockerd is still removing it, or
        None when nothing proves the container gone (the caller re-raises the timeout).
        """
        status = await self._container_status_after_removal_timeout(docker_client, payload, log)
        if status is None:
            log.info(
                "Container removal outlived the read timeout; inspect confirms it is gone",
                container_name=payload.container_name,
                error=str(exc),
            )
            return self._ForcedRemoval(confirmed_by_inspect=True)
        if status == _DOCKER_REMOVING_STATUS:
            log.info(
                "Container deletion is still in progress after the read timeout",
                container_name=payload.container_name,
                error=str(exc),
            )
            return self._ForcedRemoval(
                failure=self._deletion_in_progress(
                    payload,
                    msg=f"{exc}; container still '{status}' after "
                    f"{REMOVE_CONFIRM_TIMEOUT_SECONDS:.0f}s",
                )
            )
        # `unknown` (the inspect failed, hung or carried no state) or any other State.Status:
        # none of them proves the container is gone
        log.warning(
            "Container not confirmed gone after the remove timed out",
            container_name=payload.container_name,
            container_status=status,
            error=str(exc),
        )
        return None

    async def _force_remove_container(
        self,
        docker_client: RentalDockerSdkClient,
        payload: ContainerDeleteRequest,
        log: _BoundLog,
    ) -> _ForcedRemoval:
        try:
            await run_logged_rental_docker_sdk_operation(
                operation="remove_container",
                log_extra=log.base_extra,
                call=lambda: docker_client.remove_container(
                    container_name=payload.container_name,
                    force=True,
                    remove_volumes=True,
                ),
                container_name=payload.container_name,
                force=True,
                remove_volumes=True,
            )
        except Exception as exc:
            if _is_docker_container_removal_in_progress_error(exc):
                # Docker is still processing the original force-remove request;
                # let the backend keep polling without treating this as terminal.
                error_msg = str(exc)
                log.info(
                    "Container deletion is still in progress",
                    container_name=payload.container_name,
                    error=error_msg,
                )
                return self._ForcedRemoval(
                    failure=self._deletion_in_progress(payload, msg=error_msg)
                )

            if _is_docker_read_timeout_error(exc):
                removal = await self._removal_after_read_timeout(docker_client, payload, log, exc)
                if removal is None:
                    raise
                return removal

            # DAH-2345: deletion is idempotent for every workload kind — a container
            # that is already gone (e.g. removed by failed-create cleanup) must not
            # fail the delete, or the backend retries a doomed request until
            # force-removal and penalizes the miner.
            if not _is_missing_docker_container_error(exc, payload.container_name):
                raise
            log.info(
                "Container is already absent",
                container_name=payload.container_name,
                error=str(exc),
            )
        return self._ForcedRemoval()

    async def _remove_named_volume(
        self,
        docker_client: RentalDockerSdkClient,
        volume_name: str,
        volume_role: str,
        log: _BoundLog,
        *,
        retry_in_use: bool,
    ) -> None:
        """Remove one named volume after the container is gone.

        With `retry_in_use` (the removal was confirmed by an inspect 404 after a timed-out remove,
        DAH-3467, or the pod carries a pending-deletion marker) a "volume is in use" answer is
        retried REMOVE_CONFIRM_VOLUME_ATTEMPTS times, REMOVE_CONFIRM_VOLUME_RETRY_SECONDS apart:
        dockerd can answer the inspect 404 before it has released the container's volume
        references. Still in use after the last attempt, the error raises like any other volume
        error, for the caller's best-effort step: the container is gone, and a DeletionInProgress
        for a held volume would count against the backend's delete attempts and reach its penalty
        path (review round 4). Every error without `retry_in_use` raises at once, as before.
        """
        attempt = 0
        while True:
            attempt += 1
            try:
                await run_logged_rental_docker_sdk_operation(
                    operation="remove_volume",
                    log_extra=log.base_extra,
                    call=lambda: docker_client.remove_volume(volume_name=volume_name),
                    volume_name=volume_name,
                    volume_role=volume_role,
                    attempt=attempt,
                )
                return
            except Exception as exc:
                if not retry_in_use or not _is_docker_volume_in_use_error(exc):
                    raise
                if attempt >= REMOVE_CONFIRM_VOLUME_ATTEMPTS:
                    log.warning(
                        "Named volume still in use after the container was confirmed gone; "
                        "leaving it on the host",
                        volume_name=volume_name,
                        volume_role=volume_role,
                        attempts=attempt,
                        error=str(exc),
                    )
                    raise
                log.info(
                    "Named volume still in use after the container was confirmed gone; retrying",
                    volume_name=volume_name,
                    volume_role=volume_role,
                    attempt=attempt,
                    error=str(exc),
                )
                await asyncio.sleep(REMOVE_CONFIRM_VOLUME_RETRY_SECONDS)

    async def _force_remove_or_kill(
        self,
        docker_client: RentalDockerSdkClient,
        payload: ContainerDeleteRequest,
        ssh_client: asyncssh.SSHClientConnection,
        log: _BoundLog,
    ) -> _ForcedRemoval:
        """_force_remove_container, escalating once when dockerd cannot kill the process (DAH-2991).

        Retrying the same `rm -f` every 10 min failed 4 times in ticket-0287 and left the orphan
        holding the rental ports. Kill its init + shim over SSH (the executor runs pid: host,
        privileged), then remove once more; a second failure propagates as before.
        """
        try:
            return await self._force_remove_container(docker_client, payload, log)
        except Exception as exc:
            if not _is_docker_could_not_kill_error(exc):
                raise
            log.warning(
                "dockerd could not kill the container; killing its processes directly",
                container_name=payload.container_name,
                error=str(exc),
            )
        killed = await ssh_client.run(DockerCommand.kill_container_processes(payload.container_name))
        log.info("Killed the container's processes", result=(killed.stdout or "").strip())
        if DockerCommand.processes_left(killed.stdout):
            # removing the container now would confirm a delete while its processes still run on the host
            raise Exception(f"the container's processes outlived the direct kill: {(killed.stdout or '').strip()}")
        return await self._force_remove_container(docker_client, payload, log)

    async def _reset_leftover_clock_locks_before_create(
        self, ssh_client, payload: ContainerCreateRequest, default_extra: dict
    ) -> None:
        """DAH-4663: a GPU whose clock lock outlived its pod (teardown -rgc failed), or that someone else locked, is
        reset before anyone starts on it. A GPU that still cannot be reset fails the create (a record stays for the
        next try); anything else here is best-effort and never blocks the rental."""
        # DAH-4663 (review): after a renter's clock lock in flight on this pod (a reboot), so its -lgc never lands
        # after this reset dropped its record. Only around this step, so a delete still cancels the create at once.
        async with pod_gpu_operation_locks.hold(
            payload.pod_id, executor_key(payload), POD_GPU_OPERATION_DEADLINE_SECONDS
        ) as held:
            if not held:
                logger.warning(_m("A GPU operation on the pod outlasted its wait", extra=get_extra_info(default_extra)))
            # DAH-4663 (review): a create its delete cancelled during a long pull or build runs no -rgc on GPUs the
            # backend may have rented again (it would undo the next renter's lock and drop its records). It does not
            # raise here: its next cancel check, inside the block that removes its volume and build image, ends it.
            if inflight_creates.is_cancelled(payload.pod_id):
                logger.info(_m("Cancelled by its delete: no GPU clock reset", extra=get_extra_info(default_extra)))
                return
            try:
                # the pod's own lock survives its edit or reboot (review)
                still_locked = await reset_leftover_clock_locks(
                    SSHCommandRunner(ssh_client, max_retries=0), self.redis_service, payload.gpu_uuids,
                    keep_pod_id=payload.pod_id, purpose="create", node_id=payload.executor_id,
                )
            except Exception as exc:
                logger.warning(
                    _m("GPU clock lock safety net failed", extra=get_extra_info({**default_extra, "error": str(exc)}))
                )
                return
        if still_locked:
            # never hand a renter locked clocks, whoever locked them
            raise RuntimeError(
                f"GPU clocks could not be confirmed reset to default (the reset failed or gave no answer): "
                f"{', '.join(still_locked)}"
            )

    async def _lock_clocks_of_uncapped_filler_gpus(self, ssh_client, payload: ContainerCreateRequest) -> None:
        """DAH-8763: a GPU the backend could plan no power cap for (GB10: no settable limit) runs PEARL under a clock
        lock instead. Fail-closed as the power cap is: PEARL never starts on it at full clock."""
        # only PEARL carries gpu_power_limits, an empty list when no GPU of the node has a settable limit
        if payload.workload_kind != WorkloadKind.FILLER or payload.gpu_power_limits is None:
            return
        capped = {limit.gpu_uuid for limit in payload.gpu_power_limits}
        uncapped = [uuid for uuid in payload.gpu_uuids or [] if uuid not in capped]
        if not uncapped:
            return
        _refuse_filler_during_customer_create(payload)  # its own clock reset may already be done
        failure = await lock_filler_gpu_clocks(
            SSHCommandRunner(ssh_client, max_retries=0), self.redis_service, uncapped, pod_id=payload.pod_id,
            miner_hotkey=payload.miner_hotkey, executor_id=payload.executor_id,
        )
        if failure is not None:
            raise RuntimeError(f"GPU clock cap could not be applied; refusing to start PEARL filler uncapped: {failure}")

    async def delete_container(
        self,
        payload: ContainerDeleteRequest,
        executor_info: ExecutorSSHInfo,
        keypair: bittensor.Keypair,
        private_key: str,
    ):
        if isinstance(payload, ContainerDeleteOnNodeLeftRequest):
            # the pod lives on another node now: none of this validator's per-pod create or GPU state is this host's
            return await self._delete_on_node_left(payload, executor_info, keypair, private_key)
        refused = await self._stop_create_before_delete(payload, executor_info)
        if refused is not None:
            return refused
        # DAH-4663 (review): after a renter's GPU operation on the pod, so the clock reset below runs after any -lgc.
        # Taken only once the cancelled create is done: its own clock reset waits on this lock.
        async with pod_gpu_operation_locks.hold(
            payload.pod_id, executor_key(payload), POD_GPU_OPERATION_DELETE_WAIT_SECONDS
        ) as held:
            if not held:
                logger.warning(
                    _m(
                        "A GPU operation on the pod is still running; the backend re-asks the delete",
                        extra=get_extra_info(_delete_container_log_extra(payload, executor_info)),
                    )
                )
                return self._deletion_in_progress(payload, msg="A GPU operation is still running; retry deletion")
            result = await self._delete_container(payload, executor_info, keypair, private_key)
            if isinstance(result, ContainerDeleted):
                # An offer may already be in flight when a create is acknowledged. Only a
                # confirmed deletion frees those ports early. The TTL covers a lost release.
                try:
                    await self.redis_service.release_pending_pod_ports(str(payload.executor_id), str(payload.pod_id))
                except Exception:
                    logger.warning("Failed to release deleted pod's pending ports", exc_info=True)
            return result

    async def _delete_on_node_left(
        self,
        payload: ContainerDeleteOnNodeLeftRequest,
        executor_info: ExecutorSSHInfo,
        keypair: bittensor.Keypair,
        private_key: str,
    ):
        """The registration may point at another host by now, so the label check and the removal run as one shell on
        one connection. Refused while a create of the pod runs on this registration: it could make its container
        after the removal. The pod's create on the node it moved to is another registration's and never blocks it,
        as for any delete."""
        log = _BoundLog(_delete_container_log_extra(payload, executor_info))
        if not payload.container_name:
            payload.container_name = self.get_container_name(payload)
        try:
            command = _node_left_delete_command(payload)
        except ValueError as exc:
            log.error("Invalid delete for the node a moved pod left", error=str(exc))
            return self._failed_delete(payload, msg=f"Invalid delete: {exc}")
        if inflight_creates.is_running(payload.pod_id, executor_key(payload)):
            log.warning("A create of the moved pod is running; nothing deleted on the node it left")
            return self._failed_delete(payload, msg="A create of the pod is running; nothing deleted")
        pkey = asyncssh.import_private_key(self.ssh_service.decrypt_payload(keypair.ss58_address, private_key))
        try:
            known_hosts_policy = await self._prepare_known_hosts_policy(executor_info, payload.miner_hotkey, log.base_extra)
            require_rental_docker_ssh_host_key(executor_info)
            with inflight_creates.watch_starts(payload.pod_id, executor_key(payload)) as started:
                async with node_ssh_connect(**await _ssh_connect_kwargs(executor_info, pkey, known_hosts_policy)) as ssh_client:
                    result = await _run_with_host_timeout(ssh_client, command, _PARK_COMMAND_TIMEOUT_SECONDS)
        except (AttestationError, RentalDockerConnectionError) as exc:
            log.error("Delete for the node a moved pod left could not connect", error=str(exc))
            return self._failed_delete(payload, msg=f"Could not connect: {exc}")
        except Exception as exc:  # noqa: BLE001
            log.error("Delete for the node a moved pod left failed", error=str(exc))
            return self._failed_delete(payload, msg=f"Unknown Error delete_container: {exc}")
        if result.exit_status == _NOT_THE_NODE_LEFT_EXIT:
            log.warning("Delete for the node a moved pod left found another placement; nothing deleted")
            return self._failed_delete(
                payload, msg="The host reached is not the node the pod left", error_code=FailedContainerErrorCodes.NotTheNodeLeft
            )
        if result.exit_status != 0:
            log.warning("Delete for the node a moved pod left did not finish", exit_status=result.exit_status)
            return self._failed_delete(payload, msg=f"Removal on the node left exited {result.exit_status}")
        if started or inflight_creates.is_running(payload.pod_id, executor_key(payload)):
            # registered during the removal, even if already gone: it may have made its container after it
            log.warning("A create of the moved pod started during the removal on the node it left")
            return self._failed_delete(payload, msg="A create of the pod started during the removal; not confirmed deleted")
        log.info("Deleted the container on the node a moved pod left")
        return self._container_deleted(payload)

    async def _stop_create_before_delete(self, payload: ContainerDeleteRequest, executor_info: ExecutorSSHInfo):
        """The delete's steps before its teardown: the refusal to answer, or None."""
        log = _BoundLog(_delete_container_log_extra(payload, executor_info))

        # DAH-2728: a delete that races an in-flight create can arrive before any container name
        # exists. The create built its name from the pod id, so the same rule reconstructs it here
        # rather than letting the teardown run against an empty name.
        if not payload.container_name:
            payload.container_name = self.get_container_name(payload)
            log.info("Derived the container name for a delete that carried none",
                     container_name=payload.container_name)

        log.info("Deleting Docker Container", payload=str(payload))

        try:
            _validate_delete_volume_names(payload)
        except ValueError as exc:
            log.error("Invalid Docker volume name", error=str(exc))
            return self._failed_delete(payload, msg="Invalid Docker volume name")

        # DAH-2728: a create still in flight would otherwise finish behind our back and leave an
        # orphan container holding the ports. Past the validation above, so a delete this validator
        # refuses cannot kill a healthy create.
        if inflight_creates.cancel(payload.pod_id, executor_key(payload)):
            log.info("Cancelled the in-flight create for this pod")
            # Let the create finish tearing itself down before this teardown runs, so the last
            # actor on the host is never a create that ran after we answered "deleted". On timeout
            # we tear the container down ourselves, which is what this delete did before DAH-2728.
            create_aborted = await inflight_creates.wait_until_done(
                payload.pod_id, CANCELLED_CREATE_ABORT_TIMEOUT_SECONDS, executor_key(payload)
            )
            if not create_aborted:
                log.warning("The cancelled create is still running; deleting without it")
        # DAH-3980: the create's steps after its reply (inspector start, session close) end before
        # this teardown, so its inspector stop is the last word on the host.
        if not await create_steps_after_reply.wait_until_done(
            payload.pod_id, executor_key(payload), _INSPECTOR_LIFECYCLE_TIMEOUT_SECONDS
        ):
            log.warning("Cancelled the create's steps after its reply; deleting without them")

        return None

    async def _delete_container(
        self,
        payload: ContainerDeleteRequest,
        executor_info: ExecutorSSHInfo,
        keypair: bittensor.Keypair,
        private_key: str,
    ):
        default_extra = _delete_container_log_extra(payload, executor_info)
        log = _BoundLog(default_extra)

        private_key = self.ssh_service.decrypt_payload(keypair.ss58_address, private_key)
        pkey = asyncssh.import_private_key(private_key)

        try:
            known_hosts_policy = await self._prepare_known_hosts_policy(
                executor_info,
                payload.miner_hotkey,
                default_extra,
            )
        except AttestationError as exc:
            log.error("Attestation failed", error=str(exc))
            return self._delete_never_reached_node(payload, detail=f"Attestation failed: {exc}")

        try:
            require_rental_docker_ssh_host_key(executor_info)
        except RentalDockerConnectionError as exc:
            log_text = _missing_rental_docker_host_key_log_text(default_extra, exc)
            logger.error(log_text)
            return self._delete_never_reached_node(payload, detail=str(log_text))

        connected = False
        try:
            # the wipe and the SIGTERM wait each open their own connection (_run_on_own_ssh_connection),
            # the removal and its kill share ssh_client
            connect_ssh = partial(_connect_own_ssh, executor_info, pkey, known_hosts_policy)
            async with (
                node_ssh_connect(**await _ssh_connect_kwargs(executor_info, pkey, known_hosts_policy)) as ssh_client,
                self.rental_docker_client_factory.connect(
                    executor_info=executor_info,
                    private_key=private_key,
                ) as docker_client,
            ):
                connected = True
                cleared_cap_claims: dict[str, int] = {}
                if payload.workload_kind == WorkloadKind.FILLER:
                    # DAH-2786: our job ends here, so a limit reset from now on is no revert.
                    with _best_effort_delete_step(log, "clear_filler_applied_cap"):
                        cleared_cap_claims = await clear_filler_pod_applied_caps(
                            self.redis_service, payload.pod_id, log_extra=default_extra
                        )

                async def _restore_cap_claims_if_container_alive() -> None:
                    # Review (#1583): only a container that did not stop may still run with our cap.
                    if cleared_cap_claims and not stopped:
                        with _best_effort_delete_step(log, "restore_filler_applied_cap"):
                            await restore_filler_pod_applied_caps(
                                self.redis_service, cleared_cap_claims, log_extra=default_extra
                            )

                if payload.workload_kind != WorkloadKind.FILLER:
                    # an unfinished kept-layer recreate has two containers of the pod: only the helper removes them
                    try:
                        await finish_layer_swap(
                            ssh_client, payload.pod_id, "delete", lock_wait=5, timeout=LAYER_DELETE_TIMEOUT_SECONDS
                        )
                    except LayerNotKept as exc:
                        log.warning("A kept-layer recreate is not removed yet; retry deletion", error=str(exc))
                        pending_deletions.mark(payload.pod_id)
                        return self._deletion_in_progress(
                            payload, msg="The pod's containers are not removed yet; retry deletion"
                        )

                # DAH-6314: the image this pod ran, removed after the pod if a re-pull left it untagged
                image_id = ""
                with _best_effort_delete_step(log, "read_pod_image_id"):
                    image_id = await docker_client.container_image_id(container=payload.container_name)

                # a failed or skipped first wipe keeps the SDK stop: its fresh SSH dial may fail while the open
                # Docker connection is healthy, and the own-connection wait would then skip the grace
                wipe_token = new_wipe_token()
                if self._wipes_volume_before_stop(payload) and await self._wipe_volume(
                    connect_ssh, payload, log, wipe_token, stage="before the stop"
                ):
                    stopped = not await self._terminate_and_wait(connect_ssh, payload, log)
                    if not stopped:
                        await self._wipe_volume(connect_ssh, payload, log, wipe_token, stage="before the kill")
                else:
                    stopped = await self._stop_container_gracefully(docker_client, payload, log)

                # Fatal boundary: the forced removal is the only step whose failure fails the
                # undeploy. Every step below runs after the container is gone and is best-effort.
                try:
                    removal = await self._force_remove_or_kill(docker_client, payload, ssh_client, log)
                    if removal.failure is not None:
                        await _restore_cap_claims_if_container_alive()
                        # DeletionInProgress: the container is not gone yet and the backend will
                        # re-ask. A filler's wedge sweep ran here when this path raised (below);
                        # answering early must not skip it (DAH-3467, review). No-op while the
                        # container's processes are still alive.
                        if payload.workload_kind == WorkloadKind.FILLER:
                            with _best_effort_delete_step(log, "sweep_wedged_gpus_before_in_progress"):
                                await _sweep_wedged_gpus_after_teardown(ssh_client, log)
                        pending_deletions.mark(payload.pod_id)
                        return removal.failure
                except Exception:
                    await _restore_cap_claims_if_container_alive()
                    # DAH-2427: a failed force-remove (backend FAILED / STOP_FAILED) is the
                    # classic wedge path — sweep before propagating so a wedged card does not
                    # outlive the failed delete. No-op while a live compute app still exists.
                    if payload.workload_kind == WorkloadKind.FILLER:
                        with _best_effort_delete_step(log, "sweep_wedged_gpus_after_failed_remove"):
                            await _sweep_wedged_gpus_after_teardown(ssh_client, log)
                    raise

                if payload.workload_kind == WorkloadKind.FILLER:
                    # Review (#1924): the clear before the stop is best-effort, so a Redis blip
                    # there would leave our claim on a filler that is gone. Clear again now that
                    # it is gone; a claim already cleared is rewritten unchanged.
                    with _best_effort_delete_step(log, "reclear_filler_applied_cap"):
                        await clear_filler_pod_applied_caps(
                            self.redis_service, payload.pod_id, log_extra=default_extra
                        )

                # DAH-5773: a kept edit container still references the pod's volume ("volume is in use")
                # and holds the renter's files; the rental is over, so it goes before the volume does. A failed
                # rm is not best-effort: nothing else ever removes them, so it answers in progress and the re-ask
                # retries. A failed listing stays best-effort, as the other steps: a pod rarely has kept containers
                try:
                    if kept := await _remove_kept_containers(ssh_client, payload.container_name):
                        log.info("Removed the pod's kept edit containers", container_ids=kept)
                except KeptContainersNotRemoved as exc:
                    log.warning("Could not remove the pod's kept edit containers; retry deletion", error=str(exc))
                    pending_deletions.mark(payload.pod_id)
                    return self._deletion_in_progress(
                        payload, msg="The pod's kept edit containers are not removed yet; retry deletion"
                    )
                except Exception as exc:
                    log.warning(
                        "delete_container post-teardown step failed (non-fatal)",
                        step="remove_kept_containers",
                        error=str(exc),
                    )

                # DAH-2211: always-on inline cleanup of custom-build artifacts
                # for this pod. No-op if the pod was not a custom build.
                # (self-guarding: logs and never raises)
                # DAH-6531: named by the pod alone, so skipped while a create of the pod no delete cancelled runs on any
                # registration (a moved pod's create on a daemon both share), checked right before each removal
                await self._cleanup_custom_build_artifacts(
                    ssh_client=ssh_client,
                    pod_id=payload.pod_id,
                    default_extra=default_extra,
                    unless_create_runs=True,
                )

                # DAH-2356: restore the pre-cap GPU power limits after a Lium PEARL filler is
                # removed, so the next rental gets the machine at its original power.
                if payload.workload_kind == WorkloadKind.FILLER:
                    with _best_effort_delete_step(log, "restore_filler_gpu_power"):
                        await restore_filler_pod_gpu_power_limits(
                            ssh_client, self.redis_service, payload.pod_id, log_extra=default_extra
                        )
                    # DAH-2427: force-removing a CUDA workload can leave an orphaned kernel
                    # pinning the card (ghost GPU); cure it right here so the ghost never
                    # outlives the teardown and never reaches the next renter.
                    with _best_effort_delete_step(log, "sweep_wedged_gpus"):
                        await _sweep_wedged_gpus_after_teardown(ssh_client, log)
                # DAH-4663: give the GPUs a renter locked back their clocks (one Redis read when none)
                with _best_effort_delete_step(log, "reset_gpu_clock_locks"):
                    await reset_pod_clock_locks(
                        SSHCommandRunner(ssh_client, max_retries=0), self.redis_service, payload.pod_id,
                        payload.miner_hotkey, payload.executor_id,
                    )

                # DAH-6314: never a host-wide prune here: it collects the layers a renter's pull on this host is
                # still writing ("lease does not exist"). Only this pod's own image goes, by ID, once untagged.
                if image_id:
                    with _best_effort_delete_step(log, "remove_untagged_pod_image"):
                        await run_logged_rental_docker_sdk_operation(
                            operation="remove_untagged_image",
                            log_extra=default_extra,
                            call=partial(docker_client.remove_image_if_untagged, image_id=image_id),
                        )

                # DAH-3467: after a removal confirmed by inspect, a volume dockerd still holds is
                # retried before the step gives it up; every volume failure stays best-effort. A
                # re-ask after DeletionInProgress finds the container absent, not confirmed by
                # inspect: the pod's marker keeps its volume cleanup on the retried path (review).
                retry_volume_in_use = removal.confirmed_by_inspect
                if pending_deletions.is_pending(payload.pod_id):
                    retry_volume_in_use = True
                    log.info(
                        "Continuing a deletion answered in progress earlier; a volume still in use is retried",
                        container_name=payload.container_name,
                    )

                if payload.local_volume:
                    with _best_effort_delete_step(
                        log, "remove_volume_local", volume_name=payload.local_volume
                    ):
                        await remove_finished_helpers_mounting(ssh_client, payload.local_volume)
                        await self._remove_named_volume(
                            docker_client,
                            payload.local_volume,
                            "local",
                            log,
                            retry_in_use=retry_volume_in_use,
                        )

                if payload.external_volume:
                    with _best_effort_delete_step(
                        log, "remove_volume_external", volume_name=payload.external_volume
                    ):
                        await remove_finished_helpers_mounting(ssh_client, payload.external_volume)
                        await self._remove_named_volume(
                            docker_client,
                            payload.external_volume,
                            "external",
                            log,
                            retry_in_use=retry_volume_in_use,
                        )
                        await self.remove_s3fs_volume_plugin(
                            ssh_client=ssh_client, volume_name=payload.external_volume
                        )

                # the delete completed (the volumes are gone or given up): the next delete for this
                # pod starts clean
                pending_deletions.clear(payload.pod_id)

                log.info(
                    "Remove rented machine from redis",
                    container_name=payload.container_name,
                    local_volume=payload.local_volume,
                    external_volume=payload.external_volume,
                )
                with _best_effort_delete_step(log, "remove_rented_machine"):
                    await self.redis_service.remove_rented_machine(
                        executor_info, payload.container_name
                    )

                # Stop inspector only after the last rented pod leaves this executor.
                with _best_effort_delete_step(log, "inspector_stop"):
                    if not await self._has_rented_containers(executor_info):
                        await self._run_inspector_collector_lifecycle(
                            ssh_client=ssh_client,
                            executor_info=executor_info,
                            action="stop",
                            default_extra={
                                **default_extra,
                                "container_name": payload.container_name,
                            },
                        )

                # Port release now handled by backend

                log.info("Deleted Docker Container", payload=str(payload))

                return self._container_deleted(payload)
        except Exception as e:
            if not connected:
                log.error("delete_container could not connect to the node", error=str(e))
                return self._delete_never_reached_node(payload, detail=f"delete_container connect: {e}")
            log.error("Unknown Error delete_container", error=str(e), exc_info=True)

            # str(log_text) drops extra, hiding the cause from the backend
            return self._failed_delete(payload, msg=f"Unknown Error delete_container: {e}")

    async def install_jupyter_server(
        self,
        payload: InstallJupyterServerRequest,
        executor_info: ExecutorSSHInfo,
        keypair: bittensor.Keypair,
        private_key: str,
    ):
        default_extra = {
            "miner_hotkey": payload.miner_hotkey,
            "executor_uuid": payload.executor_id,
            "pod_id": payload.pod_id,
            "executor_ip_address": executor_info.address,
            "executor_port": executor_info.port,
            "executor_ssh_username": executor_info.ssh_username,
            "executor_ssh_port": executor_info.ssh_port,
        }

        logger.info(
            _m(
                "Install Jupyter server on pod",
                extra=get_extra_info({**default_extra, "payload": str(payload)}),
            ),
        )

        private_key = self.ssh_service.decrypt_payload(keypair.ss58_address, private_key)
        pkey = asyncssh.import_private_key(private_key)

        known_hosts_policy: asyncssh.SSHKnownHosts | None = None
        try:
            known_hosts_policy = await self._prepare_known_hosts_policy(
                executor_info,
                payload.miner_hotkey,
                default_extra,
            )
        except AttestationError as exc:
            log_text = _m(
                "Attestation failed",
                extra=get_extra_info({**default_extra, "error": str(exc)}),
            )
            logger.error(log_text)
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=str(log_text),
                error_type=FailedContainerErrorTypes.ContainerCreationFailed,
                error_code=FailedContainerErrorCodes.UnknownError,
            )

        try:
            async with node_ssh_connect(
                host=executor_info.address,
                port=executor_info.ssh_port,
                username=executor_info.ssh_username,
                client_keys=[pkey],
                known_hosts=known_hosts_policy,
            ) as ssh_client:
                jupyter_token = secrets.token_hex(16)
                jupyter_port = payload.jupyter_port_map[0]
                local_volume = payload.local_volume
                local_volume_path = payload.local_volume_path
                # the request does not say whether the volume is encrypted; without the flag the
                # script is copied into the ciphertext and `chmod /root/run_jupyter.sh` fails
                encryption_state = await self._local_volume_encryption_state(ssh_client, payload.container_name)
                await self.run_jupyter(
                    ssh_client=ssh_client,
                    container_name=payload.container_name,
                    jupyter_token=jupyter_token,
                    jupyter_port=jupyter_port,
                    log_tag="jupyter",
                    log_extra=default_extra,
                    local_volume=local_volume,
                    local_volume_path=local_volume_path,
                    encrypted_local_volume=encryption_state is _VolumeEncryptionState.ENCRYPTED,
                )

                logger.info(
                    _m(
                        "Jupyter server installed",
                        extra=get_extra_info({
                            **default_extra,
                            "container_name": payload.container_name,
                            "jupyter_port": jupyter_port,
                        }),
                    ),
                )

                return JupyterServerInstalled(
                    miner_hotkey=payload.miner_hotkey,
                    executor_id=payload.executor_id,
                    pod_id=payload.pod_id,
                    workload_kind=payload.workload_kind,
                    jupyter_url=f"http://{executor_info.address}:{payload.jupyter_port_map[1]}/lab?token={jupyter_token}",
                )
        except Exception as e:
            log_text = _m(
                "Failed install jupyter server",
                extra=get_extra_info({**default_extra, "error": str(e)}),
            )
            logger.error(log_text, exc_info=True)

            return JupyterInstallationFailed(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=str(log_text),
            )

    @contextlib.asynccontextmanager
    async def _hold_gpu_reset_pending_mark(self, payload: ContainerCreateRequest, default_extra: dict):
        """DAH-5301: the gpu_reset pending-pod mark, as for a renter's Reset GPU: the rented checks skip the
        node while its GPUs reset. Yields the holder reset_hung_pod_gpus puts its result in; a GPU it reset
        gets the recent-reset mark before the pending mark goes."""
        await self.redis_service.add_pending_pod(
            payload.miner_hotkey,
            payload.executor_id,
            payload.pod_id,
            kind=GPU_RESET_PENDING_KIND,
            gpu_uuids=payload.gpu_uuids,
        )
        reset_result_holder: list[HungGpuResult] = []
        try:
            yield reset_result_holder
        finally:
            if reset_result_holder and reset_result_holder[0].warning == ContainerWarningCode.HungGpuReset:
                # the reset cards drop out for a moment: the checks after the reboot must not blame the provider
                try:
                    await self.redis_service.mark_gpu_reset_recent(
                        payload.miner_hotkey,
                        payload.executor_id,
                        payload.pod_id,
                        payload.gpu_uuids,
                        RECENT_RENTER_GPU_RESET_SECONDS,
                    )
                except Exception as exc:
                    logger.warning(
                        _m("Hung GPU reset: recent reset mark not written", extra=get_extra_info({**default_extra, "error": str(exc)}))
                    )
            try:
                # only this mark: the create's own pending mark for the pod stays
                await self.redis_service.remove_pending_pod(
                    payload.miner_hotkey, payload.executor_id, payload.pod_id, kind=GPU_RESET_PENDING_KIND
                )
            except Exception as exc:
                logger.warning(
                    _m("Hung GPU reset: pending mark not removed", extra=get_extra_info({**default_extra, "error": str(exc)}))
                )

    async def _reset_hung_gpus_before_run(
        self, ssh_client: asyncssh.SSHClientConnection, payload: ContainerCreateRequest, default_extra: dict
    ) -> ContainerWarningCode | None:
        """DAH-5301: reset a hung pod GPU while a reboot has the pod's old container parked and stopped.
        Never raises: any error is logged and the reboot goes on as before (None)."""
        try:
            # as _reset_leftover_clock_locks_before_create: a renter's Reset GPU or clock lock never overlaps it
            async with pod_gpu_operation_locks.hold(
                payload.pod_id, executor_key(payload), POD_GPU_OPERATION_DEADLINE_SECONDS
            ) as held:
                if not held:
                    # best-effort: skipping it is safe, running it beside the other GPU operation is not
                    logger.warning(
                        _m("A GPU operation on the pod outlasted its wait: no hung GPU reset", extra=get_extra_info(default_extra))
                    )
                    return None
                # a reboot its delete cancelled resets no GPU the backend may have rented again
                if inflight_creates.is_cancelled(payload.pod_id):
                    logger.info(_m("Cancelled by its delete: no hung GPU reset", extra=get_extra_info(default_extra)))
                    return None
                result = await reset_hung_pod_gpus(
                    SSHCommandRunner(ssh_client, max_retries=0),
                    list(payload.gpu_uuids),
                    resetting=lambda: self._hold_gpu_reset_pending_mark(payload, default_extra),
                )
        except Exception as exc:
            logger.warning(_m("Hung GPU check on reboot failed", extra=get_extra_info({**default_extra, "error": repr(exc)})))
            return None
        if result.warning is None:
            return None
        logger.warning(
            _m(
                "Hung pod GPU found on reboot",
                extra=get_extra_info(
                    {**default_extra, "hung": result.hung_uuids, "result": result.warning.value, "detail": result.detail}
                ),
            )
        )
        return result.warning

    async def _pod_gpu_operation(
        self,
        payload: ResetPodGpuRequest | LockPodGpuClocksRequest,
        executor_info: ExecutorSSHInfo,
        keypair: bittensor.Keypair,
        private_key: str,
        *,
        label: str,
        kind: str,
        operate: Callable[[SSHCommandRunner, str, Any, dict], Awaitable[_PodGpuReport]],
        failed: Callable[[str], _PodGpuReport],
        gpu_uuids: list[str] | None = None,
        after: Callable[[_PodGpuReport | None, dict], Awaitable[None]] | None = None,
    ) -> _PodGpuReport:
        """The trust, SSH and pending-mark steps a renter's GPU reset and clock lock share. `operate(runner,
        private_key, known_hosts_policy, default_extra)` does the work while the pending-pod mark of `kind` is held;
        `failed(detail)` is the report for an executor that is not trusted or not reached; `after(report,
        default_extra)` runs before the pending mark is dropped (report None: cancelled mid-operation)."""
        default_extra = {
            "miner_hotkey": payload.miner_hotkey,
            "executor_uuid": payload.executor_id,
            "pod_id": payload.pod_id,
            "request_id": payload.request_id,
            "container_name": payload.container_name,
            "executor_ip_address": executor_info.address,
            "executor_ssh_port": executor_info.ssh_port,
        }
        logger.info(_m(label, extra=get_extra_info({**default_extra, "payload": str(payload)})))
        # DAH-4663 (review): never alongside the pod's delete or another GPU operation
        async with pod_gpu_operation_locks.hold(payload.pod_id, executor_key(payload), 0) as held:
            if not held:
                logger.info(_m(f"{label}: another operation on the pod is running", extra=get_extra_info(default_extra)))
                return dataclasses.replace(
                    failed("Another operation on this pod is running"),
                    error_code=GpuResetErrorCode.OperationInProgress,
                )
            # DAH-4663 (review): a reset is never cancelled, since cancelling it could stop its container restart
            deadline = POD_GPU_OPERATION_DEADLINE_SECONDS if kind == GPU_CLOCKS_PENDING_KIND else None
            try:
                return await asyncio.wait_for(
                    self._pod_gpu_operation_held(
                        payload, executor_info, keypair, private_key, label, kind, operate, failed, gpu_uuids, after,
                        default_extra,
                    ),
                    deadline,
                )
            except TimeoutError:
                logger.error(_m(f"{label}: past its deadline, cancelled", extra=get_extra_info(default_extra)))
                return failed(f"The GPU operation did not finish in {POD_GPU_OPERATION_DEADLINE_SECONDS} s")

    async def _pod_gpu_operation_held(
        self,
        payload: ResetPodGpuRequest | LockPodGpuClocksRequest,
        executor_info: ExecutorSSHInfo,
        keypair: bittensor.Keypair,
        private_key: str,
        label: str,
        kind: str,
        operate: Callable[[SSHCommandRunner, str, Any, dict], Awaitable[_PodGpuReport]],
        failed: Callable[[str], _PodGpuReport],
        gpu_uuids: list[str] | None,
        after: Callable[[_PodGpuReport | None, dict], Awaitable[None]] | None,
        default_extra: dict,
    ) -> _PodGpuReport:
        private_key = self.ssh_service.decrypt_payload(keypair.ss58_address, private_key)
        pkey = asyncssh.import_private_key(private_key)
        try:
            known_hosts_policy = await self._prepare_known_hosts_policy(
                executor_info, payload.miner_hotkey, default_extra
            )
            require_rental_docker_ssh_host_key(executor_info)
        except (AttestationError, RentalDockerConnectionError) as exc:
            logger.error(_m(f"{label}: executor not trusted", extra=get_extra_info({**default_extra, "error": str(exc)})))
            return failed(str(exc))

        await self.redis_service.add_pending_pod(
            payload.miner_hotkey, payload.executor_id, payload.pod_id, kind=kind, gpu_uuids=gpu_uuids
        )
        report: _PodGpuReport | None = None
        try:
            async with node_ssh_connect(
                host=executor_info.address,
                port=executor_info.ssh_port,
                username=executor_info.ssh_username,
                client_keys=[pkey],
                known_hosts=known_hosts_policy,
                connect_timeout=POD_GPU_SSH_CONNECT_TIMEOUT_SECONDS,
            ) as ssh_client:
                report = await operate(
                    SSHCommandRunner(ssh_client, max_retries=0), private_key, known_hosts_policy, default_extra
                )
        except Exception as exc:
            logger.error(_m(f"{label} failed", extra=get_extra_info({**default_extra, "error": str(exc)})), exc_info=True)
            report = failed(str(exc))
        finally:
            if after is not None:
                await after(report, default_extra)
            try:
                # only this operation's mark: the pod's create mark and saved report are not its to clear
                await self.redis_service.remove_pending_pod(
                    payload.miner_hotkey, payload.executor_id, payload.pod_id, kind=kind
                )
            except Exception as exc:
                logger.warning(
                    _m(f"{label}: pending mark not removed", extra=get_extra_info({**default_extra, "error": str(exc)}))
                )

        logger.info(
            _m(
                f"{label} done",
                extra=get_extra_info({
                    **default_extra,
                    "ok": report.ok,
                    "error_code": report.error_code.value if report.error_code else None,
                    "container_restarted": getattr(report, "container_restarted", None),
                    "gpus": [gpu.model_dump() for gpu in report.gpus],
                    "detail": report.detail,
                }),
            )
        )
        return report

    async def reset_pod_gpus(
        self,
        payload: ResetPodGpuRequest,
        executor_info: ExecutorSSHInfo,
        keypair: bittensor.Keypair,
        private_key: str,
    ) -> PodGpuResetResult:
        """DAH-4658: a renter's reset of their pod's GPUs (services/gpu_reset.py does the work). The
        pending-pod mark (kind gpu_reset) is held throughout, so the rented GPU checks skip the pod
        and no verified-job reset it can cause is sent: a renter's reset is never a provider fault. A short
        recent-reset mark then covers the scrape that ends just after it."""

        async def mark_recent(report: GpuResetReport | None, default_extra: dict) -> None:
            # a scrape that ends just after the reset can still miss cards: keep a short mark past the pending one;
            # a reset refused before the pod stopped never took the cards out (None: cancelled mid-reset)
            try:
                if report is None or report.pod_stopped:
                    await self.redis_service.mark_gpu_reset_recent(
                        payload.miner_hotkey,
                        payload.executor_id,
                        payload.pod_id,
                        payload.gpu_uuids,
                        RECENT_RENTER_GPU_RESET_SECONDS,
                    )
            except Exception as exc:
                logger.warning(
                    _m("Reset pod GPUs: recent reset mark not written", extra=get_extra_info({**default_extra, "error": str(exc)}))
                )
            # still under the pending mark, so a concurrent RentedGpuDropCheck cycle cannot race on the drop mark
            if report is not None and report.error_code == GpuResetErrorCode.GpusLostOnHost and self.backend_client:
                await report_gpus_lost_on_reset(
                    self.redis_service,
                    self.backend_client,
                    miner_hotkey=payload.miner_hotkey,
                    executor_id=payload.executor_id,
                    pod_id=payload.pod_id,
                    default_extra=default_extra,
                )

        async def operate(runner: SSHCommandRunner, private_key: str, known_hosts_policy, default_extra: dict):
            async def start_container() -> None:
                try:
                    await self.start_existing_container(
                        executor_info=executor_info,
                        private_key=private_key,
                        known_hosts_policy=known_hosts_policy,
                        container_name=payload.container_name,
                        local_volume_path=payload.local_volume_path,
                        pod_id=payload.pod_id,
                        default_extra=default_extra,
                        miner_hotkey=payload.miner_hotkey,
                    )
                except _GUARD_REFUSALS as refused:
                    # the pod stays down on the host's egress refusal: the host's, as on every other start path. Never
                    # keyed on refused.pod_running: this reset stopped the pod itself, so a container read as running
                    # before the refused start is that stop's tail (still exiting, or a stop that did not hold), never
                    # a pod this start brought up
                    raise GpuResetRefused(GpuResetErrorCode.ExecutorUnreachable, str(refused)) from refused

            return await reset_pod_gpus(
                runner,
                container_name=payload.container_name,
                pod_gpu_uuids=payload.gpu_uuids,
                gpu_indices=payload.gpu_indices,
                start_container=start_container,
                in_tee=bool(executor_info.tdx_quote),
                encrypted_volume_mount=_LIUM_CIPHER_MOUNT,
                local_volume_path=payload.local_volume_path,
                # a host unit that outlived the reset's wait: the pod is started once it ends, unless a delete waits
                keep_waiting=lambda: not pod_gpu_operation_locks.waited_on(payload.pod_id, executor_key(payload)),
            )

        report: GpuResetReport = await self._pod_gpu_operation(
            payload,
            executor_info,
            keypair,
            private_key,
            label="Reset pod GPUs",
            kind=GPU_RESET_PENDING_KIND,
            operate=operate,
            after=mark_recent,
            # a reset that timed out or lost its session may have stopped the pod: not known
            failed=lambda detail: GpuResetReport(
                ok=False, error_code=GpuResetErrorCode.ExecutorUnreachable, detail=detail, stopped_during_reset=None
            ),
            gpu_uuids=payload.gpu_uuids,
        )
        return PodGpuResetResult(
            miner_hotkey=payload.miner_hotkey,
            executor_id=payload.executor_id,
            pod_id=payload.pod_id,
            workload_kind=payload.workload_kind,
            request_id=payload.request_id,
            ok=report.ok,
            error_code=report.error_code,
            container_restarted=report.container_restarted,
            gpus=report.gpus,
            detail=report.detail,
            pod_stopped=report.stopped_during_reset,
            stopped_by_reset=report.pod_stopped,
        )

    async def lock_pod_gpu_clocks(
        self,
        payload: LockPodGpuClocksRequest,
        executor_info: ExecutorSSHInfo,
        keypair: bittensor.Keypair,
        private_key: str,
    ) -> PodGpuClocksResult:
        """DAH-4663: a renter's lock (or reset) of their pod's GPU clocks (services/gpu_clocks.py does the
        work). The pending-pod mark (kind gpu_clocks) is held throughout, so a second operation is declined."""

        async def operate(runner: SSHCommandRunner, _private_key: str, _known_hosts_policy, _default_extra: dict):
            return await lock_pod_gpu_clocks(
                runner,
                self.redis_service,
                container_name=payload.container_name,
                pod_id=payload.pod_id,
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_gpu_uuids=payload.gpu_uuids,
                gpu_indices=payload.gpu_indices,
                min_mhz=payload.min_mhz,
                max_mhz=payload.max_mhz,
                reset=payload.reset,
                in_tee=bool(executor_info.tdx_quote),
            )

        report: GpuClocksReport = await self._pod_gpu_operation(
            payload,
            executor_info,
            keypair,
            private_key,
            label="Lock pod GPU clocks",
            kind=GPU_CLOCKS_PENDING_KIND,
            operate=operate,
            failed=lambda detail: GpuClocksReport(
                ok=False, error_code=GpuResetErrorCode.ExecutorUnreachable, detail=detail
            ),
        )
        return PodGpuClocksResult(
            miner_hotkey=payload.miner_hotkey,
            executor_id=payload.executor_id,
            pod_id=payload.pod_id,
            workload_kind=payload.workload_kind,
            request_id=payload.request_id,
            ok=report.ok,
            error_code=report.error_code,
            gpus=report.gpus,
            detail=report.detail,
        )

    async def remove_ssh_keys(
        self,
        payload: RemoveSshPublicKeysRequest,
        executor_info: ExecutorSSHInfo,
        keypair: bittensor.Keypair,
        private_key: str,
    ):
        default_extra = {
            "miner_hotkey": payload.miner_hotkey,
            "executor_uuid": payload.executor_id,
            "pod_id": payload.pod_id,
            "executor_ip_address": executor_info.address,
            "executor_port": executor_info.port,
            "executor_ssh_username": executor_info.ssh_username,
            "executor_ssh_port": executor_info.ssh_port,
        }

        logger.info(
            _m(
                "Remove ssh key(s) from pod",
                extra=get_extra_info({**default_extra}),
            ),
        )

        private_key = self.ssh_service.decrypt_payload(keypair.ss58_address, private_key)

        try:
            await self._prepare_known_hosts_policy(
                executor_info,
                payload.miner_hotkey,
                default_extra,
            )
        except AttestationError as exc:
            log_text = _m(
                "Attestation failed",
                extra=get_extra_info({**default_extra, "error": str(exc)}),
            )
            logger.error(log_text)
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=str(log_text),
                error_type=FailedContainerErrorTypes.AddSSkeyFailed,
                error_code=FailedContainerErrorCodes.UnknownError,
            )

        if not payload.user_public_keys:
            log_text = _m(
                "ssh key Remove error: no public key",
                extra=get_extra_info({
                    **default_extra,
                    "container_name": payload.container_name,
                    "error": "No public keys",
                }),
            )
            logger.error(log_text)

            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=str(log_text),
                error_type=FailedContainerErrorTypes.AddSSkeyFailed,
                error_code=FailedContainerErrorCodes.NoSshKeys,
            )

        try:
            require_rental_docker_ssh_host_key(executor_info)
        except RentalDockerConnectionError as exc:
            log_text = _missing_rental_docker_host_key_log_text(default_extra, exc)
            logger.error(log_text)
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=str(log_text),
                error_type=FailedContainerErrorTypes.AddSSkeyFailed,
                error_code=FailedContainerErrorCodes.UnknownError,
            )

        try:
            async with self.rental_docker_client_factory.connect(
                executor_info=executor_info,
                private_key=private_key,
            ) as docker_client:
                await self.remove_ssh_public_keys_with_rental_docker(
                    docker_client=docker_client,
                    container_name=payload.container_name,
                    public_keys=payload.user_public_keys,
                    log_tag=f"remove_ssh_keys_{payload.pod_id}",
                    log_extra=default_extra,
                )

                logger.info(
                    _m(
                        "Removed ssh key(s) from the container",
                        extra=get_extra_info({
                            **default_extra,
                            "container_name": payload.container_name,
                            "removed_keys": payload.user_public_keys,
                        }),
                    ),
                )

                return SshPubKeyRemoved(
                    miner_hotkey=payload.miner_hotkey,
                    executor_id=payload.executor_id,
                    pod_id=payload.pod_id,
                    workload_kind=payload.workload_kind,
                    user_public_keys=payload.user_public_keys,
                )
        except Exception as e:
            log_text = _m(
                "Unknown Error remove_ssh_keys",
                extra=get_extra_info({**default_extra, "error": str(e)}),
            )
            logger.error(log_text, exc_info=True)

            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=str(log_text),
                error_type=FailedContainerErrorTypes.AddSSkeyFailed,
                error_code=FailedContainerErrorCodes.UnknownError,
            )

    async def add_ssh_key(
        self,
        payload: AddSshPublicKeyRequest,
        executor_info: ExecutorSSHInfo,
        keypair: bittensor.Keypair,
        private_key: str,
    ):
        default_extra = {
            "miner_hotkey": payload.miner_hotkey,
            "pod_id": payload.pod_id,
            "executor_uuid": payload.executor_id,
            "executor_ip_address": executor_info.address,
            "executor_port": executor_info.port,
            "executor_ssh_username": executor_info.ssh_username,
            "executor_ssh_port": executor_info.ssh_port,
        }

        logger.info(
            _m(
                "Add ssh key to pod",
                extra=get_extra_info({**default_extra, "payload": str(payload)}),
            ),
        )

        private_key = self.ssh_service.decrypt_payload(keypair.ss58_address, private_key)

        try:
            await self._prepare_known_hosts_policy(
                executor_info,
                payload.miner_hotkey,
                default_extra,
            )
        except AttestationError as exc:
            log_text = _m(
                "Attestation failed",
                extra=get_extra_info({**default_extra, "error": str(exc)}),
            )
            logger.error(log_text)
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=str(log_text),
                error_type=FailedContainerErrorTypes.AddSSkeyFailed,
                error_code=FailedContainerErrorCodes.UnknownError,
            )

        if not payload.user_public_keys:
            log_text = _m(
                "ssh key Add error: no public key",
                extra=get_extra_info({
                    **default_extra,
                    "container_name": payload.container_name,
                    "error": "No public keys",
                }),
            )
            logger.error(log_text)

            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=str(log_text),
                error_type=FailedContainerErrorTypes.AddSSkeyFailed,
                error_code=FailedContainerErrorCodes.NoSshKeys,
            )

        try:
            require_rental_docker_ssh_host_key(executor_info)
        except RentalDockerConnectionError as exc:
            log_text = _missing_rental_docker_host_key_log_text(default_extra, exc)
            logger.error(log_text)
            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=str(log_text),
                error_type=FailedContainerErrorTypes.AddSSkeyFailed,
                error_code=FailedContainerErrorCodes.UnknownError,
            )

        try:
            async with self.rental_docker_client_factory.connect(
                executor_info=executor_info,
                private_key=private_key,
            ) as docker_client:
                await self.add_ssh_public_keys_with_rental_docker(
                    docker_client=docker_client,
                    container_name=payload.container_name,
                    public_keys=payload.user_public_keys,
                    log_tag=f"add_ssh_key_{payload.pod_id}",
                    log_extra=default_extra,
                )

                logger.info(
                    _m(
                        "Added ssh key into Docker Container",
                        extra=get_extra_info({
                            **default_extra,
                            "container_name": payload.container_name
                        }),
                    ),
                )

                return SshPubKeyAdded(
                    miner_hotkey=payload.miner_hotkey,
                    executor_id=payload.executor_id,
                    pod_id=payload.pod_id,
                    workload_kind=payload.workload_kind,
                    user_public_keys=payload.user_public_keys,
                )
        except Exception as e:
            log_text = _m(
                "Failed add_ssh_key",
                extra=get_extra_info({**default_extra, "error": str(e)}),
            )
            logger.error(log_text, exc_info=True)

            return FailedContainerRequest(
                miner_hotkey=payload.miner_hotkey,
                executor_id=payload.executor_id,
                pod_id=payload.pod_id,
                workload_kind=payload.workload_kind,
                msg=str(log_text),
                error_type=FailedContainerErrorTypes.AddSSkeyFailed,
                error_code=FailedContainerErrorCodes.UnknownError,
            )

    def _get_preferred_ports(self, initial_port_count: int | None) -> list[int]:
        """Calculate preferred ports based on initial_port_count.

        - None: return all PREFERRED_POD_PORTS
        - Less than PREFERRED_POD_PORTS length: return limited list
        - More than PREFERRED_POD_PORTS length: return PREFERRED_POD_PORTS + sequential extras
        """
        if initial_port_count is None:
            return PREFERRED_POD_PORTS

        if initial_port_count <= len(PREFERRED_POD_PORTS):
            return PREFERRED_POD_PORTS[:initial_port_count]

        # Need more ports than available in PREFERRED_POD_PORTS
        max_port = max(PREFERRED_POD_PORTS)
        extra_count = initial_port_count - len(PREFERRED_POD_PORTS)
        extra_ports = [max_port + 1 + i for i in range(extra_count)]

        return list(PREFERRED_POD_PORTS) + extra_ports


async def _sweep_wedged_gpus_after_teardown(
    ssh_client: asyncssh.SSHClientConnection, log: "_BoundLog"
) -> None:
    """Cure any GPU the removed container left wedged; best-effort, caller guards errors.

    The signature is sampled twice, before and after a settle window, because the moment just
    after a SIGKILL is when a draining workload looks most like an orphaned kernel. A card that
    reads healthy immediately cannot be wedged, so the common teardown pays one cheap query
    pair and skips the wait entirely.
    """
    runner = SSHCommandRunner(ssh_client, max_retries=0)

    if not await query_wedged_gpu_uuids(runner):
        return

    await asyncio.sleep(GPU_WEDGE_SWEEP_SETTLE_SECONDS)
    wedged_uuids: list[str] = await query_wedged_gpu_uuids(runner)
    if not wedged_uuids:
        return

    for cure_outcome in await cure_wedged_gpus(runner, wedged_uuids):
        log.info(
            "Wedged GPU cure attempted after teardown",
            gpu_uuid=cure_outcome.gpu_uuid,
            cured=cure_outcome.cured,
            exit_code=cure_outcome.exit_code,
            output=cure_outcome.output,
            error=cure_outcome.error,
        )
