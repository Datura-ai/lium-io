import asyncio
import contextlib
import errno
import functools
import logging
import re
import shlex
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any, NamedTuple

import asyncssh
from pydantic import BaseModel

from core.docker_utils import (
    MAIN_PROCESS_EXITED,
    ContainerDeathDiagnostics,
    DockerCommand,
    collect_container_death_diagnostics,
)
from core.utils import _m, get_extra_info
from protocol.vc_protocol.compute_requests import PodRentalActiveResponse, RentedExecutorsResponse, RentedPod
from protocol.vc_protocol.validator_requests import (
    ContainerState,
    PodContainerState,
    PodSshResult,
    ResetVerifiedJobReason,
)

from ...const import (
    FILLER_CONTAINER_PREFIX,
    GPU_MEMORY_UTILIZATION_LIMIT,
    GPU_UTILIZATION_LIMIT,
    PARKED_SUFFIXES,
    POD_CONTAINER_NAME_GRACE_MINUTES,
)
from core.config import settings
from services import pod_ssh_probe
from services.gpu_reset import renter_gpu_reset_in_progress
from services.nvidia_devices import is_missing_gpu_link_error, link_gpus
from services.rental_docker_sdk import (
    START_COMMAND_EXIT_CODE_FILE,
    START_COMMAND_WRAPPER_ENVIRONMENT,
    _authorized_keys_lock,
)
from services.redis_service import (
    EXECUTOR_CREATE_LOCK_TIMEOUT,
    IN_CONTAINER_SSH_BOOTSTRAP_PATH,
    RECENT_FILLER_PREFIX,
    RECENT_FILLER_TTL_SECONDS,
    STOPPED_BY_RECOVERY_PREFIX,
    STOPPED_BY_RECOVERY_STOPPED,
)

from ..messages import PortCountMessages, TenantEnforcementMessages as Msg
from ..messages import render_message
from ..pipeline import Check, CheckResult, Context
from . import port_connectivity
from .gpu_fault_probe import forget_unknown_streak
from .gpu_usage import _fillers_off_their_image
from .port_connectivity import PortConnectivityCheck
from .provider_maintenance import maintenance_failure, maintenance_window_at_cycle_start
from .rental_owner import rental_of_this_node
from .rental_verification import _deleting_pod_states
from .task_time import task_seconds_left
from .port_count import (
    port_count_below_listing_floor,
    port_floor_what,
    port_shortfall_remediation,
    split_port_shortfall,
    split_ports_event,
    verdict_withheld_template,
)

logger = logging.getLogger(__name__)

# DAH-6141: a rental check the backend leaves unanswered holds the pod's verdict; from the 3rd such cycle in a row
# (about 30 min of holds at 15-min cycles) the down pod is judged as down until the backend answers or the pod runs,
# so a backend outage cannot hide one for long
RENTAL_STATE_UNKNOWN_PREFIX = "rental_state_unknown:"
RENTAL_STATE_UNKNOWN_MAX_HELD = 2
RENTAL_STATE_UNKNOWN_TTL_SECONDS = 3600
RENTAL_STATE_UNKNOWN_REDIS_TIMEOUT_SEC = 2


async def _hold_for_unknown_rental_state(ctx: Context, pod_id: str, *, record: bool) -> bool:
    """True to hold this cycle's verdict, counting the consecutive unanswered cycles.

    The count stays at its limit (TTL refreshed) until an answer or a running pod clears it. Redis down or slow: not
    held, as before the hold existed. A dry run (record=False) reads the count and never changes it."""
    redis, key = ctx.services.redis, f"{RENTAL_STATE_UNKNOWN_PREFIX}{pod_id}"

    async def count() -> bool:
        held = int(await redis.get(key) or 0)
        if record:
            await redis.set(
                key, str(min(held + 1, RENTAL_STATE_UNKNOWN_MAX_HELD)), ex=RENTAL_STATE_UNKNOWN_TTL_SECONDS
            )
        return held < RENTAL_STATE_UNKNOWN_MAX_HELD

    try:
        return await asyncio.wait_for(count(), timeout=RENTAL_STATE_UNKNOWN_REDIS_TIMEOUT_SEC)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Unanswered rental check count unreadable for %s, judged now: %s", pod_id, exc)
        return False


async def _forget_unknown_rental_state(ctx: Context, pod_id: str) -> None:
    """An answer or a running pod ends the unanswered streak."""
    redis, key = ctx.services.redis, f"{RENTAL_STATE_UNKNOWN_PREFIX}{pod_id}"

    async def forget() -> None:
        if await redis.get(key) is not None:  # the usual case writes nothing
            await redis.delete(key)

    try:
        await asyncio.wait_for(forget(), timeout=RENTAL_STATE_UNKNOWN_REDIS_TIMEOUT_SEC)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Unanswered rental check count not cleared for %s: %s", pod_id, exc)


# cycle time kept after the rented pod reads, to report the result and close the shell
POD_READ_RESERVE_SECONDS = 30
# The in-pod authorized_keys read runs under the renter's CPU limit. A host-side `timeout` ends it past this bound,
# so a renter's own load reads as keys unknown, not as a dead connection (DAH-7906).
POD_KEYS_READ_TIMEOUT_SECONDS = 20
_HOST_TIMEOUT_EXITS = (124, 137)  # GNU timeout: 124 after TERM, 128+9 when -k had to KILL
# kept between the host bound and the caller's deadline: `timeout -k 5` kills 5 s after the bound, plus the reply
_POD_KEYS_READ_DEADLINE_MARGIN_SECONDS = 8
_POD_KEYS_READ_MIN_SECONDS = 1


def _pod_exec_host_bound(deadline: float | None) -> int:
    # the host bound for an in-pod command, ending (with the `-k 5` kill and the reply) before the caller's own
    # bound would cancel it; under _POD_KEYS_READ_MIN_SECONDS means there is no time to start one
    if deadline is None:
        return POD_KEYS_READ_TIMEOUT_SECONDS
    left = deadline - asyncio.get_running_loop().time() - _POD_KEYS_READ_DEADLINE_MARGIN_SECONDS
    return min(POD_KEYS_READ_TIMEOUT_SECONDS, int(left))


def _deleting_containers(ctx: Context, deleting_pods: list[dict[str, str]]) -> list[str]:
    """The containers of the node's pods being deleted; without a recorded id the name is all there is."""
    scraped = _scraped_container_ids(ctx)
    return [
        pod["container_name"]
        for pod in deleting_pods
        if _is_the_created_container(pod.get("container_id"), scraped.get(pod["container_name"], ""))
    ]


def _scraped_container_ids(ctx: Context) -> dict[str, str]:
    return {
        str(entry.get("name") or ""): str(entry.get("container_id") or "")
        for entry in ((ctx.state.specs or {}).get("docker") or {}).get("containers") or []
        if isinstance(entry, dict)
    }


async def _remember_fillers(ctx: Context, names: list[str]) -> None:
    container_ids = _scraped_container_ids(ctx)
    # a container running another image under a listed filler's name is not our load: its id is never recorded
    off_image = await _fillers_off_their_image(ctx, set(names)) if names else []
    try:
        for name in (name for name in names if name not in off_image):
            # the record is the container itself: a replacement under the same name is not our load
            if container_ids.get(name):
                key = f"{RECENT_FILLER_PREFIX}{ctx.executor.uuid}:{name}"
                await ctx.services.redis.set(key, container_ids[name], ex=RECENT_FILLER_TTL_SECONDS)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Recent filler record not written for %s: %s", ctx.executor.uuid, exc)


async def _recently_listed_fillers(ctx: Context, names: set[str]) -> list[str]:
    """The filler-named containers the snapshot listed on THIS node within RECENT_FILLER_TTL_SECONDS: our own load."""
    found = []
    container_ids = _scraped_container_ids(ctx)
    try:
        for name in sorted(names):
            if not name.startswith(FILLER_CONTAINER_PREFIX) or not container_ids.get(name):
                continue
            recorded = await ctx.services.redis.get(f"{RECENT_FILLER_PREFIX}{ctx.executor.uuid}:{name}")
            if isinstance(recorded, bytes):
                recorded = recorded.decode()
            if recorded == container_ids[name]:
                found.append(name)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Recent filler records unreadable for %s: %s", ctx.executor.uuid, exc)
    # the remembered name alone is not enough: a container reusing it must also run the image we started
    off_image = await _fillers_off_their_image(ctx, set(found)) if found else []
    return [name for name in found if name not in off_image]


def _has_gpu_process_outside_container(rented_pods: list[str], processes: Iterable[dict]) -> bool:
    """True when any process is missing a container or belongs to a different container."""
    for process in processes:
        process_container = process.get("container_name")
        if not process_container or process_container not in rented_pods:
            return True
    return False


def _is_gpu_usage_within_limits(gpu_details: Iterable[dict], gpu_processes: Iterable[dict]) -> bool:
    """True when utilisation metrics do not exceed protocol limits."""
    if not gpu_processes:
        return True

    for detail in gpu_details:
        utilisation = detail.get("gpu_utilization", GPU_UTILIZATION_LIMIT)
        memory_utilisation = detail.get("memory_utilization", GPU_MEMORY_UTILIZATION_LIMIT)

        if utilisation >= GPU_UTILIZATION_LIMIT or memory_utilisation > GPU_MEMORY_UTILIZATION_LIMIT:
            return False

    return True


def _gpu_usage_violation_details(
    gpu_details: Iterable[dict],
    gpu_processes: Iterable[dict],
) -> dict:
    """Prepare diagnostic data describing the observed GPU usage."""
    processes = list(gpu_processes)
    utilisation = None
    memory_utilisation = None

    for detail in gpu_details:
        utilisation = detail.get("gpu_utilization")
        memory_utilisation = detail.get("memory_utilization")

        exceeds_utilisation = utilisation is not None and utilisation >= GPU_UTILIZATION_LIMIT
        exceeds_memory = memory_utilisation is not None and memory_utilisation > GPU_MEMORY_UTILIZATION_LIMIT

        if exceeds_utilisation or exceeds_memory:
            break
    else:
        utilisation = None
        memory_utilisation = None

    utilisation_display = (
        f"{utilisation}%"
        if utilisation is not None
        else f">={GPU_UTILIZATION_LIMIT}%"
    )
    memory_display = (
        f"{memory_utilisation}%"
        if memory_utilisation is not None
        else f">{GPU_MEMORY_UTILIZATION_LIMIT}%"
    )

    return {
        "gpu_utilization": utilisation_display,
        "vram_utilization": memory_display,
        "process_count": len(processes),
    }


# The backend's create is still running for a pod in these statuses (a first rental or a reboot), and it
# records the container name only when that create answers: a custom-Dockerfile build can take longer
# than the grace below.
_CREATE_IN_FLIGHT_POD_STATUSES = frozenset({"PENDING", "REBOOT_PENDING"})


def _within_container_name_grace(pod: RentedPod) -> bool:
    """An unnamed pod is waited for while the backend's create is still running, else only this long
    after it was created; a pod with no created_at (backend predates the field) is waited for as before."""
    if pod.status in _CREATE_IN_FLIGHT_POD_STATUSES or pod.created_at is None:
        return True
    created_at = pod.created_at
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=UTC)
    return datetime.now(UTC) - created_at < timedelta(minutes=POD_CONTAINER_NAME_GRACE_MINUTES)


@dataclass
class _DownedPodOutcome:
    """What the check does with a rented pod that was found not running."""

    # None means the pod is up again and the loop moves on to the next pod.
    failure: CheckResult | None
    # keys of the recovered container, reported instead of the ones read before it went down.
    ssh_pub_keys: list[str]
    # DAH-3338: what the backend is told about the container — running when the recovery brought
    # it back, unknown when the transport died, else the state the diagnostics read before the
    # recovery was attempted.
    container_state: ContainerState


class HalfStartedStopRetryCheck:
    """F-31: a failed start whose stop and kill failed may have left a pod running without its mount. Every such stop
    on this node is retried first in the cycle, before any check that can halt it, rented or not: the pod may be gone
    from the rental since (deleted, reassigned) while its old run still writes the renter's data unencrypted.
    Never fails or halts the cycle; a stop still refused stays pending for the next one."""

    check_id = "executor.recover.half_started_stops"
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        try:
            async with asyncio.timeout(
                min(_HALF_STARTED_STOP_CHECK_SEC, max(1.0, task_seconds_left(ctx) - POD_READ_RESERVE_SECONDS))
            ):
                await ctx.services.pod_recovery.retry_pending_half_started_stops(
                    executor_info=ctx.executor,
                    private_key=ctx.executor_ssh_private_key,
                    default_extra=ctx.default_extra,
                )
        except Exception as exc:  # noqa: BLE001 — its own failures are logged inside; the cycle goes on
            _log_recovery_failed("POD_HALF_STARTED_STOP_STILL_PENDING", ctx, None, None, exc)
        event = render_message(
            Msg.HALF_STARTED_STOPS_RETRIED, ctx=ctx, check_id=self.check_id, what={"executor_uuid": ctx.executor.uuid}
        )
        return CheckResult(passed=True, event=event)


class MissingGpuLinkCheck:
    """DAH-8897: a host reboot removes the links a partial rental's GPUs are attached by, so Docker refuses its start.
    Makes the links and starts every rental and Default Job refused for that, before any pod is judged and in a
    maintenance window too: Docker started them at boot itself while they had device numbers. A container that does not
    start never keeps the next one down."""

    check_id = "executor.recover.missing_gpu_links"
    # starts containers on the host: never replayed after a dropped session
    replays_after_session_drop = False
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        started: list[str] = []
        try:
            await self._start_refused(ctx, started)
        except Exception as exc:  # noqa: BLE001 — a dead transport is judged by the checks after this one
            _log_recovery_failed("MISSING_GPU_LINK_START_FAILED", ctx, None, None, exc)
        event = render_message(
            Msg.MISSING_GPU_LINKS_CHECKED, ctx=ctx, check_id=self.check_id, what={"started_containers": started}
        )
        return CheckResult(passed=True, event=event)

    async def _start_refused(self, ctx: Context, started: list[str]) -> None:
        rented_executor, rented_data = rental_of_this_node(ctx), ctx.state.rented_data
        pods = {pod.docker_container_name: pod for pod in (rented_executor.pods if rented_executor else [])}
        names = [*pods, *(rented_data.get_filler_containers(ctx.executor.uuid) if rented_data else [])]
        if not names or not ctx.executor_ssh_private_key:
            return
        # a name without a container only adds a line to stderr
        listed = await ctx.ssh.run(
            "/usr/bin/docker inspect -f "
            "'{{if not .State.Running}}{{.Name}} {{.State.FinishedAt}} {{json .State.Error}}{{end}}' "
            f"{shlex.join(names)}",
            timeout=POD_READ_RESERVE_SECONDS,
        )
        rows = [line.lstrip("/").split(" ", 2) for line in (listed.stdout or "").splitlines() if line.strip()]
        refused = [row for row in rows if is_missing_gpu_link_error(row[-1])]
        if not refused or not await link_gpus(ctx.ssh):
            return
        kept_for_the_checks = task_seconds_left(ctx) / 2
        for index, (name, finished_at, error) in enumerate(refused):
            pod = pods.get(name)
            pod_id = pod.pod_id if pod else name.removeprefix(FILLER_CONTAINER_PREFIX)
            # an equal share of what is left: a start that hangs leaves the others their turn
            share = (task_seconds_left(ctx) - kept_for_the_checks) / (len(refused) - index)
            try:
                async with _no_create_in_flight(ctx, pod_id, pod.status if pod else None) as clear:
                    if not clear:
                        continue
                    async with asyncio.timeout(min(_RECOVERY_DEADLINE_SEC, share)):
                        if pod is None:
                            result = await ctx.ssh.run(f"/usr/bin/docker start {shlex.quote(name)}")
                            if result.exit_status != 0:
                                raise RuntimeError((result.stderr or "").strip())
                        elif not await self._start_rental(ctx, pod, finished_at, error):
                            continue
                started.append(name)
            except Exception as exc:  # noqa: BLE001 — the next container still gets its start
                _log_recovery_failed("MISSING_GPU_LINK_START_FAILED", ctx, name, pod_id, exc)

    async def _start_rental(self, ctx: Context, pod: RentedPod, finished_at: str, error: str) -> bool:
        rental_active = await ctx.services.backend.get_pod_rental_active(pod.pod_id)
        if rental_active is None or _rental_ended(rental_active):
            return False
        # the pod recovery guards the pod's network, mounts an encrypted volume again and brings sshd back
        if not await _recover_pod_after_stale_vloopback_mount(
            ctx,
            pod.docker_container_name,
            pod.pod_id,
            {"container_error": error},
            rental_active.local_volume_path,
            pod.container_id,
        ):
            return False
        await _report_host_reboot_recovery(ctx, pod.pod_id, finished_at)
        return True


class TenantEnforcementCheck:
    """Handle the specialised flow when the executor is already rented to a tenant.

    The legacy code short-circuited out of validation in this scenario after checking pod
    health, GPU ownership, ports, and score adjustments. Keeping it as a single check
    documents that bespoke behaviour and ensures we still emit the historical log format.
    """

    check_id = "executor.validate.rented_state"
    # starts named containers / recovers the pod on the host: never replayed after a dropped session
    replays_after_session_drop = False
    fatal = True

    def __init__(self, recover_stale_pods: bool = True, egress_guard: Check | None = None):
        # A dry run reports a pod as down but must not touch the executor: the DAH-2306 recovery
        # rmdirs a host path and starts a customer's container.
        self.recover_stale_pods = recover_stale_pods
        # DAH-6442: run only in the confirmed-rented halt below, so it never delays a scored step
        self.egress_guard = egress_guard

    async def run(self, ctx: Context) -> CheckResult:
        # NOTE: stale-container cleanup now runs earlier, in StaleContainerCleanupCheck
        # (before the port checks), so an orphaned non-rented container can't deadlock
        # port verification. See that check for the full rationale (DAH-2164 follow-up).

        # Get rented executor from context instead of Redis
        rented_data = ctx.state.rented_data
        rented_executor = rental_of_this_node(ctx, log_mismatch=True)
        # EVERY filler on the node: a partially rented split node keeps one filler per free VRAM
        # bundle running beside the renter (DAH-2465/DAH-2467), and allowlisting only the first
        # makes its siblings' GPU processes read as usage outside the tenant.
        filler_containers = rented_data.get_filler_containers(ctx.executor.uuid) if rented_data else []
        filler_container = filler_containers[0] if filler_containers else None
        await _remember_fillers(ctx, filler_containers)

        if not rented_executor or not rented_executor.pods:
            extra = {**ctx.default_extra, "rented": False}
            if filler_container:
                extra["filler_container"] = filler_container

            what = {"executor_uuid": ctx.executor.uuid}
            if filler_container:
                what["filler_container"] = filler_container
            event = render_message(
                Msg.NOT_RENTED,
                ctx=ctx,
                check_id=self.check_id,
                what=what,
                extra=extra
            )
            return CheckResult(
                passed=True,
                event=event,
                updates={
                    "rented": False,
                    "ssh_pub_keys": None,
                    "default_extra": extra,
                },
            )

        rented_pods = rented_executor.pods
        extra = {
            **ctx.default_extra,
            "rented": True,
            "rented_pods": [{"name": p.container_name, "pod_id": p.pod_id} for p in rented_pods],
        }
        # DAH-2467: hints that only part of a split box is rented; omitted when any pod's
        # count is unknown, matching the whole-box fallback the incentive engine uses.
        known_pod_gpu_counts: list[int] = [pod.gpu_count for pod in rented_pods if pod.gpu_count]
        if rented_pods and len(known_pod_gpu_counts) == len(rented_pods):
            extra["rented_gpu_count"] = sum(known_pod_gpu_counts)

        # the node's pods being deleted are off the rented list, and this halt ends the cycle before the rental check
        # that would read them: read here, an absent container lets the backend close that rental
        deleting_pods = rented_data.deleting_pods_by_executor.get(ctx.executor.uuid, []) if rented_data else []
        deleting_states = await _deleting_pod_states(ctx, deleting_pods)

        # DAH-3338: pod_id -> what this cycle saw of its container. A pod the loop never reached
        # (an earlier pod's verdict returned first, or the transport died) is reported unknown.
        state_by_pod_id: dict[str, ContainerState] = {}
        # DAH-6141: pods whose rental the backend confirmed closed, skipped because a sibling is not closed
        closed_pod_ids: set[str] = set()
        # pods whose container dockerd reported restarting this cycle
        restarting_pod_ids: set[str] = set()
        # DAH-7429: running pods whose start command has ended, with its exit code
        start_run_by_pod_id: dict[str, StartCommandRun] = {}

        def with_pod_states(result: CheckResult) -> CheckResult:
            if result.updates.get("rented") is not False:
                # the run ends here as rented and never reaches the kernel-fault probe, so the no-verdicts before
                # and after it are not in a row. A stale-pod run goes on as idle (rented=False) and is probed: no reset.
                forget_unknown_streak(ctx)
            return _with_pod_states(
                result, ctx, rented_pods, state_by_pod_id, restarting_pod_ids, deleting_states, start_run_by_pod_id
            )

        # DAH-4709: inside the window every pod's state is still read for the backend, but a pod that is down
        # is the provider's work, not POD_NOT_RUNNING, and is not recovered.
        maintenance_window = maintenance_window_at_cycle_start(ctx)

        for pod_index, pod in enumerate(rented_pods):
            pod_container_name = pod.docker_container_name
            pod_id = pod.pod_id
            try:
                # bounded by the cycle time budget: a read hung on a dead shell ends as a TimeoutError (an OSError),
                # so the cycle reports the node unreachable instead of being dropped without a result
                async with asyncio.timeout(max(1.0, task_seconds_left(ctx) - POD_READ_RESERVE_SECONDS)) as bound:
                    recorded_id = pod.container_id
                    pod_read = await _check_pod_running_and_read_authorized_keys(
                        ctx.ssh, pod_container_name, ctx.default_extra, recorded_id, deadline=bound.when()
                    )
                if pod_read.running and not _is_the_created_container(recorded_id, pod_read.container_id):
                    first_id = pod_read.container_id
                    verdict, reread, current_id = await _reread_pod_identity(
                        ctx, pod_container_name, pod_id, first_id
                    )
                    if verdict == "replaced":
                        outcome = await self._replaced_outcome(
                            ctx, pod_container_name, pod_id, current_id, first_id, extra
                        )
                        state_by_pod_id[pod_id] = outcome.container_state
                        if maintenance_window is None:
                            return with_pod_states(outcome.failure)
                        # the provider's window: the recorded container's state is reported, the verdict is the
                        # window's, which keeps verification
                        ssh_pub_keys = []
                        continue
                    if verdict == "deferred":
                        state_by_pod_id[pod_id] = ContainerState.UNKNOWN
                        extra.setdefault("pods_identity_deferred", []).append(pod_id)
                        ssh_pub_keys = []
                        continue
                    pod_read, recorded_id = reread, current_id
                pod_running, ssh_pub_keys = pod_read.running, pod_read.authorized_keys
                if pod_read.restarting:
                    restarting_pod_ids.add(pod_id)
                # Docker calls it running, but nothing in it works: never reported as running
                running_state = ContainerState.UNKNOWN if pod_read.main_process_exited else ContainerState.RUNNING
            except (asyncssh.Error, OSError) as exc:
                return with_pod_states(
                    _executor_transport_unreachable_result(
                        ctx=ctx,
                        check_id=self.check_id,
                        container_name=pod_container_name,
                        pod_id=pod_id,
                        transport_error=exc,
                        extra=extra,
                    )
                )
            if pod_running and self.recover_stale_pods:  # a dry run never touches a live pod
                try:
                    # False once a pod that could not be remounted was stopped: judged below as down
                    pod_running = await _restore_missing_volume_mount(
                        ctx, pod_container_name, pod_id, pod.status, recorded_id
                    )
                except (asyncssh.Error, OSError) as exc:
                    return with_pod_states(
                        _executor_transport_unreachable_result(
                            ctx=ctx,
                            check_id=self.check_id,
                            container_name=pod_container_name,
                            pod_id=pod_id,
                            transport_error=exc,
                            extra=extra,
                        )
                    )
                if not pod_running:
                    stop_outcome = await ctx.services.pod_recovery.unmounted_stop_outcome(pod_id)
                    if stop_outcome == "failed":
                        # docker refused the stop: the pod still runs without its mount, taking the renter's writes
                        # unencrypted onto the host disk, so the host fails the check (lio#1827 review)
                        extra.setdefault("pods_stop_refused", []).append(pod_id)
                        # bounded: a stalled read must not let the task deadline cancel this failure unpublished
                        diagnostics = await _collect_pod_diagnostics(
                            ctx.ssh,
                            recorded_id or pod_container_name,
                            timeout=max(1.0, task_seconds_left(ctx) - POD_READ_RESERVE_SECONDS),
                        )
                        state = _container_state_from_diagnostics(diagnostics)
                        state_by_pod_id[pod_id] = running_state if state == ContainerState.RUNNING else state
                        return with_pod_states(
                            self._pod_not_running_failure(ctx, pod_container_name, pod_id, diagnostics, extra)
                        )
                    # stopped by this cycle's own restore: a second recovery now would eat the result's reserve,
                    # so the next cycle restarts it (lio#1827 review F-17); a stop it could not confirm is judged
                    # then as well, not counted as ours
                    if stop_outcome == "unknown":
                        state_by_pod_id[pod_id] = ContainerState.UNKNOWN
                    else:
                        state_by_pod_id[pod_id] = ContainerState.EXITED
                        extra.setdefault("pods_stopped_by_validator", []).append(pod_id)
                    ssh_pub_keys = []
                    continue
            if pod_running:
                state_by_pod_id[pod_id] = running_state
                if ssh_pub_keys is not None:
                    start_run = await _read_start_command_run(ctx, pod_read.container_id)
                    if start_run is not None:
                        start_run_by_pod_id[pod_id] = start_run
                if self.recover_stale_pods:
                    await _clear_leftover_recovery_mark(ctx, pod_container_name, pod_id, pod.status, recorded_id=recorded_id)
                    await _forget_unknown_rental_state(ctx, pod_id)
                    ctx.ssh_reopens.append((pod, pod_read.container_id))
            elif pod.container_name_pending and _within_container_name_grace(pod):
                # DAH-4315: the backend lists a pod before it records the container's name, so
                # its container may still be being created. Judged next cycle, not penalised.
                state_by_pod_id[pod_id] = ContainerState.UNKNOWN
                extra.setdefault("pods_awaiting_container", []).append(pod_id)
                ssh_pub_keys = []
                continue
            elif await renter_gpu_reset_in_progress(ctx.services.redis, ctx.miner_hotkey, ctx.executor.uuid, pod_id):
                # DAH-4658: the renter's own GPU reset stops the pod for a moment. Judged next cycle, not penalised.
                state_by_pod_id[pod_id] = ContainerState.UNKNOWN
                extra.setdefault("pods_resetting_gpus", []).append(pod_id)
                ssh_pub_keys = []
                continue
            else:
                # the pod's own container, by its recorded id: another one under its name is not its state or its absence
                diagnostics = await _collect_pod_diagnostics(ctx.ssh, recorded_id or pod_container_name)
                state_by_pod_id[pod_id] = _container_state_from_diagnostics(diagnostics)
                if maintenance_window is not None:
                    ssh_pub_keys = []
                    continue
                rental_active = await _read_listed_pod_rental(ctx, pod_id)
                if rental_active is None:
                    if await _hold_for_unknown_rental_state(ctx, pod_id, record=self.recover_stale_pods):
                        # the backend did not answer, so the renter may have ended the pod since the batch-start
                        # list. Judged next cycle, not penalised or restarted.
                        extra.setdefault("pods_rental_state_unknown", []).append(pod_id)
                        ssh_pub_keys = []
                        continue
                elif self.recover_stale_pods:  # a dry run never changes the count
                    await _forget_unknown_rental_state(ctx, pod_id)
                if rental_active and _rental_ended(rental_active):
                    if not await _every_listed_pod_stale(ctx, rented_pods, pod_index, closed_pod_ids):
                        # one rule (DAH-6141): a closed pod never decides the node while a sibling is running, down
                        # with an open rental or unanswered; the loop judges that sibling, the node stays rented
                        # (its container stays on the GPU tenant list: the GPU snapshot may predate its end)
                        closed_pod_ids.add(pod_id)
                        ssh_pub_keys = []
                        continue
                    stale_what = {
                        "pod_id": pod_id,
                        "container_name": pod_container_name,
                        "executor_uuid": ctx.executor.uuid,
                        "pod_status": rental_active.status,
                        "rental_closed_at": (
                            rental_active.rental_closed_at.isoformat()
                            if rental_active.rental_closed_at
                            else None
                        ),
                        "diagnostics": diagnostics,
                    }
                    if ctx.state.port_check_deferred:
                        # DAH-5851: idle now, on a deferred port check: withheld, as PortCountCheck withholds an idle node
                        await port_connectivity.spend_disk_pressure_deferrals(ctx)
                        return with_pod_states(
                            CheckResult(
                                passed=False,
                                event=render_message(
                                    verdict_withheld_template(ctx.state),
                                    ctx=ctx,
                                    check_id=self.check_id,
                                    what={"stale_pod": stale_what},
                                    extra=extra,
                                ),
                                updates={"default_extra": extra, "rented": False, "ssh_pub_keys": None},
                            )
                        )
                    # PortCountCheck exempted this node from the port floor because the batch-start rented
                    # list named a pod; the node goes on as unrented with a count the backend will not list.
                    # Every listed pod is stale here (the check above): the floor applies to an idle node.
                    port_count_below_floor = port_count_below_listing_floor(ctx.state)
                    # DAH-3698 (owner rule): only a rented split node is exempt from its per-split ports, so a
                    # node whose every listed pod is stale is idle and needs them
                    split_short = split_port_shortfall(ctx.state)
                    reprobed: dict[str, Any] = {}
                    if split_short is not None:
                        # the probe skipped the stale pods' ports: re-probe them all, only answering ports count
                        split_short, reprobed = await _reprobe_split_shortfall(ctx, split_short, rented_pods)
                        if "rented_data" in reprobed:
                            # a replacement rental took the node since the snapshot: judge it as the rented node it is
                            # the re-probe's ports and count go with it, so allocation and idle pay read one measurement
                            rented_now = replace(reprobed["state"], rented_data=reprobed["rented_data"])
                            rerun = await self.run(
                                ctx.model_copy(update={"state": rented_now, "port_count": reprobed["port_count"]})
                            )
                            return rerun.model_copy(
                                update={"updates": {"port_count": reprobed["port_count"], **rerun.updates}}
                            )
                    else:
                        split_short = None
                    if split_short is not None:
                        event = split_ports_event(
                            ctx,
                            self.check_id,
                            # a completed re-probe is a current reading; the pipeline flag itself stays as it was
                            replace(reprobed["state"], port_check_deferred=False) if "state" in reprobed else ctx.state,
                            *split_short,
                            what={"stale_pod": stale_what},
                            extra=extra,
                        )
                        return with_pod_states(
                            CheckResult(
                                passed=False,
                                event=event,
                                updates={"default_extra": extra, "rented": False, "ssh_pub_keys": None, **reprobed},
                            )
                        )
                    if port_count_below_floor is not None:
                        event = render_message(
                            PortCountMessages.INSUFFICIENT_PORTS,
                            ctx=ctx,
                            check_id=self.check_id,
                            what={**port_floor_what(ctx.state, port_count_below_floor), "stale_pod": stale_what},
                            remediation=port_shortfall_remediation(ctx.state),
                            extra=extra,
                        )
                        return with_pod_states(
                            CheckResult(
                                passed=False,
                                event=event,
                                updates={"default_extra": extra, "rented": False, "ssh_pub_keys": None},
                            )
                        )
                    event = render_message(
                        Msg.STALE_POD_NOT_RUNNING,
                        ctx=ctx,
                        check_id=self.check_id,
                        what=stale_what,
                        extra=extra,
                    )
                    return with_pod_states(
                        CheckResult(
                            passed=True,
                            event=event,
                            updates={
                                "default_extra": extra,
                                "rented": False,
                                "ssh_pub_keys": None,
                                # a later halt judges only a fresher rental read, never this listing twice (a
                                # second answer could differ)
                                "rentals_judged_closed": ctx.state.rented_data,
                                **reprobed,
                            },
                        )
                    )

                outcome = await self._recover_downed_pod(
                    ctx=ctx,
                    container_name=pod_container_name,
                    pod_id=pod_id,
                    pod_status=pod.status,
                    diagnostics=diagnostics,
                    local_volume_path=rental_active.local_volume_path if rental_active else None,
                    extra=extra,
                    recorded_id=recorded_id,
                )
                state_by_pod_id[pod_id] = outcome.container_state
                if outcome.failure:
                    return with_pod_states(outcome.failure)
                ssh_pub_keys = outcome.ssh_pub_keys
                # Just recovered: judged from the renter's side next cycle, not on the way up.
                continue

            if ssh_pub_keys is None:
                # dockerd refused the keys read
                ssh_pub_keys = []

        if maintenance_window is not None:
            return with_pod_states(
                maintenance_failure(
                    ctx,
                    self.check_id,
                    maintenance_window,
                    extra,
                    default_extra=extra,
                    rented=True,
                    ssh_pub_keys=ssh_pub_keys,
                )
            )

        if closed_pod_ids:
            # reported only: the cycle keeps the batch-start rental view the split sizing and pay were built from,
            # as for any pod that ends between cycles; the next cycle's list no longer names it
            extra["pods_rental_closed"] = sorted(closed_pod_ids)
        # a closed pod's container is still the renter's, and the GPU snapshot may predate its end; the same goes for a
        # pod whose delete is under way
        container_names = [pod.docker_container_name for pod in rented_pods]
        container_names.extend(_deleting_containers(ctx, deleting_pods))
        container_names.extend(filler_containers)
        gpu_processes = list(ctx.state.gpu_processes)
        gpu_running_outside = _has_gpu_process_outside_container(container_names, gpu_processes)
        if gpu_running_outside and not rented_executor.owner_flag:
            unlisted = {process.get("container_name") or "" for process in gpu_processes} - set(container_names)
            container_names.extend(await _recently_listed_fillers(ctx, unlisted))
            gpu_running_outside = _has_gpu_process_outside_container(container_names, gpu_processes)

        if not rented_executor.owner_flag and gpu_running_outside:
            gpu_details = ctx.state.gpu_details
            if not _is_gpu_usage_within_limits(gpu_details, gpu_processes):
                observation = _gpu_usage_violation_details(gpu_details, gpu_processes)
                event = render_message(
                    Msg.GPU_OUTSIDE_TENANT,
                    ctx=ctx,
                    check_id=self.check_id,
                    what={
                        "expected_containers": container_names,
                        "process_count": observation["process_count"],
                        "gpu_utilization": observation["gpu_utilization"],
                        "vram_utilization": observation["vram_utilization"],
                        "gpu_processes": gpu_processes,
                    },
                    extra=extra
                )
                return with_pod_states(
                    CheckResult(
                        passed=False,
                        event=event,
                        updates={"default_extra": extra, "ssh_pub_keys": ssh_pub_keys},
                    )
                )

        score_calculator = ctx.services.score_calculator
        actual_score, job_score, warning_message = score_calculator(ctx, True)

        what = {
            "contract_version": ctx.contract_version,
            "collateral": ctx.collateral_deposited,
            "actual_score": actual_score,
            "job_score": job_score,
        }
        event = render_message(
            Msg.ALREADY_RENTED,
            ctx=ctx,
            check_id=self.check_id,
            impact=f"Reported rented score={job_score} (actual={actual_score})",
            remediation=f"No action needed.{warning_message}" if warning_message else "No action needed.",
            what=what,
            extra=extra
        )
        guard_events = [(await self.egress_guard.run(ctx)).event] if self.egress_guard else []

        return with_pod_states(
            CheckResult(
                passed=True,
                event=event,
                extra_events=guard_events,
                updates={
                    "default_extra": extra,
                    "rented": True,
                    "ssh_pub_keys": ssh_pub_keys,
                    "score": actual_score,
                    "job_score": job_score,
                    "score_warning": warning_message or None,
                    "log_status": "info",
                    "log_text": event.event,
                    "success": True,
                },
                halt=True,
            )
        )

    async def _recover_downed_pod(
        self,
        *,
        ctx: Context,
        container_name: str,
        pod_id: str,
        pod_status: str | None,
        diagnostics: dict[str, object],
        local_volume_path: str | None,
        extra: dict[str, Any],
        recorded_id: str | None = None,
    ) -> _DownedPodOutcome:
        # a rented pod found not running: heal it when it carries the DAH-2306 reboot signature,
        # and report POD_NOT_RUNNING only if it is still down afterwards.
        pod_running = False
        ssh_pub_keys: list[str] = []
        container_state = _container_state_from_diagnostics(diagnostics)

        def unreachable(exc: BaseException) -> _DownedPodOutcome:
            return _DownedPodOutcome(
                failure=_executor_transport_unreachable_result(
                    ctx=ctx,
                    check_id=self.check_id,
                    container_name=container_name,
                    pod_id=pod_id,
                    transport_error=exc,
                    extra=extra,
                ),
                ssh_pub_keys=[],
                container_state=ContainerState.UNKNOWN,
            )

        # read by the recorded id, the diagnostics say whether the pod's container exists; whether its name is free is
        # its own read, so a recorded container parked under another name is still recovered and attributed
        name_free = diagnostics.get("container_missing") is True
        if recorded_id:
            try:
                name_free = await _container_absent(ctx, container_name)
            except (asyncssh.Error, OSError) as exc:
                return unreachable(exc)
        if self.recover_stale_pods:
            try:
                # each recovery compares the container it selects with the recorded id before any change
                if await _recover_parked_pod_container(
                    ctx, container_name, pod_id, pod_status, diagnostics, local_volume_path, recorded_id,
                    name_free=name_free,
                ) or await _recover_pod_after_stale_vloopback_mount(
                    ctx, container_name, pod_id, diagnostics, local_volume_path, recorded_id
                ):
                    # Re-read the pod, so the recovered container's own SSH keys are what gets
                    # reported and a start that did not stick still lands on POD_NOT_RUNNING.
                    pod_read = await _check_pod_running_and_read_authorized_keys(
                        ctx.ssh, container_name, ctx.default_extra, recorded_id
                    )
                    if pod_read.running and not _is_the_created_container(recorded_id, pod_read.container_id):
                        # the same re-check as the first read: an edit may have finished since the recovery
                        first_id = pod_read.container_id
                        verdict, reread, current_id = await _reread_pod_identity(ctx, container_name, pod_id, first_id)
                        if verdict == "replaced":
                            return await self._replaced_outcome(
                                ctx, container_name, pod_id, current_id, first_id, extra
                            )
                        if verdict == "deferred":
                            extra.setdefault("pods_identity_deferred", []).append(pod_id)
                            return _DownedPodOutcome(
                                failure=None, ssh_pub_keys=[], container_state=ContainerState.UNKNOWN
                            )
                        pod_read = reread
                    if pod_read.main_process_exited:
                        return _DownedPodOutcome(
                            failure=None, ssh_pub_keys=[], container_state=ContainerState.UNKNOWN
                        )
                    pod_running, ssh_pub_keys = pod_read.running, pod_read.authorized_keys or []
                    container_finished_at = diagnostics.get("container_finished_at")
                    if pod_running and isinstance(container_finished_at, str):
                        await _report_host_reboot_recovery(ctx, pod_id, container_finished_at)
            except (asyncssh.Error, OSError) as exc:
                # Recovery adds SSH round-trips to the executor inside the DAH-2055 window, so
                # losing the transport here means pod state is unknown, not "pod down".
                return unreachable(exc)

        if pod_running:
            extra.setdefault("recovered_pods", []).append(container_name)
            return _DownedPodOutcome(
                failure=None, ssh_pub_keys=ssh_pub_keys, container_state=ContainerState.RUNNING
            )

        host_fault = await _host_gpu_container_failure(ctx, pod_status)
        if host_fault is not None:
            return _DownedPodOutcome(
                failure=self._reboot_failed_host_fault_result(
                    ctx, container_name, pod_id, host_fault, extra
                ),
                ssh_pub_keys=[],
                container_state=container_state,
            )

        # a pod the validator stopped itself (its mount could not be restored) is down, but not by the
        # host: reported down through its pod state, yet no failed check or host reset, so a renter
        # breaking the mount from inside cannot fail the provider's validation or get the node reset
        # only a stop's mark: a mark written before a rename that then failed stopped nothing
        stopped_by_validator = False
        with contextlib.suppress(Exception):
            mark = await ctx.services.redis.get(f"{STOPPED_BY_RECOVERY_PREFIX}{pod_id}")
            stopped_by_validator = (mark.decode() if isinstance(mark, bytes) else mark) == STOPPED_BY_RECOVERY_STOPPED
        if not stopped_by_validator and name_free:
            # a stop whose mark could not be written parked the pod under <name>__stopped; the name alone is
            # forgeable on the provider's daemon, so only this validator's own record of that park attributes it
            with contextlib.suppress(Exception):
                stopped_by_validator = (
                    await ctx.services.pod_recovery.unmarked_stop_parked(ctx.ssh, container_name, pod_id) is True
                )
        if stopped_by_validator and diagnostics.get("container_missing") is True:
            # the container we stopped is gone (provider rm, reinstall): passing it would keep billing a pod that no
            # longer exists, since only the POD_NOT_RUNNING reset stops billing. Report it down only once neither
            # <name> nor its parked <name>__prev exists under the create lock; anything unconfirmed keeps the pass.
            stopped_by_validator = not await _clear_leftover_recovery_mark(
                ctx, container_name, pod_id, pod_status, container_gone=True, recorded_id=recorded_id
            )
        if stopped_by_validator:
            extra.setdefault("pods_stopped_by_validator", []).append(pod_id)
            return _DownedPodOutcome(failure=None, ssh_pub_keys=[], container_state=container_state)
        return _DownedPodOutcome(
            failure=self._pod_not_running_failure(ctx, container_name, pod_id, diagnostics, extra),
            ssh_pub_keys=[],
            container_state=container_state,
        )

    def _pod_not_running_failure(
        self,
        ctx: Context,
        container_name: str,
        pod_id: str,
        diagnostics: dict[str, object],
        extra: dict[str, Any],
        running_id: str = "",
    ) -> CheckResult:
        # running_id: another container runs under the pod's name; its own event, the same reset as a pod that is down
        seen = {"running_container_id": running_id} if running_id else {}
        event = render_message(
            Msg.POD_CONTAINER_REPLACED if running_id else Msg.POD_NOT_RUNNING,
            ctx=ctx,
            check_id=self.check_id,
            remediation=None if running_id else f"Start container {container_name} and ensure it stays healthy.",
            what={
                "pod_id": pod_id,
                "container_name": container_name,
                "executor_uuid": ctx.executor.uuid,
                "diagnostics": diagnostics,
                **seen,
            },
            extra=extra,
        )
        return CheckResult(
            passed=False,
            event=event,
            updates={
                "default_extra": extra,
                "clear_verified_job_info": True,
                "clear_verified_job_reason": ResetVerifiedJobReason.POD_NOT_RUNNING.value,
                # DAH-3386: the backend's penalty row shows why the container was not running — a renter's
                # entrypoint exiting with its own code and a host that lost the container look different here.
                "clear_verified_job_evidence": {
                    "reason_code": event.reason_code,
                    "check_id": self.check_id,
                    "pod_id": pod_id,
                    "container_name": container_name,
                    "container": _penalty_evidence_from_diagnostics(diagnostics),
                    **seen,
                },
            },
        )

    async def _replaced_outcome(
        self, ctx: Context, container_name: str, pod_id: str, recorded_id: str, running_id: str, extra: dict[str, Any]
    ) -> _DownedPodOutcome:
        # the backend is told the state of the pod's own container (absent once it is gone), not the other one's
        diagnostics = await _collect_pod_diagnostics(
            ctx.ssh, recorded_id, timeout=max(1.0, task_seconds_left(ctx) - POD_READ_RESERVE_SECONDS)
        )
        return _DownedPodOutcome(
            failure=self._pod_not_running_failure(ctx, container_name, pod_id, diagnostics, extra, running_id),
            ssh_pub_keys=[],
            container_state=_container_state_from_diagnostics(diagnostics),
        )

    def _reboot_failed_host_fault_result(
        self,
        ctx: Context,
        container_name: str,
        pod_id: str,
        host_fault: "HostGpuContainerFailure",
        extra: dict[str, Any],
    ) -> CheckResult:
        event = render_message(
            Msg.REBOOT_FAILED_HOST_FAULT,
            ctx=ctx,
            check_id=self.check_id,
            what={
                "pod_id": pod_id,
                "container_name": container_name,
                "executor_uuid": ctx.executor.uuid,
                "host_gpu_container": host_fault.model_dump(),
            },
            extra=extra,
        )
        # No clear_verified_job_reason: POD_NOT_RUNNING is skipped by the backend for a pod in a
        # platform operation (REBOOT_FAILED), and this verdict is about the host, not the pod.
        return CheckResult(
            passed=False,
            event=event,
            updates={
                "default_extra": extra,
                "clear_verified_job_info": True,
                "clear_verified_job_evidence": {
                    "reason_code": event.reason_code,
                    "check_id": self.check_id,
                    "pod_id": pod_id,
                    "container_name": container_name,
                    "host_gpu_container": host_fault.model_dump(),
                },
            },
        )


REBOOT_FAILED_POD_STATUS = "REBOOT_FAILED"
_HOST_GPU_CONTAINER_TIMEOUT_SECONDS = 60
_HOST_OUTPUT_TAIL_CHARS = 256
_IMAGE_ID_RX = re.compile(r"^sha256:[0-9a-f]{64}$")


class HostGpuContainerFailure(BaseModel):
    """The host's answer to the GPU container it could not start: its exit code and output tails."""

    exit_code: int
    stderr_tail: str
    stdout_tail: str



class RentedSinceStartCheck:
    """DAH-5933 review, fast path: the rented halt again after a check that re-reads the rentals. PortCountCheck and
    CapabilityCheck can find a customer pod that started during the run and put it in the snapshot; the halt then
    handles that rental before `POST /verify` or VerifyX puts load on the node. A node still idle passes, and so does
    the same snapshot an earlier halt judged all closed, until a fresher rental read lists a pod."""

    check_id = TenantEnforcementCheck.check_id
    replays_after_session_drop = TenantEnforcementCheck.replays_after_session_drop
    fatal = True

    def __init__(self, halt: TenantEnforcementCheck):
        self.halt = halt

    async def run(self, ctx: Context) -> CheckResult:
        rented_executor = rental_of_this_node(ctx)
        # the same snapshot an earlier halt judged all closed is not judged again; a fresher rental read is
        if rented_executor and rented_executor.pods and ctx.state.rented_data is not ctx.rentals_judged_closed:
            return await self.halt.run(ctx)
        event = render_message(
            Msg.STILL_NOT_RENTED, ctx=ctx, check_id=self.check_id, what={"executor_uuid": ctx.executor.uuid}
        )
        return CheckResult(passed=True, event=event)

async def _host_gpu_container_failure(
    ctx: Context, pod_status: str | None
) -> HostGpuContainerFailure | None:
    """What the host answered when it could not start a GPU container for a pod whose reboot failed.

    The container runs the executor's own image, already on the host, with `nvidia-smi -L`: nothing the
    renter wrote is in it, so a refusal is the Docker daemon's or the NVIDIA runtime's. None when the
    check is off, the pod is not REBOOT_FAILED, the rental is another miner's, the image is unknown,
    the host started the container, or the transport gave no exit status. Only on a node with this
    one pod: the verdict resets the whole node, and on a split box it would stop billing a healthy
    neighbour pod too. A negative exit code (asyncssh's -1 when a signal killed the `docker` client)
    says nothing about the host.
    """
    if not settings.REBOOT_FAILED_HOST_CHECK_ENABLED or pod_status != REBOOT_FAILED_POD_STATUS:
        return None
    rented_data = ctx.state.rented_data
    rented_executor = rented_data.executors.get(ctx.executor.uuid) if rented_data else None
    # The backend resets by executor UUID alone, which is the miner's word.
    if rented_executor is None or rented_executor.miner_hotkey != ctx.miner_hotkey:
        return None
    if len(rented_executor.pods) != 1:
        return None
    docker = (ctx.state.specs or {}).get("docker")
    executor_container_id = docker.get("container_id") if isinstance(docker, dict) else None
    if not isinstance(executor_container_id, str) or not executor_container_id:
        return None
    executor_inspect = await ctx.runner.run(
        f"/usr/bin/docker inspect --format '{{{{.Image}}}}' {shlex.quote(executor_container_id)}",
        timeout=_HOST_GPU_CONTAINER_TIMEOUT_SECONDS,
        retryable=False,
    )
    image_id = executor_inspect.stdout.strip()
    if (
        executor_inspect.error_type
        or executor_inspect.exit_code != 0
        or not _IMAGE_ID_RX.match(image_id)
    ):
        return None
    gpu_container_run = await ctx.runner.run(
        "/usr/bin/docker run --rm --network none --gpus all -e NVIDIA_DRIVER_CAPABILITIES=utility "
        f"--entrypoint nvidia-smi {image_id} -L",
        timeout=_HOST_GPU_CONTAINER_TIMEOUT_SECONDS,
        retryable=False,
    )
    if gpu_container_run.error_type or gpu_container_run.exit_code <= 0:
        return None
    return HostGpuContainerFailure(
        exit_code=gpu_container_run.exit_code,
        stderr_tail=gpu_container_run.stderr[-_HOST_OUTPUT_TAIL_CHARS:],
        stdout_tail=gpu_container_run.stdout[-_HOST_OUTPUT_TAIL_CHARS:],
    )


def _container_state_from_diagnostics(diagnostics: dict[str, object]) -> ContainerState:
    # DAH-3338: the wire state of a pod `docker ps` did not list as running, read from the
    # `docker inspect` the diagnostics already ran. A container inspect could not answer for
    # (daemon down, unparseable state) is unknown, not absent: only "No such container" is absent.
    if diagnostics.get("container_missing"):
        return ContainerState.ABSENT
    status = diagnostics.get("container_status")
    if status is None:
        return ContainerState.UNKNOWN
    if status == "running":
        return ContainerState.RUNNING
    return ContainerState.EXITED


def _with_pod_states(
    result: CheckResult,
    ctx: Context,
    rented_pods: list[RentedPod],
    state_by_pod_id: dict[str, ContainerState],
    restarting_pod_ids: set[str] = frozenset(),
    deleting_states: list[PodContainerState] = (),
    start_run_by_pod_id: dict[str, "StartCommandRun"] | None = None,
) -> CheckResult:
    # DAH-3338: every verdict of the check carries one state per rented pod into ctx.state, on top
    # of what StaleContainerCleanupCheck reaped earlier in the cycle. A pod without an observation
    # is unknown — the check returned before reaching it, or the SSH transport died.
    observed_at = datetime.now(UTC)
    no_run = StartCommandRun(None, None, None)
    runs = start_run_by_pod_id or {}
    pod_states = [
        *ctx.state.pod_states,
        *(
            PodContainerState(
                pod_id=pod.pod_id,
                container_state=state_by_pod_id.get(pod.pod_id, ContainerState.UNKNOWN),
                observed_at=observed_at,
                start_command_exit_code=runs.get(pod.pod_id, no_run).exit_code,
                container_id=runs.get(pod.pod_id, no_run).container_id,
                container_started_at=runs.get(pod.pod_id, no_run).started_at,
            )
            for pod in rented_pods
        ),
        *deleting_states,
    ]
    # a re-probe's state (DAH-3698) is carried, not the one the check started from
    state = replace(result.updates.get("state", ctx.state), pod_states=pod_states)
    if restarting_pod_ids:
        faults = dict(state.rented_pod_faults or {})
        for pod_id in restarting_pod_ids:
            faults[pod_id] = sorted({*faults.get(pod_id, []), RENTED_POD_RESTARTING})
        state = replace(state, rented_pod_faults=faults)
    return result.model_copy(
        update={"updates": {**result.updates, "state": state}}
    )


def _executor_transport_unreachable_result(
    *,
    ctx: Context,
    check_id: str,
    container_name: str,
    pod_id: str,
    transport_error: BaseException,
    extra: dict[str, Any],
) -> CheckResult:
    # SSH transport died mid-cycle. Pod state is unknown; do NOT set clear_verified_job_*: that
    # path triggers immediate executor flip in compute-app and would punish honest miners for a
    # network blip. Persistent unreachability is handled by the stale-executor sweep.
    event = render_message(
        Msg.EXECUTOR_TRANSPORT_UNREACHABLE,
        ctx=ctx,
        check_id=check_id,
        what={
            "pod_id": pod_id,
            "container_name": container_name,
            "executor_uuid": ctx.executor.uuid,
            "transport_error": repr(transport_error),
        },
        extra=extra,
    )
    return CheckResult(passed=False, event=event, updates={"default_extra": extra})


async def _report_host_reboot_recovery(
    ctx: Context,
    pod_id: str,
    container_finished_at: str | None,
) -> None:
    # DAH-2545: tell the backend the pod is back, so the renter can be told their pod went down
    # because the provider's host restarted. Never fatal: the rental has already been saved by the
    # time this runs, and a backend that is down or too old must not turn that into a failure.
    # An unknown exit time is nothing to report: it is the key the backend deduplicates on.
    if not container_finished_at:
        return
    try:
        await ctx.services.backend.report_pod_host_reboot_recovered(
            pod_id, container_finished_at
        )
    except Exception:
        logger.warning(
            _m(
                "POD_STALE_MOUNT_RECOVERY_REPORT_FAILED",
                extra=get_extra_info({**ctx.default_extra, "pod_id": pod_id}),
            ),
            exc_info=True,
        )


async def _recover_pod_after_stale_vloopback_mount(
    ctx: Context,
    container_name: str,
    pod_id: str,
    diagnostics: dict[str, object],
    local_volume_path: str | None,
    recorded_id: str | None = None,
) -> bool:
    # DAH-2306: heal a still-rented pod the host could not auto-restart after a reboot, before the
    # miner is penalised for it. Best effort in every direction — a recovery that cannot run, or
    # fails, simply leaves the POD_NOT_RUNNING verdict untouched. The one exception is a dead SSH
    # transport, which propagates: the repair runs over ctx.ssh, so DAH-2055 applies here too.
    if not ctx.executor_ssh_private_key:
        return False

    container_error = diagnostics.get("container_error")
    try:
        return await ctx.services.pod_recovery.recover_pod_after_stale_vloopback_mount(
            ssh_client=ctx.ssh,
            executor_info=ctx.executor,
            miner_hotkey=ctx.miner_hotkey,
            private_key=ctx.executor_ssh_private_key,
            container_name=container_name,
            pod_id=pod_id,
            container_error=container_error if isinstance(container_error, str) else None,
            local_volume_path=local_volume_path,
            default_extra=ctx.default_extra,
            recorded_id=recorded_id,
        )
    except (asyncssh.Error, OSError):
        raise
    except Exception as exc:
        logger.warning(
            _m(
                "POD_STALE_MOUNT_RECOVERY_FAILED",
                extra=get_extra_info({
                    **ctx.default_extra,
                    "container_name": container_name,
                    "pod_id": pod_id,
                    "error": str(exc),
                }),
            )
        )
        return False


# A recovery runs only for a pod no operation is under: a *_PENDING pod (or a STOPPED one) is the
# backend's to drive.
_RECOVERY_POD_STATUSES = (None, "RUNNING", REBOOT_FAILED_POD_STATUS)
# a recovery under the create lock finishes (cleanup included) well before the lock expires, so a
# create can never take the lock while a recovery is still mutating the pod's containers
_RECOVERY_DEADLINE_SEC = EXECUTOR_CREATE_LOCK_TIMEOUT - 120
_RECOVERY_MARK_CLEAR_TIMEOUT_SEC = 5
# the running-pod mount probe: two path lookups (2 s Redis read + 10 s backend each) and the docker probe (30 s)
_MOUNT_PROBE_SECONDS = 55
# three stops, a kill and their inspects of a pod left possibly running unmounted (F-31)
_HALF_STARTED_STOP_CHECK_SEC = 45
# a restore cut by the deadline still marks, records, parks and stops the pod: the 5 s mark, the 5 s DB record, three
# 30 s commands and the record's 5 s drop after a park or stop that did not take
_MOUNT_RESTORE_CLEANUP_RESERVE_SEC = 105
# a parked recovery cut by its deadline still stops the container and parks it back
_PARKED_RECOVERY_CLEANUP_RESERVE_SEC = 90


@contextlib.asynccontextmanager
async def _no_create_in_flight(ctx: Context, pod_id: str, pod_status: str | None):
    """Yields True while the executor's create lock is held for a pod no create can be running on.

    A create between its park and `docker run` looks like a lone `<name>__prev`, and one between its
    `docker run` and the gocryptfs mount looks like a running pod without its volume: a recovery
    under it would race the create's own steps."""
    if pod_status not in _RECOVERY_POD_STATUSES:
        yield False
        return
    redis = ctx.services.redis
    try:
        # the connector's creates, reboots and edits of the pod, however long they run (the pending
        # mark expires at 30 min, and a create that waited out the lock goes on without it), and the
        # create's pending-pod mark
        if await redis.backend_create_inflight(pod_id) or await redis.renting_in_progress(
            ctx.miner_hotkey, ctx.executor.uuid, pod_id
        ):
            acquired, lock = False, None
        else:
            lock = redis.executor_create_lock(ctx.executor.uuid)
            acquired = await lock.acquire(blocking=False)
    except Exception:
        acquired, lock = False, None  # whether a create is in flight is unknown: leave the pod as it is
    try:
        yield acquired
    finally:
        if acquired:
            with contextlib.suppress(Exception):  # a release past the TTL: the lock is not held anyway
                await lock.release()


async def _left_stopped_by_a_host_reboot(ctx: Context, diagnostics: dict[str, object]) -> bool:
    """True when the pod exited before the host's last boot and Docker recorded no start error since.

    Docker does not start an `unless-stopped` container at boot if it was stopped by hand before (node eee94abf,
    21 Dec 2026): the renter's pod stayed down until the backend's reboot 54 min after the node was back."""
    finished_at = diagnostics.get("container_finished_at")
    if diagnostics.get("container_status") != "exited" or diagnostics.get("container_error") or not finished_at:
        return False
    # epoch seconds: `uptime -s` in the host context is in the host's own time zone
    boot = await ctx.ssh.run("awk '/^btime /{print $2}' /proc/stat")
    try:
        return datetime.fromisoformat(str(finished_at)).timestamp() < int(boot.stdout)
    except (TypeError, ValueError):
        return False


async def _recover_parked_pod_container(
    ctx: Context,
    container_name: str,
    pod_id: str,
    pod_status: str | None,
    diagnostics: dict[str, object],
    local_volume_path: str | None,
    recorded_id: str | None = None,
    *,
    name_free: bool | None = None,
) -> bool:
    # A reboot or edit whose undo never ran leaves the pod's only container under <name>__prev and
    # no <name>; nothing but the pod's next create renamed it back (22 Oct, REBOOT_FAILED pod).
    # name_free: nothing under <name>; by default what name-read diagnostics say
    if not ctx.executor_ssh_private_key:
        return False
    start_stopped = False
    if not (diagnostics.get("container_missing") is True if name_free is None else name_free):
        # a stopped <name> is started only when a recovery of ours stopped it (an unremountable pod)
        # or renamed it back and lost the answer, or when the host rebooted since it stopped;
        # any other stopped pod stays as it is
        with contextlib.suppress(Exception):
            start_stopped = await ctx.services.redis.get(f"{STOPPED_BY_RECOVERY_PREFIX}{pod_id}") is not None
        start_stopped = start_stopped or await _left_stopped_by_a_host_reboot(ctx, diagnostics)
        if not start_stopped:
            return False
    # out of the cycle's time: a recovery outliving the task drops its verdict
    budget = task_seconds_left(ctx) - POD_READ_RESERVE_SECONDS - _PARKED_RECOVERY_CLEANUP_RESERVE_SEC
    if budget <= 0:
        return False  # left parked: the next cycle recovers it
    async with _no_create_in_flight(ctx, pod_id, pod_status) as clear:
        if not clear:
            return False
        try:
            async with asyncio.timeout(min(_RECOVERY_DEADLINE_SEC, budget)):
                return await ctx.services.pod_recovery.recover_parked_pod_container(
                    ssh_client=ctx.ssh,
                    executor_info=ctx.executor,
                    miner_hotkey=ctx.miner_hotkey,
                    private_key=ctx.executor_ssh_private_key,
                    container_name=container_name,
                    pod_id=pod_id,
                    local_volume_path=local_volume_path,
                    default_extra=ctx.default_extra,
                    start_stopped=start_stopped,
                    recorded_id=recorded_id,
                )
        except TimeoutError as exc:  # before OSError: a missed deadline is not a dead transport
            _log_recovery_failed("POD_PARKED_CONTAINER_RECOVERY_FAILED", ctx, container_name, pod_id, exc)
            return False
        except (asyncssh.Error, OSError):
            raise
        except Exception as exc:
            logger.warning(
                _m(
                    "POD_PARKED_CONTAINER_RECOVERY_FAILED",
                    extra=get_extra_info({
                        **ctx.default_extra,
                        "container_name": container_name,
                        "pod_id": pod_id,
                        "error": str(exc),
                    }),
                )
            )
            return False


async def _container_absent(ctx: Context, name: str) -> bool:
    """True only when Docker answers that no container has this name or id; an unclear answer is not absence."""
    result = await ctx.ssh.run(f"/usr/bin/docker inspect -f '{{{{.Id}}}}' {shlex.quote(name)}")
    return result.exit_status != 0 and "No such" in str(result.stderr)


async def _clear_leftover_recovery_mark(
    ctx: Context,
    container_name: str,
    pod_id: str,
    pod_status: str | None,
    *,
    container_gone: bool = False,
    recorded_id: str | None = None,
) -> bool:
    # the mark means something only while the pod is stopped: one a lost delete left on a running pod would restart a
    # later provider stop, and one left on a removed container would pass a billed pod forever (container_gone).
    # Bounded and best-effort; the next cycle retries. Returns True only for container_gone once neither <name> nor
    # a parked twin of it exists under the create lock, whether or not the mark's delete then lands. With recorded_id
    # the pod's own container is read by that id under whatever name it has, never another one holding <name>.
    key = f"{STOPPED_BY_RECOVERY_PREFIX}{pod_id}"
    absence_confirmed = False  # survives a mark delete that outlives the deadline

    async def inspect(name: str):
        return await ctx.ssh.run(f"/usr/bin/docker inspect -f '{{{{.State.Running}}}}' {shlex.quote(name)}")

    def absent(result) -> bool:
        return result.exit_status != 0 and "No such" in str(result.stderr)

    async def clear() -> bool:
        nonlocal absence_confirmed
        # a pending retry of a stop mark that never landed, or the park record, counts even with no mark in Redis
        if (
            not container_gone
            and await ctx.services.redis.get(key) is None
            and not await ctx.services.pod_recovery.recovery_stop_pending(pod_id)
        ):
            return False
        # under the create lock every mark write and its stop run under: never between a recovery's mark and its stop
        async with _no_create_in_flight(ctx, pod_id, pod_status) as clear_to_delete:
            if not clear_to_delete:
                return False
            # re-read under the lock: a recovery may have marked and stopped the pod since this cycle saw it running
            inspect_result = await inspect(recorded_id or container_name)
            if not container_gone:
                if (inspect_result.stdout or "").strip() == "true":
                    # running again by this read under the lock, never an earlier one a concurrent recovery's stop
                    # followed: its stale pending mark write or park record would attribute a later provider stop
                    # to the recovery (lio#1827 review)
                    await ctx.services.pod_recovery.forget_recovery_stop(pod_id)
                    await ctx.services.redis.delete(key)
                return False
            # a failed recovery can leave the stopped original parked (<name>__prev, <name>__stopped): still the renter's pod
            if not absent(inspect_result):
                return False
            # by id, a parked original was already found under its parked name
            for suffix in () if recorded_id else PARKED_SUFFIXES:
                if not absent(await inspect(f"{container_name}{suffix}")):
                    return False
            absence_confirmed = True
            await ctx.services.pod_recovery.forget_recovery_stop(pod_id)
            with contextlib.suppress(Exception):
                await ctx.services.redis.delete(key)
            return True

    try:
        return await asyncio.wait_for(clear(), timeout=_RECOVERY_MARK_CLEAR_TIMEOUT_SEC)
    except Exception:
        return absence_confirmed


def _log_recovery_failed(event: str, ctx: Context, container_name: str | None, pod_id: str | None, exc: Exception) -> None:
    logger.warning(
        _m(
            event,
            extra=get_extra_info({
                **ctx.default_extra,
                "container_name": container_name,
                "pod_id": pod_id,
                "error": f"{type(exc).__name__}: {exc}",
            }),
        )
    )


# DAH-5034 follow-up: the backend sets a pod's plaintext path once, at its create, so it is asked once per pod rather
# than for every running pod every cycle (that burst at cycle start timed the backend out, 10 Nov). "" = no path.
PLAINTEXT_VOLUME_PATH_PREFIX = "plaintext_volume_path:"
PLAINTEXT_VOLUME_PATH_TTL_SECONDS = 24 * 3600
_PLAINTEXT_VOLUME_PATH_REDIS_TIMEOUT_SEC = 2


async def _plaintext_volume_path(ctx: Context, pod_id: str) -> str | None:
    key = f"{PLAINTEXT_VOLUME_PATH_PREFIX}{pod_id}"
    try:
        cached = await asyncio.wait_for(ctx.services.redis.get(key), timeout=_PLAINTEXT_VOLUME_PATH_REDIS_TIMEOUT_SEC)
    except Exception:  # noqa: BLE001
        cached = None  # Redis down or slow: ask the backend
    if cached is not None:
        cached = cached.decode() if isinstance(cached, bytes) else str(cached)
        return cached or None
    try:
        rental_active = await ctx.services.backend.get_pod_rental_active(pod_id)
    except Exception:
        return None  # unknown: the restore stops the pod rather than remount at a guessed path
    if rental_active is None:
        return None  # not cached: an unanswered lookup is asked again next cycle
    path = rental_active.local_volume_path
    if rental_active.status != "RUNNING":
        return path  # a create, reboot or edit in flight: the path may not be stored yet, so ask again next cycle
    try:
        await asyncio.wait_for(
            ctx.services.redis.set(key, path or "", ex=PLAINTEXT_VOLUME_PATH_TTL_SECONDS),
            timeout=_PLAINTEXT_VOLUME_PATH_REDIS_TIMEOUT_SEC,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Plaintext volume path not cached for %s: %s", pod_id, exc)
    return path


async def _restore_missing_volume_mount(
    ctx: Context, container_name: str, pod_id: str, pod_status: str | None, container_id: str | None = None
) -> bool:
    """False once the pod was stopped (or may have been); True while it runs.

    ticket-0729: a container started by hand runs with its encrypted volume unmounted, so the
    renter sees an empty workspace and no cycle noticed (recovery only looked at stopped ones).
    Once the mount is known missing, a pod that cannot be remounted (no plaintext path, the
    backend unreachable included) is stopped and marked, and the next cycle's rename-back starts
    it with its mount; only a create in flight, which mounts it itself, leaves it running."""
    recovery = ctx.services.pod_recovery
    restore = functools.partial(
        recovery.restore_volume_mount_of_running_container,
        ssh_client=ctx.ssh,
        executor_info=ctx.executor,
        private_key=ctx.executor_ssh_private_key,
        container_name=container_name,
        container_id=container_id,
        pod_id=pod_id,
        default_extra=ctx.default_extra,
    )
    running = True
    # the whole step comes out of the cycle's time, keeping the result's reserve and a cut restore's stop
    budget = task_seconds_left(ctx) - POD_READ_RESERVE_SECONDS - _MOUNT_RESTORE_CLEANUP_RESERVE_SEC
    if budget < _MOUNT_PROBE_SECONDS:
        return True  # it cannot fit: left as it is, the next cycle probes it
    try:
        async with asyncio.timeout(min(_RECOVERY_DEADLINE_SEC, budget)):
            # the mount must be the rental's own, at its path: another gocryptfs mount in the pod does not count
            local_volume_path = await _plaintext_volume_path(ctx, pod_id)
            # by the id the pod was read as, when it has one: a container that takes the name meanwhile is not probed
            if not await recovery.encrypted_volume_mount_missing(ctx.ssh, container_id or container_name, local_volume_path):
                return True
            if not local_volume_path:  # one lost answer of the backend must not cost the pod a stop until the next cycle
                local_volume_path = await _plaintext_volume_path(ctx, pod_id)
            async with _no_create_in_flight(ctx, pod_id, pod_status) as clear:
                if not clear:
                    return True
                running = False  # from here every failure has stopped the pod
                running = await restore(local_volume_path=local_volume_path)
    except TimeoutError as exc:  # before OSError: a missed deadline is not a dead transport
        _log_recovery_failed("POD_VOLUME_MOUNT_RESTORE_FAILED", ctx, container_name, pod_id, exc)
    except (asyncssh.Error, OSError):
        raise
    except Exception as exc:
        logger.warning(
            _m(
                "POD_VOLUME_MOUNT_RESTORE_FAILED",
                extra=get_extra_info({
                    **ctx.default_extra,
                    "container_name": container_name,
                    "pod_id": pod_id,
                    "error": str(exc),
                }),
            )
        )
    return running


# No sshd before an encrypted volume is mounted: the renter's writes would land unencrypted on the host disk.
_REOPEN_SSH_SCRIPT = (
    f"[ -f {IN_CONTAINER_SSH_BOOTSTRAP_PATH} ] || exit 0; "
    "if grep -q ' /lium-cipher ' /proc/mounts; then "
    "grep -q '^/lium-cipher .* fuse.gocryptfs ' /proc/mounts || exit 0; fi; "
    # A live sshd can fail the outside probe; a rerun reloads its config and can drop the renter's login.
    "grep -qsE ':0016 0+:0+ 0A ' ${LIUM_PROC_TCP_FILES:-/proc/net/tcp*} && exit 0; "
    # Older pods' bootstrap takes any live PID for its watchdog; [w] keeps this shell from matching itself.
    'pidfile="${LIUM_RUN_DIR:-/run}/sshd-watchdog.pid"; '
    'grep -qs -e "--[w]atchdog-loop" "/proc/$(cat "$pidfile" 2>/dev/null)/cmdline" || rm -f "$pidfile"; '
    # An older bootstrap sends SIGHUP to any live PID in sshd's file, which would end a renter's process.
    'pidfile="${LIUM_RUN_DIR:-/run}/sshd.pid"; '
    'grep -qsx sshd "/proc/$(cat "$pidfile" 2>/dev/null)/comm" || rm -f "$pidfile"; '
    # An older bootstrap cannot replace a lost config. Not while openssh-server installs: it would keep ours.
    'config="${LIUM_SSHD_CONFIG:-/etc/ssh/sshd_config}"; '
    'if [ ! -e "$config" ] && [ -x "${LIUM_SSHD_BIN:-/usr/sbin/sshd}" ] && '
    """! grep -qsxE 'apt|apt-get|dpkg' "${LIUM_PROC_DIR:-/proc}"/[0-9]*/comm; then """
    """printf '%s\\n' 'Subsystem sftp internal-sftp' 'AuthenticationMethods publickey' > "$config"; """
    # UsePAM is off unless set, and without it pam_env gives SSH sessions none of the renter's /etc/environment.
    """[ ! -f "${LIUM_PAM_SSHD:-/etc/pam.d/sshd}" ] || echo 'UsePAM yes' >> "$config"; fi; """
    f"exec sh {IN_CONTAINER_SSH_BOOTSTRAP_PATH}"
)


# asyncio itself keeps only a weak reference to a task
_SSH_REOPENS: set[asyncio.Task] = set()


def reopen_closed_ssh_after_result(ctx: Context, connection: contextlib.AsyncExitStack) -> None:
    """Recover the queued pods once the node's result is out, on the check's own session, closed afterwards."""

    async def reopen() -> None:
        async with connection:
            for pod, container_id in ctx.ssh_reopens:
                await _reopen_closed_ssh(ctx, pod, container_id)

    task = asyncio.create_task(reopen())
    _SSH_REOPENS.add(task)
    task.add_done_callback(_SSH_REOPENS.discard)


async def _reopen_closed_ssh(ctx: Context, pod: RentedPod, container: str) -> None:
    """Run the pod's own SSH bootstrap again when its container runs but its SSH port does not answer. Best effort, detached:
    the script adopts a running sshd and locks against a second run."""
    if not pod.ssh_port or pod.status != "RUNNING" or task_seconds_left(ctx) <= POD_READ_RESERVE_SECONDS:
        return
    with contextlib.suppress(asyncssh.Error, OSError):  # no time left or a dead session: judged later
        async with asyncio.timeout(max(0, task_seconds_left(ctx) - POD_READ_RESERVE_SECONDS)):
            rental = rental_of_this_node(ctx)
            # the address the cycle report dials, so both share one connection
            host = rental.executor_ip_address if rental else ctx.executor.address
            probe, _ = await pod_ssh_probe.probe_pod(
                pod.pod_id, host, pod.ssh_port, settings.RENTED_POD_SSH_PROBE_TIMEOUT_SECONDS
            )
            # docker-proxy, where it answers the port, accepts with nothing listening in the pod: that is no_banner
            if probe.errno != errno.ECONNREFUSED and probe.result != PodSshResult.NO_BANNER:
                return
            result = await ctx.ssh.run(
                f"/usr/bin/docker exec -d -u 0 {shlex.quote(container)} sh -c {shlex.quote(_REOPEN_SSH_SCRIPT)}",
                timeout=10,
            )
        extra = {**ctx.default_extra, "pod_id": pod.pod_id, "exit_status": result.exit_status}
        logger.warning(_m("POD_SSH_CLOSED_BOOTSTRAP_RERUN", extra=get_extra_info(extra)))


async def _reprobe_split_shortfall(
    ctx: Context, split_short: tuple[int, tuple[int, int]], stale_pods: list[RentedPod]
) -> tuple[tuple[int, tuple[int, int]] | None, dict[str, Any]]:
    """Re-probe a split node whose every listed pod is stale, ports those pods held included.

    Returns the shortfall (None once the node has its ports, or a rental started since the snapshot) and the
    updates publishing the re-probed ports and counts, the set the backend allocates from; for a new rental,
    those updates plus {"rented_data": the fresh read without the stale pods}. On a probe error or a hung batch
    start the shortfall stands and nothing is published, since an unprobed port is never credited; after a hung
    start a new rental is still handed back, with the cycle's completed reading as its ports."""
    rented_data = ctx.state.rented_data
    filler_ports = rented_data.get_filler_ports(ctx.executor.uuid) if rented_data else []
    try:
        result = await ctx.services.connectivity.verify_ports(
            ctx.ssh,
            ctx.miner_hotkey,
            ctx.executor,
            ctx.state.sysbox_runtime,
            rented_ports=[],
            filler_ports=filler_ports,
            log_ctx={
                "pipeline_id": ctx.pipeline_id,
                "job_batch_id": ctx.config.job_batch_id,
                "miner_hotkey": ctx.miner_hotkey,
                "executor_uuid": ctx.executor.uuid,
                "executor_ip": ctx.executor.address,
            },
            min_ports=split_short[1][1],
        )
    except Exception:
        logger.warning(_m("SPLIT_PORT_REPROBE_FAILED", extra=get_extra_info(ctx.default_extra)), exc_info=True)
        return split_short, {}
    if result.batch_start_hung and not result.host_runtime_fault:
        # DAH-7833: no test container started, so no port was measured; the cycle's completed reading stands, as
        # in PortConnectivityCheck (the host-down fault is a measurement there too)
        logger.warning(_m("SPLIT_PORT_REPROBE_UNMEASURED", extra=get_extra_info(ctx.default_extra)))
        _, rented_now = await _fresh_rental_read(ctx, stale_pods)
        if rented_now is not None:
            # a rental that started since the snapshot is judged as rented on that completed reading
            return None, {"state": ctx.state, "port_count": ctx.port_count, "rented_data": rented_now}
        return split_short, {}
    # this re-probe supersedes the completed check on record: the next pressured cycle checks before it defers
    port_connectivity._COMPLETED_CHECK_SAVED_AT.pop((ctx.miner_hotkey, ctx.executor.uuid), None)
    # DAH-4537: the outside confirmation PortConnectivityCheck applies; a confirmed block credits no port, filler too
    # one outside miss per cycle: a blocked re-probe after this cycle's blocked reading keeps that reading's verdict
    if result.external_probe == "blocked" and ctx.state.external_probe_blocked:
        unreachable = ctx.state.externally_unreachable
    else:
        unreachable = await PortConnectivityCheck._outside_failure_confirmed(ctx, result)
    probed = [] if unreachable else [pair.external for pair in result.successful_ports]

    def published(fillers: list[int]) -> tuple[tuple[int, tuple[int, int]] | None, dict[str, Any]]:
        # the probe skips our idle filler's ports; they count as in PortCountCheck, which a rental frees
        fillers = [] if unreachable else fillers
        verified_ports = probed + sorted(set(fillers) - set(probed))
        state = replace(
            ctx.state,
            specs={**ctx.state.specs, "verified_ports": verified_ports, "available_port_count": len(verified_ports)},
            verified_port_count=len(probed),
            probed_port_count=len(result.selected_ports),
            verified_port_pairs=[] if unreachable else [(p.internal, p.external) for p in result.successful_ports],
            externally_unreachable=ctx.state.externally_unreachable or unreachable,
        )
        return split_port_shortfall(ctx.state, len(verified_ports)), {"state": state, "port_count": len(verified_ports)}

    split_short, updates = published(filler_ports)
    if split_short is None:
        return None, updates
    # a rent or filler that started after the cycle's rental snapshot holds ports the re-probe found busy
    fresh, rented_now = await _fresh_rental_read(ctx, stale_pods)
    if fresh is None:
        return split_short, updates
    if rented_now is not None:
        # rented again: handed back to be judged as rented; the stale pods are dropped so they are not re-judged
        _, updates = published(fresh.get_filler_ports(ctx.executor.uuid))
        return None, {**updates, "rented_data": rented_now}
    return published(fresh.get_filler_ports(ctx.executor.uuid))


async def _fresh_rental_read(
    ctx: Context, stale_pods: list[RentedPod]
) -> tuple[RentedExecutorsResponse | None, RentedExecutorsResponse | None]:
    """The backend's rented list read now (None if it did not answer) and, when a rental started on this node since
    the cycle's snapshot, that read with the stale pods dropped so they are not re-judged (else None)."""
    try:
        fresh = await ctx.services.backend.get_rented_executors_now()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Rented-executors re-read failed; the split port verdict stands: %s", exc)
        return None, None
    if fresh is None:
        return None, None
    rental = rental_of_this_node(ctx, rented_data=fresh)
    stale_ids = {pod.pod_id for pod in stale_pods}
    new_pods = [pod for pod in rental.pods if pod.pod_id not in stale_ids] if rental else []
    if not new_pods:
        return fresh, None
    executors = {**fresh.executors, ctx.executor.uuid: rental.model_copy(update={"pods": new_pods})}
    return fresh, fresh.model_copy(update={"executors": executors})


async def _read_listed_pod_rental(ctx: Context, pod_id: str) -> PodRentalActiveResponse | None:
    rental = await ctx.services.backend.get_pod_rental_active(pod_id)
    # a balance stop or an unfinished delete is no close: only a close time is remembered
    if rental and not rental.active and rental.rental_closed_at and rental.executor_id is not None:
        # filled in place: every copy of this cycle's context shares the dict
        ctx.closed_rentals[pod_id] = rental
    return rental


async def _every_listed_pod_stale(
    ctx: Context, rented_pods: list[RentedPod], stale_pod_index: int, closed_pod_ids: set[str]
) -> bool:
    """True only when every listed pod is not running and its rental is closed.

    `rented_pods[stale_pod_index]` is already known stale. An earlier pod is stale only if the loop skipped
    it as closed; any other earlier pod was running, held or judged. Anything unknown (no rental record, a
    dead or hung SSH transport) counts as live, so the node is never sent on as idle on a guess.
    """
    if any(pod.pod_id not in closed_pod_ids for pod in rented_pods[:stale_pod_index]):
        return False
    for other in rented_pods[stale_pod_index + 1 :]:
        try:
            # the main loop's read budget; a hung read counts as live and the loop's own read then reports it
            async with asyncio.timeout(max(1.0, task_seconds_left(ctx) - POD_READ_RESERVE_SECONDS)) as bound:
                other_state = await _check_pod_running_and_read_authorized_keys(
                    ctx.ssh, other.docker_container_name, ctx.default_extra, other.container_id,
                    deadline=bound.when(),
                )
        except (asyncssh.Error, OSError):
            return False
        if other_state.running:
            return False
        rental_active = await _read_listed_pod_rental(ctx, other.pod_id)
        if not rental_active or not _rental_ended(rental_active):
            return False
    return True


def _rental_ended(rental_active) -> bool:
    # DAH-6340: a balance stop removes the container but keeps the rental open (active) with the pod STOPPED
    return not rental_active.active or rental_active.status == "STOPPED"


_DOCKER_DAEMON_ERROR = "Error response from daemon"
# the container runtime could not run the command in the container: Docker's own exit codes for it (`cat` has none of
# them), or its words with another code. The rest of the text differs per runtime
_EXEC_NOT_ENTERED_EXITS = (126, 127, 128)
_EXEC_NOT_ENTERED = "OCI runtime exec failed"


class PodRunningAndAuthorizedKeys(NamedTuple):
    running: bool
    # None: dockerd refused the exec (a restarting or paused container), so the keys are unknown.
    authorized_keys: list[str] | None
    # Docker's own state says restarting (dockerd refused the keys read): `docker ps` still lists it as running
    restarting: bool = False
    # the running container's full id; "" when none runs
    container_id: str = ""
    # DAH-9149: Docker lists it as running, but its main process has exited: nothing in it works
    main_process_exited: bool = False


class StartCommandRun(NamedTuple):
    """DAH-7429: one run of a pod's container (its id and Docker's StartedAt) and the code its start command ended
    with, None while it runs. The backend applies the code only to the pod's current container and run, so a late
    report from a replaced container or an earlier run cannot bring an old code back."""

    container_id: str | None
    started_at: datetime | None
    exit_code: int | None


def _start_command_exit_code(stdout: object) -> int | None:
    # read from inside the renter's container: anything but a small integer is no answer
    text = stdout.strip() if isinstance(stdout, str) else ""
    return int(text) if text.isascii() and text.isdigit() and len(text) <= 3 else None


_DOCKER_STARTED_AT = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,9}))?Z")


def _docker_started_at(text: str) -> datetime | None:
    """Docker's `.State.StartedAt` (UTC, up to nanoseconds); None for anything else or a never-started container."""
    match = _DOCKER_STARTED_AT.fullmatch(text.strip())
    if match is None or match.group(1).startswith("0001-"):
        return None
    micros = (match.group(2) or "").ljust(6, "0")[:6]
    return datetime.fromisoformat(f"{match.group(1)}.{micros}").replace(tzinfo=UTC)


def _is_the_created_container(recorded_id: str | None, running_id: str) -> bool:
    """False when the backend recorded the id of the container this validator created for the pod and the
    container under the pod's name is another one (full ids). No recorded id: the name is all there is."""
    return not recorded_id or running_id == recorded_id


async def _current_pod_row(ctx: Context, pod_id: str) -> RentedPod | None:
    """The backend's current row of a running pod, through the bounded fresh read; None when it did not answer in
    time, an operation is under the pod, or its rental ended."""
    try:
        async with asyncio.timeout(max(1.0, task_seconds_left(ctx) - POD_READ_RESERVE_SECONDS)):
            fresh = await ctx.services.backend.get_rented_executors_now()
    except Exception:  # noqa: BLE001 - unanswered: the verdict waits for the next cycle
        return None
    rental = rental_of_this_node(ctx, rented_data=fresh) if fresh else None
    current = next((pod for pod in rental.pods if pod.pod_id == pod_id), None) if rental else None
    return current if current is not None and current.status in (None, "RUNNING") else None


async def _reread_pod_identity(
    ctx: Context, container_name: str, pod_id: str, first_id: str
) -> tuple[str, "PodRunningAndAuthorizedKeys | None", str]:
    """After a read found first_id, not the recorded container, under the pod's name: read the backend's current row
    and Docker again, so a reboot or edit finished meanwhile is not taken for a replacement. Returns
    ("ok", read, current id), ("replaced", None, current id) when both reads found first_id while the current row
    records another container, or ("deferred", None, "") when unconfirmed (judged next cycle)."""
    # the backend read carries its own bound and runs outside any SSH bound, so a slow answer is "unanswered"
    current = await _current_pod_row(ctx, pod_id)
    # callers come here only after a row recorded an id; a fresh row without one confirms nothing, and reading it
    # as "no id ever recorded" would take the occupant for the pod
    if current is None or not current.container_id:
        return "deferred", None, ""
    # the second Docker read gets the budget left after the backend read; a hang ends as an OSError (unreachable)
    async with asyncio.timeout(max(1.0, task_seconds_left(ctx) - POD_READ_RESERVE_SECONDS)) as bound:
        pod_read = await _check_pod_running_and_read_authorized_keys(
            ctx.ssh, container_name, ctx.default_extra, current.container_id, deadline=bound.when()
        )
    if pod_read.running and _is_the_created_container(current.container_id, pod_read.container_id):
        return "ok", pod_read, current.container_id
    if pod_read.container_id == first_id:
        return "replaced", None, current.container_id
    return "deferred", None, ""


# The per-pod verdict for a rented container caught in a restart loop. Reported only: the check's verdict on the
# node, penalties, scoring and billing do not read it.
RENTED_POD_RESTARTING = "RENTED_POD_RESTARTING"


async def _check_pod_running_and_read_authorized_keys(
    ssh_client,
    container_name: str,
    log_extra: dict | None = None,
    recorded_id: str | None = None,
    deadline: float | None = None,
) -> PodRunningAndAuthorizedKeys:
    # deadline: the loop time at which the caller's own bound cancels this read. The keys read's host bound ends
    # before it, so a read the pod's load holds up returns as keys unknown instead of being cancelled into a
    # transport failure (DAH-7906 review).
    # asyncssh.Error / OSError mean the SSH session itself is dead -> caller must
    # treat this as "pod state unknown", not "pod down". Other exceptions are
    # genuine docker / business failures and keep the legacy fall-through.
    try:
        ps_result = await ssh_client.run(f"{DockerCommand.ps_running(container_name)} --no-trunc")
        running_ids = ps_result.stdout.split()
        pod_running = bool(running_ids)
    except (asyncssh.Error, OSError):
        raise
    except Exception:
        running_ids, pod_running = [], False

    if recorded_id and running_ids[:1] != [recorded_id]:
        # another container under the pod's name, or none running: nothing below reads or writes in a container
        return PodRunningAndAuthorizedKeys(
            running=pod_running,
            authorized_keys=None if pod_running else [],
            container_id=running_ids[0] if pod_running else "",
        )
    # by the id just read, so a rename between these commands cannot point them at another container
    target = running_ids[0] if pod_running else container_name

    restarting = False
    keys_bound = _pod_exec_host_bound(deadline)
    refused = not_entered = False
    try:
        if keys_bound < _POD_KEYS_READ_MIN_SECONDS:
            # too little of the caller's time left for the read to end on its own: keys unknown, not a cancelled read
            ssh_keys = None
        else:
            # Literal path, not ~: injection writes this exact file (DAH-2534).
            # `docker ps` above already answered on this session; the bound is on the host, so the channel closes.
            keys_result = await ssh_client.run(
                f"timeout -k 5 {keys_bound} "
                + DockerCommand.exec_command(target, "cat /root/.ssh/authorized_keys")
            )
            refused = keys_result.exit_status != 0 and _DOCKER_DAEMON_ERROR in str(keys_result.stderr)
            not_entered = keys_result.exit_status in _EXEC_NOT_ENTERED_EXITS or (
                keys_result.exit_status != 0 and _EXEC_NOT_ENTERED in f"{keys_result.stdout}{keys_result.stderr}"
            )
            # `cat` finding no file exits 1 too: that is the missing-keys case, so only dockerd's own refusal, or
            # the host bound ending a read the pod's load held up (124, or 137 once it had to kill), reads as unknown.
            if refused or not_entered or keys_result.exit_status in _HOST_TIMEOUT_EXITS:
                ssh_keys = None
            else:
                ssh_keys = keys_result.stdout.strip().split("\n") if keys_result.stdout else []
    except (asyncssh.Error, OSError):
        raise
    except Exception:
        ssh_keys = []

    if pod_running and refused:
        # Docker's own state, not the refusal text: a running container whose read failed is not restarting
        try:
            state = await ssh_client.run(
                f"/usr/bin/docker inspect -f '{{{{.State.Restarting}}}}' {shlex.quote(target)}"
            )
            restarting = state.exit_status == 0 and state.stdout.strip() == "true"
        except (asyncssh.Error, OSError):
            raise
        except Exception:
            restarting = False

    main_process_exited = False
    if pod_running and not_entered:
        # the host decides: the text alone can come from the pod's own `cat`
        read = await ssh_client.run(
            f"p=$(/usr/bin/docker inspect -f '{{{{.State.Pid}}}}' {shlex.quote(target)}) && {MAIN_PROCESS_EXITED}"
        )
        main_process_exited = read.exit_status == 0

    if ssh_keys and any(body in line for line in ssh_keys for body in FOREIGN_POD_KEY_BODIES):
        ssh_keys = await _strip_foreign_pod_keys(ssh_client, target, ssh_keys, log_extra, deadline)

    return PodRunningAndAuthorizedKeys(
        running=pod_running,
        authorized_keys=ssh_keys,
        restarting=restarting,
        container_id=running_ids[0] if running_ids else "",
        main_process_exited=main_process_exited,
    )


# DAH-7429: the exit-code read is report-only, so it gets its own short bound and never spends the pod reads' budget.
# Each host command ends itself first: giving up on the SSH side alone leaves the command running on the host.
START_COMMAND_EXIT_CODE_READ_SECONDS = 3.0
_START_COMMAND_READ_HOST_BOUND = "timeout -k 1 1 "


async def _read_start_command_run(ctx: Context, container_id: str) -> StartCommandRun | None:
    """The container's run (StartedAt, read on the host) and the code the start-command wrapper
    (rental_docker_sdk.START_COMMAND_WRAPPER_SCRIPT) wrote in it, the code None while the command runs. None on any
    failure or timeout, or when the run cannot be read: a report without its run is never applied. Decides no
    verdict."""
    seconds = min(START_COMMAND_EXIT_CODE_READ_SECONDS, task_seconds_left(ctx) - POD_READ_RESERVE_SECONDS)
    if not container_id or seconds <= 0:
        return None
    # a platform restart keeps /tmp: without the wrapper (it alone sets this variable) the file is an earlier run's
    read_code = DockerCommand.exec_command(
        container_id, f'[ -n "${next(iter(START_COMMAND_WRAPPER_ENVIRONMENT))}" ] && cat {START_COMMAND_EXIT_CODE_FILE}'
    )
    command = (
        f"{_START_COMMAND_READ_HOST_BOUND}/usr/bin/docker inspect -f '{{{{.State.StartedAt}}}}' {shlex.quote(container_id)}"
        # no file yet is an answer (the command still runs); a read cut off by the bound is none
        f" && {{ {_START_COMMAND_READ_HOST_BOUND}{read_code}; case $? in 124|137) false;; esac; }}"
    )
    try:
        result = await asyncio.wait_for(ctx.ssh.run(command), seconds)
        # parsed inside the guard: the code file is renter-written, so no content of it may raise into the node check
        started_line, _, code_text = (result.stdout or "").partition("\n") if result.exit_status == 0 else ("", "", "")
        started_at = _docker_started_at(started_line)
        if started_at is None:
            return None
        return StartCommandRun(container_id, started_at, _start_command_exit_code(code_text))
    except Exception:  # noqa: BLE001 - a dead transport is judged by the next pod's own read
        return None


# I-78: keys no renter, platform service or team member owns; removed from a rented pod on every read.
FOREIGN_POD_KEY_BODIES = ("AAAAC3NzaC1lZDI1NTE5AAAAIAx9Oh+/tmzVxj8PhhjL3VO4J2SGdPxj6lb7g1RlU2uv",)


async def _strip_foreign_pod_keys(
    ssh_client,
    container_name: str,
    ssh_keys: list[str],
    log_extra: dict | None = None,
    deadline: float | None = None,
) -> list[str]:
    # the strip runs in the pod under the renter's load like the read, so it gets the same host bound: a strip the
    # load holds up ends as a failed strip (retried next read), never as the caller's cancel read as a dead transport
    strip_bound = _pod_exec_host_bound(deadline)
    if strip_bound < _POD_KEYS_READ_MIN_SECONDS:
        logger.warning(_m("I-78 foreign pod key strip deferred: no time left", extra={**(log_extra or {}), "container_name": container_name}))
        return ssh_keys
    patterns = " ".join(f"-e {shlex.quote(body)}" for body in FOREIGN_POD_KEY_BODIES)
    # cat into the same file keeps its owner and mode; copy only on grep exit 0 or 1 (1 = every line went), never on
    # an error such as a full disk, which would leave an empty temp file and wipe the renter's keys.
    # The host's `timeout` ends only the docker exec client, not the script in the pod (DAH-7906 QA): a held grep
    # would still write later, over keys the renter added since. So the write starts only before the host's own
    # bound ends (its clock, a second early); past it the strip fails and is retried on the next read.
    script = (
        # DAH-6441: under the add/remove lock, or a key removed between this grep and the cat comes back
        _authorized_keys_lock("/root/.ssh", 1)
        + "f=/root/.ssh/authorized_keys; t=$(mktemp) || exit 1; "
        f'grep -vF {patterns} "$f" > "$t" || [ $? -eq 1 ] && [ "$(date +%s)" -lt "$LIUM_KEYS_WRITE_BY" ] '
        '&& cat "$t" > "$f"; s=$?; rm -f "$t"; exit $s'
    )
    write_by = {"LIUM_KEYS_WRITE_BY": f"$(($(date +%s)+{strip_bound}-1))"}
    try:
        result = await ssh_client.run(
            f"timeout -k 5 {strip_bound} " + DockerCommand.exec_command(container_name, script, host_env=write_by)
        )
    except (asyncssh.Error, OSError):
        raise
    except Exception as exc:
        logger.warning(_m("I-78 foreign pod key strip failed", extra={**(log_extra or {}), "container_name": container_name, "error": str(exc)}))
        return ssh_keys
    if result.exit_status != 0:
        logger.warning(
            _m(
                "I-78 foreign pod key strip failed",
                extra={**(log_extra or {}), "container_name": container_name, "exit_status": result.exit_status, "stderr": str(result.stderr)},
            )
        )
        return ssh_keys
    kept = [line for line in ssh_keys if not any(body in line for body in FOREIGN_POD_KEY_BODIES)]
    logger.warning(
        _m(
            "I-78 foreign pod key stripped",
            extra={**(log_extra or {}), "container_name": container_name, "removed_lines": len(ssh_keys) - len(kept)},
        )
    )
    return kept


# The diagnostics fields that decide whether a not-running container is the provider's fault (host lost the
# container or it never came back after a reboot) or the workload's own exit (the renter's entrypoint returned,
# the process was OOM-killed inside the tenant's ceiling). Logs and host context stay in Loki.
_PENALTY_EVIDENCE_FIELDS = (
    "container_status",
    "container_exit_code",
    "container_oom_killed",
    "container_error",
    "container_started_at",
    "container_finished_at",
    "container_missing",
    "diagnostics_capture_error",
)


# Every value came from the provider's host (`docker inspect` stdout/stderr); the backend writes the dict into a
# JSONB row and a log line, so each one is typed and bounded here (PR_PROCESS §5 bounded input).
_PENALTY_EVIDENCE_STR_MAX = 256
SYSBOX_STALE_REGISTRATION_MARKER = "redundant container registration"


def _penalty_evidence_from_diagnostics(diagnostics: dict[str, object]) -> dict[str, object]:
    """The subset of a pod's death diagnostics that travels with the reset to the backend (DAH-3386).

    Strings are cut to _PENALTY_EVIDENCE_STR_MAX, `container_exit_code` is kept only as an int, the two flags only
    as bools; anything else the host answered is dropped rather than forwarded.
    """
    evidence: dict[str, object] = {}
    for key in _PENALTY_EVIDENCE_FIELDS:
        if key not in diagnostics:
            continue
        value = diagnostics[key]
        if key == "container_exit_code":
            if isinstance(value, int) and not isinstance(value, bool):
                evidence[key] = value
        elif key in ("container_oom_killed", "container_missing"):
            if isinstance(value, bool):
                evidence[key] = value
        elif isinstance(value, str):
            evidence[key] = value[:_PENALTY_EVIDENCE_STR_MAX]
        elif value is None:
            evidence[key] = None
    # DAH-7436: sysbox-mgr refuses every start of this container id for good, so the backend recreates the pod at
    # once; read from the whole error, as the marker sits past the cut above
    error = diagnostics.get("container_error")
    if isinstance(error, str) and SYSBOX_STALE_REGISTRATION_MARKER in error:
        evidence["container_sysbox_registration_refused"] = True
    return evidence


async def _collect_pod_diagnostics(
    ssh_client: asyncssh.SSHClientConnection, container_name: str, timeout: float | None = None
) -> dict[str, object]:
    """Diagnostics for a pod the ps-running check reported as down (run-time death).

    Shares one collector and one flat Loki field shape with the create-time
    failure path in docker_service (DAH-2395 / DAH-2193), so container deaths at
    create time and run time are queryable together.
    """
    # a caller that must still publish its result passes a timeout; the fields read before it are kept
    diagnostics = ContainerDeathDiagnostics()
    try:
        await asyncio.wait_for(
            collect_container_death_diagnostics(ssh_client, container_name, diagnostics), timeout=timeout
        )
    except TimeoutError:
        diagnostics.capture_error = "diagnostics timed out"
    return diagnostics.to_log_fields()
