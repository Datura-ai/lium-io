import asyncio
import json
import logging
import re
import shlex
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import NamedTuple
from uuid import UUID

from protocol.vc_protocol.compute_requests import (
    BROKEN_POD_STATUS,
    LIVE_FILLER_RUN_STATUSES,
    FillerRunActiveResponse,
    PodRentalActiveResponse,
)
from services.const import (
    BROKEN_POD_CONTAINER_GRACE_MINUTES,
    unparked_name,
    FILLER_CONTAINER_PREFIX,
    GPU_HELD_VRAM_MB_LIMIT,
    GPU_MEMORY_UTILIZATION_LIMIT,
    GPU_UTILIZATION_LIMIT,
    GPU_WEDGE_MEMORY_MAX,
    KEPT_UNMOUNTED_PREFIX,
    POD_CONTAINER_PREFIX,
    RECOVERY_STOPPED_SUFFIX,
    RENTAL_CLOSE_CLOCK_SKEW_MINUTES,
    RENTAL_TEARDOWN_GRACE_MINUTES,
)
from services.container_cleanup import FILLER_WORKLOADS, MULTIPROCESSING_CHILD, FillerWorkload, image_repository
from services.gpu_reset import renter_gpu_resets
from services.redis_service import (
    EDIT_PARKED_CONTAINER_PREFIX,
    FILLER_IMAGE_DIGESTS_PREFIX,
    FILLER_IMAGE_DIGESTS_TTL_SECONDS,
    FILLER_IMAGE_REPOSITORY_PREFIX,
    STOPPED_BY_RECOVERY_PREFIX,
    STOPPED_BY_RECOVERY_STOPPED,
    verifyx_stale_runs_key,
)
from services.gpu_wedge import (
    COMPUTE_APPS_QUERY_COMMAND,
    GPU_QUERY_COMMAND,
    NVIDIA_SMI_QUERY_TIMEOUT_SECONDS,
    GpuCureOutcome,
    cure_wedged_gpus,
    matches_wedge_utilization,
    query_wedged_gpu_uuids,
)

from ..messages import GpuUsageMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .rental_owner import rental_of_this_node

logger = logging.getLogger(__name__)

# A filler's GPU process names (FILLER_WORKLOADS, by the image repository the validator started the
# filler from) match the start of the executable's basename, or of the script or module an interpreter
# runs, or the part before "::" of a renamed process title (vLLM's engine child shows as "VLLM::EngineCore").
_INTERPRETER = re.compile(r"python[0-9.]*")
# interpreter options that take the next argument as their value (`-W ignore`, `-X faulthandler`)
_INTERPRETER_OPTIONS_WITH_VALUE = {"-W", "-X", "--check-hash-based-pycs"}
_MULTIPROCESSING_CHILD_MODULES = ("multiprocessing.spawn", "multiprocessing.forkserver")


@dataclass(frozen=True)
class ForeignGpuProcess:
    pid: int | None
    container_name: str | None
    cgroup: str | None


@dataclass(frozen=True)
class HeldVram:
    gpu_uuid: str | None
    memory_used_mb: float


@dataclass(frozen=True)
class WedgedGpu:
    gpu_uuid: str
    gpu_utilization: float | None
    memory_utilization: float | None


class PodRentalState(str, Enum):
    ENDED_DURING_RUN = "ended_during_run"
    ENDED_RECENTLY = "ended_recently"
    LIVE = "live"
    LIVE_ON_ANOTHER_NODE = "live_on_another_node"
    ORPHAN = "orphan"


_ORPHAN_STATES = frozenset({PodRentalState.ORPHAN, PodRentalState.LIVE_ON_ANOTHER_NODE})
# The backend marks a pod DELETING before its container is removed and closes the rental after, so in between
# rental-active answers active=False with no close time.
DELETING_POD_STATUS = "DELETING"


@dataclass(frozen=True)
class PodContainerRental:
    container_name: str
    pod_id: str | None
    state: PodRentalState
    # Completes "no live rental on this node uses it: ..." in the remediation.
    provider_facing_rental_status: str
    rental_closed_at: datetime | None = None
    # the node the backend's closed-rental record names; None when the record names none
    rental_executor_id: str | None = None


class BackendVerdict(Enum):
    """The backend's answer on whether a Lium-named container is a live run of ours."""

    OURS = "ours"
    NOT_OURS = "not ours"
    # a filler run the backend places on a different node: not ours here, and a copy of that node's job
    ANOTHER_NODES_RUN = "another node's run"
    NO_ANSWER = "no answer"

    @classmethod
    def of(cls, is_ours: bool) -> "BackendVerdict":
        return cls.OURS if is_ours else cls.NOT_OURS

    @property
    def disowns(self) -> bool:
        return self in (BackendVerdict.NOT_OURS, BackendVerdict.ANOTHER_NODES_RUN)


class GpuUsageCheck:
    """Re-use the legacy GPU utilisation guard for both rented and idle states."""

    check_id = "gpu.validate.usage"
    fatal = True

    def __init__(self, dry_run: bool = False):
        # A dry run reports a ghost GPU but must not touch the executor (no CUDA-context cure).
        self.dry_run = dry_run

    async def run(self, ctx: Context) -> CheckResult:
        gpu_details = ctx.state.gpu_details
        gpu_processes = ctx.state.gpu_processes
        # DAH-4658: a renter is resetting their pod's GPUs: neither judge nor cure those meanwhile; the node's
        # other GPUs (another tenant's) still are. A mark that names no GPU covers the whole node.
        if resets := await renter_gpu_resets(ctx.services.redis, ctx.miner_hotkey, ctx.executor.uuid):
            if all(mark.get("gpu_uuids") for mark in resets):
                resetting = {uuid for mark in resets for uuid in mark["gpu_uuids"]}
                gpu_details = [detail for detail in gpu_details if detail.get("uuid") not in resetting]
            else:
                gpu_details = []
            if not gpu_details:
                return CheckResult(
                    passed=True, event=render_message(Msg.GPU_RESET_IN_PROGRESS, ctx=ctx, check_id=self.check_id)
                )

        ghost_result = await self._detect_and_cure_ghost_gpus(ctx, gpu_details, gpu_processes)
        if ghost_result is not None:
            return ghost_result

        return await self._judge_process_based_usage(ctx, gpu_details, gpu_processes)

    async def _judge_foreign_occupancy(
        self,
        ctx: Context,
        gpu_details: list[dict],
        gpu_processes: list[dict],
        filler_containers: set[str],
        backend_verdicts: dict[str, BackendVerdict],
    ) -> CheckResult | None:
        """Judge an idle card by WHO holds it, not by how hard it is being used (DAH-2735).

        Competitor marketplaces (Nodexo/SN106) idle below the percentage limits on purpose: a
        rental holding 22.4 GB at 0% load passes every utilization gate. The expected holders
        come from the backend (`rented_data`), never from a container-name prefix — the whole
        point of the ticket is a verdict `docker rename` cannot defeat. A container named like
        ours but missing from the snapshot is asked about directly (DAH-2757); the prefix only
        decides whom to ask, the backend still gives the answer. A foreign holder fails the
        check. Returns None when the card is clean, leaving the legacy verdict to the caller.
        """
        # No backend truth this cycle means no allowlist to judge against — an inability to
        # measure, which never withholds money here.
        if ctx.state.rented_data is None:
            return None

        # the fillers the caller already settled with the backend, so no container is asked about twice
        workload_containers: set[str] = lium_workload_containers(ctx) | filler_containers
        outside_workloads = [
            process for process in gpu_processes if process.get("container_name") not in workload_containers
        ]
        not_judged = await _executor_pids_not_judged(
            ctx, [process for process in outside_workloads if _runs_in_the_executors_own_cgroup(process)]
        )
        foreign_processes: list[ForeignGpuProcess] = [
            ForeignGpuProcess(
                pid=process.get("pid"),
                container_name=process.get("container_name"),
                cgroup=process.get("info"),
            )
            for process in outside_workloads
            if process.get("pid") not in not_judged
        ]
        foreign_processes = await _drop_containers_the_backend_still_owns(ctx, foreign_processes, backend_verdicts)

        if foreign_processes:
            what = {
                "foreign_processes": foreign_processes,
                "process_count": len(gpu_processes),
                # Our own name on a container the backend disowns — the id inside it belongs
                # to no run it ever issued. Counted separately, because that is the shape a
                # forged name takes once the late-start race (DAH-2757) is out of the way.
                "lium_named_outside_snapshot": [
                    process for process in foreign_processes if _carries_a_lium_prefix(process)
                ],
            }
            template = Msg.FOREIGN_PROCESS
        elif held_vram := _held_vram_without_owner(gpu_details, gpu_processes, workload_containers):
            if not await self._card_still_holds_vram_with_no_owner(ctx, held_vram):
                return None
            what = {"held_vram": held_vram}
            template = Msg.VRAM_HELD
        else:
            return None

        event = render_message(
            template,
            ctx=ctx,
            check_id=self.check_id,
            what=what,
        )
        return CheckResult(passed=False, event=event)

    async def _card_still_holds_vram_with_no_owner(
        self, ctx: Context, held_vram: list[HeldVram]
    ) -> bool:
        """Re-sample the live card before calling its memory ownerless.

        The scrape reads NVML memory first and walks `/proc` after, so a GPU process that exits
        in between leaves its memory figure behind with nothing to attribute it to — a clean
        node would then be judged as hiding a workload. The verdict comes from the card itself,
        the same rule the ghost-GPU path above follows. Fail-open on any error: an unreadable
        card is an inability to measure, which never withholds money.

        The two readings are not the same number: the scrape's NVML figure includes the
        driver-reserved block and `nvidia-smi memory.used` does not (measured on an A6000:
        1899 vs 1299 MB). Both are compared against the same floor, which makes this
        confirmation the stricter of the two — deliberately, since it only ever withholds.
        """
        try:
            gpu_query, compute_apps = await asyncio.gather(
                ctx.runner.run(GPU_QUERY_COMMAND, timeout=NVIDIA_SMI_QUERY_TIMEOUT_SECONDS, retryable=False),
                ctx.runner.run(COMPUTE_APPS_QUERY_COMMAND, timeout=NVIDIA_SMI_QUERY_TIMEOUT_SECONDS, retryable=False),
            )
            # A failed query returns empty stdout, which would otherwise read as "no owner".
            if not gpu_query.success or not compute_apps.success:
                return False
            if compute_apps.stdout.strip():
                return False

            live_memory_mb: dict[str, float] = _parse_gpu_memory_used_mb(gpu_query.stdout)
            if not live_memory_mb:
                return False
            return any(
                live_memory_mb.get(held.gpu_uuid or "", 0) > GPU_HELD_VRAM_MB_LIMIT
                for held in held_vram
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Live VRAM re-sample failed, not judging the card: %s", exc)
            return False

    async def _judge_process_based_usage(
        self, ctx: Context, gpu_details: list[dict], gpu_processes: list[dict]
    ) -> CheckResult:
        """The legacy guard: flag GPU load owned by live processes outside our workloads."""
        process_names = {process.get("container_name") for process in gpu_processes}
        node_fillers = await _fillers_of_this_node(ctx, process_names)
        filler_containers, backend_verdicts = node_fillers.fillers, node_fillers.backend_verdicts
        fillers_only = bool(filler_containers) and all(name in filler_containers for name in process_names)
        # judged at any load, also beside a rental pod: a swapped filler can hold VRAM while staying
        # under the utilization limits
        off_image = await _fillers_off_their_image(ctx, process_names & filler_containers)
        foreign_in_fillers = await _foreign_processes_in_fillers(
            ctx, gpu_processes, (process_names & filler_containers) - set(off_image)
        )
        violation = _find_violation(gpu_details, gpu_processes)
        if violation and "gpu_index" in violation:
            # the card's index on the node, not in the list left after a reset dropped some
            busy = gpu_details[violation["gpu_index"]]
            violation["gpu_index"] = next(
                i for i, d in enumerate(ctx.state.gpu_details) if d is busy
            )
        if violation is None and off_image:
            violation = {"filler_containers_off_their_image": off_image}
        if foreign_in_fillers:
            violation = {**(violation or {}), "filler_foreign_processes": foreign_in_fillers}

        if violation is None:
            foreign_result = await self._judge_foreign_occupancy(
                ctx, gpu_details, gpu_processes, filler_containers, backend_verdicts
            )
            if foreign_result is not None:
                return foreign_result

            event = render_message(
                Msg.USAGE_OK,
                ctx=ctx,
                check_id=self.check_id,
                what={"process_count": len(gpu_processes)},
            )
            return CheckResult(passed=True, event=event)

        if fillers_only and not off_image and not foreign_in_fillers:
            event = render_message(
                Msg.USAGE_OK,
                ctx=ctx,
                check_id=self.check_id,
                what={
                    "process_count": len(gpu_processes),
                    "filler_containers": sorted(filler_containers),
                },
            )
            return CheckResult(passed=True, event=event)

        pod_containers: list[str] = sorted(
            {
                name
                for process in gpu_processes
                if (name := process.get("container_name")) and _pod_name(name).startswith(POD_CONTAINER_PREFIX)
            }
        )
        if pod_containers and not ctx.rented:
            return await self._judge_pod_containers_outside_a_rental(
                ctx, violation, gpu_processes, pod_containers, filler_containers
            )

        event = render_message(
            Msg.USAGE_HIGH,
            ctx=ctx,
            check_id=self.check_id,
            what=violation,
            **(
                _foreign_process_remediation(foreign_in_fillers)
                if foreign_in_fillers
                else _measured_usage_remediation(
                    violation,
                    filler_containers,
                    _copies_of_another_nodes_fillers(ctx, backend_verdicts),
                )
            ),
        )
        return CheckResult(passed=False, event=event)

    async def _judge_pod_containers_outside_a_rental(
        self,
        ctx: Context,
        violation: dict,
        gpu_processes: list[dict],
        pod_containers: list[str],
        filler_containers: set[str],
    ) -> CheckResult:
        """A pod container on the GPU of a node this run judges as not rented.

        The GPU processes are read at the start of the run and `ctx.rented` is settled later, so a
        rental that ends (or starts) in between leaves a pod container the scrape still sees. DAH-3693:
        one backend read per container; a rental live on this node, or closed on this node within
        RENTAL_TEARDOWN_GRACE_MINUTES, makes the container the renter's load, not an error, and the
        pipeline goes on. Anything else is ORPHANED_RENTAL_CONTAINER, as before.
        """
        rentals: list[PodContainerRental] = list(
            await asyncio.gather(*(_pod_container_rental(ctx, name) for name in pod_containers))
        )
        orphans = [rental for rental in rentals if rental.state in _ORPHAN_STATES]
        if orphans:
            return self._orphaned_container_failure(ctx, violation, rentals, orphans[0])

        expected_containers: set[str] = {rental.container_name for rental in rentals} | filler_containers
        outside_processes: list[dict] = [
            process for process in gpu_processes if process.get("container_name") not in expected_containers
        ]
        if outside_processes:
            return self._usage_high_beside_a_rental_failure(ctx, violation, rentals, outside_processes)

        event = render_message(
            Msg.USAGE_OK,
            ctx=ctx,
            check_id=self.check_id,
            what={"process_count": len(gpu_processes), "pod_containers": rentals},
        )
        return CheckResult(passed=True, event=event)

    def _orphaned_container_failure(
        self, ctx: Context, violation: dict, rentals: list[PodContainerRental], orphan: PodContainerRental
    ) -> CheckResult:
        remediation_template: str
        if orphan.state is PodRentalState.LIVE_ON_ANOTHER_NODE:
            # This node's portal page shows no rental for a pod registered elsewhere, so the usual
            # "confirm, then remove" advice would clear the removal of a live rental's container.
            remediation_template = Msg.ORPHANED_CONTAINER_OF_A_LIVE_RENTAL_REMEDIATION
        elif (
            orphan.pod_id is None
            or orphan.rental_closed_at is None
            or orphan.rental_executor_id is None
            or str(orphan.rental_executor_id) != str(ctx.executor.uuid)
        ):
            # the stale cleanup removes only a container whose ended rental the backend places on this node
            remediation_template = Msg.ORPHANED_CONTAINER_NOT_LIUMS_REMEDIATION
        else:
            remediation_template = Msg.ORPHANED_CONTAINER.remediation
        event = render_message(
            Msg.ORPHANED_CONTAINER,
            ctx=ctx,
            check_id=self.check_id,
            remediation=remediation_template.format(
                orphaned_container=orphan.container_name,
                pod=f" (pod {orphan.pod_id})" if orphan.pod_id else "",
                rental_status=orphan.provider_facing_rental_status,
            ),
            what={
                **violation,
                "orphaned_container": orphan.container_name,
                "rental_status": orphan.provider_facing_rental_status,
                "container_status": "still running",
                "pod_containers": rentals,
            },
        )
        return CheckResult(passed=False, event=event)

    def _usage_high_beside_a_rental_failure(
        self,
        ctx: Context,
        violation: dict,
        rentals: list[PodContainerRental],
        outside_processes: list[dict],
    ) -> CheckResult:
        event = render_message(
            Msg.USAGE_HIGH,
            ctx=ctx,
            check_id=self.check_id,
            remediation=Msg.USAGE_HIGH_BESIDE_A_RENTAL_REMEDIATION.format(
                outside_processes=", ".join(_describe_process(process) for process in outside_processes),
                pod_containers=", ".join(rental.container_name for rental in rentals),
            ),
            what={
                **violation,
                "process_count": len(outside_processes),
                "gpu_processes": outside_processes,
                "pod_containers": rentals,
            },
        )
        return CheckResult(passed=False, event=event)

    async def _detect_and_cure_ghost_gpus(
        self, ctx: Context, gpu_details: list[dict], gpu_processes: list[dict]
    ) -> CheckResult | None:
        """Cure ghost GPUs in place; fail the executor only when a card stays latched.

        DAH-2427: a hard-killed GPU process can latch the busy counter — 100% utilization
        with no memory and no process — which the process-based guard cannot see. Stateless
        by design: the cure (a CUDA context cycle) is harmless, so it runs on first sight,
        and the verdict comes from re-sampling the live card afterwards. Fail-open: this
        detection is an addition to the legacy guard, so an unexpected error here must never
        break validation for the whole executor. Returns None when there is no ghost.
        """
        try:
            if gpu_processes:
                return None

            wedged_gpus: list[WedgedGpu] = [
                WedgedGpu(
                    gpu_uuid=detail["uuid"],
                    gpu_utilization=detail.get("gpu_utilization"),
                    memory_utilization=detail.get("memory_utilization"),
                )
                for detail in gpu_details
                if _is_wedge_candidate(detail)
            ]
            if not wedged_gpus:
                return None

            if self.dry_run:
                event = render_message(
                    Msg.GPU_WEDGED,
                    ctx=ctx,
                    check_id=self.check_id,
                    what={
                        "wedged_gpus": wedged_gpus,
                        "cure_attempted": False,
                        "cure_results": [],
                    },
                )
                return CheckResult(passed=False, event=event)

            wedged_uuids: list[str] = [gpu.gpu_uuid for gpu in wedged_gpus]
            cure_outcomes: list[GpuCureOutcome] = await cure_wedged_gpus(ctx.runner, wedged_uuids)

            # The verdict comes from the card itself, not from the cure's exit code.
            still_wedged: list[str] = sorted(
                set(await query_wedged_gpu_uuids(ctx.runner)) & set(wedged_uuids)
            )
            what = {
                "wedged_gpus": wedged_gpus,
                "cure_attempted": True,
                "cure_results": cure_outcomes,
                "still_wedged": still_wedged,
            }
            if not still_wedged:
                event = render_message(
                    Msg.GPU_WEDGE_CURED, ctx=ctx, check_id=self.check_id, what=what
                )
                return CheckResult(passed=True, event=event)

            event = render_message(Msg.GPU_WEDGED, ctx=ctx, check_id=self.check_id, what=what)
            return CheckResult(passed=False, event=event)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Ghost GPU detection failed, falling back to the usage guard: %s", exc)
            return None


def lium_workload_containers(ctx: Context) -> set[str]:
    """This node's fillers and pods, as the BACKEND knows them — not as the node names them.

    A container-name prefix would hand a pass to anything the provider renames `filler_*`,
    and the ticket's whole requirement is a verdict `docker rename` cannot defeat.

    Public because both gates that judge a foreign workload share it: this one for the card,
    the provider-side load one for CPU. They must never disagree about whose container it is.
    """
    rented_data = ctx.state.rented_data
    containers: set[str] = set(rented_data.get_filler_containers(ctx.executor.uuid))
    rented_executor = rental_of_this_node(ctx)
    if rented_executor:
        containers.update(pod.docker_container_name for pod in rented_executor.pods)
    containers.discard("")
    return containers


def _parse_gpu_memory_used_mb(gpu_query_csv: str) -> dict[str, float]:
    """uuid -> memory.used MiB, from GPU_QUERY_COMMAND's `uuid, utilization, memory.used` rows."""
    memory_by_uuid: dict[str, float] = {}
    for line in gpu_query_csv.strip().splitlines():
        parts: list[str] = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            continue
        gpu_uuid, _utilization, memory_raw = parts
        try:
            memory_by_uuid[gpu_uuid] = float(memory_raw)
        except ValueError:
            continue
    return memory_by_uuid


async def _fillers_off_their_image(ctx: Context, names: set[str]) -> list[str]:
    """The fillers running another image than the one the validator started them from (judged as
    foreign GPU work). A filler with no readable record or missing from the scrape is not
    judged; a scraped empty digest (a locally built image has no RepoDigests) is a mismatch."""
    scraped = {
        str(entry.get("name") or ""): str(entry.get("digest") or "")
        for entry in ((ctx.state.specs or {}).get("docker") or {}).get("containers") or []
        if isinstance(entry, dict)
    }
    off_image = []
    for name in sorted(names):
        try:
            key = f"{FILLER_IMAGE_DIGESTS_PREFIX}{name}"
            recorded = await ctx.services.redis.get(key)
            if recorded:
                # a filler can outlive the TTL: keep its record while it is still being checked
                await ctx.services.redis.expire(key, FILLER_IMAGE_DIGESTS_TTL_SECONDS)
            digests = json.loads(recorded) if recorded else []
            if not isinstance(digests, list):
                raise ValueError("not a list of digests")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Filler image record unreadable, not judging %s: %s", name, exc)
            continue
        if digests and name in scraped and scraped[name] not in digests:
            off_image.append(name)
    if off_image:
        logger.warning(
            "FILLER_IMAGE_MISMATCH executor=%s miner=%s containers=%s enforced=True",
            ctx.executor.uuid,
            ctx.miner_hotkey,
            off_image,
        )
    return off_image


def _process_executable_name(cmdline: str) -> str:
    """The name a process runs as: its executable's basename, the script or module an interpreter runs,
    MULTIPROCESSING_CHILD for a child multiprocessing started, or the part of a renamed process title before "::"."""
    argv = cmdline.split()
    name = argv[0].rsplit("/", 1)[-1] if argv else ""
    if _INTERPRETER.fullmatch(name):
        args = argv[1:]
        # skip the interpreter's own options (multiprocessing passes the parent's, e.g. -s -E -X ...)
        while args and args[0].startswith("-") and args[0] not in ("-m", "-c"):
            args = args[2:] if args[0] in _INTERPRETER_OPTIONS_WITH_VALUE else args[1:]
        if args[:1] == ["-c"]:
            if args[2:3] and args[1] == "from" and args[2].startswith(_MULTIPROCESSING_CHILD_MODULES):
                return MULTIPROCESSING_CHILD
            return "-c"
        if args[:1] == ["-m"]:
            args = args[1:]
        name = args[0].rsplit("/", 1)[-1] if args else name
    return name.split("::", 1)[0].lower()


async def _foreign_processes_in_fillers(
    ctx: Context, gpu_processes: list[dict], filler_container_names: set[str]
) -> list[str]:
    """The GPU processes inside these fillers whose command is not one their workload runs, as
    "<container> (pid <pid>): <command>", each judged as foreign GPU work. A filler's workload is read from the
    image its running container reports this cycle, so a filler started before the creation-time record existed
    is judged too; that record is the cross-check."""
    running = {
        str(entry.get("name") or ""): image_repository(str(entry.get("repository") or ""))
        for entry in ((ctx.state.specs or {}).get("docker") or {}).get("containers") or []
        if isinstance(entry, dict)
    }
    workloads: dict[str, FillerWorkload] = {}
    for name in sorted(filler_container_names):
        recorded = None
        try:
            key = f"{FILLER_IMAGE_REPOSITORY_PREFIX}{name}"
            recorded = await ctx.services.redis.get(key)
            if recorded:
                # a filler can outlive the TTL: keep its record while it is still being checked
                await ctx.services.redis.expire(key, FILLER_IMAGE_DIGESTS_TTL_SECONDS)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Filler image repository record unreadable for %s, using its running image: %s", name, exc)
        if isinstance(recorded, bytes):  # the prod Redis client returns bytes
            recorded = recorded.decode()
        live = running.get(name) or None
        if recorded and live and recorded != live:
            # the container runs another image than the validator started: judge it by what was started
            logger.warning(
                "FILLER_IMAGE_REPOSITORY_MISMATCH executor=%s miner=%s container=%s started=%s running=%s",
                ctx.executor.uuid,
                ctx.miner_hotkey,
                name,
                recorded,
                live,
            )
        if workload := FILLER_WORKLOADS.get(recorded or live or ""):
            workloads[name] = workload
    foreign: list[tuple[str, str]] = []
    for process in gpu_processes:
        container = process.get("container_name")
        cmdline = str(process.get("cmdline") or "").strip()
        if container not in workloads or not cmdline:
            continue
        workload = workloads[container]
        if not _process_executable_name(cmdline).startswith(workload.process_names):
            foreign.append((workload.strategy, f"{container} (pid {process.get('pid')}): {cmdline}"))
    if not foreign:
        return []
    logger.warning(
        "FILLER_FOREIGN_PROCESS executor=%s miner=%s processes=%s strategies=%s",
        ctx.executor.uuid,
        ctx.miner_hotkey,
        [described for _, described in foreign],
        sorted({strategy for strategy, _ in foreign}),
    )
    return [described for _, described in foreign]


def _foreign_process_remediation(foreign_in_fillers: list[str]) -> dict[str, str]:
    return {"remediation": Msg.FOREIGN_PROCESS_IN_FILLER_REMEDIATION.format(processes="; ".join(foreign_in_fillers))}


def carries_a_rental_prefix(container_name: str) -> bool:
    """Named like a rental of ours. Says nothing about who really started it: `docker rename`
    forges the name, which is why every caller confirms it against the backend."""
    return container_name.startswith((POD_CONTAINER_PREFIX, FILLER_CONTAINER_PREFIX, KEPT_UNMOUNTED_PREFIX))


def _pod_name(container_name: str) -> str:
    """The pod's own container name behind a parked one (pod_<id>__prev, __stopped, kept_unmounted_<id>_<time>)."""
    if container_name.startswith(KEPT_UNMOUNTED_PREFIX):
        return POD_CONTAINER_PREFIX + container_name.removeprefix(KEPT_UNMOUNTED_PREFIX).rpartition("_")[0]
    return unparked_name(container_name)


def _carries_a_lium_prefix(process: ForeignGpuProcess) -> bool:
    """The container is named like one of ours, but the backend did not report it this cycle."""
    return carries_a_rental_prefix(process.container_name or "")


async def _drop_containers_the_backend_still_owns(
    ctx: Context, foreign_processes: list[ForeignGpuProcess], backend_verdicts: dict[str, BackendVerdict]
) -> list[ForeignGpuProcess]:
    """Ask the backend about a Lium-named container that this cycle's snapshot does not hold.

    DAH-2757: `rented_data` is read once, at cycle start. A filler or pod the backend starts
    later in the same cycle carries our own name and is absent from the allowlist, so it reads
    as foreign at 0% load — 7 honest nodes hit this in the first prod shadow day. The name on
    its own still proves nothing, because `docker rename` forges it, so the id inside the name
    is confirmed against the backend, which disowns an id it never issued.

    One question per container, not per process: a single container holds as many GPU processes
    as it has workers (8 in one prod pod), and this check sits on the healthy path of every
    executor in every cycle. A name the caller already asked about is not asked again: its
    earlier answer stands, and no answer is fail-open here, as below.
    """
    unasked: set[str] = {
        process.container_name
        for process in foreign_processes
        if _carries_a_lium_prefix(process) and process.container_name not in backend_verdicts
    }
    verdicts: dict[str, BackendVerdict] = {**backend_verdicts, **await _backend_verdicts(ctx, unasked)}
    return [
        process
        for process in foreign_processes
        if verdicts.get(process.container_name, BackendVerdict.NOT_OURS).disowns
    ]


class NodeFillers(NamedTuple):
    fillers: set[str]
    backend_verdicts: dict[str, BackendVerdict]


async def _fillers_of_this_node(ctx: Context, process_names: set[str]) -> NodeFillers:
    """The node's fillers: the snapshot's, plus a filler started after it that the backend confirms (DAH-7071).

    A GPU-split node runs one filler per VRAM bundle (DAH-2465): the GPU is "clean" as long as every
    process belongs to ONE OF the node's fillers. A late filler is ours at any load, so the backend is
    asked before the load is judged. A filler the backend did not answer about is not one of ours here:
    the load verdict stays what it was before this question. The answers are returned too, so the
    idle path never asks about the same container again.
    """
    rented_data = ctx.state.rented_data
    if rented_data is None:
        return NodeFillers(set(), {})
    snapshot_fillers: set[str] = set(rented_data.get_filler_containers(ctx.executor.uuid))
    backend_verdicts: dict[str, BackendVerdict] = await _backend_verdicts(
        ctx,
        {name for name in process_names - snapshot_fillers if name and name.startswith(FILLER_CONTAINER_PREFIX)},
    )
    return NodeFillers(
        snapshot_fillers | {name for name, verdict in backend_verdicts.items() if verdict is BackendVerdict.OURS},
        backend_verdicts,
    )


async def _backend_verdicts(ctx: Context, container_names: set[str]) -> dict[str, BackendVerdict]:
    """The backend's answer per Lium-named container. A name another executor holds is never asked about."""
    if not container_names:
        return {}
    claimed_elsewhere: set[str] = _containers_claimed_by_another_executor(ctx)
    lium_named_containers: list[str] = sorted(name for name in container_names if _pod_name(name) not in claimed_elsewhere)
    if not lium_named_containers:
        return {}
    answers: list[BackendVerdict] = await asyncio.gather(
        *(_backend_ownership(ctx, name) for name in lium_named_containers)
    )
    return dict(zip(lium_named_containers, answers))


async def the_backend_still_owns(ctx: Context, container_name: str) -> bool:
    """True when the backend confirms the id inside the container name as a live run of ours.

    Public because the provider-side load gate asks the same question about the same race.

    Mirrors the filler re-check in rental_verification. Fail-open on an unreachable backend
    (no answer): an inability to measure never withholds money here.
    """
    return not (await _backend_ownership(ctx, container_name)).disowns


async def _backend_ownership(ctx: Context, container_name: str) -> BackendVerdict:
    """The backend's verdict on the id inside the container name."""
    is_filler: bool = container_name.startswith(FILLER_CONTAINER_PREFIX)
    prefix: str = FILLER_CONTAINER_PREFIX if is_filler else POD_CONTAINER_PREFIX
    # a parked pod container (pod_<id>__prev, __stopped) is ours only under a name this validator
    # recorded parking: anyone can start a container under that name
    if not is_filler and _pod_name(container_name) != container_name:
        if await _parked_by_this_validator(ctx, container_name) is False:
            return BackendVerdict.NOT_OURS
    backend_issued_id: str | None = _uuid_after_prefix(
        container_name if is_filler else _pod_name(container_name), prefix
    )
    if backend_issued_id is None:
        return BackendVerdict.NOT_OURS

    if is_filler:
        filler_run: FillerRunActiveResponse | None = await ctx.services.backend.get_filler_run_active(
            backend_issued_id
        )
        if filler_run is None:
            return BackendVerdict.NO_ANSWER
        if filler_run.executor_id is not None and str(filler_run.executor_id) != str(ctx.executor.uuid):
            return BackendVerdict.ANOTHER_NODES_RUN
        if not _the_answer_is_about_this_node(ctx, filler_run.executor_id):
            return BackendVerdict.NOT_OURS
        # `active` alone means RUNNING. The status carries the two transitional states, which is
        # where a filler the snapshot missed usually sits — but a backend that sends no status
        # must not turn a run it calls active into a foreign workload.
        return BackendVerdict.of(filler_run.active or filler_run.status in LIVE_FILLER_RUN_STATUSES)

    pod_rental: PodRentalActiveResponse | None = await ctx.services.backend.get_pod_rental_active(
        backend_issued_id
    )
    if pod_rental is None:
        return BackendVerdict.NO_ANSWER
    if not _the_answer_is_about_this_node(ctx, pod_rental.executor_id):
        return BackendVerdict.NOT_OURS
    if _a_broken_pod_the_reaper_has_not_collected_yet(pod_rental):
        return BackendVerdict.OURS
    # A pod that ended within its teardown grace gets the same verdict at 0% load as above the limit.
    rental = _pod_container_rental_from(ctx, container_name, backend_issued_id, pod_rental)
    return BackendVerdict.of(rental.state not in _ORPHAN_STATES)


async def _parked_by_this_validator(ctx: Context, container_name: str) -> bool | None:
    """None when the record does not answer: unknown, so the backend's verdict on the pod decides, as for any pod name."""
    if container_name.endswith(RECOVERY_STOPPED_SUFFIX):
        # a recovery parks under this name only when its Redis mark failed: its record is the recovery's own, or the
        # mark once its background retry lands (the record may be in a restarted process's memory only)
        pod_id = _pod_name(container_name).removeprefix(POD_CONTAINER_PREFIX)
        parked = await _recovery_parked(pod_id)
        if parked:
            return True
        try:
            mark = await asyncio.wait_for(ctx.services.redis.get(f"{STOPPED_BY_RECOVERY_PREFIX}{pod_id}"), timeout=2)
            # only a completed park's mark: "renaming" is written before a rename that may never apply
            if (mark.decode() if isinstance(mark, bytes) else mark) == STOPPED_BY_RECOVERY_STOPPED:
                return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Recovery-stop mark unreadable for %s: %s", container_name, exc)
            return None
        return parked
    try:
        return bool(
            await asyncio.wait_for(
                ctx.services.redis.get(f"{EDIT_PARKED_CONTAINER_PREFIX}{ctx.executor.uuid}:{container_name}"),
                timeout=2,
            )
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Edit-parked container record unreadable for %s: %s", container_name, exc)
        return None


async def _recovery_parked(pod_id: str) -> bool | None:
    from services.docker_service import recovery_parked  # docker_service imports this package

    return await recovery_parked(pod_id)


def _a_broken_pod_the_reaper_has_not_collected_yet(pod_rental: PodRentalActiveResponse) -> bool:
    """Whether a BROKEN pod's container is still the leftover our own reaper owes us.

    The exemption is deliberately time-boxed. The pod ROW survives 24 hours, but the container it
    left behind is gone within the stale-container grace, so an exemption that followed the row
    would hand a provider a whole day in which the name of their own broken pod launders a foreign
    workload.
    """
    if pod_rental.status != BROKEN_POD_STATUS or pod_rental.rental_closed_at is None:
        return False
    return _time_since_the_rental_closed(pod_rental.rental_closed_at) < timedelta(
        minutes=BROKEN_POD_CONTAINER_GRACE_MINUTES
    )


def _time_since_the_rental_closed(rental_closed_at: datetime) -> timedelta:
    # The backend closes a rental with a naive UTC timestamp, but the field is a datetime parsed off
    # the wire: an offset in the JSON would make it aware, and mixing the two raises inside a fatal
    # check. Read a naive value as the UTC it is and compare in one frame.
    closed_at: datetime = rental_closed_at
    if closed_at.tzinfo is None:
        closed_at = closed_at.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) - closed_at


def _copies_of_another_nodes_fillers(ctx: Context, backend_verdicts: dict[str, BackendVerdict]) -> set[str]:
    """Filler-named containers that are Lium's idle job of ANOTHER node, copied onto this one.

    Such a copy is not a workload of the provider's own, so the advice must not read as "stop your
    processes". The fleet snapshot names the other node, or, for a run started after the snapshot,
    the backend's answer already given this cycle does (no second question).
    """
    claimed: set[str] = _containers_claimed_by_another_executor(ctx) if ctx.state.rented_data else set()
    return {name for name in claimed if name.startswith(FILLER_CONTAINER_PREFIX)} | {
        name for name, verdict in backend_verdicts.items() if verdict is BackendVerdict.ANOTHER_NODES_RUN
    }


def _measured_usage_remediation(
    violation: dict, filler_containers: set[str], copied_fillers: set[str] = frozenset()
) -> dict:
    """DAH-5957: the GPU, its measured load against the limit and what runs on it.

    A filler-off-image violation has no load reading and keeps the template's text."""
    if "gpu_utilization" not in violation:
        return {}
    outside = [
        p for p in violation["gpu_processes"] if p.get("container_name") not in filler_containers
    ]
    if not outside:
        return {}
    # Lium's filler is on the node: never name it to stop, and the idle limit does not apply to it
    beside_a_filler = len(outside) < len(violation["gpu_processes"])
    template = (
        Msg.USAGE_HIGH_FILLER_COPY_REMEDIATION
        if all(p.get("container_name") in copied_fillers for p in outside)
        else Msg.USAGE_HIGH_BESIDE_A_FILLER_REMEDIATION
        if beside_a_filler
        else Msg.USAGE_HIGH_MEASURED_REMEDIATION
    )
    return {
        "remediation": template.format(
            gpu_index=violation["gpu_index"],
            gpu_utilization=violation["gpu_utilization"],
            vram_utilization=violation["vram_utilization"],
            gpu_limit=GPU_UTILIZATION_LIMIT,
            memory_limit=GPU_MEMORY_UTILIZATION_LIMIT,
            processes=", ".join(_describe_process(p) for p in outside),
            fillers=", ".join(
                _describe_process(p)
                for p in violation["gpu_processes"]
                if p.get("container_name") in filler_containers
            ),
        )
    }


def _describe_process(process: dict) -> str:
    owner: str = (
        process.get("container_name") or process.get("name") or _removed_container_owner(process)
    )
    return f"{owner} (pid {process.get('pid')})"


# systemd driver: .../docker-<id>.scope; cgroupfs driver (neurons/executor/daemon.json): .../<id>/...
_DOCKER_SCOPE = re.compile(r"(?:docker-([0-9a-f]{64})\.scope|/([0-9a-f]{64})(?=/|$))")


def _removed_container_owner(process: dict) -> str:
    # the scrape lists running containers only: a docker cgroup it cannot name is a process the
    # container's removal could not kill (ticket-0996, stuck in the GPU driver); only a reboot ends it,
    # and a reboot beside a live rental would stop the renter's pod
    if match := _DOCKER_SCOPE.search(process.get("info") or ""):
        return (
            f"a leftover process of container {(match[1] or match[2])[:12]}, which is no longer running "
            "(once no rental is running, reboot the node to clear it)"
        )
    return "a host process"


def _in_minutes(elapsed: timedelta) -> str:
    minutes: int = round(elapsed.total_seconds() / 60)
    return "1 minute" if minutes == 1 else f"{minutes} minutes"


async def _pod_container_rental(ctx: Context, container_name: str) -> PodContainerRental:
    """Where the rental behind a pod container stands now, re-read from the backend.

    The cycle's snapshot says which pods were rented on this node when the run started; the
    backend's close time says when the rental ended. A name the backend does not confirm (live, or
    closed within the grace) stays an orphan, as it always was, even when the snapshot listed it: a
    container called pod_<any uuid> must not buy a pass.
    """
    pod_id: str | None = _uuid_after_prefix(
        _pod_name(container_name), POD_CONTAINER_PREFIX
    )
    if pod_id is None:
        return PodContainerRental(
            container_name, None, PodRentalState.ORPHAN, "its name carries no pod id Lium issued"
        )
    if _pod_name(container_name) != container_name and await _parked_by_this_validator(ctx, container_name) is False:
        return PodContainerRental(container_name, pod_id, PodRentalState.ORPHAN, "no edit of this pod parked it")

    pod_rental: PodRentalActiveResponse | None = await ctx.services.backend.get_pod_rental_active(pod_id)
    # a close the backend confirmed earlier this cycle stands for the rest of it, under the same node and grace tests
    pod_rental = pod_rental or ctx.closed_rentals.get(pod_id)
    return _pod_container_rental_from(ctx, container_name, pod_id, pod_rental)


def _pod_container_rental_from(
    ctx: Context, container_name: str, pod_id: str, pod_rental: PodRentalActiveResponse | None
) -> PodContainerRental:
    """`_pod_container_rental`'s verdict on a backend answer already in hand."""
    rented_executor = rental_of_this_node(ctx)
    rented_at_run_start: bool = rented_executor is not None and any(
        pod.pod_id == pod_id for pod in rented_executor.pods
    )

    if pod_rental is not None and not _the_answer_is_about_this_node(ctx, pod_rental.executor_id):
        if pod_rental.active:
            return PodContainerRental(
                container_name,
                pod_id,
                PodRentalState.LIVE_ON_ANOTHER_NODE,
                "its rental is live but registered to another node",
            )
        return PodContainerRental(
            container_name, pod_id, PodRentalState.ORPHAN, "its rental belongs to another node"
        )
    if pod_rental is not None and pod_rental.active:
        return PodContainerRental(container_name, pod_id, PodRentalState.LIVE, "its rental is live")
    if pod_rental is not None and pod_rental.status == DELETING_POD_STATUS and pod_rental.rental_closed_at is None:
        return PodContainerRental(container_name, pod_id, PodRentalState.LIVE, "its pod is being deleted")

    closed_at: datetime | None = pod_rental.rental_closed_at if pod_rental else None
    if closed_at is not None:
        since_closed: timedelta = _time_since_the_rental_closed(closed_at)
        if since_closed < -timedelta(minutes=RENTAL_CLOSE_CLOCK_SKEW_MINUTES):
            status = (
                f"its rental's close time is {_in_minutes(-since_closed)} ahead of the validator's clock"
            )
            return PodContainerRental(
                container_name, pod_id, PodRentalState.ORPHAN, status, closed_at, pod_rental.executor_id
            )
        # A close time slightly ahead of this clock is backend-validator skew on a rental that just ended.
        status = (
            f"its rental ended {_in_minutes(since_closed)} ago"
            if since_closed >= timedelta(minutes=1)
            else "its rental ended just now"
        )
        if since_closed >= timedelta(minutes=RENTAL_TEARDOWN_GRACE_MINUTES):
            return PodContainerRental(
                container_name, pod_id, PodRentalState.ORPHAN, status, closed_at, pod_rental.executor_id
            )
        if rented_at_run_start:
            return PodContainerRental(container_name, pod_id, PodRentalState.ENDED_DURING_RUN, status, closed_at)
        # The backend deletes the pod row as it closes the rental, so a closed rental usually comes
        # without an executor_id: then nothing proves it ran on this node.
        if pod_rental.executor_id is None:
            return PodContainerRental(container_name, pod_id, PodRentalState.ORPHAN, status, closed_at)
        return PodContainerRental(container_name, pod_id, PodRentalState.ENDED_RECENTLY, status, closed_at)

    # DAH-3693 review: the snapshot alone never clears a container; the backend must confirm it
    status = "Lium could not confirm a rental for it this cycle" if pod_rental is None else "Lium has no rental for it"
    return PodContainerRental(container_name, pod_id, PodRentalState.ORPHAN, status)


def _uuid_after_prefix(container_name: str, prefix: str) -> str | None:
    """The uuid the backend issued, or None when the name carries something else.

    Only the canonical spelling counts. `UUID()` also reads an upper-case or dash-less form of
    the same id, and both are legal docker names — without this test a provider could point a
    second container at a live run of their own node and have the re-check clear it.
    """
    suffix: str = container_name.removeprefix(prefix)
    try:
        canonical_uuid: str = str(UUID(suffix))
    except ValueError:
        return None
    return canonical_uuid if canonical_uuid == suffix else None


def _the_answer_is_about_this_node(ctx: Context, owning_executor_id: str | None) -> bool:
    """Whether the run the backend described lives on the node the check is looking at.

    The endpoints answer about a run id, which is public on its own host, so a provider with two
    nodes could name a squatter container after a live run of their honest one. A backend that
    predates the field sends nothing, and then the fleet snapshot is the only owner test we have.
    """
    if owning_executor_id is not None and str(owning_executor_id) != str(ctx.executor.uuid):
        return False
    # the UUID is the miner's word: a snapshot that lists it as another miner's rental elsewhere wins
    rented_data = ctx.state.rented_data
    listed = rented_data.executors.get(ctx.executor.uuid) if rented_data else None
    return listed is None or rental_of_this_node(ctx) is not None


def _containers_claimed_by_another_executor(ctx: Context) -> set[str]:
    """Container names this cycle's snapshot gives to a DIFFERENT node of the fleet.

    A run id is public on its own host (`docker ps`), and the backend answers about the RUN, not
    about where it runs. So a provider with two nodes could name a foreign container after a live
    filler of their honest node and have the re-check clear it. The snapshot is what separates
    them: a name another executor already holds is never ours to clear.
    """
    rented_data = ctx.state.rented_data
    our_executor_uuid: str = str(ctx.executor.uuid)
    claimed: set[str] = set()

    filler_executor_uuids: set[str] = set(rented_data.all_filler_containers_by_executor) | set(
        rented_data.filler_containers_by_executor
    )
    for executor_uuid in filler_executor_uuids - {our_executor_uuid}:
        claimed.update(rented_data.get_filler_containers(executor_uuid))

    for executor_uuid, rented_executor in rented_data.executors.items():
        if executor_uuid != our_executor_uuid:
            claimed.update(pod.docker_container_name for pod in rented_executor.pods)

    claimed.discard("")
    return claimed


def _runs_in_the_executors_own_cgroup(process: dict) -> bool:
    """True when the process shares the cgroup namespace of the scrape — i.e. it is the executor.

    The scrape reads `/proc/<pid>/cgroup` from inside the executor container, so anything
    living elsewhere escapes that namespace and reads as `0::/../docker-<id>.scope` (another
    container) or `0::/../../user.slice/...` (a host process); every one of the 692 GPU
    processes on the prod fleet has that shape. The executor's own GPU work — a VerifyX run
    the validator starts over SSH, which can outlive its command timeout — reads as a plain
    `0::/…` instead, and carries no container id for the scrape to resolve a name from.
    """
    cgroup: str = process.get("info") or ""
    return bool(cgroup) and ".." not in cgroup


# One line per pid: "gone <pid>" once it has exited, or "ours <pid>" while its process group is the pid one of the
# given run dirs recorded and that group's leader works in that dir (the binding kill_remote_verifyx uses). The
# executor runs with the host PID namespace, so the pids are the scrape's own.
_VALIDATOR_RUN_PIDS = (
    "for p in {pids}; do g=$(sed 's/.*) //' /proc/$p/stat 2>/dev/null | cut -d' ' -f3); "
    "[ -n \"$g\" ] || {{ echo gone $p; continue; }}; "
    "for d in {dirs}; do [ \"$(cat \"$d\"/pid 2>/dev/null)\" = \"$g\" ] && [ /proc/$g/cwd -ef \"$d\" ] "
    "&& echo ours $p && break; done; done; true"  # a pid that binds to no dir must not fail the whole read
)
VALIDATOR_RUN_READ_TIMEOUT_SECONDS = 15


async def _runs_this_validator_left_running(ctx: Context) -> list[str]:
    """The run dirs of VerifyX runs this validator launched here, cut off and could not clean up (its own record,
    never the executor's listing). An unreadable record names none."""
    try:
        async with asyncio.timeout(VALIDATOR_RUN_READ_TIMEOUT_SECONDS):
            runs = await ctx.services.redis.hgetall(verifyx_stale_runs_key(ctx.miner_hotkey, ctx.executor.uuid))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Validator run record unreadable, no process bound: %s", exc)
        return []
    return [d.decode() if isinstance(d, bytes) else d for d in (runs or {})]


async def _executor_pids_not_judged(ctx: Context, processes: list[dict]) -> set[int]:
    """The pids among `processes` (the executor's own cgroup) that are not judged as holders of the card: one bound to
    a run this validator launched and recorded, or one that exited before the judgment.

    Their cgroup shape alone is open to any `docker exec` into the executor, and a run dir on the executor is open to
    its owner, so only a run in this validator's own record binds. A read that fails binds nothing, so such a process
    is judged like any other holder of the card.
    """
    pids = [pid for process in processes if isinstance(pid := process.get("pid"), int) and pid > 0]
    if not pids:
        return set()
    run_dirs = await _runs_this_validator_left_running(ctx)
    try:
        result = await ctx.runner.run(
            _VALIDATOR_RUN_PIDS.format(
                pids=" ".join(map(str, pids)), dirs=" ".join(shlex.quote(d) for d in run_dirs)
            ),
            timeout=VALIDATOR_RUN_READ_TIMEOUT_SECONDS,
            retryable=False,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Validator run read failed, no process bound: %s", exc)
        return set()
    if not result.success:
        return set()
    spared = set()
    for line in result.stdout.splitlines():
        word, _, pid = line.strip().partition(" ")
        if pid.isdigit() and (word == "gone" or (word == "ours" and run_dirs)):
            spared.add(int(pid))
    return spared & set(pids)


def _held_vram_without_owner(
    gpu_details: list[dict], gpu_processes: list[dict], workload_containers: set[str]
) -> list[HeldVram]:
    """VRAM held above the driver-reserve floor while no process is visible to account for it.

    A node running one of our GPU containers is exempt: NVML sometimes returns no processes at
    all on a node whose filler is demonstrably working (seen in prod at 34% GPU utilization).

    ponytail: node-level, not per-GPU — the scrape does not record which GPU a PID sits on;
    record the GPU uuid in get_gpu_processes if per-card attribution ever matters.
    """
    if gpu_processes or workload_containers:
        return []
    return [
        HeldVram(gpu_uuid=detail.get("uuid"), memory_used_mb=detail.get("memory_used_mb") or 0)
        for detail in gpu_details
        if (detail.get("memory_used_mb") or 0) > GPU_HELD_VRAM_MB_LIMIT
    ]


def _find_violation(gpu_details: list[dict], gpu_processes: list[dict]) -> dict | None:
    if not gpu_processes:
        return None

    for gpu_index, detail in enumerate(gpu_details):
        gpu_utilization = detail.get("gpu_utilization", GPU_UTILIZATION_LIMIT)
        gpu_memory_utilization = detail.get("memory_utilization", GPU_MEMORY_UTILIZATION_LIMIT)

        if gpu_utilization >= GPU_UTILIZATION_LIMIT or gpu_memory_utilization > GPU_MEMORY_UTILIZATION_LIMIT:
            return {
                "gpu_index": gpu_index,
                "gpu_utilization": f"{gpu_utilization}%",
                "vram_utilization": f"{gpu_memory_utilization}%",
                "process_count": len(gpu_processes),
                "gpu_processes": gpu_processes,
            }

    return None


def _is_wedge_candidate(detail: dict) -> bool:
    gpu_utilization = detail.get("gpu_utilization")
    memory_utilization: float = detail.get("memory_utilization", 0) or 0
    has_uuid: bool = bool(detail.get("uuid"))
    return (
        has_uuid
        and matches_wedge_utilization(gpu_utilization)
        and memory_utilization <= GPU_WEDGE_MEMORY_MAX
    )
