import asyncio
import json
import logging
import random
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import shlex
import time
from types import SimpleNamespace
from typing import Awaitable, Callable, Optional

import asyncssh

from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from core.docker_utils import ALPINE_HELPER_IMAGE, DockerCommand, df_command, parse_df_available_bytes
from core.utils import _m
# One pattern with the executor's rental egress rules; imported here, not in services.const (preflight image)
from datura.rental_egress import RENTAL_CONTAINER_NAME as LEGACY_LIUM_CONTAINER_NAME
from services.const import (
    DPHN_CACHE_LISTING_FLOOR_GB,
    CACHE_SWEEP_CONTAINER_NAME,
    PARKED_SUFFIXES,
    unparked_name,
    DPHN_CACHE_VOLUME_PREFIX,
    ENGY_CACHE_VOLUME_PREFIX,
    FILLER_CACHE_VOLUME_PREFIXES,
    FILLER_CONTAINER_GRACE_MINUTES,
    FILLER_CONTAINER_PREFIX,
    FILLER_LIST_READ_MARGIN_MINUTES,
    LIUM_HEALTH_CHECK_CONTAINER_NAME,
    LIUM_POD_ID_LABEL,
    POD_CONTAINER_PREFIX,
    RENTAL_CONTAINER_PREFIXES,
    is_cache_volume,
)
from services.pod_layer_keep import SWAP_JOURNALS_DIR
from services.storage_operations import WRAPPER_LABEL

logger = logging.getLogger(__name__)

# Anonymous docker volumes are named with a 64-char hex hash.
ANON_VOLUME_NAME_PATTERN = re.compile(r"^[0-9a-f]{64}$")

# DAH-2475: a node whose free disk has fallen below the rental listing floor must give the filler
# cache back — it is worth ~37 GB and a delisted node earns nothing, so the cache is the first thing
# to sacrifice. This is the SAME floor the affordability gate keeps a node above, so they share one
# constant: split them and a node could be granted a cache it is immediately reclaimed for.
DPHN_CACHE_RECLAIM_FREE_FLOOR_GB = DPHN_CACHE_LISTING_FLOOR_GB

# Remove at most this many per pass; GC runs each cycle, so a backlog drains
# over a few passes without a huge `docker volume rm` command.
VOLUME_RM_MAX_PER_PASS = 200

# A rental's own volume is created as volume_<pod uuid>; nothing else on the host is named so.
POD_VOLUME_NAME_PATTERN = re.compile(r"^volume_([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$")
# Backend lookups go per candidate volume; a backlog drains over a few passes.
ORPHAN_VOLUME_LOOKUPS_PER_PASS = 50
# Wall-clock budget for those lookups, well inside the executor task timeout; the rest wait a pass.
ORPHAN_VOLUME_LOOKUP_BUDGET_SECONDS = 30
# A stopped storage helper is kept this long after it finished: its exit status is still read.
FINISHED_HELPER_KEEP = timedelta(days=1)


# DAH-2805: how long an abandoned download temporary may sit before the sweep removes it. The window
# has to clear the longest silence a HEALTHY download can have, because age is the only signal (see
# sweep_abandoned_download_temporaries): with hf_xet the destination file is written in 64 MiB
# bursts, which at the slowest per-file rate measured in prod (~50 KB/s) is ~22 min between writes.
# 4 hours clears that by 10x while bounding the standing garbage to ~70 GB at the observed leak rate.
# The residual case is accepted, not overlooked: a download whose process is alive but has written
# nothing for four hours loses its file. It loses nothing real — huggingface_hub never resumes a
# temporary anyway, so that attempt was already going to restart from byte zero.
DOWNLOAD_TEMPORARY_MAX_AGE_MINUTES = 240

# Depth from the volume root: `hub/models--*/blobs` (Dolphin) and
# `models/<repo>/.cache/huggingface/download` (ENGY); 8 reaches both with slack. The bound matters
# because these volumes also hold the multi-GB xet chunk cache and the worker runtimes.
DOWNLOAD_TEMPORARY_MAX_SEARCH_DEPTH = 8

# The whole helper run is bounded: the walk itself takes hundreds of ms on a real cache, so anything
# near a minute means a wedged docker daemon rather than work in progress.
DOWNLOAD_TEMPORARY_SWEEP_TIMEOUT_SECONDS = 60

# The sweep helper mounts every cache volume. `--rm` only fires once the container has run, so a
# `docker run` whose client is killed (timeout, dropped SSH) between create and start leaves it in
# Created for good, and dockerd then refuses `volume rm` on the cache it mounts ("volume is in use").
REMOVE_CACHE_SWEEP_CONTAINER = f"/usr/bin/docker rm -f {CACHE_SWEEP_CONTAINER_NAME} >/dev/null 2>&1"

# the name of a child Python's multiprocessing started with `spawn` or `forkserver`: its command line is
# `python -c "from multiprocessing.spawn import spawn_main; ..." --multiprocessing-fork`, not the program it runs
MULTIPROCESSING_CHILD = "multiprocessing-child"

# Every image repository a filler is started from: its workload, the executable names its GPU
# processes run as (any other GPU process in it is foreign), and whether the reclaims below remove it idle.
@dataclass(frozen=True)
class FillerWorkload:
    strategy: str
    process_names: tuple[str, ...]
    image_removed_when_idle: bool = True


FILLER_WORKLOADS: dict[str, FillerWorkload] = {
    # the image's tee_miner serves the model (ENGY_MODEL) through SGLang or vLLM: `python -m sglang.launch_server` and
    # its children titled `sglang::<role>`, `vllm serve` and `VLLM::EngineCore`, plus the children multiprocessing spawns
    "ghcr.io/hanlinai/engy-golden-serve": FillerWorkload("ENGY_TEE", ("sglang", "vllm", MULTIPROCESSING_CHILD)),
    # the worker downloads its inference engine at run time; the engine has been vLLM and sonar, and the engine
    # starts GPU children through multiprocessing's spawn start method (sonar's P2P probe at engine start)
    "daturaai/dolphin": FillerWorkload("DPHN", ("dolphinpod", "sonar", "vllm", MULTIPROCESSING_CHILD)),
    # the first Dolphin image, no longer started: no GPU process of a Lium workload runs in it
    "daturaai/dlph": FillerWorkload("DPHN", ()),
    # small and has no cache volume, so a reclaim gains nothing from removing it; its arm64 variant mines with
    # KRig, as PeakMiner ships no arm64 build (DAH-7509)
    "daturaai/pearl-miner": FillerWorkload("PEARL", ("peakminer", "krig-miner"), image_removed_when_idle=False),
}

# The images of the fillers whose caches the reclaims below give back (Engy's alone is ~32 GB). No
# `-f`: dockerd refuses an image any container still uses, running or stopped, so a live filler keeps it.
FILLER_IMAGE_REPOSITORIES = tuple(
    repository for repository, workload in FILLER_WORKLOADS.items() if workload.image_removed_when_idle
)


# DAH-6634: Engy forbids any key or login of ours in its container and records each one it finds, so the validator
# writes no key into these fillers and runs nothing of its own sshd setup in them.
NO_EXEC_FILLER_IMAGE_REPOSITORIES = tuple(
    repository for repository, workload in FILLER_WORKLOADS.items() if workload.strategy == "ENGY_TEE"
)


def image_repository(image: str) -> str:
    reference = image.split("@", 1)[0]
    name, _, tag = reference.rpartition(":")
    repository = name if name and "/" not in tag else reference
    return repository.removeprefix("index.docker.io/").removeprefix("docker.io/")


def idle_filler_images_removal_command(keep_image: str | None = None) -> str:
    """The idle filler images' removal; `keep_image` is the image a create is about to run, whose repository
    is left alone: a renter may rent the Engy image itself, and it has no container until docker run."""
    keep = image_repository(keep_image) if keep_image else None
    repositories = [repository for repository in FILLER_IMAGE_REPOSITORIES if repository != keep]
    if not repositories:  # `docker image ls` without a filter would list every image
        return "true"
    return (
        "/usr/bin/docker image ls "
        + " ".join(f"--filter reference={repository}" for repository in repositories)
        + " --format '{{.Repository}}:{{.Tag}}' | xargs -r /usr/bin/docker image rm >/dev/null 2>&1 || true"
    )


def idle_filler_images_size_command(keep_image: str | None = None) -> str:
    """Prints the byte size of each image `idle_filler_images_removal_command` would remove, one per line."""
    keep = image_repository(keep_image) if keep_image else None
    repositories = [repository for repository in FILLER_IMAGE_REPOSITORIES if repository != keep]
    if not repositories:
        return "true"
    return (
        "/usr/bin/docker image ls "
        + " ".join(f"--filter reference={repository}" for repository in repositories)
        + " -q | sort -u | xargs -r /usr/bin/docker image inspect --format '{{.Size}}'"
    )


async def evict_cache_volumes_oldest_first(
    ssh_client: asyncssh.SSHClientConnection,
    volume_names: list[str],
    run_removal: Callable[[str], Awaitable[object]],
    has_room: Callable[[], Awaitable[bool]],
    evict_first_prefix: str | None = None,
    volume_remove: Callable[[str], str] = DockerCommand.volume_remove,
    keep_image: str | None = None,
) -> None:
    """Remove filler cache volumes oldest first, stopping as soon as `has_room()` says the disk is enough.

    DAH-5014: an Engy checkpoint is up to ~1.6 TB and buys a fast restart, so a rental or the listing
    floor takes only what it needs. The caller has already found there is not enough room, so the
    idle filler images go first without a re-check. An order docker cannot report falls back to name order.
    """
    created_at: dict[str, str] = {}
    try:
        inspected = await ssh_client.run(
            "/usr/bin/docker volume inspect --format '{{.Name}} {{.CreatedAt}}' "
            + " ".join(shlex.quote(name) for name in volume_names)
        )
        for line in (inspected.stdout or "").splitlines():
            name, _, created = line.strip().partition(" ")
            created_at[name] = created
    except asyncio.CancelledError:
        raise
    except Exception:
        pass
    # the image first: a pull brings it back far faster than a checkpoint download
    await run_removal(idle_filler_images_removal_command(keep_image))
    if await has_room():
        return
    # DAH-5260: a rental passes the Engy prefix, the cache its listing offered as free disk
    ordered: list[str] = sorted(
        volume_names,
        key=lambda name: (
            not (evict_first_prefix and name.startswith(evict_first_prefix)),
            created_at.get(name, "~"),
            name,
        ),
    )
    for index, name in enumerate(ordered):
        await run_removal(f"{REMOVE_CACHE_SWEEP_CONTAINER}; {volume_remove(name)}")
        if index + 1 < len(ordered) and await has_room():
            return


RENTED_LIST_UNAVAILABLE = "rented_list_unavailable"
RENTED_LIST_EMPTY = "rented_list_empty"


def listed_container_names(rented_data: Optional[RentedExecutorsResponse]) -> set[str]:
    """Every container name the fleet snapshot lists, under any executor id.

    Pod names carry a UUID and filler names a run id, so a listed name is unique across the fleet
    and protecting it on every host costs nothing. Reading only this executor's entry deleted live
    pods whose node row the backend keyed on a twin executor id (one IP:port registered twice).
    """
    if not rented_data:
        return set()
    names: set[str] = set()
    for executor in rented_data.executors.values():
        # DAH-4315: a pod the backend has not named yet protects the pod_<pod_id> it is created as
        names.update(pod.docker_container_name for pod in executor.pods)
        # An edit parks the pod's current container under <name>__prev while the replacement
        # is created; it is the customer's only copy until then, whatever its age
        names.update(f"{pod.docker_container_name}{suffix}" for pod in executor.pods for suffix in PARKED_SUFFIXES)
    # Every filler is protected — a GPU-split node runs one per VRAM bundle, and reaping a
    # sibling kills a live worker mid-cycle. The legacy single map covers an older backend.
    for fillers in rented_data.all_filler_containers_by_executor.values():
        names.update(fillers)
    names.update(name for name in rented_data.filler_containers_by_executor.values() if name)
    # a moved pod's old container is kept on the node it left until the backend's removal time,
    # under its own name or parked by an edit or a recovery stop
    retained = getattr(rented_data, "retained_container_names", None) or []
    names.update(f"{name}{suffix}" for name in retained for suffix in ("", *PARKED_SUFFIXES))
    return names


def retained_volume_pod_ids(rented_data: Optional[RentedExecutorsResponse]) -> set[str]:
    """DAH-3333: pod ids whose volume_<pod_id> stays on the host even when their container is reaped."""
    return set(getattr(rented_data, "retained_volume_pod_ids", None) or [])


def live_pod_ids(rented_data: Optional[RentedExecutorsResponse]) -> set[str]:
    """The pod ids (and filler run ids) the fleet snapshot lists: a container labelled with one is live."""
    if not rented_data:
        return set()
    ids: set[str] = {
        pod.pod_id for executor in rented_data.executors.values() for pod in executor.pods
    }
    ids.update(
        name.removeprefix(FILLER_CONTAINER_PREFIX)
        for name in listed_container_names(rented_data)
        if name.startswith(FILLER_CONTAINER_PREFIX)
    )
    return ids


def rented_list_unknown_reason(rented_data: Optional[RentedExecutorsResponse]) -> Optional[str]:
    """Why the snapshot cannot be trusted to authorise a removal, or None.

    Only a snapshot that is missing or lists nothing anywhere in the fleet is untrusted: that is the
    one shape a backend hiccup takes. An executor absent from a non-empty snapshot is an idle node,
    and its orphans must still go, or they hold the rental ports and the node scores 0 every cycle.
    The scheduled paths skip the cycle when the fetch fails, so None is a defensive branch.
    """
    if rented_data is None:
        return RENTED_LIST_UNAVAILABLE
    if not listed_container_names(rented_data):
        return RENTED_LIST_EMPTY
    return None


def _bound_pod_id_label(container_name: str, label: str) -> str:
    """The LIUM_POD_ID_LABEL value when it is bound to the name Lium gave, else "" (unlabelled).

    A renter's image can carry an inherited label naming another live pod, so the label counts only
    when it matches the name: the id after pod_/filler_ (ignoring __prev), or a probe's own name.
    """
    base = unparked_name(container_name)
    if base.startswith((POD_CONTAINER_PREFIX, FILLER_CONTAINER_PREFIX)):
        return label if label == base.partition("_")[2] else ""
    return label if label == container_name else ""


# The checks of the old Python scraper (6 hex digits at the end) and of liumd (the time in nanoseconds: 16 hex or 19
# decimal digits), and an edit's GPU start test. A slow Docker can leave one behind that never started.
# Only the exact name counts: a provider's lookalike name, or an unnamed executor-image diagnostic of
# theirs, is never removed. Only never-started (Created) ones go: a running one is a check in progress.
CHECK_NAME = re.compile(
    r"^lium_(capability_check|storage_check|egress_probe|gpu_start_test)_[0-9]+_([0-9a-f]{6}|[0-9a-f]{16}|[0-9]{19})$"
)
# Docker's own age text, "About an hour ago" and older: a younger one may be a check about to start.
CHECK_IS_OLD = re.compile(r"\b(hour|day|week|month|year)s? ago$")
FULL_CONTAINER_ID = re.compile(r"[0-9a-f]{64}")
LIST_CREATED_CONTAINERS = "/usr/bin/docker ps -a --no-trunc --filter status=created --format '{{.ID}} {{.Names}} {{.RunningFor}}'"
# by the name helper_container_name gives as well: a renter's image can carry the label, and its container is not ours
FINISHED_HELPER_FILTERS = (
    f"--filter label={WRAPPER_LABEL} --filter 'name=^/?lium-storage-[0-9a-f]{{8}}-[0-9a-f]{{3}}$' --filter status=exited"
)
LIST_FINISHED_HELPERS = f"/usr/bin/docker ps -aq {FINISHED_HELPER_FILTERS}"
LIST_VOLUME_NAMES = '/usr/bin/docker volume ls --format "{{.Name}}"'
LIST_RUNNING_FILLERS = f'/usr/bin/docker ps --filter "name={FILLER_CONTAINER_PREFIX}" --format "{{{{.Names}}}}"'
# one JSON array per container: a label with a newline cannot forge a second record
RENTAL_LISTING_FORMAT = f'[{{{{json .Names}}}},{{{{json (.Label "{LIUM_POD_ID_LABEL}")}}}},{{{{json .CreatedAt}}}},{{{{json .ID}}}}]'
RENTAL_LISTING = "date +%s && " + DockerCommand.ps_filter(
    *(f"{prefix}*" for prefix in RENTAL_CONTAINER_PREFIXES), output_format=RENTAL_LISTING_FORMAT
)
# one line per recreate that left its journal on the node (services/pod_layer_keep.py)
LIST_LAYER_SWAPS = f"for f in {SWAP_JOURNALS_DIR}/*.json; do if [ -e \"$f\" ]; then echo \"$f\"; fi; done"
FREE_DISK_UNDER_DOCKER_ROOT = (
    "root=$(/usr/bin/docker info --format '{{.DockerRootDir}}') && "
    '{ [ -n "$root" ] || root=/var/lib/docker; } && ' + df_command('"$root"')
)

# DAH-7109: the cleanup's always-run reads in one SSH call. Joined with `;` so a failing section hides no
# other; each prints `<TAG>_RC\t<exit status>`. Tags come from docker's own --format (no pipe, which would
# hide docker's exit status), POSIX sh only: the executor's shell may be dash.
_SNAPSHOT_SECTIONS = {
    # tag: (the command it answers, the same listing with each line tagged)
    "RENTAL": (
        RENTAL_LISTING,
        DockerCommand.ps_filter(
            *(f"{prefix}*" for prefix in RENTAL_CONTAINER_PREFIXES),
            output_format="RENTAL\\t" + RENTAL_LISTING_FORMAT,
        ),
    ),
    "DANGLING": (
        DockerCommand.volume_ls_dangling(),
        "/usr/bin/docker volume ls -f dangling=true --format 'DANGLING\\t{{.Name}}'",
    ),
    "CREATED": (
        LIST_CREATED_CONTAINERS,
        "/usr/bin/docker ps -a --no-trunc --filter status=created --format 'CREATED\\t{{.ID}} {{.Names}} {{.RunningFor}}'",
    ),
    "VOL": (LIST_VOLUME_NAMES, "/usr/bin/docker volume ls --format 'VOL\\t{{.Name}}'"),
    "FILLER": (
        LIST_RUNNING_FILLERS,
        f"/usr/bin/docker ps --filter name={FILLER_CONTAINER_PREFIX} --format 'FILLER\\t{{{{.Names}}}}'",
    ),
    "SWAP": (LIST_LAYER_SWAPS, LIST_LAYER_SWAPS.replace("echo ", "printf 'SWAP\\t%s\\n' ")),
    "HELPER": (
        LIST_FINISHED_HELPERS,
        f"/usr/bin/docker ps -a {FINISHED_HELPER_FILTERS} --format 'HELPER\\t{{{{.ID}}}}'",
    ),
}
HOST_SNAPSHOT = "printf 'NOW\\t%s\\n' \"$(date +%s)\"; " + "; ".join(
    f"{listing}; printf '{tag}_RC\\t%s\\n' \"$?\"" for tag, (_, listing) in _SNAPSHOT_SECTIONS.items()
)


def parse_host_snapshot(stdout: str) -> dict[str, SimpleNamespace]:
    """Each complete section as the result its own command would give, keyed by that command.

    A section without its exit-status line (output cut short) is left out, so that read goes to the host.
    """
    lines: dict[str, list[str]] = {tag: [] for tag in _SNAPSHOT_SECTIONS}
    status: dict[str, int] = {}
    now = ""
    for line in stdout.splitlines():
        tag, sep, value = line.partition("\t")
        if not sep:
            continue
        if tag == "NOW":
            now = value
        elif tag in lines:
            lines[tag].append(value)
        elif tag.endswith("_RC") and tag[:-3] in lines and value.isdigit():
            status[tag[:-3]] = int(value)
    answers = {}
    for tag, (command, _) in _SNAPSHOT_SECTIONS.items():
        if tag not in status:
            continue
        body = lines[tag] if tag != "RENTAL" else [now, *lines[tag]]
        answers[command] = SimpleNamespace(exit_status=status[tag], stdout="".join(f"{line}\n" for line in body), stderr="")
    return answers


class SnapshotSSH:
    """The executor SSH connection, with the cleanup's always-run reads answered from one snapshot.

    Any other command may change the host, so it drops the snapshot first: every later read goes to the
    host, and a read never sees what the cycle's own removals freed as still taken.
    """

    def __init__(self, ssh_client, answers: dict[str, SimpleNamespace]):
        self._ssh = ssh_client
        self._answers = answers

    @classmethod
    async def take(cls, ssh_client) -> "SnapshotSSH":
        try:
            result = await ssh_client.run(HOST_SNAPSHOT)
            answers = parse_host_snapshot(result.stdout or "")
        except Exception as e:  # noqa: BLE001 - no snapshot: every read goes to the host as before
            logger.warning(_m("Cleanup host snapshot failed", extra={"error": str(e)}))
            answers = {}
        return cls(ssh_client, answers)

    def __getattr__(self, name):
        return getattr(self._ssh, name)

    async def run(self, command, *args, **kwargs):
        answer = None if args or kwargs else self._answers.get(command)
        if answer is not None:
            return answer
        self._answers = {}
        return await self._ssh.run(command, *args, **kwargs)


def _age_minutes(now: Optional[int], created_at) -> Optional[float]:
    """Minutes since docker's CreatedAt ("2026-11-25 09:00:00 +0000 UTC") on the host clock `now`."""
    if now is None or not isinstance(created_at, str):
        return None
    try:
        created = datetime.strptime(created_at.rsplit(" ", 1)[0], "%Y-%m-%d %H:%M:%S %z")
    except ValueError:
        return None
    return (now - created.timestamp()) / 60


def never_started_check_containers(listing: str) -> list[str]:
    return [
        fields[0]
        for fields in (line.split(maxsplit=2) for line in listing.splitlines())
        # the id is node output that goes into `docker rm`: only a full container id is accepted
        if len(fields) == 3
        and CHECK_NAME.match(fields[1])
        and CHECK_IS_OLD.search(fields[2])
        and FULL_CONTAINER_ID.fullmatch(fields[0])
    ]


class ContainerCleanup:
    """Service for cleaning up stale containers on executor machines."""

    def __init__(self, stale_threshold_minutes: int = FILLER_CONTAINER_GRACE_MINUTES, dry_run: bool = False):
        self.stale_threshold_minutes = stale_threshold_minutes
        self.dry_run = dry_run
        # per executor: the last orphan-volume candidate examined, so a capped pass resumes after it
        self._orphan_volume_cursor: dict[str, str] = {}

    def _get_rented_containers(
        self, rented_data: Optional[RentedExecutorsResponse], executor_uuid: str
    ) -> set[str]:
        """Kept for callers outside this file (#1448's DinD volume sweep); the executor id is unused."""
        return listed_container_names(rented_data)

    async def cleanup(
        self,
        ssh_client,
        rented_data: Optional[RentedExecutorsResponse],
        executor_uuid: str,
        lium_workload_ended: Callable[[str], Awaitable[bool]] | None = None,
        reserve_removal: Callable[[str], bool] | None = None,
        on_removed: Callable[[str], Awaitable[None]] | None = None,
        lium_pod_inactive: Callable[[str], Awaitable[bool]] | None = None,
        lium_pod_elsewhere: Callable[[str], bool] | None = None,
        unfinished_swaps: frozenset[str] = frozenset(),
    ) -> tuple[int, list[str], list[str]]:
        """Remove Lium's containers whose pod is no longer live and that are older than threshold.

        DAH-5117: only a container labelled LIUM_POD_ID_LABEL at create, or one of the names Lium gave
        before the label: the backend's health_check_ probe, and a pod_/filler_<uuid> for which
        ``lium_workload_ended(container_name)`` confirms the backend's record ended (no callback:
        never). Anything else is a provider's container and is never touched, whatever it is called.
        A pod_ container, labelled or not, goes only on that confirmation: a rented list that leaves
        out a live pod must not cost the renter its container. A labelled one whose volume the list
        retains goes, keeping the volume, once ``lium_pod_inactive(container_name)`` confirms the
        backend allows cleanup with the volume kept (no callback: never): that list also names stopped
        pods whose rental is still open. A labelled one whose record ``lium_pod_elsewhere(container_name)``
        places on another node goes on the fixed rule (reserve_removal): a rent-retry move keeps the pod
        id, so the copy left here would otherwise stay for good.

        ``reserve_removal(container_name)`` is asked before removing a labelled filler_ container
        past the grace; False defers it to a later cycle (the caller's per-cycle lookup budget is spent).

        ``unfinished_swaps``: the pods whose kept-layer recreate has not ended; only its helper removes their containers.

        ``on_removed(container_name)`` is awaited right after each successful removal, so a caller that
        times out mid-sweep still knows what is gone.

        Returns:
            Tuple of (number_removed, removed container names, orphaned containers that survived
            removal — they still hold their ports, so the port check names them).
        """
        removed_names = []
        unremovable_names: list[str] = []
        extra = {
            "executor_uuid": executor_uuid,
            "threshold_minutes": self.stale_threshold_minutes,
        }

        unknown_reason = rented_list_unknown_reason(rented_data)
        if unknown_reason is not None:
            logger.warning(
                _m(
                    "Skipping stale container removal: the fleet rented snapshot is empty or unknown",
                    extra={**extra, "skip_reason": unknown_reason},
                )
            )
            await self.prune_dangling_anonymous_volumes(ssh_client, executor_uuid)
            return 0, [], []

        try:
            # Get all containers with rental prefixes.
            all_containers = await self._get_all_rental_containers(ssh_client)
            # backend lookups are capped per cycle: a fresh order each cycle stops a host's forged
            # pod_/filler_ names from using up the cap ahead of a real leftover every time
            random.shuffle(all_containers)
            extra["total_containers"] = len(all_containers)

            # Get currently rented containers for this executor
            rented_containers = listed_container_names(rented_data)
            live_ids = live_pod_ids(rented_data)
            kept_volumes = retained_volume_pod_ids(rented_data)
            extra["rented_container_count"] = len(rented_containers)

            # Check each container
            for stripped_name, label, age_minutes, container_id in all_containers:
                pod_id = _bound_pod_id_label(stripped_name, label)
                if stripped_name in rented_containers or (pod_id and pod_id in live_ids):
                    continue
                if unparked_name(stripped_name).partition("_")[2] in unfinished_swaps:
                    continue
                legacy = not pod_id and LEGACY_LIUM_CONTAINER_NAME.match(stripped_name) is not None
                health_check = LIUM_HEALTH_CHECK_CONTAINER_NAME.match(stripped_name) is not None
                if not pod_id and not legacy and not health_check:
                    continue

                removal_age = self._removal_age_minutes_for_unlisted_container(stripped_name, rented_data)
                if age_minutes and age_minutes > removal_age:
                    keep_volume = stripped_name.partition("_")[2] in kept_volumes
                    # a rented list can leave out a live pod: its absence never proves the rental ended
                    pod_container = stripped_name.startswith(POD_CONTAINER_PREFIX)
                    if legacy or pod_container:
                        # a balance stop in flight has no rental close yet, only an inactive record
                        retained = pod_container and keep_volume and not legacy
                        confirm = lium_pod_inactive if retained else lium_workload_ended
                        # past the fixed grace already (a pod_ waits the full threshold): a copy a rent-retry
                        # move left here, its record on another node, goes on the fixed rule (lium-io#2605 review)
                        if not await self._backend_confirms_workload_ended(confirm, stripped_name) and not (
                            pod_id
                            and lium_pod_elsewhere is not None
                            and lium_pod_elsewhere(stripped_name)
                            and (reserve_removal is None or reserve_removal(stripped_name))
                        ):
                            if pod_container:
                                logger.info(
                                    _m(
                                        "Keeping unlisted pod container: the backend has not confirmed its rental ended",
                                        extra={**extra, "container_name": stripped_name},
                                    )
                                )
                            continue
                    elif age_minutes <= self.stale_threshold_minutes:
                        # a filler younger than the fixed grace may be a run whose create callback comes late:
                        # only the backend's record that it ended lets it go, and that one lookup also confirms
                        # the removal, so it reserves no second one; past the grace the fixed rule applies
                        if not await self._backend_confirms_workload_ended(lium_workload_ended, stripped_name):
                            continue
                    elif (
                        reserve_removal is not None
                        and stripped_name.startswith(FILLER_CONTAINER_PREFIX)
                        and not reserve_removal(stripped_name)
                    ):
                        continue
                    if self.dry_run:
                        logger.info(
                            _m(
                                f"[DRY RUN] Would remove stale container {stripped_name}",
                                extra={
                                    **extra,
                                    "container_name": stripped_name,
                                    "age_minutes": round(age_minutes, 1),
                                    "dry_run": True,
                                }
                            )
                        )
                        continue

                    if await self._remove_container(
                        ssh_client, stripped_name, container_id, on_removed, keep_volume=keep_volume
                    ):
                        removed_names.append(stripped_name)
                        logger.info(
                            _m(
                                f"Removed stale container {stripped_name}",
                                extra={
                                    **extra,
                                    "container_name": stripped_name,
                                    "age_minutes": round(age_minutes, 1),
                                }
                            )
                        )
                    else:
                        unremovable_names.append(stripped_name)

        except Exception as e:
            logger.warning(
                _m(
                    "Error during stale container cleanup",
                    extra={**extra, "error": str(e)}
                )
            )

        if removed_names:
            logger.info(
                _m(
                    f"Cleaned up {len(removed_names)} stale containers",
                    extra={
                        **extra,
                        "removed_count": len(removed_names),
                        "removed_containers": removed_names,
                    }
                )
            )

        # DAH-2375: reap anonymous volumes orphaned by historical `docker rm`
        # without -v. Best-effort — never raises, never changes this return.
        await self.prune_dangling_anonymous_volumes(ssh_client, executor_uuid)
        await self.remove_never_started_check_containers(ssh_client, executor_uuid)

        return len(removed_names), removed_names, unremovable_names

    def _removal_age_minutes_for_unlisted_container(self, name: str, rented_data: RentedExecutorsResponse | None) -> float:
        """Minutes old an unlisted container must be before it is removed.

        DAH-7071: a filler_ container older than the rented list it is missing from is no live run, so
        it goes once its age (host clock) passes the validator's time since the list was read, plus a
        margin. pod_ and health_check_ containers, and a list with no read time, keep the fixed grace.
        """
        read_at = rented_data.read_at if rented_data is not None else None
        if not name.startswith(FILLER_CONTAINER_PREFIX) or read_at is None:
            return self.stale_threshold_minutes
        # an old list read never waits longer than the fixed grace
        return min(self.stale_threshold_minutes, (time.time() - read_at) / 60 + FILLER_LIST_READ_MARGIN_MINUTES)

    async def remove_never_started_check_containers(self, ssh_client, executor_uuid: str) -> int:
        # best-effort like the volume prune above: never raises
        extra = {"executor_uuid": executor_uuid}
        try:
            listed = await ssh_client.run(LIST_CREATED_CONTAINERS)
            if getattr(listed, "exit_status", 0) != 0:
                return 0
            ids: list[str] = never_started_check_containers(listed.stdout or "")
            if not ids or self.dry_run:
                return 0
            await ssh_client.run(f"/usr/bin/docker rm -f {' '.join(ids)} >/dev/null 2>&1 || true")
            logger.info(_m(f"Removed {len(ids)} never-started check container(s)", extra=extra))
            return len(ids)
        except Exception as e:
            logger.warning(_m("Never-started check container removal failed", extra=extra | {"error": str(e)}))
            return 0

    async def prune_dangling_anonymous_volumes(
        self,
        ssh_client,
        executor_uuid: str,
    ) -> int:
        # reap orphaned anonymous volumes left behind by container removals without -v
        extra = {"executor_uuid": executor_uuid}
        try:
            dangling_anonymous_volumes: Optional[list[str]] = await self.get_dangling_anonymous_volumes(ssh_client)
            if dangling_anonymous_volumes is None:
                logger.warning(_m("Listing dangling volumes failed", extra=extra))
                return 0

            volumes_to_remove = dangling_anonymous_volumes[:VOLUME_RM_MAX_PER_PASS]
            if not volumes_to_remove:
                return 0

            if self.dry_run:
                logger.info(
                    _m(
                        f"[DRY RUN] Would remove {len(volumes_to_remove)} dangling anonymous volume(s)",
                        extra=extra | {"volumes": volumes_to_remove, "dry_run": True},
                    )
                )
                return 0

            await ssh_client.run(DockerCommand.volume_remove(*volumes_to_remove))
            logger.info(
                _m(
                    f"Removed {len(volumes_to_remove)} of {len(dangling_anonymous_volumes)} "
                    "dangling anonymous volume(s)",
                    extra=extra,
                )
            )
            return len(volumes_to_remove)

        except Exception as e:
            logger.warning(
                _m(
                    "Dangling anonymous volume prune failed",
                    extra=extra | {"error": str(e)},
                )
            )
            return 0

    async def reclaim_dphn_cache_when_disk_is_tight(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        executor_uuid: str,
    ) -> int:
        """Give the DPHN filler cache back when the node can no longer afford it.

        DAH-2475: the create-time sweep only ever removes STALE cache versions — it deliberately never
        reclaims, because a node's free disk is low precisely BECAUSE the cache is downloaded, so
        reclaiming there would make the backend grant it again next cycle and the node would
        re-download ~37 GB forever. This backstop is the one place that reclaims, and it decides on
        real free space rather than on a request: below the rental listing floor the node earns
        nothing, so the cache is the first thing to sacrifice.

        Gated on NO live filler container: a cache a sibling still mounts is in use (docker refuses to
        remove it anyway), and a node still filling bundles is not the node this is meant to rescue.
        A live customer pod does not hold it back (DAH-6187): the rent keeps the cache when the
        pod's volume fits beside it, but the pod's container writes take real disk, so once they
        push the node under the floor the cache gives way to the renter.
        Returns how many volumes were removed.
        """
        extra = {"executor_uuid": executor_uuid}
        try:
            # Cheapest and most selective guard first. Most executors hold no DPHN cache at all — PEARL
            # nodes, miner-assigned nodes, nodes that never ran Dolphin — and this check runs on every
            # node every cycle. Measuring the disk before knowing there is anything to reclaim made all
            # of them start a throwaway container just to learn there was nothing to do.
            # DAH-5014: the Engy checkpoint cache is reclaimed here too, oldest first.
            cache_volumes = await self._get_cache_volumes(ssh_client, FILLER_CACHE_VOLUME_PREFIXES)
            if not cache_volumes:
                return 0

            # RUNNING only: _get_all_rental_containers uses `docker ps -a`, so one long-exited
            # filler_* would make "no live filler" false forever and the reclaim would never fire.
            if await self._has_running_filler(ssh_client):
                return 0

            free_gb = await self._get_free_disk_gb(ssh_client)
            if free_gb is None or free_gb >= DPHN_CACHE_RECLAIM_FREE_FLOOR_GB:
                return 0

            if self.dry_run:
                logger.info(
                    _m(
                        f"[DRY RUN] Would reclaim {len(cache_volumes)} DPHN cache volume(s)",
                        extra=extra | {"volumes": cache_volumes, "free_gb": free_gb, "dry_run": True},
                    )
                )
                return 0

            async def above_floor() -> bool:
                free_now: float | None = await self._get_free_disk_gb(ssh_client)
                return free_now is not None and free_now >= DPHN_CACHE_RECLAIM_FREE_FLOOR_GB

            await evict_cache_volumes_oldest_first(ssh_client, cache_volumes, ssh_client.run, above_floor)
            # `volume_remove` ends in `|| true`, so its exit status cannot tell a removal from a
            # refusal — and dockerd refuses any volume a container still references, in ANY state.
            # Re-list instead: reporting a rescue that did not happen leaves the node delisted while
            # the check event says it was saved.
            surviving: set[str] = set(await self._get_cache_volumes(ssh_client, FILLER_CACHE_VOLUME_PREFIXES))
            reclaimed: list[str] = [name for name in cache_volumes if name not in surviving]
            if not reclaimed:
                logger.warning(
                    _m(
                        "DPHN cache reclaim removed nothing; dockerd still holds the volumes",
                        extra=extra | {"volumes": cache_volumes, "free_gb": free_gb},
                    )
                )
                return 0
            logger.info(
                _m(
                    f"Reclaimed {len(reclaimed)} filler cache volume(s) to get the node back over "
                    "the rental listing floor",
                    extra=extra | {"volumes": reclaimed, "kept_volumes": sorted(surviving), "free_gb": free_gb},
                )
            )
            return len(reclaimed)
        except Exception as e:
            logger.warning(_m("DPHN cache reclaim failed", extra=extra | {"error": str(e)}))
            return 0

    async def remove_orphan_rental_volumes(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        rented_data: Optional[RentedExecutorsResponse],
        executor_uuid: str,
        is_orphan: Callable[[str, timedelta], Awaitable[bool]],
    ) -> int:
        """Remove `volume_<uuid>` volumes whose pod or filler run is over and whose container is gone.

        The orphan reaper removes a `volume_<id>` only together with its container, and the dangling
        prune only matches anonymous (64-hex) names, so a named volume whose container was already
        gone (a delete whose volume removal failed, a filler stopped without it) stayed for good.
        A candidate must be a `volume_<uuid>` no container (running or stopped) mounts, and not a pod
        or filler the fleet snapshot lists: the snapshot carries every pod status but BROKEN and
        DELETING, so a stopped or failed-reboot pod keeps its volume. ``is_orphan(uuid, age)`` then
        decides from the backend, ``age`` being the time since the volume was created. Returns how
        many volumes were removed.
        """
        extra = {"executor_uuid": executor_uuid}
        try:
            if rented_list_unknown_reason(rented_data) is not None:
                return 0
            if not self.dry_run:
                # a backup still running at the pod's delete ends later, and its stopped helper keeps the volume in use
                await self._remove_finished_helpers(ssh_client)
            dangling: Optional[list[str]] = await self._get_dangling_volumes(ssh_client)
            listed_names: set[str] = listed_container_names(rented_data)
            kept_volumes: set[str] = retained_volume_pod_ids(rented_data)
            listed_pod_ids: set[str] = {
                pod.pod_id for executor in rented_data.executors.values() for pod in executor.pods
            }
            candidates: list[str] = sorted(
                name
                for name in dangling or []
                if (match := POD_VOLUME_NAME_PATTERN.match(name))
                and match[1] not in listed_pod_ids
                and match[1] not in kept_volumes
                and f"{POD_CONTAINER_PREFIX}{match[1]}" not in listed_names
                and f"{FILLER_CONTAINER_PREFIX}{match[1]}" not in listed_names
            )
            # resume after the last pass's batch, wrapping around, so volumes that are kept or cannot
            # be dated never starve the ones behind them
            after: str = self._orphan_volume_cursor.get(executor_uuid, "")
            candidates = ([n for n in candidates if n > after] + [n for n in candidates if n <= after])[
                :ORPHAN_VOLUME_LOOKUPS_PER_PASS
            ]
            if not candidates:
                return 0
            self._orphan_volume_cursor[executor_uuid] = candidates[-1]

            ages: dict[str, timedelta] = await self._volume_ages(ssh_client, candidates)
            orphans: list[str] = []
            # a pass cut off by the budget resumes AT the in-flight candidate, so a slow one is not
            # skipped behind faster ones; only a first candidate that eats the whole budget is passed
            self._orphan_volume_cursor[executor_uuid] = candidates[0]
            try:
                async with asyncio.timeout(ORPHAN_VOLUME_LOOKUP_BUDGET_SECONDS):
                    for name in candidates:
                        if name in ages and await is_orphan(name.removeprefix("volume_"), ages[name]):
                            orphans.append(name)
                        self._orphan_volume_cursor[executor_uuid] = name
            except TimeoutError:
                logger.info(
                    _m("Orphan volume lookups hit the pass budget; resuming next pass", extra=extra)
                )
            if not orphans:
                return 0
            if self.dry_run:
                logger.info(
                    _m(
                        f"[DRY RUN] Would remove {len(orphans)} orphan rental volume(s)",
                        extra=extra | {"volumes": orphans, "dry_run": True},
                    )
                )
                return 0

            await ssh_client.run(DockerCommand.volume_remove(*orphans))
            # `volume_remove` ends in `|| true`: re-list to report only what is really gone
            surviving: set[str] = set(await self._get_cache_volumes(ssh_client, ("volume_",)))
            removed: list[str] = [name for name in orphans if name not in surviving]
            if removed:
                logger.info(
                    _m(f"Removed {len(removed)} orphan rental volume(s)", extra=extra | {"volumes": removed})
                )
            return len(removed)
        except Exception as e:
            logger.warning(_m("Orphan rental volume removal failed", extra=extra | {"error": str(e)}))
            return 0

    async def _volume_ages(self, ssh_client: asyncssh.SSHClientConnection, names: list[str]) -> dict[str, timedelta]:
        # time since each volume was created, by the host's clock; a volume it cannot date is left out
        quoted = " ".join(shlex.quote(name) for name in names)
        return await self._ages(
            ssh_client, f"/usr/bin/docker volume inspect --format '{{{{.Name}}}} {{{{.CreatedAt}}}}' {quoted}"
        )

    async def _remove_finished_helpers(self, ssh_client: asyncssh.SSHClientConnection) -> None:
        listed = await ssh_client.run(LIST_FINISHED_HELPERS)
        ids = [i for i in (listed.stdout or "").split() if re.fullmatch(r"[0-9a-f]{12,64}", i)]
        if listed.exit_status != 0 or not ids:
            return
        # by finish time: a long restore that has just failed must still report its exit status
        ages = await self._ages(
            ssh_client, f"/usr/bin/docker inspect --format '{{{{.Id}}}} {{{{.State.FinishedAt}}}}' {' '.join(ids)}"
        )
        if old := [i for i, age in ages.items() if age > FINISHED_HELPER_KEEP and FULL_CONTAINER_ID.fullmatch(i)]:
            await ssh_client.run(f"/usr/bin/docker rm {' '.join(old)} >/dev/null 2>&1 || true")

    async def _ages(self, ssh_client: asyncssh.SSHClientConnection, inspect: str) -> dict[str, timedelta]:
        # `inspect` prints "<name> <time>" lines
        result = await ssh_client.run(f"date +%s; {inspect}")
        lines = (result.stdout or "").splitlines()
        if not lines or not lines[0].strip().isdigit():
            return {}
        now = datetime.fromtimestamp(int(lines[0].strip()), UTC)
        ages: dict[str, timedelta] = {}
        for line in lines[1:]:
            name, _, since = line.strip().partition(" ")
            try:
                ages[name] = now - datetime.fromisoformat(since.strip())
            except ValueError:
                continue
        return ages

    async def _get_dangling_volumes(self, ssh_client) -> Optional[list[str]]:
        # every volume no container (in any state) references; None if listing failed
        result = await ssh_client.run(DockerCommand.volume_ls_dangling())
        if result.exit_status != 0:
            return None
        return [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]

    async def _has_running_filler(self, ssh_client: asyncssh.SSHClientConnection) -> bool:
        # A cache a live filler still mounts is in use.
        result = await ssh_client.run(LIST_RUNNING_FILLERS)
        if getattr(result, "exit_status", 0) != 0:
            return True  # cannot prove the node is idle -> do not reclaim
        return bool((result.stdout or "").strip())

    async def _get_free_disk_gb(self, ssh_client: asyncssh.SSHClientConnection) -> float | None:
        # The root is DISCOVERED, not assumed: a node with docker moved to a dedicated disk would
        # otherwise be judged by its root filesystem, and the reclaim would either never fire while
        # docker's disk is full or fire and delete a healthy cache the node had room for.
        # one call: a failed docker info or a failed df both exit non-zero
        result = await ssh_client.run(FREE_DISK_UNDER_DOCKER_ROOT)
        if getattr(result, "exit_status", 0) != 0:
            return None
        try:
            return parse_df_available_bytes(result.stdout or "") / (1024**3)
        except Exception:
            # A backstop that cannot measure declines rather than guesses; the caller treats None as
            # "leave the cache alone".
            return None

    async def _get_cache_volumes(
        self, ssh_client: asyncssh.SSHClientConnection, name_prefixes: tuple[str, ...]
    ) -> list[str]:
        result = await ssh_client.run(LIST_VOLUME_NAMES)
        if getattr(result, "exit_status", 0) != 0:
            return []
        return sorted(
            name
            for name in (line.strip() for line in (result.stdout or "").splitlines())
            if is_cache_volume(name, name_prefixes)
        )

    async def sweep_abandoned_download_temporaries(
        self,
        ssh_client: asyncssh.SSHClientConnection,
        executor_uuid: str,
    ) -> int:
        """Delete `*.incomplete` files no writer has touched in DOWNLOAD_TEMPORARY_MAX_AGE_MINUTES.

        DAH-2805: a filler's weight download that is killed mid-flight leaves its temporary behind,
        and nothing ever reads it again (see the constant for the mechanism). One prod node reached
        741 GB of them and dropped out of the rental listing.

        It runs HERE, not inside the filler image, for three reasons: this loop visits a node on
        every cycle whatever image is on it, one prefix list covers DPHN and ENGY alike, and it
        cleans the garbage already on the fleet without waiting for an image rollout.

        Only files matching `*.incomplete`, only inside volumes whose name carries one of our own
        cache prefixes, and only when they are older than the window — a renter's volume is never a
        candidate. Returns how many files were removed.
        """
        extra = {"executor_uuid": executor_uuid}
        try:
            # Lium's own downloads only: a provider job's cache holds the provider's files (DAH-6406)
            cache_volumes: list[str] = await self._get_cache_volumes(
                ssh_client, (DPHN_CACHE_VOLUME_PREFIX, ENGY_CACHE_VOLUME_PREFIX)
            )
            if not cache_volumes:
                return 0
            if self.dry_run:
                logger.info(
                    _m(
                        "[DRY RUN] Would sweep abandoned download temporaries",
                        extra=extra | {"volumes": cache_volumes, "dry_run": True},
                    )
                )
                return 0

            removed_paths: list[str] = await self._remove_aged_download_temporaries(ssh_client, cache_volumes)
            if not removed_paths:
                return 0
            logger.info(
                _m(
                    f"Swept {len(removed_paths)} abandoned download temporaries from the filler cache",
                    extra=extra
                    | {
                        "volumes": cache_volumes,
                        "max_age_minutes": DOWNLOAD_TEMPORARY_MAX_AGE_MINUTES,
                        "sample_paths": removed_paths[:5],
                    },
                )
            )
            return len(removed_paths)
        except Exception as e:
            logger.warning(_m("Download-temporary sweep failed", extra=extra | {"error": str(e)}))
            return 0

    async def _remove_aged_download_temporaries(
        self, ssh_client: asyncssh.SSHClientConnection, volume_names: list[str]
    ) -> list[str]:
        """Run the find INSIDE a helper container with the volumes mounted by name.

        Same reason `df_available_bytes` measures disk through a helper: the validator's SSH session
        lands inside the executor container, where the volumes' host paths do not exist. Mounting by
        NAME also removes the mount-point lookup, and the helper cannot reach outside what we mount.

        `-name` comes before `-type`/`-mmin` so only a name match pays a stat(), and the removal is
        `-exec rm`, not `-delete`: `-delete` turns on `-depth`, which silently disables the prunes.
        Verified against busybox find (alpine 3.19): it removes the aged temporary, keeps a fresh one,
        keeps a finished blob, and never descends into the xet or runtimes trees.
        """
        mount_flags: str = " ".join(
            f"-v {shlex.quote(name)}:/cache{index}" for index, name in enumerate(volume_names)
        )
        search_roots: str = " ".join(f"/cache{index}" for index in range(len(volume_names)))
        # The `rm -f` after: a run killed before its container started leaves it Created, pinning the
        # volumes (see REMOVE_CACHE_SWEEP_CONTAINER). The `rm -f` first: `--rm` does not fire if dockerd is restarted mid-run, and a leftover
        # container would hold the name for good — the sweep would then fail silently on that node
        # forever. Worst case it interrupts a sweep another validator started, which simply runs again.
        # `timeout` bounds a wedged dockerd the same way the scrape does for `docker stats`: this
        # call sits in the per-executor pipeline ahead of the fatal port checks, so a hang here would
        # cost the node its whole cycle. A killed sweep simply removes nothing and runs again later.
        result = await ssh_client.run(
            f"{REMOVE_CACHE_SWEEP_CONTAINER}; "
            f"timeout {DOWNLOAD_TEMPORARY_SWEEP_TIMEOUT_SECONDS} "
            f"/usr/bin/docker run --rm --name {CACHE_SWEEP_CONTAINER_NAME} {mount_flags} {ALPINE_HELPER_IMAGE} "
            f"find {search_roots} -maxdepth {DOWNLOAD_TEMPORARY_MAX_SEARCH_DEPTH} "
            "-type d \\( -name xet -o -name runtimes \\) -prune -o "
            f"-name '*.incomplete' -type f -mmin +{DOWNLOAD_TEMPORARY_MAX_AGE_MINUTES} "
            "-print -exec rm -f {} + 2>/dev/null; "
            f"{REMOVE_CACHE_SWEEP_CONTAINER} || true"
        )
        return [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]

    async def get_dangling_anonymous_volumes(self, ssh_client) -> Optional[list[str]]:
        # anonymous (64-hex) volumes referenced by no container; None if listing failed
        names = await self._get_dangling_volumes(ssh_client)
        if names is None:
            return None
        return [name for name in names if ANON_VOLUME_NAME_PATTERN.match(name)]

    async def force_remove_health_checks(
        self,
        ssh_client,
        executor_uuid: str,
    ) -> int:
        """Force-remove every `health_check_*` container on the executor.

        DAH-1991: backend-spawned `health_check_<epoch>` probes compete for
        the rental port range during the 20-60s gap inside
        DockerService.create_container. Cleaning them at the spawn site
        (RentalVerificationCheck) closes the orphan window from minutes
        (the 15-min stale sweep) to seconds. No age threshold is applied —
        the caller has just finished the API call that produced the probe,
        so any matching container is already done.

        Failures are swallowed; the caller treats this as best-effort and
        must not flip its own outcome based on cleanup result.
        """
        try:
            result = await ssh_client.run(
                # only the backend's own probe names: a provider's health_check_mine is not ours
                "docker ps --format '{{.Names}}' --filter 'name=^health_check_' "
                "| grep -xE 'health_check_([0-9a-f]{32}|[0-9]{10})' | xargs -r docker rm -fv"
            )
            removed = [
                line for line in (result.stdout or "").strip().split("\n")
                if line.strip()
            ]
            count = len(removed)
            if count:
                logger.info(
                    _m(
                        f"Force-removed {count} health_check_ container(s)",
                        extra={
                            "executor_uuid": executor_uuid,
                            "removed_count": count,
                        },
                    )
                )
            return count
        except Exception as e:
            logger.warning(
                _m(
                    "health_check_ post-verification cleanup failed",
                    extra={"executor_uuid": executor_uuid, "error": str(e)},
                )
            )
            return 0

    @staticmethod
    async def _backend_confirms_workload_ended(
        lium_workload_ended: Callable[[str], Awaitable[bool]] | None, container_name: str
    ) -> bool:
        """True only when the backend's record says the pod_/filler_<uuid> workload ended (no callback: never)."""
        if lium_workload_ended is None:
            return False
        try:
            return await lium_workload_ended(container_name)
        except Exception as e:
            logger.warning(
                _m(
                    "Pod record check failed; keeping the container",
                    extra={"container_name": container_name, "error": str(e)},
                )
            )
            return False

    async def _get_all_rental_containers(self, ssh_client) -> list[tuple[str, str, Optional[float], str]]:
        """Get all containers with rental-related prefixes, with their age in minutes.

        Iterates RENTAL_CONTAINER_PREFIXES (services/const.py) so any short-lived
        container that competes for the rental port range is caught by cleanup.
        A stale running `health_check_*` from a crashed backend would otherwise
        hold ports 9100-9130 indefinitely.

        DAH-7109: one SSH call. The host clock and each container's creation time come back with
        the listing, instead of a `docker inspect` and a `date` call per candidate. The age is None
        when either is unreadable, and such a container is never removed.
        """
        try:
            result = await ssh_client.run(RENTAL_LISTING)
            lines = (result.stdout or "").splitlines()
            now = int(lines[0]) if lines and lines[0].strip().isdigit() else None
            # (name, pod id label or "", age, container id); the name filter is a substring regex that lists "podman" too
            containers = []
            for line in lines[1:]:
                try:
                    name, pod_id, created_at, container_id = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if isinstance(name, str) and isinstance(pod_id, str) and isinstance(container_id, str) and name and container_id:
                    containers.append((name, pod_id.strip(), _age_minutes(now, created_at), container_id))
            return containers
        except Exception as e:
            logger.warning(
                _m(
                    "Error getting rental containers",
                    extra={
                        "error": str(e)
                    }
                )
            )

        return []

    async def _remove_container(
        self,
        ssh_client,
        container_name: str,
        container_id: str,
        on_removed: Callable[[str], Awaitable[None]] | None = None,
        keep_volume: bool = False,
    ) -> bool:
        """Remove a container and its associated resources, by the id the sweep decided on: a recreate can have given
        the name to another container since (DAH-8672).

        True once the container itself is gone. The pod volume removal after it is best-effort:
        an error there is logged and does not turn a removed container into an unremovable one —
        the caller reads False as "still on the host" (the port check names it, DAH-3338 drops its
        reaped report), and both would be wrong about a container `docker rm` already took.
        """
        try:
            # Remove stale containers together with anonymous Docker volumes.
            result = await ssh_client.run(DockerCommand.remove_with_volumes(container_id))
            if result.exit_status != 0:
                # DAH-2991: dockerd could not kill the container (ticket-0287: "tried to kill
                # container, but did not receive an exit event", 4 backend deletes failed the same
                # way and the orphan held 8 of 10 rental ports for 5 h). Used to return False here in
                # silence, every cycle. Kill its init and shim directly and try once more.
                error = (result.stderr or result.stdout or "").strip()
                logger.warning(
                    _m(
                        f"docker rm -f failed for {container_name}; killing its processes directly",
                        extra={"container_name": container_name, "error": error},
                    )
                )
                killed = await ssh_client.run(DockerCommand.kill_container_processes(container_id))
                # processes that outlived the kill keep it unremovable: an rm now would hide them, still running
                left = DockerCommand.processes_left(getattr(killed, "stdout", "") or "")
                if not left:
                    result = await ssh_client.run(DockerCommand.remove_with_volumes(container_id))
                if left or result.exit_status != 0:
                    logger.error(
                        _m(
                            f"Container {container_name} survives docker rm -f and a direct kill",
                            extra={
                                "container_name": container_name,
                                "error": (result.stderr or result.stdout or "").strip(),
                                "killed": (getattr(killed, "stdout", "") or "").strip(),
                            },
                        )
                    )
                    return False
        except Exception as e:
            logger.warning(
                _m(
                    f"Error removing container {container_name}",
                    extra={"container_name": container_name, "error": str(e)}
                )
            )
            return False

        # before the volume step: a hang there must not keep the gone container's GPU processes judged
        if on_removed is not None:
            await on_removed(container_name)
        # A create names both the container and its volume after payload.pod_id (the pod id or the
        # filler run id), so `volume_<id>` is this container's own volume and no one else's.
        for prefix in (POD_CONTAINER_PREFIX, FILLER_CONTAINER_PREFIX):
            if keep_volume or not container_name.startswith(prefix):
                continue
            volume_name = f"volume_{container_name.removeprefix(prefix)}"
            try:
                result = await ssh_client.run(DockerCommand.volume_remove_strict(volume_name))
                output = (result.stderr or result.stdout or "").strip()
                error = "" if result.exit_status == 0 else output or f"exit_status={result.exit_status}"
            except Exception as e:
                error = str(e) or type(e).__name__
            if error and "no such volume" not in error.lower():
                logger.warning(
                    _m(
                        f"Removed container {container_name} but not its volume",
                        extra={"container_name": container_name, "volume": volume_name, "error": error},
                    )
                )

        return True
