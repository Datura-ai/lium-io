from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

from core.config import settings
from core.utils import _m, get_extra_info
from services.const import LIUM_INFRA_CONTAINER_PREFIXES
from services.storage_operations import (
    STORAGE_HELPER_KEY_MARK,
    report_exited_detached_helper,
    settle_excused_storage_helper_keys,
)

from .cpu_truth import advertised_cpu_count
from .custom_build_orphan_sweep import BUILD_DIND_PREFIX
from .rental_owner import rental_of_this_node
from .provider_maintenance import JOB_BATCH_ID_FORMAT
from .gpu_usage import (
    carries_a_rental_prefix,
    lium_workload_containers,
    the_backend_still_owns,
)
from ..messages import ProviderSideLoadMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context

logger = logging.getLogger(__name__)

# DAH-2734: floors above which the host's own workload is judged as taking the machine from
# Lium. Set well above a provider's own housekeeping (nginx, fail2ban, the OS baseline): the
# case that opened the ticket ran 9 cores and 1.5 TB. The shadow week measures how many honest
# nodes land above them before enforcement withholds the first payout.
PROVIDER_SIDE_CPU_CORES_LIMIT = 2.0
PROVIDER_SIDE_DISK_LIMIT_KB = 100 * 1024 * 1024  # 100 GB outside docker
# The CPU floor grows with the machine: a 240-thread server's own OS alone can hold 4 cores.
# The count is the advertised one, which CpuTruthCheck holds to the kernel's.
PROVIDER_SIDE_CPU_SHARE_LIMIT = 0.2

# A probe is excused by its NAME, which anyone can copy, so the name tier is capped together at
# the gate's own floor: names can never excuse enough load to hide a violation. The executor's
# own stack is matched by image digest instead and stays uncapped - the scrape itself runs in
# that container and can hold several cores, and zeroing an honest node is the worse error.
CLAIMED_EXCUSE_CORES = PROVIDER_SIDE_CPU_CORES_LIMIT

# DAH-6148: a Lium backup runs restic in a `lium-storage-<operation>` helper container (executor
# storage/restic.py). It is on no rental list and usually starts between the scrape and the second
# look, so its cores landed on the provider. Only the helpers this validator started on the node
# are excused (storage_operations.settle_excused_storage_helper_keys: by exact name while the
# backend has the operation open; files on the node are the provider's to write, so never asked),
# and only up to restic's GOMAXPROCS: a container that merely wears the prefix, or takes a
# helper's name after its operation ended, stays the provider's.
STORAGE_HELPER_EXCUSE_CORES = 8.0
# ...and only while its runner reported within this (it reports every 30 s; Rustam, DAH-6148)
STORAGE_REPORT_MAX_AGE_SECONDS = 10 * 60
STORAGE_REPORT_MAX_FUTURE_SECONDS = 60

# A second look before any money is withheld, the same rule the foreign-GPU twin follows with
# the live card. The scrape's window is about two seconds, and Lium's own housekeeping
# (watchtower pulling an image, autoheal restarting a container) can hold two cores inside it.
# A provider mining another subnet holds them all day, so the second reading keeps him and
# drops the spike. An unreadable second reading withholds nothing.
CPU_RESAMPLE_TIMEOUT_SECONDS = 45
# Linux counts /proc/stat in USER_HZ, 100 everywhere we run.
_JIFFIES_PER_SECOND = 100
# `total idle cores dockerd_jiffies` in one line.
# `cores` counts the kernel's own cpuN lines, not the `cpu.count` the miner advertises: that
# value is the one CpuTruthCheck distrusts, and it only catches over-reporting, so a host
# claiming 8 of its 32 threads would report a quarter of its load (review ask, PR #1245).
# `dockerd_jiffies` is dockerd's and containerd's own CPU: pulling a Lium image is work Lium
# asked for, it belongs to no container row, and a 60 GB pull outlives both samples. Read from
# /proc, not from a cgroup path: the executor container has its own cgroup namespace and cannot
# see the host's. Matched by process name, which a provider can copy, so the subtraction is
# capped like every other forgeable excuse.
_HOST_SAMPLE = (
    r"""awk '/^cpu /{idle=$5+$6; total=0; for(i=2;i<=NF;i++) total+=$i} /^cpu[0-9]/{cores++} """
    r"""END{printf "%d %d %d ", total, idle, cores}' /proc/stat; """
    r"""pgrep -x 'dockerd|containerd' | while read pid; do cat /proc/$pid/stat 2>/dev/null; done """
    r"""| awk '{used+=$14+$15} END{printf "%d\n", used+0}'"""
)
# One command, not three: each extra ssh channel costs ~230 ms of dead time INSIDE the sample
# bracket, and the bracket is what makes the host reading comparable to the container sample.
# `@@@` separates the sections. A docker name holds only [a-zA-Z0-9_.-], so no container can
# carry the marker and cut the output somewhere else.
_SECTION_MARKER = "@@@"
# The chain's exit status is the last command's, so a `docker stats` that dies after printing
# half its rows would look like a clean reading with Lium's containers missing - and their CPU
# would land on the provider. It reports its own failure instead.
_STATS_FAILED_MARKER = "STATS_FAILED"
# Each of the two process snapshots is cut off after this. They are evidence only: a slow one is left
# out, it never uses up CPU_RESAMPLE_TIMEOUT_SECONDS and with it the reading the verdict rests on.
_PROCESS_SNAPSHOT_TIMEOUT_SECONDS = 2
# `pid starttime jiffies name` of every process, then `up` and the host's uptime. The uptime is read
# last, so a snapshot that was cut off has none. The name is /proc's comm, never the command line,
# which can hold a secret; it may contain spaces and brackets.
_PROCESS_SNAPSHOT = (
    f"process_snapshot() {{ timeout {_PROCESS_SNAPSHOT_TIMEOUT_SECONDS} "
    r"""cat /proc/[0-9]*/stat /proc/uptime 2>/dev/null | LC_ALL=C awk '"""
    r"""!/^[0-9]+ \(/{last=$1; next} """
    r"""{last=""; f=$0; sub(/.*\) /, "", f); split(f, v, " "); """
    r"""c=$0; sub(/^[0-9]+ \(/, "", c); sub(/\) [^)]*$/, "", c); print $1, v[20], v[12]+v[13], c} """
    r"""END{if(last!="") print "up", last}'; }"""
)
# `docker stats` reads a sysbox container's own `init.scope` cgroup only, so what a renter runs in Docker
# inside the pod is missing from it. This line carries the sum of all processes of a container, without
# dockerd and containerd: _HOST_SAMPLE counts those already, also the ones inside a pod. Longer than the
# 15 characters a process can name itself with, so no process can write it.
_ALL_PROCESSES = "all processes of the container"
# `cores|container id|name` of the busiest processes between the two snapshots, same-named ones of one
# container added up, and one _ALL_PROCESSES line per container. `self` is the executor's own container
# (our cgroup), no id the host itself.
# mawk has no {64}, so the id pattern is built by doubling. Only the validator knows which rows are
# excused, so the node sends enough of every container: the five it reports and the two docker daemons.
# `tr` keeps it ASCII: a name cut inside a UTF-8 character would fail the decode of the whole output.
_TOP_PROCESSES = (
    r"""{ printf '%s\n' "$before"; process_snapshot; } | """
    f"LC_ALL=C timeout {_PROCESS_SNAPSHOT_TIMEOUT_SECONDS} awk '"
    r"""function cgroup(pid,  f, l, all) {f="/proc/" pid "/cgroup"; all=""; """
    r"""while ((getline l < f) > 0) all=all l "\n"; close(f); return all} """
    r"""BEGIN{id="[0-9a-f]"; for(i=0;i<6;i++) id=id id; own=cgroup("self")} """
    r"""$1=="up"{t[++n]=$2; next} !n{old[$1 " " $2]=$3; next} """
    r"""{d=$3-old[$1 " " $2]; if(d<=0) next; g=cgroup($1); if(g=="") next; """
    r"""c=(g==own) ? "self" : match(g, id) ? substr(g, RSTART, 12) : ""; """
    r"""name=$0; sub(/^[^ ]+ [^ ]+ [^ ]+ /, "", name); used[c "|" name]+=d; """
    f'if(name!="dockerd" && name!="containerd") used[c "|{_ALL_PROCESSES}"]+=d}} '
    r"""END{if(t[2]>t[1]) for(k in used) printf "%.2f|%s\n", used[k]/100/(t[2]-t[1]), k}' """
    r"""| sort -rn | awk -F'|' '++sent[$2]<=8' | head -n 1000 | LC_ALL=C tr -c '\n -~' '?'"""
)
# The process snapshots sit outside the host samples, so they add nothing to the bracket.
CPU_RESAMPLE_COMMAND = (
    f"{_PROCESS_SNAPSHOT}; before=$(process_snapshot); "
    f"{_HOST_SAMPLE}; echo {_SECTION_MARKER}; "
    "{ timeout 30 /usr/bin/docker stats --no-stream "
    "--format '{{.ID}}|{{.Name}}|{{.CPUPerc}}' "
    f"|| echo {_STATS_FAILED_MARKER}; }}; "
    f"echo {_SECTION_MARKER}; {_HOST_SAMPLE}; "
    f"echo {_SECTION_MARKER}; {_TOP_PROCESSES}"
)
TOP_PROVIDER_PROCESSES = 5
_DOCKER_DAEMONS = ("dockerd", "containerd")  # what _HOST_SAMPLE counts as docker's own work


@dataclass(frozen=True)
class ContainerRow:
    """One container as the node reported it, from the scrape or from `docker stats`.

    `cpu_percent` is core-percent (300% = 3 cores) and None when that source carries no CPU
    reading for the container. `digest` is empty on the ssh path, which does not report it.
    """

    container_id: str
    name: str
    digest: str = ""
    cpu_percent: float | None = None

    @property
    def measured_cpu_percent(self) -> float:
        """The reading, or a ValueError that voids the whole CPU signal for this cycle.

        A container the window cannot account for must never be silently treated as idle: its
        cores would land on the provider's bill.
        """
        if self.cpu_percent is None:
            raise ValueError(f"no cpu reading for container {self.name or self.container_id}")
        if not math.isfinite(self.cpu_percent) or self.cpu_percent < 0:
            raise ValueError(f"unusable cpu reading: {self.cpu_percent}")
        return self.cpu_percent


def _is_started_helper(row: ContainerRow, lium_container_keys: set[str]) -> bool:
    return f"{STORAGE_HELPER_KEY_MARK}{row.name}" in lium_container_keys


def lium_rows(rows: list[ContainerRow], lium_container_keys: set[str]) -> list[ContainerRow]:
    """The containers Lium itself put there.

    Matching by both id and name, because the scrape reports full ids and `docker stats`
    reports the first 12 characters.
    """
    lium_short_ids: set[str] = {
        key[:12] for key in lium_container_keys if not key.startswith(STORAGE_HELPER_KEY_MARK)
    }
    return [
        row
        for row in rows
        if row.name in lium_container_keys
        or row.container_id[:12] in lium_short_ids
        or _is_started_helper(row, lium_container_keys)
    ]


def lium_cores(rows: list[ContainerRow], lium_container_keys: set[str]) -> float:
    lium_percent = helper_percent = 0.0
    for row in lium_rows(rows, lium_container_keys):
        if _is_started_helper(row, lium_container_keys):
            # a helper this validator started: excused up to the cap below
            helper_percent += row.measured_cpu_percent
        else:
            lium_percent += row.measured_cpu_percent
    return (lium_percent + min(helper_percent, STORAGE_HELPER_EXCUSE_CORES * 100)) / 100


def provider_cores_outside_lium(
    host_cores: float, rows: list[ContainerRow], lium_container_keys: set[str]
) -> float:
    """The host's cores minus the containers Lium itself put there."""
    # Floor, not round: 1.96 cores must not become 2.0 and cross the limit on its own. The
    # inner round absorbs float noise first, so an exact 1.6 does not floor to 1.5.
    provider_cores = max(0.0, host_cores - lium_cores(rows, lium_container_keys))
    return math.floor(round(provider_cores, 3) * 10) / 10


def with_nested_docker(rows: list[ContainerRow], section: str) -> list[ContainerRow]:
    """The rows, a pod, filler or custom build at the sum of its processes where that is above `docker stats`."""
    percents: dict[str, float] = {}
    for line in section.splitlines():
        raw_cores, _, rest = line.partition("|")
        container_id, _, name = rest.partition("|")
        if name != _ALL_PROCESSES:
            continue
        try:
            percent = float(raw_cores) * 100
        except ValueError:
            continue
        if math.isfinite(percent):
            percents[container_id] = percent
    return [
        replace(row, cpu_percent=max(row.measured_cpu_percent, percents.get(row.container_id[:12], 0.0)))
        if carries_a_rental_prefix(row.name) or row.name.startswith(BUILD_DIND_PREFIX)
        else row
        for row in rows
    ]


def top_provider_processes(
    section: str,
    rows: list[ContainerRow],
    lium_container_keys: set[str],
    executor_id: str,
    dockerd_cores: float,
) -> list[dict[str, object]]:
    """The busiest processes among those the verdict counts: not Lium's containers, and not a storage
    helper or the docker daemons while their load is within its cap. Evidence only: a line that does
    not parse is dropped and never touches the verdict."""
    names = {row.container_id[:12]: row.name for row in rows}
    excused = lium_rows(rows, lium_container_keys)
    helpers = [row for row in excused if _is_started_helper(row, lium_container_keys)]
    if sum(row.measured_cpu_percent for row in helpers) > STORAGE_HELPER_EXCUSE_CORES * 100:
        excused = [row for row in excused if row not in helpers]
    excused_ids = {row.container_id[:12] for row in excused}
    excused_names = _DOCKER_DAEMONS if dockerd_cores <= CLAIMED_EXCUSE_CORES else ()
    top: list[dict[str, object]] = []
    for line in section.splitlines():
        raw_cores, _, rest = line.partition("|")
        container_id, separator, name = rest.partition("|")
        try:
            cores = round(float(raw_cores), 1)
        except ValueError:
            continue
        if container_id == "self":
            container_id = executor_id[:12] or "executor"
        if not separator or container_id in excused_ids or name in (*excused_names, _ALL_PROCESSES):
            continue
        if not 0 < cores < math.inf:
            continue
        container = names.get(container_id, container_id) if container_id else "host"
        top.append({"name": name[:64], "cores": cores, "container": container[:64]})
    return top[:TOP_PROVIDER_PROCESSES]


@dataclass(frozen=True)
class SecondLook:
    """What the ssh reading measured: `provider_cores` is `host_cores` less Lium's containers and
    the excused part of dockerd."""

    provider_cores: float
    host_cores: float
    lium_container_cores: float
    dockerd_cores: float
    top_provider_processes: list[dict[str, object]]


@dataclass(frozen=True)
class ProviderSideLoad:
    """Host consumption outside Lium's docker containers — the provider's own workloads.

    None means that part was not measurable this cycle (scrape input missing or non-numeric).
    """

    # what the ssh reading saw; None while only the scrape has been read
    second_look: SecondLook | None = field(default=None, kw_only=True)
    cpu_cores: float | None
    disk_kb: int | None
    cpu_cores_limit: float

    @property
    def is_measured(self) -> bool:
        return self.cpu_cores is not None or self.disk_kb is not None

    @property
    def is_above_limits(self) -> bool:
        return self.is_cpu_above_limit or self.is_disk_above_limit

    @property
    def is_cpu_above_limit(self) -> bool:
        return (self.cpu_cores or 0.0) >= self.cpu_cores_limit

    @property
    def is_disk_above_limit(self) -> bool:
        return (self.disk_kb or 0) >= PROVIDER_SIDE_DISK_LIMIT_KB

    def to_specs_fields(self) -> dict[str, float | int]:
        # specs travel to the backend as raw JSON, so the boundary needs a plain dict
        fields: dict[str, float | int] = {}
        if self.cpu_cores is not None:
            fields["cpu_cores"] = self.cpu_cores
        if self.disk_kb is not None:
            fields["disk_kb"] = self.disk_kb
        return fields


def docker_containers(specs: dict[str, Any]) -> list[ContainerRow]:
    """The container rows of the scrape, or an empty list when the scrape sent none.

    `specs` is the raw JSON the miner's machine produced, so this is the one place that reads
    its shape; everything above it works on ContainerRow.
    """
    docker_info = specs.get("docker")
    if not isinstance(docker_info, dict):
        return []
    return [
        ContainerRow(
            container_id=str(entry.get("container_id") or ""),
            name=str(entry.get("name") or ""),
            digest=str(entry.get("digest") or ""),
            cpu_percent=(
                float(entry["cpu_percent"]) if entry.get("cpu_percent") is not None else None
            ),
        )
        for entry in docker_info.get("containers") or []
        if isinstance(entry, dict)
    ]


def infra_container_names(specs: dict[str, Any], excused_by_digest: set[str]) -> set[str]:
    """Lium's probes and the rest of the executor stack, matched by name because they carry no
    backend-issued id.

    A name is free to forge, so the whole tier is capped TOGETHER at the gate's own floor: six
    containers wearing our names can never excuse a nine-core miner. The honest case is a link
    probe busy-polling one core beside an idle runner, watchtower, autoheal and postgres. What
    the image digest already excuses is left out of the sum - the executor container runs the
    scrape itself and must not spend the probes' budget.
    """
    infra_rows = [
        row
        for row in docker_containers(specs)
        if row.name.startswith(LIUM_INFRA_CONTAINER_PREFIXES)
        and row.container_id not in excused_by_digest
    ]
    if sum(row.cpu_percent or 0.0 for row in infra_rows) > CLAIMED_EXCUSE_CORES * 100:
        return set()
    return {row.name for row in infra_rows}


async def late_started_containers_the_backend_owns(
    ctx: Context, known_containers: set[str]
) -> set[str]:
    """Rental-named containers the snapshot missed, kept only when the backend still owns them.

    DAH-2757: `rented_data` is read once at cycle start, so a filler or pod started later in the
    same cycle is ours and absent from the allowlist. Its cores are real, so without this the
    gate bills them to the provider. The twin resolves the same race the same way - the name
    alone proves nothing, so the id inside it is confirmed against the backend.
    """
    candidates: list[str] = sorted(
        {
            row.name
            for row in docker_containers(ctx.state.specs or {})
            if carries_a_rental_prefix(row.name) and row.name not in known_containers
        }
    )
    if not candidates:
        return set()
    verdicts = await asyncio.gather(*(the_backend_still_owns(ctx, name) for name in candidates))
    return {name for name, is_ours in zip(candidates, verdicts) if is_ours}


async def lium_containers(ctx: Context) -> set[str] | None:
    """Every container Lium itself put on this host, by name or by id.

    Three grades of evidence, weakest last: the node's fillers and pods as the BACKEND knows
    them (the set the foreign-GPU twin judges by, plus the build named after a pod it reports);
    the executor's own stack, matched by the image digest it runs; and Lium's short-lived infra
    containers, matched by name. A name is forgeable, so that last tier only excuses load - it
    never turns a container into a rental.

    None when the backend sent no truth this cycle: every filler would then read as a foreign
    workload. The twin returns no verdict in that case and so does this gate.
    """
    if ctx.state.rented_data is None:
        return None
    containers: set[str] = lium_workload_containers(ctx)
    # A custom image builds in `lium-dind-build-<pod_id>`, which is on no rental list and burns
    # cores. The pod id keeps the name rename-proof: it has to match a pod the BACKEND reports
    # here, the same rule the orphan sweep removes such a container by.
    rented_executor = rental_of_this_node(ctx)
    if rented_executor:
        containers.update(f"{BUILD_DIND_PREFIX}{pod.pod_id}" for pod in rented_executor.pods)
    specs = ctx.state.specs or {}
    containers.update(await late_started_containers_the_backend_owns(ctx, containers))
    containers.update(await excused_storage_helper_keys(ctx, fresh=False))
    stack_ids: set[str] = executor_stack_container_ids(specs)
    if settings.PROVIDER_SIDE_LOAD_STACK_EXCUSE_CAP_ENABLED and stack_excuse_is_over_its_cap(specs):
        # like the name tier: over the cap the whole tier excuses nothing
        stack_ids = set()
    containers.update(stack_ids)
    containers.update(infra_container_names(specs, stack_ids))
    containers.discard("")
    return containers


def cycle_wave_id(job_batch_id: str | None) -> str | None:
    """The wave to share a records read with: the cycle's own id, or None when the id names no
    single cycle ("Unknown" when the block time could not be read, "pod-watch"), so runs that
    repeat that label never reuse an earlier run's records."""
    try:
        datetime.strptime(job_batch_id or "", JOB_BATCH_ID_FORMAT)
    except ValueError:
        return None
    return job_batch_id


async def excused_storage_helper_keys(ctx: Context, fresh: bool = True) -> set[str]:
    return await settle_excused_storage_helper_keys(
        ctx.services.redis,
        ctx.executor.uuid,
        lambda op: storage_operation_open(ctx, op),
        wave_id=None if fresh else cycle_wave_id(ctx.config.job_batch_id),
    )


async def storage_operation_open(ctx: Context, operation_id: str) -> bool | None:
    """True while the backend has the operation open and its runner reported within
    STORAGE_REPORT_MAX_AGE_SECONDS; False once the backend ended it; None when it did not answer
    or the open operation went quiet (the record stays, nothing is excused this cycle)."""
    try:
        answer = await ctx.services.backend.get_storage_operation_active(operation_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Storage operation %s status unreadable: %s", operation_id, exc)
        return None
    if answer is None or not answer.active:
        return None if answer is None else False
    # a cancel the backend is running stops the helper itself and reports CANCELLED; a dead helper then is not lost
    if answer.status != "CANCEL_REQUESTED" and ctx.runner is not None and await report_exited_detached_helper(
        lambda command: _stdout(ctx, command), ctx.services.redis, operation_id
    ):
        return False
    # the progress token lives on the node, so open alone is not proof the helper still works
    # for Lium: an operation whose runner stopped reporting excuses nothing
    if answer.last_report_at is None:
        return None
    last_report_at = answer.last_report_at
    if last_report_at.tzinfo is None:
        last_report_at = last_report_at.replace(tzinfo=timezone.utc)
    age = (datetime.now(timezone.utc) - last_report_at).total_seconds()
    # a report "from the future" would pass any age check: past a minute of clock skew, no answer
    fresh = -STORAGE_REPORT_MAX_FUTURE_SECONDS <= age <= STORAGE_REPORT_MAX_AGE_SECONDS
    return True if fresh else None


async def _stdout(ctx: Context, command: str) -> str | None:
    result = await ctx.runner.run(command, timeout=CPU_RESAMPLE_TIMEOUT_SECONDS, retryable=False)
    return result.stdout if result.success else None


def executor_stack_container_ids(specs: dict[str, Any]) -> set[str]:
    """Ids of the executor's own stack: `docker.container_id` (the executor, where the scrape
    runs) and at most ONE other container on its image digest (the monitor).

    Any container started from the executor image carries its digest, so a match alone proves
    nothing (DAH-6251). A single match is the monitor; with two or more, none is excused, since
    their scrape-time load cannot say which one is the monitor. The stack's other containers (postgres, autoheal) run other images and
    stay on the provider's side, where their idle load belongs.
    """
    docker_info = specs.get("docker")
    executor_id = (
        str(docker_info.get("container_id") or "") if isinstance(docker_info, dict) else ""
    )
    rows = docker_containers(specs)
    executor_digest = next((row.digest for row in rows if row.container_id == executor_id), "")
    ids: set[str] = {executor_id}
    others = [
        row for row in rows if executor_digest and row.digest == executor_digest and row.container_id != executor_id
    ]
    # two or more matches cannot tell the monitor from a burner on the same image: excuse none
    if len(others) == 1:
        ids.add(others[0].container_id)
    # an empty id is "the scrape did not say", never a container to excuse
    ids.discard("")
    return ids


def executor_stack_excuse(specs: dict[str, Any]) -> tuple[int, float]:
    """How many containers the executor's stack excuses (at most two), and the cores they held in
    the scrape window."""
    stack_ids = executor_stack_container_ids(specs)
    rows = [row for row in docker_containers(specs) if row.container_id in stack_ids]
    return len(rows), round(sum(row.cpu_percent or 0.0 for row in rows) / 100, 2)


def executor_monitor_cores(specs: dict[str, Any]) -> float:
    """Cores of the stack's second container (the monitor), recorded to size its own cap."""
    docker_info = specs.get("docker")
    executor_id = docker_info.get("container_id") if isinstance(docker_info, dict) else None
    monitor_ids = executor_stack_container_ids(specs) - {executor_id}
    rows = [row for row in docker_containers(specs) if row.container_id in monitor_ids]
    return round(sum(row.cpu_percent or 0.0 for row in rows) / 100, 2)


def stack_excuse_is_over_its_cap(specs: dict[str, Any]) -> bool:
    return executor_stack_excuse(specs)[1] > settings.PROVIDER_SIDE_LOAD_STACK_EXCUSE_CORES


def compute_provider_side_load(
    specs: dict[str, Any], core_count: int | None, lium_container_keys: set[str] | None
) -> ProviderSideLoad:
    """CPU: host utilization over the `docker stats` window (docker.host_cpu_percent, 0-100
    across all cores) minus the core-percents of LIUM's containers only, in cores. A container
    Lium did not put there is the provider's own workload and stays in the total - subtracting
    it would let the provider mine another subnet with `docker run` and read as idle. Disk:
    hard_disk.data_root_used minus data_root_docker_used (the docker breakdown on data-root's filesystem;
    older scrapes: used minus images+containers+volumes, DAH-2514), in kB —
    includes the OS baseline, so thresholds must leave room for it.

    Each part needs all its inputs present, numeric and well-shaped, else stays None — never
    a guess (every malformed shape lands in the except, so bad specs can never abort the
    validation pipeline). The CPU part additionally requires EVERY listed container to carry a
    cpu_percent: a partial `docker stats` result would silently attribute the missing
    containers' CPU to the provider.
    """
    cpu_cores: float | None = None
    disk_kb: int | None = None

    try:
        docker_info = specs.get("docker") or {}
        rows = docker_containers(specs)
        host_percent = float(docker_info.get("host_cpu_percent"))
        readable = math.isfinite(host_percent) and host_percent >= 0
        if core_count and lium_container_keys is not None and rows and readable:
            cpu_cores = provider_cores_outside_lium(
                host_percent / 100 * core_count, rows, lium_container_keys
            )
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        pass

    try:
        hard_disk = specs.get("hard_disk") or {}
        if "data_root_docker_used" in hard_disk:
            # data-root's own used kB less only the docker bytes on that filesystem (a split store holds the rest)
            used_kb = int(hard_disk.get("data_root_used"))
            docker_parts_kb = [int(hard_disk.get("data_root_docker_used"))]
        else:
            used_kb = int(hard_disk.get("used"))
            docker_parts_kb = [int(hard_disk.get(key)) for key in ("images", "containers", "volumes")]
        if used_kb >= 0 and all(part_kb >= 0 for part_kb in docker_parts_kb):
            disk_kb = max(0, used_kb - sum(docker_parts_kb))
    except (TypeError, ValueError, AttributeError, OverflowError):
        pass

    cpu_cores_limit = max(
        PROVIDER_SIDE_CPU_CORES_LIMIT, PROVIDER_SIDE_CPU_SHARE_LIMIT * (core_count or 0)
    )
    return ProviderSideLoad(cpu_cores=cpu_cores, disk_kb=disk_kb, cpu_cores_limit=cpu_cores_limit)


def lium_named_cores_outside_snapshot(
    specs: dict[str, Any], lium_container_keys: set[str] | None
) -> float | None:
    """CPU of containers that carry one of our prefixes but are absent from the allowlist.

    The backend can start a filler or a pod AFTER this cycle's rented_data snapshot. That
    container is ours, yet it reads as the provider's workload. It still counts against the
    provider - a name is not proof, and the twin gate refuses the same shortcut - but it is
    reported on its own, so the shadow week measures how often the race happens.
    """
    if lium_container_keys is None:
        return None
    try:
        cores = sum(
            row.cpu_percent or 0.0
            for row in docker_containers(specs)
            if carries_a_rental_prefix(row.name) and row.name not in lium_container_keys
        )
    except (TypeError, ValueError, AttributeError, OverflowError):
        return None
    return round(cores / 100, 1)


def parse_second_look(
    stdout: str, lium_container_keys: set[str], executor_id: str = ""
) -> SecondLook | None:
    """The second reading, or None if it is not readable.

    Host busy time comes from the /proc/stat jiffies taken on either side of `docker stats`, so
    both cover the same seconds - the pairing the whole subtraction rests on. Out of that come
    the containers Lium runs and dockerd's own work, and what is left is the provider's.
    The process section comes last and is optional: without it the reading still stands.
    """
    try:
        sample_before, container_rows, sample_after, *processes = stdout.split(_SECTION_MARKER, 3)
        first_total, first_idle, _, first_dockerd = (int(part) for part in sample_before.split())
        last_total, last_idle, kernel_cores, last_dockerd = (
            int(part) for part in sample_after.split()
        )
        total_delta = last_total - first_total
        rows = container_rows.strip().splitlines()
        if any(_STATS_FAILED_MARKER in row for row in rows):
            return None
        # Every host runs at least the executor's own container, so no rows means docker did not
        # answer. Reading that as "Lium runs nothing here" would charge the whole host to the
        # provider.
        if total_delta <= 0 or kernel_cores <= 0 or not rows:
            return None
        stats_rows: list[ContainerRow] = []
        for line in rows:
            short_id, name, raw_percent = (part.strip() for part in line.split("|"))
            stats_rows.append(
                ContainerRow(
                    container_id=short_id, name=name, cpu_percent=float(raw_percent.rstrip("%"))
                )
            )
        stats_rows = with_nested_docker(stats_rows, "".join(processes))
    except (TypeError, ValueError, OverflowError):
        return None
    window_seconds = total_delta / (_JIFFIES_PER_SECOND * kernel_cores)
    dockerd_cores = (last_dockerd - first_dockerd) / _JIFFIES_PER_SECOND / window_seconds
    # `dockerd` is a process name anyone can copy, so its excuse is capped like the name tier
    excused_dockerd_cores = min(max(0.0, dockerd_cores), CLAIMED_EXCUSE_CORES)
    host_cores = (total_delta - (last_idle - first_idle)) / total_delta * kernel_cores
    return SecondLook(
        provider_cores=provider_cores_outside_lium(
            host_cores - excused_dockerd_cores, stats_rows, lium_container_keys
        ),
        host_cores=round(host_cores, 1),
        lium_container_cores=round(lium_cores(stats_rows, lium_container_keys), 1),
        dockerd_cores=round(dockerd_cores, 1),
        top_provider_processes=top_provider_processes(
            "".join(processes), stats_rows, lium_container_keys, executor_id, dockerd_cores
        ),
    )


class ProviderSideLoadCheck:
    """Judge a machine by what its OWNER takes from it, not only by what Lium runs on it.

    DAH-2734 is the CPU/disk twin of the foreign-GPU gate (DAH-2735): a provider who mines
    another subnet on a listed machine (SN13/Data Universe: 9 of 32 threads, 1.5 TB, GPU
    untouched) sells capacity he is already using himself. The GPU gate cannot see him,
    because he never touches the card.

    The verdict comes from the specs the scrape already collects: host CPU minus every Lium
    container's CPU, and disk used minus the docker breakdown. Above the floors an idle node is
    judged; beside a Lium pod or filler the reading is logged only, since it carries Lium's own
    load. A workload the provider runs all day shows on the idle cycles.

    Shadow by default like every other money-withholding gate: without
    PROVIDER_SIDE_LOAD_ENFORCEMENT_ENABLED the verdict is logged, not scored. An inability to
    measure never withholds money — a missing or malformed signal passes silently.
    """

    check_id = "host.validate.provider_side_load"
    fatal = False

    async def _take_second_look(
        self, ctx: Context, lium_container_keys: set[str] | None
    ) -> SecondLook | None:
        """Read the load once more over ssh. None on anything unreadable, which withholds nothing.

        Through `ctx.runner`, like the twin gate's second look at the card: the runner owns the
        timeout, the failure and the timing log.
        """
        if lium_container_keys is None or ctx.runner is None:
            return None
        result = await ctx.runner.run(
            CPU_RESAMPLE_COMMAND, timeout=CPU_RESAMPLE_TIMEOUT_SECONDS, retryable=False
        )
        if not result.success:
            return None
        docker_info = (ctx.state.specs or {}).get("docker")
        executor_id = docker_info.get("container_id") if isinstance(docker_info, dict) else None
        return parse_second_look(result.stdout, lium_container_keys, str(executor_id or ""))

    def _what_we_saw(
        self,
        ctx: Context,
        provider_side_load: ProviderSideLoad,
        lium_container_keys: set[str] | None,
    ) -> dict[str, object]:
        """The event payload: the readings, the floors they were judged against, the race metric
        the shadow week needs, and what held the CPU during the second look."""
        # Same rented-status pattern as port_count.py / sysbox_required.py.
        rented_data = ctx.state.rented_data
        rented_executor = rented_data.executors.get(ctx.executor.uuid) if rented_data else None
        is_rented: bool = rented_executor is not None and len(rented_executor.pods) > 0
        second_look = provider_side_load.second_look
        stack_containers, stack_cores = executor_stack_excuse(ctx.state.specs or {})
        if stack_excuse_is_over_its_cap(ctx.state.specs or {}):
            logger.warning(
                _m(
                    "PROVIDER_SIDE_LOAD_STACK_EXCUSE_HIGH",
                    extra=get_extra_info(
                        {
                            **ctx.default_extra,
                            "executor_stack_containers": stack_containers,
                            "executor_stack_cores": stack_cores,
                            "capped": settings.PROVIDER_SIDE_LOAD_STACK_EXCUSE_CAP_ENABLED,
                        }
                    ),
                )
            )
        return {
            "executor_stack_containers": stack_containers,
            "executor_stack_cores": stack_cores,
            "executor_monitor_cores": executor_monitor_cores(ctx.state.specs or {}),
            "executor_uuid": ctx.executor.uuid,
            "provider_cpu_cores": provider_side_load.cpu_cores,
            "provider_disk_gb": (
                round(provider_side_load.disk_kb / (1024 * 1024), 1)
                if provider_side_load.disk_kb is not None
                else None
            ),
            "cpu_cores_limit": provider_side_load.cpu_cores_limit,
            "disk_gb_limit": PROVIDER_SIDE_DISK_LIMIT_KB // (1024 * 1024),
            "is_rented": is_rented,
            "lium_named_outside_snapshot_cores": lium_named_cores_outside_snapshot(
                ctx.state.specs or {}, lium_container_keys
            ),
            **(
                {
                    "host_cores": second_look.host_cores,
                    "lium_container_cores": second_look.lium_container_cores,
                    "dockerd_cores": second_look.dockerd_cores,
                    "top_provider_processes": second_look.top_provider_processes,
                }
                if second_look
                else {}
            ),
        }

    async def measure_provider_side_load(
        self, ctx: Context, lium_container_keys: set[str] | None
    ) -> ProviderSideLoad:
        """The scrape's reading, confirmed over ssh whenever it is high enough to cost money."""
        core_count: int | None = advertised_cpu_count(ctx)
        measured = compute_provider_side_load(
            ctx.state.specs or {}, core_count, lium_container_keys
        )
        if not measured.is_cpu_above_limit:
            return measured
        if lium_container_keys is not None:
            # the second look trusts only a fresh read of the helpers: a backup that started since
            # the first read is excused, one the backend ended since is not
            lium_container_keys = {
                key for key in lium_container_keys if not key.startswith(STORAGE_HELPER_KEY_MARK)
            } | await excused_storage_helper_keys(ctx)
        second_look = await self._take_second_look(ctx, lium_container_keys)
        return replace(
            measured,
            cpu_cores=second_look.provider_cores if second_look else None,
            second_look=second_look,
        )

    @staticmethod
    def _is_cpu_verdict_scored(
        ctx: Context, provider_side_load: ProviderSideLoad, lium_container_keys: set[str] | None
    ) -> bool:
        """Only the CPU half withholds money. A high disk figure is reported and never scored:
        it is read once, with no second look, and every docker category nobody enumerated
        (loopback volumes, json logs, BuildCache so far) lands in it and would zero an honest
        node. The shadow week measures the disk numbers before that half is armed.
        Beside a Lium pod or filler the host reading carries Lium's own load; a rental-named key of
        `lium_containers` is one the backend reported or confirmed after the cycle's snapshot."""
        late_workloads: set[str] = {
            key for key in lium_container_keys or () if carries_a_rental_prefix(key)
        }
        return provider_side_load.is_cpu_above_limit and not (
            lium_workload_containers(ctx) | late_workloads
        )

    async def run(self, ctx: Context) -> CheckResult:
        lium_container_keys = await lium_containers(ctx)
        provider_side_load = await self.measure_provider_side_load(ctx, lium_container_keys)
        if not provider_side_load.is_measured:
            event = render_message(
                Msg.NOT_MEASURABLE,
                ctx=ctx,
                check_id=self.check_id,
                what={"executor_uuid": ctx.executor.uuid},
            )
            return CheckResult(passed=True, event=event)

        updated_state = replace(
            ctx.state,
            specs={**ctx.state.specs, "provider_side_load": provider_side_load.to_specs_fields()},
        )
        updates: dict[str, object] = {"state": updated_state}

        what = self._what_we_saw(ctx, provider_side_load, lium_container_keys)
        if not provider_side_load.is_above_limits:
            event = render_message(Msg.LOAD_OK, ctx=ctx, check_id=self.check_id, what=what)
            return CheckResult(passed=True, event=event, updates=updates)

        is_cpu_verdict_scored = self._is_cpu_verdict_scored(ctx, provider_side_load, lium_container_keys)
        enforce: bool = settings.PROVIDER_SIDE_LOAD_ENFORCEMENT_ENABLED and is_cpu_verdict_scored
        if enforce:
            impact = None
        elif not provider_side_load.is_cpu_above_limit:
            impact = "Disk is observed only: score was NOT changed"
        elif not is_cpu_verdict_scored:
            impact = "Observed only beside a Lium workload: score was NOT changed"
        else:
            impact = "Shadow observation only: score was NOT changed"
        event = render_message(
            Msg.LOAD_ABOVE_LIMIT,
            ctx=ctx,
            check_id=self.check_id,
            severity=None if enforce else "warning",
            impact=impact,
            what=what,
        )
        # The check is non-fatal, so passed=False alone changes nothing: the verdict travels as
        # a context flag that calculate_scores gates on, like the CPU-truth one.
        if enforce:
            updates["provider_side_load_passed"] = False
        return CheckResult(passed=not enforce, event=event, updates=updates)
