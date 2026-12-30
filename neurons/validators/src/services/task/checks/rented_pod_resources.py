from __future__ import annotations

import json
import math
import shlex
from dataclasses import asdict, dataclass, replace

import asyncssh
from services.const import RENTAL_CPU_COUNT_LABEL, RENTAL_MEMORY_GB_LABEL

from core.config import settings
from services.gpu_spec_table import UNIFIED_MEMORY_GPU_MODELS
from services.host_memory_guard import apply_host_memory_guard, host_ram_reserve_kib
from services.rental_docker_sdk import RENTAL_CREATE_TOKEN_LABEL

from ..messages import RentedPodResourcesMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .cpu_truth import _count_cpu_list, advertised_cpu_count
from .rented_gpu_drop import POD_STATUS_RUNNING

READ_TIMEOUT_SECONDS = 30
_INSPECT_FORMAT = (
    '{"name":{{json .Name}},"cpuset":{{json .HostConfig.CpusetCpus}},'
    '"nano":{{json .HostConfig.NanoCpus}},"quota":{{json .HostConfig.CpuQuota}},'
    '"period":{{json .HostConfig.CpuPeriod}},"oom":{{json .HostConfig.OomScoreAdj}},'
    '"pid":{{json .State.Pid}},"labels":{{json .Config.Labels}},"memory":{{json .HostConfig.Memory}},'
    '"memswap":{{json .HostConfig.MemorySwap}}}'
)
# The failing findings; oom_priority_raised is recorded only, a root renter can raise it themselves.
SCORED_FINDINGS = ("cpuset_pinned", "cpu_quota_reduced")
# Fails the check only with RENTED_POD_MEMORY_SCORE_ENABLED; otherwise recorded only.
MEMORY_FINDING = "memory_reduced"
# A rental created with no swap whose cgroup chain allows swap (the host raised it after create).
# Fails the check only with RENTED_POD_SWAP_SCORE_ENABLED; otherwise recorded only.
SWAP_FINDING = "swap_allowed"
# A host fault the renter cannot fix; reported with its own warning, never scored.
PROC_FUSE_FINDING = "proc_fuse_disconnected"

# Owner (19 Oct): a host may keep a little CPU back, but the rental must keep at least this share of
# its advertised cores, in both the cpuset and the CPU quota.
MIN_RENTAL_CPU_SHARE = 0.95
# the same share of the --memory deployed must stay reachable: the limit, every memory.max above the pod, and the RAM
# of the NUMA nodes its cpuset.mems allows (a host pinning a whole-host pod to one node cuts its RAM to that node's)
MIN_RENTAL_MEMORY_SHARE = 0.95
_DEFAULT_CPU_PERIOD_US = 100_000
# Per init PID: oom_score_adj, then (cgroup v2) the effective cpuset and every cpu.max from the pod's
# cgroup up to the root, so a host that writes the cgroup directly (not via docker update) is seen too.
# The pod's cgroup is the container's own (the first path part with a 64-hex container id), never one below it:
# a Sysbox renter owns those and can move its init into a child with any limit. No id in the path: no memory read.
# After the sysbox-fs flag: the effective cpuset.mems, every memory.max up to the root, the host's per-node MemTotal,
# and every memory.swap.max on the path (the pod can swap only when every level allows it: one 0 on the path stops swap).
# Then 1 when the host's newest sysbox-fs is gone or younger than the pod's init (it died or restarted under the pod;
# the newest, as an old one left running beside a restarted one would read as older than the pod),
# and last the error of one read of the pod's own /proc/sys, which a dead sysbox-fs FUSE mount answers with
# "Transport endpoint is not connected" while the container keeps running. Only both together are a host fault:
# a renter can stack and kill their own FUSE mount on /proc/sys, but cannot restart the host's sysbox-fs.
_INIT_READ_SCRIPT = (
    "se=$(ps -o etimes= -p \"$(pgrep -xn sysbox-fs)\" 2>/dev/null | tr -d ' '); "
    # the script runs in the executor container: the host's binary is seen through PID 1's root
    "sb=$([ -x /proc/1/root/usr/bin/sysbox-fs ] && echo 1); "
    # the host's NUMA nodes and their MemTotal (kB): "<node>:<kB>,..."
    "nd=$(for n in /sys/devices/system/node/node[0-9]*; do "
    "printf '%s:%s,' \"${{n##*node}}\" \"$(awk '/MemTotal/{{print $4}}' \"$n/meminfo\" 2>/dev/null)\"; done); "
    "for p in {pids}; do "
    "o=$(cat /proc/$p/oom_score_adj 2>/dev/null); cs=; cm=; ms=; mm=; sw=; "
    "g=$(awk -F: '$1==\"0\"{{print $3}}' /proc/$p/cgroup 2>/dev/null); "
    "g=$(printf %s \"$g\" | sed -E 's#([0-9a-f]{{64}}[^/]*)/.*#\\1#'); "
    "h=$(printf %s \"$g\" | grep -cE '[0-9a-f]{{64}}'); "
    'if [ -n "$g" ] && [ -f /sys/fs/cgroup/cgroup.controllers ]; then '
    'd="/sys/fs/cgroup$g"; cs=$(cat "$d/cpuset.cpus.effective" 2>/dev/null); '
    'ms=$(cat "$d/cpuset.mems.effective" 2>/dev/null); '
    'while [ "$d" != /sys/fs/cgroup ] && [ -n "$d" ]; do '
    'm=$(cat "$d/cpu.max" 2>/dev/null) && cm="$cm;$m"; '
    'x=$(cat "$d/memory.max" 2>/dev/null) && mm="$mm;$x"; '
    's=$(cat "$d/memory.swap.max" 2>/dev/null) && sw="$sw;$s"; d="${{d%/*}}"; done; fi; '
    '[ "$h" = 1 ] || ms= mm=; '
    "pe=$(ps -o etimes= -p $p 2>/dev/null | tr -d ' '); fr=0; "
    'if [ -n "$se" ]; then [ -n "$pe" ] && [ "$se" -lt "$pe" ] && fr=1; elif [ -n "$sb" ]; then fr=1; fi; '
    "pf=$(cat /proc/$p/root/proc/sys/kernel/hostname 2>&1 >/dev/null | head -c 200); "
    'echo "$p|$o|$cs|$cm|$fr|$ms|$mm|$nd|$sw|$pf"; done'
)


@dataclass(frozen=True)
class InspectedPod:
    """What `docker inspect` recorded for one rented container, plus its init PID's live reads."""

    name: str
    cpuset: str
    nano_cpus: int
    cpu_quota: int
    cpu_period: int
    oom_score_adj_deployed: int | None
    pid: int
    labels: dict
    memory_bytes: int = 0  # HostConfig.Memory, 0 = no limit
    init_oom_score_adj: int | None = None
    cgroup_cpuset: str = ""
    cgroup_quota_cpus: float | None = None
    proc_fuse_disconnected: bool = False
    memory_swap: int = 0  # HostConfig.MemorySwap in bytes
    cgroup_memory_max: int | None = None
    numa_memory: int | None = None
    swap_max_chain: str = ""


@dataclass(frozen=True)
class InitReading:
    oom_score_adj: int | None
    cgroup_cpuset: str
    cgroup_quota_cpus: float | None
    proc_fuse_disconnected: bool = False
    # the pod's /proc/sys read gave an answer: no error, or "not connected" (a host fault only if sysbox-fs restarted
    # under the pod). Any other error, or no read, is no verdict on the pod
    proc_sys_answered: bool = False
    # the tightest memory.max on the pod's cgroup path, and the RAM of the NUMA nodes its cpuset.mems allows (bytes)
    cgroup_memory_max: int | None = None
    numa_memory: int | None = None
    swap_max_chain: str = ""


@dataclass(frozen=True)
class PodVerdict:
    container: str
    cpuset: str
    cpuset_cpus: int | None
    nano_cpus: int
    cpu_quota: int
    cpu_period: int
    quota_cpus: float | None
    cgroup_cpuset_cpus: int | None
    cgroup_quota_cpus: float | None
    deployed_cpus: int | None
    min_cpus: float | None
    oom_score_adj_deployed: int | None
    oom_score_adj_init: int | None
    findings: list[str]
    deployed_memory_gb: int | None = None
    reachable_memory_gb: float | None = None
    swap_max_chain: str = ""


def _rented_pods(ctx: Context) -> list:
    rented_data = ctx.state.rented_data
    rented_executor = rented_data.executors.get(ctx.executor.uuid) if rented_data else None
    if rented_executor is None or rented_executor.miner_hotkey != ctx.miner_hotkey:
        return []
    return rented_executor.pods


def running_rented_container_names(ctx: Context, statuses=(None, POD_STATUS_RUNNING)) -> list[str]:
    """Container names of this executor's rented pods in `statuses` (running), per the backend's rented list."""
    return [pod.docker_container_name for pod in _rented_pods(ctx) if pod.status in statuses]


def pod_verdict_updates(ctx: Context, codes_by_container: dict[str, list[str]]) -> dict:
    """The CheckResult updates adding this check's verdict on each pod it judged to ContextState.rented_pod_faults:
    the host-side fault codes it found ([] = clean). Another check's codes on the same pod are kept."""
    pod_ids = {pod.docker_container_name: pod.pod_id for pod in _rented_pods(ctx)}
    faults = dict(ctx.state.rented_pod_faults or {})
    for container, codes in codes_by_container.items():
        pod_id = pod_ids.get(container)
        if pod_id is not None:
            faults[pod_id] = sorted({*faults.get(pod_id, []), *codes})
    return {"state": replace(ctx.state, rented_pod_faults=faults)} if faults else {}


HOST_RAM_TAKEN_UPDATES = {"rented_pod_resources_passed": False, "rented_pod_host_ram_taken": True}


@dataclass(frozen=True)
class HostRamReading:
    total_kb: int
    outside_pods_kb: int
    pods_limit_kb: int
    left_kb: int  # host RAM minus the rented pods' memory limits
    allowed_kb: int  # the larger of left_kb and the documented host reserve, plus that reserve again as the margin
    over_allowed: bool


def host_ram_outside_pods(specs: dict | None, pods: list[InspectedPod]) -> HostRamReading | None:
    """The host memory outside the pod_/filler_ containers, judged against what the host may use: the documented
    reserve, or the host RAM the rented pods' memory limits leave when that is more (on a partial rental the unrented
    share is room the host may use). An old pod's limit of nearly the whole host does not shrink the reserve. The
    margin is the reserve once more: a host a few GiB over is no finding. Only the kernel's unreclaimable figure
    (liumd) is judged: the scrape's other figures count reclaimable kernel memory and the ZFS ARC. None (never a
    verdict) when that figure or total is missing or not a number, no pod was read, a pod has no memory limit, or the
    GPU uses the host's RAM (GB10): the driver may not charge that memory to the pod, so the renter's own GPU memory
    reads as the host's.
    """
    gpus = ((specs or {}).get("gpu") or {}).get("details") or []
    if any(gpu.get("name") in UNIFIED_MEMORY_GPU_MODELS for gpu in gpus):
        return None
    memory = (specs or {}).get("host_memory")
    if not isinstance(memory, dict) or not pods or any(p.memory_bytes <= 0 for p in pods):
        return None
    total = memory.get("mem_total_kb")
    outside = memory.get("outside_workloads_unreclaimable_kb")
    if type(total) is not int or type(outside) is not int or total <= 0:
        return None
    limit = sum(p.memory_bytes for p in pods) // 1024
    reserve = int(host_ram_reserve_kib(total))
    allowed = max(total - limit, reserve) + reserve
    return HostRamReading(total, outside, limit, total - limit, allowed, outside > allowed)


class RentedPodResourcesCheck:
    """Read each running rented pod's HostConfig and its init PID's oom_score_adj and effective cgroup
    cpuset/cpu.max, and flag a host that cut the renter below MIN_RENTAL_CPU_SHARE of its advertised
    cores (cpuset or quota), or its reachable memory below MIN_RENTAL_MEMORY_SHARE of the memory it was created
    with (RENTAL_MEMORY_GB_LABEL), by `docker update` or by writing the cgroup directly, and a host whose memory
    outside the Lium containers is far above its reserve (see host_ram_outside_pods; the renter's RAM is not
    there; scored only with HOST_RAM_TAKEN_SCORE_ENABLED, logged otherwise).

    The validator never sets a cpuset and records the --cpus it deployed in an immutable label
    (RENTAL_CPU_COUNT_LABEL). Non-fatal: a cpuset/quota finding fails the check and zeroes the score.
    Never fails on an inability to measure.
    """

    check_id = "host.validate.rented_pod_resources"
    replays_after_session_drop = True
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        if not settings.RENTED_POD_RESOURCES_CHECK_ENABLED:
            return CheckResult(
                passed=True, event=render_message(Msg.SKIPPED, ctx=ctx, check_id=self.check_id)
            )

        names = running_rented_container_names(ctx)
        if not names:
            return CheckResult(
                passed=True, event=render_message(Msg.NOT_RENTED, ctx=ctx, check_id=self.check_id)
            )

        # a rebooted host loses MemoryMin (DAH-6379); a DRY_RUN validator must not write it on hosts
        memory_guard = (
            {"set": [], "failed": []}
            if settings.DRY_RUN
            else await apply_host_memory_guard(ctx.ssh, {"executor_uuid": ctx.executor.uuid})
        )
        try:
            pods = await self._inspect(ctx.ssh, names)
            init_reads_by_pid = await self._read_init(ctx.ssh, [p.pid for p in pods])
        except (asyncssh.Error, OSError) as exc:
            pods, reason, details = [], "ssh transport error", {"error": repr(exc)}
        else:
            reason, details = "no rented container readable", {"pods": names}
        if not pods:
            return self._unknown(ctx, reason=reason, details=details)

        # every rented pod's limit is needed: one missing would leave more room than the host really has
        host_ram = host_ram_outside_pods(ctx.state.specs, pods if len(pods) == len(names) else [])
        host_cpus = advertised_cpu_count(ctx)
        outcomes = [
            judge_pod(_with_init(pod, init_reads_by_pid.get(pod.pid)), host_cpus) for pod in pods
        ]
        # a pod is judged only when its /proc/sys read gave an answer: a failed read says nothing, so it must not send
        # [] and let the backend clear an earlier fault
        read_names = {pod.name for pod in pods if (r := init_reads_by_pid.get(pod.pid)) and r.proc_sys_answered}
        verdicts = pod_verdict_updates(
            ctx,
            {
                o.container: [Msg.PROC_FUSE_DISCONNECTED.reason] if PROC_FUSE_FINDING in o.findings else []
                for o in outcomes
                if o.container in read_names
            },
        )
        what = {
            "executor_uuid": ctx.executor.uuid,
            "pods": [asdict(o) for o in outcomes],
            "memory_guard": {"set": len(memory_guard["set"]), "failed": memory_guard["failed"]},
            "host_ram": asdict(host_ram) if host_ram else None,
        }
        found = {f for o in outcomes for f in o.findings}
        scored = SCORED_FINDINGS + ((MEMORY_FINDING,) if settings.RENTED_POD_MEMORY_SCORE_ENABLED else ())
        if found.intersection(scored):
            event = render_message(Msg.RESOURCES_REDUCED, ctx=ctx, check_id=self.check_id, what=what)
            return CheckResult(
                passed=False, event=event, updates={"rented_pod_resources_passed": False, **verdicts}
            )
        swap_allowed = any(SWAP_FINDING in o.findings for o in outcomes)
        if swap_allowed and settings.RENTED_POD_SWAP_SCORE_ENABLED:
            event = render_message(Msg.SWAP_ALLOWED, ctx=ctx, check_id=self.check_id, what=what)
            return CheckResult(
                passed=False, event=event, updates={"rented_pod_resources_passed": False, **verdicts}
            )
        # log-only until HOST_RAM_TAKEN_SCORE_ENABLED: the reading rides in what_we_saw for a node count first
        if host_ram and host_ram.over_allowed and settings.HOST_RAM_TAKEN_SCORE_ENABLED:
            event = render_message(Msg.HOST_RAM_TAKEN, ctx=ctx, check_id=self.check_id, what=what)
            return CheckResult(passed=False, event=event, updates={**HOST_RAM_TAKEN_UPDATES, **verdicts})
        if any(PROC_FUSE_FINDING in o.findings for o in outcomes):
            event = render_message(
                Msg.PROC_FUSE_DISCONNECTED, ctx=ctx, check_id=self.check_id, what=what
            )
            return CheckResult(passed=True, event=event, updates=verdicts)
        if MEMORY_FINDING in found:
            event = render_message(Msg.MEMORY_REDUCED_RECORDED, ctx=ctx, check_id=self.check_id, what=what)
            return CheckResult(passed=True, event=event, updates=verdicts)
        if swap_allowed:
            event = render_message(Msg.SWAP_ALLOWED_RECORDED, ctx=ctx, check_id=self.check_id, what=what)
            return CheckResult(passed=True, event=event, updates=verdicts)

        event = render_message(Msg.RESOURCES_OK, ctx=ctx, check_id=self.check_id, what=what)
        return CheckResult(passed=True, event=event, updates=verdicts)

    async def _inspect(self, ssh, names: list[str]) -> list[InspectedPod]:
        # docker inspect exits 1 when one name is missing but still prints the others
        res = await ssh.run(
            f"/usr/bin/docker inspect --format {shlex.quote(_INSPECT_FORMAT)} "
            + " ".join(shlex.quote(n) for n in names),
            timeout=READ_TIMEOUT_SECONDS,
        )
        pods = []
        for line in (getattr(res, "stdout", "") or "").splitlines():
            try:
                pod = json.loads(line)
            except ValueError:
                continue
            if isinstance(pod, dict) and isinstance(pod.get("pid"), int):
                pods.append(_inspected(pod))
        return pods

    async def _read_init(self, ssh, pids: list[int]) -> dict[int, InitReading]:
        pids = [p for p in pids if p > 0]
        if not pids:
            return {}
        res = await ssh.run(
            _INIT_READ_SCRIPT.format(pids=" ".join(map(str, pids))), timeout=READ_TIMEOUT_SECONDS
        )
        reads = {}
        for line in (getattr(res, "stdout", "") or "").splitlines():
            parts = line.strip().split("|", 9)
            if len(parts) < 4 or not parts[0].isdigit():
                continue
            oom = int(parts[1]) if parts[1].lstrip("-").isdigit() else None
            whole = len(parts) == 10
            fuse_dead = whole and parts[4] == "1" and "not connected" in parts[9]
            reads[int(parts[0])] = InitReading(
                oom, parts[2].strip(), _cpu_max_cpus(parts[3]), fuse_dead,
                whole and (not parts[9].strip() or "not connected" in parts[9]),
                cgroup_memory_max=_memory_max(parts[6]) if whole else None,
                numa_memory=_numa_memory(parts[5], parts[7]) if whole else None,
                swap_max_chain=parts[8] if whole else "",
            )
        return reads

    def _unknown(self, ctx: Context, *, reason: str, details: dict | None = None) -> CheckResult:
        event = render_message(
            Msg.RESOURCES_UNKNOWN,
            ctx=ctx,
            check_id=self.check_id,
            what={"executor_uuid": ctx.executor.uuid, "reason": reason, **(details or {})},
        )
        return CheckResult(passed=True, event=event)


def _int(value) -> int | None:
    return value if isinstance(value, int) else None


def _inspected(raw: dict) -> InspectedPod:
    period = _int(raw.get("period")) or 0
    return InspectedPod(
        name=str(raw.get("name") or "").lstrip("/"),
        cpuset=raw.get("cpuset") or "",
        nano_cpus=_int(raw.get("nano")) or 0,
        cpu_quota=_int(raw.get("quota")) or 0,
        cpu_period=period if period > 0 else 0,
        oom_score_adj_deployed=_int(raw.get("oom")),
        pid=raw["pid"],
        labels=raw.get("labels") or {},
        memory_bytes=_int(raw.get("memory")) or 0,
        memory_swap=_int(raw.get("memswap")) or 0,
    )


def _with_init(pod: InspectedPod, read: InitReading | None) -> InspectedPod:
    if read is None:
        return pod
    return InspectedPod(
        **{
            **asdict(pod),
            "init_oom_score_adj": read.oom_score_adj,
            "cgroup_cpuset": read.cgroup_cpuset,
            "cgroup_quota_cpus": read.cgroup_quota_cpus,
            "proc_fuse_disconnected": read.proc_fuse_disconnected,
            "cgroup_memory_max": read.cgroup_memory_max,
            "numa_memory": read.numa_memory,
            "swap_max_chain": read.swap_max_chain,
        }
    )


def _swap_allowed(chain: str) -> bool:
    """Every readable memory.swap.max on the pod's cgroup path above 0 ("max" or a byte count): the kernel stops swap at
    the first level that is 0, so one 0 anywhere on the path keeps the pod off swap. Unreadable levels are skipped."""
    levels = [e for e in (x.strip() for x in chain.split(";")) if e == "max" or e.isdigit()]
    return bool(levels) and all(e == "max" or int(e) > 0 for e in levels)


def _cpu_max_cpus(chain: str) -> float | None:
    """The tightest `cpu.max` ("<quota> <period>" or "max <period>") on the pod's cgroup path, in CPUs."""
    limits = []
    for entry in chain.split(";"):
        parts = entry.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit() and int(parts[1]) > 0:
            limits.append(int(parts[0]) / int(parts[1]))
    return min(limits) if limits else None


def _memory_max(chain: str) -> int | None:
    """The tightest `memory.max` (bytes, or "max") on the pod's cgroup path."""
    limits = [int(e) for e in chain.split(";") if e.strip().isdigit()]
    return min(limits) if limits else None


def _numa_memory(mems: str, nodes: str) -> int | None:
    """Bytes of RAM on the NUMA nodes in `mems` (a cpuset list, e.g. "0-1,3"), from "<node>:<kB>,..." per host node."""
    total_kb = {}
    for entry in nodes.split(","):
        node, _, kb = entry.partition(":")
        if node.isdigit() and kb.strip().isdigit():
            total_kb[int(node)] = int(kb)
    allowed = set()
    for part in filter(None, (p.strip() for p in mems.split(","))):
        low, _, high = part.partition("-")
        if not low.isdigit() or (high and not high.isdigit()):
            return None
        low, high = int(low), int(high or low)
        # the host writes the range: filter the nodes it listed, never expand the range itself
        listed = {n for n in total_kb if low <= n <= high}
        if len(listed) != high - low + 1:
            return None  # a node the host did not list
        allowed |= listed
    if not allowed:
        return None
    return sum(total_kb[n] for n in allowed) * 1024


def _deployed_memory_gb(labels: dict) -> int | None:
    """The --memory our create recorded, else None (nothing to compare against). Docker copies an image's LABELs onto
    a container created without ours (before the label), so the value counts only with its own create's token."""
    gb, _, token = str(labels.get(RENTAL_MEMORY_GB_LABEL) or "").partition(":")
    ours = token and token == labels.get(RENTAL_CREATE_TOKEN_LABEL)
    return int(gb) if ours and gb.isascii() and gb.isdigit() else None


def judge_pod(pod: InspectedPod, host_cpus: int | None) -> PodVerdict:
    try:
        deployed_cpus = int(pod.labels.get(RENTAL_CPU_COUNT_LABEL))
    except (TypeError, ValueError):
        deployed_cpus = None
    nano, quota, period = pod.nano_cpus, pod.cpu_quota, pod.cpu_period
    # CPUs the quota allows: NanoCpus (--cpus) or CpuQuota/CpuPeriod (--cpu-quota); 0 or -1 = unlimited
    limits = [nano / 1e9] if nano > 0 else []
    if quota > 0:
        limits.append(quota / (period or _DEFAULT_CPU_PERIOD_US))
    quota_cpus = min(limits) if limits else None
    cpuset = pod.cpuset
    # Advertised cores: the deployed --cpus, else the current quota (a pod created before the label),
    # else the whole host (no --cpus, e.g. CVM). None left: any cpuset is foreign, we never set one.
    entitled = deployed_cpus or (math.ceil(quota_cpus) if quota_cpus else None) or host_cpus
    floor = MIN_RENTAL_CPU_SHARE * entitled if entitled else None
    cpuset_cpus = _count_cpu_list(cpuset)
    # the kernel's view: a host can narrow the cgroup itself, leaving HostConfig untouched
    cgroup_cpuset_cpus = _count_cpu_list(pod.cgroup_cpuset) if pod.cgroup_cpuset else None
    below = floor - 1e-9 if floor is not None else None
    findings = []
    if (cpuset_cpus is not None and (below is None or cpuset_cpus < below)) or (
        below is not None and cgroup_cpuset_cpus is not None and cgroup_cpuset_cpus < below
    ):
        findings.append("cpuset_pinned")
    if below is not None and any(
        q is not None and q < below for q in (quota_cpus, pod.cgroup_quota_cpus)
    ):
        findings.append("cpu_quota_reduced")
    init_oom = pod.init_oom_score_adj
    if (
        init_oom is not None
        and pod.oom_score_adj_deployed is not None
        and init_oom > pod.oom_score_adj_deployed
    ):
        findings.append("oom_priority_raised")
    deployed_memory_gb = _deployed_memory_gb(pod.labels)
    reachable = [m for m in (pod.memory_bytes, pod.cgroup_memory_max, pod.numa_memory) if m]
    reachable_memory = min(reachable) if reachable else None
    if (
        deployed_memory_gb
        and reachable_memory is not None
        and reachable_memory < MIN_RENTAL_MEMORY_SHARE * deployed_memory_gb * 2**30
    ):
        findings.append("memory_reduced")
    # created with no swap (MemorySwap is Memory, plus 1 byte on newer rentals) yet the kernel lets it swap: the limit
    # was raised after create
    if pod.memory_bytes > 0 and pod.memory_swap - pod.memory_bytes in (0, 1) and _swap_allowed(pod.swap_max_chain):
        findings.append(SWAP_FINDING)
    if pod.proc_fuse_disconnected:
        findings.append(PROC_FUSE_FINDING)
    return PodVerdict(
        container=pod.name,
        cpuset=cpuset,
        cpuset_cpus=cpuset_cpus,
        nano_cpus=nano,
        cpu_quota=quota,
        cpu_period=period,
        quota_cpus=quota_cpus,
        cgroup_cpuset_cpus=cgroup_cpuset_cpus,
        cgroup_quota_cpus=pod.cgroup_quota_cpus,
        deployed_cpus=deployed_cpus,
        min_cpus=round(floor, 2) if floor else None,
        oom_score_adj_deployed=pod.oom_score_adj_deployed,
        oom_score_adj_init=init_oom,
        findings=findings,
        deployed_memory_gb=deployed_memory_gb,
        reachable_memory_gb=round(reachable_memory / 2**30, 2) if reachable_memory else None,
        swap_max_chain=pod.swap_max_chain,
    )
