"""The rentals shadow: `liumd collect rentals` against the cycle's rented-container facts.

Log-only, sampled, off by default (`LIUMD_RENTALS_SHADOW_ENABLED`). The cycle has already scraped
the docker rows and judged the backend's rented pods; this check runs after the rented pod
resource, network and ownership checks, calls `liumd collect rentals` on the same SSH channel with
a signed intent, and records one JSON line per compared field with `match`, `different`,
`missing_old` or `missing_new`. It never scores, never emits a failure event and never changes a
verdict.

Only static facts are in the parity set: identity, the deployed resource config, the pod's network
address, the backend's pod and filler list, and the pod checks' own state. Live readings and the
parts of the pod checks that read the init pid's `/proc` (the effective cgroup cpuset and quota,
`oom_score_adj` and the pod's `/proc/sys` mount) are not in the snapshot; they are recorded with
`scope="uncollected"` rather than compared, so a real collector difference is not hidden by them.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from services.executor_api_client import (
    COLLECT_DOMAIN_RENTALS,
    DETAIL_MAX_CHARS,
    LiumdUnavailable,
    build_collect_intent,
    executor_deadline_s,
)
from services.liumd_exec_client import LiumdCollectClient, LiumdCollectSnapshot, LiumdRefusal

from core.config import settings
from core.utils import _m, get_extra_info

from ..messages import LiumdRentalsMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .rented_gpu_drop import POD_STATUS_RUNNING
from .rented_pod_resources import (
    PROC_FUSE_FINDING,
    SCORED_FINDINGS,
    InspectedPod,
    judge_pod,
)

logger = logging.getLogger(__name__)

SHADOW_EVENT = "liumd_rentals_shadow"
PARITY = "parity"
NEW = "new"
LIVE = "live"
UNCOLLECTED = "uncollected"
SCOPES = (PARITY, NEW, LIVE, UNCOLLECTED)
# Values are capped like every other peer-controlled string on this path.
VALUE_MAX_CHARS = 300
LIST_MAX_ITEMS = 64
# The prefixes the platform creates a pod and a filler with; anything else is not expected here.
LIUM_CONTAINER_PREFIXES = ("pod_", "filler_")


@dataclass(frozen=True)
class FieldComparison:
    """One field's old value, the snapshot's value, and how they compare."""

    field: str
    old: Any
    new: Any
    status: str
    scope: str = PARITY
    note: str | None = None


def _missing(value: Any, *, allow_empty: bool) -> bool:
    if value is None:
        return True
    return isinstance(value, str) and value == "" and not allow_empty


def _compare(
    field: str,
    old: Any,
    new: Any,
    *,
    scope: str = PARITY,
    allow_empty: bool = False,
    normalise=None,
    note: str | None = None,
) -> FieldComparison:
    if _missing(old, allow_empty=allow_empty):
        return FieldComparison(field, old, new, "missing_old", scope, note)
    if _missing(new, allow_empty=allow_empty):
        return FieldComparison(field, old, new, "missing_new", scope, note)
    if normalise is not None:
        old = normalise(old)
        new = normalise(new)
    return FieldComparison(field, old, new, "match" if old == new else "different", scope, note)


def _as_lower(value: Any) -> Any:
    return str(value).lower() if value is not None else value


def _docker_block(specs: dict[str, Any]) -> dict[str, Any]:
    docker = specs.get("docker")
    return docker if isinstance(docker, dict) else {}


def _old_containers(docker: dict[str, Any]) -> list[dict[str, Any]]:
    containers = docker.get("containers")
    return [c for c in containers if isinstance(c, dict)] if isinstance(containers, list) else []


def _snapshot_containers(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    containers = snapshot.get("containers")
    return [c for c in containers if isinstance(c, dict)] if isinstance(containers, list) else []


def _by_name(containers: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(c["name"]): c for c in containers if isinstance(c.get("name"), str) and c["name"]}


def _self_container(snapshot: dict[str, Any], containers: list[dict[str, Any]]) -> dict[str, Any]:
    wanted = snapshot.get("self_container_id")
    for container in containers:
        if isinstance(wanted, str) and wanted and container.get("id") == wanted:
            return container
    return {}


def _block(container: dict[str, Any], key: str) -> dict[str, Any]:
    value = container.get(key)
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _host_cpus(specs: dict[str, Any]) -> int | None:
    cpu = specs.get("cpu")
    count = cpu.get("count") if isinstance(cpu, dict) else None
    return count if isinstance(count, int) and count > 0 else None


def _old_docker_parity(
    docker: dict[str, Any], containers: list[dict[str, Any]]
) -> list[FieldComparison]:
    """The scrape's running-container rows against the snapshot, by name.

    The scrape lists every running container; the rentals domain returns only Lium's own and the
    executor's. A row the new document is not expected to carry is counted once instead of being
    read as a missing recipient.
    """
    comparisons: list[FieldComparison] = []
    self_id = docker.get("container_id")
    old_by_name = {
        str(c["name"]): c
        for c in _old_containers(docker)
        if isinstance(c.get("name"), str) and c["name"]
    }
    new_by_name = _by_name(containers)
    outside: list[str] = []
    for name in sorted(old_by_name):
        old = old_by_name[name]
        if not name.startswith(LIUM_CONTAINER_PREFIXES) and old.get("container_id") != self_id:
            outside.append(name)
            continue
        new = new_by_name.get(name)
        prefix = f"docker.containers.{name}"
        if new is None:
            for field, old_field in (
                ("container_id", "container_id"),
                ("digest", "digest"),
                ("repository", "repository"),
            ):
                comparisons.append(
                    FieldComparison(f"{prefix}.{field}", old.get(old_field), None, "missing_new")
                )
            continue
        comparisons.append(
            _compare(f"{prefix}.container_id", old.get("container_id"), new.get("id"))
        )
        comparisons.append(_compare(f"{prefix}.digest", old.get("digest"), new.get("image_digest")))
        comparisons.append(
            _compare(f"{prefix}.repository", old.get("repository"), new.get("image_repository"))
        )
    if outside:
        comparisons.append(
            FieldComparison(
                "docker.containers.outside_rentals",
                sorted(outside),
                None,
                "missing_new",
                NEW,
                "running containers the rentals domain does not return",
            )
        )
    for name in sorted(new_by_name):
        new = new_by_name[name]
        if name in old_by_name or new.get("state") != "running":
            continue
        # The scrape lists running containers only; a running one it did not see is a new fact,
        # and a stopped owned container is not in its document at all.
        comparisons.append(
            FieldComparison(
                f"docker.containers.{name}.container_id",
                None,
                new.get("id"),
                "missing_old",
                NEW,
            )
        )
    return comparisons


def _selected_for_pod_checks(pod: Any, container: dict[str, Any] | None) -> tuple[Any, Any]:
    """The running selection the pod checks and the snapshot each make: the backend's status on
    the old side, the daemon's state on the new one."""
    old = pod.status in (None, POD_STATUS_RUNNING)
    new = (container or {}).get("state") == "running"
    return old, new


def _inspected_from_snapshot(container: dict[str, Any]) -> InspectedPod:
    """The resources check's own input, built from the snapshot instead of `docker inspect`."""
    resources = _block(container, "resources")
    labels = container.get("labels")
    oom = resources.get("oom_score_adj")
    return InspectedPod(
        name=str(container.get("name") or ""),
        cpuset=str(resources.get("cpuset_cpus") or ""),
        nano_cpus=_int(resources.get("nano_cpus")),
        cpu_quota=_int(resources.get("cpu_quota")),
        cpu_period=_int(resources.get("cpu_period")),
        oom_score_adj_deployed=oom if isinstance(oom, int) and not isinstance(oom, bool) else None,
        pid=_int(container.get("host_pid")),
        labels=labels if isinstance(labels, dict) else {},
    )


def _rented_parity(
    containers: list[dict[str, Any]],
    rented_data: Any,
    executor_uuid: str,
    miner_hotkey: str,
    rented_pod_faults: dict[str, list[str]] | None,
    host_cpus: int | None,
) -> list[FieldComparison]:
    """The backend's rented pods and fillers, and the rented pod checks' own state."""
    if rented_data is None:
        return []
    executor = rented_data.executors.get(executor_uuid)
    if executor is None or executor.miner_hotkey != miner_hotkey:
        return []
    comparisons: list[FieldComparison] = []
    new_by_name = _by_name(containers)
    for pod in executor.pods:
        name = pod.docker_container_name
        new = new_by_name.get(name)
        prefix = f"rented_pods.{name}"
        if new is None:
            comparisons.append(FieldComparison(f"{prefix}.present", True, False, "missing_new"))
            comparisons.append(
                FieldComparison(f"{prefix}.container_id", pod.container_id, None, "missing_new")
            )
            comparisons.append(
                FieldComparison(f"{prefix}.selected_for_pod_checks", True, False, "missing_new")
            )
            continue
        comparisons.append(_compare(f"{prefix}.present", True, True))
        comparisons.append(_compare(f"{prefix}.container_id", pod.container_id, new.get("id")))
        lium = _block(new, "lium")
        comparisons.append(_compare(f"{prefix}.pod_label", pod.pod_id, lium.get("pod_id")))
        comparisons.append(
            _compare(
                f"{prefix}.state",
                pod.status,
                new.get("state"),
                normalise=_as_lower,
                note="the backend's status against the daemon's state",
            )
        )
        old_selected, new_selected = _selected_for_pod_checks(pod, new)
        comparisons.append(
            _compare(f"{prefix}.selected_for_pod_checks", old_selected, new_selected)
        )
        # The ownership check reads /proc/<pid> only for a positive init pid; the snapshot's own
        # pid is the same precondition, so a pod either check would skip reads the same on both.
        comparisons.append(
            _compare(
                f"{prefix}.pid_readable",
                old_selected,
                _int(new.get("host_pid")) > 0,
                note="the ownership check reads /proc through this init pid",
            )
        )
        comparisons.append(
            FieldComparison(
                f"{prefix}.container_type", None, lium.get("container_type"), "missing_old", NEW
            )
        )
        comparisons.extend(_pod_state_parity(new, lium, rented_pod_faults, host_cpus))
    for name in rented_data.get_filler_containers(executor_uuid) or []:
        new = new_by_name.get(name)
        prefix = f"rented_fillers.{name}"
        if new is None:
            comparisons.append(FieldComparison(f"{prefix}.present", True, False, "missing_new"))
            continue
        comparisons.append(_compare(f"{prefix}.present", True, True))
        lium = _block(new, "lium")
        comparisons.append(
            FieldComparison(
                f"{prefix}.container_type", None, lium.get("container_type"), "missing_old", NEW
            )
        )
        comparisons.append(
            _compare(f"{prefix}.state", POD_STATUS_RUNNING, new.get("state"), normalise=_as_lower)
        )
    return comparisons


def _pod_state_parity(
    container: dict[str, Any],
    lium: dict[str, Any],
    rented_pod_faults: dict[str, list[str]] | None,
    host_cpus: int | None,
) -> list[FieldComparison]:
    """The resources check's verdict on the snapshot's own config, and what neither side can see."""
    name = str(container.get("name") or "")
    pod_id = lium.get("pod_id")
    if not name or not isinstance(pod_id, str) or rented_pod_faults is None:
        return []
    if pod_id not in rented_pod_faults:
        # no stored verdict for this pod: the resources check did not judge it this cycle
        return []
    old_codes = list(rented_pod_faults.get(pod_id) or [])
    verdict = judge_pod(_inspected_from_snapshot(container), host_cpus)
    new_codes = sorted(set(verdict.findings) & set(SCORED_FINDINGS))
    prefix = f"rented_pods.{name}"
    comparisons = [
        _compare(
            f"{prefix}.pod_state.cpu_findings",
            sorted(set(old_codes) & set(SCORED_FINDINGS)),
            new_codes,
            note="the init cgroup reads are not in this snapshot",
        ),
        _compare(
            f"{prefix}.pod_state.proc_fuse",
            PROC_FUSE_FINDING in old_codes,
            None,
            scope=UNCOLLECTED,
            note="the pod's /proc/sys read is not in this snapshot",
        ),
        _compare(
            f"{prefix}.pod_state.oom_priority",
            "oom_priority_raised" in old_codes,
            None,
            scope=UNCOLLECTED,
            note="the init pid's oom_score_adj is not in this snapshot",
        ),
    ]
    network = _block(container, "network")
    addresses = [
        str(n.get("ip_address"))
        for n in _list(network.get("networks"))
        if isinstance(n, dict) and n.get("ip_address")
    ]
    comparisons.append(
        FieldComparison(
            f"{prefix}.pod_state.network_addresses",
            None,
            addresses or None,
            "missing_old",
            NEW,
        )
    )
    return comparisons


def _new_container_facts(container: dict[str, Any], *, prefix: str) -> list[FieldComparison]:
    """Facts no old check carries yet: resources, network shape, mounts, devices and ownership."""
    resources = _block(container, "resources")
    network = _block(container, "network")
    mounts = [m for m in _list(container.get("mounts")) if isinstance(m, dict)]
    ulimits = [u for u in _list(container.get("ulimits")) if isinstance(u, dict)]
    devices = [d for d in _list(container.get("devices")) if isinstance(d, dict)]
    requests = [r for r in _list(container.get("device_requests")) if isinstance(r, dict)]
    labels = container.get("labels") if isinstance(container.get("labels"), dict) else {}
    comparisons = [
        FieldComparison(f"{prefix}.host_pid", None, container.get("host_pid"), "missing_old", NEW),
        FieldComparison(f"{prefix}.pid_mode", None, container.get("pid_mode"), "missing_old", NEW),
        FieldComparison(
            f"{prefix}.privileged", None, container.get("privileged"), "missing_old", NEW
        ),
        FieldComparison(
            f"{prefix}.created_at", None, container.get("created_at"), "missing_old", NEW
        ),
        FieldComparison(
            f"{prefix}.started_at", None, container.get("started_at"), "missing_old", NEW
        ),
        FieldComparison(
            f"{prefix}.restart_count", None, container.get("restart_count"), "missing_old", NEW
        ),
    ]
    for field, key in (
        ("cpu_quota", "cpu_quota"),
        ("cpu_period", "cpu_period"),
        ("cpu_shares", "cpu_shares"),
        ("nano_cpus", "nano_cpus"),
        ("cpuset_cpus", "cpuset_cpus"),
        ("cpuset_mems", "cpuset_mems"),
        ("memory_limit", "memory_limit"),
        ("memory_reservation", "memory_reservation"),
        ("memory_swap", "memory_swap"),
        ("pids_limit", "pids_limit"),
        ("shm_size", "shm_size"),
        ("oom_score_adj", "oom_score_adj"),
        ("cgroup_parent", "cgroup_parent"),
    ):
        comparisons.append(
            FieldComparison(
                f"{prefix}.resources.{field}", None, resources.get(key), "missing_old", NEW
            )
        )
    comparisons.append(
        FieldComparison(f"{prefix}.ulimits", None, ulimits or None, "missing_old", NEW)
    )
    for field, key in (
        ("network_mode", "mode"),
        ("host_network", "host"),
        ("networks", "networks"),
        ("ports", "ports"),
    ):
        comparisons.append(
            FieldComparison(f"{prefix}.network.{field}", None, network.get(key), "missing_old", NEW)
        )
    comparisons.append(
        FieldComparison(f"{prefix}.mounts", None, mounts or None, "missing_old", NEW)
    )
    comparisons.append(
        FieldComparison(
            f"{prefix}.mount_volumes",
            None,
            sorted(
                str(m["volume_name"])
                for m in mounts
                if m.get("kind") == "volume" and m.get("volume_name")
            )
            or None,
            "missing_old",
            NEW,
        )
    )
    comparisons.append(
        FieldComparison(f"{prefix}.devices", None, devices or None, "missing_old", NEW)
    )
    comparisons.append(
        FieldComparison(
            f"{prefix}.gpu_requests",
            None,
            [
                r
                for r in requests
                if "gpu" in [cap for caps in r.get("capabilities") or [] for cap in caps]
            ]
            or None,
            "missing_old",
            NEW,
        )
    )
    comparisons.append(
        FieldComparison(
            f"{prefix}.ownership_labels",
            None,
            sorted(k for k in labels if str(k).startswith("io.lium.")),
            "missing_old",
            NEW,
        )
    )
    comparisons.append(
        FieldComparison(
            f"{prefix}.raw_present", None, bool(container.get("raw")), "missing_old", NEW
        )
    )
    return comparisons


def compare_rentals_snapshot(
    snapshot: dict[str, Any],
    *,
    specs: dict[str, Any],
    rented_data: Any = None,
    executor_uuid: str = "",
    miner_hotkey: str = "",
    rented_pod_faults: dict[str, list[str]] | None = None,
) -> list[FieldComparison]:
    """Every compared field, in a stable order: parity first, then new, live and uncollected."""
    docker = _docker_block(specs)
    containers = _snapshot_containers(snapshot)
    self_container = _self_container(snapshot, containers)

    comparisons: list[FieldComparison] = [
        _compare(
            "docker.container_id", docker.get("container_id"), snapshot.get("self_container_id")
        ),
        _compare(
            "executor_pid_mode",
            specs.get("executor_pid_mode"),
            self_container.get("pid_mode"),
            allow_empty=True,
        ),
    ]
    comparisons.extend(_old_docker_parity(docker, containers))
    comparisons.extend(
        _rented_parity(
            containers,
            rented_data,
            executor_uuid,
            miner_hotkey,
            rented_pod_faults,
            _host_cpus(specs),
        )
    )
    for container in containers:
        name = str(container.get("name") or "")
        if name:
            comparisons.extend(_new_container_facts(container, prefix=f"rented_containers.{name}"))
    comparisons.extend(
        [
            FieldComparison(
                "rentals.errors.count", None, len(_list(snapshot.get("errors"))), "missing_old", NEW
            ),
            FieldComparison("rentals.bounds", None, snapshot.get("bounds"), "missing_old", NEW),
        ]
    )
    return comparisons


def _capped(value: Any) -> Any:
    """A JSON-safe value for the log line; peer text capped like every other field."""
    if isinstance(value, str):
        return value[:VALUE_MAX_CHARS]
    if isinstance(value, list):
        return value[:LIST_MAX_ITEMS]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:VALUE_MAX_CHARS]


def default_client(ctx: Context, timeout_s: float) -> LiumdCollectClient:
    return LiumdCollectClient(ctx.config.validator_keypair, timeout_s=timeout_s)


class LiumdRentalsShadowCheck:
    """One sampled `liumd collect rentals`, compared field by field, logged only."""

    check_id = "host.observe.liumd_rentals_shadow"
    replays_after_session_drop = True
    fatal = False

    def __init__(self, client_factory=None):
        self._client_factory = client_factory or default_client

    async def run(self, ctx: Context) -> CheckResult:
        try:
            due = await self._due(ctx)
        except Exception as exc:  # noqa: BLE001 — a cadence read drops the sample, never the node
            return self._skipped(ctx, f"cadence_error: {type(exc).__name__}: {exc}")
        if not due:
            return self._skipped(ctx, "not a sampled cycle")
        specs = ctx.state.specs
        if not isinstance(specs, dict) or not specs:
            return self._skipped(ctx, "no scraped specs this cycle")
        if ctx.config.validator_keypair is None:
            return self._skipped(ctx, "no validator key to sign the intent")
        if ctx.ssh is None:
            return self._skipped(ctx, "no SSH channel")

        budget = float(settings.LIUMD_RENTALS_SHADOW_TIMEOUT_SECONDS)
        intent = build_collect_intent(
            executor_uuid=ctx.executor.uuid,
            miner_hotkey=ctx.miner_hotkey,
            domain=COLLECT_DOMAIN_RENTALS,
            deadline_s=executor_deadline_s(int(budget)),
        )
        try:
            answer = await self._client_factory(ctx, budget).collect_rentals(ctx.ssh, intent)
        except LiumdUnavailable as exc:
            logger.warning(
                _m(
                    "liumd rentals snapshot unavailable",
                    extra=get_extra_info(
                        {
                            **ctx.default_extra,
                            "reason": exc.reason,
                            "detail": exc.detail[:DETAIL_MAX_CHARS],
                        }
                    ),
                )
            )
            return self._skipped(ctx, f"unavailable: {exc.reason}")
        except Exception as exc:  # noqa: BLE001 — the sample must never fail the node
            return self._skipped(ctx, f"error: {type(exc).__name__}: {exc}")
        if isinstance(answer, LiumdRefusal):
            return self._skipped(ctx, f"refused: {answer.error}")
        if not isinstance(answer, LiumdCollectSnapshot):
            return self._skipped(ctx, f"unexpected answer: {type(answer).__name__}")
        comparisons = compare_rentals_snapshot(
            answer.snapshot,
            specs=specs,
            rented_data=ctx.state.rented_data,
            executor_uuid=ctx.executor.uuid,
            miner_hotkey=ctx.miner_hotkey,
            rented_pod_faults=ctx.state.rented_pod_faults,
        )
        for comparison in comparisons:
            self._log_comparison(ctx, answer.nonce, comparison)
        counts = self._counts(comparisons)
        logger.info(
            json.dumps(
                {
                    "event": SHADOW_EVENT,
                    "check_id": self.check_id,
                    "executor_uuid": ctx.executor.uuid,
                    "miner_hotkey": ctx.miner_hotkey,
                    "nonce": answer.nonce,
                    "build_sha": answer.build_sha,
                    "round_trip_ms": answer.round_trip_ms,
                    "summary": counts,
                },
                separators=(",", ":"),
                sort_keys=True,
            )
        )
        parity_bad = counts[PARITY]["different"] + counts[PARITY]["missing_new"]
        event = render_message(
            Msg.SHADOW,
            ctx=ctx,
            check_id=self.check_id,
            what={
                "delivery": "liumd_collect_rentals",
                "round_trip_ms": answer.round_trip_ms,
                "parity_fields": counts[PARITY]["total"],
                "parity_mismatches": parity_bad,
                "new_fields": counts[NEW]["total"],
                "live_fields": counts[LIVE]["total"],
                "uncollected_fields": counts[UNCOLLECTED]["total"],
            },
        )
        return CheckResult(passed=True, event=event)

    async def _due(self, ctx: Context) -> bool:
        every = max(1, int(settings.LIUMD_RENTALS_SHADOW_EVERY_N_CYCLES))
        key = f"liumd_rentals_shadow_cycle:{ctx.executor.uuid}"
        counter = await ctx.services.redis.incr(key, ex=7 * 24 * 3600)
        return counter % every == 0

    def _log_comparison(self, ctx: Context, nonce: str, comparison: FieldComparison) -> None:
        line = {
            "event": SHADOW_EVENT,
            "check_id": self.check_id,
            "executor_uuid": ctx.executor.uuid,
            "miner_hotkey": ctx.miner_hotkey,
            "nonce": nonce,
            "field": comparison.field,
            "scope": comparison.scope,
            "status": comparison.status,
            "old": _capped(comparison.old),
            "new": _capped(comparison.new),
        }
        if comparison.note:
            line["note"] = comparison.note[:VALUE_MAX_CHARS]
        logger.info(json.dumps(line, separators=(",", ":"), sort_keys=True))

    @staticmethod
    def _counts(comparisons: list[FieldComparison]) -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = {
            scope: {"total": 0, "match": 0, "different": 0, "missing_old": 0, "missing_new": 0}
            for scope in SCOPES
        }
        for comparison in comparisons:
            bucket = counts[comparison.scope]
            bucket["total"] += 1
            bucket[comparison.status] += 1
        return counts

    def _skipped(self, ctx: Context, reason: str) -> CheckResult:
        event = render_message(
            Msg.SKIPPED,
            ctx=ctx,
            check_id=self.check_id,
            what={"reason": reason[:VALUE_MAX_CHARS]},
        )
        return CheckResult(passed=True, event=event)
