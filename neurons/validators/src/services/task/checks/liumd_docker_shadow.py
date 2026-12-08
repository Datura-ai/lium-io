"""The docker collection-parity domain: `liumd collect docker` against the cycle's own scrape.

Log-only, sampled, off by default (`LIUMD_DOCKER_SHADOW_ENABLED`). The scraped docker facts in
`ctx.state.specs` have already been judged; this check runs after `DockerCpuCheck`, calls
`liumd collect docker` on the same SSH channel with a signed intent, and records one JSON line per
compared field with `match`, `different`, `missing_old` or `missing_new`. It never scores, never
emits a failure event and never changes a verdict.

Only static facts are in the parity set. The old scrape's `docker_host_cpu_percent`,
`each_cpu_percent` and `each_net_*` readings are live and cannot match a second read minutes later,
so they are not compared: the new snapshot does not take the old one-second stats window at all.
The process rows are `live`: a pid that exited between the two reads is not a collector difference.
`specs.sysbox_version` is `uncollected`: the daemon exposes the runtime name, not the version, and
reading it would run the host's `sysbox-runc` binary, which this read-only domain does not do.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from services.executor_api_client import (
    COLLECT_DOMAIN_DOCKER,
    DETAIL_MAX_CHARS,
    LiumdUnavailable,
    build_collect_intent,
    executor_deadline_s,
)
from services.liumd_exec_client import LiumdCollectClient, LiumdCollectSnapshot, LiumdRefusal

from core.config import settings
from core.utils import _m, get_extra_info

from ..messages import LiumdDockerMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context

logger = logging.getLogger(__name__)

SHADOW_EVENT = "liumd_docker_shadow"
PARITY = "parity"
NEW = "new"
LIVE = "live"
UNCOLLECTED = "uncollected"
SCOPES = (PARITY, NEW, LIVE, UNCOLLECTED)
# Values are capped like every other peer-controlled string on this path.
VALUE_MAX_CHARS = 300
LIST_MAX_ITEMS = 64
# The daemon facts no old docker check reads from the scrape's document.
NEW_DAEMON_FIELDS = (
    "api_version",
    "storage_driver",
    "default_runtime",
    "cgroup_driver",
    "cgroup_version",
    "root_dir",
)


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


def _as_sorted(value: Any) -> Any:
    return sorted(value) if isinstance(value, list) else value


def _docker_block(specs: dict[str, Any]) -> dict[str, Any]:
    docker = specs.get("docker")
    return docker if isinstance(docker, dict) else {}


def _snapshot_containers(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    containers = snapshot.get("containers")
    return [c for c in containers if isinstance(c, dict)] if isinstance(containers, list) else []


def _by_name(containers: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(c["name"]): c for c in containers if isinstance(c.get("name"), str) and c["name"]}


def _old_containers(docker: dict[str, Any]) -> list[dict[str, Any]]:
    containers = docker.get("containers")
    return [c for c in containers if isinstance(c, dict)] if isinstance(containers, list) else []


def _self_container(snapshot: dict[str, Any], containers: list[dict[str, Any]]) -> dict[str, Any]:
    wanted = snapshot.get("self_container_id")
    for container in containers:
        if isinstance(wanted, str) and wanted and container.get("id") == wanted:
            return container
    return {}


def _container_parity(
    docker: dict[str, Any], containers: list[dict[str, Any]]
) -> list[FieldComparison]:
    comparisons: list[FieldComparison] = []
    old_by_name = {
        str(c["name"]): c for c in _old_containers(docker) if isinstance(c.get("name"), str)
    }
    new_by_name = _by_name(containers)
    for name in sorted(old_by_name):
        old = old_by_name[name]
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
    for name in sorted(new_by_name):
        new = new_by_name[name]
        if name in old_by_name or new.get("state") != "running":
            continue
        # The old scrape lists running containers only; a running container it did not see is a
        # new fact, and a stopped one is not in its document at all.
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


def _process_parity(
    gpu_processes: list[dict[str, Any]], containers: list[dict[str, Any]]
) -> list[FieldComparison]:
    by_pid: dict[int, tuple[str | None, str | None]] = {}
    for container in containers:
        processes = container.get("processes")
        if not isinstance(processes, list):
            continue
        for process in processes:
            if isinstance(process, dict) and isinstance(process.get("pid"), int):
                by_pid[process["pid"]] = (
                    container.get("name"),
                    process.get("cmdline"),
                )
    comparisons: list[FieldComparison] = []
    for row in gpu_processes:
        if not isinstance(row, dict) or not isinstance(row.get("pid"), int):
            continue
        pid = row["pid"]
        old_name = row.get("container_name")
        if pid not in by_pid:
            comparisons.append(
                FieldComparison(
                    f"gpu_processes.{pid}.container_name", old_name, None, "missing_new", LIVE
                )
            )
            continue
        name, cmdline = by_pid[pid]
        comparisons.append(
            _compare(f"gpu_processes.{pid}.container_name", old_name, name, scope=LIVE)
        )
        old_cmdline = row.get("cmdline")
        if old_cmdline:
            # the old read only carried a filler's line; the new one reads under the same rule
            comparisons.append(
                _compare(f"gpu_processes.{pid}.cmdline", old_cmdline, cmdline, scope=LIVE)
            )
    return comparisons


def _rented_parity(
    containers: list[dict[str, Any]],
    rented_data: Any,
    executor_uuid: str,
    miner_hotkey: str,
) -> list[FieldComparison]:
    """The backend's rented pods and fillers against the containers the daemon lists."""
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
            continue
        comparisons.append(_compare(f"{prefix}.present", True, True))
        comparisons.append(_compare(f"{prefix}.container_id", pod.container_id, new.get("id")))
        lium = new.get("lium") if isinstance(new.get("lium"), dict) else {}
        comparisons.append(_compare(f"{prefix}.pod_label", pod.pod_id, lium.get("pod_id")))
        comparisons.append(
            FieldComparison(
                f"{prefix}.container_type", None, lium.get("container_type"), "missing_old", NEW
            )
        )
    for name in rented_data.get_filler_containers(executor_uuid) or []:
        new = new_by_name.get(name)
        prefix = f"rented_fillers.{name}"
        if new is None:
            comparisons.append(FieldComparison(f"{prefix}.present", True, False, "missing_new"))
            continue
        comparisons.append(_compare(f"{prefix}.present", True, True))
        lium = new.get("lium") if isinstance(new.get("lium"), dict) else {}
        comparisons.append(
            FieldComparison(
                f"{prefix}.container_type", None, lium.get("container_type"), "missing_old", NEW
            )
        )
    return comparisons


def compare_docker_snapshot(
    snapshot: dict[str, Any],
    *,
    specs: dict[str, Any],
    gpu_processes: list[dict[str, Any]],
    rented_data: Any = None,
    executor_uuid: str = "",
    miner_hotkey: str = "",
) -> list[FieldComparison]:
    """Every compared field, in a stable order: parity first, then new, live and uncollected."""
    docker = _docker_block(specs)
    daemon = snapshot.get("daemon") if isinstance(snapshot.get("daemon"), dict) else {}
    containers = _snapshot_containers(snapshot)
    self_container = _self_container(snapshot, containers)

    comparisons: list[FieldComparison] = [
        _compare("docker.version", docker.get("version"), daemon.get("version")),
        _compare("docker.container_id", docker.get("container_id"), snapshot.get("self_container_id")),
        _compare(
            "executor_pid_mode",
            specs.get("executor_pid_mode"),
            self_container.get("pid_mode"),
            allow_empty=True,
        ),
        _compare("specs.sysbox_runtime", specs.get("sysbox_runtime"), daemon.get("sysbox_runtime")),
        _compare(
            "specs.sysbox_version",
            specs.get("sysbox_version"),
            None,
            scope=UNCOLLECTED,
            note="the daemon names the runtime, not its version; reading it runs the host binary",
        ),
    ]
    comparisons.extend(_container_parity(docker, containers))
    comparisons.extend(_process_parity(gpu_processes, containers))
    comparisons.extend(
        _rented_parity(containers, rented_data, executor_uuid, miner_hotkey)
    )

    for field in NEW_DAEMON_FIELDS:
        comparisons.append(
            FieldComparison(f"daemon.{field}", None, daemon.get(field), "missing_old", NEW)
        )
    for field in ("cdi_enabled", "nvidia_runtime"):
        comparisons.append(
            _compare(f"daemon.{field}", None, daemon.get(field), scope=NEW)
        )
    images = snapshot.get("images") if isinstance(snapshot.get("images"), list) else []
    networks = snapshot.get("networks") if isinstance(snapshot.get("networks"), list) else []
    errors = snapshot.get("errors") if isinstance(snapshot.get("errors"), list) else []
    comparisons.extend(
        [
            FieldComparison("docker.images.count", None, len(images), "missing_old", NEW),
            FieldComparison(
                "docker.networks", None, _as_sorted([n.get("name") for n in networks if isinstance(n, dict)]), "missing_old", NEW
            ),
            FieldComparison("docker.errors.count", None, len(errors), "missing_old", NEW),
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


class LiumdDockerShadowCheck:
    """One sampled `liumd collect docker`, compared field by field, logged only."""

    check_id = "host.observe.liumd_docker_shadow"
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

        budget = float(settings.LIUMD_DOCKER_SHADOW_TIMEOUT_SECONDS)
        intent = build_collect_intent(
            executor_uuid=ctx.executor.uuid,
            miner_hotkey=ctx.miner_hotkey,
            domain=COLLECT_DOMAIN_DOCKER,
            deadline_s=executor_deadline_s(int(budget)),
        )
        try:
            answer = await self._client_factory(ctx, budget).collect_docker(ctx.ssh, intent)
        except LiumdUnavailable as exc:
            logger.warning(
                _m(
                    "liumd docker snapshot unavailable",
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
        snapshot = answer.snapshot
        comparisons = compare_docker_snapshot(
            snapshot,
            specs=specs,
            gpu_processes=ctx.state.gpu_processes or specs.get("gpu_processes") or [],
            rented_data=ctx.state.rented_data,
            executor_uuid=ctx.executor.uuid,
            miner_hotkey=ctx.miner_hotkey,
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
                "delivery": "liumd_collect_docker",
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
        every = max(1, int(settings.LIUMD_DOCKER_SHADOW_EVERY_N_CYCLES))
        key = f"liumd_docker_shadow_cycle:{ctx.executor.uuid}"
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
