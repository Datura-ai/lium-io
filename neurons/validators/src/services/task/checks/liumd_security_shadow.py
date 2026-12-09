"""The security collection-parity domain: `liumd collect security` against the cycle's own reads.

Log-only, sampled, off by default (`LIUMD_SECURITY_SHADOW_ENABLED`). The cycle has already read the
machine's DMI into `specs` when its scrape carries it, judged the account and login checks, and
run the filler's sshd bootstrap; on a sampled cycle this check calls `liumd collect security` on
the same SSH channel with a signed intent and records one JSON line per compared field with
`match`, `different`, `missing_old` or `missing_new`. It never scores, never emits a failure event
and never changes a verdict.

Only facts both paths carry are parity fields: the DMI identity (`specs.dmi` when the scrape
started carrying it), the driver's `RmProfilingAdminOnly` classification and its scrape error, the
boot id, the nvidia module and its procfs presence from `specs.gpu_identity`, the host key the
account check's handshake presented, and the uid the login check proved. The kernel GPU list and
the filler's sshd stamp are recorded as `uncollected`: this domain reads the host's mount table and
sshd configuration, not the executor container's GPU view or its filler.

Everything the old path does not carry (the sshd config, the account markers, authorized_keys,
the module set, the DMI overlay, secure boot) is logged with `scope="new"` and `missing_old`; those
become parity fields when a check consumes the snapshot.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from services.executor_api_client import (
    COLLECT_DOMAIN_SECURITY,
    DETAIL_MAX_CHARS,
    LiumdUnavailable,
    build_collect_intent,
    executor_deadline_s,
)
from services.liumd_exec_client import LiumdCollectClient, LiumdCollectSnapshot, LiumdRefusal
from services.redis_service import sshd_bootstrap_failed_key

from core.config import settings
from core.utils import _m, get_extra_info

from ..messages import LiumdSecurityMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .node_account import presented_host_key

logger = logging.getLogger(__name__)

SHADOW_EVENT = "liumd_security_shadow"
PARITY = "parity"
NEW = "new"
UNCOLLECTED = "uncollected"
SCOPES = (PARITY, NEW, UNCOLLECTED)
# Values are capped like every other peer-controlled string on this path.
VALUE_MAX_CHARS = 300
LIST_MAX_ITEMS = 64
# The DMI attributes the scrape compares when it carries a dmi block, in a fixed order.
DMI_FIELDS = ("sys_vendor", "product_name", "product_uuid", "board_serial", "bios_version")
SSHD_FIELDS = (
    "sources",
    "ports",
    "listen_addresses",
    "permit_root_login",
    "password_authentication",
    "pubkey_authentication",
    "permit_empty_passwords",
    "max_auth_tries",
    "allow_users",
    "deny_users",
    "use_pam",
    "match_blocks",
    "unreadable",
)
ACCOUNT_FIELDS = ("passwd_readable", "shadow_readable", "entries", "root_shell", "errors")
MODULE_SET_NOTE = (
    "the security read's module set; the cycle reads only the nvidia module's presence"
)
KERNEL_GPU_NOTE = (
    "the cycle's kernel GPU view reads the executor container's procfs and mount table"
)
SSHD_BOOTSTRAP_NOTE = "the stamp names the filler container's sshd; this read is the host's"
NODE_ACCOUNT_NOTE = "the account binding reads /etc/liumd; this domain does not"
PRESENTED_KEY_NOTE = "the host key the account check's SSH handshake presented"


@dataclass(frozen=True)
class FieldComparison:
    """One field's old value, the snapshot's value, and how they compare."""

    field: str
    old: Any
    new: Any
    status: str
    scope: str = PARITY
    note: str | None = None


def _missing(value: Any) -> bool:
    return value is None or value == ""


def _compare(
    field: str,
    old: Any,
    new: Any,
    *,
    scope: str = PARITY,
    note: str | None = None,
) -> FieldComparison:
    if _missing(old):
        return FieldComparison(field, old, new, "missing_old", scope, note)
    if _missing(new):
        return FieldComparison(field, old, new, "missing_new", scope, note)
    return FieldComparison(field, old, new, "match" if old == new else "different", scope, note)


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _rows(value: Any) -> list[dict[str, Any]]:
    return [row for row in value if isinstance(row, dict)] if isinstance(value, list) else []


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _module(snapshot: dict[str, Any], name: str) -> dict[str, Any]:
    for module in _rows(_dict(snapshot.get("kernel_modules")).get("modules")):
        if module.get("name") == name:
            return module
    return {}


def _module_loaded(snapshot: dict[str, Any], name: str) -> bool | None:
    module = _module(snapshot, name)
    loaded = module.get("loaded")
    return loaded if isinstance(loaded, bool) else None


def _host_key_bodies(snapshot: dict[str, Any]) -> list[str]:
    bodies = []
    for key in _rows(snapshot.get("ssh_host_keys")):
        key_type = key.get("key_type")
        key_base64 = key.get("key_base64")
        if isinstance(key_type, str) and key_type and isinstance(key_base64, str) and key_base64:
            bodies.append(f"{key_type} {key_base64}")
    return bodies


def _account_row(accounts: dict[str, Any], username: str) -> dict[str, Any]:
    for row in (*_rows(accounts.get("uid0_users")), *_rows(accounts.get("login_users"))):
        if row.get("name") == username:
            return row
    return {}


def _dmi_parity(snapshot: dict[str, Any], specs: dict[str, Any]) -> list[FieldComparison]:
    """The DMI identity against the scrape's own block, when the scrape carries one."""
    dmi = _dict(snapshot.get("dmi"))
    old = _dict(specs.get("dmi"))
    scope = PARITY if old else NEW
    return [
        _compare(f"dmi.{field}", old.get(field), dmi.get(field), scope=scope)
        for field in DMI_FIELDS
    ]


def _identity_parity(
    snapshot: dict[str, Any], specs: dict[str, Any], gpu_identity: Any
) -> list[FieldComparison]:
    """The driver's profiling flag, the boot id and the nvidia module the scrape saw."""
    modules = _dict(snapshot.get("kernel_modules"))
    boot = _dict(snapshot.get("boot"))
    old_identity = _dict(gpu_identity)
    comparisons = [
        _compare(
            "ncu.profiling_access",
            specs.get("ncu_profiling_access"),
            modules.get("profiling_access"),
            note="the driver's RmProfilingAdminOnly, read the way the scrape reads it",
        ),
        _compare(
            "ncu.profiling_error",
            bool(specs.get("ncu_profiling_scrape_error")),
            bool(modules.get("profiling_error")),
        ),
        _compare("boot.boot_id", specs.get("boot_id"), boot.get("boot_id")),
        _compare(
            "kernel_modules.nvidia.loaded",
            old_identity.get("nvidia_module_present"),
            _module_loaded(snapshot, "nvidia"),
        ),
        _compare(
            "kernel_modules.proc_driver_present",
            old_identity.get("proc_driver_present"),
            modules.get("proc_driver_present"),
        ),
    ]
    return comparisons


def _host_key_parity(snapshot: dict[str, Any], presented_key: str) -> list[FieldComparison]:
    """Whether the key the account check accepted is one of the host's public keys."""
    bodies = _host_key_bodies(snapshot)
    if not presented_key:
        status = "missing_old"
    elif not bodies:
        status = "missing_new"
    elif presented_key in bodies:
        status = "match"
    else:
        status = "different"
    return [
        FieldComparison(
            "ssh_host_keys.presented",
            presented_key or None,
            bodies or None,
            status,
            PARITY,
            PRESENTED_KEY_NOTE,
        )
    ]


def _login_parity(snapshot: dict[str, Any], ssh_username: str) -> list[FieldComparison]:
    """The login check proved uid 0; the passwd row says the same uid and shell."""
    accounts = _dict(snapshot.get("accounts"))
    row = _account_row(accounts, ssh_username)
    return [
        _compare("login.username", ssh_username, row.get("name")),
        _compare(
            "login.uid",
            0,
            row.get("uid") if row else None,
            note="LoginUserCheck halts unless `id -u` reads 0",
        ),
        _compare("login.shell", None, row.get("shell"), scope=NEW),
    ]


def _check_state_parity(
    *,
    sshd_bootstrap_failed: bool | None,
    node_account_passed: bool,
    kernel_gpu_uuids: list[str] | None,
    kernel_gpu_view_source: str | None,
    kernel_gpu_foreign_mounts: list[str] | None,
) -> list[FieldComparison]:
    """The checks' own state and the kernel GPU view: facts this read cannot reproduce."""
    comparisons = [
        FieldComparison(
            "sshd_bootstrap.failed",
            sshd_bootstrap_failed,
            None,
            "missing_old" if sshd_bootstrap_failed is None else "missing_new",
            UNCOLLECTED,
            SSHD_BOOTSTRAP_NOTE,
        ),
        FieldComparison(
            "node_account.passed",
            node_account_passed,
            None,
            "missing_new",
            UNCOLLECTED,
            NODE_ACCOUNT_NOTE,
        ),
    ]
    for field, old in (
        ("uuids", kernel_gpu_uuids),
        ("view_source", kernel_gpu_view_source),
        ("foreign_mounts", kernel_gpu_foreign_mounts),
    ):
        comparisons.append(
            FieldComparison(
                f"kernel_gpu.{field}",
                old,
                None,
                "missing_old" if old is None else "missing_new",
                UNCOLLECTED,
                KERNEL_GPU_NOTE,
            )
        )
    return comparisons


def _sshd_facts(snapshot: dict[str, Any]) -> list[FieldComparison]:
    sshd = _dict(snapshot.get("sshd"))
    return [_compare(f"sshd.{field}", None, sshd.get(field), scope=NEW) for field in SSHD_FIELDS]


def _account_facts(snapshot: dict[str, Any]) -> list[FieldComparison]:
    accounts = _dict(snapshot.get("accounts"))
    comparisons = [
        _compare(f"accounts.{field}", None, accounts.get(field), scope=NEW)
        for field in ACCOUNT_FIELDS
    ]
    uid0 = _rows(accounts.get("uid0_users"))
    login = _rows(accounts.get("login_users"))
    comparisons.append(
        _compare(
            "accounts.uid0",
            None,
            sorted(str(row.get("name")) for row in uid0 if row.get("name")),
            scope=NEW,
        )
    )
    comparisons.append(
        _compare(
            "accounts.login_users",
            None,
            sorted(str(row.get("name")) for row in login if row.get("name")),
            scope=NEW,
        )
    )
    for row in (*uid0, *login):
        name = row.get("name")
        if not name:
            continue
        prefix = f"accounts.users.{name}"
        for field in ("uid", "shell", "login_shell", "password"):
            comparisons.append(_compare(f"{prefix}.{field}", None, row.get(field), scope=NEW))
    return comparisons


def _authorized_keys_facts(snapshot: dict[str, Any]) -> list[FieldComparison]:
    keys = _dict(snapshot.get("root_authorized_keys"))
    rows = [
        {
            "type": key.get("key_type"),
            "sha256": key.get("sha256_hex"),
            "options": key.get("options"),
            "comment": key.get("comment"),
        }
        for key in _rows(keys.get("keys"))
    ]
    comparisons = [
        _compare(f"root_authorized_keys.{field}", None, keys.get(field), scope=NEW)
        for field in ("path", "present", "count", "malformed", "error")
    ]
    comparisons.append(_compare("root_authorized_keys.keys", None, rows or None, scope=NEW))
    return comparisons


def _kernel_module_facts(snapshot: dict[str, Any]) -> list[FieldComparison]:
    modules = _dict(snapshot.get("kernel_modules"))
    present = {
        str(module.get("name")): module.get("loaded")
        for module in _rows(modules.get("modules"))
        if module.get("name")
    }
    comparisons = [
        _compare("kernel_modules.readable", None, modules.get("readable"), scope=NEW),
        _compare("kernel_modules.loaded_count", None, modules.get("loaded_count"), scope=NEW),
        _compare("kernel_modules.modules", None, present or None, scope=NEW, note=MODULE_SET_NOTE),
        _compare(
            "kernel_modules.nvidia.params",
            None,
            _dict(modules.get("nvidia_params")) or None,
            scope=NEW,
        ),
        _compare("kernel_modules.profiling_error", None, modules.get("profiling_error"), scope=NEW),
        _compare("kernel_modules.errors", None, modules.get("errors") or None, scope=NEW),
    ]
    return comparisons


def _dmi_overlay_facts(snapshot: dict[str, Any]) -> list[FieldComparison]:
    overlay = _dict(snapshot.get("dmi_overlay"))
    files = [
        {
            "path": file.get("path"),
            "kind": file.get("kind"),
            "mount_point": file.get("mount_point"),
            "fstype": file.get("fstype"),
            "symlink_target": file.get("symlink_target"),
        }
        for file in _rows(overlay.get("files"))
    ]
    return [
        _compare("dmi_overlay.fstype", None, overlay.get("fstype"), scope=NEW),
        _compare("dmi_overlay.mountinfo", None, overlay.get("mountinfo") or None, scope=NEW),
        _compare("dmi_overlay.files", None, files or None, scope=NEW),
    ]


def _boot_facts(snapshot: dict[str, Any]) -> list[FieldComparison]:
    secure = _dict(_dict(snapshot.get("boot")).get("secure_boot"))
    return [
        _compare("boot.secure_boot.present", None, bool(secure), scope=NEW),
        _compare("boot.secure_boot.enabled", None, secure.get("enabled"), scope=NEW),
        _compare("boot.secure_boot.path", None, secure.get("path"), scope=NEW),
        _compare("boot.secure_boot.error", None, secure.get("error"), scope=NEW),
    ]


def compare_security_snapshot(
    snapshot: dict[str, Any],
    *,
    specs: dict[str, Any],
    gpu_identity: Any = None,
    presented_key: str = "",
    ssh_username: str = "root",
    node_account_passed: bool = True,
    sshd_bootstrap_failed: bool | None = None,
    kernel_gpu_uuids: list[str] | None = None,
    kernel_gpu_view_source: str | None = None,
    kernel_gpu_foreign_mounts: list[str] | None = None,
) -> list[FieldComparison]:
    """Every compared field, in a stable order: parity first, then new and uncollected."""
    comparisons: list[FieldComparison] = []
    comparisons.extend(_dmi_parity(snapshot, specs))
    comparisons.extend(_identity_parity(snapshot, specs, gpu_identity))
    comparisons.extend(_host_key_parity(snapshot, presented_key))
    comparisons.extend(_login_parity(snapshot, ssh_username))
    comparisons.extend(
        _check_state_parity(
            sshd_bootstrap_failed=sshd_bootstrap_failed,
            node_account_passed=node_account_passed,
            kernel_gpu_uuids=kernel_gpu_uuids,
            kernel_gpu_view_source=kernel_gpu_view_source,
            kernel_gpu_foreign_mounts=kernel_gpu_foreign_mounts,
        )
    )
    comparisons.extend(_sshd_facts(snapshot))
    comparisons.extend(_account_facts(snapshot))
    comparisons.extend(_authorized_keys_facts(snapshot))
    comparisons.extend(_kernel_module_facts(snapshot))
    comparisons.extend(_dmi_overlay_facts(snapshot))
    comparisons.extend(_boot_facts(snapshot))
    comparisons.append(
        _compare("security.errors.count", None, len(_list(snapshot.get("errors"))), scope=NEW)
    )
    comparisons.append(_compare("security.raw.present", None, bool(snapshot.get("raw")), scope=NEW))
    return comparisons


def _capped(value: Any) -> Any:
    """A JSON-safe value for the log line; peer text capped like every other field."""
    if isinstance(value, str):
        return value[:VALUE_MAX_CHARS]
    if isinstance(value, list):
        return [_capped(item) for item in value[:LIST_MAX_ITEMS]]
    if isinstance(value, dict):
        return {
            str(key)[:VALUE_MAX_CHARS]: _capped(item)
            for key, item in list(value.items())[:LIST_MAX_ITEMS]
        }
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return str(value)[:VALUE_MAX_CHARS]


def default_client(ctx: Context, timeout_s: float) -> LiumdCollectClient:
    return LiumdCollectClient(ctx.config.validator_keypair, timeout_s=timeout_s)


class LiumdSecurityShadowCheck:
    """One sampled `liumd collect security`, compared field by field, logged only."""

    check_id = "host.observe.liumd_security_shadow"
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

        budget = float(settings.LIUMD_SECURITY_SHADOW_TIMEOUT_SECONDS)
        intent = build_collect_intent(
            executor_uuid=ctx.executor.uuid,
            miner_hotkey=ctx.miner_hotkey,
            domain=COLLECT_DOMAIN_SECURITY,
            deadline_s=executor_deadline_s(int(budget)),
        )
        try:
            answer = await self._client_factory(ctx, budget).collect_security(ctx.ssh, intent)
        except LiumdUnavailable as exc:
            logger.warning(
                _m(
                    "liumd security snapshot unavailable",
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
        state = ctx.state
        comparisons = compare_security_snapshot(
            answer.snapshot,
            specs=specs,
            gpu_identity=state.gpu_identity,
            presented_key=presented_host_key(ctx),
            ssh_username=ctx.executor.ssh_username,
            node_account_passed=ctx.node_account_passed,
            sshd_bootstrap_failed=await self._sshd_bootstrap_failed(ctx),
            kernel_gpu_uuids=state.kernel_gpu_uuids,
            kernel_gpu_view_source=state.kernel_gpu_view_source,
            kernel_gpu_foreign_mounts=state.kernel_gpu_foreign_mounts,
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
                "delivery": "liumd_collect_security",
                "round_trip_ms": answer.round_trip_ms,
                "parity_fields": counts[PARITY]["total"],
                "parity_mismatches": parity_bad,
                "new_fields": counts[NEW]["total"],
                "uncollected_fields": counts[UNCOLLECTED]["total"],
            },
        )
        return CheckResult(passed=True, event=event)

    async def _due(self, ctx: Context) -> bool:
        every = max(1, int(settings.LIUMD_SECURITY_SHADOW_EVERY_N_CYCLES))
        key = f"liumd_security_shadow_cycle:{ctx.executor.uuid}"
        counter = await ctx.services.redis.incr(key, ex=7 * 24 * 3600)
        return counter % every == 0

    @staticmethod
    async def _sshd_bootstrap_failed(ctx: Context) -> bool | None:
        """The filler's sshd stamp, as `SshdBootstrapCheck` reads it: value present or not."""
        try:
            key = sshd_bootstrap_failed_key(ctx.miner_hotkey, ctx.executor.uuid)
            stamp = await ctx.services.redis.get(key)
        except Exception:  # noqa: BLE001 — the stamp is evidence only; a read error is not a sample
            return None
        return stamp is not None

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
