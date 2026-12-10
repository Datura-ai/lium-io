"""The early liumd facts read, and the binary refresh that precedes it.

`MachineSpecScrapeCheck` starts this right after machine_scrape so liumd's docker and ports read
happen once, against the same containers, and the scrape awaits the answer. liumd is the only
source of the machine-scrape document: a refused or failed read fails the check. The host, rentals
and docker snapshots are optional typed reads beside it; a failed one leaves the state field None
and its consumers keep their SSH path.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from services.executor_api_client import (
    COLLECT_DOMAIN_DOCKER,
    COLLECT_DOMAIN_HOST,
    COLLECT_DOMAIN_RENTALS,
    COLLECT_DOMAIN_SECURITY,
    DETAIL_MAX_CHARS,
    LiumdAnswer,
    LiumdUnavailable,
    build_collect_intent,
    build_intent,
    executor_deadline_s,
)
from services.liumd_binary_refresh import ensure_liumd_binary, refresh_liumd_from_answer
from services.liumd_exec_client import (
    LiumdCollectClient,
    LiumdCollectSnapshot,
    LiumdExecClient,
    LiumdHostSnapshot,
    LiumdRentalsSnapshot,
    LiumdSecuritySnapshot,
)

from core.config import settings
from core.utils import _m, get_extra_info

from .pipeline import Context

logger = logging.getLogger(__name__)


def start_liumd_facts(
    ctx: Context, client_factory: Callable[[Context, float], Any] | None = None
) -> asyncio.Task | None:
    """Start liumd's docker and ports read in the background right after machine_scrape, so both
    read the same containers; the scrape awaits it. None when the node has no validator key to
    sign the intent with."""
    try:
        if ctx.config.validator_keypair is None:
            return None
        return asyncio.create_task(_facts_only(ctx, client_factory or _default_client))
    except Exception as exc:  # noqa: BLE001 — a start failure returns None; the scrape check then fails
        logger.warning(
            _m(
                "liumd facts read not started",
                extra=get_extra_info(
                    {
                        **ctx.default_extra,
                        "error": f"{type(exc).__name__}: {exc}"[:DETAIL_MAX_CHARS],
                    }
                ),
            )
        )
        return None


async def _facts_only(ctx: Context, client_factory: Callable[[Context, float], Any]) -> Any:
    """The liumd answer to a facts-only intent, or the LiumdUnavailable it failed with."""
    budget = float(settings.LIUMD_SHADOW_TIMEOUT_SECONDS)

    def make_intent() -> dict[str, Any]:
        intent = build_intent(
            executor_uuid=ctx.executor.uuid,
            miner_hotkey=ctx.miner_hotkey,
            matmul=None,
            verifyx=None,
            parallel_gpu=False,
            deadline_s=executor_deadline_s(int(budget)),
        )
        intent["steps"]["inspector"] = False
        return intent

    try:
        answer = await client_factory(ctx, budget).run(ctx.ssh, make_intent())
    except LiumdUnavailable as exc:
        answer = exc
    except Exception as exc:  # noqa: BLE001 — the task is awaited later; never fail the cycle
        return LiumdUnavailable("internal_error", f"{type(exc).__name__}: {exc}"[:DETAIL_MAX_CHARS])

    if not settings.LIUMD_BINARY_REFRESH_ENABLED:
        return answer
    if isinstance(answer, LiumdAnswer):
        refresh = await refresh_liumd_from_answer(
            ctx, answer.build_sha, answer.target, budget_seconds=budget
        )
    else:
        refresh = await ensure_liumd_binary(ctx, budget_seconds=budget)
    if refresh is None:
        return answer
    if refresh.skipped:
        logger.warning(
            _m(
                "liumd binary refresh skipped; using the local binary",
                extra=get_extra_info({**ctx.default_extra, "detail": refresh.detail[:300]}),
            )
        )
        return answer
    if not refresh.ok:
        logger.warning(
            _m(
                "liumd binary refresh failed",
                extra=get_extra_info({**ctx.default_extra, "detail": refresh.detail[:300]}),
            )
        )
        return LiumdUnavailable("binary_refresh_failed", refresh.detail[:DETAIL_MAX_CHARS])
    if not refresh.changed:
        return answer
    logger.info(
        _m(
            "liumd binary refreshed",
            extra=get_extra_info({**ctx.default_extra, "build_sha": refresh.build_sha}),
        )
    )
    try:
        return await client_factory(ctx, budget).run(ctx.ssh, make_intent())
    except LiumdUnavailable as exc:
        return exc
    except Exception as exc:  # noqa: BLE001 — the task is awaited later; never fail the cycle
        return LiumdUnavailable("internal_error", f"{type(exc).__name__}: {exc}"[:DETAIL_MAX_CHARS])


def _default_client(ctx: Context, timeout_s: float) -> LiumdExecClient:
    return LiumdExecClient(ctx.config.validator_keypair, timeout_s=timeout_s)


def start_liumd_host_snapshot(
    ctx: Context, client_factory: Callable[[Context, float], Any] | None = None
) -> asyncio.Task | None:
    """Start the typed host snapshot read beside the facts read; None when nothing needs it."""
    if not (settings.LIUMD_SNAPSHOT_SHADOW_ENABLED or settings.VALIDATOR_LIUMD_HOST_FACTS):
        return None
    if ctx.config.validator_keypair is None:
        return None
    try:
        return asyncio.create_task(_host_snapshot(ctx, client_factory or _default_collect_client))
    except Exception as exc:  # noqa: BLE001 — a start failure leaves the snapshot absent
        logger.warning(
            _m(
                "liumd host snapshot not started",
                extra=get_extra_info(
                    {
                        **ctx.default_extra,
                        "error": f"{type(exc).__name__}: {exc}"[:DETAIL_MAX_CHARS],
                    }
                ),
            )
        )
        return None


async def _host_snapshot(ctx: Context, client_factory) -> dict[str, Any] | None:
    budget = float(settings.LIUMD_SNAPSHOT_TIMEOUT_SECONDS)
    intent = build_collect_intent(
        executor_uuid=ctx.executor.uuid,
        miner_hotkey=ctx.miner_hotkey,
        domain=COLLECT_DOMAIN_HOST,
        deadline_s=max(5, min(600, int(budget) - 30)),
    )
    try:
        answer = await client_factory(ctx, budget).collect_host(ctx.ssh, intent)
    except LiumdUnavailable as exc:
        logger.warning(
            _m(
                "liumd host snapshot unavailable",
                extra=get_extra_info(
                    {
                        **ctx.default_extra,
                        "reason": exc.reason,
                        "detail": exc.detail[:DETAIL_MAX_CHARS],
                    }
                ),
            )
        )
        return None
    except Exception as exc:  # noqa: BLE001 — the snapshot is optional; never fail the cycle
        logger.warning(
            _m(
                "liumd host snapshot failed",
                extra=get_extra_info(
                    {
                        **ctx.default_extra,
                        "error": f"{type(exc).__name__}: {exc}"[:DETAIL_MAX_CHARS],
                    }
                ),
            )
        )
        return None
    if not isinstance(answer, LiumdHostSnapshot):
        logger.warning(
            _m(
                "liumd host snapshot refused",
                extra=get_extra_info(
                    {
                        **ctx.default_extra,
                        "detail": (answer.detail or answer.error)[:DETAIL_MAX_CHARS],
                    }
                ),
            )
        )
        return None
    return _snapshot_envelope(answer)


def _snapshot_envelope(answer: Any) -> dict[str, Any]:
    return {
        "snapshot": answer.snapshot,
        "nonce": answer.nonce,
        "executor_uuid": answer.executor_uuid,
        "collected_at": answer.collected_at,
        "elapsed_ms": answer.elapsed_ms,
        "build_sha": answer.build_sha,
        "round_trip_ms": answer.round_trip_ms,
    }


def start_liumd_rentals_snapshot(
    ctx: Context, client_factory: Callable[[Context, float], Any] | None = None
) -> asyncio.Task | None:
    """Start the typed rentals snapshot read beside the host snapshot; None when nothing needs it."""
    if not (settings.LIUMD_RENTALS_SHADOW_ENABLED or settings.VALIDATOR_LIUMD_RENTALS):
        return None
    if ctx.config.validator_keypair is None:
        return None
    try:
        return asyncio.create_task(
            _rentals_snapshot(ctx, client_factory or _default_collect_client)
        )
    except Exception as exc:  # noqa: BLE001 — a start failure leaves the snapshot absent
        logger.warning(
            _m(
                "liumd rentals snapshot not started",
                extra=get_extra_info(
                    {
                        **ctx.default_extra,
                        "error": f"{type(exc).__name__}: {exc}"[:DETAIL_MAX_CHARS],
                    }
                ),
            )
        )
        return None


async def _rentals_snapshot(ctx: Context, client_factory) -> dict[str, Any] | None:
    budget = float(settings.LIUMD_RENTALS_SHADOW_TIMEOUT_SECONDS)
    intent = build_collect_intent(
        executor_uuid=ctx.executor.uuid,
        miner_hotkey=ctx.miner_hotkey,
        domain=COLLECT_DOMAIN_RENTALS,
        deadline_s=executor_deadline_s(int(budget)),
    )
    try:
        answer = await client_factory(ctx, budget).collect_rentals(ctx.ssh, intent)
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
        return None
    except Exception as exc:  # noqa: BLE001 — the snapshot is optional; never fail the cycle
        logger.warning(
            _m(
                "liumd rentals snapshot failed",
                extra=get_extra_info(
                    {
                        **ctx.default_extra,
                        "error": f"{type(exc).__name__}: {exc}"[:DETAIL_MAX_CHARS],
                    }
                ),
            )
        )
        return None
    if not isinstance(answer, LiumdRentalsSnapshot):
        logger.warning(
            _m(
                "liumd rentals snapshot refused",
                extra=get_extra_info(
                    {
                        **ctx.default_extra,
                        "detail": (answer.detail or answer.error)[:DETAIL_MAX_CHARS],
                    }
                ),
            )
        )
        return None
    return _snapshot_envelope(answer)


def start_liumd_docker_snapshot(
    ctx: Context, client_factory: Callable[[Context, float], Any] | None = None
) -> asyncio.Task | None:
    """Start the typed docker snapshot read beside the facts read; None when nothing needs it."""
    if not (settings.LIUMD_DOCKER_SHADOW_ENABLED or settings.VALIDATOR_LIUMD_DOCKER):
        return None
    if ctx.config.validator_keypair is None:
        return None
    try:
        return asyncio.create_task(_docker_snapshot(ctx, client_factory or _default_collect_client))
    except Exception as exc:  # noqa: BLE001 — a start failure leaves the snapshot absent
        logger.warning(
            _m(
                "liumd docker snapshot not started",
                extra=get_extra_info(
                    {
                        **ctx.default_extra,
                        "error": f"{type(exc).__name__}: {exc}"[:DETAIL_MAX_CHARS],
                    }
                ),
            )
        )
        return None


async def _docker_snapshot(ctx: Context, client_factory) -> dict[str, Any] | None:
    budget = float(settings.LIUMD_DOCKER_SHADOW_TIMEOUT_SECONDS)
    intent = build_collect_intent(
        executor_uuid=ctx.executor.uuid,
        miner_hotkey=ctx.miner_hotkey,
        domain=COLLECT_DOMAIN_DOCKER,
        deadline_s=executor_deadline_s(int(budget)),
    )
    try:
        answer = await client_factory(ctx, budget).collect_docker(ctx.ssh, intent)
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
        return None
    except Exception as exc:  # noqa: BLE001 — the snapshot is optional; never fail the cycle
        logger.warning(
            _m(
                "liumd docker snapshot failed",
                extra=get_extra_info(
                    {
                        **ctx.default_extra,
                        "error": f"{type(exc).__name__}: {exc}"[:DETAIL_MAX_CHARS],
                    }
                ),
            )
        )
        return None
    if not isinstance(answer, LiumdCollectSnapshot):
        logger.warning(
            _m(
                "liumd docker snapshot refused",
                extra=get_extra_info(
                    {
                        **ctx.default_extra,
                        "detail": (answer.detail or answer.error)[:DETAIL_MAX_CHARS],
                    }
                ),
            )
        )
        return None
    return _snapshot_envelope(answer)


def _default_collect_client(ctx: Context, timeout_s: float) -> LiumdCollectClient:
    return LiumdCollectClient(ctx.config.validator_keypair, timeout_s=timeout_s)


def stored_security_snapshot(ctx: Context) -> dict[str, Any] | None:
    """The typed security snapshot stored this cycle, or None when it was not collected."""
    collected = ctx.state.security_snapshot
    if not isinstance(collected, dict):
        return None
    snapshot = collected.get("snapshot")
    return snapshot if isinstance(snapshot, dict) else None


def start_liumd_security_snapshot(
    ctx: Context, client_factory: Callable[[Context, float], Any] | None = None
) -> asyncio.Task | None:
    """Start the typed security snapshot read beside the host snapshot; None when nothing needs it."""
    if not (settings.LIUMD_SECURITY_SHADOW_ENABLED or settings.VALIDATOR_LIUMD_SECURITY):
        return None
    if ctx.config.validator_keypair is None:
        return None
    try:
        return asyncio.create_task(
            _security_snapshot(ctx, client_factory or _default_collect_client)
        )
    except Exception as exc:  # noqa: BLE001 — a start failure leaves the snapshot absent
        logger.warning(
            _m(
                "liumd security snapshot not started",
                extra=get_extra_info(
                    {
                        **ctx.default_extra,
                        "error": f"{type(exc).__name__}: {exc}"[:DETAIL_MAX_CHARS],
                    }
                ),
            )
        )
        return None


async def _security_snapshot(ctx: Context, client_factory) -> dict[str, Any] | None:
    budget = float(settings.LIUMD_SECURITY_SHADOW_TIMEOUT_SECONDS)
    intent = build_collect_intent(
        executor_uuid=ctx.executor.uuid,
        miner_hotkey=ctx.miner_hotkey,
        domain=COLLECT_DOMAIN_SECURITY,
        deadline_s=executor_deadline_s(int(budget)),
    )
    try:
        answer = await client_factory(ctx, budget).collect_security(ctx.ssh, intent)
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
        return None
    except Exception as exc:  # noqa: BLE001 — the snapshot is optional; never fail the cycle
        logger.warning(
            _m(
                "liumd security snapshot failed",
                extra=get_extra_info(
                    {
                        **ctx.default_extra,
                        "error": f"{type(exc).__name__}: {exc}"[:DETAIL_MAX_CHARS],
                    }
                ),
            )
        )
        return None
    if not isinstance(answer, LiumdSecuritySnapshot):
        logger.warning(
            _m(
                "liumd security snapshot refused",
                extra=get_extra_info(
                    {
                        **ctx.default_extra,
                        "detail": (answer.detail or answer.error)[:DETAIL_MAX_CHARS],
                    }
                ),
            )
        )
        return None
    return _snapshot_envelope(answer)
