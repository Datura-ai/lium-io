"""The early liumd facts read, and the binary refresh that precedes it.

`MachineSpecScrapeCheck` starts this right after machine_scrape so liumd's docker and ports read
happen once, against the same containers, and the scrape awaits the answer. liumd is the only
source of the machine-scrape document: a refused or failed read fails the check.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable

from services.liumd_binary_refresh import ensure_liumd_binary, refresh_liumd_from_answer
from services.liumd_exec_client import LiumdExecClient
from services.local_verify_client import (
    DETAIL_MAX_CHARS,
    LocalVerifyAnswer,
    LocalVerifyUnavailable,
    build_intent,
    executor_deadline_s,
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
                extra=get_extra_info({**ctx.default_extra, "error": f"{type(exc).__name__}: {exc}"[:DETAIL_MAX_CHARS]}),
            )
        )
        return None


async def _facts_only(ctx: Context, client_factory: Callable[[Context, float], Any]) -> Any:
    """The liumd answer to a facts-only intent, or the LocalVerifyUnavailable it failed with."""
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
    except LocalVerifyUnavailable as exc:
        answer = exc
    except Exception as exc:  # noqa: BLE001 — the task is awaited later; never fail the cycle
        return LocalVerifyUnavailable("internal_error", f"{type(exc).__name__}: {exc}"[:DETAIL_MAX_CHARS])

    if not settings.LIUMD_BINARY_REFRESH_ENABLED:
        return answer
    if isinstance(answer, LocalVerifyAnswer):
        refresh = await refresh_liumd_from_answer(
            ctx, answer.build_sha, answer.target, budget_seconds=budget
        )
    else:
        refresh = await ensure_liumd_binary(ctx, budget_seconds=budget)
    if refresh is None:
        return answer
    if refresh.refused:
        # not a network miss: the published manifest failed its signature or would roll liumd back. The node is not
        # at fault, so it keeps its local binary; with none there is nothing to run
        logger.error(
            _m(
                "liumd manifest REFUSED; nothing installed, keeping the local binary",
                extra=get_extra_info(
                    {**ctx.default_extra, "detail": refresh.detail[:300], "alert": "liumd_manifest_refused"}
                ),
            )
        )
        if not refresh.build_sha:
            return LocalVerifyUnavailable("binary_refresh_failed", refresh.detail[:DETAIL_MAX_CHARS])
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
        return LocalVerifyUnavailable("binary_refresh_failed", refresh.detail[:DETAIL_MAX_CHARS])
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
    except LocalVerifyUnavailable as exc:
        return exc
    except Exception as exc:  # noqa: BLE001 — the task is awaited later; never fail the cycle
        return LocalVerifyUnavailable("internal_error", f"{type(exc).__name__}: {exc}"[:DETAIL_MAX_CHARS])


def _default_client(ctx: Context, timeout_s: float) -> LiumdExecClient:
    return LiumdExecClient(ctx.config.validator_keypair, timeout_s=timeout_s)
