"""The open failure of a check that keeps only its passes: a failing node is measured live on every run."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, replace

from pydantic import TypeAdapter, ValidationError

from core.utils import _m, get_extra_info

from .check_schedule import node_key
from .pipeline import Context

logger = logging.getLogger(__name__)

# counted from the first failure, so a Recheck right after it cannot confirm it; less than two cycles, so the third
# wave confirms it even when it comes a little early
CONFIRM_AFTER_SECONDS = 25 * 60
# an upload the endpoint answers with an HTTP error (a Cloudflare 429) is the endpoint's: it holds a standing failure
# for at most this many readings in a row, then the downloads decide (DAH-6887)
UPLOAD_HTTP_ERROR_READINGS_HELD = 3
_REDIS_PREFIX = "failure_streak"
_REDIS_TTL_SECONDS = 7 * 24 * 3600


@dataclass(frozen=True)
class FailureStreak:
    first_failed_at: float | None = None
    # failed again CONFIRM_AFTER_SECONDS or more after first_failed_at; stands until the streak ends
    confirmed: bool = False
    upload_http_errors_in_a_row: int = 0

    def after_failure(self, now: float) -> FailureStreak:
        if self.first_failed_at is None:
            return FailureStreak(first_failed_at=now)
        confirmed = self.confirmed or now - self.first_failed_at >= CONFIRM_AFTER_SECONDS
        return FailureStreak(first_failed_at=self.first_failed_at, confirmed=confirmed)

    def after_no_verdict(self, *, upload_refused: bool) -> FailureStreak:
        upload_http_errors = self.upload_http_errors_in_a_row + 1 if upload_refused else 0
        if upload_http_errors > UPLOAD_HTTP_ERROR_READINGS_HELD:
            return FailureStreak()
        return replace(self, upload_http_errors_in_a_row=upload_http_errors)


_STREAK_ADAPTER = TypeAdapter(FailureStreak)


class FailureStreaks:
    # In Redis, written right after each reading: a restart in the middle of a cycle must not lose a failure.
    def __init__(self, check_id: str):
        self.check_id = check_id

    def key(self, node: str) -> str:
        return f"{_REDIS_PREFIX}:{self.check_id}:{node}"

    async def read(self, ctx: Context) -> FailureStreak | None:
        # None when Redis cannot be read
        try:
            streak_json = await ctx.services.redis.get(self.key(node_key(ctx.miner_hotkey, ctx.executor.uuid)))
        except Exception:
            self._warn(ctx, "Failure streak unreadable in Redis")
            return None
        if streak_json is None:
            return FailureStreak()
        try:
            return _STREAK_ADAPTER.validate_json(streak_json)
        except ValidationError:
            return FailureStreak()  # saved by a build that wrote it differently

    async def write(self, ctx: Context, streak: FailureStreak) -> None:
        key = self.key(node_key(ctx.miner_hotkey, ctx.executor.uuid))
        try:
            await ctx.services.redis.set(key, json.dumps(asdict(streak)), ex=_REDIS_TTL_SECONDS)
        except Exception:
            self._warn(ctx, "Failure streak not recorded in Redis")

    def _warn(self, ctx: Context, text: str) -> None:
        extra = get_extra_info({**ctx.default_extra, "check_id": self.check_id})
        logger.warning(_m(text, extra=extra), exc_info=True)
