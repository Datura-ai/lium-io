from __future__ import annotations

import logging
from datetime import UTC, datetime

from core.config import settings
from core.utils import _m, get_extra_info

from ..messages import ReclaimableSecureMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .banned_provider import has_live_rental
from .rented_mid_cycle import POD_UNKNOWN, renter_pod_created_since_cycle_start

logger = logging.getLogger(__name__)

RECLAIMABLE_PURCHASE_TYPES = frozenset({"spot", "preemptible"})
# counted from the last time the node itself reported such a type
REMEMBERED_SECONDS = 30 * 24 * 3600


class ReclaimableSecureCheck:
    """DAH-8895: a Secure node on a machine its cloud can take back at any time fails while nobody rents it. Before the
    rented short-circuit, so a type reported during a rental is remembered; the rented node itself always passes.
    Before RECLAIMABLE_SECURE_ENFORCE_FROM: only logged."""

    check_id = "executor.validate.reclaimable_secure"
    fatal = True

    async def run(self, ctx: Context) -> CheckResult:
        purchase_type = await self._purchase_type(ctx)
        if purchase_type in RECLAIMABLE_PURCHASE_TYPES and _is_secure(ctx) and not await self._is_rented(ctx):
            enforced = datetime.now(UTC) >= settings.RECLAIMABLE_SECURE_ENFORCE_FROM
            logger.info(
                _m(
                    "RECLAIMABLE_SECURE_NODE",
                    extra=get_extra_info({**ctx.default_extra, "purchase_type": purchase_type, "enforced": enforced}),
                )
            )
            if enforced:
                # the node keeps its verification, so it lists again on its first check as Spot or Flex
                event = render_message(
                    Msg.REJECTED, ctx=ctx, check_id=self.check_id, what={"purchase_type": purchase_type}
                )
                return CheckResult(passed=False, event=event)
        return CheckResult(passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what={}))

    async def _purchase_type(self, ctx: Context) -> str | None:
        """The type the node reports; without an answer, the reclaimable one it reported before."""
        reading = (ctx.state.specs or {}).get("cloud_purchase")
        reported = str(reading.get("purchase_type")) if isinstance(reading, dict) else "unknown"
        key = f"reclaimable_purchase:{ctx.miner_hotkey}:{ctx.executor.uuid}"
        try:
            if reported == "unknown":
                stored = await ctx.services.redis.get(key)
                return stored.decode() if isinstance(stored, bytes) else stored
            if settings.DRY_RUN:  # shares Redis with the live validator
                return reported
            if reported in RECLAIMABLE_PURCHASE_TYPES:
                await ctx.services.redis.set(key, reported, ex=REMEMBERED_SECONDS)
            else:
                await ctx.services.redis.delete(key)
        except Exception:  # noqa: BLE001 - without the store only this cycle's own answer counts
            logger.warning(_m("Stored purchase type not read or written", extra=get_extra_info(ctx.default_extra)))
        return reported

    async def _is_rented(self, ctx: Context) -> bool:
        # a rent since the cycle started, or one that cannot be read, counts: a customer's node never fails here
        return has_live_rental(ctx) or await renter_pod_created_since_cycle_start(ctx, POD_UNKNOWN) is not None


def _is_secure(ctx: Context) -> bool:
    rented_data = ctx.state.rented_data
    config = rented_data.executor_configs.get(str(ctx.executor.uuid)) if rented_data else None
    return config is not None and config.tier == "secure"
