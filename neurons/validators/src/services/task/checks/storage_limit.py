"""STORAGE_LIMIT: a node whose Docker cannot cap a container's disk.

Without a per-container storage limit (``docker run --storage-opt size=...``, overlay2 on xfs with ``pquota``) a
renter who fills the container's disk fills the host's ``/var/lib/docker``: the host and every pod on it go down
(18 Oct 2026, serdkey node 4837fec9). The scrape records the probe's verdict as ``specs.storage_limit_supported``.

Pure data, no SSH. A node without the limit gets the STORAGE_LIMIT_MISSING warning, score unchanged. It runs right
after the scrape, before the rented short-circuit, like GpuThermalThrottleCheck.
"""

from __future__ import annotations

from ..messages import StorageLimitMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context


class StorageLimitCheck:
    """Warn about a node that cannot cap a container's disk."""

    check_id = "storage.validate.limit_supported"
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        specs = ctx.state.specs or {}
        if specs.get("storage_limit_supported") is True:
            return CheckResult(
                passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id)
            )

        what = {
            "storage_limit_supported": False,
            "detail": str(specs.get("storage_limit_scrape_error") or "")[:300] or None,
        }
        return CheckResult(
            passed=True,
            event=render_message(Msg.MISSING, ctx=ctx, check_id=self.check_id, what=what),
        )
