from __future__ import annotations

from ..messages import DiskHealthMessages as Msg
from ..messages import MessageTemplate, render_message
from ..pipeline import CheckResult, Context


def disk_health_message(specs: dict) -> tuple[MessageTemplate, dict]:
    # A missing reading, an unwritable disk and a healthy disk have distinct events.
    health = specs.get("disk_health")
    if not isinstance(health, dict):
        return Msg.UNKNOWN, {"scrape_error": specs.get("disk_health_scrape_error")}
    read_only_mounts = health.get("read_only_mounts") or []
    if read_only_mounts or health.get("write_probe") == "failed":
        return Msg.NOT_WRITABLE, {
            "docker_root_dir": health.get("docker_root_dir"),
            "read_only_mounts": read_only_mounts,
            "write_probe": health.get("write_probe"),
            "write_probe_error": health.get("write_probe_error"),
        }
    return Msg.OK, {"docker_root_dir": health.get("docker_root_dir"), "write_probe": health.get("write_probe")}


class DiskHealthCheck:
    """Report whether the disk that holds the containers still takes writes (DAH-2928).

    Pure-data: reads ``specs.disk_health`` as MachineSpecScrapeCheck left it, so it runs right
    after the GPU spec checks and before the rented short-circuit, for rented and idle executors
    alike. Observe-only, non-fatal: a docker root that is mounted read-only or refuses writes with
    EROFS/EIO/ENOSPC/EDQUOT cannot start a container, and the check says so with a warning event,
    but the score is not changed - a false reading here would zero rented and idle executors
    fleet-wide, so the reading is proven on live executors first.
    """

    check_id = "executor.validate.disk_health"
    replays_after_session_drop = True
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        template, what = disk_health_message(ctx.state.specs or {})
        return CheckResult(passed=True, event=render_message(template, ctx=ctx, check_id=self.check_id, what=what))
