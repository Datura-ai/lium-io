from __future__ import annotations

import hashlib
import re
import time

from core.config import settings

from ..messages import SysboxUpgradeMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .sysbox_layer_reset import host_may_be_rented, run_setup_option, setup_script

UNIT = "lium-sysbox-upgrade"
HOST_SCRIPT = "/var/lib/lium/sysbox-upgrade.sh"
ATTEMPT_FILE = "/var/lib/lium/sysbox-upgrade.attempt"
ENGY_IMAGE = "engy-golden-serve"
# a host unit, not a child of this session: the upgrade stops the executor container this session runs through.
# mv, not a write in place: a unit still running reads the old file. systemd-run refuses a unit name still in use.
# An Engy container is a default job, not a rental, so host_may_be_rented does not see it; the upgrade kills it and
# it cannot start again. .Config.Image: `docker ps` shows an image id once the tag has moved to a newer image.
# The script records its attempt in ATTEMPT_FILE and allows one a day; asking here keeps a host that cannot upgrade
# from being handed the script every cycle.
LAUNCH_COMMAND = (
    "if command -v nsenter >/dev/null 2>&1; then nsenter -t 1 -m -- sh -c '"
    f'if [ -n "$(find {ATTEMPT_FILE} -mmin -1440 2>/dev/null)" ]; then echo upgrade_skipped attempted_today; '
    f'elif docker inspect --format "{{{{.Config.Image}}}}" $(docker ps -q) | grep -q {ENGY_IMAGE}; '
    "then echo upgrade_skipped engy_container_runs; else "
    f"mkdir -p /var/lib/lium && cat > {HOST_SCRIPT}.new && mv {HOST_SCRIPT}.new {HOST_SCRIPT} && "
    f"systemd-run --quiet --collect --unit={UNIT} bash {HOST_SCRIPT} --upgrade-sysbox && echo upgrade_launched; fi"
    "' 2>/dev/null || echo upgrade_failed launch; else echo upgrade_skipped no_nsenter; fi"
)
_VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)")
_PINNED = re.compile(r'^SYSBOX_VERSION="(\d+\.\d+\.\d+)"$', re.M)


# "all" does not reach every host at once: each host has one six-hour slot in every 48 hours, by its id, so a
# fault on some kind of host shows on an eighth of them while SYSBOX_UPGRADE can still be set to off. Six hours:
# the cycle that reads the Sysbox version and reaches this check comes to an idle host up to 3.5 hours apart
SLOT_SECONDS = 6 * 3600
SLOTS = 8


def in_slot(executor_uuid: str) -> bool:
    slot = int(hashlib.sha256(executor_uuid.encode()).hexdigest()[:8], 16) % SLOTS
    return slot == int(time.time() // SLOT_SECONDS) % SLOTS


def _version(text: object) -> tuple[int, ...] | None:
    match = _VERSION.search(text) if isinstance(text, str) else None
    return tuple(int(part) for part in match.groups()) if match else None


def pinned_sysbox_version(shipped: tuple[str, int] | None) -> tuple[int, ...] | None:
    match = _PINNED.search(shipped[0]) if shipped else None
    return _version(match.group(1)) if match else None


class SysboxUpgradeCheck:
    """Start the bundled setup script's unattended Sysbox upgrade on a host with no rental whose Sysbox is older than
    that script pins. After the score: the script waits for this cycle's containers to go, then stops the
    executor. The next cycle's scrape shows the result; the host allows one attempt per version a day. Non-fatal.
    SYSBOX_UPGRADE all spreads the fleet over 48 hours (in_slot); a hotkey on SYSBOX_UPGRADE_HOTKEYS does not wait."""

    check_id = "executor.validate.sysbox_upgrade"
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        shipped = setup_script()
        pinned = pinned_sysbox_version(shipped)
        installed = _version((ctx.state.specs or {}).get("sysbox_version"))
        mode = settings.SYSBOX_UPGRADE
        what: dict = {"installed": installed, "pinned": pinned, "mode": mode}
        if installed is None or pinned is None or installed >= pinned:
            return CheckResult(passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what=what))
        allowlist = {h.strip() for h in settings.SYSBOX_UPGRADE_HOTKEYS.split(",") if h.strip()}
        wanted = (mode != "off" and ctx.miner_hotkey in allowlist) or (mode == "all" and in_slot(ctx.executor.uuid))
        if not wanted or host_may_be_rented(ctx):
            return CheckResult(passed=True, event=render_message(Msg.OUTDATED, ctx=ctx, check_id=self.check_id, what=what))
        what["launch"] = await run_setup_option(ctx.ssh, shipped[0], LAUNCH_COMMAND)
        if what["launch"] == "upgrade_launched":
            template = Msg.LAUNCHED
        else:
            template = Msg.OUTDATED if what["launch"].startswith("upgrade_skipped ") else Msg.LAUNCH_FAILED
        return CheckResult(passed=True, event=render_message(template, ctx=ctx, check_id=self.check_id, what=what))
