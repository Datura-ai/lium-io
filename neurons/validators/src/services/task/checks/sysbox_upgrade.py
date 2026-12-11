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
OUTCOME_FILE = "/var/lib/lium/sysbox-upgrade.outcome"
# Asked before the script is sent: a host that will not run it never reads its stdin, so sending the script there
# races the channel close and a skip came back as a failed launch. Also returns the last unattended run's outcome
# line (the script writes it on exit). The script records its attempt in ATTEMPT_FILE and allows one a day.
# An Engy container is a default job, not a rental, so host_may_be_rented does not see it; the upgrade kills it and
# it cannot start again. .Config.Image: `docker ps` shows an image id once the tag has moved to a newer image; a
# capped create runs the image ID, so the requested name is read from its labels (io.lium.image) too.
PRECHECK_COMMAND = (
    "if command -v nsenter >/dev/null 2>&1; then nsenter -t 1 -m -- sh -c '"
    f'echo "last_outcome $(head -c 200 {OUTCOME_FILE} 2>/dev/null)"; '
    f'if [ -n "$(find {ATTEMPT_FILE} -mmin -1440 2>/dev/null)" ]; then echo upgrade_skipped attempted_today; '
    f'elif docker inspect --format "{{{{.Config.Image}}}} {{{{json .Config.Labels}}}}" $(docker ps -q) | grep -q {ENGY_IMAGE}; '
    "then echo upgrade_skipped engy_container_runs; "
    "else echo upgrade_ready; fi"
    "' 2>/dev/null || echo upgrade_failed precheck; else echo upgrade_skipped no_nsenter; fi"
)
# a host unit, not a child of this session: the upgrade stops the executor container this session runs through.
# mv, not a write in place: a unit still running reads the old file. systemd-run refuses a unit name still in use.
LAUNCH_COMMAND = (
    "nsenter -t 1 -m -- sh -c '"
    f"mkdir -p /var/lib/lium && cat > {HOST_SCRIPT}.new && mv {HOST_SCRIPT}.new {HOST_SCRIPT} && "
    f"systemd-run --quiet --collect --unit={UNIT} bash {HOST_SCRIPT} --upgrade-sysbox && echo upgrade_launched"
    "' 2>/dev/null || echo upgrade_failed launch"
)
PRECHECK_TIMEOUT_SECONDS = 30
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


def _ascii(text: str) -> str:
    return re.sub(r"[^\x20-\x7e]", "?", text).strip()[:200]


async def _precheck(ssh) -> tuple[str, str]:
    """(answer, last outcome): answer is "upgrade_ready", "upgrade_skipped <why>" or "failed <why>". Never raises."""
    try:
        res = await ssh.run(PRECHECK_COMMAND, timeout=PRECHECK_TIMEOUT_SECONDS, check=False)
    except Exception as exc:  # noqa: BLE001
        return _ascii(f"failed ssh {exc!r}"), ""
    lines = (getattr(res, "stdout", "") or "").strip().splitlines()
    outcome = next((ln.removeprefix("last_outcome") for ln in lines if ln.startswith("last_outcome")), "")
    return (_ascii(lines[-1]) if lines else "failed no_answer"), _ascii(outcome)


def _version(text: object) -> tuple[int, ...] | None:
    match = _VERSION.search(text) if isinstance(text, str) else None
    return tuple(int(part) for part in match.groups()) if match else None


class SysboxUpgradeCheck:
    """Start the bundled setup script's unattended Sysbox upgrade on a host with no rental whose Sysbox is older than
    that script pins. After the score: the script waits for this cycle's containers to go, then stops the
    executor. The next cycle's scrape shows the result, and its event carries the last run's outcome line
    (last_outcome); the host allows one attempt per version a day. Non-fatal.
    SYSBOX_UPGRADE all spreads the fleet over 48 hours (in_slot); a hotkey on SYSBOX_UPGRADE_HOTKEYS does not wait."""

    check_id = "executor.validate.sysbox_upgrade"
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        shipped = setup_script()
        pinned = _version(_PINNED.search(shipped[0]).group(1)) if shipped and _PINNED.search(shipped[0]) else None
        installed = _version((ctx.state.specs or {}).get("sysbox_version"))
        mode = settings.SYSBOX_UPGRADE
        what: dict = {"installed": installed, "pinned": pinned, "mode": mode}
        if installed is None or pinned is None or installed >= pinned:
            return CheckResult(passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what=what))
        allowlist = {h.strip() for h in settings.SYSBOX_UPGRADE_HOTKEYS.split(",") if h.strip()}
        wanted = (mode != "off" and ctx.miner_hotkey in allowlist) or (mode == "all" and in_slot(ctx.executor.uuid))
        if not wanted or host_may_be_rented(ctx):
            return CheckResult(passed=True, event=render_message(Msg.OUTDATED, ctx=ctx, check_id=self.check_id, what=what))
        answer, what["last_outcome"] = await _precheck(ctx.ssh)
        what["launch"] = answer
        if answer == "upgrade_ready":
            what["launch"] = await run_setup_option(ctx.ssh, shipped[0], LAUNCH_COMMAND)
        if what["launch"] == "upgrade_launched":
            template = Msg.LAUNCHED
        else:
            template = Msg.OUTDATED if what["launch"].startswith("upgrade_skipped ") else Msg.LAUNCH_FAILED
        return CheckResult(passed=True, event=render_message(template, ctx=ctx, check_id=self.check_id, what=what))
