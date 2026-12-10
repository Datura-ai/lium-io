from __future__ import annotations

import json
import re
from functools import cache

from core.config import settings

from ..messages import SysboxRuntimeWrapperMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .sysbox_layer_reset import HOST_COMMAND, SETUP_SCRIPT_PATHS, run_setup_option

READ_TIMEOUT_SECONDS = 20
MAX_EVENTS = 20
WRAPPER = "/usr/local/sbin/lium-sysbox-runc"
WRAPPER_LOG = "/var/log/lium/sysbox-runc.jsonl"
# the daemon.json the install changed (dockerd --config-file), recorded by the install
DAEMON_JSON_FILE = "/etc/lium/sysbox-runc.daemon-json"
# In the host mount namespace: the installed wrapper's version (0 unless the daemon.json Docker reads points at it: the
# setup script's own run rewrites that path), then the wrapper's log lines since the last read. The log is moved aside
# before it is read, so each line is read once; a line written between the cat and the rm is lost.
READ_COMMAND = (
    "if command -v nsenter >/dev/null 2>&1; then nsenter -t 1 -m -- sh -c '"
    f"v=$(sed -n 2p {WRAPPER} 2>/dev/null | sed -n \"s/^# lium-sysbox-runc-version=\\([0-9]\\{{1,5\\}}\\)$/\\1/p\"); "
    f"c=$(cat {DAEMON_JSON_FILE} 2>/dev/null); "
    f"grep -qs \"\\\"{WRAPPER}\\\"\" \"${{c:-/etc/docker/daemon.json}}\" || v=0; echo \"version ${{v:-0}}\"; "
    f"f={WRAPPER_LOG}; [ -s $f ] && mv -f $f $f.read; cat $f.read 2>/dev/null; rm -f $f.read"
    "' 2>/dev/null || echo read_failed; else echo read_failed; fi"
)
INSTALL_COMMAND = HOST_COMMAND.format(option="--install-runtime-wrapper")
REMOVE_COMMAND = HOST_COMMAND.format(option="--remove-runtime-wrapper")
EVENTS = {"shifted_back": Msg.SHIFTED_BACK, "create_refused": Msg.CREATE_REFUSED, "unresolved": Msg.UNRESOLVED}


@cache
def setup_script() -> tuple[str, int] | None:
    """The setup script this validator ships and its SYSBOX_RUNTIME_WRAPPER_VERSION; None without a usable copy."""
    for path in SETUP_SCRIPT_PATHS:
        try:
            text = path.read_text()
        except OSError:
            continue
        match = re.search(r"^SYSBOX_RUNTIME_WRAPPER_VERSION=(\d+)$", text, re.M)
        if match:
            return text, int(match.group(1))
    return None


def install_wanted(mode: str, miner_hotkey: str) -> bool:
    allowlist = {h.strip() for h in settings.SYSBOX_RUNTIME_WRAPPER_INSTALL_HOTKEYS.split(",") if h.strip()}
    return mode == "all" or (mode == "allowlist" and miner_hotkey in allowlist)


def _printable(value, limit: int) -> str:
    return re.sub(r"[^\x20-\x7e]", "?", str(value))[:limit]


def parse_read(stdout: str) -> tuple[int | None, list[dict]]:
    """(installed version, or None when the host could not be read; the wrapper's log lines, bounded)."""
    lines = (stdout or "").splitlines()
    match = re.fullmatch(r"version (\d{1,5})", lines[0].strip()) if lines else None
    if not match:
        return None, []
    entries = []
    for line in lines[1:]:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        # the host writes these lines: known events only, printable and bounded
        if isinstance(entry, dict) and entry.get("event") in EVENTS:
            entries.append({k: _printable(entry.get(k, ""), 300) for k in ("at", "event", "container", "detail")})
    return int(match.group(1)), entries[-MAX_EVENTS:]


class SysboxRuntimeWrapperCheck:
    """Install lium-sysbox-runc as Docker's sysbox-runc runtime on Sysbox hosts, and report what it did (DAH-7354).

    A Sysbox start that fails after it chowned a pod's writable layer into the pod's uid range leaves it chowned
    (sysbox-mgr reverts only a chown it recorded, and it records one only after a successful start). The next start
    then finds a top not owned by root and applies no ID-mapping at all, so the pod's files read as host uid 0 and sudo
    and apt break inside it. The boot-time layer reset (DAH-6804) runs once, before Docker, and cannot see a chown left
    after it. The wrapper runs before every create: it shifts back a layer that is provably in one slice of Sysbox's
    range (lium-sysbox-layer-reset --bundle), then runs sysbox-runc with the same arguments. It refuses only a create
    whose layer is shown stale and could not be shifted back; anything it cannot decide goes through. Its log lines
    come back here as SYSBOX_RUNTIME_WRAPPER_* events.

    Reads every cycle on Sysbox hosts (``specs.sysbox_layer_reset_version`` present). SYSBOX_RUNTIME_WRAPPER_INSTALL
    rolls it out: off, allowlist, then all; remove takes it out. Installing and removing reload Docker (SIGHUP), never
    restart it, so they run on rented hosts too. Skipped under dry run. Non-fatal; the score is not changed.
    """

    check_id = "executor.validate.sysbox_runtime_wrapper"
    replays_after_session_drop = True
    fatal = False

    def __init__(self, write: bool = True):
        self.write = write

    async def run(self, ctx: Context) -> CheckResult:
        specs = ctx.state.specs or {}
        shipped = setup_script()
        mode = settings.SYSBOX_RUNTIME_WRAPPER_INSTALL
        what: dict = {"current": shipped and shipped[1], "mode": mode}
        reset = specs.get("sysbox_layer_reset_version")
        if not isinstance(reset, int) or isinstance(reset, bool) or shipped is None:
            # not a Sysbox host, the scrape could not tell, or this image ships no setup script
            return CheckResult(passed=True, event=render_message(Msg.UNKNOWN, ctx=ctx, check_id=self.check_id, what=what))
        try:
            res = await ctx.ssh.run(READ_COMMAND, timeout=READ_TIMEOUT_SECONDS, check=False)
            installed, entries = parse_read(getattr(res, "stdout", ""))
        except Exception as exc:  # noqa: BLE001
            installed, entries, what["read_error"] = None, [], _printable(repr(exc), 200)
        what["installed"] = installed
        logged = [
            render_message(EVENTS[e["event"]], ctx=ctx, check_id=self.check_id, what={**what, "wrapper": e})
            for e in entries
        ]
        if installed is None:
            event = render_message(Msg.UNKNOWN, ctx=ctx, check_id=self.check_id, what=what)
        elif mode == "remove":
            if installed == 0:
                event = render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what=what)
            elif not self.write:
                event = render_message(Msg.REMOVE_PENDING, ctx=ctx, check_id=self.check_id, what=what)
            else:
                what["remove"] = (await run_setup_option(ctx.ssh, shipped[0], REMOVE_COMMAND)).removeprefix("runtime_wrapper_")
                template = Msg.REMOVED if what["remove"] == "removed" else Msg.REMOVE_FAILED
                event = render_message(template, ctx=ctx, check_id=self.check_id, what=what)
        elif installed >= shipped[1]:
            event = render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what=what)
        elif not (self.write and install_wanted(mode, ctx.miner_hotkey)):
            event = render_message(Msg.OUTDATED, ctx=ctx, check_id=self.check_id, what=what)
        else:
            what["install"] = (await run_setup_option(ctx.ssh, shipped[0], INSTALL_COMMAND)).removeprefix("runtime_wrapper_")
            template = Msg.INSTALLED if what["install"] == f"installed {shipped[1]}" else Msg.INSTALL_FAILED
            event = render_message(template, ctx=ctx, check_id=self.check_id, what=what)
        return CheckResult(passed=True, event=event, extra_events=logged)
