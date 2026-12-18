import re
import shlex
from functools import partial

import asyncssh

from core.config import settings

from ..messages import HostKtlsBlockMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .sysbox_runtime_wrapper import _printable
from .task_time import task_seconds_left

COMMAND_TIMEOUT_SECONDS = 5

HOST = r"""
set -e
file=/etc/modprobe.d/lium-disable-ktls.conf
marker='# Written by Lium'
rule='install tls /bin/false'
[[ $EUID == 0 ]] || { echo not_root >&2; exit 1; }
[[ ! -L $file && ( ! -e $file || -f $file ) && -d /sys/module ]]
matches() {
    "$@" && return 0
    [[ $? == 1 ]] || exit 1
    return 1
}
probe() {
    loaded=0
    holders=
    if matches grep -q '^tls ' /proc/modules; then
        loaded=1
        holders=$(ls /sys/module/tls/holders)
        holders=${holders//$'\n'/,}
    fi
}
probe
"""
# A module that depends on tls (mlx5_core, bonding) keeps it loaded, and with the rule in place that module
# fails to load after a reboot, so such a host is left alone and only reported.
INSTALL = r"""
if [[ -z $holders ]]; then
printf -v content '%s\n%s' "$marker" "$rule"
if [[ ! -f $file ]] || ! matches cmp -s - "$file" <<< "$content"; then
    mkdir -p /etc/modprobe.d
    tmp=$(mktemp "$file.XXXXXX")
    trap 'rm -f "$tmp"' EXIT
    printf '%s\n' "$content" > "$tmp"
    chmod 644 "$tmp"
    mv -T "$tmp" "$file"
    trap - EXIT
fi
if [[ $loaded == 1 ]] && ! error=$(LC_ALL=C rmmod tls 2>&1); then
    case "$error" in
        *"in use"*|*"Device or resource busy"*|*"Resource temporarily unavailable"*) ;;
        *) echo "$error" >&2; exit 1 ;;
    esac
fi
probe
fi
if [[ -n $holders && -f $file ]] && matches grep -Fxq "$marker" "$file"; then
    rm "$file"
fi
"""
REMOVE = r"""
if [[ -f $file ]] && matches grep -Fxq "$marker" "$file"; then
    rm "$file"
fi
"""
READ = r"""
probe
state=blocked
if [[ $loaded == 1 ]]; then
    state=blocked_in_use
elif [[ -d /sys/module/tls ]]; then
    echo builtin
    exit 0
fi
if [[ ! -f $file ]] || ! matches grep -Fxq "$rule" "$file"; then
    state=not_blocked
fi
echo "$state $loaded $holders"
"""
ANSWER = re.compile(r"builtin|(blocked|blocked_in_use|not_blocked) ([01])(?: ([\w,-]{1,150}))?")


class HostKtlsBlockCheck:
    check_id = "executor.validate.host_ktls_block"
    replays_after_session_drop = False
    fatal = False

    def __init__(self, write: bool = True):
        self.write = write

    async def run(self, ctx: Context) -> CheckResult:
        mode = settings.HOST_KTLS_BLOCK
        if mode == "off":
            return CheckResult(
                passed=True, event=render_message(Msg.OFF, ctx=ctx, check_id=self.check_id)
            )
        if not self.write:
            mode = "log"
        what = {
            "mode": mode,
            "executor_uuid": ctx.executor.uuid,
            "miner_hotkey": ctx.miner_hotkey,
            "state": "unknown",
        }
        from services.docker_service import (
            _OWN_SSH_CONNECTION_MARGIN_SEC,
            _connect_own_ssh,
            _run_on_own_ssh_connection,
        )

        if (ctx.state.specs or {}).get("executor_pid_mode") != "host":
            what["reason"] = "executor not in host PID namespace"
        elif task_seconds_left(ctx) <= COMMAND_TIMEOUT_SECONDS + _OWN_SSH_CONNECTION_MARGIN_SEC:
            what["reason"] = "insufficient task time"
        else:
            script = HOST + {"all": INSTALL, "remove": REMOVE}.get(mode, "") + READ
            try:
                shell = ctx.services.shell
                pkey = asyncssh.import_private_key(shell.private_key)
                res = await _run_on_own_ssh_connection(
                    partial(_connect_own_ssh, ctx.executor, pkey, shell.known_hosts),
                    f"nsenter -t 1 -m -- bash -c {shlex.quote(script)}",
                    COMMAND_TIMEOUT_SECONDS,
                )
                answer = ANSWER.fullmatch((res.stdout or "").strip())
                if res.exit_status != 0:
                    reason = (res.stderr or "").strip() or "host command failed"
                    what["reason"] = _printable(reason, 200)
                elif answer and answer[1]:
                    what["state"] = answer[1]
                    what["tls_loaded"] = answer[2] == "1"
                    what["held_by"] = answer[3] or ""
                elif answer:
                    what["state"] = "builtin"
                else:
                    what["reason"] = "invalid host response"
            except Exception as exc:
                what["reason"] = _printable(repr(exc), 200)
        return CheckResult(
            passed=True, event=render_message(Msg.STATE, ctx=ctx, check_id=self.check_id, what=what)
        )
