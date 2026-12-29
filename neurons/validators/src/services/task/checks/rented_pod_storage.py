"""DAH-7639: a rented pod whose disk limit Docker recorded but the host does not enforce.

The validator creates every capped rental with ``--storage-opt size=<n>``; Docker keeps that size on the container
(``HostConfig.StorageOpt``), so it survives a validator restart and an edit or reboot that recreates the container.
Docker recording the size is not proof it applies: the containerd snapshotter accepts the flag and ignores it, and
the pod's root is then the whole host disk. So this reads the root size inside the pod, with statfs (``docker exec
<pod> stat -f /``), and compares it with the recorded size. Not through ``/proc/<init pid>/root`` from the executor
container: df there prints no row for any pod (the root is in another mount namespace), and any read of a pod's root
from outside the pod is host access to renter data. A pod with no recorded size is not judged here
(a node that cannot cap gets STORAGE_LIMIT_MISSING).

Non-fatal and read-only: a pod whose root is more than twice its recorded size fails the check; the score is not
changed and nothing touches the rental. Never fails on an inability to measure.
"""

from __future__ import annotations

import shlex

import asyncssh

from ..messages import RentedPodStorageMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .rented_pod_resources import running_rented_container_names

READ_TIMEOUT_SECONDS = 30
# name|recorded size|blocks and block size of the pod's root; docker inspect exits 1 on a missing name but prints the
# others. The root is read by the pod itself (`docker exec`, the executor's own disk-metric route), never through
# /proc/<pid>/root: reaching into a renter's filesystem from outside the pod is host access to renter data, which
# the node's monitoring rightly flags. `</dev/null` keeps the exec off the loop's input. A failed read keeps its error
# on the pod's line (newlines folded), which judge_line rejects and an UNKNOWN verdict then shows. Each exec is
# bounded (5 s, then killed; 200 bytes), so a pod that hangs or prints without end cannot stall or fill the read.
_READ_SCRIPT = (
    "/usr/bin/docker inspect --format '{{{{.Name}}}}|{{{{index .HostConfig.StorageOpt \"size\"}}}}' "
    "{names} 2>/dev/null | while IFS='|' read -r n s; do "
    'k=$(timeout -k 5 5 /usr/bin/docker exec "${{n#/}}" stat -f -c "%b %S" / 2>&1 </dev/null | head -c 200 | tr "\\n" " "); '
    'echo "$n|$s|$k"; done'
)
# the same margin as the executor's own probe: a size=1g container must see 2 GiB or less
MAX_ROOT_TO_LIMIT_RATIO = 2


def judge_line(line: str) -> dict | None:
    """One pod's reading, or None when it cannot be judged (no recorded size, or no root size read)."""
    from services.docker_service import (
        _parse_volume_size_to_bytes,  # docker_service imports this package
    )

    name, _, rest = line.strip().partition("|")
    size, _, root = rest.partition("|")
    blocks, _, block_size = root.strip().partition(" ")
    limit_bytes = _parse_volume_size_to_bytes(size)
    if not name or not limit_bytes or not (blocks.isdigit() and block_size.isdigit()):
        return None
    root_bytes = int(blocks) * int(block_size)
    return {
        "container": name.lstrip("/"),
        "storage_opt_size": size,
        "root_bytes": root_bytes,
        "limit_applied": root_bytes <= MAX_ROOT_TO_LIMIT_RATIO * limit_bytes,
    }


class RentedPodStorageCheck:
    """Fail (non-fatally) when a running rented pod sees a root filesystem far larger than its recorded limit."""

    check_id = "storage.validate.rented_pod_limit_applied"
    replays_after_session_drop = True
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        names = running_rented_container_names(ctx)
        if not names:
            return CheckResult(
                passed=True, event=render_message(Msg.NOT_RENTED, ctx=ctx, check_id=self.check_id)
            )
        try:
            res = await ctx.ssh.run(
                _READ_SCRIPT.format(names=" ".join(shlex.quote(n) for n in names)),
                timeout=READ_TIMEOUT_SECONDS,
            )
        except (asyncssh.Error, OSError) as exc:
            return self._unknown(ctx, {"reason": "ssh transport error", "error": repr(exc)})
        lines = (getattr(res, "stdout", "") or "").splitlines()
        pods = [p for line in lines if (p := judge_line(line))]
        if not pods:
            # what the read printed (names and sizes only), so an unjudged pod shows why
            return self._unknown(
                ctx,
                {
                    "reason": "no rented pod with a recorded limit readable",
                    "pods": names,
                    "exit_status": getattr(res, "exit_status", None),
                    "read_lines": lines[:5],
                },
            )
        what = {"executor_uuid": ctx.executor.uuid, "pods": pods}
        if any(not p["limit_applied"] for p in pods):
            return CheckResult(
                passed=False,
                event=render_message(Msg.NOT_APPLIED, ctx=ctx, check_id=self.check_id, what=what),
            )
        return CheckResult(
            passed=True, event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what=what)
        )

    def _unknown(self, ctx: Context, details: dict) -> CheckResult:
        what = {"executor_uuid": ctx.executor.uuid, **details}
        return CheckResult(
            passed=True,
            event=render_message(Msg.UNKNOWN, ctx=ctx, check_id=self.check_id, what=what),
        )
