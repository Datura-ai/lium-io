from __future__ import annotations

import shlex

import asyncssh

from core.config import settings
from services import static_sshd

from ..messages import StaticSshdPushMessages as Msg
from ..messages import render_message
from ..pipeline import CheckResult, Context
from .rented_pod_resources import running_rented_container_names

EXEC_TIMEOUT_SECONDS = 120


def _docker_exec(container: str, argv: tuple[str, ...]) -> str:
    return shlex.join(("/usr/bin/docker", "exec", "-i", "-u", "0", container, *argv))


class StaticSshdPushCheck:
    """The security condition on the static sshd: a pin marked CRITICAL=1 (a critical OpenSSH/OpenSSL CVE) is
    copied into every running rented pod that runs an older pinned build, and the pod's sshd is reloaded onto it (the
    pod's watchdog restarts sshd from the same path if it is ever down). Any other pin reaches a pod on its next create
    or restart. Pods on their image's own sshd carry no stamp and are never touched. Never fails the node."""

    check_id = "host.validate.static_sshd_push"
    replays_after_session_drop = True
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        skipped = (
            "disabled" if not settings.STATIC_SSHD_ENABLED
            else "dry run" if settings.DRY_RUN
            else "pin not critical" if not static_sshd.pin_is_critical()
            else None
        )
        names = [] if skipped else running_rented_container_names(ctx)
        if skipped or not names:
            what = {"executor_uuid": ctx.executor.uuid, "reason": skipped or "no running rented pod"}
            return CheckResult(passed=True, event=render_message(Msg.SKIPPED, ctx=ctx, check_id=self.check_id, what=what))

        pushed, failed = [], []
        for name in names:
            try:
                outcome = await self._push(ctx.ssh, name)
            except (asyncssh.Error, OSError, TimeoutError) as exc:
                outcome = f"error: {exc!r}"
            if outcome == "pushed":
                pushed.append(name)
            elif outcome != "current":
                failed.append({"container": name, "error": outcome})

        what = {"executor_uuid": ctx.executor.uuid, "pushed": pushed, "failed": failed}
        template = Msg.PUSH_FAILED if failed else Msg.PUSHED if pushed else Msg.UP_TO_DATE
        return CheckResult(passed=True, event=render_message(template, ctx=ctx, check_id=self.check_id, what=what))

    async def _push(self, ssh, container: str) -> str:
        """'current' (nothing to do: up to date, or not on the pinned build), 'pushed', or the error."""
        probe_res = await ssh.run(
            _docker_exec(container, ("sh", "-c", static_sshd.PROBE_SCRIPT)), timeout=EXEC_TIMEOUT_SECONDS
        )
        if probe_res.exit_status != 0:
            return "current"  # the pod stopped, or has no shell: nothing of ours runs there
        probe = static_sshd.parse_probe(probe_res.stdout)
        build = static_sshd.load_build(probe.arch)
        if not probe.stamp:
            return "current"
        if build is None:
            return f"no pinned build for arch {probe.arch}"
        if not static_sshd.needs_push(probe, build):
            return "current"
        lock_argv = (
            "sh", "-c", static_sshd.LOCK_SCRIPT, "lium-ssh-lock", static_sshd.LOCK_DIR,
            str(static_sshd.LOCK_WAIT_SECONDS), str(static_sshd.LOCK_STALE_SECONDS),
        )
        lock = await ssh.run(_docker_exec(container, lock_argv), timeout=EXEC_TIMEOUT_SECONDS)
        if lock.exit_status != 0:
            return "ssh setup lock busy"  # the pod is starting sshd: nothing copied, the next check pushes
        try:
            return await self._push_locked(ssh, container, build)
        finally:
            unlock_argv = ("sh", "-c", static_sshd.UNLOCK_SCRIPT, "lium-ssh-lock", static_sshd.LOCK_DIR)
            await ssh.run(_docker_exec(container, unlock_argv), timeout=EXEC_TIMEOUT_SECONDS)

    async def _push_locked(self, ssh, container: str, build: static_sshd.StaticSshdBuild) -> str:
        """Stage, install, reload and clear the pending mark, all under the pod's ssh setup lock. A failed staging step
        leaves the previous build whole and its stamp, so the pod restarts as before and the next check pushes again."""
        *files, install = build.copy_steps(reload_pending=True)
        for argv, data in files:
            res = await ssh.run(
                _docker_exec(container, argv), input=data, encoding=None, timeout=EXEC_TIMEOUT_SECONDS
            )
            if res.exit_status != 0:
                return f"copy failed: {argv[5]}"
        argv, data = install
        res = await ssh.run(_docker_exec(container, argv), input=data, encoding=None, timeout=EXEC_TIMEOUT_SECONDS)
        if res.exit_status != 0:
            return "install failed"
        reload = await ssh.run(
            _docker_exec(container, ("sh", "-c", static_sshd.RELOAD_SCRIPT)), timeout=EXEC_TIMEOUT_SECONDS
        )
        if reload.exit_status != 0 or (reload.stdout or "").strip() != "reloaded":
            # the pending mark stays: the probe reads it as an older build, so the next check pushes again
            return f"reload failed: exit {reload.exit_status}"
        clear = ("sh", "-c", static_sshd.CLEAR_PENDING_SCRIPT, "lium-static-sshd", static_sshd.IN_CONTAINER_DIR)
        res = await ssh.run(_docker_exec(container, clear), timeout=EXEC_TIMEOUT_SECONDS)
        return "pushed" if res.exit_status == 0 else "stamp failed"
