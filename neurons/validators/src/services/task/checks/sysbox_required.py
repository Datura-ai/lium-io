from __future__ import annotations

import asyncio
import logging
import re

from services.executor_connectivity.dind_probe import (
    DIND_IMAGE_PULL_UNFINISHED,
    DIND_SSHD_NOT_READY,
    diagnose_docker_run_error,
)
from services.executor_connectivity.models import DIND_INNER_DOCKERD_CODES
from services.gpu_reset import HOST_SYSTEMCTL

from core.config import settings
from core.utils import _m, get_extra_info

from ..availability import ReachSource, ReachTarget
from ..messages import MessageTemplate, render_message
from ..messages import SysboxRequiredMessages as Msg
from ..models import ValidationEvent
from ..pipeline import CheckResult, Context
from .port_connectivity import SYSBOX_TEST_TIMED_OUT, scrape_measured_sysbox_down
from .rental_owner import rental_of_this_node
from .sysbox_layer_reset import host_may_be_rented
from .task_time import task_seconds_left

# DAH-3634: probe causes that get their own reason code instead of SYSBOX_REQUIRED_MISSING, keyed
# by `ContextState.dind_probe_error.code`, written by dind_probe.diagnose_docker_run_error.
_NVIDIA_HOOK_TEMPLATE_BY_REASON_CODE: dict[str, MessageTemplate] = {
    Msg.NVIDIA_RUNTIME_MISMATCH.reason: Msg.NVIDIA_RUNTIME_MISMATCH,
    Msg.NVIDIA_CONTAINER_HOOK_FAILED.reason: Msg.NVIDIA_CONTAINER_HOOK_FAILED,
    Msg.NVIDIA_TOOLKIT_CDI_MODE.reason: Msg.NVIDIA_TOOLKIT_CDI_MODE,
    Msg.NVIDIA_HOOK_SPEC_UNREADABLE.reason: Msg.NVIDIA_HOOK_SPEC_UNREADABLE,
}

SYSBOX_DOWN_REMEDIATION = (
    "Sysbox does not answer. Run `sudo systemctl restart sysbox docker` on the host; if it still fails, run the Sysbox "
    "installer again."
)
SYSBOX_DOWN_IMPACT = "Score set to 0; an idle node is off the listing until a check passes"
START_SYSBOX_SECONDS = 30
START_SYSBOX_COMMAND = f"{HOST_SYSTEMCTL} start --no-block sysbox-mgr sysbox-fs sysbox"

logger = logging.getLogger(__name__)

_VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)")


class SysboxRequiredCheck:
    """Ban unrented executors that lack the sysbox runtime from appearing on the network.

    DAH-2313: sysbox is required to be allowed on the network. A machine that has no sysbox
    AND is not currently rented is rejected here (fatal) so the pipeline halts before scoring
    and the executor is reported with a zero score. Already-rented no-sysbox machines are left
    untouched so live rentals are never disrupted.

    With SYSBOX_MIN_VERSION_ENFORCE on, a rented node below SYSBOX_MIN_VERSION takes no new rentals
    (availability error, not fatal); its running rental is kept.
    """

    check_id = "executor.validate.sysbox_required"
    fatal = True

    def __init__(self, write: bool = True):
        self.write = write

    async def run(self, ctx: Context) -> CheckResult:
        # Determine rental status the same way as port_count.py / rented_machine.py.
        rented_executor = rental_of_this_node(ctx)
        is_rented = rented_executor is not None and len(rented_executor.pods) > 0

        if not ctx.state.sysbox_runtime and not is_rented:
            # DAH-2742: the verification is deliberately kept. ConnectivityOrchestrator.verify
            # forces sysbox_runtime=False whenever the DinD probe fails at all, not only on a
            # genuinely missing runtime, so a transient miss must not flip the executor instantly.
            # DAH-8839: the node's own test naming a dead sysbox daemon is no miss: no pod can start there, so the
            # node leaves the listing now, not after the cycle's report. The reset spares a rental placed since.
            down = scrape_measured_sysbox_down(ctx.state.specs)
            # started only with time to spare: a check cut off here would lose the verdict and its reset
            has_time = task_seconds_left(ctx) > 2 * START_SYSBOX_SECONDS
            if down and self.write and has_time and not host_may_be_rented(ctx):
                await self._start_sysbox(ctx)
            return CheckResult(
                passed=False,
                event=self._render_missing_sysbox_event(ctx, is_rented),
                updates={"clear_verified_job_info": True, "clear_verified_job_unrented_only": True} if down else {},
            )

        what: dict[str, bool | str] = {"sysbox_runtime": ctx.state.sysbox_runtime, "is_rented": is_rented}
        outdated = self._version_below_minimum(ctx)
        if outdated and not is_rented:
            what["sysbox_below_minimum"] = outdated
            if settings.SYSBOX_MIN_VERSION_ENFORCE == "on":
                event = render_message(
                    Msg.SYSBOX_OUTDATED,
                    ctx=ctx,
                    check_id=self.check_id,
                    what=what,
                    remediation=(
                        f"Sysbox {outdated} is older than {settings.SYSBOX_MIN_VERSION}. "
                        f"{Msg.SYSBOX_OUTDATED.remediation}"
                    ),
                )
                return CheckResult(passed=False, event=event)
        if outdated and is_rented and settings.SYSBOX_MIN_VERSION_ENFORCE == "on":
            # a rented host takes no new pods on an old Sysbox: an availability error hides its free GPUs,
            # and the running rental runs on (not fatal, the node stays verified)
            what.update(
                {
                    "sysbox_below_minimum": outdated,
                    "reach_source": str(ReachSource.VALIDATOR),
                    "reach_target": str(ReachTarget.NODE),
                }
            )
            event = render_message(
                Msg.SYSBOX_OUTDATED_RENTED,
                ctx=ctx,
                check_id=self.check_id,
                what=what,
                remediation=(
                    f"Sysbox {outdated} is older than {settings.SYSBOX_MIN_VERSION}. "
                    f"{Msg.SYSBOX_OUTDATED_RENTED.remediation}"
                ),
            )
            return CheckResult(passed=False, event=event, fatal=False)

        event = render_message(Msg.SYSBOX_OK, ctx=ctx, check_id=self.check_id, what=what)
        return CheckResult(passed=True, event=event)

    @staticmethod
    async def _start_sysbox(ctx: Context) -> None:
        """`start`, not `restart`: it leaves a daemon that still runs alone. The next cycle's scrape shows the result."""
        try:
            # asyncssh's own `timeout=` starts only once the channel is open
            async with asyncio.timeout(START_SYSBOX_SECONDS):
                res = await ctx.ssh.run(START_SYSBOX_COMMAND, check=False)
            outcome = f"exit {res.exit_status} {res.stderr or ''}".strip()[:200]
        except Exception as exc:  # noqa: BLE001
            outcome = repr(exc)[:200]
        logger.info(
            _m("Sysbox start requested on an idle node", extra=get_extra_info({**ctx.default_extra, "outcome": outcome}))
        )

    @staticmethod
    def _version_below_minimum(ctx: Context) -> str | None:
        """The node's Sysbox version when it reads as x.y.z below the minimum; None when unchecked or unreadable
        (an unread version is the scrape's failure, not proof of an old Sysbox)."""
        if settings.SYSBOX_MIN_VERSION_ENFORCE == "off":
            return None
        version = (ctx.state.specs or {}).get("sysbox_version")
        installed = _VERSION.search(version or "")
        if not installed:
            return None
        minimum = tuple(int(part) for part in settings.SYSBOX_MIN_VERSION.split("."))
        return version if tuple(int(part) for part in installed.groups()) < minimum else None

    def _render_missing_sysbox_event(self, ctx: Context, is_rented: bool) -> ValidationEvent:
        """The failure event for an unrented node with no sysbox verdict: the plain SYSBOX_MISSING
        template, or the probe cause's own template and remediation when the probe never measured
        sysbox at all."""
        what: dict[str, bool | str] = {
            "sysbox_runtime": ctx.state.sysbox_runtime,
            "is_rented": is_rented,
        }
        remediation = None
        # the node's own `docker run --runtime=sysbox-runc --gpus all` error (machine_scrape
        # check_sysbox_gpu_compatibility): the event names why, not only that sysbox is missing
        scrape_error = (ctx.state.specs or {}).get("sysbox_runtime_scrape_error")
        if scrape_error:
            what["sysbox_scrape_error"] = scrape_error
        down = scrape_measured_sysbox_down(ctx.state.specs)
        cause = ctx.state.dind_probe_error
        if down or (
            cause is not None
            and cause.code == DIND_IMAGE_PULL_UNFINISHED
            and scrape_error
            and scrape_error != SYSBOX_TEST_TIMED_OUT
        ):
            cause = None  # the node's own test did measure Sysbox, so its error is what the provider must fix
        template = Msg.SYSBOX_MISSING
        nvidia_template = _NVIDIA_HOOK_TEMPLATE_BY_REASON_CODE.get(cause.code) if cause else None
        # the node's own GPU test can be refused by the same hook: one matcher reads both errors
        scrape_cause = diagnose_docker_run_error(scrape_error) if scrape_error else None
        scrape_template = _NVIDIA_HOOK_TEMPLATE_BY_REASON_CODE.get(scrape_cause.code) if scrape_cause else None
        if nvidia_template is not None:
            # DAH-3634: the probe's `docker run` was refused by the NVIDIA container hook, so
            # no sysbox verdict was measured and the node cannot start any GPU container;
            # "install sysbox" cannot fix it. The check still fails: the score stays 0.
            template = nvidia_template
            what["dind_probe_error"] = cause.text
            remediation = f"The sysbox check could not run: {cause.text}. {template.remediation}"
        elif scrape_template is not None:
            # sysbox is there; the hook refused the node's sysbox GPU container, so "install sysbox" is wrong
            template = scrape_template
            remediation = f"The node's sysbox GPU test failed: {scrape_cause.text}. {template.remediation}"
        elif cause is not None:
            # DAH-2856: the probe's container came up but its sshd never answered, so no sysbox
            # verdict was measured at all; the cause read from the container's logs replaces
            # "install sysbox", which sent ticket-0309's provider through three reinstalls.
            what["dind_probe_error"] = cause.text
            remediation = f"The sysbox check could not run: {cause.text}."
            # "not sysbox" is said only when dockerd's own line was read: an inner-dockerd code
            # with no line names the symptom, not the cause, so the generic guidance stays.
            if cause.code in DIND_INNER_DOCKERD_CODES and cause.dockerd_line:
                remediation += " Fix that on the host first; reinstalling sysbox does not change it."
            elif cause.code == DIND_SSHD_NOT_READY.code:
                # DAH-5844: the container never answered at all, so the notice must not say sysbox is missing
                template = Msg.DIND_PROBE_UNREACHABLE
                remediation += f" {template.remediation}"
            elif cause.code == DIND_IMAGE_PULL_UNFINISHED:
                template = Msg.DIND_IMAGE_PULL_UNFINISHED
                remediation += f" {template.remediation}"
        elif scrape_error:
            fix = SYSBOX_DOWN_REMEDIATION if down else template.remediation
            remediation = f"The node's sysbox GPU test failed: {scrape_error} {fix}"
        return render_message(
            template,
            ctx=ctx,
            check_id=self.check_id,
            what=what,
            impact=SYSBOX_DOWN_IMPACT if down else None,
            remediation=remediation,
        )
