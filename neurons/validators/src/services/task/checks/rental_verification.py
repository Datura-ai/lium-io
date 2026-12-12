from __future__ import annotations

import asyncio
import json
import shlex
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import asyncssh
from clients.backend_client import HealthCheckTimedOut
from protocol.vc_protocol.validator_requests import ContainerState, PodContainerState

from core.config import settings
from core.docker_utils import (
    ContainerDeathDiagnostics,
    DockerCommand,
    collect_container_death_diagnostics,
    reports_missing_container,
)
from protocol.vc_protocol.compute_requests import (
    CPU_QUOTA_EXCEEDS_HOST_REASON,
    GPU_RUNTIME_DEVICE_FAULT_REASON,
    GPU_RUNTIME_NVML_MISMATCH_REASON,
    FillerRunActiveResponse,
)
from services.redis_service import (
    FILLER_REMOVED_BY_VALIDATOR_PREFIX,
    FILLER_STOPPED_BY_HOST_BEFORE_REMOVAL,
    filler_removed_by_validator_key,
)
from services.upload_nonce import upload_nonce_for_miner

from ...const import (
    FILLER_CONTAINER_PREFIX,
    FILLER_LIVENESS_GRACE_MINUTES,
    LEGACY_LOOPBACK_PLUGIN_ALIAS,
)
from ...loopback_plugin_setup import current_loopback_plugin_alias
from ..messages import MessageTemplate, render_message
from ..messages import RentalVerificationMessages as Msg
from ..pipeline import CheckResult, Context
from .cpu_truth import advertised_cpu_count
from .gpu_loss_hold import _STOPPED_STATUSES, _with_pod_states
from .rental_owner import rental_of_this_node
from .task_time import task_seconds_left


@dataclass(frozen=True)
class GpuRuntimeQuarantine:
    message: MessageTemplate
    score_warning: str


# Backend verdicts that quarantine the host: the GPU runtime is broken in a way no rental survives,
# so the score is zeroed and the verified job cleared. The host returns on the next clean check.
_GPU_RUNTIME_QUARANTINE: dict[str, GpuRuntimeQuarantine] = {
    GPU_RUNTIME_NVML_MISMATCH_REASON: GpuRuntimeQuarantine(
        message=Msg.GPU_RUNTIME_NVML_MISMATCH,
        score_warning="GPU runtime NVML driver/library mismatch",
    ),
    GPU_RUNTIME_DEVICE_FAULT_REASON: GpuRuntimeQuarantine(
        message=Msg.GPU_RUNTIME_DEVICE_FAULT,
        score_warning="GPU is not addressable and needs a host reset",
    ),
}

async def _deleting_pod_states(ctx: Context, deleting_pods: list[dict]) -> list[PodContainerState]:
    """DAH-7816: the container state of the pods the backend is still deleting (its skipped_rented answer names them;
    the rented list leaves them out, so no other check reads them). A delete whose docker rm outlived its reply finishes
    on the host later; an absent reading here is what lets the backend close that rental. The host's docker record
    only, as gpu_loss_hold reads it; a pod this read did not observe is left out, never reported unknown."""
    names = {str(pod.get("container_name")): str(pod.get("pod_id")) for pod in deleting_pods if pod.get("container_name")}
    # It runs after the backend's answer, which may come late in the task: the read gets only the task time left
    # past the probe cleanup's and the result's reserve, so it can never make the task cancel drop the cycle result.
    seconds = min(_DELETING_READ_TIMEOUT_SECONDS, task_seconds_left(ctx) - _CLEANUP_RESERVE_SECONDS)
    if not names or seconds < 1:
        return []
    try:
        res = await asyncio.wait_for(
            ctx.ssh.run(
                "/usr/bin/docker inspect --format '{{json .Name}} {{json .State.Status}}' "
                + " ".join(shlex.quote(name) for name in names),
                timeout=seconds,
            ),
            timeout=seconds,
        )
    except (asyncssh.Error, OSError, TimeoutError):
        return []
    status: dict[str, str] = {}
    for line in (getattr(res, "stdout", "") or "").splitlines():
        name, _, state = line.partition(" ")
        try:
            status[json.loads(name).lstrip("/")] = json.loads(state)
        except (ValueError, AttributeError):
            continue
    stderr = str(getattr(res, "stderr", "") or "")
    observed_at = datetime.now(UTC)
    states = []
    for name, pod_id in names.items():
        if status.get(name) == "running":
            seen = ContainerState.RUNNING
        elif status.get(name) in _STOPPED_STATUSES:
            seen = ContainerState.EXITED
        elif name and reports_missing_container(stderr, name):
            seen = ContainerState.ABSENT
        else:
            continue
        states.append(PodContainerState(pod_id=pod_id, container_state=seen, observed_at=observed_at))
    return states


# The backend's success=True answers for a node it found rented (its routes/validator.py HEALTH_CHECK_SKIPPED_RENTED,
# HEALTH_CHECK_RENTED_DURING_CHECK)
_RENTED_REASON_CODES = frozenset({"skipped_rented", "rented_during_check"})

# The backend's health check may take 5 minutes. It waits no longer than the executor task has left, minus the
# probe cleanup's time: a wait cut by the task cancel drops the node's whole cycle result (c8c6b803, 6 Nov).
HEALTH_CHECK_TIMEOUT_SECONDS = 300
_CLEANUP_RESERVE_SECONDS = 30
# The cleanup's ssh call has no timeout of its own; 10 s of the reserve stay for writing the result.
_CLEANUP_TIMEOUT_SECONDS = 20
_RESULT_RESERVE_SECONDS = 10
# DAH-7816: the most the read of the deleting pods' containers may take, when the task has the time
_DELETING_READ_TIMEOUT_SECONDS = 30
# Below this much task time the backend's probe is not sent: it took up to 96 s in prod (21 Nov 2026, 323 runs,
# p99 66 s), and a wait cut short reads as an API error the backend never made (ad2382f9: 1 s left, 21 Nov).
RENTAL_CHECK_MIN_SECONDS = 120

# How bad each per-container filler verdict is, worst wins. A GPU-split node yields one verdict per
# bundle but the pipeline emits a single event, so the node must be judged by its worst container:
# a confirmed kill outranks an indeterminate probe, which outranks a healthy one. Anything
# unlisted sorts as healthy.
# Every state `docker inspect --format '{{json .State}}'` can report, mapped to what it proves about
# the filler. Listed exhaustively on purpose: a state that fell through to a default is how this
# check mislabeled deaths before (DAH-2730).
# "removing" is the offence itself caught a moment early — a removal already in flight (observed in
# prod on the ISSUE-050 class). "dead" means docker failed to remove the container, so it is not
# proof the host succeeded either — it stays unproven rather than punished.
_DOCKER_STATUS_REMOVING = "removing"
_DOCKER_STATUS_EXITED = "exited"
_DOCKER_STATES_PROVING_NO_DEATH = frozenset({"running", "created", "restarting", "paused", "dead"})

# Docker reports 128 + signal number when something outside the container terminated its PID 1:
# `docker stop` sends SIGTERM (143), `docker kill` sends SIGKILL (137). A job that died on its own
# exits with the code its own process chose, never with these.
_EXIT_CODES_FROM_AN_EXTERNAL_SIGNAL = frozenset({137, 143})


def stopped_on_the_host(diagnostics: ContainerDeathDiagnostics) -> bool:
    """Whether someone on the host terminated the filler rather than the job dying by itself.

    Fillers run with `restart: unless-stopped`, so anything that merely killed the process would be
    back up by the next probe; a container still sitting in `exited` after an external signal was
    stopped on purpose. An out-of-memory kill carries the same exit code but is the kernel
    reclaiming memory, not a choice the host made, so it is excluded. So is a container docker tried to
    restart and could not (State.Error set, e.g. a GPU device gone after a VM reboot): docker never
    restarts one stopped on purpose.
    """
    if diagnostics.exit_code not in _EXIT_CODES_FROM_AN_EXTERNAL_SIGNAL or diagnostics.error:
        return False
    return not diagnostics.oom_killed

_FILLER_VERDICT_SEVERITY: dict[str, int] = {
    Msg.FILLER_KILLED.reason: 3,
    # Removed or stopped, the node took the job down either way — same rank, same penalty.
    Msg.FILLER_STOPPED_BY_HOST.reason: 3,
    Msg.FILLER_TRANSPORT_UNREACHABLE.reason: 2,
    Msg.FILLER_STATE_UNKNOWN.reason: 1,
    # DAH-2730: ranks with STATE_UNKNOWN — the node lost its job either way, and neither outcome
    # is an offence.
    Msg.FILLER_CONTAINER_EXITED.reason: 1,
    Msg.FILLER_VERIFIED.reason: 0,
}


async def _removal_mark(ctx: Context, filler_container: str) -> str | None:
    """The mark of our own removal of this filler (GPU recheck, failed sshd) while the backend has not closed its run:
    "1", or FILLER_STOPPED_BY_HOST_BEFORE_REMOVAL when the host had stopped it first; None when we did not remove it."""
    key = filler_removed_by_validator_key(ctx.executor.uuid, filler_container)
    try:
        mark = await ctx.services.redis.get(key)
        if mark is None:
            # review 4829060503: a removal by the previous release left only the unscoped mark; honour it for its TTL.
            # shortcut: drop this read one release after this rollout, once every unscoped mark (2 h TTL) has lapsed
            mark = await ctx.services.redis.get(f"{FILLER_REMOVED_BY_VALIDATOR_PREFIX}{filler_container}")
    except Exception:  # noqa: BLE001 — no mark readable: probe the container as before
        return None
    return mark.decode() if isinstance(mark, bytes) else mark


class RentalVerificationCheck:
    """Verify executor rental status via backend API health check.

    This check calls the backend API to verify that the executor can be successfully
    rented and is healthy. This is an additional verification step beyond checking
    the Redis RENTAL_SUCCEED_MACHINE_SET that provides real-time rental verification.
    """

    check_id = "executor.validate.rental_verification"
    fatal = True

    async def run(self, ctx: Context) -> CheckResult:
        """Run rental verification check via backend API.

        Args:
            ctx: Pipeline context

        Returns:
            CheckResult with verification status
        """
        rented_data = ctx.state.rented_data
        # this run's own rental verdict (the rented halt's), not the snapshot's pod list: a pod the halt judged closed
        # is still listed, and a hint built from it made the backend skip its probe and echo the hint back as a rental
        has_customer_rental = ctx.rented
        # EVERY filler container on the node, not just one: a GPU-split DPHN node runs one filler per
        # VRAM bundle (DAH-2465), and checking only the first left the siblings unverifiable — a
        # removed sibling was never observed, so it was neither punished nor reconciled (DAH-2471).
        filler_containers: list[str] = rented_data.get_filler_containers(ctx.executor.uuid) if rented_data else []
        # DAH-2703: same offence, earlier kill. A host reaper that removes the filler seconds after
        # `docker run` leaves no RUNNING run and no container, so the liveness probe below never
        # sees it and the node collects unrented incentive while never running a default job. The
        # backend counts those create-time kills per executor and lists the ones past the streak
        # threshold. Judged BEFORE the liveness probe on purpose: a GPU-split node runs one filler
        # per bundle, and one surviving bundle would otherwise return a clean verdict for a host
        # that destroys every other bundle it is given.
        create_killed: bool = bool(
            rented_data and ctx.executor.uuid in rented_data.filler_create_kill_executor_ids
        )
        if create_killed and not has_customer_rental:
            event = render_message(
                Msg.FILLER_KILLED_AT_CREATE,
                ctx=ctx,
                check_id=self.check_id,
                what={"verified": False, "executor_uuid": ctx.executor.uuid, "enforced": True},
            )
            return CheckResult(passed=False, event=event, updates={})

        if filler_containers and not has_customer_rental:
            # ISSUE-050: the backend's word alone is not proof the filler is alive — some hosts
            # remove Lium filler containers while the run stays RUNNING and keep earning
            # unrented incentive. Verify the container on the host, mirroring the customer-pod
            # flow in RentedMachineCheck (SSH liveness probe + live backend re-check on miss).
            return await self._verify_every_filler_alive(ctx, filler_containers)

        # Get required info from context
        backend_client = ctx.services.backend
        executor = ctx.executor
        miner_hotkey = ctx.miner_hotkey

        # Get verified ports from PortConnectivityCheck
        verified_ports = ctx.state.specs.get("verified_ports", []) if ctx.state.specs else []

        # Fail if no verified ports are available (safety check - should be caught by PortConnectivityCheck)
        if not verified_ports:
            event = render_message(
                Msg.FAILED,
                ctx=ctx,
                check_id=self.check_id,
                what={
                    "verified": False,
                    "executor_uuid": executor.uuid,
                    "error": "No verified ports available for rental verification",
                },
                remediation=(
                    "No renting port answered the validator from outside. Open the RENTING_PORT_RANGE ports in the "
                    "host and network firewalls and forward them to this machine."
                ),
            )
            return CheckResult(
                passed=False,
                event=event,
                updates={},
            )

        # Use the first verified port
        container_port = verified_ports[0]
        # DAH-6946: verified_ports holds outside ports only; on a node with RENTING_PORT_MAPPINGS the router forwards
        # the outside port to a different host port, and the test container must listen there, as a rental's does
        host_port = dict((external, internal) for internal, external in ctx.state.verified_port_pairs).get(
            container_port, container_port
        )

        # The UUIDs this cycle's scrape saw. The backend probes for exactly these instead of
        # `--gpus all`, so a host advertising cards it cannot hand over fails here rather than in a
        # customer's rental (DAH-2614). Sent from the scrape, not read from the backend's stored
        # specs: those lag a cycle and do not exist at all on an executor's first pass.
        gpu_details = ctx.state.gpu_details or (ctx.state.specs or {}).get("gpu", {}).get("details", [])
        gpu_uuids = [detail["uuid"] for detail in gpu_details if isinstance(detail, dict) and detail.get("uuid")]

        # DAH-2671 item 2b: hand the backend the advertised core count AS-IS so the probe is created
        # with `--cpus=<advertised>`. The backend classifier compares it against the daemon's own N
        # from the refusal message and only classifies CPU_QUOTA_EXCEEDS_HOST when
        # advertised > 2*N + 4 (honest max divergence is 2x — SMT off; observed spoofs 4-8x), so an
        # honest SMT-off host falls into the backend's retry-without-flag path. No host-read capping:
        # any source read from the judged host (sysfs/procfs) is spoofable, and a cap computed from
        # it would let a spoofer neutralise the daemon check (fake `present` == advertised while
        # `/proc/cpuinfo` stays real → cap = online → daemon accepts). Skipped on TDX hosts (a real
        # rent skips `--cpus` there too) and when the count is unreadable.
        cpu_count = advertised_cpu_count(ctx) if not ctx.executor.tdx_quote else None

        seconds_for_the_probe = task_seconds_left(ctx) - _CLEANUP_RESERVE_SECONDS
        if seconds_for_the_probe < RENTAL_CHECK_MIN_SECONDS:
            return CheckResult(
                passed=False,
                event=render_message(
                    Msg.NO_TASK_TIME,
                    ctx=ctx,
                    check_id=self.check_id,
                    what={
                        "executor_uuid": executor.uuid,
                        "seconds_left": max(0, int(seconds_for_the_probe)),
                        "seconds_needed": RENTAL_CHECK_MIN_SECONDS,
                    },
                ),
                updates={},
            )
        probe_timeout = int(min(HEALTH_CHECK_TIMEOUT_SECONDS, seconds_for_the_probe))
        try:
            # Call backend API to verify executor health. Pass the rental hint: when this validator
            # already sees an active customer rental, the backend skips the container-creating check
            # instead of disturbing the tenant (it still re-checks the DB itself when this is False).
            response = await backend_client.check_executor_health(
                miner_address=ctx.miner_address,
                miner_port=ctx.miner_port,
                miner_hotkey=miner_hotkey,
                container_port=container_port,
                host_port=host_port,
                executor_id=executor.uuid,
                rental_in_progress=has_customer_rental,
                gpu_uuids=gpu_uuids,
                cpu_count=cpu_count,
                loopback_plugin=current_loopback_plugin_alias()
                if settings.LOOPBACK_PLUGIN_V2_ENABLED
                else LEGACY_LOOPBACK_PLUGIN_ALIAS,
                # DAH-6606: the backend's upload is dated like this validator's own, so it can be required
                upload_nonce=upload_nonce_for_miner(miner_hotkey),
                timeout=probe_timeout,
            )

            # Handle API failure (None response) - fail this executor
            if response is None:
                event = render_message(
                    Msg.API_ERROR,
                    ctx=ctx,
                    check_id=self.check_id,
                    what={
                        "error": "API returned None",
                        "executor_uuid": executor.uuid,
                    },
                )
                return CheckResult(
                    passed=False,  # Fail this executor, continue with others
                    event=event,
                    updates={},
                )

            # the backend found the node rented: a customer rental the cycle's snapshot did not see stops as rented,
            # before any further executor work (the liumd check, VerifyX) loads the renter's pod
            if response.success and response.reason_code in _RENTED_REASON_CODES:
                return await self._backend_found_a_rental(ctx, response)
            # Check if verification was successful
            if response.success:
                event = render_message(
                    Msg.VERIFIED,
                    ctx=ctx,
                    check_id=self.check_id,
                    what={
                        "verified": True,
                        "executor_uuid": executor.uuid,
                        "details": response.details or {},
                    },
                )
                return CheckResult(
                    passed=True,
                    event=event,
                    # DAH-6784: only a container check the backend really ran is the full check; a success it
                    # answered with a reason (skipped as rented or for a filler, a raced create) ran none
                    updates={"idle_check_passed": True}
                    if not has_customer_rental and response.reason_code is None
                    else {},
                )
            elif response.reason_code == CPU_QUOTA_EXCEEDS_HOST_REASON:
                return self._cpu_quota_verdict(ctx, response)
            elif response.reason_code in _GPU_RUNTIME_QUARANTINE:
                quarantine = _GPU_RUNTIME_QUARANTINE[response.reason_code]
                details = response.details or {}
                stderr = details.get("docker_stderr") or response.error
                event = render_message(
                    quarantine.message,
                    ctx=ctx,
                    check_id=self.check_id,
                    what={
                        "verified": False,
                        "executor_uuid": executor.uuid,
                        "source": "rental_verification",
                        "reason_code": response.reason_code,
                        "stderr": stderr,
                        "details": details,
                    },
                    extra={"gpu_runtime_issue_code": response.reason_code},
                )
                return CheckResult(
                    passed=False,
                    event=event,
                    updates={
                        "score": 0.0,
                        "job_score": 0.0,
                        "score_warning": quarantine.score_warning,
                        "clear_verified_job_info": True,
                        # the backend runs the failing container check only on a node it saw unrented: a rental
                        # placed since keeps its node, the reset applies only while no customer pod runs there
                        "clear_verified_job_unrented_only": True,
                    },
                )
            elif (response.error or "").endswith("visible: []"):
                # an empty kernel list means the container's /proc view is stale, not that the cards changed
                event = render_message(
                    Msg.GPU_LIST_EMPTY,
                    ctx=ctx,
                    check_id=self.check_id,
                    what={
                        "verified": False,
                        "executor_uuid": executor.uuid,
                        "error": response.error,
                        "details": response.details or {},
                    },
                )
                return CheckResult(
                    passed=False,  # Fatal check - halt validation
                    event=event,
                    updates={},
                )
            else:
                # Verification failed - this is fatal
                event = render_message(
                    Msg.FAILED,
                    ctx=ctx,
                    check_id=self.check_id,
                    what={
                        "verified": False,
                        "executor_uuid": executor.uuid,
                        "error": response.error or "Unknown error",
                        "details": response.details or {},
                    },
                )
                return CheckResult(
                    passed=False,  # Fatal check - halt validation
                    event=event,
                    updates={},
                )

        except HealthCheckTimedOut as e:
            # a wait the task's time cut below the backend's full 300 s says nothing about the backend or the node
            shortened = probe_timeout < HEALTH_CHECK_TIMEOUT_SECONDS
            event = render_message(
                Msg.NO_TASK_TIME if shortened else Msg.API_ERROR,
                ctx=ctx,
                check_id=self.check_id,
                impact="This cycle fails; the task's time cut off the backend's rental probe, so this is not a "
                "backend or API error"
                if shortened
                else None,
                what={
                    "error": str(e),
                    "executor_uuid": executor.uuid,
                    **({"cut_off_after_seconds": probe_timeout, "seconds_needed": HEALTH_CHECK_TIMEOUT_SECONDS} if shortened else {}),
                },
            )
            return CheckResult(passed=False, event=event, updates={})
        except Exception as e:
            # Handle unexpected errors - fail this executor
            event = render_message(
                Msg.API_ERROR,
                ctx=ctx,
                check_id=self.check_id,
                what={
                    "error": str(e),
                    "executor_uuid": executor.uuid,
                },
            )
            return CheckResult(
                passed=False,  # Fail this executor, continue with others
                event=event,
                updates={},
            )

        finally:
            # DAH-1991: force-remove the health_check_* probe the backend just
            # spawned so it cannot race a subsequent rental on this executor.
            try:
                await asyncio.wait_for(
                    ctx.services.container_cleanup.force_remove_health_checks(ctx.ssh, ctx.executor.uuid),
                    timeout=max(1, min(_CLEANUP_TIMEOUT_SECONDS, task_seconds_left(ctx) - _RESULT_RESERVE_SECONDS)),
                )
            except TimeoutError:
                pass  # best effort: the 15-min stale sweep removes a probe left behind

    async def _backend_found_a_rental(self, ctx: Context, response) -> CheckResult:
        """The backend's rented answer counts every pod row it holds, one it is still removing included; the rented
        list the snapshot and the rented halt read leaves such a pod out. Only a pod that list shows now is a rental
        that started since the snapshot. Otherwise no probe ran on a node with no rental, so the check fails; a
        backend that does not answer the re-read confirms nothing and fails the same way."""
        try:
            fresh = await ctx.services.backend.get_rented_executors_now()
        except Exception:  # noqa: BLE001  (the event's rented_list_read says the re-read failed)
            fresh = None
        rental = rental_of_this_node(ctx, rented_data=fresh) if fresh is not None else None
        deleting = await _deleting_pod_states(ctx, (response.details or {}).get("deleting_pods") or [])
        if rental is not None and rental.pods:
            return _with_pod_states(self._rented_since_the_snapshot(ctx, response), ctx, deleting)
        return _with_pod_states(self._unlisted_pod_result(ctx, response, fresh), ctx, deleting)

    def _unlisted_pod_result(self, ctx: Context, response, fresh) -> CheckResult:
        return CheckResult(
            passed=False,
            event=render_message(
                Msg.PROBE_SKIPPED_FOR_AN_UNLISTED_POD,
                ctx=ctx,
                check_id=self.check_id,
                what={
                    "executor_uuid": ctx.executor.uuid,
                    "reason_code": response.reason_code,
                    "rented_list_read": fresh is not None,
                },
            ),
            updates={},
        )

    def _rented_since_the_snapshot(self, ctx: Context, response) -> CheckResult:
        """No verdict from this run: the cycle's snapshot, which every later read of the context (the score, the rented
        GPU count of a split node) comes from, still has the node idle. The result is held like a run the task had no
        time for (CYCLE_END_READ_REASONS): the cycle-end rented read carries the last scored result only when it was
        scored with this same rental, else the node gets no verdict and the next cycle scores it rented."""
        return CheckResult(
            passed=False,
            event=render_message(
                Msg.RENTED_SINCE_THE_SNAPSHOT,
                ctx=ctx,
                check_id=self.check_id,
                what={"executor_uuid": ctx.executor.uuid, "reason_code": response.reason_code},
            ),
            updates={},
        )

    def _cpu_quota_verdict(self, ctx: Context, response) -> CheckResult:
        """Render the CPU-quota verdict: the host's daemon refused `--cpus=<advertised>` at create.

        The verdict zeroes the score. DAH-2742: unlike the GPU runtime quarantine, the
        previous verification is kept — a host that really overstates its cores fails every cycle
        and the stale-executor sweep deactivates it without an instant flip.
        """
        details = response.details or {}
        stderr = details.get("docker_stderr") or response.error
        event = render_message(
            Msg.CPU_QUOTA_EXCEEDS_HOST,
            ctx=ctx,
            check_id=self.check_id,
            what={
                "verified": False,
                "executor_uuid": ctx.executor.uuid,
                "source": "rental_verification",
                "reason_code": response.reason_code,
                "advertised_cpu_count": advertised_cpu_count(ctx),
                "stderr": stderr,
                "enforced": True,
                "details": details,
            },
        )
        updates = {
            "score": 0.0,
            "job_score": 0.0,
            "score_warning": "Advertised CPU cores exceed the host's physical cores",
        }
        return CheckResult(passed=False, event=event, updates=updates)

    async def _verify_every_filler_alive(
        self, ctx: Context, filler_containers: list[str]
    ) -> CheckResult:
        """Verify each of the node's filler containers, one per GPU bundle (DAH-2465).

        Every container is probed independently, so a removed bundle is reported to the backend
        (container_missing=true, feeding the DAH-2471 reconciliation) even while its siblings run
        fine. A check may return only one result, so the node's verdict is its WORST container by
        _FILLER_VERDICT_SEVERITY. Picking positionally would let a healthy or unreachable sibling
        hide a kill: a healthy last bundle would emit no FILLER_KILLED at all, and an early SSH
        failure would decide the node while a real kill behind it went unlogged. Each container's
        reason code is also listed on the returned event, so one log line still covers the whole node.
        """
        verdicts: list[tuple[str, CheckResult]] = [
            (filler_container, await self._verify_filler_alive(ctx, filler_container))
            for filler_container in filler_containers
        ]
        decisive: CheckResult = max(
            verdicts, key=lambda verdict: _FILLER_VERDICT_SEVERITY.get(verdict[1].event.reason_code, 0)
        )[1]
        decisive.event.what_we_saw["checked_containers"] = [
            {"filler_container": filler_container, "reason_code": verdict.event.reason_code}
            for filler_container, verdict in verdicts
        ]
        return decisive

    async def _verify_filler_alive(
        self, ctx: Context, filler_container: str
    ) -> CheckResult:
        """Verify the Lium filler container actually runs on the host.

        A confirmed kill (container gone, run still RUNNING past grace) or a dead SSH transport
        fails the check; every unprovable state passes.
        """
        try:
            ps_result: asyncssh.SSHCompletedProcess = await ctx.ssh.run(
                DockerCommand.ps_running(filler_container)
            )
        except (asyncssh.Error, OSError) as exc:
            # SSH transport died mid-cycle: filler state is unknown, do not re-check.
            event = render_message(
                Msg.FILLER_TRANSPORT_UNREACHABLE,
                ctx=ctx,
                check_id=self.check_id,
                what={
                    "filler_container": filler_container,
                    "executor_uuid": ctx.executor.uuid,
                    "transport_error": repr(exc),
                    "enforced": True,
                },
            )
            return CheckResult(passed=False, event=event, updates={})

        if ps_result.exit_status != 0:
            # docker daemon error (e.g. restarting) — indistinguishable from a kill, so fail open.
            return self._filler_state_unknown_result(
                ctx,
                filler_container,
                reason="docker ps failed on host",
                details={"exit_status": ps_result.exit_status},
            )

        filler_running: bool = bool(ps_result.stdout.strip())
        if filler_running:
            event = render_message(
                Msg.FILLER_VERIFIED,
                ctx=ctx,
                check_id=self.check_id,
                what={
                    "verified": True,
                    "filler_container": filler_container,
                    "executor_uuid": ctx.executor.uuid,
                },
            )
            return CheckResult(passed=True, event=event, updates={})

        # Container is missing: the rented_data snapshot may be stale (the run was stopped or is
        # still starting mid-cycle) — re-check the live run state before penalizing, like the pod
        # flow does with get_pod_rental_active.
        filler_run_id: str = filler_container.removeprefix(FILLER_CONTAINER_PREFIX)
        # container_missing carries the probe's observation — no RUNNING container by that name —
        # which is what the backend needs to close zombie RUNNING runs (DAH-2471). It is NOT the
        # removal verdict: whether the host removed it or it exited on its own is decided below,
        # from the death diagnostics (DAH-2730).
        filler_run: FillerRunActiveResponse | None = await ctx.services.backend.get_filler_run_active(
            filler_run_id, container_missing=True
        )

        if filler_run is None:
            return self._filler_state_unknown_result(
                ctx, filler_container, reason="filler-run re-check API unavailable"
            )

        if not filler_run.active:
            # Not RUNNING right now: either mid-transition (STARTING/STOPPING — the snapshot also
            # lists those) or already terminal. Nothing provably wrong on the host — pass and let
            # the next cycle see the settled state.
            return self._filler_state_unknown_result(
                ctx,
                filler_container,
                reason="filler run is not in RUNNING state",
                details={"filler_run_status": filler_run.status},
            )

        run_age: timedelta | None = (
            datetime.utcnow() - filler_run.started_at if filler_run.started_at else None
        )
        if run_age is None or run_age < timedelta(minutes=FILLER_LIVENESS_GRACE_MINUTES):
            return self._filler_state_unknown_result(
                ctx,
                filler_container,
                reason="filler run within startup grace window",
                details={"run_age_seconds": run_age.total_seconds() if run_age else None},
            )

        return await self._filler_killed_result(
            ctx,
            filler_container,
            filler_run_status=filler_run.status,
            run_age=run_age,
        )

    async def _filler_killed_result(
        self,
        ctx: Context,
        filler_container: str,
        *,
        filler_run_status: str | None,
        run_age: timedelta,
    ) -> CheckResult:
        """Judge why the container is not running, and emit FILLER_KILLED only for a removal.

        DAH-2730: `docker ps` lists RUNNING containers only, so a filler that exited on its own
        looks exactly like one the host removed. The death diagnostics already know the difference
        — a removed container has no state at all — and only a removal is the offence this check
        withholds incentive for. An unprovable state (SSH lost, diagnostics failed) is never a
        penalty.
        """
        # collect_container_death_diagnostics folds every failure into capture_error and never
        # raises (cancellation excepted), so an unreadable state arrives as empty fields below.
        diagnostics = await collect_container_death_diagnostics(ctx.ssh, filler_container)
        what_we_saw: dict[str, object] = {
            "verified": False,
            "filler_container": filler_container,
            "executor_uuid": ctx.executor.uuid,
            "filler_run_status": filler_run_status,
            "run_age_seconds": run_age.total_seconds(),
            **diagnostics.to_log_fields(),
        }

        container_was_removed = (
            diagnostics.container_missing or diagnostics.status == _DOCKER_STATUS_REMOVING
        )
        if not container_was_removed:
            if diagnostics.status != _DOCKER_STATUS_EXITED:
                # Anything but a recorded exit is unproven: the container may be running again
                # (fillers carry `restart: unless-stopped`, so docker can bring one back between
                # the ps probe and this inspect), mid-transition, or unreadable.
                return self._filler_state_unknown_result(
                    ctx,
                    filler_container,
                    reason=(
                        f"container state {diagnostics.status} is not a death"
                        if diagnostics.status in _DOCKER_STATES_PROVING_NO_DEATH
                        else "container state could not be read"
                    ),
                    details=diagnostics.to_log_fields(),
                )
            if stopped_on_the_host(diagnostics):
                event = render_message(
                    Msg.FILLER_STOPPED_BY_HOST,
                    ctx=ctx,
                    check_id=self.check_id,
                    what={**what_we_saw, "enforced": True},
                )
                return CheckResult(passed=False, event=event, updates={})
            event = render_message(
                Msg.FILLER_CONTAINER_EXITED,
                ctx=ctx,
                check_id=self.check_id,
                what={**what_we_saw, "enforced": False},
            )
            return CheckResult(passed=True, event=event, updates={})

        mark = await _removal_mark(ctx, filler_container)
        if mark == FILLER_STOPPED_BY_HOST_BEFORE_REMOVAL:
            # the host stopped it before our removal took it away: the stop is the host's, as if seen above
            event = render_message(
                Msg.FILLER_STOPPED_BY_HOST,
                ctx=ctx,
                check_id=self.check_id,
                what={**what_we_saw, "stopped_before_validator_removal": True, "enforced": True},
            )
            return CheckResult(passed=False, event=event, updates={})
        if mark is not None:
            # only this removal, of this node's container, is ours: a stop judged above or another filler still books.
            # The missing report sent before this still feeds the backend's close of the run
            return self._filler_state_unknown_result(
                ctx, filler_container, reason="the validator removed this filler itself"
            )

        event = render_message(
            Msg.FILLER_KILLED,
            ctx=ctx,
            check_id=self.check_id,
            what={**what_we_saw, "enforced": True},
        )
        return CheckResult(passed=False, event=event, updates={})

    def _filler_state_unknown_result(
        self,
        ctx: Context,
        filler_container: str,
        *,
        reason: str,
        details: dict[str, object] | None = None,
    ) -> CheckResult:
        event = render_message(
            Msg.FILLER_STATE_UNKNOWN,
            ctx=ctx,
            check_id=self.check_id,
            what={
                "filler_container": filler_container,
                "executor_uuid": ctx.executor.uuid,
                "reason": reason,
                **(details or {}),
            },
        )
        return CheckResult(passed=True, event=event, updates={})
