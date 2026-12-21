"""An open SSH session that drops under a check is reconnected once and the check runs again.

An executor image release makes providers' auto-updaters recreate the executor container, which closes every
open validator session at once. The check that was running then reports the dead session, not the node: the
pipeline reconnects once per run and runs it again. A failed reconnect, a second drop or a check that leaves
host state behind keeps today's transport failure, which the bounded image-rollout window withholds.
"""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import asyncssh
import pytest
from services.task.checks.container_download_speed import ContainerDownloadSpeedCheck
from services.task.checks.custom_build_orphan_sweep import CustomBuildOrphanSweepCheck
from services.task.checks.gpu_thermal_throttle import GpuThermalThrottleCheck
from services.task.checks.gpu_usage import GpuUsageCheck
from services.task.checks.idle_disk_write import IdleDiskWriteCheck
from services.task.checks.registry_pull import RegistryPullCheck
from services.task.checks.sshd_bootstrap import SshdBootstrapCheck
from services.task.checks.gpu_attestation_identity import GpuAttestationIdentityCheck
from services.task.checks.gpu_fault_probe import GpuFaultProbeCheck
from services.task.checks.gpu_loss_hold import GpuLossHoldCheck
from services.task.checks.gpu_memory_health import GpuMemoryHealthCheck
from services.task.checks.hardware_identity import HardwareIdentityCheck
from services.task.checks.machine_spec_scrape import MachineSpecScrapeCheck
from services.task.checks.post_rental_gpu_recheck import PostRentalGpuRecheckCheck
from services.task.checks.rented_throughput import RentedThroughputCheck
from services.task.checks.verifyx import VerifyXCheck, VerifyXColdRetryCheck
from services.task.checks.inspector import InspectorRentedCheck
from services.task.checks.port_connectivity import PortConnectivityCheck
from services.task.checks.rental_probe import RentalProbeCheck
from services.task.checks.rented_gpu_drop import RentedGpuDropCheck
from services.task.checks.rented_machine import TenantEnforcementCheck
from services.task.checks.stale_container_cleanup import StaleContainerCleanupCheck
from services.task.availability import REASONS_THAT_HIDE_AT_ONCE, failed_check_event
from services.task.models import AVAILABILITY_CATEGORY, ValidationEvent
from services.task.pipeline import CheckResult, Context, Pipeline, _replays_after_session_drop

from tests.helpers import make_context

pytestmark = pytest.mark.asyncio


TRANSPORT = "EXECUTOR_TRANSPORT_UNREACHABLE"


def _ends_on_the_dead_session(ok, events, own: str = "GPU_VERIFICATION_FAILED"):
    # the check's own event stays, then the run ends on the transport failure
    assert not ok and [e.reason_code for e in events[-2:]] == [own, TRANSPORT]


class _NullSink:
    async def emit(self, event: ValidationEvent) -> None:
        pass


def _session(closed: bool = False) -> MagicMock:
    ssh = MagicMock(spec=asyncssh.SSHClientConnection)
    ssh.is_closed.return_value = closed
    return ssh


def _event(reason: str) -> ValidationEvent:
    return ValidationEvent(
        event=reason,
        reason_code=reason,
        severity="info",
        impact="x",
        check_id="c",
        when=datetime.now(UTC),
    )


class _Check:
    """Fails the first `drops` runs by closing the session it ran on, as a recreated container does."""

    check_id = "executor.validate.port_connectivity"
    fatal = True
    replays_after_session_drop = True

    def __init__(self, drops: int, raises: bool = False):
        self.drops = drops
        self.raises = raises
        self.sessions: list[MagicMock] = []

    async def run(self, ctx: Context) -> CheckResult:
        self.sessions.append(ctx.ssh)
        if len(self.sessions) <= self.drops:
            ctx.ssh.is_closed.return_value = True
            if self.raises:
                raise asyncssh.ChannelOpenError(
                    asyncssh.OPEN_CONNECT_FAILED, "SSH connection closed"
                )
            return CheckResult(passed=False, event=_event("EXECUTOR_TRANSPORT_UNREACHABLE"))
        return CheckResult(passed=True, event=_event("PORTS_OK"))


def _ctx(ssh: MagicMock) -> Context:
    return make_context(ssh=ssh)


def _reconnect(sessions: list[MagicMock]):
    calls = []

    async def reconnect():
        calls.append(1)
        session = sessions.pop(0)
        if isinstance(session, Exception):
            raise session
        return session

    return reconnect, calls


class _ReconnectsItself:
    """Opens its own fresh session, as the inspector does after a read left its channel taken."""

    check_id = "executor.validate.inspector_rented"
    fatal = False
    replays_after_session_drop = False

    def __init__(self):
        self.outcomes: list[object] = []

    async def run(self, ctx: Context) -> CheckResult:
        for _ in range(2):
            try:
                self.outcomes.append(await ctx.reconnect())
            except asyncssh.Error as exc:
                self.outcomes.append(exc)
        return CheckResult(passed=True, event=_event("CLEAN"))


async def test_a_checks_own_reconnect_spends_the_runs_one_reconnect():
    check, fresh = _ReconnectsItself(), _session()
    reconnect, calls = _reconnect([fresh])

    ok, _, _ = await Pipeline([check], _NullSink(), reconnect=reconnect).run(_ctx(_session()))

    assert ok and len(calls) == 1
    assert check.outcomes[0] is fresh and isinstance(check.outcomes[1], asyncssh.ConnectionLost)


@pytest.mark.parametrize("raises", [False, True])
async def test_a_check_whose_session_dropped_runs_again_on_a_new_session(raises):
    check = _Check(drops=1, raises=raises)
    fresh = _session()
    reconnect, calls = _reconnect([fresh])

    ok, events, _ = await Pipeline([check], _NullSink(), reconnect=reconnect).run(_ctx(_session()))

    assert ok and [e.reason_code for e in events] == ["PORTS_OK"]
    assert len(calls) == 1 and check.sessions[1] is fresh


class _FailsOnDrop(_Check):
    """Returns a verdict of its own on the dead session, as CapabilityCheck does."""

    async def run(self, ctx: Context) -> CheckResult:
        self.sessions.append(ctx.ssh)
        if len(self.sessions) <= self.drops:
            ctx.ssh.is_closed.return_value = True
            return CheckResult(passed=False, event=_event("GPU_VERIFICATION_FAILED"))
        return CheckResult(passed=True, event=_event("PORTS_OK"))


async def test_a_failed_reconnect_ends_the_run_on_the_transport_failure():
    reconnect, calls = _reconnect([OSError("connection refused")])

    _ends_on_the_dead_session(
        *(await Pipeline([_FailsOnDrop(drops=1)], _NullSink(), reconnect=reconnect).run(_ctx(_session())))[:2]
    )
    assert len(calls) == 1


async def test_a_second_drop_keeps_the_transport_failure_and_there_is_no_third_try():
    check = _FailsOnDrop(drops=2)
    reconnect, calls = _reconnect([_session(), _session()])

    _ends_on_the_dead_session(*(await Pipeline([check], _NullSink(), reconnect=reconnect).run(_ctx(_session())))[:2])
    assert len(calls) == 1 and len(check.sessions) == 2


async def test_a_run_reconnects_at_most_once():
    class _Observe(_FailsOnDrop):
        fatal = False
        check_id = "host.observe.a"

    class _Later(_FailsOnDrop):
        check_id = "host.observe.b"

    first, later = _Observe(drops=2), _Later(drops=1)
    reconnect, calls = _reconnect([_session(), _session()])

    ok, events, _ = await Pipeline([first, later], _NullSink(), reconnect=reconnect).run(_ctx(_session()))
    _ends_on_the_dead_session(ok, events)
    assert len(calls) == 1 and len(later.sessions) == 0


async def test_a_check_that_leaves_host_state_is_not_replayed():
    class _StartsContainers(_FailsOnDrop):
        replays_after_session_drop = False

    check = _StartsContainers(drops=1)
    reconnect, calls = _reconnect([_session()])

    _ends_on_the_dead_session(*(await Pipeline([check], _NullSink(), reconnect=reconnect).run(_ctx(_session())))[:2])
    assert not calls and len(check.sessions) == 1


def test_a_check_that_does_not_opt_in_is_not_replayed():
    class _Unmarked:
        check_id = "host.validate.unmarked"

    assert _replays_after_session_drop(_Unmarked()) is False


def test_checks_that_write_redis_or_host_state_are_not_replayable():
    for check in (
        IdleDiskWriteCheck,
        GpuThermalThrottleCheck,
        SshdBootstrapCheck,
        RegistryPullCheck,
        ContainerDownloadSpeedCheck,
        CustomBuildOrphanSweepCheck,
        GpuUsageCheck,
    ):
        assert getattr(check, "replays_after_session_drop", False) is False


def test_checks_that_start_containers_or_recover_pods_are_not_replayable():
    for check in (
        PortConnectivityCheck,
        RentalProbeCheck,
        TenantEnforcementCheck,
        GpuMemoryHealthCheck,
        GpuLossHoldCheck,
        RentedGpuDropCheck,
        GpuFaultProbeCheck,
        InspectorRentedCheck,
        MachineSpecScrapeCheck,
        VerifyXCheck,
        VerifyXColdRetryCheck,
        GpuAttestationIdentityCheck,
        PostRentalGpuRecheckCheck,
        RentedThroughputCheck,
        HardwareIdentityCheck,
        StaleContainerCleanupCheck,
    ):
        assert check.replays_after_session_drop is False


async def test_a_failure_on_a_session_that_stayed_open_stands():
    class _Fails(_Check):
        async def run(self, ctx):
            self.sessions.append(ctx.ssh)
            return CheckResult(passed=False, event=_event("PORT_VERIFICATION_FAILED"))

    reconnect, calls = _reconnect([_session()])

    ok, events, _ = await Pipeline([_Fails(drops=0)], _NullSink(), reconnect=reconnect).run(
        _ctx(_session())
    )

    assert not ok and events[-1].reason_code == "PORT_VERIFICATION_FAILED" and not calls


async def test_without_a_reconnect_a_dropped_session_ends_the_run_as_before():
    with pytest.raises(asyncssh.ChannelOpenError):
        await Pipeline([_Check(drops=1, raises=True)], _NullSink()).run(_ctx(_session()))


async def test_a_check_that_already_reports_the_dead_session_keeps_its_own_event():
    class _PortCheck(_Check):
        replays_after_session_drop = False

    reconnect, calls = _reconnect([_session()])

    ok, events, _ = await Pipeline([_PortCheck(drops=1)], _NullSink(), reconnect=reconnect).run(
        _ctx(_session())
    )

    assert not ok and events[-1].reason_code == "EXECUTOR_TRANSPORT_UNREACHABLE" and not calls


@pytest.mark.parametrize("observed_digest", [None, "sha256:" + "b" * 64])
@pytest.mark.parametrize("dropped", [True, False])
@pytest.mark.parametrize("reason", sorted(REASONS_THAT_HIDE_AT_ONCE))
async def test_a_fault_that_hides_the_node_stays_the_verdict_when_the_session_drops(reason, dropped, observed_digest):
    # review r4483525738: the hide is read off the run's last event, so the transport failure must not follow it.
    # A completed image verdict stays the verdict with or without a digest: the session's closing is the host's to
    # cause, so it never turns a finding into a transport failure.
    class _ReadsAFault:
        check_id = "gpu.validate.nvlink_fault"
        fatal = True
        replays_after_session_drop = False

        async def run(self, ctx: Context) -> CheckResult:
            ctx.ssh.is_closed.return_value = dropped
            event = _event(reason).model_copy(update={"what_we_saw": {"observed_digest": observed_digest}})
            return CheckResult(passed=False, event=event, fatal=True)

    ok, events, _ = await Pipeline([_ReadsAFault()], _NullSink(), reconnect=AsyncMock()).run(_ctx(_session()))

    assert not ok and [e.reason_code for e in events] == [reason]
    assert failed_check_event(ok, events).what_we_saw["failed_reason"] == reason


async def test_an_availability_finding_stays_the_verdict_when_the_session_drops():
    # review r4483525753: a GPU loss read before the drop ends the run as itself, so no rollout window withholds it
    class _LosesAGpu:
        check_id = "gpu.validate.loss_hold"
        fatal = True
        replays_after_session_drop = False

        async def run(self, ctx: Context) -> CheckResult:
            ctx.ssh.is_closed.return_value = True
            event = _event("GPU_LOST").model_copy(update={"category": AVAILABILITY_CATEGORY})
            return CheckResult(passed=False, event=event, fatal=True)

    ok, events, _ = await Pipeline([_LosesAGpu()], _NullSink(), reconnect=AsyncMock()).run(_ctx(_session()))

    assert not ok and [e.reason_code for e in events] == ["GPU_LOST"]


@pytest.mark.parametrize("reconnect_outcome", ["fails", "replay reads nothing", "no reconnect"])
async def test_a_fault_read_before_the_drop_is_not_replayed_away(reconnect_outcome):
    # review r4484301862: a replay that reads no report would pass over the fault the first run read
    class _ReadsAFaultThenNothing:
        check_id = "gpu.validate.nvlink_fault"
        fatal = True

        def __init__(self):
            self.runs = 0

        async def run(self, ctx: Context) -> CheckResult:
            self.runs += 1
            if self.runs > 1:
                return CheckResult(passed=True, event=_event("NVLINK_UNKNOWN"))
            ctx.ssh.is_closed.return_value = True
            return CheckResult(passed=False, event=_event("NVLINK_FAULT"), fatal=True)

    check = _ReadsAFaultThenNothing()
    reconnect = {
        "fails": AsyncMock(side_effect=OSError("refused")),
        "replay reads nothing": AsyncMock(return_value=_session()),
        "no reconnect": None,
    }[reconnect_outcome]

    ok, events, _ = await Pipeline([check], _NullSink(), reconnect=reconnect).run(_ctx(_session()))

    assert not ok and events[-1].reason_code == "NVLINK_FAULT" and check.runs == 1
    assert failed_check_event(ok, events).what_we_saw["failed_reason"] == "NVLINK_FAULT"


async def test_a_gpu_loss_in_a_failed_checks_extra_events_stays_the_verdict_when_the_session_drops():
    # review 4491529157: the recheck's failure carries GPU_LOST as an extra event; the run must end on that failure,
    # which no rollout window withholds, not on the transport failure
    from services.executor_rollout import ROLLOUT_FAILURE_REASONS

    class _RecheckFailsThenDrops:
        check_id = "gpu.post_rental_recheck"
        fatal = True

        async def run(self, ctx: Context) -> CheckResult:
            ctx.ssh.is_closed.return_value = True
            lost = _event("GPU_LOST").model_copy(update={"category": AVAILABILITY_CATEGORY})
            return CheckResult(
                passed=False, event=_event("POST_RENTAL_GPU_RECHECK_FAILED"), fatal=True, extra_events=[lost]
            )

    ok, events, _ = await Pipeline([_RecheckFailsThenDrops()], _NullSink(), reconnect=AsyncMock()).run(
        _ctx(_session())
    )

    assert not ok and events[-1].reason_code == "POST_RENTAL_GPU_RECHECK_FAILED"
    assert "GPU_LOST" in [e.reason_code for e in events] and TRANSPORT not in [e.reason_code for e in events]
    assert "POST_RENTAL_GPU_RECHECK_FAILED" not in ROLLOUT_FAILURE_REASONS and TRANSPORT in ROLLOUT_FAILURE_REASONS


@pytest.mark.parametrize("outcome", ["passes", "raises"])
async def test_a_failed_reconnect_ends_the_run_on_the_transport_failure_whatever_the_check_returned(outcome):
    # lio#1827 review at f6eb625: a provider that closes SSH after a passing replayable check and refuses the
    # reconnect must not carry the run on a dead session (or end it as an exception with no verdict)
    class _DropsThen(_Check):
        async def run(self, ctx: Context) -> CheckResult:
            self.sessions.append(ctx.ssh)
            ctx.ssh.is_closed.return_value = True
            if outcome == "raises":
                raise asyncssh.ChannelOpenError(asyncssh.OPEN_CONNECT_FAILED, "SSH connection closed")
            return CheckResult(passed=True, event=_event("PORTS_OK"))

    class _Later(_Check):
        check_id = "host.observe.later"

    later = _Later(drops=0)
    reconnect, calls = _reconnect([OSError("connection refused")])

    ok, events, _ = await Pipeline([_DropsThen(drops=0), later], _NullSink(), reconnect=reconnect).run(
        _ctx(_session())
    )

    assert not ok and events[-1].reason_code == TRANSPORT
    assert [e.reason_code for e in events] == (["PORTS_OK", TRANSPORT] if outcome == "passes" else [TRANSPORT])
    assert len(calls) == 1 and not later.sessions


@pytest.mark.parametrize("probe", ["host_pid_max", "host_ip_forward", "rental_network"])
@pytest.mark.parametrize("second_stall", [False, True])
async def test_stalled_channel_read_replaces_the_connection_at_most_once(monkeypatch, probe, second_stall):
    import asyncio

    from services.task.checks.host_ip_forward import HostIpForwardCheck
    from services.task.checks.host_pid_max import HostPidMaxCheck
    from services.task.checks.rental_network import RentalNetworkCheck
    from tests.test_host_ip_forward_check import _ctx as host_context, _ssh as answering

    monkeypatch.setattr(f"services.task.checks.{probe}.READ_TIMEOUT_SECONDS", 0.02)
    check, answer = {
        "host_pid_max": (HostPidMaxCheck(), "4194304"),
        "host_ip_forward": (HostIpForwardCheck(), "1"),
        "rental_network": (
            RentalNetworkCheck(),
            '[{"Driver":"bridge","Options":{"com.docker.network.bridge.enable_icc":"false"}}]',
        ),
    }[probe]
    pending = []

    def stalled():
        ssh = _session()
        opening = asyncio.get_running_loop().create_future()
        pending.append(opening)
        ssh.create_process.return_value = opening
        return ssh

    old = stalled()
    fresh = stalled() if second_stall else answering(0, answer)
    reconnect, calls = _reconnect([fresh])
    try:
        ok, events, _ = await Pipeline([check], _NullSink(), reconnect=reconnect).run(host_context(old))
        assert len(calls) == 1
        old.abort.assert_called_once()
        assert ok is not second_stall
        assert (events[-1].reason_code == TRANSPORT) is second_stall
    finally:
        for opening in pending:
            opening.cancel()
