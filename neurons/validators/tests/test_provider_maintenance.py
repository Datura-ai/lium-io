"""DAH-4709: a node in a running provider maintenance window at the cycle snapshot fails PROVIDER_MAINTENANCE.

Running = listed in the snapshot's maintenance_executor_ids, not the job_batch_id label; verification is
kept; a rented node is judged after its pod states are read and a downed pod is not recovered.
"""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from helpers import build_context_config, build_services, build_state
from neurons.validators.src.services.task.checks.provider_maintenance import (
    ProviderMaintenanceCheck,
    maintenance_window_at_cycle_start,
)
from neurons.validators.src.services.task.checks.rented_machine import TenantEnforcementCheck
from neurons.validators.src.services.task.messages import TenantEnforcementMessages
from neurons.validators.src.services.task.pipeline import ParallelStage
from neurons.validators.src.services.task.pipeline_factory import PipelineFactory
from neurons.validators.src.services.task.result_handler import ResultHandler
from test_rented_machine_check import (
    DummyBackendClient,
    DummyScoreCalculator,
    DummySSHClient,
    build_rented_data,
)

from protocol.vc_protocol.compute_requests import MaintenanceWindow, RentedExecutorsResponse

EXECUTOR = "executor-123"
START = datetime(2026, 10, 23, 10, 0, tzinfo=UTC)
END = START + timedelta(hours=6)
WINDOW = MaintenanceWindow(starting_at=START, expiring_at=END)
POD = {"containers": [{"name": "tenant-123", "pod_id": "pod-1"}]}


def _batch(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%d %H:%M:%S")


def _ctx(
    context_factory,
    cycle_start: datetime,
    *,
    rented_machine=None,
    ssh=None,
    backend=None,
    services=None,
    running=None,
):
    rented_data = build_rented_data(EXECUTOR, rented_machine) or RentedExecutorsResponse(
        executors={}, banned_guids=[]
    )
    rented_data = rented_data.model_copy(
        update={
            "maintenance_windows_by_executor": {EXECUTOR: WINDOW},
            # the backend lists a node running at the snapshot; default: running at the cycle start
            "maintenance_executor_ids": [EXECUTOR]
            if (START <= cycle_start < END if running is None else running)
            else [],
        }
    )
    services = services or build_services(
        score_calculator=DummyScoreCalculator(), backend=backend or DummyBackendClient(active=True)
    )
    return context_factory(
        services=services,
        config=build_context_config(job_batch_id=_batch(cycle_start)),
        state=build_state(gpu_processes=[], gpu_details=[], rented_data=rented_data),
        ssh=ssh,
        collateral_deposited=True,
        is_rental_succeed=True,
        contract_version="v1.0.0",
    )


@pytest.mark.asyncio
async def test_a_window_finished_before_the_snapshot_no_longer_fails_a_late_running_cycle(
    context_factory,
):
    # 31 Oct: label 10:19:48 inside the window, but the cycle ran from 10:33 and the provider finished at 10:31
    ctx = _ctx(context_factory, START + timedelta(minutes=20), running=False)

    assert maintenance_window_at_cycle_start(ctx) is None
    assert (await ProviderMaintenanceCheck().run(ctx)).passed is True


@pytest.mark.asyncio
async def test_an_idle_node_in_its_window_fails_without_clearing_verification(context_factory):
    result = await ProviderMaintenanceCheck().run(_ctx(context_factory, START))

    assert result.passed is False
    assert ProviderMaintenanceCheck.fatal is True
    assert result.event.reason_code == "PROVIDER_MAINTENANCE"
    assert "clear_verified_job_info" not in result.updates


@pytest.mark.asyncio
async def test_an_idle_node_outside_its_window_passes(context_factory):
    result = await ProviderMaintenanceCheck().run(_ctx(context_factory, END))

    assert result.passed is True


@pytest.mark.asyncio
async def test_a_rented_node_passes_on_to_tenant_enforcement(context_factory):
    result = await ProviderMaintenanceCheck().run(_ctx(context_factory, START, rented_machine=POD))

    assert result.passed is True


@pytest.mark.parametrize("owner, in_window", [(None, True), ("miner-hotkey", True), ("other-hotkey", False)])
@pytest.mark.asyncio
async def test_the_result_carries_the_window_the_check_read(context_factory, owner, in_window):
    ctx = _ctx(context_factory, START)
    ctx.state.rented_data.executor_owner_hotkeys = {EXECUTOR: owner} if owner else {}

    check = await ProviderMaintenanceCheck().run(ctx)
    result = await ResultHandler(redis_service=None, dry_run=True).handle_result(
        context=ctx,
        miner_info=SimpleNamespace(miner_hotkey=ctx.miner_hotkey, job_batch_id="batch-1"),
        executor_info=ctx.executor,
        verified_job_info={},
        log_text="x",
        success=check.passed,
    )

    assert check.passed is not in_window
    assert result.is_in_maintenance is in_window


@pytest.mark.parametrize("fast_path", [False, True])
def test_the_idle_check_runs_before_every_probe(fast_path):
    names: list[str] = []
    for chk in PipelineFactory.build_checks(fast_path=fast_path):
        names.extend(
            type(c).__name__ for c in (chk.checks if isinstance(chk, ParallelStage) else [chk])
        )

    at = names.index("ProviderMaintenanceCheck")
    for probe in (
        "PortConnectivityCheck",
        "RegistryPullCheck",
        "ContainerDownloadSpeedCheck",
        "VerifyXCheck",
        "RentalProbeCheck",
        "TenantEnforcementCheck",
    ):
        assert at < names.index(probe), probe


@pytest.mark.asyncio
async def test_a_rented_node_in_its_window_with_a_downed_pod_is_maintenance_not_recovered(
    context_factory,
):
    backend = DummyBackendClient(active=True)
    services = build_services(score_calculator=DummyScoreCalculator(), backend=backend)
    ctx = _ctx(
        context_factory,
        START,
        rented_machine=POD,
        ssh=DummySSHClient(pod_running=False),
        services=services,
    )

    result = await TenantEnforcementCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == "PROVIDER_MAINTENANCE"
    assert "clear_verified_job_info" not in result.updates
    assert result.updates["rented"] is True
    assert {s.pod_id: s.container_state.value for s in result.updates["state"].pod_states} == {
        "pod-1": "exited"
    }
    assert backend.called_with == []
    services.pod_recovery.recover_pod_after_stale_vloopback_mount.assert_not_called()


@pytest.mark.asyncio
async def test_a_rented_node_in_its_window_with_a_running_pod_is_maintenance(context_factory):
    ctx = _ctx(context_factory, START, rented_machine=POD, ssh=DummySSHClient(pod_running=True))

    result = await TenantEnforcementCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == "PROVIDER_MAINTENANCE"
    assert {s.pod_id: s.container_state.value for s in result.updates["state"].pod_states} == {
        "pod-1": "running"
    }


@pytest.mark.asyncio
async def test_after_the_window_a_downed_pod_is_pod_not_running_again(context_factory):
    ctx = _ctx(context_factory, END, rented_machine=POD, ssh=DummySSHClient(pod_running=False))

    result = await TenantEnforcementCheck().run(ctx)

    assert result.event.reason_code == TenantEnforcementMessages.POD_NOT_RUNNING.reason
    assert result.updates["clear_verified_job_info"] is True


OTHER_NODE = "executor-456"


@pytest.mark.parametrize(
    "listed, owners, holders, in_window",
    [
        (EXECUTOR, {}, None, True),  # no owner sent: as before
        (EXECUTOR, {EXECUTOR: "miner-hotkey"}, None, True),
        (EXECUTOR, {EXECUTOR: "other-hotkey"}, None, False),
        # the cards are anchored to another node of this miner
        (OTHER_NODE, {OTHER_NODE: "miner-hotkey"}, [f"miner-hotkey:{OTHER_NODE}"] * 2, True),
        (OTHER_NODE, {}, [f"miner-hotkey:{OTHER_NODE}"] * 2, True),
        # one card moved over, a free card, another miner's anchor, a record without a hotkey, no read this cycle
        (OTHER_NODE, {}, [f"miner-hotkey:{OTHER_NODE}", f"miner-hotkey:{EXECUTOR}"], False),
        (OTHER_NODE, {}, [f"miner-hotkey:{OTHER_NODE}", None], False),
        (OTHER_NODE, {}, [f"other-hotkey:{OTHER_NODE}"] * 2, False),
        (OTHER_NODE, {}, [OTHER_NODE] * 2, False),
        (OTHER_NODE, {}, [None, None], False),
        (OTHER_NODE, {}, None, False),
    ],
)
@pytest.mark.asyncio
async def test_the_window_is_read_for_this_miners_node(context_factory, listed, owners, holders, in_window):
    rented_data = RentedExecutorsResponse(
        executors={},
        maintenance_executor_ids=[listed],
        maintenance_windows_by_executor={listed: WINDOW},
        executor_owner_hotkeys=owners,
    )
    ctx = context_factory(
        state=build_state(rented_data=rented_data),
        config=build_context_config(job_batch_id=_batch(START)),
        miner_hotkey="miner-hotkey",
    ).model_copy(
        update={"gpu_anchor_holders_seen": holders and {f"gpu-{i}": holder for i, holder in enumerate(holders)}}
    )

    result = await ProviderMaintenanceCheck().run(ctx)

    assert result.passed is not in_window
    assert OTHER_NODE not in str(result.event.what_we_saw)


@pytest.mark.parametrize("fast_path", [False, True])
def test_the_idle_check_runs_after_the_cards_are_read(fast_path):
    names = [type(chk).__name__ for chk in PipelineFactory.build_checks(fast_path=fast_path)]

    assert names.index("GpuAttestationIdentityCheck") < names.index("ProviderMaintenanceCheck")
