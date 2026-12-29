from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from neurons.validators.src.protocol.vc_protocol.compute_requests import (
    FillerRunActiveResponse,
    NetworkEMA,
    PodRentalActiveResponse,
    RentedExecutor,
    RentedExecutorsResponse,
    RentedPod,
)
from neurons.validators.src.services.const import FILLER_CONTAINER_PREFIX, POD_CONTAINER_PREFIX
from neurons.validators.src.services.task.checks import gpu_usage
from neurons.validators.src.services.task.checks.gpu_usage import GpuUsageCheck, PodRentalState
from neurons.validators.src.services.task.checks.rented_machine import (
    PodRunningAndAuthorizedKeys,
    TenantEnforcementCheck,
)
from neurons.validators.src.services.task.messages import GpuUsageMessages as Msg
from neurons.validators.src.services.task.messages import TenantEnforcementMessages as TenantMsg
from neurons.validators.src.services.task.pipeline import Pipeline
from neurons.validators.src.services.task.score_calculator import calculate_scores

from neurons.validators.src.services.redis_service import (
    EDIT_PARKED_CONTAINER_PREFIX,
    STOPPED_BY_RECOVERY_PREFIX,
    verifyx_stale_runs_key,
)
from tests.helpers import FakeRedis, build_context_config, build_services, build_state, default_executor


@pytest.mark.parametrize(
    "gpu_details,gpu_processes,expected_pass,expected_reason",
    [
        # No processes - should pass
        (
            [{"gpu_utilization": 10, "memory_utilization": 10}],
            [],
            True,
            Msg.USAGE_OK.reason,
        ),
        # Usage within limits, owner unreadable — inability to measure is not a violation
        (
            [{"gpu_utilization": 3, "memory_utilization": 4}],
            [{"pid": 1234, "name": "test"}],
            True,
            Msg.USAGE_OK.reason,
        ),
        # GPU utilization at limit (>= 5%) - should fail
        (
            [{"gpu_utilization": 5, "memory_utilization": 3}],
            [{"pid": 1234, "name": "test"}],
            False,
            Msg.USAGE_HIGH.reason,
        ),
        # GPU utilization exceeds limit - should fail
        (
            [{"gpu_utilization": 10, "memory_utilization": 3}],
            [{"pid": 1234, "name": "test"}],
            False,
            Msg.USAGE_HIGH.reason,
        ),
        # Memory utilization exceeds limit (> 5%) - should fail
        (
            [{"gpu_utilization": 3, "memory_utilization": 6}],
            [{"pid": 1234, "name": "test"}],
            False,
            Msg.USAGE_HIGH.reason,
        ),
        # Both exceed limits - should fail
        (
            [{"gpu_utilization": 10, "memory_utilization": 10}],
            [{"pid": 1234, "name": "test"}, {"pid": 5678, "name": "test2"}],
            False,
            Msg.USAGE_HIGH.reason,
        ),
    ],
)
@pytest.mark.asyncio
async def test_gpu_usage_check(
    gpu_details,
    gpu_processes,
    expected_pass,
    expected_reason,
    context_factory,
):
    services = build_services()
    config = build_context_config()
    state = build_state(gpu_details=gpu_details, gpu_processes=gpu_processes)

    ctx = context_factory(services=services, config=config, state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is expected_pass
    assert result.event.reason_code == expected_reason

    # Verify the what_we_saw field contains process count
    if gpu_processes:
        assert result.event.what_we_saw.get("process_count") == len(gpu_processes)


@pytest.mark.asyncio
async def test_gpu_usage_orphaned_container(context_factory):
    """Test detection of orphaned rental containers."""
    services = build_services()
    config = build_context_config()

    # GPU usage exceeds limits with orphaned rental container
    pod_id = "5703f4c9-c2f4-4fae-a652-3dee4753030a"
    container_name = f"{POD_CONTAINER_PREFIX}{pod_id}"
    gpu_details = [{"gpu_utilization": 100, "memory_utilization": 61}]
    gpu_processes = [
        {
            "pid": 3217038,
            "info": "0::/../df2b545dac1b4caa3642d0db98ca054a0d923a1d0a3e470b60852c5aac81301f/init.scope",
            "container_name": container_name,
        }
    ]

    state = build_state(gpu_details=gpu_details, gpu_processes=gpu_processes)
    ctx = context_factory(services=services, config=config, state=state, rented=False)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.ORPHANED_CONTAINER.reason
    assert result.event.what_we_saw.get("orphaned_container") == container_name
    assert result.event.what_we_saw.get("rental_status") == "Lium has no rental for it"
    assert result.event.what_we_saw.get("container_status") == "still running"
    # DAH-5117: no record of the rental ending, so the stale cleanup keeps it: no removal promise
    remediation = result.event.remediation
    assert "within about 30 minutes" not in remediation
    assert "the node passes again" not in remediation
    assert "Lium cannot confirm a rental of it on this node" in remediation
    assert "contact Lium support" in remediation
    assert "docker rm" not in remediation


@pytest.mark.asyncio
async def test_a_pod_named_container_lium_never_issued_is_left_to_the_provider(context_factory):
    container_name = f"{POD_CONTAINER_PREFIX}mine"
    state = build_state(
        gpu_details=[{"gpu_utilization": 100, "memory_utilization": 61}],
        gpu_processes=[{"pid": 1, "info": "0::/x/init.scope", "container_name": container_name}],
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state, rented=False)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.ORPHANED_CONTAINER.reason
    assert "Lium cannot confirm a rental of it on this node" in result.event.remediation
    assert "never removes" not in result.event.remediation
    assert "stop" not in result.event.remediation.lower()


# --- A rental that ends while the run is inside it is teardown, not an orphan ---
# The scrape reads the GPU processes at the start of the run. TenantEnforcementCheck then finds the
# pod the snapshot listed no longer running, the backend calls its rental inactive, and the run goes
# on as unrented, with the stopping pod container still in the process list.

TEARDOWN_POD_ID = "5703f4c9-c2f4-4fae-a652-3dee4753030a"
TEARDOWN_POD = f"{POD_CONTAINER_PREFIX}{TEARDOWN_POD_ID}"
BUSY_GPU = [{"gpu_utilization": 100, "memory_utilization": 61}]
IDLE_GPU_HOLDING_VRAM = [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 9000}]


class _Scores:
    def __init__(self, actual_score: float = 1.0, job_score: float = 1.0):
        self.actual_score = actual_score
        self.job_score = job_score
        self.rented_flags: list[bool] = []

    def __call__(self, ctx, rented: bool):
        self.rented_flags.append(rented)
        return self.actual_score, self.job_score, ""


def _pod_process(container_name: str = TEARDOWN_POD, pid: int = 3217038) -> dict:
    return {"pid": pid, "info": "0::/../docker-a.scope", "container_name": container_name}


def _snapshot_with_pod(
    pod_id: str = TEARDOWN_POD_ID, *, last_verifyx_download_speed: float | None = None
) -> RentedExecutorsResponse:
    network_ema = (
        {default_executor().uuid: NetworkEMA(ema_verifyx_download_speed=last_verifyx_download_speed)}
        if last_verifyx_download_speed is not None
        else {}
    )
    return RentedExecutorsResponse(
        executors={
            default_executor().uuid: RentedExecutor(
                miner_hotkey="miner-hotkey",
                executor_ip_address="127.0.0.1",
                executor_ip_port="22",
                pods=[RentedPod(pod_id=pod_id, container_name=f"{POD_CONTAINER_PREFIX}{pod_id}")],
            )
        },
        network_ema=network_ema,
    )


def _scored_ctx(context_factory, *, rented_data: RentedExecutorsResponse):
    """An idle node scored by the real calculator, with the scrape's specs as they stand at this check:
    VerifyXCheck, the only writer of the download-speed EMA, has not run yet."""
    services = build_services(score_calculator=calculate_scores)
    services.backend.get_pod_rental_active.return_value = _closed(minutes_ago=1)
    state = build_state(
        gpu_details=BUSY_GPU,
        gpu_processes=[_pod_process()],
        rented_data=rented_data,
        specs={"network": {"download_speed": 900.0}},
    )
    return context_factory(
        executor=default_executor().model_copy(update={"price_per_gpu": None}),
        services=services,
        config=build_context_config(),
        state=state,
        collateral_deposited=True,
    )


def _closed(minutes_ago: float) -> PodRentalActiveResponse:
    return PodRentalActiveResponse(
        active=False,
        executor_id=default_executor().uuid,
        rental_closed_at=datetime.now(timezone.utc) - timedelta(minutes=minutes_ago),
    )


def _unrented_ctx(context_factory, *, pod_rental, rented_data=None, gpu_processes=None, scores=None):
    services = build_services(score_calculator=scores or _Scores())
    services.backend.get_pod_rental_active.return_value = pod_rental
    state = build_state(
        gpu_details=BUSY_GPU,
        gpu_processes=gpu_processes or [_pod_process()],
        rented_data=rented_data or RentedExecutorsResponse(executors={}),
    )
    return context_factory(services=services, config=build_context_config(), state=state, rented=False)


class _ListSink:
    def __init__(self):
        self.events = []

    async def emit(self, event) -> None:
        self.events.append(event)


async def _run_the_renter_ending_mid_run(ctx):
    sink = _ListSink()
    rented_machine = "neurons.validators.src.services.task.checks.rented_machine"
    with (
        patch(
            f"{rented_machine}._check_pod_running_and_read_authorized_keys",
            AsyncMock(return_value=PodRunningAndAuthorizedKeys(running=False, authorized_keys=[])),
        ),
        patch(f"{rented_machine}._collect_pod_diagnostics", AsyncMock(return_value={})),
    ):
        ok, events, final_ctx = await Pipeline([TenantEnforcementCheck(), GpuUsageCheck()], sink).run(ctx)
    return ok, events, final_ctx, sink


@pytest.mark.asyncio
async def test_the_renter_ending_the_rental_mid_run_is_not_an_orphan(context_factory):
    ctx = _scored_ctx(context_factory, rented_data=_snapshot_with_pod(last_verifyx_download_speed=800.0))

    ok, events, final_ctx, sink = await _run_the_renter_ending_mid_run(ctx)

    assert [event.reason_code for event in events] == [
        TenantMsg.STALE_POD_NOT_RUNNING.reason,
        Msg.USAGE_OK.reason,
    ]
    assert events[-1].what_we_saw["pod_containers"][0].state is PodRentalState.ENDED_DURING_RUN
    assert ok is True
    assert final_ctx.rented is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_read", "second_read", "expected_state"),
    [
        (_closed(minutes_ago=1), None, PodRentalState.ENDED_DURING_RUN),
        (_closed(minutes_ago=20), None, PodRentalState.ORPHAN),
        (_closed(minutes_ago=1).model_copy(update={"executor_id": "another-node"}), None, PodRentalState.ORPHAN),
        (_closed(minutes_ago=1).model_copy(update={"executor_id": None}), None, PodRentalState.ORPHAN),
        (
            PodRentalActiveResponse(active=True, status="STOPPED", executor_id=default_executor().uuid),
            None, PodRentalState.ORPHAN,
        ),
        (
            PodRentalActiveResponse(active=False, status="DELETING", executor_id=default_executor().uuid),
            None, PodRentalState.ORPHAN,
        ),
        # a second answer always wins over the remembered one
        (_closed(minutes_ago=1), _closed(minutes_ago=20), PodRentalState.ORPHAN),
        (_closed(minutes_ago=1), PodRentalActiveResponse(active=False), PodRentalState.ORPHAN),
    ],
    ids=["within the grace", "past the grace", "another node", "no node named", "stopped", "deleting",
         "later close wins", "no close wins"],
)
async def test_a_close_confirmed_earlier_this_cycle_is_remembered(
    context_factory, first_read, second_read, expected_state
):
    ctx = _scored_ctx(context_factory, rented_data=_snapshot_with_pod(last_verifyx_download_speed=800.0))
    ctx.services.backend.get_pod_rental_active.side_effect = [first_read, second_read]

    ok, events, _, _ = await _run_the_renter_ending_mid_run(ctx)

    assert events[-1].what_we_saw["pod_containers"][0].state is expected_state
    assert ok is (expected_state is PodRentalState.ENDED_DURING_RUN)


@pytest.mark.asyncio
async def test_a_second_pods_confirmed_close_is_remembered(context_factory):
    ctx = _scored_ctx(context_factory, rented_data=_snapshot_with_pod(last_verifyx_download_speed=800.0))
    pods = ctx.state.rented_data.executors[ctx.executor.uuid].pods
    pods.insert(0, RentedPod(pod_id="sibling", container_name="pod_sibling"))
    ctx.services.backend.get_pod_rental_active.side_effect = [_closed(minutes_ago=20), _closed(minutes_ago=1), None]

    ok, events, _, _ = await _run_the_renter_ending_mid_run(ctx)

    assert events[-1].what_we_saw["pod_containers"][0].state is PodRentalState.ENDED_DURING_RUN
    assert ok is True


@pytest.mark.asyncio
async def test_teardown_passes_and_the_pipeline_goes_on(context_factory):
    ctx = _unrented_ctx(context_factory, pod_rental=_closed(minutes_ago=1), rented_data=_snapshot_with_pod())

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.halt is False
    assert result.event.reason_code == Msg.USAGE_OK.reason
    assert "docker" not in result.event.remediation


@pytest.mark.asyncio
async def test_a_pod_the_snapshot_listed_is_an_orphan_when_the_backend_cannot_confirm_it(context_factory):
    ctx = _unrented_ctx(context_factory, pod_rental=None, rented_data=_snapshot_with_pod())

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.ORPHANED_CONTAINER.reason
    assert result.event.what_we_saw["rental_status"] == "Lium could not confirm a rental for it this cycle"


@pytest.mark.asyncio
async def test_a_rental_that_ended_just_before_the_run_is_teardown(context_factory):
    ctx = _unrented_ctx(context_factory, pod_rental=_closed(minutes_ago=10))

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.USAGE_OK.reason
    assert result.event.what_we_saw["pod_containers"][0].state is PodRentalState.ENDED_RECENTLY


@pytest.mark.asyncio
async def test_a_container_whose_rental_ended_20_minutes_ago_is_an_orphan(context_factory):
    ctx = _unrented_ctx(context_factory, pod_rental=_closed(minutes_ago=20))

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.ORPHANED_CONTAINER.reason
    assert result.event.impact == "Validation skipped; score set to 0"
    assert result.event.what_we_saw["rental_status"] == "its rental ended 20 minutes ago"
    remediation = result.event.remediation
    assert remediation.startswith(
        f"{TEARDOWN_POD} is named like a Lium pod container (pod {TEARDOWN_POD_ID}), and no live "
        "rental on this node uses it: its rental ended 20 minutes ago."
    )
    assert "removes a leftover pod container by itself" in remediation
    assert "Do not remove pod containers yourself" in remediation
    assert "docker stop" not in remediation
    assert "docker rm" not in remediation


@pytest.mark.asyncio
async def test_an_ended_rental_with_no_owning_node_gets_no_removal_promise(context_factory):
    # the stale cleanup keeps it: a record naming no node cannot prove the pod ran here
    pod_rental = PodRentalActiveResponse(
        active=False, executor_id=None, rental_closed_at=datetime.now(timezone.utc) - timedelta(minutes=20)
    )
    ctx = _unrented_ctx(context_factory, pod_rental=pod_rental)

    result = await GpuUsageCheck().run(ctx)

    assert result.event.reason_code == Msg.ORPHANED_CONTAINER.reason
    assert "removes a leftover pod container by itself" not in result.event.remediation
    assert "Lium cannot confirm a rental of it on this node" in result.event.remediation


@pytest.mark.parametrize("owner", ["this", "none", "other"])
@pytest.mark.asyncio
async def test_the_orphan_remediation_promises_removal_only_when_the_rental_is_placed_here(context_factory, owner):
    # cleanup removes an unlabelled leftover only with this node's record; a label it may follow is not visible
    # here, so without that record the text promises neither removal nor retention
    executor_id = {"this": default_executor().uuid, "none": None, "other": "00000000-0000-4000-8000-000000000001"}[owner]
    pod_rental = PodRentalActiveResponse(
        active=False, executor_id=executor_id, rental_closed_at=datetime.now(timezone.utc) - timedelta(minutes=20)
    )
    ctx = _unrented_ctx(context_factory, pod_rental=pod_rental)

    remediation = (await GpuUsageCheck().run(ctx)).event.remediation

    assert ("removes a leftover pod container by itself" in remediation) is (owner == "this")
    assert "keeps" not in remediation
    assert "do not wait" not in remediation.lower()


@pytest.mark.parametrize(
    "pod_rental,rental_status",
    [
        (PodRentalActiveResponse(active=False), "Lium has no rental for it"),
        (None, "Lium could not confirm a rental for it this cycle"),
    ],
)
@pytest.mark.asyncio
async def test_a_container_that_was_never_rented_is_an_orphan(context_factory, pod_rental, rental_status):
    ctx = _unrented_ctx(context_factory, pod_rental=pod_rental)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.ORPHANED_CONTAINER.reason
    assert result.event.what_we_saw["rental_status"] == rental_status
    assert "within about 30 minutes" not in result.event.remediation
    assert "Lium cannot confirm a rental of it on this node" in result.event.remediation


@pytest.mark.asyncio
async def test_a_pod_name_without_a_pod_id_is_an_orphan_without_asking(context_factory):
    ctx = _unrented_ctx(
        context_factory, pod_rental=_closed(minutes_ago=1), gpu_processes=[_pod_process("pod_whatever")]
    )

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.ORPHANED_CONTAINER.reason
    assert "(pod " not in result.event.remediation
    ctx.services.backend.get_pod_rental_active.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_recent_rental_of_another_node_is_still_an_orphan(context_factory):
    ctx = _unrented_ctx(
        context_factory,
        pod_rental=PodRentalActiveResponse(
            active=False,
            executor_id="another-executor",
            rental_closed_at=datetime.now(timezone.utc) - timedelta(minutes=1),
        ),
    )

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.ORPHANED_CONTAINER.reason
    assert result.event.what_we_saw["rental_status"] == "its rental belongs to another node"


@pytest.mark.asyncio
async def test_a_recent_close_with_no_owner_is_still_an_orphan_outside_the_snapshot(context_factory):
    # The backend deletes the pod row when it closes the rental, so it sends no executor_id.
    ctx = _unrented_ctx(
        context_factory,
        pod_rental=PodRentalActiveResponse(
            active=False, rental_closed_at=datetime.now(timezone.utc) - timedelta(minutes=1)
        ),
    )

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.ORPHANED_CONTAINER.reason
    assert result.event.what_we_saw["pod_containers"][0].state is PodRentalState.ORPHAN


@pytest.mark.asyncio
async def test_a_live_rental_of_another_node_is_an_orphan_the_provider_must_not_remove(context_factory):
    ctx = _unrented_ctx(
        context_factory, pod_rental=PodRentalActiveResponse(active=True, executor_id="another-executor")
    )

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.ORPHANED_CONTAINER.reason
    assert result.event.what_we_saw["rental_status"] == "its rental is live but registered to another node"
    # the provider is told the GPU is listed twice, and which listing to remove, not sent to support first
    assert "the same physical GPU is listed as two nodes" in result.event.remediation
    assert "Remove this node's listing and keep the rented one" in result.event.remediation
    assert "Do not stop or remove the container" in result.event.remediation
    assert "docker rm" not in result.event.remediation


@pytest.mark.asyncio
async def test_an_orphan_beside_a_tearing_down_pod_is_still_an_orphan(context_factory):
    orphan_pod_id = "f7c2e6b0-9d41-4c8a-8e3f-5a6b7c8d9e0f"
    assert orphan_pod_id > TEARDOWN_POD_ID, "the orphan must not be the first container in sorted order"
    ctx = _unrented_ctx(
        context_factory,
        pod_rental=None,
        rented_data=_snapshot_with_pod(),
        gpu_processes=[_pod_process(), _pod_process(f"{POD_CONTAINER_PREFIX}{orphan_pod_id}", pid=4242)],
    )
    rentals = {TEARDOWN_POD_ID: _closed(minutes_ago=1), orphan_pod_id: PodRentalActiveResponse(active=False)}
    ctx.services.backend.get_pod_rental_active.side_effect = lambda pod_id: rentals[pod_id]

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.ORPHANED_CONTAINER.reason
    assert result.event.what_we_saw["rental_status"] == "Lium has no rental for it"
    assert result.event.what_we_saw["orphaned_container"] == f"{POD_CONTAINER_PREFIX}{orphan_pod_id}"
    assert f"(pod {orphan_pod_id})" in result.event.remediation


@pytest.mark.parametrize(
    "minutes_ago,reason,rental_status",
    [
        (14 + 50 / 60, Msg.USAGE_OK.reason, "its rental ended 15 minutes ago"),
        (15 + 10 / 60, Msg.ORPHANED_CONTAINER.reason, "its rental ended 15 minutes ago"),
        (-2, Msg.USAGE_OK.reason, "its rental ended just now"),
        (-(4 + 50 / 60), Msg.USAGE_OK.reason, "its rental ended just now"),
        (
            -(5 + 10 / 60),
            Msg.ORPHANED_CONTAINER.reason,
            "its rental's close time is 5 minutes ahead of the validator's clock",
        ),
        (-60, Msg.ORPHANED_CONTAINER.reason, "its rental's close time is 60 minutes ahead of the validator's clock"),
    ],
)
@pytest.mark.asyncio
async def test_the_grace_window_runs_from_5_minutes_before_the_close_to_15_after(
    context_factory, minutes_ago, reason, rental_status
):
    ctx = _unrented_ctx(context_factory, pod_rental=_closed(minutes_ago=minutes_ago))

    result = await GpuUsageCheck().run(ctx)

    assert result.event.reason_code == reason
    rentals = result.event.what_we_saw.get("pod_containers")
    observed_status = (
        rentals[0].provider_facing_rental_status if rentals else result.event.what_we_saw["rental_status"]
    )
    assert observed_status == rental_status


@pytest.mark.asyncio
async def test_a_rental_that_started_mid_run_is_not_an_orphan(context_factory):
    ctx = _unrented_ctx(
        context_factory, pod_rental=PodRentalActiveResponse(active=True, executor_id=default_executor().uuid)
    )

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.halt is False
    assert result.event.reason_code == Msg.USAGE_OK.reason


@pytest.mark.parametrize(
    "make_pod_rental",
    [
        lambda: _closed(minutes_ago=1),
        lambda: PodRentalActiveResponse(active=True, executor_id=default_executor().uuid),
    ],
    ids=["ending", "started-mid-run"],
)
@pytest.mark.asyncio
async def test_a_foreign_process_beside_a_renters_pod_never_gets_advice_to_stop_the_pod(
    context_factory, make_pod_rental
):
    foreign = {"pid": 4242, "container_name": "nodexo-rental-1cd1ba2b"}
    ctx = _unrented_ctx(
        context_factory,
        pod_rental=make_pod_rental(),
        rented_data=_snapshot_with_pod(),
        gpu_processes=[_pod_process(), foreign],
    )

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.halt is False
    remediation = result.event.remediation
    assert "Stop all GPU processes" not in remediation
    assert "docker" not in remediation
    assert result.event.reason_code == Msg.USAGE_HIGH.reason
    assert remediation == (
        "Stop the GPU processes outside Lium's containers and re-run your node: "
        "nodexo-rental-1cd1ba2b (pid 4242). Do not stop the pod container of the rental on this node "
        f"({TEARDOWN_POD}): Lium stops or starts it itself."
    )
    assert result.event.what_we_saw["gpu_processes"] == [foreign]
    assert result.event.what_we_saw["process_count"] == 1


@pytest.mark.parametrize(
    ("make_pod_rental", "rented_data", "state"),
    [
        (lambda: PodRentalActiveResponse(active=True, executor_id=default_executor().uuid), None, PodRentalState.LIVE),
        (lambda: _closed(minutes_ago=1), _snapshot_with_pod(), PodRentalState.ENDED_DURING_RUN),
        (lambda: _closed(minutes_ago=10), None, PodRentalState.ENDED_RECENTLY),
    ],
    ids=["live", "ended-during-run", "ended-recently"],
)
@pytest.mark.asyncio
async def test_a_leftover_process_beside_a_renters_pod_is_rebooted_only_once_no_rental_runs(
    context_factory, make_pod_rental, rented_data, state
):
    leftover = {"pid": 644002, "info": f"0::/../docker-{'e' * 64}.scope/init.scope", "container_name": None}
    ctx = _unrented_ctx(
        context_factory,
        pod_rental=make_pod_rental(),
        rented_data=rented_data,
        gpu_processes=[_pod_process(), leftover],
    )

    result = await GpuUsageCheck().run(ctx)

    assert result.event.what_we_saw["pod_containers"][0].state is state
    remediation = result.event.remediation
    assert f"container {'e' * 12}, which is no longer running (once no rental is running, reboot" in remediation
    assert "Do not stop the pod container of the rental on this node" in remediation


@pytest.mark.parametrize("container_name", [TEARDOWN_POD, f"{TEARDOWN_POD}__prev"], ids=["pod", "edit-parked"])
@pytest.mark.parametrize("gpu_details", [BUSY_GPU, IDLE_GPU_HOLDING_VRAM], ids=["busy", "idle"])
@pytest.mark.parametrize(
    "pod_rental, owned",
    [
        (PodRentalActiveResponse(active=True, executor_id=default_executor().uuid), True),
        # a renter's delete in flight: DELETING, no close time yet
        (
            PodRentalActiveResponse(active=False, status="DELETING", executor_id=default_executor().uuid),
            True,
        ),
        (_closed(minutes_ago=1), True),
        (_closed(minutes_ago=30), False),  # past the teardown grace
        (PodRentalActiveResponse(active=False), False),  # an id the backend does not know
        (PodRentalActiveResponse(active=True, executor_id="another-executor"), False),
        (
            PodRentalActiveResponse(active=False, status="DELETING", executor_id="another-executor"),
            False,
        ),
    ],
    ids=["live", "deleting", "closed-in-grace", "closed-past-grace", "unknown", "another-node", "deleting-elsewhere"],
)
@pytest.mark.asyncio
async def test_a_pod_container_on_an_unrented_node_is_judged_by_its_pod(
    context_factory, container_name, gpu_details, pod_rental, owned
):
    services = build_services(score_calculator=_Scores())
    services.backend.get_pod_rental_active.return_value = pod_rental
    # the validator recorded this name when the edit parked it
    services.redis.store[f"{EDIT_PARKED_CONTAINER_PREFIX}{default_executor().uuid}:{TEARDOWN_POD}__prev"] = "1"
    state = build_state(
        gpu_details=gpu_details,
        gpu_processes=[_pod_process(container_name)],
        rented_data=RentedExecutorsResponse(executors={}),
    )
    ctx = context_factory(services=services, config=build_context_config(), state=state, rented=False)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is owned
    services.backend.get_pod_rental_active.assert_awaited_once_with(TEARDOWN_POD_ID)


KEPT_POD = f"kept_unmounted_{TEARDOWN_POD_ID}_1731312000"


@pytest.mark.parametrize(
    "container_name",
    [f"{TEARDOWN_POD}__prev", f"{TEARDOWN_POD}__stopped", KEPT_POD],
    ids=["edit-parked", "recovery-stopped", "edit-kept"],
)
@pytest.mark.parametrize("gpu_details", [BUSY_GPU, IDLE_GPU_HOLDING_VRAM], ids=["busy", "idle"])
@pytest.mark.parametrize(
    "record, passed, backend_asked",
    [(False, False, False), (None, True, True), (True, True, True)],
    ids=["unrecorded-is-provider-load", "record-unreadable-backend-decides", "recorded-backend-decides"],
)
@pytest.mark.asyncio
async def test_a_parked_name_is_ours_only_when_this_validator_recorded_parking_it(
    context_factory, monkeypatch, container_name, gpu_details, record, passed, backend_asked
):
    services = build_services(score_calculator=_Scores())
    if container_name.endswith("__stopped"):
        # a recovery's park is recorded by the recovery, not by an edit
        monkeypatch.setattr(gpu_usage, "_recovery_parked", AsyncMock(return_value=record))
    elif record is None:
        services.redis.failing = True
    elif record:
        services.redis.store[f"{EDIT_PARKED_CONTAINER_PREFIX}{default_executor().uuid}:{container_name}"] = "1"
    services.backend.get_pod_rental_active.return_value = PodRentalActiveResponse(
        active=True, executor_id=default_executor().uuid
    )
    state = build_state(
        gpu_details=gpu_details,
        gpu_processes=[_pod_process(container_name)],
        rented_data=RentedExecutorsResponse(executors={}),
    )
    ctx = context_factory(services=services, config=build_context_config(), state=state, rented=False)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is passed
    assert services.backend.get_pod_rental_active.await_count == (1 if backend_asked else 0)
    if backend_asked:
        services.backend.get_pod_rental_active.assert_awaited_with(TEARDOWN_POD_ID)


@pytest.mark.asyncio
async def test_teardown_event_payload_serializes_to_json(context_factory):
    ctx = _unrented_ctx(context_factory, pod_rental=_closed(minutes_ago=1), rented_data=_snapshot_with_pod())

    result = await GpuUsageCheck().run(ctx)

    dumped = result.event.model_dump(mode="json")["what_we_saw"]
    assert dumped["pod_containers"][0]["state"] == "ended_during_run"
    assert dumped["pod_containers"][0]["pod_id"] == TEARDOWN_POD_ID


@pytest.mark.asyncio
async def test_the_nodes_filler_beside_a_tearing_down_pod_is_still_teardown(context_factory):
    filler_container = "filler_5703f4c9-c2f4-4fae-a652-3dee4753030a"
    ctx = _unrented_ctx(
        context_factory,
        pod_rental=_closed(minutes_ago=1),
        rented_data=RentedExecutorsResponse(
            executors={}, all_filler_containers_by_executor={default_executor().uuid: [filler_container]}
        ),
        gpu_processes=[_pod_process(), _pod_process(filler_container, pid=4242)],
    )

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.USAGE_OK.reason


@pytest.mark.asyncio
async def test_gpu_usage_allows_exact_mapped_filler_container(context_factory):
    filler_container = "filler_5703f4c9-c2f4-4fae-a652-3dee4753030a"
    state = build_state(
        gpu_details=[{"gpu_utilization": 100, "memory_utilization": 61}],
        gpu_processes=[{"pid": 3217038, "container_name": filler_container}],
        rented_data=RentedExecutorsResponse(
            executors={},
            all_filler_containers_by_executor={"executor-123": [filler_container]},
        ),
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.USAGE_OK.reason
    assert result.event.what_we_saw["filler_containers"] == [filler_container]


@pytest.mark.asyncio
async def test_gpu_usage_rejects_unmapped_filler_container(context_factory):
    state = build_state(
        gpu_details=[{"gpu_utilization": 100, "memory_utilization": 61}],
        gpu_processes=[{"pid": 3217038, "container_name": "filler_other"}],
        rented_data=RentedExecutorsResponse(
            executors={},
            all_filler_containers_by_executor={"executor-123": ["filler_active"]},
        ),
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.USAGE_HIGH.reason


# --- DAH-2427: ghost-GPU detection (util pinned, no memory, no processes) ---
# Stateless by design (review feedback): see the signature -> cure immediately (the CUDA
# context cycle is harmless) -> verdict from re-sampling the live card. Cured = node stays.

WEDGED_UUID = "GPU-bdf72357-83a7-09d3-9809-729c734aa80a"
HEALTHY_UUID = "GPU-dde887f6-488b-085f-a7b0-a71557f3e330"

GPU_QUERY_PREFIX = "nvidia-smi --query-gpu="
COMPUTE_APPS_PREFIX = "nvidia-smi --query-compute-apps="
CURE_PREFIX = "CUDA_VISIBLE_DEVICES="


def _wedged_detail(uuid: str = WEDGED_UUID) -> dict:
    return {"uuid": uuid, "gpu_utilization": 100, "memory_utilization": 0}


def _ssh_result(exit_code: int = 0, stdout: str = "", stderr: str = "") -> MagicMock:
    return MagicMock(
        exit_code=exit_code, stdout=stdout, stderr=stderr, error_message=None, success=exit_code == 0
    )


def _mock_runner(
    requery_gpu_csv: str = "", cure_exit_code: int = 0, compute_apps_csv: str = ""
) -> MagicMock:
    """Route the three commands the ghost path can issue: cure, GPU re-query, compute apps."""

    async def route(command: str, **_kwargs) -> MagicMock:
        if command.startswith(CURE_PREFIX):
            return _ssh_result(exit_code=cure_exit_code, stdout="ctx open/close OK" if cure_exit_code == 0 else "AssertionError")
        if command.startswith(GPU_QUERY_PREFIX):
            return _ssh_result(stdout=requery_gpu_csv)
        if command.startswith(COMPUTE_APPS_PREFIX):
            return _ssh_result(stdout=compute_apps_csv)
        raise AssertionError(f"unexpected command: {command}")

    runner = MagicMock()
    runner.run = AsyncMock(side_effect=route)
    return runner


def _commands(runner: MagicMock) -> list[str]:
    return [call.args[0] for call in runner.run.await_args_list]


@pytest.mark.asyncio
async def test_ghost_cured_in_place_passes(context_factory):
    runner = _mock_runner(requery_gpu_csv=f"{WEDGED_UUID}, 0, 0\n")
    state = build_state(gpu_details=[_wedged_detail()], gpu_processes=[])
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state, runner=runner)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.GPU_WEDGE_CURED.reason
    assert any(cmd.startswith(CURE_PREFIX) and WEDGED_UUID in cmd for cmd in _commands(runner))


@pytest.mark.asyncio
async def test_ghost_still_latched_after_cure_fails_the_check(context_factory):
    runner = _mock_runner(requery_gpu_csv=f"{WEDGED_UUID}, 100, 0\n")
    state = build_state(gpu_details=[_wedged_detail()], gpu_processes=[])
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state, runner=runner)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.GPU_WEDGED.reason
    assert result.event.what_we_saw["still_wedged"] == [WEDGED_UUID]


async def _after_the_cleanup_removed(ctx, removed: list[str], confirmed: bool = True):
    """Run the stale cleanup check, its service reporting `removed`, and apply its state update.

    `confirmed`: the backend's record shows each removed workload ended on this node."""
    from neurons.validators.src.services.task.checks.stale_container_cleanup import (
        StaleContainerCleanupCheck,
    )

    cleanup = AsyncMock()

    async def remove(**kwargs):  # as the real cleanup: a labelled removal asks for its lookup slot first
        gone = [name for name in removed if kwargs["reserve_removal"](name)]
        return len(gone), gone, []

    cleanup.cleanup.side_effect = remove
    cleanup.sweep_abandoned_download_temporaries.return_value = 0
    cleanup.reclaim_dphn_cache_when_disk_is_tight.return_value = 0
    redis = AsyncMock()
    redis.sadd.return_value = 0
    redis.hgetall.return_value = {}
    cleanup_services = build_services(container_cleanup=cleanup, redis=redis)
    if confirmed:
        owner = str(ctx.executor.uuid)
        cleanup_services.backend.get_filler_run_active.return_value = FillerRunActiveResponse(
            active=False, status="STOPPED", executor_id=owner
        )
        cleanup_services.backend.get_pod_rental_active.return_value = PodRentalActiveResponse(
            active=False, rental_closed_at=datetime.now(timezone.utc), executor_id=owner
        )
    services, ssh = ctx.services, ctx.ssh
    reachable = AsyncMock(run=AsyncMock(return_value=MagicMock(exit_status=0, stdout="")))
    ctx = ctx.model_copy(update={"services": cleanup_services, "ssh": reachable})
    result = await StaleContainerCleanupCheck().run(ctx)
    return ctx.model_copy(update={**result.updates, "services": services, "ssh": ssh})


@pytest.mark.asyncio
async def test_a_wedged_gpu_still_fails_after_the_cleanup_removed_an_unrelated_container(
    context_factory,
):
    """Review 4371171963: a removal this cycle must not skip the wedge cure."""
    runner = _mock_runner(requery_gpu_csv=f"{WEDGED_UUID}, 100, 0\n")
    state = build_state(gpu_details=[_wedged_detail()], gpu_processes=[])
    ctx = context_factory(
        services=build_services(), config=build_context_config(), state=state, runner=runner
    )
    ctx = await _after_the_cleanup_removed(ctx, ["health_check_1777040800"])

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.GPU_WEDGED.reason
    assert any(cmd.startswith(CURE_PREFIX) for cmd in _commands(runner))


@pytest.mark.asyncio
async def test_a_reaped_containers_process_no_longer_counts_but_a_surviving_one_does(
    context_factory,
):
    reaped = f"{FILLER_CONTAINER_PREFIX}5703f4c9-c2f4-4fae-a652-3dee4753030a"
    survivor = f"{POD_CONTAINER_PREFIX}mine"
    state = build_state(
        gpu_details=[{"gpu_utilization": 100, "memory_utilization": 61}],
        gpu_processes=[
            {"pid": 1, "info": "0::/x/init.scope", "container_name": reaped},
            {"pid": 2, "info": "0::/x/init.scope", "container_name": survivor},
        ],
    )
    ctx = context_factory(
        services=build_services(), config=build_context_config(), state=state, rented=False
    )
    ctx = await _after_the_cleanup_removed(ctx, [reaped])

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.what_we_saw.get("orphaned_container") == survivor


@pytest.mark.asyncio
async def test_a_node_whose_only_gpu_load_was_a_reaped_container_passes(context_factory):
    reaped = f"{POD_CONTAINER_PREFIX}5703f4c9-c2f4-4fae-a652-3dee4753030a"
    state = build_state(
        gpu_details=[{"gpu_utilization": 10, "memory_utilization": 10}],
        gpu_processes=[{"pid": 1, "info": "0::/x/init.scope", "container_name": reaped}],
    )
    ctx = context_factory(
        services=build_services(), config=build_context_config(), state=state, rented=False
    )
    ctx = await _after_the_cleanup_removed(ctx, [reaped])

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.USAGE_OK.reason


@pytest.mark.asyncio
async def test_a_removal_the_backend_does_not_confirm_still_counts_its_gpu_load(context_factory):
    """Review 5644590326: a container removed by its label alone does not exempt its GPU load."""
    reaped = f"{POD_CONTAINER_PREFIX}5703f4c9-c2f4-4fae-a652-3dee4753030a"
    state = build_state(
        gpu_details=[{"gpu_utilization": 100, "memory_utilization": 61}],
        gpu_processes=[{"pid": 1, "info": "0::/x/init.scope", "container_name": reaped}],
    )
    ctx = context_factory(
        services=build_services(), config=build_context_config(), state=state, rented=False
    )
    ctx = await _after_the_cleanup_removed(ctx, [reaped], confirmed=False)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False


@pytest.mark.asyncio
async def test_verdict_comes_from_the_card_not_the_cure_exit_code(context_factory):
    """A failed cure command with a clean re-query still passes — the card is the truth."""
    runner = _mock_runner(requery_gpu_csv=f"{WEDGED_UUID}, 0, 0\n", cure_exit_code=1)
    state = build_state(gpu_details=[_wedged_detail()], gpu_processes=[])
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state, runner=runner)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.GPU_WEDGE_CURED.reason
    assert result.event.what_we_saw["cure_results"][0].exit_code == 1


@pytest.mark.asyncio
async def test_no_commands_when_no_ghost_signature(context_factory):
    runner = _mock_runner()
    state = build_state(
        gpu_details=[{"uuid": HEALTHY_UUID, "gpu_utilization": 0, "memory_utilization": 0}],
        gpu_processes=[],
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state, runner=runner)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.USAGE_OK.reason
    runner.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_wedge_signature_with_processes_keeps_legacy_path(context_factory):
    runner = _mock_runner()
    state = build_state(gpu_details=[_wedged_detail()], gpu_processes=[{"pid": 1234, "name": "python"}])
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state, runner=runner)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.USAGE_HIGH.reason
    runner.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_only_the_ghost_uuid_is_cured_on_a_mixed_host(context_factory):
    runner = _mock_runner(requery_gpu_csv=f"{WEDGED_UUID}, 0, 0\n{HEALTHY_UUID}, 0, 0\n")
    state = build_state(
        gpu_details=[
            _wedged_detail(),
            {"uuid": HEALTHY_UUID, "gpu_utilization": 0, "memory_utilization": 0},
        ],
        gpu_processes=[],
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state, runner=runner)

    await GpuUsageCheck().run(ctx)

    cure_commands = [cmd for cmd in _commands(runner) if cmd.startswith(CURE_PREFIX)]
    assert len(cure_commands) == 1
    assert WEDGED_UUID in cure_commands[0]
    assert not any(HEALTHY_UUID in cmd for cmd in cure_commands)


@pytest.mark.asyncio
async def test_dry_run_detects_ghost_without_curing(context_factory):
    runner = _mock_runner()
    state = build_state(gpu_details=[_wedged_detail()], gpu_processes=[])
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state, runner=runner)

    result = await GpuUsageCheck(dry_run=True).run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.GPU_WEDGED.reason
    assert result.event.what_we_saw["cure_attempted"] is False
    runner.run.assert_not_awaited()


@pytest.mark.asyncio
async def test_unexpected_error_falls_back_to_the_usage_guard(context_factory):
    runner = MagicMock()
    runner.run = AsyncMock(side_effect=RuntimeError("ssh exploded"))
    state = build_state(gpu_details=[_wedged_detail()], gpu_processes=[])
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state, runner=runner)

    result = await GpuUsageCheck().run(ctx)

    # Detection is an addition to the process guard — its failure must not break validation.
    assert result.passed is True
    assert result.event.reason_code == Msg.USAGE_OK.reason


@pytest.mark.asyncio
async def test_ghost_event_payload_serializes_to_json(context_factory):
    runner = _mock_runner(requery_gpu_csv=f"{WEDGED_UUID}, 0, 0\n")
    state = build_state(gpu_details=[_wedged_detail()], gpu_processes=[])
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state, runner=runner)

    result = await GpuUsageCheck().run(ctx)

    dumped = result.event.model_dump(mode="json")["what_we_saw"]
    assert dumped["wedged_gpus"][0]["gpu_uuid"] == WEDGED_UUID
    assert dumped["cure_results"][0]["gpu_uuid"] == WEDGED_UUID
    assert dumped["still_wedged"] == []


@pytest.mark.asyncio
async def test_gpu_usage_allows_multiple_filler_bundles_on_split_node(context_factory):
    # DAH-2465: a GPU-split node runs one filler per VRAM bundle; processes from ANY of the node's
    # fillers must read as clean, not "GPU busy outside validator" (which zeroed the score).
    bundle_a = "filler_5703f4c9-c2f4-4fae-a652-3dee4753030a"
    bundle_b = "filler_9622d623-dcb3-27dc-52c6-ef6c937df3ae"
    state = build_state(
        gpu_details=[{"gpu_utilization": 98, "memory_utilization": 61}],
        gpu_processes=[
            {"pid": 3217038, "container_name": bundle_a},
            {"pid": 3217099, "container_name": bundle_b},
        ],
        rented_data=RentedExecutorsResponse(
            executors={},
            all_filler_containers_by_executor={"executor-123": [bundle_a, bundle_b]},
        ),
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.USAGE_OK.reason
    assert result.event.what_we_saw["filler_containers"] == sorted([bundle_a, bundle_b])


# --- DAH-2735: foreign GPU workloads (Nodexo/SN106) that idle below the percentage gates ---
# A competitor's rental holds 22.4 GB of VRAM at 0% reported load; its GPU workers run as bare
# host processes outside any container. Ownership decides, and the expected owners come from
# the backend, so `docker rename` buys nothing.

EXECUTOR_CONTAINER_ID = "58b5771305ac0f2d1a1f0c8f7c2b9d2e"
FILLER = "filler_5703f4c9-c2f4-4fae-a652-3dee4753030a"


def _specs(*extra_containers: str) -> dict[str, object]:
    containers = [{"container_id": EXECUTOR_CONTAINER_ID, "name": "executor-executor-1"}]
    containers += [{"container_id": f"id-{name}", "name": name} for name in extra_containers]
    return {"docker": {"container_id": EXECUTOR_CONTAINER_ID, "containers": containers}}


def _idle_state(gpu_details, gpu_processes, *, fillers: list[str] | None = None) -> object:
    return build_state(
        gpu_details=gpu_details,
        gpu_processes=gpu_processes,
        specs=_specs(*(fillers or [])),
        rented_data=RentedExecutorsResponse(
            executors={},
            all_filler_containers_by_executor={"executor-123": fillers} if fillers else {},
        ),
    )


@pytest.mark.asyncio
async def test_foreign_container_at_idle_utilization_fails(context_factory):
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 22400}],
        [{"pid": 4242, "container_name": "nodexo-rental-1cd1ba2b"}],
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FOREIGN_PROCESS.reason
    assert result.event.what_we_saw["foreign_processes"][0].container_name == "nodexo-rental-1cd1ba2b"


@pytest.mark.asyncio
async def test_container_renamed_to_look_like_a_filler_still_fails(context_factory):
    # The ticket's core requirement: a verdict `docker rename` cannot defeat. The node's real
    # filler set comes from the backend, so an unknown `filler_*` name is still foreign.
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 22400}],
        [{"pid": 4242, "container_name": "filler_not-ours"}],
        fillers=[FILLER],
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FOREIGN_PROCESS.reason


@pytest.mark.asyncio
async def test_bare_host_gpu_process_fails(context_factory):
    # PM2-supervised gpu_worker.py from a plain user session: no container at all.
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 686}],
        [{"pid": 2844137, "info": "0::/../../user.slice/user-1000.slice/session-1.scope", "container_name": None}],
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FOREIGN_PROCESS.reason


HELD_UUID = "GPU-6ffd30d2-26cb-22b7-bdc5-1b6c8e994339"


@pytest.mark.asyncio
async def test_held_vram_with_no_visible_processes_fails(context_factory):
    state = _idle_state(
        [{"uuid": HELD_UUID, "gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 22400}],
        [],
    )
    # The live card confirms the memory is still held and still has no compute app.
    runner = _mock_runner(requery_gpu_csv=f"{HELD_UUID}, 0, 22400\n")
    ctx = context_factory(
        services=build_services(), config=build_context_config(), state=state, runner=runner
    )

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.VRAM_HELD.reason
    assert result.event.what_we_saw["held_vram"][0].memory_used_mb == 22400


@pytest.mark.asyncio
async def test_graphics_only_vram_is_never_credited(context_factory):
    # A compute shader can run in a graphics context, which NVML lists only as graphics: VRAM held
    # there has no owner we can verify, so it is judged like any other ownerless VRAM.
    state = _idle_state(
        [
            {
                "uuid": HELD_UUID,
                "gpu_utilization": 0,
                "memory_utilization": 0,
                "memory_used_mb": 2529,
                "graphics_only_memory_mb": 600,
            }
        ],
        [],
    )
    runner = _mock_runner(requery_gpu_csv=f"{HELD_UUID}, 0, 2529\n")
    ctx = context_factory(
        services=build_services(), config=build_context_config(), state=state, runner=runner
    )

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.VRAM_HELD.reason


@pytest.mark.asyncio
async def test_a_compute_process_named_like_a_desktop_still_flags(context_factory):
    # No name buys an exclusion: a compute process running as Xorg under the display manager is
    # still listed, and still foreign.
    state = _idle_state(
        [
            {
                "uuid": HELD_UUID,
                "gpu_utilization": 0,
                "memory_utilization": 0,
                "memory_used_mb": 22400,
            }
        ],
        [{"pid": 1717, "info": "0::/../../system.slice/display-manager.service", "container_name": None, "name": "Xorg"}],
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FOREIGN_PROCESS.reason


@pytest.mark.asyncio
async def test_stale_vram_snapshot_is_not_judged(context_factory):
    # The scrape reads NVML memory before it walks /proc: a process that exits in between
    # leaves its memory behind with no owner. The live card is the authority, not the snapshot.
    state = _idle_state(
        [{"uuid": HELD_UUID, "gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 22400}],
        [],
    )
    runner = _mock_runner(requery_gpu_csv=f"{HELD_UUID}, 0, 120\n")
    ctx = context_factory(
        services=build_services(), config=build_context_config(), state=state, runner=runner
    )

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.USAGE_OK.reason


@pytest.mark.asyncio
async def test_vram_with_a_live_compute_app_is_not_judged(context_factory):
    # An owner is visible on the card right now, so the empty process list was the stale half.
    state = _idle_state(
        [{"uuid": HELD_UUID, "gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 22400}],
        [],
    )
    runner = _mock_runner(requery_gpu_csv=f"{HELD_UUID}, 0, 22400\n", compute_apps_csv="12345\n")
    ctx = context_factory(
        services=build_services(), config=build_context_config(), state=state, runner=runner
    )

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.USAGE_OK.reason


@pytest.mark.asyncio
async def test_driver_reserve_vram_with_no_processes_passes(context_factory):
    # NVML counts the driver-reserved block (up to ~728 MB measured on B200) — not a workload.
    state = _idle_state([{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 728}], [])
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.USAGE_OK.reason


@pytest.mark.asyncio
async def test_the_nodes_own_filler_holding_vram_passes(context_factory):
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 69000}],
        [{"pid": 3217038, "container_name": FILLER}],
        fillers=[FILLER],
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.USAGE_OK.reason


@pytest.mark.asyncio
async def test_a_container_running_the_executor_image_is_still_foreign(context_factory):
    # The scrape marks the executor container by image digest and the monitor shares that image,
    # so a provider container built from it must not inherit a pass — only the cgroup rule may.
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 3000}],
        [{"pid": 91011, "info": "0::/../docker-abc.scope", "container_name": "executor-executor-1"}],
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FOREIGN_PROCESS.reason


@pytest.mark.asyncio
async def test_held_vram_passes_when_the_node_runs_a_filler(context_factory):
    # Seen in prod: NVML returned no processes on a node whose filler was working at 34%.
    state = _idle_state(
        [{"gpu_utilization": 34, "memory_utilization": 2, "memory_used_mb": 2371}],
        [],
        fillers=[FILLER],
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.USAGE_OK.reason


@pytest.mark.asyncio
async def test_missing_backend_truth_never_judges(context_factory):
    # No rented_data means no allowlist — an inability to measure, not a violation.
    state = build_state(
        gpu_details=[{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 22400}],
        gpu_processes=[{"pid": 4242, "container_name": "nodexo-rental-1cd1ba2b"}],
        specs=_specs(),
        rented_data=None,
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.USAGE_OK.reason


@pytest.mark.asyncio
async def test_foreign_event_payload_serializes_to_json(context_factory):
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 22400}],
        [{"pid": 4242, "info": "0::/../pm2-lichsl.service", "container_name": None}],
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    dumped = result.event.model_dump(mode="json")["what_we_saw"]
    assert dumped["foreign_processes"][0]["cgroup"] == "0::/../pm2-lichsl.service"
    assert dumped["foreign_processes"][0]["pid"] == 4242


def _run_dir_runner(stdout: str = "", success: bool = True) -> MagicMock:
    runner = MagicMock()
    runner.run = AsyncMock(return_value=MagicMock(exit_code=0 if success else 1, stdout=stdout, success=success))
    return runner


RECORDED_RUN = ".verifyx-retry-0123456789abcdef"


async def _executor_cgroup_ctx(context_factory, runner, recorded: bool = True, record_unreadable: bool = False):
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 3000}],
        [{"pid": 91011, "info": "0::/init.scope", "container_name": None}],
    )
    redis = FakeRedis()
    if record_unreadable:
        redis.hgetall = AsyncMock(side_effect=ConnectionError("redis down"))
    ctx = context_factory(
        services=build_services(redis=redis), config=build_context_config(), state=state, runner=runner
    )
    if recorded:
        redis.hashes[verifyx_stale_runs_key(ctx.miner_hotkey, ctx.executor.uuid)] = {RECORDED_RUN: "1"}
    return ctx


@pytest.mark.asyncio
async def test_validator_own_gpu_work_bound_to_a_run_it_recorded_passes(context_factory):
    # A VerifyX run shares the scrape's cgroup namespace, so it carries no container id and no
    # name; bound to a run this validator launched and recorded, it must not read as a competitor's workload.
    runner = _run_dir_runner("ours 91011\n")
    ctx = await _executor_cgroup_ctx(context_factory, runner)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.USAGE_OK.reason
    command = runner.run.await_args.args[0]
    assert "91011" in command and RECORDED_RUN in command
    assert ".verifyx-*" not in command  # never a run dir found on the executor


@pytest.mark.parametrize(
    "runner, recorded, record_unreadable",
    [
        (_run_dir_runner(""), True, False),  # a workload started with `docker exec` into the executor
        (_run_dir_runner("ours 4242\n"), True, False),  # another pid's binding never covers this one
        (_run_dir_runner("ours 91011\n", success=False), True, False),  # an unreadable binding binds nothing
        (_run_dir_runner("ours 91011\n"), False, False),  # no launch on this validator's record: nothing binds
        (_run_dir_runner("ours 91011\n"), True, True),  # an unreadable record binds nothing
    ],
    ids=["unbound", "other-pid", "read-failed", "no-recorded-launch", "record-unreadable"],
)
@pytest.mark.asyncio
async def test_an_executor_cgroup_process_without_a_recorded_validator_run_is_foreign(
    context_factory, runner, recorded, record_unreadable
):
    ctx = await _executor_cgroup_ctx(context_factory, runner, recorded=recorded, record_unreadable=record_unreadable)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FOREIGN_PROCESS.reason
    assert [p.pid for p in result.event.what_we_saw["foreign_processes"]] == [91011]


@pytest.mark.parametrize("recorded", [True, False])
@pytest.mark.asyncio
async def test_an_executor_cgroup_process_gone_before_the_judgment_is_not_judged(context_factory, recorded):
    # a cut-off run that outlived its cleanup and exited between the scrape and this read holds no card
    ctx = await _executor_cgroup_ctx(context_factory, _run_dir_runner("gone 91011\n"), recorded=recorded)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True


class _ShellRunner:
    """Runs the command under the local sh, as the executor would."""

    async def run(self, command, **_):
        import asyncio

        proc = await asyncio.create_subprocess_shell(command, stdout=asyncio.subprocess.PIPE)
        out, _ = await proc.communicate()
        return MagicMock(success=proc.returncode == 0, stdout=out.decode(), exit_code=proc.returncode)


@pytest.mark.skipif(not __import__("os").path.isdir("/proc/self"), reason="needs /proc")
@pytest.mark.parametrize("bound_first", [True, False])
@pytest.mark.parametrize("departed_first", [True, False])
@pytest.mark.asyncio
async def test_each_pid_is_read_on_its_own_whatever_the_order(context_factory, tmp_path, departed_first, bound_first):
    import os
    import subprocess

    run_dir = tmp_path / RECORDED_RUN
    run_dir.mkdir()
    worker = subprocess.Popen(["sleep", "30"], cwd=run_dir, start_new_session=True)
    try:
        (run_dir / "pid").write_text(str(worker.pid))
        departed, unbound = 2000000000, os.getpid()
        pids = [departed, unbound] if departed_first else [unbound, departed]
        pids = [worker.pid, *pids] if bound_first else [*pids, worker.pid]
        ctx = await _executor_cgroup_ctx(context_factory, _ShellRunner())
        ctx.services.redis.hashes[verifyx_stale_runs_key(ctx.miner_hotkey, ctx.executor.uuid)] = {str(run_dir): "1"}

        spared = await gpu_usage._executor_pids_not_judged(ctx, [{"pid": pid} for pid in pids])
    finally:
        worker.kill()
        worker.wait()

    assert spared == {departed, worker.pid}


@pytest.mark.asyncio
async def test_host_process_escaping_the_cgroup_namespace_still_fails(context_factory):
    # Every real GPU process on the prod fleet escapes the scrape's namespace (`0::/../…`);
    # Nodexo's bare host workers are exactly that shape.
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 686}],
        [{"pid": 2844137, "info": "0::/../../user.slice/user-1000.slice/session-1.scope", "container_name": None}],
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FOREIGN_PROCESS.reason


@pytest.mark.asyncio
async def test_failed_live_query_never_withholds(context_factory):
    # A failed nvidia-smi returns empty stdout, which must not read as "no owner on the card".
    state = _idle_state(
        [{"uuid": HELD_UUID, "gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 22400}],
        [],
    )
    runner = MagicMock()
    runner.run = AsyncMock(
        return_value=MagicMock(exit_code=9, stdout="", stderr="Unable to determine the device handle", success=False)
    )
    ctx = context_factory(
        services=build_services(), config=build_context_config(), state=state, runner=runner
    )

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.USAGE_OK.reason


LATE_FILLER = "filler_9622d623-dcb3-4a7c-92c6-ef6c937df3ae"
LATE_POD = f"{POD_CONTAINER_PREFIX}bfc8838d-7967-43b0-90b9-2917ffbffe5a"


@pytest.mark.parametrize(
    "container_name,filler_run,pod_rental,expected_pass",
    [
        # DAH-2757: the backend starts a filler or pod AFTER this cycle's rented_data snapshot, so
        # its container is ours but absent from the allowlist. STARTING is the state the race
        # usually produces; the backend reports active only for RUNNING.
        (LATE_FILLER, FillerRunActiveResponse(active=True, status="RUNNING"), None, True),
        (LATE_FILLER, FillerRunActiveResponse(active=False, status="STARTING"), None, True),
        (LATE_POD, None, PodRentalActiveResponse(active=True), True),
        # A container that outlives its run is an orphan. Terminal states buy no pass, or an old
        # run id of the provider's own node would launder any workload they like.
        (LATE_FILLER, FillerRunActiveResponse(active=False, status="STOPPED"), None, False),
        # An id the backend never issued: `docker rename` still buys nothing.
        (LATE_FILLER, FillerRunActiveResponse(active=False), None, False),
        (LATE_POD, None, PodRentalActiveResponse(active=False), False),
        # An unreachable backend is an inability to measure, which never withholds money.
        (LATE_FILLER, None, None, True),
    ],
)
@pytest.mark.asyncio
async def test_a_lium_named_container_is_judged_by_the_backend(
    context_factory, container_name, filler_run, pod_rental, expected_pass
):
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 9000}],
        [{"pid": 111, "info": "0::/../docker-a.scope", "container_name": container_name}],
        fillers=[FILLER],
    )
    services = build_services()
    services.backend.get_filler_run_active.return_value = filler_run
    services.backend.get_pod_rental_active.return_value = pod_rental
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is expected_pass


@pytest.mark.parametrize(
    "filler_run,expected_pass",
    [
        (FillerRunActiveResponse(active=True, status="RUNNING"), True),
        (FillerRunActiveResponse(active=False, status="STARTING"), True),
        (FillerRunActiveResponse(active=False, status="STOPPED"), False),
        (FillerRunActiveResponse(active=False), False),
        (None, False),  # no answer: the load is judged as it was before the question
    ],
)
@pytest.mark.asyncio
async def test_a_late_filler_at_full_load_is_judged_by_the_backend_once(context_factory, filler_run, expected_pass):
    # DAH-7071: a live filler started after the snapshot is settled by the backend on every path,
    # with one question per container.
    state = _idle_state(
        [{"gpu_utilization": 100, "memory_utilization": 95, "memory_used_mb": 70000}],
        [{"pid": 111, "info": "0::/../docker-a.scope", "container_name": LATE_FILLER}],
    )
    services = build_services()
    services.backend.get_filler_run_active.return_value = filler_run
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is expected_pass
    services.backend.get_filler_run_active.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_late_filler_the_backend_disowned_is_not_asked_about_again(context_factory):
    # DAH-7071: the idle path reuses the answer the load path already got.
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 20000}],
        [{"pid": 111, "info": "0::/../docker-a.scope", "container_name": LATE_FILLER}],
    )
    services = build_services()
    services.backend.get_filler_run_active.return_value = FillerRunActiveResponse(active=False, status="STOPPED")
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    services.backend.get_filler_run_active.assert_awaited_once()


@pytest.mark.parametrize("gpu_utilization", [0, 5])
@pytest.mark.parametrize("closed_minutes,expected_pass", [(5, True), (30, False)])
@pytest.mark.asyncio
async def test_a_pod_in_its_teardown_grace_gets_one_verdict_at_any_load(
    context_factory, gpu_utilization, closed_minutes, expected_pass
):
    # The renter ended a pod the cycle snapshot never saw, between the scrape and this check: within
    # the teardown grace it passes whether its last reading sat above or below the utilization limit.
    state = _idle_state(
        [{"gpu_utilization": gpu_utilization, "memory_utilization": 0, "memory_used_mb": 9000}],
        [{"pid": 111, "info": "0::/../docker-a.scope", "container_name": LATE_POD}],
        fillers=[FILLER],
    )
    services = build_services()
    services.backend.get_pod_rental_active.return_value = _closed(closed_minutes)
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is expected_pass


@pytest.mark.asyncio
async def test_only_the_squatter_survives_the_backend_re_check(context_factory):
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 9000}],
        [
            {"pid": 111, "info": "0::/../docker-a.scope", "container_name": LATE_FILLER},
            {"pid": 222, "info": "0::/../docker-b.scope", "container_name": "nodexo-rental-1cd1ba2b"},
        ],
        fillers=[FILLER],
    )
    services = build_services()
    services.backend.get_filler_run_active.return_value = FillerRunActiveResponse(
        active=True, status="RUNNING"
    )
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    seen = result.event.what_we_saw
    assert [p.container_name for p in seen["foreign_processes"]] == ["nodexo-rental-1cd1ba2b"]
    assert seen["lium_named_outside_snapshot"] == []


@pytest.mark.asyncio
async def test_one_question_per_container_not_per_process(context_factory):
    # One container holds as many GPU processes as it has workers (8 in one prod pod), and this
    # check runs on the healthy path of every executor in every cycle.
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 9000}],
        [
            {"pid": pid, "info": "0::/../docker-a.scope", "container_name": LATE_POD}
            for pid in range(1, 9)
        ],
    )
    services = build_services()
    services.backend.get_pod_rental_active.return_value = PodRentalActiveResponse(active=True)
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert services.backend.get_pod_rental_active.await_count == 1


@pytest.mark.asyncio
async def test_a_lium_name_without_a_uuid_is_never_asked_about(context_factory):
    # `filler_whatever` cannot be a run the backend issued, and asking would only earn a 422 —
    # which the client reports as "unreachable" and the gate reads as a pass.
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 22400}],
        [{"pid": 4242, "info": "0::/../docker-a.scope", "container_name": "filler_not-a-uuid"}],
    )
    services = build_services()
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert [p.container_name for p in result.event.what_we_saw["lium_named_outside_snapshot"]] == [
        "filler_not-a-uuid"
    ]
    services.backend.get_filler_run_active.assert_not_awaited()


@pytest.mark.parametrize(
    "container_name",
    [
        f"{FILLER_CONTAINER_PREFIX}9622D623-DCB3-4A7C-92C6-EF6C937DF3AE",
        f"{FILLER_CONTAINER_PREFIX}9622d623dcb34a7c92c6ef6c937df3ae",
    ],
)
@pytest.mark.asyncio
async def test_a_non_canonical_spelling_of_a_live_run_id_is_still_foreign(
    context_factory, container_name
):
    # Both spellings are legal docker names and both parse to the id of a live run, so without a
    # canonical test a provider could point a second container at their own filler.
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 9000}],
        [{"pid": 111, "info": "0::/../docker-a.scope", "container_name": container_name}],
    )
    services = build_services()
    services.backend.get_filler_run_active.return_value = FillerRunActiveResponse(
        active=True, status="RUNNING"
    )
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    services.backend.get_filler_run_active.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_live_run_of_another_executor_is_still_foreign(context_factory):
    # The backend answers about the run, not about where it runs. A provider with two nodes can
    # read a live filler id off the honest one and name a foreign container after it.
    neighbours_filler = "filler_9622d623-dcb3-4a7c-92c6-ef6c937df3ae"
    state = build_state(
        gpu_details=[{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 9000}],
        gpu_processes=[
            {"pid": 111, "info": "0::/../docker-a.scope", "container_name": neighbours_filler}
        ],
        specs=_specs(),
        rented_data=RentedExecutorsResponse(
            executors={},
            all_filler_containers_by_executor={"another-executor": [neighbours_filler]},
        ),
    )
    services = build_services()
    services.backend.get_filler_run_active.return_value = FillerRunActiveResponse(
        active=True, status="RUNNING"
    )
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FOREIGN_PROCESS.reason
    services.backend.get_filler_run_active.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_filler_the_backend_calls_active_without_a_status_is_ours(context_factory):
    # The schema permits a status-free response. A backend that sends one must not have its own
    # live filler turned into a foreign workload.
    late_filler = "filler_9622d623-dcb3-4a7c-92c6-ef6c937df3ae"
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 9000}],
        [{"pid": 111, "info": "0::/../docker-a.scope", "container_name": late_filler}],
    )
    services = build_services()
    services.backend.get_filler_run_active.return_value = FillerRunActiveResponse(active=True)
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.USAGE_OK.reason


@pytest.mark.asyncio
async def test_a_run_the_backend_places_on_another_node_is_foreign(context_factory):
    # DAH-2757 follow-up: a run wedged in STARTING leaves the fleet snapshot after 15 minutes, so
    # the snapshot check cannot see who owns it. The backend now names the owner itself.
    neighbours_filler = "filler_9622d623-dcb3-4a7c-92c6-ef6c937df3ae"
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 9000}],
        [{"pid": 111, "info": "0::/../docker-a.scope", "container_name": neighbours_filler}],
    )
    services = build_services()
    services.backend.get_filler_run_active.return_value = FillerRunActiveResponse(
        active=True, status="RUNNING", executor_id="another-executor"
    )
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FOREIGN_PROCESS.reason


@pytest.mark.asyncio
async def test_a_run_the_backend_places_on_this_node_is_ours(context_factory):
    late_filler = "filler_9622d623-dcb3-4a7c-92c6-ef6c937df3ae"
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 9000}],
        [{"pid": 111, "info": "0::/../docker-a.scope", "container_name": late_filler}],
    )
    services = build_services()
    services.backend.get_filler_run_active.return_value = FillerRunActiveResponse(
        active=False, status="STARTING", executor_id=default_executor().uuid
    )
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.USAGE_OK.reason


@pytest.mark.asyncio
async def test_a_pod_the_backend_places_on_another_node_is_foreign(context_factory):
    neighbours_pod = f"{POD_CONTAINER_PREFIX}bfc8838d-7967-43b0-90b9-2917ffbffe5a"
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 9000}],
        [{"pid": 111, "info": "0::/../docker-a.scope", "container_name": neighbours_pod}],
    )
    services = build_services()
    services.backend.get_pod_rental_active.return_value = PodRentalActiveResponse(
        active=True, executor_id="another-executor"
    )
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FOREIGN_PROCESS.reason


@pytest.mark.asyncio
async def test_a_broken_pods_container_is_still_ours(context_factory):
    # DAH-2757: the rental of a BROKEN pod is closed, so the backend reports active=False, but its
    # container stays on the host until the stale-container reaper collects it. Scoring the provider
    # for a container our own platform left behind is the thing this whole ticket removes.
    broken_pod = f"{POD_CONTAINER_PREFIX}bfc8838d-7967-43b0-90b9-2917ffbffe5a"
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 9000}],
        [{"pid": 111, "info": "0::/../docker-a.scope", "container_name": broken_pod}],
    )
    services = build_services()
    services.backend.get_pod_rental_active.return_value = PodRentalActiveResponse(
        active=False,
        status="BROKEN",
        executor_id=default_executor().uuid,
        rental_closed_at=datetime.utcnow() - timedelta(minutes=5),
    )
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.USAGE_OK.reason


@pytest.mark.asyncio
async def test_a_broken_pod_of_another_node_is_still_foreign(context_factory):
    broken_pod = f"{POD_CONTAINER_PREFIX}bfc8838d-7967-43b0-90b9-2917ffbffe5a"
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 9000}],
        [{"pid": 111, "info": "0::/../docker-a.scope", "container_name": broken_pod}],
    )
    services = build_services()
    services.backend.get_pod_rental_active.return_value = PodRentalActiveResponse(
        active=False,
        status="BROKEN",
        executor_id="another-executor",
        rental_closed_at=datetime.utcnow() - timedelta(minutes=5),
    )
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FOREIGN_PROCESS.reason


@pytest.mark.asyncio
async def test_a_deleted_pods_container_is_foreign(context_factory):
    # No status at all: the backend never issued this id, so nothing shields the container.
    unknown_pod = f"{POD_CONTAINER_PREFIX}bfc8838d-7967-43b0-90b9-2917ffbffe5a"
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 9000}],
        [{"pid": 111, "info": "0::/../docker-a.scope", "container_name": unknown_pod}],
    )
    services = build_services()
    services.backend.get_pod_rental_active.return_value = PodRentalActiveResponse(active=False)
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FOREIGN_PROCESS.reason


@pytest.mark.asyncio
async def test_a_long_broken_pod_no_longer_shields_its_name(context_factory):
    # The pod row survives 24 h, the container it left behind does not. Without the time box the
    # provider could run a foreign workload under the name of their own broken pod all day.
    stale_broken_pod = f"{POD_CONTAINER_PREFIX}bfc8838d-7967-43b0-90b9-2917ffbffe5a"
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 9000}],
        [{"pid": 111, "info": "0::/../docker-a.scope", "container_name": stale_broken_pod}],
    )
    services = build_services()
    services.backend.get_pod_rental_active.return_value = PodRentalActiveResponse(
        active=False,
        status="BROKEN",
        executor_id=default_executor().uuid,
        rental_closed_at=datetime.utcnow() - timedelta(hours=3),
    )
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.FOREIGN_PROCESS.reason


@pytest.mark.asyncio
async def test_a_broken_pod_without_a_close_time_does_not_shield_its_name(context_factory):
    broken_pod = f"{POD_CONTAINER_PREFIX}bfc8838d-7967-43b0-90b9-2917ffbffe5a"
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 9000}],
        [{"pid": 111, "info": "0::/../docker-a.scope", "container_name": broken_pod}],
    )
    services = build_services()
    services.backend.get_pod_rental_active.return_value = PodRentalActiveResponse(
        active=False, status="BROKEN", executor_id=default_executor().uuid
    )
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False


@pytest.mark.asyncio
async def test_a_close_time_that_arrives_with_a_timezone_is_still_read(context_factory):
    # The field is a datetime parsed off the wire. An offset in the JSON makes it aware, and mixing
    # aware with naive raises inside a check that is fatal — the executor would score 0 on a crash.
    broken_pod = f"{POD_CONTAINER_PREFIX}bfc8838d-7967-43b0-90b9-2917ffbffe5a"
    state = _idle_state(
        [{"gpu_utilization": 0, "memory_utilization": 0, "memory_used_mb": 9000}],
        [{"pid": 111, "info": "0::/../docker-a.scope", "container_name": broken_pod}],
    )
    services = build_services()
    services.backend.get_pod_rental_active.return_value = PodRentalActiveResponse(
        active=False,
        status="BROKEN",
        executor_id=default_executor().uuid,
        rental_closed_at=datetime.now(timezone.utc) - timedelta(minutes=5),
    )
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.USAGE_OK.reason


def test_lium_workload_containers_counts_the_pod_container_of_an_unnamed_pod():
    # DAH-4315: the backend lists a new pod before it records the container name
    rented_data = RentedExecutorsResponse(
        executors={
            "executor-123": RentedExecutor(
                miner_hotkey="miner-hotkey",
                executor_ip_address="127.0.0.1",
                executor_ip_port="8080",
                pods=[RentedPod(pod_id="53a68595", container_name="")],
            )
        },
        banned_guids=[],
    )
    ctx = MagicMock()
    ctx.executor = default_executor()
    ctx.miner_hotkey = "miner-hotkey"
    ctx.state.rented_data = rented_data

    assert gpu_usage.lium_workload_containers(ctx) == {f"{POD_CONTAINER_PREFIX}53a68595"}


@pytest.mark.parametrize("load", [(100, 61), (2, 3)], ids=["high_load", "low_load"])
@pytest.mark.parametrize(
    "scraped_digest, expected_pass",
    [
        ("sha256:filler", True),  # the image it was started from
        ("sha256:other", False),  # another image: foreign GPU work
        ("", False),  # a local build has no RepoDigests: an empty digest is a mismatch
        (None, True),  # container missing from the scrape: not judged
    ],
)
@pytest.mark.asyncio
async def test_filler_gpu_work_counts_only_on_the_filler_image(
    context_factory, scraped_digest, expected_pass, load
):
    from neurons.validators.src.services.redis_service import (
        FILLER_IMAGE_DIGESTS_PREFIX,
        FILLER_IMAGE_DIGESTS_TTL_SECONDS,
    )

    filler_container = "filler_5703f4c9-c2f4-4fae-a652-3dee4753030a"
    services = build_services()
    await services.redis.set(f"{FILLER_IMAGE_DIGESTS_PREFIX}{filler_container}", '["sha256:filler"]')
    state = build_state(
        gpu_details=[{"gpu_utilization": load[0], "memory_utilization": load[1]}],
        gpu_processes=[{"pid": 3217038, "container_name": filler_container}],
        rented_data=RentedExecutorsResponse(
            executors={},
            all_filler_containers_by_executor={"executor-123": [filler_container]},
        ),
        specs={
            "docker": {
                "containers": [] if scraped_digest is None else [{"name": filler_container, "digest": scraped_digest}]
            }
        },
    )
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is expected_pass
    assert result.event.reason_code == (Msg.USAGE_OK if expected_pass else Msg.USAGE_HIGH).reason
    if not expected_pass and load == (2, 3):  # at high load the utilization violation is reported
        assert result.event.what_we_saw["filler_containers_off_their_image"] == [filler_container]
    # the record outlives a long filler: each check refreshes its TTL
    assert services.redis.ttl[f"{FILLER_IMAGE_DIGESTS_PREFIX}{filler_container}"] == FILLER_IMAGE_DIGESTS_TTL_SECONDS


async def _filler_image_ctx(context_factory, monkeypatch, record, extra_processes=()):
    from neurons.validators.src.services.redis_service import FILLER_IMAGE_DIGESTS_PREFIX

    swapped, intact = "filler_swapped", "filler_intact"
    services = build_services()
    await services.redis.set(f"{FILLER_IMAGE_DIGESTS_PREFIX}{swapped}", record)
    await services.redis.set(f"{FILLER_IMAGE_DIGESTS_PREFIX}{intact}", '["sha256:filler"]')
    state = build_state(
        gpu_details=[{"gpu_utilization": 2, "memory_utilization": 3}],
        gpu_processes=[
            {"pid": 1, "container_name": swapped},
            {"pid": 2, "container_name": intact},
            *extra_processes,
        ],
        rented_data=RentedExecutorsResponse(
            executors={},
            all_filler_containers_by_executor={"executor-123": [swapped, intact]},
        ),
        specs={
            "docker": {
                "containers": [
                    {"name": swapped, "digest": "sha256:other"},
                    {"name": intact, "digest": "sha256:filler"},
                ]
            }
        },
    )
    return context_factory(services=services, config=build_context_config(), state=state)


@pytest.mark.asyncio
async def test_off_image_event_names_only_the_mismatched_fillers(context_factory, monkeypatch):
    ctx = await _filler_image_ctx(context_factory, monkeypatch, '["sha256:filler"]')

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.what_we_saw["filler_containers_off_their_image"] == ["filler_swapped"]


@pytest.mark.asyncio
async def test_unreadable_filler_image_record_skips_that_filler(context_factory, monkeypatch):
    ctx = await _filler_image_ctx(context_factory, monkeypatch, "not json")

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.USAGE_OK.reason


@pytest.mark.asyncio
async def test_swapped_filler_is_judged_beside_a_rental_pod(context_factory, monkeypatch):
    pod = {"pid": 3, "container_name": f"{POD_CONTAINER_PREFIX}53a68595"}
    ctx = await _filler_image_ctx(context_factory, monkeypatch, '["sha256:filler"]', [pod])

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.what_we_saw["filler_containers_off_their_image"] == ["filler_swapped"]


async def _filler_process_ctx(context_factory, cmdline, repository="daturaai/pearl-miner", running=None):
    from neurons.validators.src.services.redis_service import (
        FILLER_IMAGE_DIGESTS_PREFIX,
        FILLER_IMAGE_REPOSITORY_PREFIX,
    )

    filler = "filler_0d7b2a51-5f0e-4f43-9a3b-7a8f1c2e6d90"
    services = build_services()
    await services.redis.set(f"{FILLER_IMAGE_DIGESTS_PREFIX}{filler}", '["sha256:filler"]')
    if repository:
        await services.redis.set(f"{FILLER_IMAGE_REPOSITORY_PREFIX}{filler}", repository)
    state = build_state(
        # a filler at full load: the utilization violation alone is tolerated for fillers
        gpu_details=[{"gpu_utilization": 100, "memory_utilization": 90}],
        gpu_processes=[{"pid": 4242, "container_name": filler, "cmdline": cmdline}],
        rented_data=RentedExecutorsResponse(
            executors={},
            all_filler_containers_by_executor={"executor-123": [filler]},
        ),
        specs={"docker": {"containers": [{"name": filler, "digest": "sha256:filler", "repository": running}]}},
    )
    return context_factory(services=services, config=build_context_config(), state=state), filler


@pytest.mark.asyncio
@pytest.mark.parametrize("repository", ["daturaai/pearl-miner", "ghcr.io/hanlinai/engy-golden-serve"])
async def test_unlisted_process_in_a_filler_on_its_own_image(context_factory, caplog, repository):
    # a GPU process in a filler on its own image whose command is not the workload's
    ctx, filler = await _filler_process_ctx(context_factory, "/opt/other/gpu-app --run", repository)

    with caplog.at_level("WARNING"):
        result = await GpuUsageCheck().run(ctx)

    assert "FILLER_FOREIGN_PROCESS executor=executor-123" in caplog.text
    assert result.passed is False
    assert result.event.reason_code == Msg.USAGE_HIGH.reason
    assert result.event.what_we_saw["filler_foreign_processes"] == [f"{filler} (pid 4242): /opt/other/gpu-app --run"]
    assert f"{filler} (pid 4242): /opt/other/gpu-app" in result.event.remediation


@pytest.mark.parametrize(
    "repository, cmdline",
    [
        ("daturaai/pearl-miner", "peakminer --coin pearl --url prl.kryptex.network:7048 --user w.x"),
        ("daturaai/pearl-miner", "/var/lib/pearl/bin/peakminer --coin pearl"),
        ("daturaai/pearl-miner", "/opt/krig/krig-miner --no-tui --api-port 4068 --coin pearl"),
        ("daturaai/dolphin", "/opt/dolphinpod/dolphinpod-worker start"),
        ("daturaai/dolphin", "/root/.venv/bin/python3 /root/.venv/bin/vllm serve model --uds /tmp/e.sock"),
        ("daturaai/dolphin", "VLLM::EngineCore"),
        ("daturaai/dolphin", "python3 -m sonar.entrypoints serve"),
        ("daturaai/dolphin", "sonar serve model"),
        ("ghcr.io/hanlinai/engy-golden-serve", "python3 -m sglang.launch_server --model-path /models/m --tp 8"),
        ("ghcr.io/hanlinai/engy-golden-serve", "sglang::scheduler_TP0"),
        ("ghcr.io/hanlinai/engy-golden-serve", "sglang::detokenizer"),
        ("ghcr.io/hanlinai/engy-golden-serve", "/usr/local/bin/python3 /usr/local/bin/vllm serve /models/m --tp 8"),
        ("ghcr.io/hanlinai/engy-golden-serve", "VLLM::EngineCore"),
        (
            "ghcr.io/hanlinai/engy-golden-serve",
            "/usr/bin/python3 -c from multiprocessing.spawn import spawn_main; "
            "spawn_main(tracker_fd=5, pipe_handle=7) --multiprocessing-fork",
        ),
        # the engine's GPU P2P probe at start runs in children multiprocessing spawned
        (
            "daturaai/dolphin",
            "/root/.venv/bin/python3 -c from multiprocessing.spawn import spawn_main; "
            "spawn_main(tracker_fd=5, pipe_handle=7) --multiprocessing-fork",
        ),
        (
            "daturaai/dolphin",
            "python3 -s -E -X faulthandler -c from multiprocessing.spawn import spawn_main; "
            "spawn_main(tracker_fd=5, pipe_handle=7) --multiprocessing-fork",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_fillers_own_workload_passes(
    context_factory, monkeypatch, caplog, repository, cmdline
):
    ctx, _ = await _filler_process_ctx(context_factory, cmdline, repository)

    with caplog.at_level("WARNING"):
        result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert "FILLER_FOREIGN_PROCESS" not in caplog.text


@pytest.mark.parametrize(
    "repository, cmdline",
    [
        ("daturaai/pearl-miner", ""),  # the scrape could not read it, or liumd does not report it
        ("daturaai/pearl-miner", None),
        (None, "/opt/other/gpu-app"),  # no record and no running image reported
        ("daturaai/other-filler", "/opt/other/gpu-app"),  # an image outside FILLER_WORKLOADS
    ],
)
@pytest.mark.asyncio
async def test_no_command_or_unknown_workload_is_not_judged(context_factory, monkeypatch, caplog, repository, cmdline):
    ctx, _ = await _filler_process_ctx(context_factory, cmdline, repository)

    with caplog.at_level("WARNING"):
        result = await GpuUsageCheck().run(ctx)

    assert result.passed is True
    assert "FILLER_FOREIGN_PROCESS" not in caplog.text


def test_lium_workload_containers_skips_another_miners_rental_on_a_different_endpoint():
    # DAH-4263: another miner's rental on a different endpoint is not this node's rental.
    rented_data = RentedExecutorsResponse(
        executors={
            "executor-123": RentedExecutor(
                miner_hotkey="other-miner-hotkey",
                executor_ip_address="127.0.0.1",
                executor_ip_port="2222",
                pods=[RentedPod(pod_id="53a68595", container_name="pod_53a68595")],
            )
        },
        banned_guids=[],
    )
    ctx = MagicMock()
    ctx.executor = default_executor()
    ctx.miner_hotkey = "miner-hotkey"
    ctx.default_extra = {}
    ctx.state.rented_data = rented_data

    assert gpu_usage.lium_workload_containers(ctx) == set()


@pytest.mark.asyncio
async def test_a_busy_gpu_names_its_measured_load_the_limit_and_the_processes(context_factory):
    state = build_state(
        gpu_details=[
            {"gpu_utilization": 0, "memory_utilization": 0},
            {"gpu_utilization": 37, "memory_utilization": 12},
        ],
        gpu_processes=[{"pid": 4242, "name": "python3"}],
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.event.reason_code == Msg.USAGE_HIGH.reason
    assert result.event.remediation.startswith(
        "GPU 1: utilization 37% and memory utilization 12%; an idle node must stay below 5% "
        "utilization and at most 5% memory utilization. GPU processes on the node: python3 "
        "(pid 4242)."
    )


_LEFTOVER_ID = "ee61df8264ce3006fff5b96ac6005f46067c6fedb3cb053ac67b7f91030dc9a7"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "info",
    [
        f"0::/../docker-{_LEFTOVER_ID}.scope/init.scope",  # systemd cgroup driver
        f"0::/../{_LEFTOVER_ID}/init.scope",  # cgroupfs driver
        f"0::/docker/{_LEFTOVER_ID}",  # cgroupfs driver, host cgroup namespace
    ],
)
async def test_a_busy_gpu_held_by_a_container_no_longer_running_says_a_reboot_clears_it(
    context_factory, info
):
    state = build_state(
        gpu_details=[{"gpu_utilization": 100, "memory_utilization": 0}],
        gpu_processes=[{"pid": 644002, "info": info, "container_name": None}],
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert (
        "GPU processes on the node: a leftover process of container ee61df8264ce, which is no "
        "longer running (once no rental is running, reboot the node to clear it) (pid 644002)." in result.event.remediation
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "info", [f"0::/../docker-{_LEFTOVER_ID}.scope/init.scope", f"0::/../{_LEFTOVER_ID}/init.scope"]
)
async def test_a_running_named_container_is_named_not_called_a_leftover(context_factory, info):
    state = build_state(
        gpu_details=[{"gpu_utilization": 100, "memory_utilization": 0}],
        gpu_processes=[{"pid": 4242, "info": info, "container_name": "someones-trainer"}],
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert "someones-trainer (pid 4242)" in result.event.remediation
    assert "leftover process of container" not in result.event.remediation


@pytest.mark.asyncio
async def test_a_busy_gpu_beside_the_nodes_filler_never_names_the_filler_to_stop(context_factory):
    filler_container = "filler_5703f4c9-c2f4-4fae-a652-3dee4753030a"
    state = build_state(
        gpu_details=[{"gpu_utilization": 34, "memory_utilization": 3}],
        gpu_processes=[
            {"pid": 3217038, "container_name": filler_container},
            {"pid": 777, "name": "python3"},
        ],
        rented_data=RentedExecutorsResponse(
            executors={},
            all_filler_containers_by_executor={"executor-123": [filler_container]},
        ),
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.event.reason_code == Msg.USAGE_HIGH.reason
    stop = result.event.remediation.split("Leave Lium's own filler running:")[0]
    assert "filler_5703" not in stop
    assert "must stay below" not in result.event.remediation
    assert "python3 (pid 777)" in result.event.remediation


@pytest.mark.asyncio
async def test_a_busy_gpu_after_a_reset_of_an_earlier_gpu_keeps_its_node_index(
    context_factory, monkeypatch
):
    async def resets(*_args):
        return [{"gpu_uuids": ["GPU-0"]}]

    monkeypatch.setattr(gpu_usage, "renter_gpu_resets", resets)
    state = build_state(
        gpu_details=[
            {"uuid": "GPU-0", "gpu_utilization": 0, "memory_utilization": 0},
            {"uuid": "GPU-1", "gpu_utilization": 37, "memory_utilization": 12},
        ],
        gpu_processes=[{"pid": 4242, "name": "python3"}],
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.event.reason_code == Msg.USAGE_HIGH.reason
    assert result.event.remediation.startswith("GPU 1: utilization 37%")
    assert result.event.what_we_saw["gpu_index"] == 1


@pytest.mark.asyncio
async def test_a_busy_gpu_lists_the_processes_of_every_card_as_the_nodes(context_factory):
    state = build_state(
        gpu_details=[
            {"gpu_utilization": 37, "memory_utilization": 12},
            {"gpu_utilization": 0, "memory_utilization": 0},
        ],
        gpu_processes=[{"pid": 4242, "name": "python3"}, {"pid": 5151, "name": "miner"}],
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert "On the GPU" not in result.event.remediation
    expected = "GPU processes on the node: python3 (pid 4242), miner (pid 5151)."
    assert expected in result.event.remediation


@pytest.mark.parametrize(
    "stray",
    [{"pid": 777, "name": "python3"}, {"pid": 778, "container_name": "filler_my_training"}],
    ids=["host-process", "unmapped-filler-name"],
)
@pytest.mark.asyncio
async def test_only_the_backends_own_filler_is_left_out_of_the_processes_to_stop(
    context_factory, stray
):
    filler_container = "filler_5703f4c9-c2f4-4fae-a652-3dee4753030a"
    state = build_state(
        gpu_details=[{"gpu_utilization": 34, "memory_utilization": 3}],
        gpu_processes=[{"pid": 3217038, "container_name": filler_container}, stray],
        rented_data=RentedExecutorsResponse(
            executors={},
            all_filler_containers_by_executor={"executor-123": [filler_container]},
        ),
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    remediation = result.event.remediation
    stop, keep = remediation.split("Leave Lium's own filler running:")
    assert f"(pid {stray['pid']})" in stop
    assert filler_container not in stop
    assert keep.strip() == f"{filler_container} (pid 3217038)."
    assert "filler_*" not in remediation


@pytest.mark.parametrize(
    "mark, passed",
    [("stopped", True), (b"stopped", True), ("renaming", False), (b"renaming", False)],
    ids=["park-done", "park-done-bytes", "rename-in-progress", "rename-in-progress-bytes"],
)
@pytest.mark.parametrize("gpu_details", [BUSY_GPU, IDLE_GPU_HOLDING_VRAM], ids=["busy", "idle"])
@pytest.mark.asyncio
async def test_a_recovery_parked_name_is_ours_by_its_redis_mark_when_no_record_is_left(
    context_factory, monkeypatch, gpu_details, mark, passed
):
    # the park record was in a restarted process's memory only; the mark's background retry landed since.
    # Only a completed park's mark counts: "renaming" is written before the rename, which may never apply,
    # so a <name>__stopped container next to it is not known to be the one this validator parked
    services = build_services(score_calculator=_Scores())
    monkeypatch.setattr(gpu_usage, "_recovery_parked", AsyncMock(return_value=False))
    services.redis.store[f"{STOPPED_BY_RECOVERY_PREFIX}{TEARDOWN_POD_ID}"] = mark
    services.backend.get_pod_rental_active.return_value = PodRentalActiveResponse(
        active=True, executor_id=default_executor().uuid
    )
    state = build_state(
        gpu_details=gpu_details,
        gpu_processes=[_pod_process(f"{TEARDOWN_POD}__stopped")],
        rented_data=RentedExecutorsResponse(executors={}),
    )
    ctx = context_factory(services=services, config=build_context_config(), state=state, rented=False)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is passed
    assert services.backend.get_pod_rental_active.await_count == (1 if passed else 0)


@pytest.mark.asyncio
async def test_a_repository_record_read_as_bytes_still_names_the_workload(context_factory, monkeypatch):
    # the prod Redis client returns bytes, not str
    ctx, filler = await _filler_process_ctx(context_factory, "/opt/other/gpu-app --run", b"daturaai/pearl-miner")

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.what_we_saw["filler_foreign_processes"] == [f"{filler} (pid 4242): /opt/other/gpu-app --run"]


@pytest.mark.parametrize(
    "cmdline, passed",
    [("/opt/other/gpu-app --run", False), ("/var/lib/pearl/bin/peakminer --coin pearl", True)],
)
@pytest.mark.asyncio
async def test_a_filler_with_no_record_is_judged_by_its_running_image(context_factory, cmdline, passed):
    # a filler started before the creation-time record existed: its running image names the workload
    ctx, _ = await _filler_process_ctx(context_factory, cmdline, repository=None, running="daturaai/pearl-miner")

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is passed


@pytest.mark.asyncio
async def test_a_running_image_other_than_the_recorded_one_is_judged_by_the_record(context_factory, caplog):
    ctx, filler = await _filler_process_ctx(
        context_factory, "sonar serve model", repository="daturaai/pearl-miner", running="docker.io/daturaai/dolphin"
    )

    with caplog.at_level("WARNING"):
        result = await GpuUsageCheck().run(ctx)

    assert "FILLER_IMAGE_REPOSITORY_MISMATCH" in caplog.text
    assert result.passed is False
    assert result.event.what_we_saw["filler_foreign_processes"] == [f"{filler} (pid 4242): sonar serve model"]


@pytest.mark.parametrize(
    "repository, cmdline",
    [
        # PEARL's miner is no Python program: a multiprocessing child in its filler is not its workload
        (
            "daturaai/pearl-miner",
            "python3 -c from multiprocessing.spawn import spawn_main; spawn_main(tracker_fd=5, pipe_handle=7) "
            "--multiprocessing-fork",
        ),
        # inline code that is not a multiprocessing child names no workload
        ("daturaai/dolphin", "python3 -c import miner; miner.run()"),
        ("daturaai/dolphin", "python3 -X dev -c from multiprocessing_tools import run"),
    ],
)
@pytest.mark.asyncio
async def test_inline_python_that_is_not_the_workloads_own_child_is_foreign(context_factory, repository, cmdline):
    ctx, _ = await _filler_process_ctx(context_factory, cmdline, repository)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False


@pytest.mark.parametrize(
    "repository, cmdline",
    [
        ("daturaai/dlph", "/opt/dolphinpod/dolphinpod-worker start"),  # retired: no Lium workload runs on it
    ],
)
@pytest.mark.asyncio
async def test_any_gpu_process_in_a_filler_on_an_image_without_process_names_is_foreign(
    context_factory, repository, cmdline
):
    ctx, _ = await _filler_process_ctx(context_factory, cmdline, repository)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False


COPIED_FILLER = "filler_ea47779c-5a8a-4d6a-9d3e-6f1c2b7e9a10"


@pytest.mark.parametrize("named_by", ["snapshot", "backend"])
@pytest.mark.asyncio
async def test_a_copy_of_another_nodes_filler_is_named_as_a_copy_not_as_an_outside_workload(
    context_factory, named_by
):
    """A filler container copied over from the provider's other node is Lium's job of that node, not
    a workload of the provider's: the advice says so and asks to remove only the copy."""
    services = build_services()
    if named_by == "snapshot":
        rented_data = RentedExecutorsResponse(
            executors={}, all_filler_containers_by_executor={"another-node": [COPIED_FILLER]}
        )
    else:
        rented_data = RentedExecutorsResponse(executors={}, all_filler_containers_by_executor={})
        services.backend.get_filler_run_active.return_value = FillerRunActiveResponse(
            active=True, executor_id="another-node"
        )
    state = build_state(
        gpu_details=[{"gpu_utilization": 100, "memory_utilization": 61}],
        gpu_processes=[{"pid": 3217038, "container_name": COPIED_FILLER}],
        rented_data=rented_data,
    )
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert result.passed is False
    assert result.event.reason_code == Msg.USAGE_HIGH.reason
    remediation = result.event.remediation
    assert "Stop these processes" not in remediation
    assert f"{COPIED_FILLER} (pid 3217038)" in remediation
    assert "copy of Lium's idle job of another of your nodes" in remediation


@pytest.mark.parametrize("status", ["STOPPED", "FAILED"])
@pytest.mark.asyncio
async def test_a_copy_of_an_ended_run_of_another_node_does_not_say_the_original_still_runs(context_factory, status):
    services = build_services()
    services.backend.get_filler_run_active.return_value = FillerRunActiveResponse(
        active=False, executor_id="another-node", status=status
    )
    state = build_state(
        gpu_details=[{"gpu_utilization": 100, "memory_utilization": 61}],
        gpu_processes=[{"pid": 3217038, "container_name": COPIED_FILLER}],
        rented_data=RentedExecutorsResponse(executors={}, all_filler_containers_by_executor={}),
    )
    ctx = context_factory(services=services, config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert "copy of Lium's idle job of another of your nodes" in result.event.remediation
    assert "keeps running" not in result.event.remediation


@pytest.mark.asyncio
async def test_an_unknown_filler_name_keeps_the_outside_workload_advice(context_factory):
    state = build_state(
        gpu_details=[{"gpu_utilization": 100, "memory_utilization": 61}],
        gpu_processes=[{"pid": 3217038, "container_name": COPIED_FILLER}],
        rented_data=RentedExecutorsResponse(executors={}, all_filler_containers_by_executor={}),
    )
    ctx = context_factory(services=build_services(), config=build_context_config(), state=state)

    result = await GpuUsageCheck().run(ctx)

    assert "Stop these processes" in result.event.remediation
