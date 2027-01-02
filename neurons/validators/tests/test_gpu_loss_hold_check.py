"""GPU_LOST: a node whose GPU dropped out is hidden and takes no new rentals until its cards stay back (DAH-4457)."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from neurons.validators.src.services.task.availability import (
    AvailabilityErrorCode,
    availability_errors,
    silence_availability_errors_on_our_own_outage,
)
from neurons.validators.src.services.task.checks import (
    GpuFingerprintCheck,
    GpuLossHoldCheck,
    GpuModelValidCheck,
    MachineSpecScrapeCheck,
    PostRentalGpuRecheckCheck,
    RentedGpuDropCheck,
    TenantEnforcementCheck,
    banned_provider,
    gpu_loss_hold,
    machine_spec_scrape,
    post_rental_gpu_recheck,
    rented_gpu_drop,
)
from neurons.validators.src.services.check_requests import OPEN_CHECK_REQUESTS_HASH
from neurons.validators.src.services.nvidia_devices import KernelGpuView
from neurons.validators.src.services.task.messages import GpuLossHoldMessages as Msg
from neurons.validators.src.services.task.messages import PostRentalGpuRecheckMessages as RecheckMsg
from neurons.validators.src.services.task.models import JobResult
from neurons.validators.src.services.task.pipeline import Pipeline, ValidationEvent
from neurons.validators.src.services.task.pipeline_factory import PipelineFactory
from protocol.vc_protocol.compute_requests import (
    RentedExecutor,
    RentedExecutorsResponse,
    RentedGpuDropResponse,
    RentedPod,
)

from protocol.vc_protocol.validator_requests import ContainerState
from tests.test_gpu_fault_probe_check import FakeRunner, probe_stdout
from tests.test_post_rental_gpu_recheck import FakeValidation, _all_cards
from tests.helpers import (
    FakeRedis,
    build_context_config,
    build_services,
    build_state,
    default_executor,
)

MODEL = "NVIDIA GeForce RTX 3090"
UUIDS = [f"GPU-a0a{i}-0000-0000-0000-00000000000{i}" for i in range(4)]
LOST_CARD = {"listed": UUIDS[:3], "scrape_error": "NVMLError(999)"}
RECHECK_KEY = post_rental_gpu_recheck.marker_key("miner-hotkey", default_executor().uuid)
# the scrape listed one card twice: a possible glitch, judged again next cycle (`confirm_first`)
DUPLICATED = {"listed": UUIDS[:3] + [UUIDS[0]]}


def _details(uuids: list[str]) -> list[dict]:
    return [{"name": MODEL, "uuid": uuid, "capacity": 24576} for uuid in uuids]


def _pod(n: int, gpu_count: int) -> RentedPod:
    return RentedPod(
        pod_id=f"00000000-0000-4000-8000-00000000000{n}",
        container_name=f"container_pod{n}",
        gpu_count=gpu_count,
        status="RUNNING",
    )


def _ctx(
    context_factory,
    redis,
    *,
    listed=UUIDS,
    count=4,
    scrape_error=None,
    pods=(4,),
    owner="miner-hotkey",
    anchor=UUIDS,
    pod_gpus=None,
):
    """`pod_gpus`: the GPUs the host's docker record gives each pod's container (default: the listed cards)."""
    executor = default_executor()
    specs: dict = {"gpu": {"count": count, "details": _details(listed)}}
    if scrape_error is not None:
        specs["gpu_scrape_error"] = scrape_error
    rented = {}
    if pods:
        rented[executor.uuid] = RentedExecutor(
            miner_hotkey=owner,
            executor_ip_address="127.0.0.1",
            executor_ip_port="8001",
            pods=[_pod(n, count) for n, count in enumerate(pods, start=1)],
        )
    state = build_state(
        specs=specs,
        gpu_count=count,
        gpu_details=_details(listed),
        gpu_uuids=",".join(listed),
        rented_data=RentedExecutorsResponse(executors=rented),
    )
    return context_factory(
        services=build_services(redis=redis),
        state=state,
        executor=executor,
        verified={"spec": f"{MODEL}:4", "uuids": ",".join(anchor)},
        config=build_context_config(gpu_model_rates={MODEL: 1.0}),
        ssh=_DockerHost(
            listed if pod_gpus is None else pod_gpus,
            [f"container_pod{n}" for n in range(1, len(pods) + 1)],
            rows=[{"uuid": u, "cert_rc": 3} for u in listed],
        ),
    )


class _DockerHost:
    """The host's `docker inspect` of the pods' containers: each given `gpus`, or its own list when `gpus` is a list
    of lists, one per container (None = cannot be read)."""

    def __init__(self, gpus, names, status="running", rows=()):
        self.gpus, self.names, self.status, self.calls, self.rows = gpus, names, status, [], list(rows)

    async def run(self, cmd, timeout=None):
        self.calls.append(cmd)
        if self.gpus is None:
            raise OSError("ssh lost")
        if "--gpu-attest--" in cmd:
            return SimpleNamespace(exit_status=0, stdout="--gpu-attest--" + json.dumps(self.rows) + "\n", stderr="")
        per_pod = self.gpus if self.gpus and isinstance(self.gpus[0], list) else [self.gpus] * len(self.names)
        return SimpleNamespace(
            stdout="".join(
                f'"/{n}" "{self.status}" '
                f'{json.dumps([{"Driver": "nvidia", "DeviceIDs": list(gpus), "Capabilities": [["gpu"]]}])}\n'
                for n, gpus in zip(self.names, per_pod)
            )
        )


async def _cycle(context_factory, redis, **kwargs):
    return await GpuLossHoldCheck().run(_ctx(context_factory, redis, **kwargs))


def _fatal(result) -> bool:
    return result.fatal if result.fatal is not None else GpuLossHoldCheck.fatal


def _hidden(result) -> bool:
    return [e.reason_code for e in availability_errors([result.event])] == [
        AvailabilityErrorCode.GPU_LOST
    ]


@pytest.mark.asyncio
async def test_a_lost_card_on_a_rented_node_hides_it_and_the_cycle_fails_its_gpu_checks(
    context_factory,
):
    redis = FakeRedis()
    ctx = _ctx(context_factory, redis, **LOST_CARD)

    result = await GpuLossHoldCheck().run(ctx)

    assert not result.passed and not _fatal(result) and _hidden(result)
    assert result.event.what_we_saw["reach_target"] == "gpu"
    assert result.event.what_we_saw["nvml_error_code"] == 999
    assert result.event.what_we_saw["missing_uuids"] == [UUIDS[3]]
    # the same scrape still fails the fatal GPU check after it, verification reset included, as before
    model = await GpuModelValidCheck().run(ctx)
    assert not model.passed and model.event.reason_code == "GPU_DETAILS_MISMATCH"
    assert redis.ttl[gpu_loss_hold._key(ctx)] == gpu_loss_hold.GPU_LOSS_MARK_TTL_SECONDS


@pytest.mark.asyncio
async def test_a_rented_node_whose_card_reads_clean_again_stays_hidden_but_keeps_its_rental(
    context_factory,
):
    redis = FakeRedis()
    await _cycle(context_factory, redis, **LOST_CARD)

    result = await _cycle(context_factory, redis)

    # hidden, and not fatal under a live rental: the rented check still runs and the renter is not touched
    assert not result.passed and not _fatal(result) and _hidden(result)
    assert "hold_until" not in result.event.what_we_saw
    assert result.event.event == Msg.LOST.event


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pods, fatal", [pytest.param((), True, id="idle"), pytest.param((4,), False, id="rented")]
)
async def test_an_nvml_loss_code_over_a_full_card_list_is_fatal_on_an_idle_node(
    context_factory, pods, fatal
):
    redis = FakeRedis()

    # every card is listed, so no later GPU check fails this cycle
    result = await _cycle(context_factory, redis, pods=pods, scrape_error="NVMLError(999)")

    assert not result.passed and _hidden(result) and _fatal(result) is fatal


@pytest.mark.asyncio
async def test_old_marks_without_since_still_hold(context_factory):
    redis = FakeRedis()
    ctx = _ctx(context_factory, redis)
    old = {"held": True, "last_seen": "2026-10-17T00:00:00+00:00"}
    redis.store[gpu_loss_hold._key(ctx)] = json.dumps(old)

    result = await GpuLossHoldCheck().run(ctx)

    assert not result.passed and _hidden(result) and result.event.what_we_saw["since"]


@pytest.mark.asyncio
async def test_after_the_rental_ends_the_first_clean_read_ends_the_hold_and_owes_the_load_test(context_factory):
    redis = FakeRedis()
    ctx = _ctx(context_factory, redis, **LOST_CARD)
    await GpuLossHoldCheck().run(ctx)

    result = await _cycle(context_factory, redis, pods=())

    assert result.passed and result.event.reason_code == Msg.CLEAN_AGAIN.reason and not _hidden(result)
    assert gpu_loss_hold._key(ctx) not in redis.store
    assert json.loads(redis.store[RECHECK_KEY])["source"] == "gpu_loss_hold"


@pytest.mark.asyncio
async def test_cards_the_provider_took_out_end_the_hold_of_an_idle_node_and_the_rest_are_load_tested(context_factory):
    redis = FakeRedis()
    fewer = {"listed": UUIDS[:3], "count": 3}
    assert _hidden(await _cycle(context_factory, redis, pods=(), **fewer))

    redis.store[f"gpu_set:taken_out:{default_executor().uuid}"] = "1"
    result = await _cycle(context_factory, redis, pods=(), **fewer)
    assert result.passed and not _hidden(result)
    assert json.loads(redis.store[RECHECK_KEY])["source"] == "gpu_loss_hold"

    # never under a rental, and never over a card the driver still counts
    assert _hidden(await _cycle(context_factory, redis, pods=(3,), **fewer))
    assert _hidden(await _cycle(context_factory, redis, pods=(), listed=UUIDS[:3], count=4))


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", [{"count": 3}, {"count": 2, "scrape_error": "NVMLError(999)"}])
async def test_only_a_clean_live_scrape_binds_the_gpu_removal_confirmation(context_factory, fault):
    redis = FakeRedis()
    key = f"gpu_set:taken_out:{default_executor().uuid}"
    redis.store[key] = "1"
    faulty = _ctx(context_factory, redis, pods=(), listed=UUIDS[:2], **fault)
    assert _hidden(await GpuLossHoldCheck().run(faulty))
    assert not (await GpuFingerprintCheck().run(faulty)).passed
    assert redis.store[key] == "1"

    dry = _ctx(context_factory, redis, pods=(), listed=UUIDS[:2], count=2)
    with patch.object(gpu_loss_hold.settings, "DRY_RUN", True):
        assert (await GpuLossHoldCheck().run(dry)).passed
        assert (await GpuFingerprintCheck().run(dry)).updates["gpu_reanchor"]
    assert redis.store[key] == "1"

    live = _ctx(context_factory, redis, pods=(), listed=UUIDS[:3], count=3)
    assert (await GpuLossHoldCheck().run(live)).passed
    assert redis.store[key] == ",".join(UUIDS[:3])
    assert (await GpuFingerprintCheck().run(live)).updates["gpu_reanchor"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cycles",
    [
        pytest.param([(4, 3), (4, 4)], id="back-before-the-re-anchor"),
        pytest.param([(4, 3), (3, 3), (3, 4)], id="back-after-the-re-anchor"),
        pytest.param([(4, 4)], id="back-before-any-cycle-saw-them-gone"),
        pytest.param([(4, 2), (4, 3)], id="one-of-two-back"),
    ],
)
async def test_a_gpu_removal_confirmation_ends_once_cards_are_back(context_factory, cycles):
    """Regression: the provider's word for one removal excused the same cards dropping out again for six hours."""
    redis = FakeRedis()
    key = f"gpu_set:taken_out:{default_executor().uuid}"
    redis.store[key] = "1"
    for anchored, listed in cycles:  # how many cards the node is anchored with, and how many it lists
        await _cycle(context_factory, redis, pods=(), anchor=UUIDS[:anchored], listed=UUIDS[:listed], count=listed)
    assert key not in redis.store

    again = min(listed for _, listed in cycles) if len(cycles) > 1 else 3
    dropped = _ctx(context_factory, redis, pods=(), listed=UUIDS[:again], count=again)
    assert _hidden(await GpuLossHoldCheck().run(dropped))
    assert not (await GpuFingerprintCheck().run(dropped)).passed


@pytest.mark.asyncio
async def test_a_dropout_keeps_the_node_hidden_while_cards_are_missing_with_no_timer(context_factory):
    """Regression: a node hidden for a fixed window, or listed again because a window ran out while a card was
    still missing."""
    redis = FakeRedis()

    cycles = [await _cycle(context_factory, redis, pods=(), **LOST_CARD) for _ in range(5)]

    assert all(_hidden(c) and not c.passed for c in cycles)
    assert all("hold_until" not in c.event.what_we_saw for c in cycles)
    assert not hasattr(gpu_loss_hold.settings, "GPU_LOSS_HOLD_SECONDS")
    assert RECHECK_KEY not in redis.store  # the load test is owed once the cards are back


def _hold_then_load_test_pipeline(context_factory, redis, *, all_cards, probe):
    ctx = _ctx(context_factory, redis, pods=())
    validation = FakeValidation(all_cards)
    ctx = ctx.model_copy(
        update={"services": build_services(redis=redis, validation=validation), "runner": FakeRunner(probe)}
    )
    return ctx, validation, Pipeline([GpuLossHoldCheck(), PostRentalGpuRecheckCheck()], _ListSink())


@pytest.mark.asyncio
async def test_the_first_clean_read_load_tests_every_card_the_same_cycle_and_a_pass_lists_the_node(context_factory):
    redis = FakeRedis()
    await _cycle(context_factory, redis, pods=(), **LOST_CARD)
    ctx, validation, pipeline = _hold_then_load_test_pipeline(
        context_factory, redis, all_cards=_all_cards("", "", "", ""), probe=probe_stdout("ok")
    )

    ok, events, _ = await pipeline.run(ctx)

    assert ok and validation.calls == 1
    assert [e.reason_code for e in events] == [Msg.CLEAN_AGAIN.reason, "POST_RENTAL_GPU_RECHECK_PASSED"]
    assert availability_errors(events) == []
    assert gpu_loss_hold._key(ctx) not in redis.store and RECHECK_KEY not in redis.store


@pytest.mark.asyncio
async def test_a_card_failing_the_load_test_keeps_the_node_out_until_a_clean_read_passes_it(context_factory):
    redis = FakeRedis()
    await _cycle(context_factory, redis, pods=(), **LOST_CARD)
    ctx, _, pipeline = _hold_then_load_test_pipeline(
        context_factory, redis, all_cards=_all_cards("", "", "exit_status=1", ""), probe=probe_stdout("ok")
    )

    ok, events, _ = await pipeline.run(ctx)

    assert not ok and events[-1].reason_code == "POST_RENTAL_GPU_RECHECK_FAILED"
    assert [e.reason_code for e in availability_errors(events)] == [AvailabilityErrorCode.GPU_LOST]
    assert RECHECK_KEY in redis.store  # still owed: the next clean read tests every card again
    # the card drops again: hidden again
    again = await _cycle(context_factory, redis, pods=(), **LOST_CARD)
    assert _hidden(again) and not again.passed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        pytest.param("filler", id="skipped_under_a_filler"),
        pytest.param("no_verdict", id="no_result"),
        pytest.param("probe_error", id="probe_errors"),
    ],
)
async def test_a_node_back_from_a_dropout_is_not_listed_until_the_load_test_has_passed(context_factory, case):
    """Regression: the node listed on the cycle that skipped the every-card test (a filler) or got no result from it."""
    redis = FakeRedis()
    await _cycle(context_factory, redis, pods=(), **LOST_CARD)
    all_cards = None if case == "no_verdict" else _all_cards("", "", "", "")
    probe = "not json" if case == "probe_error" else probe_stdout("ok")
    ctx, _, pipeline = _hold_then_load_test_pipeline(context_factory, redis, all_cards=all_cards, probe=probe)

    if case == "filler":
        # the snapshot lists a filler the fake host cannot remove, so it keeps holding VRAM
        ctx.state.rented_data.filler_containers_by_executor[ctx.executor.uuid] = "filler"
    ok, events, _ = await pipeline.run(ctx)

    assert not ok
    assert events[-1].reason_code == RecheckMsg.WAITING_AFTER_GPU_LOSS.reason
    # an availability entry: the backend hides the node even while its row is still active
    assert [e.reason_code for e in availability_errors(events)] == [AvailabilityErrorCode.GPU_LOST]
    assert events[-1].event == "GPUs back; waiting for the load test on every card"
    assert json.loads(redis.store[RECHECK_KEY])["source"] == "gpu_loss_hold"  # still owed

    # the next check runs it and passes: listed, no longer owed
    ctx, validation, pipeline = _hold_then_load_test_pipeline(
        context_factory, redis, all_cards=_all_cards("", "", "", ""), probe=probe_stdout("ok")
    )
    ok, events, _ = await pipeline.run(ctx)
    assert ok and validation.calls == 1 and RECHECK_KEY not in redis.store
    assert events[-1].reason_code == RecheckMsg.PASSED.reason


@pytest.mark.asyncio
async def test_a_post_rental_recheck_still_proceeds_on_no_verdict(context_factory):
    """Only the dropout marker blocks on no verdict (here a filler it may not remove); an ordinary post-rental
    recheck proceeds."""
    redis = FakeRedis()
    redis.store[RECHECK_KEY] = json.dumps({"source": "gpu.validate.memory_health"})
    ctx, _, _ = _hold_then_load_test_pipeline(context_factory, redis, all_cards=None, probe=probe_stdout("ok"))

    with patch.object(post_rental_gpu_recheck, "get_filler_only_container", return_value={"id": "filler"}):
        result = await PostRentalGpuRecheckCheck().run(ctx)

    assert result.passed and result.event.reason_code == RecheckMsg.INCONCLUSIVE.reason
    assert availability_errors([result.event]) == []


def test_no_fixed_hold_duration_in_the_provider_facing_texts():
    texts = [
        getattr(t, field) or ""
        for t in vars(Msg).values()
        if hasattr(t, "remediation")
        for field in ("event", "impact", "remediation")
    ]
    assert texts and not any(word in text for text in texts for word in ("hold window", "hold_until", "2 hours"))


@pytest.mark.asyncio
async def test_a_healthy_rented_node_passes_and_writes_nothing(context_factory):
    redis = FakeRedis()

    results = [await _cycle(context_factory, redis) for _ in range(3)]

    assert all(
        r.passed and r.event.reason_code == Msg.OK.reason and not _hidden(r) for r in results
    )
    assert redis.store == {}


@pytest.mark.asyncio
async def test_weak_evidence_hides_the_node_only_on_its_second_cycle_in_a_row(context_factory):
    redis = FakeRedis()

    first = await _cycle(context_factory, redis, **DUPLICATED)
    assert first.passed and first.event.reason_code == Msg.PENDING.reason and not _hidden(first)
    assert redis.ttl[next(iter(redis.store))] == gpu_loss_hold.GPU_LOSS_CONFIRM_SECONDS

    second = await _cycle(context_factory, redis, **DUPLICATED)
    assert not second.passed and _hidden(second)


@pytest.mark.asyncio
async def test_weak_evidence_the_next_cycle_does_not_confirm_is_forgotten(context_factory):
    redis = FakeRedis()

    await _cycle(context_factory, redis, **DUPLICATED)
    clean = await _cycle(context_factory, redis)
    again = await _cycle(context_factory, redis, **DUPLICATED)

    assert clean.passed and not _hidden(clean)
    assert again.passed and again.event.reason_code == Msg.PENDING.reason


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pods",
    [
        pytest.param((2, 2), id="both_shares_rented"),
        pytest.param((2,), id="lost_card_outside_the_rental"),
    ],
)
async def test_a_split_node_that_lost_a_card_is_hidden_for_new_rentals(context_factory, pods):
    redis = FakeRedis()

    # the driver no longer counts the fourth card, so the anchor (and the rental, when fully rented) sees it
    lost = await _cycle(context_factory, redis, listed=UUIDS[:3], count=3, pods=pods)
    clean = await _cycle(context_factory, redis, pods=pods)

    assert _hidden(lost) and lost.event.what_we_saw["missing_uuids"] == [UUIDS[3]]
    assert _hidden(clean) and not _fatal(clean)


@pytest.mark.asyncio
async def test_another_miners_rental_on_the_same_uuid_does_not_shield_or_hold_this_node(
    context_factory,
):
    redis = FakeRedis()
    await _cycle(context_factory, redis, **LOST_CARD)

    # the rental belongs to another hotkey, so this miner's node counts as idle: its clean read owes the load test
    result = await _cycle(context_factory, redis, owner="another-hotkey")

    assert result.event.reason_code == Msg.CLEAN_AGAIN.reason
    assert not any(key.startswith("gpu_loss_hold:") for key in redis.store) and RECHECK_KEY in redis.store


@pytest.mark.asyncio
async def test_a_dry_run_reads_the_hold_and_writes_none(context_factory):
    redis = FakeRedis()
    with patch.object(gpu_loss_hold.settings, "DRY_RUN", True):
        result = await _cycle(context_factory, redis, **LOST_CARD)

    assert _hidden(result) and redis.store == {}


@pytest.mark.asyncio
async def test_redis_down_is_no_hold(context_factory):
    result = await _cycle(context_factory, FakeRedis(failing=True))

    assert result.passed and not _hidden(result)


@pytest.mark.asyncio
async def test_a_scrape_that_lists_no_gpu_starts_the_hold(context_factory):
    redis = FakeRedis()
    ctx = _ctx(context_factory, redis, listed=[])

    events = await machine_spec_scrape._report_rented_gpu_loss(ctx, {"gpu": {"count": 4, "details": []}})

    assert json.loads(redis.store[gpu_loss_hold._key(ctx)])["held"] is True
    assert [e.reason_code for e in events] == [AvailabilityErrorCode.GPU_LOST]


class _ListSink:
    def __init__(self):
        self.events = []

    async def emit(self, event: ValidationEvent) -> None:
        self.events.append(event)


def test_gpu_lost_entries_do_not_count_toward_our_own_outage():
    lost = [{"reason_code": "GPU_LOST", "reach_source": "validator", "reach_target": "gpu"}]
    results = [JobResult.model_construct(availability_errors=list(lost)) for _ in range(6)]

    assert silence_availability_errors_on_our_own_outage(results) == 0
    assert all(result.availability_errors == lost for result in results)


def test_our_own_outage_keeps_gpu_lost_entries():
    ssh = {
        "reason_code": "EXECUTOR_SSH_UNREACHABLE",
        "reach_source": "validator",
        "reach_target": "ssh",
    }
    lost = {"reason_code": "GPU_LOST", "reach_source": "validator", "reach_target": "gpu"}
    results = [JobResult.model_construct(availability_errors=[ssh]) for _ in range(9)]
    results.append(JobResult.model_construct(availability_errors=[ssh, lost]))

    assert silence_availability_errors_on_our_own_outage(results) == 10
    assert [r.availability_errors for r in results] == [None] * 9 + [[lost]]


@pytest.mark.parametrize(
    "build",
    [
        PipelineFactory.build_checks,
        PipelineFactory.build_dry_run_checks,
        PipelineFactory.build_fast_path_checks,
    ],
)
def test_the_check_runs_after_the_scrape_and_before_the_gpu_checks_and_the_rented_short_circuit(
    build,
):
    kinds = [type(check) for check in build()]

    at = kinds.index(GpuLossHoldCheck)
    assert kinds.index(MachineSpecScrapeCheck) < kinds.index(RentedGpuDropCheck) < at
    assert at < kinds.index(GpuModelValidCheck) < kinds.index(TenantEnforcementCheck)


@pytest.mark.asyncio
async def test_a_card_missing_while_the_renter_resets_it_holds_the_cycle_without_a_hold(context_factory):
    """DAH-4658: the cards leave nvidia-smi for ~4-40 s during a renter's reset; that scrape is not a GPU loss."""
    from services.redis_service import RedisService

    class PendingRedis(FakeRedis):
        get_pending_pods = RedisService.get_pending_pods
        add_pending_pod = RedisService.add_pending_pod
        gpu_reset_marks = RedisService.gpu_reset_marks

    redis = PendingRedis()
    ctx = _ctx(context_factory, redis, listed=UUIDS[:2], count=2, pods=(2, 2))
    await redis.add_pending_pod(ctx.miner_hotkey, ctx.executor.uuid, "pod2", kind="gpu_reset", gpu_uuids=UUIDS[2:])

    result = await GpuLossHoldCheck().run(ctx)

    # held as the zero-GPU scrape is, so the cycle carries the last score instead of GPU_MISSING zeroing it
    assert not result.passed and result.event.reason_code == Msg.MISSING_GPUS_UNDER_RESET.reason == "SCRAPE_GPU_RESET_IN_PROGRESS"
    assert await redis.get(gpu_loss_hold._key(ctx)) is None

    # a card of the other pod missing during the reset is still a loss
    other = _ctx(context_factory, redis, listed=UUIDS[1:], count=3, pods=(2, 2))
    assert (await GpuLossHoldCheck().run(other)).event.reason_code != Msg.MISSING_GPUS_UNDER_RESET.reason


OTHER_CARDS = [f"GPU-b0b{i}-0000-0000-0000-00000000000{i}" for i in range(4)]
MOVED_TO_OTHER_CARDS = {"gpu_reanchor": True, "gpu_set_moved": {"previous": UUIDS, "current": OTHER_CARDS}}


@pytest.mark.asyncio
@pytest.mark.parametrize("pods", [pytest.param((), id="idle"), pytest.param((4,), id="rented")])
@pytest.mark.parametrize("listed", [pytest.param(OTHER_CARDS, id="all"), pytest.param(UUIDS[:3] + OTHER_CARDS[:1], id="one")])
async def test_a_full_set_of_other_cards_is_no_hold_and_verifies_the_same_cycle(context_factory, pods, listed):
    """Regression: a node back with the same number of other GPUs (a VM host reboot) was hidden for the hold window,
    or held under a rental, instead of being re-anchored and verified at once."""
    redis = FakeRedis()
    ctx = _ctx(context_factory, redis, listed=listed, pods=pods)

    result = await GpuLossHoldCheck().run(ctx)

    assert result.passed and result.event.reason_code == Msg.OK.reason and not _hidden(result)
    assert gpu_loss_hold._key(ctx) not in redis.store
    fingerprint = await GpuFingerprintCheck().run(ctx)
    assert fingerprint.passed
    assert fingerprint.updates == (MOVED_TO_OTHER_CARDS if listed == OTHER_CARDS else {"gpu_reanchor": True})


@pytest.mark.asyncio
async def test_a_hold_left_by_the_retired_set_replaced_rule_is_dropped(context_factory):
    redis = FakeRedis()
    ctx = _ctx(context_factory, redis, pods=())
    old = {"held": True, "since": "2026-10-29T00:00:00+00:00", "last_seen": "2026-10-29T00:00:00+00:00", "replaced": True}
    redis.store[gpu_loss_hold._key(ctx)] = json.dumps(old)

    result = await GpuLossHoldCheck().run(ctx)

    assert result.passed and not _hidden(result) and gpu_loss_hold._key(ctx) not in redis.store


@pytest.mark.asyncio
async def test_fewer_cards_after_a_set_change_is_still_a_dropout_and_held(context_factory):
    redis = FakeRedis()

    result = await _cycle(context_factory, redis, listed=OTHER_CARDS[:3], count=3, pods=())

    assert not result.passed and _hidden(result)
    assert redis.ttl[gpu_loss_hold._key(_ctx(context_factory, redis, pods=()))] == gpu_loss_hold.GPU_LOSS_MARK_TTL_SECONDS


@pytest.mark.asyncio
async def test_a_set_change_under_a_rental_posts_the_renters_incident_and_a_pod_on_the_old_cards_stays_unavailable(
    context_factory,
):
    """The renter hears about the swap through the rented GPU-drop report; the pod still made for the old cards has
    no GPU, so the cycle fails (score 0, node hidden) and nothing re-anchors until the pod is recreated."""
    rented_gpu_drop._LOCAL_MARKS.clear()
    redis = FakeRedis()
    ctx = _ctx(context_factory, redis, listed=OTHER_CARDS, pods=(4,), pod_gpus=UUIDS)
    ctx.services.backend.report_rented_gpu_drop.return_value = RentedGpuDropResponse(
        recorded=True, delivery="notified"
    )

    with patch.object(rented_gpu_drop.settings, "DRY_RUN", False):
        incident = await RentedGpuDropCheck().run(ctx)
    hold = await GpuLossHoldCheck().run(ctx)

    call = ctx.services.backend.report_rented_gpu_drop.await_args
    assert call.args[0] == _pod(1, 4).pod_id and call.kwargs["state"] == "fault"
    assert call.kwargs["missing_uuids"] == sorted(UUIDS)
    assert incident.passed and not _hidden(incident)
    assert not hold.passed and _fatal(hold) and _hidden(hold)
    assert hold.event.event == Msg.POD_GPUS_GONE.event
    assert hold.event.what_we_saw["missing_uuids"] == sorted(UUIDS)
    # the other reads are the identity check's NVML read of the new cards
    inspects = [c for c in ctx.ssh.calls if "docker inspect" in c]
    assert inspects and not any("exec" in c for c in inspects)
    rented_gpu_drop._LOCAL_MARKS.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "listed, pods, pod_gpus, reset_for",
    [
        pytest.param(OTHER_CARDS, (4,), UUIDS, [1], id="one-rental"),
        # two rentals, each made for its own replaced card: the node resets, naming both
        pytest.param(UUIDS[:2] + OTHER_CARDS[:2], (1, 1), [UUIDS[2:3], UUIDS[3:]], [1, 2], id="every-pod-stranded"),
        # pod 1 on cards still listed, pod 2 on replaced ones: no reset, pod 1 keeps running and billing
        pytest.param(UUIDS[:2] + OTHER_CARDS[:2], (2, 2), [UUIDS[:2], UUIDS[2:]], None, id="healthy-and-stranded"),
    ],
)
async def test_other_cards_under_a_live_rental_reset_the_verified_job_so_the_rental_end_is_penalised(
    context_factory, listed, pods, pod_gpus, reset_for
):
    """The rented node's GPUs changed under the renter's pod: the cycle resets the verified job (as a missing card
    does), so the backend marks the node inactive and the rental ending on it is judged for a penalty. Only when every
    rental lost its own cards: a healthy rental on the same node is never taken down with it."""
    ctx = _ctx(context_factory, FakeRedis(), listed=listed, pods=pods, pod_gpus=pod_gpus)

    result = await GpuLossHoldCheck().run(ctx)

    assert result.event.event == Msg.POD_GPUS_GONE.event and _fatal(result) and _hidden(result)
    assert result.event.what_we_saw["missing_uuids"] == sorted(set(UUIDS) - set(listed))
    assert "affected_pod_ids" not in result.event.what_we_saw  # renter pod ids stay out of the event
    if reset_for is None:
        assert "clear_verified_job_info" not in result.updates
        return
    assert result.updates["clear_verified_job_info"] is True
    assert not result.updates.get("clear_verified_job_unrented_only")
    evidence = result.updates["clear_verified_job_evidence"]
    assert evidence["rented_pod_ids"] == [_pod(n, pods[n - 1]).pod_id for n in reset_for]
    assert evidence["pod_id"] == evidence["rented_pod_ids"][0]
    assert evidence["missing_uuids"] == sorted(set(UUIDS) - set(listed))


@pytest.mark.asyncio
@pytest.mark.parametrize("kernel", [OTHER_CARDS, None], ids=["kernel_read", "kernel_unreadable"])
async def test_other_cards_under_a_live_rental_report_the_kernels_card_list(context_factory, kernel):
    """The cycle ends here, before the banned-provider step puts the kernel's card list in the specs; the report
    still carries it. An unreadable kernel list is left out, never guessed."""
    ctx = _ctx(context_factory, FakeRedis(), listed=OTHER_CARDS, pods=(4,), pod_gpus=UUIDS)
    views = banned_provider.KernelGpuViews(
        KernelGpuView(uuids=kernel, foreign_mounts=[]), "container", KernelGpuView(uuids=None, foreign_mounts=[]), None
    )

    with patch.object(banned_provider, "kernel_gpu_view_with_source", AsyncMock(return_value=views)):
        result = await GpuLossHoldCheck().run(ctx)

    assert result.event.event == Msg.POD_GPUS_GONE.event and _fatal(result)
    state = result.updates["state"]
    assert state.specs.get("kernel_gpu_uuids") == kernel
    assert state.kernel_gpu_uuids_read_attempted is True  # the banned-provider step will not read it again


@pytest.mark.asyncio
@pytest.mark.parametrize("seconds_left", [0.05, 0.0], ids=["read_outruns_the_budget", "no_time_left"])
async def test_a_kernel_read_that_would_outrun_the_deadline_is_cut_and_the_hold_is_still_reported(
    context_factory, seconds_left
):
    """A slow kernel read near the task deadline must not let the cycle be cancelled before the hold and reset are
    reported: the read gets only the time left after the reserve, and the report goes out without the list."""
    ctx = _ctx(context_factory, FakeRedis(), listed=OTHER_CARDS, pods=(4,), pod_gpus=UUIDS)

    async def hangs(_ctx):
        await asyncio.sleep(60)

    left = gpu_loss_hold.KERNEL_READ_RESERVE_SECONDS + seconds_left
    with (
        patch.object(banned_provider, "kernel_gpu_view_with_source", hangs),
        patch.object(gpu_loss_hold, "task_seconds_left", lambda _ctx: left),
    ):
        result = await asyncio.wait_for(GpuLossHoldCheck().run(ctx), timeout=5)

    assert result.event.event == Msg.POD_GPUS_GONE.event and _fatal(result)
    assert result.updates["clear_verified_job_info"] is True  # the reset is still reported
    assert "kernel_gpu_uuids" not in result.updates["state"].specs


@pytest.mark.asyncio
async def test_a_pod_left_on_the_old_cards_asks_for_a_recheck_once_instead_of_waiting_a_cycle(context_factory):
    """DAH-6137 (d1a7498a, 10 Nov): the backend recreated the pod on the new cards seconds after this cycle failed,
    and the node waited 15 min for the next one. Ask the express lane to check it again, once per window."""
    redis = FakeRedis()

    with patch.object(gpu_loss_hold.settings, "DRY_RUN", False):
        first = await _cycle(context_factory, redis, listed=OTHER_CARDS, pods=(4,), pod_gpus=UUIDS)
        again = await _cycle(context_factory, redis, listed=OTHER_CARDS, pods=(4,), pod_gpus=UUIDS)

    assert first.event.event == again.event.event == Msg.POD_GPUS_GONE.event
    assert redis.recheck_requests == [default_executor().uuid]
    [record] = redis.hashes[OPEN_CHECK_REQUESTS_HASH].values()
    assert json.loads(record)["reason"] == "pod_gpus_replaced"


@pytest.mark.asyncio
async def test_a_dry_run_asks_for_no_recheck(context_factory):
    redis = FakeRedis()

    with patch.object(gpu_loss_hold.settings, "DRY_RUN", True):
        await _cycle(context_factory, redis, listed=OTHER_CARDS, pods=(4,), pod_gpus=UUIDS)

    assert redis.recheck_requests == []


HELD_BY_A_DROPOUT = {
    "held": True, "since": "2026-10-29T10:28:46+00:00", "last_seen": "2026-10-29T10:28:46+00:00", "replaced": False,
}


@pytest.mark.asyncio
@pytest.mark.parametrize("pods", [pytest.param((), id="idle"), pytest.param((4,), id="rented-pod-recreated")])
async def test_a_dropout_hold_ends_when_the_node_is_back_with_a_full_set_of_other_cards(context_factory, pods):
    """A hold an earlier dropout left must not keep a node back with a full new set hidden for the whole rental."""
    redis = FakeRedis()
    ctx = _ctx(context_factory, redis, listed=OTHER_CARDS, pods=pods)
    redis.store[gpu_loss_hold._key(ctx)] = json.dumps(HELD_BY_A_DROPOUT)

    result = await GpuLossHoldCheck().run(ctx)

    assert result.passed and not _hidden(result) and gpu_loss_hold._key(ctx) not in redis.store
    fingerprint = await GpuFingerprintCheck().run(ctx)
    assert fingerprint.passed and fingerprint.updates == MOVED_TO_OTHER_CARDS


PARTLY_SWAPPED = UUIDS[:3] + OTHER_CARDS[:1]


@pytest.mark.asyncio
async def test_a_dropout_hold_on_a_node_back_with_a_partial_swap_still_owes_the_load_test(context_factory):
    """Regression (review of #1956): a partial swap at equal count cleared the hold without the load-test marker."""
    redis = FakeRedis()
    rented = _ctx(context_factory, redis, listed=PARTLY_SWAPPED, pods=(4,))
    redis.store[gpu_loss_hold._key(rented)] = json.dumps(HELD_BY_A_DROPOUT)

    # under a rental the test cannot run: the node stays hidden (not fatal) and the hold keeps the obligation
    result = await GpuLossHoldCheck().run(rented)
    assert not result.passed and not _fatal(result) and _hidden(result)
    assert gpu_loss_hold._key(rented) in redis.store and RECHECK_KEY not in redis.store

    # the first idle cycle (re-anchored or not) ends the hold and owes the load test
    for anchor in (UUIDS, PARTLY_SWAPPED):
        redis.store[gpu_loss_hold._key(rented)] = json.dumps(HELD_BY_A_DROPOUT)
        redis.store.pop(RECHECK_KEY, None)
        result = await _cycle(context_factory, redis, listed=PARTLY_SWAPPED, anchor=anchor, pods=())
        assert result.passed and result.event.reason_code == Msg.CLEAN_AGAIN.reason
        assert gpu_loss_hold._key(rented) not in redis.store
        assert json.loads(redis.store[RECHECK_KEY])["source"] == "gpu_loss_hold"


@pytest.mark.asyncio
async def test_a_pod_on_the_old_cards_keeps_the_node_back_and_drops_the_dropout_hold(context_factory):
    redis = FakeRedis()
    ctx = _ctx(context_factory, redis, listed=OTHER_CARDS, pods=(4,), pod_gpus=UUIDS)
    redis.store[gpu_loss_hold._key(ctx)] = json.dumps(HELD_BY_A_DROPOUT)

    result = await GpuLossHoldCheck().run(ctx)

    assert not result.passed and _fatal(result) and _hidden(result)
    assert gpu_loss_hold._key(ctx) not in redis.store
    # the pod recreated on the new cards: the next cycle passes and re-anchors
    cured = _ctx(context_factory, redis, listed=OTHER_CARDS, pods=(4,))
    assert (await GpuLossHoldCheck().run(cured)).passed
    assert (await GpuFingerprintCheck().run(cured)).updates == MOVED_TO_OTHER_CARDS


@pytest.mark.asyncio
async def test_a_pod_that_cannot_be_read_after_a_set_change_gives_no_verdict_not_gpu_lost(context_factory):
    """DAH-6546: right after the backend moved a pod to the new cards its container could not be read, and the
    check reported GPU_LOST with no missing GPU. Unread is no verdict: the run stops (nothing re-anchors past a pod
    that may still be on the old cards), is checked again soon, and never reads as a lost GPU."""
    redis = FakeRedis()
    ctx = _ctx(context_factory, redis, listed=OTHER_CARDS, pods=(4,))
    ctx.ssh.gpus = None  # the SSH read fails

    with patch.object(gpu_loss_hold.settings, "DRY_RUN", False):
        unread = await GpuLossHoldCheck().run(ctx)

    assert not unread.passed and _fatal(unread) and not _hidden(unread)
    assert unread.event.reason_code == Msg.POD_UNREAD.reason == "GPU_LOST_POD_UNREAD"
    seen = unread.event.what_we_saw
    assert seen["pods_unread"] == ["container_pod1"] and seen["missing_uuids"] == [] and seen["inspect_error"] == "ssh lost"
    assert redis.recheck_requests == [default_executor().uuid]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stderr",
    ["Error: No such object: container_pod1\n", "error: no such object: container_pod1\n"],  # Docker 29 is lowercase
)
async def test_a_container_docker_no_longer_has_does_not_pin_the_node_at_zero(context_factory, stderr):
    """9 Dec: a REBOOT_FAILED pod whose container is gone failed every cycle on GPU_LOST_POD_UNREAD, and its node
    scored 0 for hours. A gone container holds no GPU: the node re-anchors, and the pod is reported absent."""
    redis = FakeRedis()
    ctx = _ctx(context_factory, redis, listed=OTHER_CARDS, pods=(4,))

    async def run(cmd, timeout=None):
        return SimpleNamespace(stdout="", exit_status=1, stderr=stderr)

    ctx.ssh.run = run

    with patch.object(gpu_loss_hold.settings, "DRY_RUN", False):
        result = await GpuLossHoldCheck().run(ctx)

    assert result.passed and result.event.event == Msg.OK.event
    assert [(s.pod_id, s.container_state) for s in result.updates["state"].pod_states] == [
        (_pod(1, 4).pod_id, ContainerState.ABSENT)
    ]
    assert redis.recheck_requests == []
    assert (await GpuFingerprintCheck().run(ctx)).updates == MOVED_TO_OTHER_CARDS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "expected"),
    [("exited", ContainerState.EXITED), ("dead", ContainerState.EXITED), ("running", ContainerState.RUNNING)],
)
async def test_a_pod_left_on_the_old_cards_reports_its_container_state(context_factory, status, expected):
    """DAH-7308: the reboot onto the new cards failed and the cycle stops here before the rented-pod
    check, so no container state reached the backend and its REBOOT_FAILED retry (which needs a fresh exited or
    absent reading) never came due. The docker read this check already makes reports it."""
    ctx = _ctx(context_factory, FakeRedis(), listed=OTHER_CARDS, pods=(4,), pod_gpus=UUIDS)
    ctx.ssh.status = status

    result = await GpuLossHoldCheck().run(ctx)

    assert result.event.event == Msg.POD_GPUS_GONE.event
    assert [(s.pod_id, s.container_state) for s in result.updates["state"].pod_states] == [
        (_pod(1, 4).pod_id, expected)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stderr",
    ["Error: No such object: container_pod1\n", "error: no such object: container_pod1\n"],  # Docker 29 is lowercase
)
async def test_a_pod_whose_container_docker_no_longer_has_reports_it_absent(context_factory, stderr):
    ctx = _ctx(context_factory, FakeRedis(), listed=OTHER_CARDS, pods=(4,))

    async def run(cmd, timeout=None):
        return SimpleNamespace(stdout="", exit_status=1, stderr=stderr)

    ctx.ssh.run = run

    result = await GpuLossHoldCheck().run(ctx)

    assert result.passed
    assert [s.container_state for s in result.updates["state"].pod_states] == [ContainerState.ABSENT]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stderr", ["Error: No such object: container_pod10\n", "error: no such object: container_pod10\n"]
)
async def test_a_missing_object_line_about_another_container_is_no_absent_reading(context_factory, stderr):
    """lio#2704 review: "container_pod10" is missing, not "container_pod1"; a prefix match reported the wrong pod
    absent, and an absent reading is what the REBOOT_FAILED retry reboots on."""
    ctx = _ctx(context_factory, FakeRedis(), listed=OTHER_CARDS, pods=(4,))

    async def run(cmd, timeout=None):
        return SimpleNamespace(stdout="", exit_status=1, stderr=stderr)

    ctx.ssh.run = run

    result = await GpuLossHoldCheck().run(ctx)

    states = result.updates["state"].pod_states if "state" in result.updates else []
    assert ContainerState.ABSENT not in [s.container_state for s in states]


@pytest.mark.asyncio
async def test_a_pod_the_ssh_read_missed_reports_no_container_state(context_factory):
    ctx = _ctx(context_factory, FakeRedis(), listed=OTHER_CARDS, pods=(4,))
    ctx.ssh.gpus = None

    result = await GpuLossHoldCheck().run(ctx)

    assert "state" not in result.updates


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["paused", "restarting", "removing"])
async def test_a_paused_or_restarting_pod_is_no_exited_reading(context_factory, status):
    """lio#2524 review: a paused or restarting container is not down, so it must not reach the backend as exited
    (that is the reading the REBOOT_FAILED retry reboots on). Nothing is reported for it."""
    ctx = _ctx(context_factory, FakeRedis(), listed=OTHER_CARDS, pods=(4,), pod_gpus=UUIDS)
    ctx.ssh.status = status

    result = await GpuLossHoldCheck().run(ctx)

    assert result.event.event == Msg.POD_GPUS_GONE.event
    assert not result.updates["state"].pod_states  # the cycle's state carries the kernel list, no pod reading


@pytest.mark.asyncio
async def test_a_pod_on_the_old_cards_is_gpu_lost_even_when_another_pods_container_is_unread(context_factory):
    ctx = _ctx(context_factory, FakeRedis(), listed=OTHER_CARDS, pods=(4,), pod_gpus=UUIDS)
    ctx.ssh.names = ["container_pod1"]  # a second pod's container is not in docker's answer
    second = _pod(2, 0)
    ctx.state.rented_data.executors[ctx.executor.uuid].pods.append(second)

    result = await GpuLossHoldCheck().run(ctx)

    assert result.event.event == Msg.POD_GPUS_GONE.event and _hidden(result)
    assert result.event.what_we_saw["missing_uuids"] == sorted(UUIDS)
    assert result.event.what_we_saw["pods_unread"] == ["container_pod2"]


@pytest.mark.asyncio
async def test_a_pod_given_every_gpu_is_served_by_the_new_cards(context_factory):
    ctx = _ctx(context_factory, FakeRedis(), listed=OTHER_CARDS, pods=(4,))
    all_gpus = [{"Driver": "nvidia", "Count": -1, "Capabilities": [["gpu"]]}]

    async def run(cmd, timeout=None):
        return SimpleNamespace(stdout=f'"/container_pod1" "running" {json.dumps(all_gpus)}\n')

    ctx.ssh.run = run

    assert (await GpuLossHoldCheck().run(ctx)).passed


class _DroppingDockerHost(_DockerHost):
    def __init__(self, closed: bool):
        super().__init__(DUPLICATED["listed"], ["container_pod1"])
        self.closed = closed

    def is_closed(self) -> bool:
        return self.closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cycles_before", "dropped", "replays", "hidden"),
    [
        (0, False, False, False),
        (0, True, False, False),
        (1, False, False, True),
        (1, True, False, True),
        # were it replayed, one observation would read its own new mark and hide the node a cycle early
        (0, True, True, True),
    ],
)
async def test_one_cycle_advances_the_weak_evidence_count_at_most_once(
    context_factory, monkeypatch, cycles_before, dropped, replays, hidden
):
    # review r4481978335: a session that drops during the mark write must not count the scrape twice
    redis = FakeRedis()
    for _ in range(cycles_before):
        await _cycle(context_factory, redis, **DUPLICATED)
    ctx = _ctx(context_factory, redis, **DUPLICATED).model_copy(update={"ssh": _DroppingDockerHost(dropped)})
    if replays:  # the real check says False
        monkeypatch.setattr(GpuLossHoldCheck, "replays_after_session_drop", True)

    async def reconnect():
        return _DroppingDockerHost(False)

    ok, events, _ = await Pipeline([GpuLossHoldCheck()], _ListSink(), reconnect=reconnect).run(ctx)

    assert any(e.reason_code == AvailabilityErrorCode.GPU_LOST for e in availability_errors(events)) is hidden
    if not hidden:
        assert ok and events[-1].reason_code == Msg.PENDING.reason


# --- the pod is moved onto the new cards only when the GPU identity check would accept them -----------------------


NEW_CARDS = [f"GPU-d0d{i}e5a1-4b2c-4d3e-8f4a-5b6c7d8e9f0{i}" for i in range(4)]
FILLER = "GPU-11111111-1111-1111-1111-111111111111"


class _AttestingDockerHost(_DockerHost):
    """The docker host above, also answering the GPU identity check's NVML read with these card rows."""

    def __init__(self, gpus, names, rows):
        super().__init__(gpus, names, rows=rows)


def _swapped(context_factory, redis, listed, serials=None):
    ctx = _ctx(context_factory, redis, listed=listed, pods=(4,), pod_gpus=UUIDS)
    rows = [{"uuid": u, "cert_rc": 3, "serial": s, "pci": None} for u, s in zip(listed, serials or [None] * 4)]
    return ctx.model_copy(update={"ssh": _AttestingDockerHost(UUIDS, ["container_pod1"], rows)})


def _withheld(result, fault="cards_withheld") -> bool:
    # the run ends on the withheld reason (a partial report); the pod's lost cards ride along as GPU_LOST
    return (
        result.event.reason_code == Msg.CARDS_WITHHELD.reason
        and result.event.what_we_saw["faults"] == [fault]
        and [event.reason_code for event in result.extra_events] == [AvailabilityErrorCode.GPU_LOST]
        and _fatal(result)
        and not result.passed
        and "clear_verified_job_info" not in result.updates
    )


@pytest.mark.asyncio
async def test_a_placeholder_set_under_a_pod_is_withheld_not_pod_gpus_gone(context_factory):
    result = await GpuLossHoldCheck().run(_swapped(context_factory, FakeRedis(), [*NEW_CARDS[:3], FILLER]))
    assert _withheld(result)
    assert result.event.event != Msg.POD_GPUS_GONE.event and not _hidden(result)
    # the pod's lost cards still carry GPU_LOST, so the backend never recreates the pod on them; no pod move rides on it
    (loss,) = availability_errors([*result.extra_events, result.event])
    assert loss.reason_code == AvailabilityErrorCode.GPU_LOST
    assert loss.what_we_saw["missing_uuids"] == result.event.what_we_saw["missing_uuids"]
    assert "pod_gpus_gone" not in loss.what_we_saw["faults"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "listed,serials,kept",
    [
        pytest.param([*NEW_CARDS[:3], FILLER], None, True, id="withheld-keeps-the-hold"),
        pytest.param(NEW_CARDS, [f"165000000030{i}" for i in range(4)], False, id="accepted-ends-the-hold"),
    ],
)
async def test_a_dropout_hold_ends_only_when_the_replacement_under_a_pod_is_accepted(
    context_factory, listed, serials, kept
):
    """F-59: a refused replacement must not erase the hold that makes the returning cards pass a load test."""
    redis = FakeRedis()
    ctx = _swapped(context_factory, redis, listed, serials)
    redis.store[gpu_loss_hold._key(ctx)] = json.dumps(HELD_BY_A_DROPOUT)

    result = await GpuLossHoldCheck().run(ctx)

    assert _withheld(result) is kept
    assert (gpu_loss_hold._key(ctx) in redis.store) is kept


@pytest.mark.asyncio
async def test_a_pod_move_is_not_published_on_a_clearance_lost_during_the_kernel_read(context_factory):
    """F-108: the clearance the move rides on is re-confirmed after the bounded kernel read, right before publishing."""
    ctx = _swapped(context_factory, FakeRedis(), NEW_CARDS, [f"165000000030{i}" for i in range(4)])
    verdicts = AsyncMock(side_effect=[None, "identity_unread"])
    with patch.object(gpu_loss_hold, "new_cards_withheld", verdicts):
        result = await GpuLossHoldCheck().run(ctx)
    assert _withheld(result, "identity_unread")
    assert result.event.event != Msg.POD_GPUS_GONE.event


@pytest.mark.asyncio
@pytest.mark.parametrize("fault,kept", [("cards_withheld", True), ("identity_unread", True), (None, False)])
async def test_a_dropout_hold_on_an_idle_node_ends_only_when_the_replacement_is_accepted(context_factory, fault, kept):
    """F-123: with no pod, a full set of other cards ends the dropout hold only once it cleared the identity check."""
    redis = FakeRedis()
    ctx = _ctx(context_factory, redis, listed=NEW_CARDS, pods=())
    redis.store[gpu_loss_hold._key(ctx)] = json.dumps(HELD_BY_A_DROPOUT)
    with patch.object(gpu_loss_hold, "new_cards_withheld", AsyncMock(return_value=fault)):
        result = await GpuLossHoldCheck().run(ctx)
    assert (gpu_loss_hold._key(ctx) in redis.store) is kept
    # a kept hold reports GPU_LOST, so the backend keeps the node off the rental list while it stands
    assert (result.event.event == Msg.LOST.event) is kept and result.passed is not kept


@pytest.mark.asyncio
async def test_a_clean_vm_restart_set_under_a_pod_is_still_pod_gpus_gone(context_factory):
    result = await GpuLossHoldCheck().run(
        _swapped(context_factory, FakeRedis(), NEW_CARDS, [f"165000000030{i}" for i in range(4)])
    )
    assert result.event.event == Msg.POD_GPUS_GONE.event and result.event.what_we_saw["faults"] == ["pod_gpus_gone"]


@pytest.mark.asyncio
async def test_a_card_whose_serial_is_known_under_another_uuid_is_withheld_under_enforcement(context_factory):
    redis = FakeRedis()
    await redis.set("gpu_identity:serial:1650000000042", UUIDS[0])
    serials = [f"165000000030{i}" for i in range(3)] + ["1650000000042"]
    # a serial is NVML data: it withholds only under enforcement, as any finding
    with patch.object(gpu_loss_hold.settings, "GPU_ATTESTATION_IDENTITY_ENFORCEMENT_ENABLED", True):
        assert _withheld(await GpuLossHoldCheck().run(_swapped(context_factory, redis, NEW_CARDS, serials)))


@pytest.mark.asyncio
async def test_blank_serials_never_withhold_a_set(context_factory):
    redis = FakeRedis()
    await redis.set("gpu_identity:serial:[N/A]", UUIDS[0])
    result = await GpuLossHoldCheck().run(_swapped(context_factory, redis, NEW_CARDS, ["[N/A]", "n/a", "", " N/A "]))
    assert result.event.event == Msg.POD_GPUS_GONE.event


@pytest.mark.asyncio
async def test_a_withheld_cycle_keeps_nothing_once_redis_reads_again(context_factory):
    redis = FakeRedis()
    mget = redis.mget

    async def down(keys):
        raise ConnectionError("redis down")

    redis.mget = down
    first = await GpuLossHoldCheck().run(_swapped(context_factory, redis, NEW_CARDS))
    assert _withheld(first, "identity_unread")
    redis.mget = mget
    again = await GpuLossHoldCheck().run(_swapped(context_factory, redis, NEW_CARDS))
    assert again.event.event == Msg.POD_GPUS_GONE.event and again.event.what_we_saw["faults"] == ["pod_gpus_gone"]


@pytest.mark.asyncio
async def test_a_node_whose_anchor_another_record_is_indexed_for_still_reports_pod_gpus_gone(context_factory):
    import time

    # the index build gave this node's anchored cards to another record that anchors them too
    redis = FakeRedis()
    redis.store["gpu_anchor:holders_built"] = "1"
    for key in {*UUIDS, *(u.lower() for u in UUIDS)}:  # the listed and the lower-case spelling
        await redis.set(f"gpu_anchor:holder:{key}", "other-hotkey:executor-999")
    await redis.hset("verified_job_counts", "other-hotkey:executor-999", json.dumps({"uuids": ",".join(UUIDS)}))
    await redis.set("gpu_identity:pass:other-hotkey:executor-999", str(time.time()))
    own = f"miner-hotkey:{default_executor().uuid}"
    await redis.hset("verified_job_counts", own, json.dumps({"uuids": ",".join(UUIDS)}))
    # the new set keeps one of the node's own anchored cards
    listed = [*NEW_CARDS[:3], UUIDS[0]]
    result = await GpuLossHoldCheck().run(
        _swapped(context_factory, redis, listed, [f"165000000030{i}" for i in range(4)])
    )
    assert result.event.event == Msg.POD_GPUS_GONE.event and result.event.what_we_saw["faults"] == ["pod_gpus_gone"]


@pytest.mark.asyncio
async def test_the_new_cards_are_judged_once_per_cycle_across_the_drop_report_and_the_loss_hold(context_factory):
    from neurons.validators.src.services.task.checks.rented_gpu_drop import RentedGpuDropCheck

    ctx = _swapped(context_factory, FakeRedis(), NEW_CARDS, [f"165000000030{i}" for i in range(4)])
    reads = []
    run = ctx.ssh.run

    async def counted(cmd, timeout=None):
        if "--gpu-attest--" in cmd:
            reads.append(cmd)
        return await run(cmd, timeout=timeout)

    ctx.ssh.run = counted
    await RentedGpuDropCheck().run(ctx)
    assert len(reads) == 1  # the drop report judged the set
    result = await GpuLossHoldCheck().run(ctx.model_copy(update={"gpu_reanchor": False}))
    assert result.event.event == Msg.POD_GPUS_GONE.event
    assert len(reads) == 1


@pytest.mark.asyncio
async def test_an_unread_record_and_a_refusal_report_different_faults(context_factory):
    refused = await GpuLossHoldCheck().run(_swapped(context_factory, FakeRedis(), [*NEW_CARDS[:3], FILLER]))
    unread = await GpuLossHoldCheck().run(_swapped(context_factory, FakeRedis(failing=True), NEW_CARDS))
    assert _withheld(refused, "cards_withheld") and _withheld(unread, "identity_unread")


@pytest.mark.asyncio
async def test_a_withheld_cycle_keeps_the_stored_restrictions_it_never_rechecked(context_factory):
    from neurons.validators.src.services.task.availability import (
        is_partial_report,
        list_after_report,
        run_availability_errors,
    )

    result = await GpuLossHoldCheck().run(_swapped(context_factory, FakeRedis(), [*NEW_CARDS[:3], FILLER]))
    assert _withheld(result)
    # the pipeline emits the extra events first, so the run's last event is the withheld one: a partial report
    sent = run_availability_errors(False, [*result.extra_events, result.event])
    assert [entry["reason_code"] for entry in sent] == [AvailabilityErrorCode.GPU_LOST]
    partial = is_partial_report(SimpleNamespace(validation_event=result.event, scored_at=None))
    assert partial
    # a restriction stored by an earlier cycle (a GPU details mismatch) stays: this run stopped before rechecking it
    stored = {"reason_code": "GPU_DETAILS_MISMATCH"}
    assert stored in list_after_report(sent, [stored], partial)


@pytest.mark.asyncio
async def test_a_withheld_cycle_still_reports_a_fresh_completion_finding(context_factory):
    from neurons.validators.src.services.task.availability import run_availability_errors
    from neurons.validators.src.services.task.messages import RentalEgressGuardMessages, render_message
    from neurons.validators.src.services.task.pipeline import CheckResult
    from tests.helpers import make_context

    class _Withheld:
        check_id, fatal = "gpu.validate.loss_hold", True

        async def run(self, ctx):
            return CheckResult(passed=False, fatal=True, event=render_message(Msg.CARDS_WITHHELD, ctx=ctx, check_id=self.check_id))

    class _EgressMissing:
        check_id, fatal, on_completion = "executor.rental_egress_guard", False, True

        async def run(self, ctx):
            return CheckResult(passed=True, event=render_message(RentalEgressGuardMessages.MISSING, ctx=ctx, check_id=self.check_id))

    ok, events, _ = await Pipeline([_Withheld(), _EgressMissing()], _ListSink()).run(make_context())
    assert not ok and events[-1].reason_code == "GPU_LOST_CARDS_WITHHELD"
    # a partial report replaces only the codes it carries: the egress finding goes with it, the stored rest stays
    sent = run_availability_errors(ok, events)
    assert "RENTAL_EGRESS_RULES_MISSING" in [entry["reason_code"] for entry in sent or []]


@pytest.mark.asyncio
async def test_a_set_not_judged_before_the_task_deadline_is_withheld_not_cancelled(context_factory):
    import time

    ctx = _swapped(context_factory, FakeRedis(), NEW_CARDS, [f"165000000030{i}" for i in range(4)])
    # the cycle is about to reach the task's deadline: no time left to judge the new cards
    ctx = ctx.model_copy(update={"deadline_monotonic": time.monotonic() + 5})
    assert _withheld(await GpuLossHoldCheck().run(ctx), "identity_unread")


@pytest.mark.asyncio
async def test_a_judgement_that_would_eat_the_pod_moves_own_kernel_read_reserve_is_withheld(context_factory):
    import asyncio
    import time

    ctx = _swapped(context_factory, FakeRedis(), NEW_CARDS, [f"165000000030{i}" for i in range(4)])
    run = ctx.ssh.run

    async def hangs(cmd, timeout=None):
        if "--gpu-attest--" in cmd:
            await asyncio.sleep(3600)
        return await run(cmd, timeout=timeout)

    ctx.ssh.run = hangs
    # just past the reserve kept for the pod move's own kernel read and the report
    ctx = ctx.model_copy(update={"deadline_monotonic": time.monotonic() + 61})
    started = time.monotonic()
    assert _withheld(await GpuLossHoldCheck().run(ctx), "identity_unread")
    assert time.monotonic() - started < 5
