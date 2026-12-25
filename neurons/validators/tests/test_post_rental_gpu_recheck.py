"""POST_RENTAL_GPU_RECHECK (DAH-4482): a node flagged during a rental proves every card before it re-lists."""

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from neurons.validators.src.protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from neurons.validators.src.services.matrix_validation_service import (
    ALL_CARDS_FAILED_ERROR_PREFIX,
    AllCardsProbe,
    ValidationResult,
)
from neurons.validators.src.services.redis_service import PENDING_RENTER_CREATE
from neurons.validators.src.services.task.checks import (
    CapabilityCheck,
    GpuFaultProbeCheck,
    GpuLossLoadCheck,
    GpuModelValidCheck,
    PinnedMemoryProbeCheck,
    PostRentalGpuRecheckCheck,
    RentedSinceStartCheck,
    ScoreCheck,
    TenantEnforcementCheck,
)
from neurons.validators.src.services.task.checks import gpu_fault_probe as probe_module
from neurons.validators.src.services.task.checks import post_rental_gpu_recheck as module
from neurons.validators.src.services.task.checks.capability import judge_gpu_model
from neurons.validators.src.services.task.checks.gpu_memory_health import GpuMemoryHealthCheck
from neurons.validators.src.services.task.checks.gpu_model_truth import work_proof_failed
from neurons.validators.src.services.task.messages import GpuFaultProbeMessages as Probe
from neurons.validators.src.services.task.messages import PostRentalGpuRecheckMessages as Msg
from neurons.validators.src.services.task.pipeline import ParallelStage
from neurons.validators.src.services.task.pipeline_factory import PipelineFactory

from tests.helpers import build_context_config, build_services, build_state, default_executor
from tests.test_gpu_fault_probe_check import FakeRunner, probe_stdout
from tests.test_gpu_memory_health_check import FLAGS, _live_rental, _report
from tests.test_pinned_memory_probe_check import probe_stdout as pinned_probe_stdout

KEY = module.marker_key("miner-hotkey", default_executor().uuid)
MARKER = {"at": "2026-10-15T00:00:00+00:00", "source": "gpu.validate.memory_health", "flags": []}
LOSS_MARKER = {**MARKER, "source": module.SOURCE_GPU_LOSS_HOLD}
LOAD_DONE = {"load_seconds": module.GPU_LOSS_LOAD_SECONDS}


@pytest.fixture(autouse=True)
def _enforced(monkeypatch):
    monkeypatch.setattr(module.settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", True)
    monkeypatch.setattr(module.settings, "GPU_LOSS_LOAD_ENFORCE_ENABLED", True)


class FakeValidation:
    def __init__(self, all_cards=None):
        self.all_cards = all_cards
        self.calls = 0

    async def probe_all_claimed_cards(self, ssh_client, executor_info, default_extra, machine_spec):
        self.calls += 1
        return self.all_cards


def _all_cards(*reasons, over_wall_clock=False, connection_closed=False):
    per_card = [{"card_index": i, "ok": not r, "reason": r} for i, r in enumerate(reasons)]
    passed = not any(reasons) and not over_wall_clock
    return AllCardsProbe(
        passed=passed,
        failure_reason="" if passed else "1/2 card(s) failed device work-proof",
        elapsed_seconds=1.0,
        over_wall_clock=over_wall_clock,
        per_card=per_card,
        connection_closed=connection_closed,
    )


def _idle_ctx(context_factory, runner, validation, *, marker=MARKER, gpu_count=2, specs=None):
    services = build_services(validation=validation)
    if marker is not None:
        services.redis.store[KEY] = json.dumps(marker)
    return context_factory(
        services=services,
        config=build_context_config(),
        state=build_state(specs=specs or {"gpu": {"count": gpu_count}}),
        runner=runner,
    )


# --- the marker, set on a rented cycle ----------------------------------------------------------------------


def _memory_health_ctx(context_factory, *, rented: bool):
    return context_factory(
        services=build_services(),
        config=build_context_config(),
        state=build_state(
            specs={"gpu": {"count": 8}}, rented_data=_live_rental() if rented else None
        ),
        runner=FakeRunner(_report("flagged", flags=FLAGS)),
    )


@pytest.mark.asyncio
async def test_a_card_flagged_under_a_live_rental_records_the_marker(context_factory):
    ctx = _memory_health_ctx(context_factory, rented=True)

    result = await GpuMemoryHealthCheck().run(ctx)

    assert result.passed is False and result.fatal is False
    redis = ctx.services.redis
    assert redis.ttl.get(KEY) is None
    marker = json.loads(redis.store[KEY])
    assert marker["source"] == "gpu.validate.memory_health" and marker["at"]
    assert (marker["verdict"], marker["flags"]) == ("flagged", FLAGS)


@pytest.mark.asyncio
async def test_an_idle_flagged_or_a_clean_rented_read_records_nothing(context_factory):
    # idle: the read itself already fails the node every cycle until the card is fixed
    idle = _memory_health_ctx(context_factory, rented=False)
    clean = context_factory(
        services=build_services(),
        config=build_context_config(),
        state=build_state(specs={"gpu": {"count": 8}}, rented_data=_live_rental()),
        runner=FakeRunner(_report("ok")),
    )

    for ctx in (idle, clean):
        await GpuMemoryHealthCheck().run(ctx)
        assert KEY not in ctx.services.redis.store


# --- the recheck, on the next unrented cycle ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_marker_runs_nothing(context_factory):
    runner, validation = FakeRunner(), FakeValidation()

    result = await PostRentalGpuRecheckCheck().run(
        _idle_ctx(context_factory, runner, validation, marker=None)
    )

    assert result.passed and result.event.reason_code == Msg.NO_MARKER.reason
    assert runner.calls == [] and validation.calls == 0


@pytest.mark.asyncio
async def test_on_a_fault_fails_the_node_and_keeps_the_marker(context_factory):
    runner = FakeRunner(probe_stdout("fault", faults=["gpu 1: wrong result in gather"]))
    validation = FakeValidation(_all_cards("", ""))
    ctx = _idle_ctx(context_factory, runner, validation)

    result = await PostRentalGpuRecheckCheck().run(ctx)

    assert result.passed is False and PostRentalGpuRecheckCheck.fatal is True
    assert result.event.reason_code == Msg.FAILED.reason
    assert "gpu 1: wrong result" in result.event.what_we_saw["error"]
    assert validation.calls == 1 and len(runner.calls) == 1
    assert KEY in ctx.services.redis.store
    assert ctx.services.redis.ttl.get(KEY) is None


@pytest.mark.asyncio
async def test_a_failed_recheck_drops_the_ttl_an_older_validator_set(context_factory):
    # DAH-6355: the marker ends only on a pass, so a 3-day TTL left from before must not relist the node unchecked
    runner = FakeRunner(probe_stdout("fault", faults=["gpu 1: wrong result in gather"]))
    ctx = _idle_ctx(context_factory, runner, FakeValidation(_all_cards("", "")))
    ctx.services.redis.ttl[KEY] = 3 * 24 * 3600

    result = await PostRentalGpuRecheckCheck().run(ctx)

    assert result.passed is False
    assert KEY in ctx.services.redis.store
    assert ctx.services.redis.ttl.get(KEY) is None


@pytest.mark.asyncio
async def test_on_a_failed_all_cards_matmul_fails_the_node(context_factory):
    runner = FakeRunner(probe_stdout("ok"))
    validation = FakeValidation(_all_cards("", "exit_status=1"))
    ctx = _idle_ctx(context_factory, runner, validation)

    result = await PostRentalGpuRecheckCheck().run(ctx)

    assert result.passed is False and result.event.reason_code == Msg.FAILED.reason
    assert "1/2 card(s)" in result.event.what_we_saw["error"]
    assert KEY in ctx.services.redis.store


@pytest.mark.asyncio
async def test_on_a_pass_clears_the_marker(context_factory, caplog):
    runner = FakeRunner(probe_stdout("ok"))
    validation = FakeValidation(_all_cards("", ""))
    ctx = _idle_ctx(context_factory, runner, validation)

    with caplog.at_level("INFO", logger=module.__name__):
        result = await PostRentalGpuRecheckCheck().run(ctx)

    assert result.passed and result.event.reason_code == Msg.PASSED.reason
    assert KEY not in ctx.services.redis.store
    assert any(r.getMessage() == "POST_RENTAL_GPU_RECHECK_PASSED" for r in caplog.records)


@pytest.mark.asyncio
async def test_on_a_probe_without_a_verdict_keeps_the_marker_and_skips_the_streak(context_factory):
    runner = FakeRunner("python: not found", exit_code=127)
    ctx = _idle_ctx(context_factory, runner, FakeValidation())
    probe_module._unknown_streak.clear()

    result = await PostRentalGpuRecheckCheck().run(ctx)

    assert result.passed and result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert KEY in ctx.services.redis.store
    assert ctx.services.redis.ttl.get(KEY) is None
    # the pipeline's own probe already counted this cycle
    assert probe_module._unknown_streak == {}


@pytest.mark.parametrize(("gpu_count", "cleared"), [(2, False), (1, True)])
@pytest.mark.asyncio
async def test_no_all_cards_matmul_is_inconclusive_on_a_multi_card_node(
    context_factory, gpu_count, cleared
):
    runner = FakeRunner(probe_stdout("ok"))
    ctx = _idle_ctx(context_factory, runner, FakeValidation(None), gpu_count=gpu_count)

    result = await PostRentalGpuRecheckCheck().run(ctx)

    assert result.passed
    assert result.event.reason_code == (Msg.PASSED if cleared else Msg.INCONCLUSIVE).reason
    assert (KEY in ctx.services.redis.store) is not cleared


@pytest.mark.parametrize(
    "all_cards",
    [
        # the connection to the whole node was lost: every card's run raised an SSH error
        _all_cards("ssh_error: connection lost", "ssh_error: connection lost"),
        # the connection closed after card 0 answered (arhangel66 review 6054371012)
        _all_cards("", "ssh_error: connection lost", connection_closed=True),
        # the connection was aborted while card 1 ran: asyncssh ends that run with no exit status (review 6055346146)
        _all_cards("", "exit_status=None", connection_closed=True),
        _all_cards("", "", over_wall_clock=True),
        # review (17 Nov): a multi-card claim the probe could not run (no card details or size, our own cipher
        # failed) ran no card, so it says nothing about them: inconclusive as before
        AllCardsProbe(
            passed=False,
            failure_reason="not probed: no card details",
            elapsed_seconds=0.0,
            over_wall_clock=False,
            per_card=[],
        ),
    ],
)
@pytest.mark.asyncio
async def test_an_all_cards_matmul_lost_to_ssh_or_time_is_inconclusive(context_factory, all_cards):
    ctx = _idle_ctx(context_factory, FakeRunner(probe_stdout("ok")), FakeValidation(all_cards))

    result = await PostRentalGpuRecheckCheck().run(ctx)

    assert result.passed and result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert ctx.services.redis.ttl.get(KEY) is None


@pytest.mark.asyncio
async def test_a_card_that_times_out_again_on_the_retry_fails_the_recheck(context_factory):
    # lio#2305: the probe retries a run with a timeout once; a card that times out again is a verdict here
    all_cards = _all_cards("", "timeout_after_retry")
    ctx = _idle_ctx(context_factory, FakeRunner(probe_stdout("ok")), FakeValidation(all_cards))

    result = await PostRentalGpuRecheckCheck().run(ctx)

    assert result.passed is False and result.event.reason_code == Msg.FAILED.reason
    assert KEY in ctx.services.redis.store


@pytest.mark.parametrize(
    "all_cards",
    [
        # a run that ended without an exit status on a live connection: the channel answered, so it is the card's verdict
        _all_cards("exit_status=None", "exit_status=None"),
        # one card's channel failed while the other answered: not a lost connection to the node
        _all_cards("ssh_error: channel closed", ""),
        _all_cards("ssh_error: channel closed", "timeout_after_retry"),
    ],
)
@pytest.mark.asyncio
async def test_a_run_without_a_status_or_one_lost_channel_fails_the_recheck(context_factory, all_cards):
    ctx = _idle_ctx(context_factory, FakeRunner(probe_stdout("ok")), FakeValidation(all_cards))

    result = await PostRentalGpuRecheckCheck().run(ctx)

    assert result.passed is False and result.event.reason_code == Msg.FAILED.reason
    assert KEY in ctx.services.redis.store


@pytest.mark.parametrize(("assigned", "inconclusive"), [([0], True), ([1], False)], ids=["on-that-card", "on-another"])
@pytest.mark.asyncio
async def test_a_card_our_own_workload_holds_now_gives_no_verdict(context_factory, assigned, inconclusive):
    # review of lio#2440: the backend assigned a Lium workload to GPU 0 during the run and GPU 0 timed out. As in
    # CapabilityCheck, that card is not the node's to give this cycle; a workload on another card says nothing about it
    specs = {"gpu": {"count": 2, "details": [{"uuid": "GPU-0"}, {"uuid": "GPU-1"}]}}
    ctx = _idle_ctx(
        context_factory, FakeRunner(probe_stdout("ok")), FakeValidation(_all_cards("timeout", "")), specs=specs
    )
    ctx.services.backend.get_rented_executors_now.return_value = RentedExecutorsResponse(
        executors={},
        all_filler_containers_by_executor={ctx.executor.uuid: ["filler_e741"]},
        filler_gpu_uuids_by_executor={ctx.executor.uuid: [f"GPU-{i}" for i in assigned]},
    )

    result = await PostRentalGpuRecheckCheck().run(ctx)

    expected = Msg.INCONCLUSIVE.reason if inconclusive else Msg.FAILED.reason
    assert (result.passed, result.event.reason_code) == (inconclusive, expected)
    assert KEY in ctx.services.redis.store


@pytest.mark.parametrize("cut", ["exit_status=None", "ssh_error: channel closed"])
@pytest.mark.asyncio
async def test_a_channel_cut_on_a_live_connection_fails_even_on_a_card_our_workload_holds(context_factory, cut):
    # review 6061077726: the same run as CapabilityCheck's, judged the same way
    specs = {"gpu": {"count": 2, "details": [{"uuid": "GPU-0"}, {"uuid": "GPU-1"}]}}
    ctx = _idle_ctx(context_factory, FakeRunner(probe_stdout("ok")), FakeValidation(_all_cards(cut, "")), specs=specs)
    ctx.services.backend.get_rented_executors_now.return_value = RentedExecutorsResponse(
        executors={},
        all_filler_containers_by_executor={ctx.executor.uuid: ["filler_e741"]},
        filler_gpu_uuids_by_executor={ctx.executor.uuid: ["GPU-0"]},
    )

    result = await PostRentalGpuRecheckCheck().run(ctx)

    assert (result.passed, result.event.reason_code) == (False, Msg.FAILED.reason)


@pytest.mark.asyncio
async def test_a_node_rented_at_the_cycle_snapshot_is_not_probed_this_cycle(context_factory):
    """The A6000 case (DAH-6978): the rental ended mid-cycle and its workload still loaded the cards. The cards prove
    themselves in the first idle cycle; this one is inconclusive, the marker stays and the node is not offered."""
    validation = FakeValidation(_all_cards("timeout_after_retry", "timeout_after_retry"))
    ctx = _idle_ctx(context_factory, FakeRunner(probe_stdout("ok")), validation)
    ctx = ctx.model_copy(update={"state": build_state(specs={"gpu": {"count": 2}}, rented_data=_live_rental())})

    result = await PostRentalGpuRecheckCheck().run(ctx)

    assert validation.calls == 0
    assert result.passed and result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert result.event.what_we_saw["skipped"] == "rented_at_snapshot"
    assert KEY in ctx.services.redis.store
    assert result.updates["state"].allcards_not_proven is True


@pytest.mark.asyncio
async def test_with_enforcement_off_a_node_rented_at_the_cycle_snapshot_is_rechecked_as_before(
    context_factory, monkeypatch
):
    # the stale-pod cycle: the recheck runs, an honest node passes and the cycle keeps its score
    monkeypatch.setattr(module.settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", False)
    validation = FakeValidation(_all_cards("", ""))
    ctx = _idle_ctx(context_factory, FakeRunner(probe_stdout("ok")), validation)
    ctx = ctx.model_copy(update={"state": build_state(specs={"gpu": {"count": 2}}, rented_data=_live_rental())})

    result = await PostRentalGpuRecheckCheck().run(ctx)

    assert validation.calls == 1
    assert result.passed and result.event.reason_code == Msg.PASSED.reason
    assert KEY not in ctx.services.redis.store
    assert "state" not in (result.updates or {})


@pytest.mark.parametrize(
    ("all_cards", "inconclusive"),
    [
        (_all_cards("timeout", "timeout"), True),
        (_all_cards("ssh_error: channel closed", ""), True),
        (_all_cards("ssh_error: channel closed", "timeout"), True),
        (_all_cards("ssh_error: connection lost", "ssh_error: connection lost"), True),
        (_all_cards("", "", over_wall_clock=True), True),
        (_all_cards("", "timeout_after_retry"), False),
        (_all_cards("timeout", ""), False),
        (_all_cards("", "exit_status=None", connection_closed=True), False),
        (_all_cards("ssh_error: channel closed", "timeout_after_retry"), False),
    ],
)
@pytest.mark.asyncio
async def test_with_enforcement_off_a_failed_all_cards_run_is_judged_as_before(
    context_factory, monkeypatch, all_cards, inconclusive
):
    # SSH errors and a first-run timeout say nothing about the cards, whatever the backend has on them
    monkeypatch.setattr(module.settings, "MATMUL_ALLCARDS_ENFORCEMENT_ENABLED", False)
    specs = {"gpu": {"count": 2, "details": [{"uuid": "GPU-0"}, {"uuid": "GPU-1"}]}}
    ctx = _idle_ctx(context_factory, FakeRunner(probe_stdout("ok")), FakeValidation(all_cards), specs=specs)
    ctx.services.backend.get_rented_executors_now.return_value = RentedExecutorsResponse(
        executors={},
        all_filler_containers_by_executor={ctx.executor.uuid: ["filler_e741"]},
        filler_gpu_uuids_by_executor={ctx.executor.uuid: ["GPU-0"]},
    )

    result = await PostRentalGpuRecheckCheck().run(ctx)

    expected = Msg.INCONCLUSIVE.reason if inconclusive else Msg.FAILED.reason
    assert (result.passed, result.event.reason_code) == (inconclusive, expected)
    assert KEY in ctx.services.redis.store


@pytest.mark.asyncio
async def test_a_card_that_times_out_while_another_finishes_fails_the_recheck(context_factory):
    # the channel worked (card 1 finished), so card 0 is stuck: an 8x node re-listed this way every recheck
    ctx = _idle_ctx(
        context_factory, FakeRunner(probe_stdout("ok")), FakeValidation(_all_cards("timeout", "", over_wall_clock=True))
    )

    result = await PostRentalGpuRecheckCheck().run(ctx)

    assert result.passed is False and result.event.reason_code == Msg.FAILED.reason
    assert KEY in ctx.services.redis.store


# the removal reads the filler's state before its mark (a host stop still books, c1989), then runs `docker rm -fv`
_INSPECT_RUNNING = SimpleNamespace(exit_status=0, stdout='{"Status": "running", "ExitCode": 0}', stderr="")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rm_stdout, marked",
    [
        pytest.param("filler_run-1\n", True, id="docker-removed-it-running-or-stopped"),
        # `rm -f` exits 0 for a container already gone: the host removed it, not us
        pytest.param("", False, id="already-gone"),
    ],
)
async def test_a_filler_is_removed_and_the_cards_probed_on_the_first_cycle(context_factory, rm_stdout, marked):
    filler = "filler_run-1"
    runner, validation = FakeRunner(probe_stdout("ok")), FakeValidation(_all_cards("", ""))
    ssh = AsyncMock()
    ssh.run.side_effect = [_INSPECT_RUNNING, SimpleNamespace(exit_status=0, stdout=rm_stdout, stderr="")]
    services = build_services(validation=validation)
    services.redis.store[KEY] = json.dumps(MARKER)
    uuid = default_executor().uuid
    ctx = context_factory(
        services=services,
        config=build_context_config(),
        state=build_state(
            specs={"gpu": {"count": 2}},
            rented_data=RentedExecutorsResponse(
                all_filler_containers_by_executor={uuid: [filler]},
                default_job_owner_by_executor={uuid: "lium"},
                executors={},
            ),
        ),
        runner=runner,
        ssh=ssh,
    )

    result = await PostRentalGpuRecheckCheck().run(ctx)

    assert ctx.ssh.run.await_args.args[0] == f"/usr/bin/docker rm -fv {filler}"
    assert result.event.what_we_saw["removed_fillers"] == [filler]
    assert (f"filler_removed_by_validator:{uuid}:{filler}" in ctx.services.redis.store) is marked
    assert validation.calls == 1
    assert result.passed and result.event.reason_code == Msg.PASSED.reason
    assert KEY not in ctx.services.redis.store


def _filler_ctx(context_factory, validation, fillers, rm_exit_statuses):
    """Our fillers on GPU-0 at the snapshot; the recheck removes them (each `docker rm` exits as given)."""
    ssh = AsyncMock()
    ssh.run.side_effect = [
        step
        for status in rm_exit_statuses
        for step in (
            SimpleNamespace(exit_status=0, stdout="abc123\n", stderr=""),
            SimpleNamespace(exit_status=status, stdout="", stderr=""),
        )
    ]
    services = build_services(validation=validation)
    services.redis.store[KEY] = json.dumps(MARKER)
    uuid = default_executor().uuid
    listed = RentedExecutorsResponse(
        all_filler_containers_by_executor={uuid: fillers},
        filler_gpu_uuids_by_executor={uuid: ["GPU-0"]},
        default_job_owner_by_executor={uuid: "lium"},
        executors={},
    )
    services.backend.get_rented_executors_now.return_value = listed  # not caught up with the removal yet
    return context_factory(
        services=services,
        config=build_context_config(),
        state=build_state(
            specs={"gpu": {"count": 2, "details": [{"uuid": "GPU-0"}, {"uuid": "GPU-1"}]}}, rented_data=listed
        ),
        runner=FakeRunner(probe_stdout("ok")),
        ssh=ssh,
    )


@pytest.mark.asyncio
async def test_a_card_whose_filler_the_recheck_removed_is_judged_though_the_backend_still_lists_it(context_factory):
    # review of lio#2440: the fresh read still lists the filler the recheck just removed; its card is free now, so a
    # timeout there is the card's verdict (the stuck-card case), not our workload
    validation = FakeValidation(_all_cards("timeout", ""))
    ctx = _filler_ctx(context_factory, validation, ["filler_run-1"], [0])

    result = await PostRentalGpuRecheckCheck().run(ctx)

    assert validation.calls == 1
    assert result.passed is False and result.event.reason_code == Msg.FAILED.reason
    assert KEY in ctx.services.redis.store


@pytest.mark.asyncio
async def test_a_filler_left_running_after_a_partial_removal_is_inconclusive(context_factory):
    # one of two fillers could not be removed: it may still hold a card, so the cards are not probed this cycle
    validation = FakeValidation(_all_cards("timeout", ""))
    ctx = _filler_ctx(context_factory, validation, ["filler_run-1", "filler_run-2"], [0, 1])

    result = await PostRentalGpuRecheckCheck().run(ctx)

    assert validation.calls == 0
    assert result.passed and result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert KEY in ctx.services.redis.store


@pytest.mark.asyncio
async def test_a_filler_that_cannot_be_removed_is_inconclusive_not_a_failure(context_factory):
    runner, validation = FakeRunner(probe_stdout("ok")), FakeValidation(_all_cards("", ""))
    services = build_services(validation=validation)
    services.redis.store[KEY] = json.dumps(MARKER)
    uuid = default_executor().uuid
    ctx = context_factory(
        services=services,
        config=build_context_config(),
        state=build_state(
            specs={"gpu": {"count": 2}},
            rented_data=RentedExecutorsResponse(
                all_filler_containers_by_executor={uuid: ["filler_run-1"]},
                default_job_owner_by_executor={uuid: "other"},
                executors={},
            ),
        ),
        runner=runner,
    )
    # a TTL an older validator set: the refresh drops it (DAH-6355)
    services.redis.ttl[KEY] = 3 * 24 * 3600

    with patch.object(module, "get_filler_only_container", return_value={"id": "filler"}):
        result = await PostRentalGpuRecheckCheck().run(ctx)

    assert result.passed and result.event.reason_code == Msg.INCONCLUSIVE.reason
    assert runner.calls == [] and validation.calls == 0
    assert ctx.services.redis.ttl.get(KEY) is None


@pytest.mark.asyncio
async def test_a_gpu_loss_hold_removes_the_providers_own_default_job_and_runs_the_test(context_factory):
    # DAH-7661: a provider's own default job ("miner" owner) left running under a GPU-loss hold gave every cycle no
    # verdict, and the node stayed unlisted with no way out
    filler = "filler_run-1"
    runner, validation = FakeRunner(probe_stdout("ok")), FakeValidation(_all_cards("", ""))
    ssh = AsyncMock()
    ssh.run.side_effect = [_INSPECT_RUNNING, SimpleNamespace(exit_status=0, stdout=f"{filler}\n", stderr="")]
    services = build_services(validation=validation)
    services.redis.store[KEY] = json.dumps({**MARKER, "source": module.SOURCE_GPU_LOSS_HOLD, **LOAD_DONE})
    uuid = default_executor().uuid
    ctx = context_factory(
        services=services,
        config=build_context_config(),
        state=build_state(
            specs={"gpu": {"count": 2}},
            rented_data=RentedExecutorsResponse(
                all_filler_containers_by_executor={uuid: [filler]},
                default_job_owner_by_executor={uuid: "miner"},
                executors={},
            ),
        ),
        runner=runner,
        ssh=ssh,
    )

    result = await PostRentalGpuRecheckCheck().run(ctx)

    assert ctx.ssh.run.await_args.args[0] == f"/usr/bin/docker rm -fv {filler}"
    assert result.event.what_we_saw["removed_fillers"] == [filler]
    assert f"filler_removed_by_validator:{uuid}:{filler}" in ctx.services.redis.store
    assert validation.calls == 1
    assert result.passed and result.event.reason_code == Msg.PASSED.reason
    assert KEY not in ctx.services.redis.store


def _loaded(status="ok", **heat):
    device = {"index": 0, "status": "ok", **(heat or {"heat_s": 300.0})}
    return probe_stdout(status, devices=[device], faults=[] if status == "ok" else ["gpu 0: fell off the bus"])


@pytest.mark.asyncio
async def test_a_node_back_from_a_gpu_loss_lists_only_after_the_whole_load(context_factory):
    # DAH-8759: a card that drops out under load passed the short probes; the load is summed over cycles
    runner = FakeRunner(_loaded())
    services = build_services(validation=FakeValidation(_all_cards("", "")))
    services.redis.store[KEY] = json.dumps({**MARKER, "source": module.SOURCE_GPU_LOSS_HOLD})
    state = build_state(specs={"gpu": {"count": 2}})
    loads, results = [], []
    with patch.object(module, "task_seconds_left", return_value=765.0):  # room for 500 s of load
        while KEY in services.redis.store:
            ctx = context_factory(services=services, config=build_context_config(), state=state, runner=runner)
            results.append(await PostRentalGpuRecheckCheck().run(ctx))
            loads.append(int((runner.calls[-1]["cmd"] + " --heat-seconds 0").split("--heat-seconds ")[1]))
            assert runner.calls[-1]["timeout"] == probe_module.PROBE_TIMEOUT_SECONDS + loads[-1]

    # the last cycle runs no load, so RentalProbeCheck has its time in the cycle that lists the node
    assert loads == [500, 500, 500, 300, 0]
    assert [r.passed for r in results] == [False, False, False, False, True]
    assert results[0].event.reason_code == "GPU_LOST"
    assert results[0].event.what_we_saw["load_test"] == "passed 8 of 30 minutes"


@pytest.mark.asyncio
@pytest.mark.parametrize("load", ["ok", "fault"])
async def test_with_the_load_not_enforced_the_node_lists_at_once_and_the_load_is_only_logged_after_the_scored_checks(
    context_factory, monkeypatch, load
):
    monkeypatch.setattr(module.settings, "GPU_LOSS_LOAD_ENFORCE_ENABLED", False)

    class Runner(FakeRunner):
        async def run(self, cmd, **kwargs):
            self.stdout = _loaded(load if "--heat-seconds" in cmd else "ok")
            return await super().run(cmd, **kwargs)

    runner = Runner()
    ctx = _idle_ctx(context_factory, runner, FakeValidation(_all_cards("", "")), marker=LOSS_MARKER)

    with patch.object(module, "task_seconds_left", return_value=765.0):  # room for 500 s of load
        result = await PostRentalGpuRecheckCheck().run(ctx)
        assert result.passed and result.event.reason_code == Msg.PASSED.reason and not result.extra_events
        assert KEY not in ctx.services.redis.store
        # no load here: it would leave RentalProbeCheck no time in this cycle
        assert ["--heat-seconds" in call["cmd"] for call in runner.calls] == [False]

        ctx = ctx.model_copy(update=result.updates)
        ctx.services.redis.get_pending_pods = AsyncMock(return_value=[])
        measured = await GpuLossLoadCheck().run(ctx)

    assert "--heat-seconds 500" in runner.calls[-1]["cmd"] and measured.passed
    assert measured.event.what_we_saw["reason"] == (Probe.PROBE_OK if load == "ok" else Probe.PROBE_FAILED).reason


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("due", "left", "renting", "skipped"),
    [
        (False, 765.0, False, "not due"),
        (True, 200.0, False, "no time left"),
        (True, 765.0, True, "rented"),
    ],
)
async def test_the_logged_load_stays_off_a_node_that_is_not_due_late_or_being_rented(
    context_factory, due, left, renting, skipped
):
    runner = FakeRunner(_loaded())
    ctx = _idle_ctx(context_factory, runner, None, marker=None)
    ctx = ctx.model_copy(update={"state": replace(ctx.state, gpu_loss_load_due=due)})
    pending = [{"pod_id": "pod-1", PENDING_RENTER_CREATE: True}] if renting else []
    ctx.services.redis.get_pending_pods = AsyncMock(return_value=pending)

    with patch.object(module, "task_seconds_left", return_value=left):
        result = await GpuLossLoadCheck().run(ctx)

    assert result.passed and result.event.what_we_saw["skipped"] == skipped and runner.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stdout", "left", "load_test", "kept"),
    [
        (_loaded("fault"), 765.0, Msg.FAILED.reason, 0),  # a card fell out: the load starts again
        (_loaded(heat_error="no JIT"), 765.0, "passed 10 of 30 minutes; the load did not start: no JIT", 600),
        (_loaded(), 200.0, "passed 10 of 30 minutes", 600),  # no room in this cycle
    ],
)
async def test_a_load_that_did_not_finish_on_every_card_is_not_counted(context_factory, stdout, left, load_test, kept):
    marker = {**MARKER, "source": module.SOURCE_GPU_LOSS_HOLD, "load_seconds": 600}
    ctx = _idle_ctx(context_factory, FakeRunner(stdout), FakeValidation(_all_cards("", "")), marker=marker)

    with patch.object(module, "task_seconds_left", return_value=left):
        result = await PostRentalGpuRecheckCheck().run(ctx)

    assert not result.passed
    lost = result.extra_events[0] if result.extra_events else result.event
    assert lost.reason_code == "GPU_LOST" and lost.what_we_saw["load_test"] == load_test
    assert json.loads(ctx.services.redis.store[KEY])["load_seconds"] == kept


@pytest.mark.asyncio
@pytest.mark.parametrize(("cards_now", "summed"), [("GPU-b,GPU-a", 1000), ("GPU-a,GPU-new", 500)])
async def test_the_load_sum_counts_only_for_the_cards_it_ran_on(context_factory, cards_now, summed):
    marker = {**LOSS_MARKER, "load_seconds": 500, "loaded_gpu_uuids": ["GPU-a", "GPU-b"]}
    ctx = _idle_ctx(context_factory, FakeRunner(_loaded()), FakeValidation(_all_cards("", "")), marker=marker)
    ctx = ctx.model_copy(update={"state": replace(ctx.state, gpu_uuids=cards_now)})

    with patch.object(module, "task_seconds_left", return_value=765.0):  # room for 500 s of load
        await PostRentalGpuRecheckCheck().run(ctx)

    stored = json.loads(ctx.services.redis.store[KEY])
    assert (stored["load_seconds"], stored["loaded_gpu_uuids"]) == (summed, sorted(cards_now.split(",")))


_WRONG_ANSWER = ValidationResult(success=False, returned_uuid="wrong", error_message="UUID mismatch: got 'wrong'")
_SSH_ERROR = ValidationResult(success=False, validator_error=True, error_message="Failed to execute SSH command: x")


def _all_cards_failure(*reasons, **probe):
    return ValidationResult(
        success=False,
        error_message=f"{ALL_CARDS_FAILED_ERROR_PREFIX}: x",
        all_cards=_all_cards(*reasons, **probe),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("result", "session_closed", "kept"),
    [
        (_WRONG_ANSWER, False, 0),
        (_WRONG_ANSWER, True, 600),  # the dead session failed, not the card
        (_SSH_ERROR, False, 600),
        (_all_cards_failure("", "exit_status=1"), False, 0),
        (_all_cards_failure("", "wrong_answer"), False, 0),
        (_all_cards_failure("", "validator_error"), False, 600),
        (_all_cards_failure("", "", over_wall_clock=True), False, 600),
    ],
)
async def test_a_card_that_fails_the_capability_check_starts_the_load_again(
    context_factory, result, session_closed, kept
):
    validation = SimpleNamespace(validate_gpu_model_and_process_job=AsyncMock(return_value=result))
    ctx = _idle_ctx(context_factory, FakeRunner(), validation, marker={**LOSS_MARKER, "load_seconds": 600})
    ctx = ctx.model_copy(update={"ssh": SimpleNamespace(is_closed=lambda: session_closed)})

    assert not (await CapabilityCheck().run(ctx)).passed

    assert json.loads(ctx.services.redis.store[KEY])["load_seconds"] == kept


@pytest.mark.asyncio
async def test_a_card_below_its_model_starts_the_load_again(context_factory):
    ctx = _idle_ctx(context_factory, FakeRunner(), None, marker={**LOSS_MARKER, "load_seconds": 600})

    await judge_gpu_model(ctx, [work_proof_failed(ctx.state.specs, 1)], {1})

    assert json.loads(ctx.services.redis.store[KEY])["load_seconds"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("check", "stdout", "kept"),
    [
        (GpuFaultProbeCheck(), probe_stdout("fault", faults=["gpu 1: wrong result in gather"]), 0),
        (GpuFaultProbeCheck(), "", 600),  # no verdict
        (PinnedMemoryProbeCheck(), pinned_probe_stdout("fault", faults=["gpu 1: wrong data"]), 0),
        (GpuMemoryHealthCheck(), _report("flagged", flags=FLAGS), 0),
        (GpuMemoryHealthCheck(), _report("ok"), 600),
    ],
)
async def test_a_card_that_fails_an_earlier_gpu_probe_starts_the_load_again(context_factory, check, stdout, kept):
    ctx = _idle_ctx(context_factory, FakeRunner(stdout), None, marker={**LOSS_MARKER, "load_seconds": 600})

    result = await check.run(ctx)

    assert result.passed == bool(kept)
    assert json.loads(ctx.services.redis.store[KEY])["load_seconds"] == kept


@pytest.mark.asyncio
async def test_a_gpu_loss_hold_removes_the_providers_job_once_per_interval(context_factory):
    # review 6224417246: a failing test must not cost the provider its own job every cycle
    filler = "filler_run-1"
    runner, validation = FakeRunner(probe_stdout("ok")), FakeValidation(_all_cards("device_error", ""))
    services = build_services(validation=validation)
    services.redis.store[KEY] = json.dumps({**MARKER, "source": module.SOURCE_GPU_LOSS_HOLD})
    uuid = default_executor().uuid
    pace = f"{module.POST_RENTAL_GPU_RECHECK_PREFIX}:providers_job_removed:miner-hotkey:{uuid}"

    def cycle():
        ssh = AsyncMock()
        ssh.run.side_effect = [_INSPECT_RUNNING, SimpleNamespace(exit_status=0, stdout=f"{filler}\n", stderr="")]
        return context_factory(
            services=services,
            config=build_context_config(),
            state=build_state(
                specs={"gpu": {"count": 2}},
                rented_data=RentedExecutorsResponse(
                    all_filler_containers_by_executor={uuid: [filler]},
                    default_job_owner_by_executor={uuid: "miner"},
                    executors={},
                ),
            ),
            runner=runner,
            ssh=ssh,
        )

    first = cycle()
    failed = await PostRentalGpuRecheckCheck().run(first)
    assert failed.event.what_we_saw["removed_fillers"] == [filler]
    assert not failed.passed and services.redis.ttl[pace] == module.GPU_MODEL_NO_VERDICT_TTL_SECONDS

    # the backend placed the job again: within the interval it keeps running and the node stays unlisted
    second = cycle()
    with patch.object(module, "get_filler_only_container", return_value={"id": filler}):
        waiting = await PostRentalGpuRecheckCheck().run(second)
    assert second.ssh.run.await_count == 0 and validation.calls == 1
    assert not waiting.passed and waiting.event.what_we_saw["load_test"] == Msg.INCONCLUSIVE.reason
    assert KEY in services.redis.store

    del services.redis.store[pace]  # the interval has passed
    third = cycle()
    with patch.object(module, "get_filler_only_container", return_value={"id": filler}):
        retried = await PostRentalGpuRecheckCheck().run(third)
    assert third.ssh.run.await_args.args[0] == f"/usr/bin/docker rm -fv {filler}"
    assert retried.event.what_we_saw["removed_fillers"] == [filler] and validation.calls == 2


@pytest.mark.asyncio
async def test_a_passed_hold_ends_its_pace_so_a_fresh_hold_removes_the_providers_job_again(context_factory):
    # review 6227154358: the interval paces one hold's retries; it must not outlive that hold and block the next one
    filler = "filler_run-2"
    runner, validation = FakeRunner(probe_stdout("ok")), FakeValidation(_all_cards("", ""))
    services = build_services(validation=validation)
    uuid = default_executor().uuid
    pace = f"{module.POST_RENTAL_GPU_RECHECK_PREFIX}:providers_job_removed:miner-hotkey:{uuid}"
    hold = json.dumps({**MARKER, "source": module.SOURCE_GPU_LOSS_HOLD, **LOAD_DONE})

    def cycle():
        ssh = AsyncMock()
        ssh.run.side_effect = [_INSPECT_RUNNING, SimpleNamespace(exit_status=0, stdout=f"{filler}\n", stderr="")]
        return context_factory(
            services=services,
            config=build_context_config(),
            state=build_state(
                specs={"gpu": {"count": 2}},
                rented_data=RentedExecutorsResponse(
                    all_filler_containers_by_executor={uuid: [filler]},
                    default_job_owner_by_executor={uuid: "miner"},
                    executors={},
                ),
            ),
            runner=runner,
            ssh=ssh,
        )

    services.redis.store[KEY] = hold
    with patch.object(module, "get_filler_only_container", return_value={"id": filler}):
        passed = await PostRentalGpuRecheckCheck().run(cycle())
    assert passed.passed and passed.event.reason_code == Msg.PASSED.reason
    assert KEY not in services.redis.store and pace not in services.redis.store

    # a fresh hold on the same node, the provider's job placed again: this cycle removes it and runs the check
    services.redis.store[KEY] = hold
    fresh = cycle()
    with patch.object(module, "get_filler_only_container", return_value={"id": filler}):
        result = await PostRentalGpuRecheckCheck().run(fresh)
    assert result.event.what_we_saw["removed_fillers"] == [filler] and validation.calls == 2


# --- placement ----------------------------------------------------------------------------------------------


def _flat(checks) -> list[type]:
    kinds: list[type] = []
    for check in checks:
        if isinstance(check, ParallelStage):
            for lane in check.lanes:
                kinds += _flat(lane)
        else:
            kinds.append(type(check))
    return kinds


@pytest.mark.parametrize(
    "build",
    [
        PipelineFactory.build_checks,
        PipelineFactory.build_dry_run_checks,
        PipelineFactory.build_fast_path_checks,
    ],
)
def test_the_recheck_runs_unrented_after_the_gpu_probes_before_the_score(build):
    kinds = _flat(build())

    at = kinds.index(PostRentalGpuRecheckCheck)
    assert kinds.index(TenantEnforcementCheck) < kinds.index(GpuFaultProbeCheck) < at
    # the fast path halts a customer pod the pinned-memory probe found right after it, before the recheck
    probes = [k for k in kinds[:at] if k is not RentedSinceStartCheck]
    assert probes[-1] is PinnedMemoryProbeCheck
    assert at < kinds.index(ScoreCheck)


# --- a card that falls off the bus -------------------------------------------------------------------------

UUIDS = [f"GPU-{i}" for i in range(3)]


@pytest.mark.asyncio
async def test_a_dropped_card_owes_a_recheck(context_factory):
    """A 3-card node whose scrape lists 2 rows: GPU-2 fell off the bus (GPU_DETAILS_MISMATCH)."""
    services = build_services()
    details = [{"name": "NVIDIA GeForce RTX 3090", "uuid": u} for u in UUIDS[:2]]
    ctx = context_factory(
        services=services,
        config=build_context_config(gpu_model_rates={"NVIDIA GeForce RTX 3090": 0.05}),
        state=build_state(
            specs={"gpu": {"count": 3, "details": details}}, gpu_count=3, gpu_details=details
        ),
        verified={"uuids": ",".join(UUIDS)},
    )

    await GpuModelValidCheck().run(ctx)

    marker = json.loads(services.redis.store[KEY])
    assert marker["source"] == "gpu_details_mismatch"
    assert marker["cards"] == [{"uuid": "GPU-2", "verdict": "missing"}]


@pytest.mark.asyncio
async def test_a_card_below_its_reported_model_fails_the_recheck_and_stores_the_verdict(context_factory):
    # DAH-6241: the all-cards matmul's sealed per-card numbers are judged against each card's model
    probe = _all_cards("", "")
    probe.per_card[0]["metrics"] = {"cc": "9.0", "sm_count": 132}
    probe.per_card[1]["metrics"] = {"cc": "8.0", "sm_count": 108}
    h100 = {"name": "NVIDIA H100 80GB HBM3"}
    specs = {"gpu": {"count": 2, "details": [h100, h100]}}
    ctx = _idle_ctx(context_factory, FakeRunner(probe_stdout("ok")), FakeValidation(probe), specs=specs)

    result = await PostRentalGpuRecheckCheck().run(ctx)

    assert result.passed is False and result.event.reason_code == Msg.FAILED.reason
    assert result.event.what_we_saw["gpu_model_mismatch"]["card_index"] == 1
    stored = json.loads(ctx.services.redis.store["gpu_model_verdict:miner-hotkey:" + default_executor().uuid])
    assert [m["card_index"] for m in stored["mismatches"]] == [1]
    assert KEY in ctx.services.redis.store



@pytest.mark.asyncio
async def test_a_judged_card_with_no_numbers_is_only_logged_by_the_recheck(context_factory):
    # DAH-6241: no prod data yet on per-card numbers of the all-cards probe, so no fail on this path
    probe = _all_cards("", "")
    probe.per_card[0]["metrics"] = {"cc": "9.0", "sm_count": 132}
    h100 = {"name": "NVIDIA H100 80GB HBM3"}
    specs = {"gpu": {"count": 2, "details": [h100, h100]}}
    ctx = _idle_ctx(context_factory, FakeRunner(probe_stdout("ok")), FakeValidation(probe), specs=specs)

    result = await PostRentalGpuRecheckCheck().run(ctx)

    assert result.event.what_we_saw["gpu_model_no_numbers_cards"] == [1]
    assert "gpu_model_mismatch" not in result.event.what_we_saw
    stored = json.loads(ctx.services.redis.store["gpu_model_verdict:miner-hotkey:" + default_executor().uuid])
    assert stored["mismatches"] == []
