"""DAH-7118: a cycle the rental-change rule (DAH-6564) withholds credits the node's last real pass instead, under the
ticket's spec of 30 Nov 15:32Z: (1) only what the rule withholds, (3) a real pass of the cycle before on the same
cycle-start layout, (4) the cap counted once and written before the swap, (5) the cycle-end pay flags and layout."""

import json
from dataclasses import replace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from core.config import settings
from core.validator import settle_cycle_results
from core.wave_publisher import specs_to_publish
from incentive import rental_price
from incentive.default import DefaultIncentive
from incentive.policy import ScoringPolicy
from incentive.rental_price import score_added_result
from tests.helpers import scoring_rates
from protocol.vc_protocol.compute_requests import ExecutorConfig, FillerInfo, FillerRevenueByGpuConfig
from services import executor_rollout
from services.executor_rollout import (
    MAX_RENTAL_CHANGE_WITHHELD_CYCLES,
    RENTAL_CHANGE_STATE_KEY,
    RolloutWindow,
    carry_rental_change_passes,
    log_would_credit,
    remember_rented_scored_results,
    rollout_grace_reason,
    withhold_rental_change_verdicts,
)
from services.redis_service import last_scored_result_key, last_scored_result_vouch_key
from services.task.messages import ExecutorImageMessages
from test_executor_rollout_grace import J0, _FakeRedis, _open_window, _scored, _tracker, _validator_process
from test_rental_change_withheld import GPU_USAGE, MINER, NODE, _fail, _listed
from test_rental_price_estimate import (  # noqa: F401
    _make_incentive,
    _make_job,
    rates,
    rental_config,
)
from test_rented_host_gpu_fault_reset import _redis_service

BLOCK = 1000
NO_ROLLOUT = RolloutWindow(
    digest=None, previous_digest=None, started_at=None, opened_job_block=None, cycles_seen=0, grace_cycles=0
)


@pytest.fixture(autouse=True)
def _enabled(monkeypatch):
    monkeypatch.setattr(settings, "RENTAL_CHANGE_CARRY_ENABLED", True)


def _owned(listed, owner):
    listed.default_job_owner_by_executor = {NODE: owner} if owner else {}
    return listed


def _idle_pass(batch="b0"):
    passed = _scored(NODE)
    passed.job_batch_id = batch
    passed.rental_pod_ids = []
    return passed


def _rented_pass(batch="b0"):
    passed = _idle_pass(batch)
    passed.is_rented, passed.rental_pod_ids, passed.rented_gpu_count = True, ["p1"], 8
    return passed


async def _previous_cycle(service, *results, block=BLOCK - 75):
    await remember_rented_scored_results({MINER: list(results)}, service, job_block=block)


async def _carry(results, start, end, service, block=BLOCK):
    cycle = {MINER: list(results)}
    await carry_rental_change_passes(cycle, service, start, end, {MINER: None}, set(), NO_ROLLOUT, job_block=block)
    return cycle[MINER]


def _filler_started(owner="lium", pods=None):
    return _listed(pods=pods), _owned(_listed(pods=pods, fillers={NODE: ["filler_a"]}), owner)


@pytest.mark.asyncio
async def test_a_lium_filler_started_on_an_idle_node_credits_its_last_pass():
    service = _redis_service()
    await _previous_cycle(service, _idle_pass())
    start, end = _filler_started()

    [credited] = await _carry([_fail(GPU_USAGE)], start, end, service)

    assert credited.carried_for_rental_change and credited.is_successful
    assert (credited.job_batch_id, credited.score) == ("batch-1", 1.0)
    standing, withheld = await withhold_rental_change_verdicts({MINER: [credited]}, start, end, service, set())
    assert (standing, withheld) == ({MINER: [credited]}, [])
    # the credit counts toward the cap
    assert b"batch-1" in (await service.hgetall(RENTAL_CHANGE_STATE_KEY))[f"{MINER}:{NODE}".encode()]


@pytest.mark.asyncio
async def test_a_lium_filler_started_on_a_rented_node_credits_its_vouched_pass():
    service = _redis_service()
    await _previous_cycle(service, _rented_pass())
    start = _listed(pods={NODE: ["p1"]}, pod_fields={"gpu_count": 8})
    end = _owned(_listed(pods={NODE: ["p1"]}, fillers={NODE: ["filler_a"]}, pod_fields={"gpu_count": 8}), "lium")

    [credited] = await _carry([_fail(GPU_USAGE)], start, end, service)

    assert credited.carried_for_rental_change and credited.is_rented and credited.rented_gpu_count == 8


@pytest.mark.parametrize(
    ("start", "end"),
    [
        pytest.param(*_filler_started(owner="miner"), id="provider-filler"),
        pytest.param(*_filler_started(owner=None), id="unknown-owner"),
        pytest.param(_owned(_listed(fillers={NODE: ["filler_a"]}), "lium"), _listed(), id="removal"),
        pytest.param(
            _owned(_listed(fillers={NODE: ["filler_a"]}), "lium"),
            _owned(_listed(fillers={NODE: ["filler_a", "filler_b"]}), "lium"),
            id="mixed",
        ),
        pytest.param(_listed(), _owned(_listed(fillers={NODE: ["filler_a", "filler_b"]}), "miner"), id="two-fillers"),
    ],
)
@pytest.mark.asyncio
async def test_any_filler_change_the_rule_withholds_is_credited(start, end):
    service = _redis_service()
    await _previous_cycle(service, _idle_pass())

    [credited] = await _carry([_fail(GPU_USAGE)], start, end, service)

    assert credited.carried_for_rental_change and not credited.is_rented


@pytest.mark.asyncio
async def test_a_failure_the_rule_does_not_withhold_is_not_credited():
    service = _redis_service()
    await _previous_cycle(service, _idle_pass())
    failed = _fail(GPU_USAGE)

    assert await _carry([failed], _listed(), _listed(), service) == [failed]


@pytest.mark.asyncio
async def test_a_pod_that_started_on_an_idle_node_is_credited_on_this_cycles_split():
    service = _redis_service()
    await _previous_cycle(service, _idle_pass())
    end = _listed(pods={NODE: ["p1"]}, pod_fields={"gpu_count": 2})

    [credited] = await _carry([_fail(GPU_USAGE)], _listed(), end, service)

    assert credited.carried_for_rental_change
    assert (credited.is_rented, credited.rental_pod_ids, credited.rented_gpu_count) == (True, ["p1"], 2)


@pytest.mark.asyncio
async def test_a_pod_that_ended_on_a_rented_node_is_credited_as_idle():
    service = _redis_service()
    await _previous_cycle(service, _rented_pass())
    start = _listed(pods={NODE: ["p1"]}, pod_fields={"gpu_count": 8})

    [credited] = await _carry([_fail(GPU_USAGE)], start, _listed(), service)

    assert (credited.is_rented, credited.rental_pod_ids, credited.rented_gpu_count) == (False, [], 0)


@pytest.mark.asyncio
async def test_an_unknown_busy_gpu_count_at_cycle_end_gets_no_credit():
    service = _redis_service()
    await _previous_cycle(service, _idle_pass())
    failed = _fail(GPU_USAGE)

    assert await _carry([failed], _listed(), _listed(pods={NODE: ["p1"]}), service) == [failed]


@pytest.mark.asyncio
async def test_the_providers_own_job_started_in_the_cycle_is_on_the_credited_row():
    """Review 6126431084 case 1: the held row read no owner at the cycle start; paid as idle without the end's."""
    service = _redis_service()
    await _previous_cycle(service, _idle_pass())
    failed = _fail(GPU_USAGE, default_job_owner=None, has_lium_filler=False)

    [credited] = await _carry([failed], *_filler_started(owner="miner"), service)

    assert credited.carried_for_rental_change
    assert (credited.default_job_owner, credited.has_lium_filler) == ("miner", True)


@pytest.mark.asyncio
async def test_a_lium_filler_started_on_a_spot_node_is_on_the_credited_row():
    """Review case 2: a Spot node pays only with a Lium filler, which the cycle-start row did not see."""
    service = _redis_service()
    await _previous_cycle(service, _idle_pass())
    start, end = _filler_started()
    start.spot_executor_ids = end.spot_executor_ids = [NODE]
    end.provider_spot_executor_ids = [NODE]
    failed = _fail(GPU_USAGE, is_spot=True, has_lium_filler=False)

    [credited] = await _carry([failed], start, end, service)

    assert (credited.is_spot, credited.is_on_spot_pay_list, credited.has_lium_filler) == (True, True, True)
    assert credited.default_job_owner == "lium"


@pytest.mark.asyncio
async def test_the_credited_row_of_a_flex_node_reads_the_filler_average_at_both_sample_sizes():
    service = _redis_service()
    passed = _idle_pass()
    passed.gpu_model = "NVIDIA H100 80GB HBM3"
    await _previous_cycle(service, passed)
    start, end = _filler_started()
    start.spot_executor_ids = end.spot_executor_ids = end.provider_spot_executor_ids = [NODE]
    end.executor_configs = {NODE: ExecutorConfig(tier="flex")}
    # enough filler GPU-hours for the Spot sample only
    end.filler_revenue_by_gpu_config = [
        FillerRevenueByGpuConfig(
            base_model="H100",
            gpu_count=passed.gpu_count,
            usd_per_gpu_hour=2.5,
            gpu_hours=settings.FILLER_REVENUE_MIN_GPU_HOURS,
        )
    ]

    [credited] = await _carry([_fail(GPU_USAGE)], start, end, service)

    averages = (credited.filler_revenue_per_gpu_hour, credited.filler_revenue_per_gpu_hour_at_spot_sample)
    assert (credited.is_flex, averages) == (True, (None, 2.5))


@pytest.mark.asyncio
async def test_a_low_output_filler_at_the_end_is_on_the_credited_row():
    """Review 6131013095: DAH-7419's flag comes from the list the row takes its layout from, as a fresh pass's would."""
    service = _redis_service()
    await _previous_cycle(service, _idle_pass())
    start, end = _filler_started()
    end.fillers_by_executor = {
        NODE: [FillerInfo(filler_id=uuid4(), container_name="filler_a", gpu_count=8, error_type="low_output")]
    }
    failed = _fail(GPU_USAGE, is_filler_low_output=False)

    [credited] = await _carry([failed], start, end, service)

    assert credited.carried_for_rental_change and credited.is_filler_low_output


@pytest.mark.asyncio
async def test_maintenance_started_in_the_cycle_is_on_the_credited_row():
    """Review 6128575479: a node put into maintenance during the cycle earns no idle pay, as a fresh pass would."""
    service = _redis_service()
    await _previous_cycle(service, _idle_pass())
    start, end = _filler_started()
    end.maintenance_executor_ids = [NODE]
    failed = _fail(GPU_USAGE, is_in_maintenance=False)

    [credited] = await _carry([failed], start, end, service)

    assert credited.carried_for_rental_change and credited.is_in_maintenance


_OUTDATED_REPORT = {"status": "OUTDATED", "rented_when_read": False}


@pytest.mark.asyncio
async def test_an_outdated_image_on_a_node_free_at_the_end_is_not_credited():
    """Review case 3: the pass before read a current image; the free node's outdated one earns nothing."""
    service = _redis_service()
    await _previous_cycle(service, _idle_pass())
    failed = _fail(ExecutorImageMessages.OUTDATED.reason, executor_image_report=_OUTDATED_REPORT)
    filler_stopped = (_owned(_listed(fillers={NODE: ["filler_a"]}), "lium"), _listed())

    assert await _carry([failed], *filler_stopped, service) == [failed]


@pytest.mark.asyncio
async def test_a_credited_row_carries_this_cycles_image_report_judged_on_the_end_layout():
    """Review scenario 3 at e761f1d8: the image was read while the node was free, a pod started after; the rented
    node at the end keeps its share as a pass read now would (DAH-6845), so the report counts as read rented."""
    service = _redis_service()
    await _previous_cycle(service, _idle_pass())
    failed = _fail(ExecutorImageMessages.OUTDATED.reason, executor_image_report=_OUTDATED_REPORT)
    end = _listed(pods={NODE: ["p1"]}, pod_fields={"gpu_count": 2})

    [credited] = await _carry([failed], _listed(), end, service)

    assert credited.carried_for_rental_change
    assert credited.executor_image_report == {**_OUTDATED_REPORT, "rented_when_read": True}
    incentive = DefaultIncentive(settings.incentive, scoring_rates(), {}, {}, policy=ScoringPolicy.current())
    assert not incentive._record_outdated_image_reason(credited)


@pytest.mark.asyncio
async def test_a_pass_on_another_cycle_start_layout_is_not_credited():
    service = _redis_service()
    await _previous_cycle(service, _rented_pass())
    start = _listed(pods={NODE: ["p1"]}, pod_fields={"gpu_count": 4})
    failed = _fail(GPU_USAGE)

    assert await _carry([failed], start, _listed(), service) == [failed]


@pytest.mark.asyncio
async def test_after_a_validator_restart_a_redis_vouch_alone_is_not_credited(monkeypatch):
    service = _redis_service()
    await _previous_cycle(service, _rented_pass())
    monkeypatch.setattr(executor_rollout, "_passed_last_cycle", set())
    start = _listed(pods={NODE: ["p1"]}, pod_fields={"gpu_count": 8})
    failed = _fail(GPU_USAGE)

    assert await _carry([failed], start, _listed(), service) == [failed]


@pytest.mark.asyncio
async def test_the_cap_is_counted_once_by_the_carry_itself():
    service = _redis_service()
    await _previous_cycle(service, _idle_pass())
    start, end = _filler_started()

    [credited] = await _carry([_fail(GPU_USAGE)], start, end, service)
    counted = json.loads((await service.hgetall(RENTAL_CHANGE_STATE_KEY))[f"{MINER}:{NODE}".encode()])
    await withhold_rental_change_verdicts({MINER: [credited]}, start, end, service, set())
    recounted = json.loads((await service.hgetall(RENTAL_CHANGE_STATE_KEY))[f"{MINER}:{NODE}".encode()])

    assert counted["batches"] == recounted["batches"] == ["batch-1"]


@pytest.mark.asyncio
async def test_a_reached_cap_leaves_the_verdict_to_the_rule():
    service = _redis_service()
    await _previous_cycle(service, _idle_pass())
    full = {"batches": [f"b{i}" for i in range(MAX_RENTAL_CHANGE_WITHHELD_CYCLES)], "at": 0}
    await service.hset(RENTAL_CHANGE_STATE_KEY, f"{MINER}:{NODE}", json.dumps(full))
    failed = _fail(GPU_USAGE)

    assert await _carry([failed], *_filler_started(), service) == [failed]


@pytest.mark.asyncio
async def test_a_failed_cap_write_keeps_the_verdict_and_the_pass():
    service = _redis_service()
    await _previous_cycle(service, _idle_pass())
    failed = _fail(GPU_USAGE)
    write = service.write_atomically
    service.write_atomically = AsyncMock(side_effect=ConnectionError("down"))

    assert await _carry([failed], *_filler_started(), service) == [failed]
    service.write_atomically = write
    [credited] = await _carry([_fail(GPU_USAGE)], *_filler_started(), service)
    assert credited.carried_for_rental_change


@pytest.mark.asyncio
async def test_no_pass_before_the_cycle_is_withheld():
    service = _redis_service()
    await _previous_cycle(service, _fail(GPU_USAGE, batch="b0"))
    failed = _fail(GPU_USAGE)

    assert await _carry([failed], *_filler_started(), service) == [failed]


@pytest.mark.asyncio
async def test_a_pass_vouched_for_only_by_a_reset_carry_is_withheld():
    service = _redis_service()
    await _previous_cycle(service, _rented_pass(), block=BLOCK - 150)
    carried = _rented_pass()
    carried.carried_for_renter_gpu_reset = True
    await _previous_cycle(service, carried)
    start = _listed(pods={NODE: ["p1"]}, pod_fields={"gpu_count": 8})
    end = _owned(_listed(pods={NODE: ["p1"]}, fillers={NODE: ["filler_a"]}, pod_fields={"gpu_count": 8}), "lium")
    failed = _fail(GPU_USAGE)

    assert await _carry([failed], start, end, service) == [failed]


@pytest.mark.asyncio
async def test_a_result_the_rollout_window_withholds_is_not_credited_and_its_pass_stays_unspent():
    # review 6089251564: sync reads the cycle-end window before the carry, so a push seen only at cycle end is here
    service = _redis_service()
    await _previous_cycle(service, _idle_pass())
    outdated = _fail(ExecutorImageMessages.OUTDATED.reason)
    window = replace(_open_window(), opened_job_block=BLOCK)

    cycle = {MINER: [outdated]}
    await carry_rental_change_passes(cycle, service, *_filler_started(), {MINER: None}, set(), window, job_block=BLOCK)

    assert cycle[MINER] == [outdated]
    assert rollout_grace_reason(outdated, window, BLOCK)  # so withhold_rollout_verdicts takes it out of scoring
    # the same cycle without the window credits it: the pass was not spent
    [credited] = await _carry([_fail(GPU_USAGE)], *_filler_started(), service)
    assert credited.carried_for_rental_change


@pytest.mark.asyncio
async def test_the_withhold_uses_the_window_sync_read_at_cycle_end_without_a_second_registry_read():
    validator_process = _validator_process(_tracker(_FakeRedis()))
    validator_process.rollout.fetch_executor_digest_or_none = AsyncMock()
    validator_process.rollout.record_withheld_verdicts = AsyncMock()
    outdated = _fail(ExecutorImageMessages.OUTDATED.reason)

    standing, withheld = await validator_process.rollout.withhold_verdicts_for_rollout(
        {MINER: [outdated]}, J0, "batch-1", _open_window()
    )

    assert standing == {MINER: []} and [w.result for w in withheld] == [outdated]
    validator_process.rollout.fetch_executor_digest_or_none.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_credited_pass_is_used_once():
    service = _redis_service()
    await _previous_cycle(service, _idle_pass())
    [credited] = await _carry([_fail(GPU_USAGE)], *_filler_started(), service)
    await _previous_cycle(service, credited, block=BLOCK)
    failed = _fail(GPU_USAGE, batch="batch-2")

    assert await _carry([failed], *_filler_started(), service, block=BLOCK + 75) == [failed]


@pytest.mark.asyncio
async def test_a_credited_rented_pass_is_dropped_from_redis():
    service = _redis_service()
    await _previous_cycle(service, _rented_pass())
    start = _listed(pods={NODE: ["p1"]}, pod_fields={"gpu_count": 8})
    end = _owned(_listed(pods={NODE: ["p1"]}, fillers={NODE: ["filler_a"]}, pod_fields={"gpu_count": 8}), "lium")
    [credited] = await _carry([_fail(GPU_USAGE)], start, end, service)

    await _previous_cycle(service, credited, block=BLOCK)

    assert await service.get(last_scored_result_key(MINER, NODE)) is None
    assert await service.get(last_scored_result_vouch_key(MINER, NODE)) is None


@pytest.mark.asyncio
async def test_a_credited_copy_is_not_published_and_its_gpus_count_once():
    service = _redis_service()
    await _previous_cycle(service, _idle_pass())
    [credited] = await _carry([_fail(GPU_USAGE)], *_filler_started(), service)

    assert specs_to_publish([credited]) == []
    assert settle_cycle_results({MINER: [credited], "5Other": [_scored(NODE)]}, {}) == {"H100": 8}


@pytest.mark.asyncio
async def test_the_flag_off_changes_nothing_and_consumes_nothing(monkeypatch, caplog):
    monkeypatch.setattr(settings, "RENTAL_CHANGE_CARRY_ENABLED", False)
    service = _redis_service()
    await _previous_cycle(service, _rented_pass())
    start = _listed(pods={NODE: ["p1"]}, pod_fields={"gpu_count": 8})
    end = _owned(_listed(pods={NODE: ["p1"]}, fillers={NODE: ["filler_a"]}, pod_fields={"gpu_count": 8}), "lium")
    failed = _fail(GPU_USAGE)

    cycle = {MINER: [failed]}
    would_credit = await carry_rental_change_passes(
        cycle, service, start, end, {MINER: None}, set(), NO_ROLLOUT, job_block=BLOCK
    )

    assert cycle[MINER] == [failed]
    assert await service.get(last_scored_result_vouch_key(MINER, NODE)) is not None
    # the row the enabled run would put in place of the failure, scored once the cycle is scored
    [(hotkey, credited, _extra)] = would_credit
    assert hotkey == MINER and credited.carried_for_rental_change and credited.is_rented

    async def scored(config, redis, snapshot, miner_hotkey, row):
        assert (snapshot, miner_hotkey, row) == ("snap", MINER, credited)
        return row.model_copy(update={"incentive": 0.25})

    monkeypatch.setattr(rental_price, "score_added_result", scored)
    with caplog.at_level("INFO"):
        await log_would_credit(would_credit, None, service, "snap")
        await log_would_credit(would_credit, None, service, None)

    logged = [r for r in caplog.records if "would credit" in r.getMessage()]
    assert [r.msg.extra["would_add_incentive"] for r in logged] == [0.25, None]


async def _one_cycle(enabled, monkeypatch, config, cycle_rates, previous, start, end):
    """One cycle from the same state: the node's real pass before it, then this cycle's rule failure and a control."""
    monkeypatch.setattr(settings, "RENTAL_CHANGE_CARRY_ENABLED", enabled)
    service = _redis_service()
    previous.sysbox_runtime = True
    await _previous_cycle(service, previous)
    cycle = {MINER: [_fail(GPU_USAGE)], "5Other": [_make_job("node-2", "H100", 8, is_rented=False)]}
    coldkeys = {MINER: None, "5Other": None}
    would_credit = await carry_rental_change_passes(
        cycle, service, start, end, coldkeys, set(), NO_ROLLOUT, job_block=BLOCK
    )
    standing, _withheld = await withhold_rental_change_verdicts(cycle, start, end, service, set())
    incentive = _make_incentive(config, cycle_rates, standing)
    incentive.total_gpu_model_count_map = settle_cycle_results(standing, {})
    incentive.calculate_mining_scores()
    if enabled:
        return incentive.miner_incentives[MINER]
    [(hotkey, credited, _extra)] = would_credit
    await service.set_portion_per_gpu_type(credited.gpu_model, cycle_rates.gpu_portions[credited.gpu_model])
    return (await score_added_result(config, service, incentive.get_snapshot(), hotkey, credited)).incentive


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "start,end,previous",
    [
        (_listed(), _owned(_listed(fillers={NODE: ["filler_a"]}), "lium"), _idle_pass),
        (_listed(), _listed(pods={NODE: ["p1"]}, pod_fields={"gpu_count": 8}), _idle_pass),
        (_listed(pods={NODE: ["p1"]}, pod_fields={"gpu_count": 8}), _listed(), _rented_pass),
    ],
    ids=["lium_filler_started", "pod_started", "pod_ended"],
)
async def test_the_would_credit_reward_is_what_the_enabled_cycle_pays(
    monkeypatch, rental_config, rates, start, end, previous  # noqa: F811
):
    inputs = (rental_config, rates)
    forecast = await _one_cycle(False, monkeypatch, *inputs, previous(), start, end)
    paid = await _one_cycle(True, monkeypatch, *inputs, previous(), start, end)

    assert forecast > 0
    assert paid == pytest.approx(forecast)
