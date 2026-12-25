"""DAH-8886: the newest check of a node counts for the cycle, the wave's own or a recheck's."""

import asyncio
import time

import pytest
from datura.requests.miner_requests import ExecutorSSHInfo
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse
from services.node_check_locks import NodeOfMiner
from services.task.availability import RunningOutageTally
from services.task.messages import GpuPowerLimitMessages, MachineSpecMessages, PortCountMessages
from services.task.models import VALIDATOR_REDIS_UNAVAILABLE, JobResult
from services.task.service import HeldReset, TaskService

from core.wave_node_results import (
    VERDICT_BETWEEN_WAVES_MAX_AGE_SECONDS,
    RecheckVerdicts,
    RecordedVerdict,
    WaveNodeResults,
    has_verdict_of_a_full_check,
)

BATCH = "2026-12-24 11:00:00"
NEXT_BATCH = "2026-12-24 11:15:00"
NODE = "0b0e6c0c-5f0e-4f5e-9d0a-2c1b7a3d4e5f"
GPU = "GPU-4f1c2d3e-0a1b-4c5d-8e9f-001122334455"
OTHER_GPU = "GPU-00000000-0000-4000-8000-000000000001"


def _result(
    *, passed: bool = True, run_id: int | None = None, rented: bool = False, batch: str = BATCH, gpu_uuid: str = GPU
) -> JobResult:
    return JobResult(
        spec={"gpu": {"count": 1, "details": [{"uuid": gpu_uuid}]}},
        executor_info=ExecutorSSHInfo(
            uuid=NODE, address="10.0.0.5", port=8080, ssh_username="root", ssh_port=2200,
            python_path="/usr/bin/python3", root_dir="/root/app",
        ),
        score=1.0 if passed else 0,
        job_score=1.0 if passed else 0,
        job_batch_id=batch,
        log_status="info" if passed else "error",
        log_text="x",
        gpu_model="NVIDIA H100 80GB HBM3" if passed else None,
        gpu_count=1 if passed else 0,
        is_rented=rented,
        run_id=run_id,
    )


def _recheck_verdicts() -> RecheckVerdicts:
    return RecheckVerdicts(lambda job_batch_id, node: None)


def _rows_counted_for_the_cycle(wave_results: WaveNodeResults, wave_rows: list[JobResult]) -> list[JobResult]:
    results_by_hotkey: dict[str, list[JobResult]] = {"miner-a": wave_rows} if wave_rows else {}
    wave_results.close()
    wave_results.merge_into(results_by_hotkey, {}, {"miner-a"})
    return results_by_hotkey.get("miner-a", [])


def test_a_recheck_that_ran_after_the_waves_check_replaces_the_waves_row() -> None:
    verdicts = _recheck_verdicts()
    wave_results = verdicts.open_wave_results(BATCH, None)
    failed_wave_row = _result(passed=False, run_id=1)

    verdicts.record(_result(run_id=2), "miner-a", "coldkey-a")

    [counted] = _rows_counted_for_the_cycle(wave_results, [failed_wave_row])
    assert counted.is_successful and counted.run_id == 2


def test_a_wave_check_that_ran_after_the_recheck_keeps_its_row() -> None:
    verdicts = _recheck_verdicts()
    wave_results = verdicts.open_wave_results(BATCH, None)
    verdicts.record(_result(passed=False, run_id=1), "miner-a", "coldkey-a")
    later_wave_row = _result(run_id=2)

    [counted] = _rows_counted_for_the_cycle(wave_results, [later_wave_row])

    assert counted is later_wave_row


def test_a_node_the_wave_left_to_its_recheck_gets_the_rechecks_row_under_the_waves_id() -> None:
    verdicts = _recheck_verdicts()
    wave_results = verdicts.open_wave_results(NEXT_BATCH, None)
    recheck_result = _result(run_id=1, batch=BATCH)

    verdicts.record(recheck_result, "miner-a", "coldkey-a")

    results_by_hotkey: dict[str, list[JobResult]] = {}
    coldkeys: dict[str, str | None] = {}
    wave_results.close()
    wave_results.merge_into(results_by_hotkey, coldkeys, {"miner-a"})
    [counted] = results_by_hotkey["miner-a"]
    assert counted.job_batch_id == NEXT_BATCH and recheck_result.job_batch_id == BATCH
    assert coldkeys == {"miner-a": "coldkey-a"}


def test_a_miner_answer_row_built_before_the_recheck_ended_gives_way_to_it() -> None:
    verdicts = _recheck_verdicts()
    wave_results = verdicts.open_wave_results(BATCH, None)
    row_from_the_miners_answer = _result(passed=False)
    recheck_result = _result(run_id=1)
    recheck_result.observed_at = row_from_the_miners_answer.observed_at + 1

    verdicts.record(recheck_result, "miner-a", "coldkey-a")

    assert wave_results.rows_without_a_newer_verdict("miner-a", [row_from_the_miners_answer]) == []


@pytest.mark.parametrize(
    ("recheck_gpu_uuid", "idle_checks_counted"),
    [(GPU, ["rental_probe", "verifyx"]), (OTHER_GPU, ["verifyx"])],
    ids=["the-same-cards", "other-cards"],
)
def test_a_later_pass_keeps_the_idle_checks_an_earlier_pass_of_the_same_cards_proved(
    recheck_gpu_uuid: str, idle_checks_counted: list[str]
) -> None:
    verdicts = _recheck_verdicts()
    wave_results = verdicts.open_wave_results(BATCH, None)
    wave_row = _result(run_id=1)
    wave_row.idle_checks_passed = ["rental_probe"]
    recheck_result = _result(run_id=2, gpu_uuid=recheck_gpu_uuid)
    recheck_result.idle_checks_passed = ["verifyx"]

    verdicts.record(recheck_result, "miner-a", "coldkey-a")

    [counted] = _rows_counted_for_the_cycle(wave_results, [wave_row])
    assert counted.idle_checks_passed == idle_checks_counted


def test_the_second_of_two_recheck_passes_keeps_the_idle_checks_of_the_first() -> None:
    verdicts = _recheck_verdicts()
    wave_results = verdicts.open_wave_results(BATCH, None)
    first_pass = _result(run_id=1)
    first_pass.idle_checks_passed = ["rental_probe"]

    verdicts.record(first_pass, "miner-a", "coldkey-a")
    verdicts.record(_result(run_id=2), "miner-a", "coldkey-a")

    [counted] = _rows_counted_for_the_cycle(wave_results, [])
    assert counted.run_id == 2 and counted.idle_checks_passed == ["rental_probe"]


def test_a_passed_recheck_drops_the_reset_held_for_the_waves_failure_of_that_miners_node() -> None:
    nodes_with_dropped_resets: list[tuple[str, NodeOfMiner]] = []
    verdicts = RecheckVerdicts(lambda job_batch_id, node: nodes_with_dropped_resets.append((job_batch_id, node)))
    verdicts.open_wave_results(BATCH, None)

    verdicts.record(_result(passed=False, run_id=1), "miner-a", "coldkey-a")
    verdicts.record(_result(run_id=2), "miner-a", "coldkey-a")

    assert nodes_with_dropped_resets == [(BATCH, NodeOfMiner("miner-a", NODE))]


def test_dropping_one_miners_held_resets_leaves_the_other_miners_reset_of_the_same_executor_id() -> None:
    task_service = TaskService.__new__(TaskService)
    other_miners_reset = HeldReset(NODE, {"miner_hotkey": "miner-b"})
    task_service.held_resets = {BATCH: [HeldReset(NODE, {"miner_hotkey": "miner-a"}), other_miners_reset]}

    task_service.drop_held_resets_of_node(BATCH, NodeOfMiner.of("miner-a", NODE))
    task_service.drop_held_resets_of_node(NEXT_BATCH, NodeOfMiner.of("miner-a", NODE))

    assert task_service.held_resets == {BATCH: [other_miners_reset]}


def test_a_verdict_recorded_after_the_wave_closed_waits_for_the_next_wave() -> None:
    verdicts = _recheck_verdicts()
    closed_wave_results = verdicts.open_wave_results(BATCH, None)
    closed_wave_results.close()

    verdicts.record(_result(run_id=1), "miner-a", "coldkey-a")
    next_wave_results = verdicts.open_wave_results(NEXT_BATCH, None)

    assert not closed_wave_results.has_verdict("miner-a", NODE)
    assert next_wave_results.has_verdict("miner-a", NODE)


def test_an_older_run_the_open_wave_left_out_does_not_count_for_the_next_wave() -> None:
    verdicts = _recheck_verdicts()
    wave_results = verdicts.open_wave_results(BATCH, None)
    verdicts.record(_result(passed=False, run_id=2), "miner-a", "coldkey-a")

    verdicts.record(_result(run_id=1), "miner-a", "coldkey-a")
    wave_results.close()
    next_wave_results = verdicts.open_wave_results(NEXT_BATCH, None)

    assert not next_wave_results.has_verdict("miner-a", NODE)


def test_a_later_failure_between_two_waves_replaces_the_earlier_pass_and_the_wave_checks_the_node() -> None:
    verdicts = _recheck_verdicts()
    verdicts.record(_result(run_id=1), "miner-a", "coldkey-a")
    verdicts.record(_result(passed=False, run_id=2), "miner-a", "coldkey-a")

    next_wave_results = verdicts.open_wave_results(NEXT_BATCH, None)

    assert not next_wave_results.has_verdict("miner-a", NODE)


def _rented_list(**lists: list[str]) -> RentedExecutorsResponse:
    return RentedExecutorsResponse(executors={}, **lists)


def test_a_pass_between_two_waves_does_not_count_for_a_node_the_next_wave_finds_rented() -> None:
    verdicts = _recheck_verdicts()
    verdicts.record(_result(run_id=1), "miner-a", "coldkey-a")
    rented_at_wave_start = RentedExecutorsResponse(executors={NODE: RentedExecutor.model_construct()})

    next_wave_results = verdicts.open_wave_results(NEXT_BATCH, rented_at_wave_start)

    assert not next_wave_results.has_verdict("miner-a", NODE)


def test_a_recheck_that_ends_in_a_wave_that_found_the_node_rented_does_not_count_for_it() -> None:
    verdicts = _recheck_verdicts()
    wave_results = verdicts.open_wave_results(
        NEXT_BATCH, RentedExecutorsResponse(executors={NODE: RentedExecutor.model_construct()})
    )

    verdicts.record(_result(run_id=1, batch=BATCH), "miner-a", "coldkey-a")

    assert not wave_results.has_verdict("miner-a", NODE)


def test_a_verdict_from_an_earlier_cycle_takes_maintenance_and_the_rental_pause_from_the_wave_it_counts_for() -> None:
    verdicts = _recheck_verdicts()
    recheck_result = _result(run_id=1, batch=BATCH)
    recheck_result.is_new_rentals_paused = True
    wave_results = verdicts.open_wave_results(NEXT_BATCH, _rented_list(maintenance_executor_ids=[NODE]))

    verdicts.record(recheck_result, "miner-a", "coldkey-a")

    [counted] = _rows_counted_for_the_cycle(wave_results, [])
    assert (counted.is_in_maintenance, counted.is_new_rentals_paused) == (True, False)


def test_a_verdict_from_an_earlier_cycle_takes_its_spot_tier_from_the_wave_it_counts_for() -> None:
    verdicts = _recheck_verdicts()
    wave_results = verdicts.open_wave_results(NEXT_BATCH, _rented_list(spot_executor_ids=[NODE]))

    verdicts.record(_result(run_id=1, batch=BATCH), "miner-a", "coldkey-a")

    [counted] = _rows_counted_for_the_cycle(wave_results, [])
    assert counted.is_spot is True
    assert counted.spec["is_spot"] is True


def test_a_verdict_of_the_waves_own_cycle_is_paid_by_the_list_the_wave_started_with() -> None:
    verdicts = _recheck_verdicts()
    recheck_that_read_a_later_list = _result(run_id=1, batch=BATCH)
    recheck_that_read_a_later_list.is_new_rentals_paused = True
    wave_results = verdicts.open_wave_results(BATCH, _rented_list(maintenance_executor_ids=[NODE]))

    verdicts.record(recheck_that_read_a_later_list, "miner-a", "coldkey-a")

    [counted] = _rows_counted_for_the_cycle(wave_results, [])
    assert (counted.is_in_maintenance, counted.is_new_rentals_paused) == (True, False)


def test_a_verdict_reached_under_another_listing_than_the_miner_gave_the_wave_does_not_count() -> None:
    verdicts = _recheck_verdicts()
    wave_results = verdicts.open_wave_results(BATCH, None)
    listed_for_the_wave = _result().executor_info.model_copy(update={"price_per_gpu": 2.5})
    wave_results.note_listings_the_miner_gave_the_wave("miner-a", [listed_for_the_wave])

    verdicts.record(_result(run_id=1), "miner-a", "coldkey-a")

    assert not wave_results.has_verdict("miner-a", NODE)


@pytest.mark.parametrize(
    "changed_field",
    [
        {"price_per_gpu": 2.5},
        {"address": "10.0.0.6"},
        {"ssh_port": 2201},
        {"port_range": "40000-40010"},
        {"port_mappings": '[[40000, 40000]]'},
        {"expected_ssh_host_key": "AAAAC3NzaC1lZDI1NTE5AAAAIHostKeyOfAnotherMachine"},
    ],
)
def test_a_verdict_the_wave_holds_is_dropped_when_the_miner_gives_the_wave_another_listing(
    changed_field: dict[str, float | str | int],
) -> None:
    verdicts = _recheck_verdicts()
    wave_results = verdicts.open_wave_results(BATCH, None)
    verdicts.record(_result(run_id=1), "miner-a", "coldkey-a")

    wave_results.note_listings_the_miner_gave_the_wave(
        "miner-a", [_result().executor_info.model_copy(update=changed_field)]
    )

    assert not wave_results.has_verdict("miner-a", NODE)


@pytest.mark.parametrize("passed_between_two_waves", [True, False])
def test_only_a_pass_carried_from_between_two_waves_is_dropped_for_a_node_the_miner_lists_no_more(
    passed_between_two_waves: bool,
) -> None:
    verdicts = _recheck_verdicts()
    if passed_between_two_waves:
        verdicts.record(_result(run_id=1), "miner-a", "coldkey-a")
    wave_results = verdicts.open_wave_results(NEXT_BATCH, None)
    if not passed_between_two_waves:
        verdicts.record(_result(run_id=1, batch=NEXT_BATCH), "miner-a", "coldkey-a")

    wave_results.note_listings_the_miner_gave_the_wave("miner-a", [])

    assert wave_results.has_verdict("miner-a", NODE) is not passed_between_two_waves


def test_a_verdict_of_a_miner_the_wave_does_not_ask_is_not_the_waves_to_count() -> None:
    verdicts = _recheck_verdicts()
    wave_results = verdicts.open_wave_results(BATCH, None)
    wave_results.note_miners_the_wave_asks(frozenset({"miner-b"}))

    verdicts.record(_result(run_id=1), "miner-a", "coldkey-a")

    assert not wave_results.has_verdict("miner-a", NODE)


def test_a_pass_older_than_one_cycle_does_not_count_for_the_next_wave(monkeypatch: pytest.MonkeyPatch) -> None:
    verdicts = _recheck_verdicts()
    verdicts.record(_result(run_id=1), "miner-a", "coldkey-a")
    more_than_one_cycle_later = time.monotonic() + VERDICT_BETWEEN_WAVES_MAX_AGE_SECONDS + 1
    monkeypatch.setattr("core.wave_node_results.time.monotonic", lambda: more_than_one_cycle_later)

    next_wave_results = verdicts.open_wave_results(NEXT_BATCH, None)

    assert not next_wave_results.has_verdict("miner-a", NODE)


def test_a_recheck_of_a_rented_node_never_replaces_the_waves_row() -> None:
    verdicts = _recheck_verdicts()
    wave_results = verdicts.open_wave_results(BATCH, None)

    verdicts.record(_result(run_id=1, rented=True), "miner-a", "coldkey-a")

    assert not wave_results.has_verdict("miner-a", NODE)


def test_a_verdict_from_an_earlier_cycle_takes_its_filler_averages_from_the_wave_it_counts_for() -> None:
    verdicts = _recheck_verdicts()
    recheck_result = _result(run_id=1, batch=BATCH)
    recheck_result.filler_revenue_per_gpu_hour = 0.5
    recheck_result.filler_revenue_usd_per_hour = 12.0
    wave_whose_list_has_no_filler_average = verdicts.open_wave_results(NEXT_BATCH, _rented_list(spot_executor_ids=[NODE]))

    verdicts.record(recheck_result, "miner-a", "coldkey-a")

    [counted] = _rows_counted_for_the_cycle(wave_whose_list_has_no_filler_average, [])
    assert (counted.filler_revenue_per_gpu_hour, counted.filler_revenue_usd_per_hour) == (None, None)


def test_a_verdict_of_a_miner_the_wave_did_not_ask_adds_no_row_to_the_cycle() -> None:
    wave_results = _recheck_verdicts().open_wave_results(BATCH, None)
    wave_results.accept(RecordedVerdict(_result(run_id=1), "miner-left-the-wave", "coldkey", 0.0))
    results_by_hotkey: dict[str, list[JobResult]] = {}
    wave_results.close()

    wave_results.merge_into(results_by_hotkey, {}, {"miner-a"})

    assert results_by_hotkey == {}


def test_a_wave_check_without_a_verdict_does_not_count_as_the_waves_check_of_the_node() -> None:
    wave_results = _recheck_verdicts().open_wave_results(BATCH, None)
    lost_session = _result(passed=False)
    lost_session.session_lost_in_port_check = True
    ended_by_the_validators_redis = _result(passed=False)
    ended_by_the_validators_redis.failure_reason_code = VALIDATOR_REDIS_UNAVAILABLE

    wave_results.record_node_checked_by_wave(lost_session, "miner-a")
    wave_results.record_node_checked_by_wave(ended_by_the_validators_redis, "miner-a")

    assert not wave_results.was_checked_by_wave("miner-a", NODE)


def test_the_waves_check_of_one_miners_node_is_not_the_check_of_another_miners_node_with_that_id() -> None:
    wave_results = _recheck_verdicts().open_wave_results(BATCH, None)

    wave_results.record_node_checked_by_wave(_result(), "miner-a")

    assert wave_results.was_checked_by_wave("miner-a", NODE)
    assert not wave_results.was_checked_by_wave("miner-b", NODE)


@pytest.mark.asyncio
async def test_the_wave_waits_for_the_recheck_of_a_node_it_yielded() -> None:
    wave_results = _recheck_verdicts().open_wave_results(BATCH, None)
    yielded_node = NodeOfMiner.of("miner-a", NODE)
    wave_results.note_node_yielded_to_recheck(yielded_node)
    wait = asyncio.create_task(wave_results.wait_for_rechecks_of_yielded_nodes(max_seconds=60))
    await asyncio.sleep(0)
    waited_while_the_recheck_ran = not wait.done()

    wave_results.note_recheck_of_node_ended(yielded_node, wave_checks_node_left_without_verdict=False)
    await asyncio.wait_for(wait, timeout=1)

    assert waited_while_the_recheck_ran


@pytest.mark.asyncio
async def test_the_wait_for_a_yielded_nodes_recheck_ends_at_its_limit() -> None:
    wave_results = _recheck_verdicts().open_wave_results(BATCH, None)
    wave_results.note_node_yielded_to_recheck(NodeOfMiner.of("miner-a", NODE))

    await asyncio.wait_for(wave_results.wait_for_rechecks_of_yielded_nodes(max_seconds=0.01), timeout=1)


def test_a_verdict_of_a_node_with_a_gpu_banned_at_wave_start_is_left_to_the_waves_own_check() -> None:
    verdicts = _recheck_verdicts()
    wave_results = verdicts.open_wave_results(BATCH, _rented_list(banned_guids=[GPU]))

    verdicts.record(_result(run_id=1), "miner-a", "coldkey-a")

    assert not wave_results.has_verdict("miner-a", NODE)


def test_a_verdict_reached_under_another_gpu_splitting_rule_than_the_waves_is_left_to_the_waves_own_check() -> None:
    verdicts = _recheck_verdicts()
    wave_results = verdicts.open_wave_results(
        BATCH, RentedExecutorsResponse(executors={}, gpu_splitting_config={NODE: 2})
    )

    verdicts.record(_result(run_id=1, batch=BATCH), "miner-a", "coldkey-a")

    assert not wave_results.has_verdict("miner-a", NODE)


@pytest.mark.parametrize(
    "banned_at_wave_start",
    [
        {"banned_provider_guids": [GPU]},
        {"banned_guids": [OTHER_GPU]},
        {"banned_hotkeys": ["miner-a"]},
        {"banned_coldkeys": ["coldkey-a"]},
        {"banned_executor_ids": [NODE]},
    ],
    ids=["provider-card", "card-only-the-kernel-reported", "hotkey", "coldkey", "node"],
)
def test_a_verdict_from_an_earlier_cycle_of_a_provider_the_wave_finds_banned_is_left_to_the_waves_own_check(
    banned_at_wave_start: dict[str, list[str]],
) -> None:
    verdicts = _recheck_verdicts()
    recheck_result = _result(run_id=1, batch=BATCH)
    recheck_result.kernel_gpu_uuids_read = [OTHER_GPU]
    wave_results = verdicts.open_wave_results(NEXT_BATCH, _rented_list(**banned_at_wave_start))

    verdicts.record(recheck_result, "miner-a", "coldkey-a")

    assert not wave_results.has_verdict("miner-a", NODE)


@pytest.mark.parametrize(
    "reason_of_a_withheld_verdict",
    [
        PortCountMessages.VERDICT_WITHHELD_PORT_CHECK_DEFERRED.reason,
        GpuPowerLimitMessages.TIER_STATE_UNKNOWN.reason,
        MachineSpecMessages.SCRAPE_GPU_RESET_IN_PROGRESS.reason,
    ],
)
def test_a_check_that_withheld_its_verdict_is_no_full_check(reason_of_a_withheld_verdict: str) -> None:
    withheld = _result(passed=False, run_id=1)
    withheld.failure_reason_code = reason_of_a_withheld_verdict

    assert not has_verdict_of_a_full_check(withheld)


@pytest.mark.asyncio
@pytest.mark.parametrize("recheck_gave_a_verdict", [True, False])
async def test_the_wave_checks_a_yielded_node_itself_only_when_its_recheck_gave_no_verdict(
    recheck_gave_a_verdict: bool,
) -> None:
    verdicts = _recheck_verdicts()
    wave_results = verdicts.open_wave_results(BATCH, None)
    yielded_node = NodeOfMiner.of("miner-a", NODE)
    wave_results.note_node_yielded_to_recheck(yielded_node)
    left_to_the_wave = asyncio.create_task(
        wave_results.recheck_leaves_yielded_node_to_the_wave(yielded_node, max_seconds=60)
    )
    await asyncio.sleep(0)
    if recheck_gave_a_verdict:
        verdicts.record(_result(passed=False, run_id=1), "miner-a", "coldkey-a")

    wave_results.note_recheck_of_node_ended(yielded_node, wave_checks_node_left_without_verdict=True)

    assert await asyncio.wait_for(left_to_the_wave, timeout=1) is not recheck_gave_a_verdict


@pytest.mark.asyncio
async def test_a_new_nodes_first_pass_never_leaves_the_node_to_the_wave() -> None:
    wave_results = _recheck_verdicts().open_wave_results(BATCH, None)
    yielded_node = NodeOfMiner.of("miner-a", NODE)
    wave_results.note_node_yielded_to_recheck(yielded_node)
    left_to_the_wave = asyncio.create_task(
        wave_results.recheck_leaves_yielded_node_to_the_wave(yielded_node, max_seconds=60)
    )
    await asyncio.sleep(0)

    wave_results.note_recheck_of_node_ended(yielded_node, wave_checks_node_left_without_verdict=False)

    assert await asyncio.wait_for(left_to_the_wave, timeout=1) is False


@pytest.mark.asyncio
async def test_the_waves_check_of_a_yielded_node_stops_waiting_for_its_recheck_at_its_limit() -> None:
    wave_results = _recheck_verdicts().open_wave_results(BATCH, None)
    yielded_node = NodeOfMiner.of("miner-a", NODE)
    wave_results.note_node_yielded_to_recheck(yielded_node)

    left_to_the_wave = await wave_results.recheck_leaves_yielded_node_to_the_wave(yielded_node, 0.01)

    assert not left_to_the_wave


def test_a_pass_carried_from_between_two_waves_is_no_reading_of_what_the_validator_reaches_now() -> None:
    verdicts = _recheck_verdicts()
    passed_between_waves = _result(run_id=1)
    passed_between_waves.availability_errors = []
    verdicts.record(passed_between_waves, "miner-a", "coldkey-a")
    wave_results = verdicts.open_wave_results(NEXT_BATCH, None)
    [carried] = _rows_counted_for_the_cycle(wave_results, [])
    tally = RunningOutageTally(NEXT_BATCH)

    tally.add([carried], "miner-a")

    assert carried.carried_from_between_waves
    assert tally.checked_count == 0
