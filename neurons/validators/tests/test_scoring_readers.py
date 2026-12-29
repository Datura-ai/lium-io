"""Readers sharing validation rows and cached estimates across validator versions."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from incentive.config import IncentiveConfig
from incentive.rental_models import RentalPriceSnapshot
from incentive.scoring import ScoringInputs, calculate_incentive
from payload_models.payloads import GetEstimateRequest
from test_executor_rollout_grace import J0, _open_window
from test_rental_change_credit import _carry, _previous_cycle, _rented_pass
from test_rental_change_withheld import GPU_USAGE, MINER, NODE, _fail, _listed
from test_rented_host_gpu_fault_reset import _redis_service

from clients.compute_client import ComputeClient, OutgoingMessages
from core.config import settings
from core.miner_wave import WaveResults
from core.miner_wave import SettledWave
from core.validator import settle_cycle_results
from services.executor_rollout import log_would_credit
from services.redis_service import (
    INCENTIVE_SNAPSHOT_KEY,
    last_scored_result_key,
    last_scored_result_vouch_key,
)

pytest_plugins = ["fixtures.incentive_fixtures"]
pytestmark = pytest.mark.asyncio
GPU = "NVIDIA H200"

# Pre-refactor Redis payloads, omitting default fields from the validation row.
PREVIOUS_PASS = {
    "spec": {},
    "executor_info": {
        "uuid": "node-1",
        "address": "203.0.113.5",
        "port": 8080,
        "ssh_username": "root",
        "ssh_port": 2200,
        "python_path": "/usr/bin/python3",
        "root_dir": "/root/app",
    },
    "score": 1.0,
    "job_score": 1.0,
    "job_batch_id": "b0",
    "log_status": "info",
    "log_text": "ok",
    "gpu_model": "H100",
    "gpu_count": 8,
    "is_rented": True,
    "rented_gpu_count": 8,
    "rental_pod_ids": ["p1"],
}
PREVIOUS_SNAPSHOT = {
    "epoch_subnet_emission": 90000.0,
    "rental_share": 0.01,
    "burn_share": 0.86,
    "mining": {
        "total_gpu_count": 8,
        "total_mining_score": 0.2,
        "total_gpu_model_count_map": {GPU: 8},
    },
    "rental": {
        "total_rental_cost": 16.0,
        "by_bucket": {
            "H200·8": {
                "unrented_count": 8,
                "max_cap": 16,
                "cap_multiplier": 1.0,
                "weighted_rate_sum": 16.0,
            }
        },
        "unbucketed_rental_cost": 0.0,
    },
}


async def test_previous_rented_pass_is_credited_as_idle_after_upgrade(monkeypatch):
    monkeypatch.setattr(settings, "RENTAL_CHANGE_CARRY_ENABLED", True)
    service = _redis_service()
    await _previous_cycle(service, _rented_pass())
    key = last_scored_result_key(MINER, NODE)
    written = json.loads(await service.get(key))
    previous = PREVIOUS_PASS.copy()
    assert previous.pop("executor_info").items() <= written["executor_info"].items()
    assert previous.items() <= written.items()
    await service.set(key, json.dumps(PREVIOUS_PASS))
    start = _listed(pods={NODE: ["p1"]}, pod_fields={"gpu_count": 8})

    [credit] = await _carry([_fail(GPU_USAGE)], start, _listed(), service)

    assert credit.carried_for_rental_change
    assert (credit.job_batch_id, credit.score, credit.gpu_count) == ("batch-1", 1.0, 8)
    assert (credit.is_rented, credit.rental_pod_ids, credit.rented_gpu_count) == (False, [], 0)
    assert await service.get(last_scored_result_vouch_key(MINER, NODE)) is None


async def test_connector_reads_previous_snapshot_and_live_rates_and_policy(
    monkeypatch, mock_settings
):
    monkeypatch.setattr(settings, "incentive", IncentiveConfig(algorithm="rental_price"))
    service = _redis_service()
    await service.set(INCENTIVE_SNAPSHOT_KEY, json.dumps(PREVIOUS_SNAPSHOT))
    client = ComputeClient.__new__(ComputeClient)
    client.logging_extra = {}
    client.lock = asyncio.Lock()
    client.message_queue = OutgoingMessages()
    client.container_service = SimpleNamespace(redis_service=service)

    for portion, skip_penalty, multiplier in ((0.3, True, 1), (0.6, True, 1), (0.6, False, 0.8)):
        monkeypatch.setattr(settings, "SKIP_COLLATERAL_PENALTY", skip_penalty)
        await service.set_portion_per_gpu_type(GPU, portion)
        request = GetEstimateRequest(
            request_id=f"{portion}:{skip_penalty}",
            gpu_model=GPU,
            gpu_count=2,
            is_rented=True,
            collateral_deposited=False,
        )
        await client._handle_get_estimate(request)

        response = client.message_queue[-1]
        assert response.request_id == request.request_id
        assert response.estimate["total_gpu_count"] == 10
        assert response.estimate["gpu_portion"] == portion
        assert response.estimate["mining_score"] == pytest.approx(portion * 2 / 10 * multiplier)
    assert (
        client.message_queue[1].estimate["incentive"]
        > client.message_queue[0].estimate["incentive"]
    )
    assert await service.get_incentive_snapshot() == PREVIOUS_SNAPSHOT
    await service.set_incentive_snapshot(RentalPriceSnapshot.model_validate(PREVIOUS_SNAPSHOT))
    assert await service.get_incentive_snapshot() == {**PREVIOUS_SNAPSHOT, "miner_pool_ratio": None}


@pytest.fixture
def rental_validator(validator_with_mocks, monkeypatch):
    validator_with_mocks.incentive = IncentiveConfig(algorithm="rental_price")
    validator_with_mocks.redis_service.get_portion_per_gpu_type = AsyncMock(return_value=0.5)
    prices = AsyncMock()
    prices.get_tao_price.return_value = 500.0
    prices.get_alpha_rate.return_value = 0.5
    prices.get_miner_pool_ratio.return_value = 0.455
    monkeypatch.setattr("core.validator.cycle_prices", prices)
    return validator_with_mocks


async def test_would_credit_estimate_uses_current_exclusions(
    rental_validator, create_job_result, monkeypatch, caplog
):
    node = create_job_result(gpu_model=GPU, gpu_count=2)
    node.is_rented = True
    snapshot = RentalPriceSnapshot.model_validate(PREVIOUS_SNAPSHOT)
    credit = [(MINER, node, {})]

    with caplog.at_level("INFO"):
        for excluded in ("", MINER):
            monkeypatch.setattr(settings, "SCORING_EXCLUDED_HOTKEYS", excluded)
            await log_would_credit(
                credit, rental_validator.incentive, rental_validator.redis_service, snapshot
            )

    logged = [
        record.msg.extra["would_add_incentive"]
        for record in caplog.records
        if "would credit" in record.getMessage()
    ]
    assert logged[0] > 0
    assert logged[1] == 0
    assert node.incentive is None


async def test_rollout_withheld_gpus_count_for_mining_but_not_for_estimates(
    rental_validator, create_job_result, create_neuron_info
):
    paid = create_job_result(gpu_model=GPU, gpu_count=2, executor_id="paid")
    paid.is_rented = True
    held = create_job_result(gpu_model=GPU, gpu_count=6, executor_id="held", score=0.0)
    held.failure_reason_code = "EXECUTOR_SSH_UNREACHABLE"
    start = SimpleNamespace(
        inputs=SimpleNamespace(job_block=J0, job_batch_id=paid.job_batch_id),
        rented_executors=_listed(),
    )
    wave = WaveResults({"miner": [paid, held]}, {"miner": "owner"}, 0)
    rental_validator.rollout.record_withheld_verdicts = AsyncMock()

    settled, _ = await rental_validator.settle_wave(start, wave, None, _open_window())
    inputs, _ = await rental_validator.prepare_scoring([create_neuron_info(2, "miner")], settled)
    scored = calculate_incentive(inputs)

    assert len(settled.withheld_results) == 1
    assert settled.total_gpu_model_count_map == {GPU: 8}
    [row] = scored.publication_results(scored_at=None)["miner"]
    assert row.total_gpu_count == 8
    assert row.mining_score == pytest.approx(0.5 * 2 / 8)
    assert scored.snapshot.mining.total_gpu_model_count_map == {GPU: 2}


async def test_spot_refresh_between_settlement_and_scoring_preserves_both_counts(
    rental_validator, create_job_result, create_neuron_info, monkeypatch
):
    secure = create_job_result(gpu_model=GPU, gpu_count=2, executor_id="secure")
    spot = create_job_result(gpu_model=GPU, gpu_count=6, executor_id="spot")
    secure.is_rented = spot.is_rented = True
    spot.is_spot = spot.is_on_spot_pay_list = True
    rows = {"miner": [secure, spot]}
    monkeypatch.setattr(settings, "ENABLE_SPOT_RENTAL_INCENTIVE", False)
    settled = SettledWave(rows, [], settle_cycle_results(rows, {}), [])

    monkeypatch.setattr(settings, "ENABLE_SPOT_RENTAL_INCENTIVE", True)
    inputs, _ = await rental_validator.prepare_scoring([create_neuron_info(2, "miner")], settled)
    monkeypatch.setattr(settings, "ENABLE_SPOT_RENTAL_INCENTIVE", False)
    scored = calculate_incentive(inputs)

    assert inputs.total_gpu_model_count_map == {GPU: 2}
    assert scored.publication_results(scored_at=None)["miner"][1].mining_score == pytest.approx(
        0.5 * 6 / 2 * 0.5
    )
    assert scored.snapshot.mining.total_gpu_model_count_map == {GPU: 8}


async def test_split_without_collateral_replays_one_uptime_read_and_private_fields(
    rental_validator, create_job_result, create_neuron_info
):
    node = create_job_result(
        gpu_model=GPU, gpu_count=8, executor_id="split", collateral_deposited=False
    )
    node.is_rented = node.supports_gpu_splitting = True
    node.rented_gpu_count = 4
    node.gpu_splitting_min_count = 1
    node.carried_for_rental_change = True
    node.observed_at = 12.5
    node.incentive_logs = ["earlier"]
    settled = SettledWave({"miner": [node]}, [], {GPU: 8}, [])
    service = rental_validator.redis_service
    service.get_executor_uptime = AsyncMock(return_value=60)

    inputs, _ = await rental_validator.prepare_scoring([create_neuron_info(2, "miner")], settled)
    saved = inputs.model_dump_json()
    saved_node = json.loads(saved)["results_by_hotkey"]["miner"][0]
    assert saved_node["carried_for_rental_change"] is True
    assert saved_node["observed_at"] == 12.5
    assert saved_node["incentive_logs"] == ["earlier"]
    replay = ScoringInputs.model_validate_json(saved)
    scored = calculate_incentive(replay)

    assert replay.rates.miner_pool_ratio == 0.455
    assert replay.results_by_hotkey == inputs.results_by_hotkey
    assert scored == calculate_incentive(inputs)
    service.get_executor_uptime.assert_awaited_once_with(node.executor_info)
    service.get_portion_per_gpu_type.assert_awaited_once_with(GPU)
    [row] = scored.publication_results(scored_at=None)["miner"]
    assert row.fixed_ratio == 0.455
    assert scored.snapshot.miner_pool_ratio == 0.455
    assert row.uptime_multiplier == pytest.approx(0.9)
    assert row.mining_score == pytest.approx(0.5 * 4 / 8 * 0.9)
    assert row.incentive_idle > 0
    assert row.incentive_rented > 0
    for field in ("gpu_portions", "uptime_minutes"):
        missing = inputs.rates.model_copy(update={field: {}})
        with pytest.raises(KeyError):
            calculate_incentive(inputs.model_copy(update={"rates": missing}))


async def test_default_algorithm_captures_rates_for_unlisted_model(
    validator_with_mocks, create_job_result, create_neuron_info
):
    model = "Unknown GPU"
    node = create_job_result(gpu_model=model, gpu_count=2)
    settled = SettledWave({"miner": [node]}, [], {model: 2}, [])

    inputs, _ = await validator_with_mocks.prepare_scoring(
        [create_neuron_info(2, "miner")], settled
    )
    scored = calculate_incentive(inputs)

    assert inputs.rates.miner_pool_ratio is None
    assert inputs.rates.gpu_portions == {model: 0.1}
    assert scored.publication_results(scored_at=None)["miner"][0].mining_score == pytest.approx(0.1)


async def test_debug_miner_without_uid_or_coldkey_replays_as_a_regular_miner(
    rental_validator, create_job_result, monkeypatch
):
    monkeypatch.setattr(settings, "DRY_RUN", True)
    monkeypatch.setattr(settings.debug, "MINER_ADDRESS", "127.0.0.1")
    monkeypatch.setattr(settings.debug, "MINER_PORT", 8000)
    monkeypatch.setattr(settings.debug, "MINER_HOTKEY", "miner")
    monkeypatch.setattr(settings.debug, "MINER_UID", None)
    monkeypatch.setattr(settings.debug, "MINER_COLDKEY", None)
    node = create_job_result(gpu_model=GPU, gpu_count=2)
    node.is_rented = True
    settled = SettledWave({"miner": [node]}, [], {GPU: 2}, [])

    inputs, _ = await rental_validator.prepare_scoring([settings.get_debug_miner()], settled)
    replay = ScoringInputs.model_validate_json(inputs.model_dump_json())
    scored = calculate_incentive(replay)

    assert replay.miners[0].uid is None
    assert replay.miners[0].coldkey is None
    assert scored.cycle_scores["miner"] > 0
    assert scored == calculate_incentive(inputs)


async def test_gpu_portion_is_shared_by_model_and_refreshed_next_cycle(
    rental_validator, create_neuron_info, create_job_result
):
    miners = [create_neuron_info(1, "first"), create_neuron_info(2, "second")]
    rows = {}
    for miner in miners:
        node = create_job_result(gpu_model=GPU, gpu_count=2, executor_id=miner.hotkey)
        node.is_rented = True
        rows[miner.hotkey] = [node]
    settled = SettledWave(rows, [], {GPU: 4}, [])
    lookup = rental_validator.redis_service.get_portion_per_gpu_type
    lookup.side_effect = [0.2, 0.202]

    first, _ = await rental_validator.prepare_scoring(miners, settled)
    lookup.assert_awaited_once_with(GPU)
    second, _ = await rental_validator.prepare_scoring(miners, settled)
    assert lookup.await_count == 2

    for inputs, portion in ((first, 0.2), (second, 0.202)):
        assert inputs.rates.gpu_portions == {GPU: portion}
        scored = calculate_incentive(inputs)
        assert scored.cycle_scores["first"] == scored.cycle_scores["second"] > 0
        for batch in scored.publication_results(None).values():
            assert batch[0].gpu_portion == portion
        assert calculate_incentive(ScoringInputs.model_validate_json(inputs.model_dump_json())) == scored
