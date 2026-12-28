import json
import logging
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from clients.referral_feed_client import ReferralFeedClient
from core.config import settings, shared_client
from core.miner_wave import SettledWave
from incentive import config
from incentive.config import IncentiveConfig
from incentive.policy import ScoringPolicy
from incentive.rates import ScoringRates
from incentive.scoring import ScoringInputs, ScoringMiner, calculate_incentive

pytest_plugins = ["fixtures.incentive_fixtures"]


def test_disabled_nan_referral_share_survives_json_replay(monkeypatch):
    monkeypatch.setattr(settings, "REFERRAL_EMISSION_SHARE", float("nan"))

    saved = ScoringPolicy.current().model_dump_json()

    assert ScoringPolicy.model_validate_json(saved).referral_emission_share == 0.0


@pytest.fixture
def rental_inputs(monkeypatch, create_job_result):
    model = "NVIDIA H200"
    node = create_job_result(gpu_model=model, gpu_count=1)
    node.nvidia_driver_version = "580.99.01"
    node.executor_info.price_per_gpu = 2.0
    monkeypatch.setattr(settings, "MIN_NVIDIA_DRIVER_VERSION", "580.00.00")
    monkeypatch.setattr(settings, "NVIDIA_DRIVER_BRANCH_FLOOR_ENFORCE", "off")
    market = shared_client.config.model_copy(update={"machine_prices_p90": {model: 2.0}})
    monkeypatch.setattr(shared_client, "_config", market)
    return ScoringInputs(
        config=IncentiveConfig(algorithm="rental_price"),
        policy=ScoringPolicy.current(),
        rates=ScoringRates(
            gpu_portions={model: 0.5}, uptime_minutes={}, tao_price=500.0, alpha_rate=0.5,
            miner_pool_ratio=0.5, referral_weights={},
        ),
        miners=[ScoringMiner(uid=1, hotkey="miner", coldkey="owner")],
        results_by_hotkey={"miner": [node]},
        total_gpu_model_count_map={model: 1},
    )


def test_saved_cycle_runs_without_validator_settings_or_network(rental_inputs, tmp_path):
    replay = """
import json
import sys

def reject_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        raise AssertionError(event)

sys.addaudithook(reject_network)
from incentive.rates import ScoringRates
from incentive.scoring import ScoringInputs, calculate_incentive

inputs = ScoringInputs.model_validate_json(sys.stdin.buffer.read())
scored = calculate_incentive(inputs)
assert not {"core.config", "core.validator", "services.task.service"}.intersection(sys.modules)
print(json.dumps(scored.cycle_scores))
"""
    process = subprocess.run(
        [sys.executable, "-c", replay],
        cwd=tmp_path,
        env={"HOME": str(tmp_path), "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
        input=rental_inputs.model_dump_json().encode(),
        capture_output=True,
        timeout=30,
    )

    assert process.returncode == 0, process.stderr.decode()
    assert json.loads(process.stdout)["miner"] > 0


def test_replay_uses_saved_policy_after_config_refresh(monkeypatch, rental_inputs, caplog):
    inputs = rental_inputs
    market = shared_client.config
    model = "NVIDIA H200"
    caplog.set_level(logging.INFO, logger="incentive.utils")
    original = calculate_incentive(inputs)

    monkeypatch.setitem(market.machine_prices_p90, model, 0.1)
    monkeypatch.delitem(config.BASE_GPU_MAP, model)
    monkeypatch.setattr(settings, "MIN_NVIDIA_DRIVER_VERSION", "600.00.00")
    monkeypatch.setattr(settings, "SCORING_EXCLUDED_HOTKEYS", "miner")
    replay = ScoringInputs.model_validate_json(inputs.model_dump_json())
    repeated = calculate_incentive(replay)

    assert original.cycle_scores["miner"] > 0
    assert repeated == original
    assert not any(str(r.msg).startswith("Incentive_results") for r in caplog.records)


@pytest.mark.asyncio
async def test_replay_uses_captured_referrals_and_burner_ownership(
    validator_with_mocks, create_neuron_info, create_job_result, monkeypatch
):
    validator = validator_with_mocks
    monkeypatch.setattr(settings, "NEW_BURNERS", [100])
    monkeypatch.setattr(settings, "BURNER_COLDKEYS", {100: "owner"})
    monkeypatch.setattr(settings, "REFERRAL_EMISSION_SHARE", 0.1)
    feed = AsyncMock(return_value={"referrer": 2.0})
    monkeypatch.setattr(ReferralFeedClient, "get_weights", feed)
    miners = [
        create_neuron_info(100, "burner", "owner"),
        create_neuron_info(2, "miner"),
        create_neuron_info(3, "referrer"),
    ]
    settled = SettledWave({"miner": [create_job_result()]}, [], {"H100": 1}, [])
    inputs, _ = await validator.prepare_scoring(miners, settled)
    inputs = await validator.read_referral_weights(inputs, epoch=100)
    saved = inputs.model_dump_json()

    first = calculate_incentive(inputs)
    monkeypatch.setattr(settings, "BURNER_COLDKEYS", {100: "changed"})
    monkeypatch.setattr(settings, "REFERRAL_EMISSION_SHARE", 0.0)
    feed.side_effect = AssertionError("replay requested the referral feed")
    replay = calculate_incentive(ScoringInputs.model_validate_json(saved))

    feed.assert_awaited_once()
    assert first == replay
    assert first.cycle_scores == pytest.approx({
        "burner": inputs.policy.total_burn_emission - 0.1,
        "miner": 1 - inputs.policy.total_burn_emission,
        "referrer": 0.1,
    })


@pytest.mark.parametrize(("gate_on", "kernel", "paid"), [
    (False, "6.8.0-149-generic", True),
    (True, "6.8.0-149-generic", False),
    (True, "7.0.0-44-generic", True),
])
def test_the_old_kernel_gate_decides_the_idle_payout(rental_inputs, gate_on, kernel, paid):
    # DAH-7683
    node = rental_inputs.results_by_hotkey["miner"][0]
    node.spec = {**(node.spec or {}), "kernel": kernel}
    policy = rental_inputs.policy.model_copy(update={"enforce_min_kernel": gate_on})

    scored = calculate_incentive(rental_inputs.model_copy(update={"policy": policy}))

    assert (scored.results_by_hotkey["miner"][0].incentive > 0) is paid
