"""DAH-8032: with the scheduler on, sync() still refreshes the miners and sets weights but runs no wave."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from core.validator import Validator


class WaveGateReached(Exception):
    pass


def build_validator_up_to_the_wave_gate() -> Validator:
    validator = Validator.__new__(Validator)
    validator.default_extra = {}
    validator.subtensor_client = MagicMock(
        get_miners=AsyncMock(return_value=[]),
        should_set_weights=AsyncMock(return_value=False),
        get_current_block=MagicMock(return_value=123456),
    )
    validator.an_operator_asked_for_a_cycle_now = AsyncMock(side_effect=WaveGateReached)
    return validator


@pytest.mark.asyncio
async def test_sync_with_the_scheduler_on_returns_before_the_wave(monkeypatch):
    monkeypatch.setattr("core.config.settings.VALIDATOR_SCHEDULER_ENABLED", True)
    monkeypatch.setattr("core.config.settings.DRY_RUN", False)
    validator = build_validator_up_to_the_wave_gate()

    await validator.sync()

    validator.subtensor_client.should_set_weights.assert_awaited_once()
    validator.an_operator_asked_for_a_cycle_now.assert_not_awaited()


@pytest.mark.asyncio
async def test_sync_under_dry_run_runs_the_wave_although_the_scheduler_flag_is_on(monkeypatch):
    monkeypatch.setattr("core.config.settings.VALIDATOR_SCHEDULER_ENABLED", True)
    monkeypatch.setattr("core.config.settings.DRY_RUN", True)
    validator = build_validator_up_to_the_wave_gate()

    await validator.sync()

    validator.an_operator_asked_for_a_cycle_now.assert_awaited_once()


@pytest.mark.asyncio
async def test_comparison_mode_runs_wave_alongside_scheduler(monkeypatch):
    monkeypatch.setattr("core.config.settings.VALIDATOR_SCHEDULER_ENABLED", True)
    monkeypatch.setattr("core.config.settings.VALIDATION_COMPARISON_ENABLED", True)
    monkeypatch.setattr("core.config.settings.DRY_RUN", False)
    validator = build_validator_up_to_the_wave_gate()

    await validator.sync()

    validator.an_operator_asked_for_a_cycle_now.assert_awaited_once()
