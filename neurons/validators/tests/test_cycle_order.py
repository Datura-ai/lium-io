import asyncio
import time
from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest

from tests.test_incentive_flow import _run_sync_with_jobs

pytest_plugins = ["fixtures.incentive_fixtures"]


@pytest.mark.asyncio
async def test_first_cycle_sets_both_express_lane_clocks_after_clearing_the_request(validator_with_mocks):
    validator = validator_with_mocks
    validator.redis_service.hgetall.return_value = {}
    validator.an_operator_asked_for_a_cycle_now = AsyncMock(return_value=True)
    cleared_at = None

    async def clear_request():
        nonlocal cleared_at
        await asyncio.sleep(0)
        cleared_at = datetime.now(UTC), time.monotonic()

    validator.redis_service.clear_forced_validation_cycle_request = clear_request

    await _run_sync_with_jobs(validator, [], {})

    assert cleared_at is not None
    assert validator.cycle_inputs.fleet_known_since == validator.first_cycle_started_at
    assert validator.cycle_inputs.fleet_known_since >= cleared_at[0]
    assert validator.cycle_inputs.started_at >= cleared_at[1]


@pytest.mark.asyncio
async def test_descriptor_read_error_stops_the_cycle_before_booking_or_publishing(
    validator_with_mocks, create_neuron_info
):
    validator = validator_with_mocks
    miner = create_neuron_info(uid=2, hotkey="miner")

    with patch("core.validator.os") as filesystem:
        filesystem.listdir.side_effect = PermissionError("access denied")
        await _run_sync_with_jobs(validator, [miner], {})

    filesystem.listdir.assert_called_once_with("/proc/self/fd")
    assert validator.live_cycle_ids == []
    assert validator.completed_cycles_since_start == 0
    validator.miner_service.publish_machine_specs.assert_not_awaited()
    validator.redis_service.mark_executors_validated.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_descriptor_directory_still_finishes_the_cycle(
    validator_with_mocks, create_neuron_info, caplog
):
    validator = validator_with_mocks
    validator.redis_service.hgetall.return_value = {}
    miner = create_neuron_info(uid=2, hotkey="miner")

    with caplog.at_level("INFO"), patch("core.validator.os") as filesystem:
        filesystem.listdir.side_effect = FileNotFoundError
        await _run_sync_with_jobs(validator, [miner], {})

    assert validator.completed_cycles_since_start == 1
    validator.miner_service.publish_machine_specs.assert_awaited_once()
    finished = [record.msg for record in caplog.records if record.getMessage() == "[sync] All Jobs finished"]
    assert [message.extra["open_fd_count"] for message in finished] == [-1]
