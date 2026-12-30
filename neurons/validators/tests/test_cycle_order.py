import asyncio
import json
import time
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest
from fakeredis.aioredis import FakeRedis

from core.validator import LIVE_CYCLE_IDS_KEY, MINER_SCORES_KEY, STALLED_CHAIN_ROUND_SECONDS, Validator
from services.redis_service import RedisService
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

    assert validator.last_completed_job_block is None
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
    validator.miner_service.spec_publisher.publish_machine_specs.assert_not_awaited()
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
    validator.miner_service.spec_publisher.publish_machine_specs.assert_awaited_once()
    finished = [record.msg for record in caplog.records if record.getMessage() == "[sync] All Jobs finished"]
    assert [message.extra["open_fd_count"] for message in finished] == [-1]


@pytest.mark.asyncio
async def test_restart_waits_only_until_the_next_job_block(validator_with_mocks, create_neuron_info, mock_settings):
    validator = validator_with_mocks
    mock_settings.BLOCKS_FOR_JOB = 75
    validator.subtensor_client.get_current_block.return_value = 207
    validator.subtensor_client.wallet.hotkey.ss58_address = "validator"
    redis_service = RedisService.__new__(RedisService)
    redis_service.redis = FakeRedis()
    validator.redis_service.mget = redis_service.mget
    validator.redis_service.mset = redis_service.mset
    validator.redis_service.hgetall.return_value = {}
    validator.an_operator_asked_for_a_cycle_now = AsyncMock(return_value=False)
    previous = Validator()
    previous.subtensor_client = validator.subtensor_client
    previous.redis_service = redis_service
    previous.last_completed_job_block = 150
    previous.miner_scores = {"earlier": 0.25}
    previous.live_cycle_ids = ["earlier-cycle"]
    await previous.persist_miner_scores()
    await validator.restore_miner_scores()
    miner = create_neuron_info(uid=2, hotkey="miner")

    await _run_sync_with_jobs(validator, [miner], {})

    validator.backend_client.get_all_rented_executors.assert_not_awaited()
    validator.miner_service.request_job_to_miner.assert_not_awaited()
    assert validator.completed_cycles_since_start == 0
    assert validator.live_cycle_ids == ["earlier-cycle"]
    assert validator.miner_scores == {"earlier": 0.25}

    validator.subtensor_client.get_current_block.return_value = 225
    await _run_sync_with_jobs(validator, [miner], {})

    validator.miner_service.request_job_to_miner.assert_awaited_once()
    assert validator.completed_cycles_since_start == 1
    assert await redis_service.get(validator.completed_job_block_key) == b"225"
    assert json.loads(await redis_service.get(LIVE_CYCLE_IDS_KEY)) == validator.live_cycle_ids
    assert json.loads(await redis_service.get(MINER_SCORES_KEY)) == validator.miner_scores


@pytest.mark.asyncio
async def test_rounds_go_on_by_wall_clock_while_the_chain_stands_still(
    validator_with_mocks, create_neuron_info, mock_settings
):
    validator = validator_with_mocks
    mock_settings.BLOCKS_FOR_JOB = 75
    validator.subtensor_client.get_current_block.return_value = 243
    validator.redis_service.hgetall.return_value = {}
    validator.an_operator_asked_for_a_cycle_now = AsyncMock(return_value=False)
    miner = create_neuron_info(uid=2, hotkey="miner")

    await _run_sync_with_jobs(validator, [miner], {})
    await _run_sync_with_jobs(validator, [miner], {})
    assert validator.completed_cycles_since_start == 1  # same block, 20 minutes not over

    validator.last_round_started_at -= STALLED_CHAIN_ROUND_SECONDS
    await _run_sync_with_jobs(validator, [miner], {})
    await _run_sync_with_jobs(validator, [miner], {})

    assert validator.completed_cycles_since_start == 2
    assert len(set(validator.live_cycle_ids)) == 2

    # a third one, whose first read of the rented list fails: the retry asks with the same number
    validator.last_round_started_at -= STALLED_CHAIN_ROUND_SECONDS
    rented_list = validator.backend_client.get_all_rented_executors
    answer, rented_list.return_value = rented_list.return_value, None
    await _run_sync_with_jobs(validator, [miner], {})
    rented_list.return_value = answer
    await _run_sync_with_jobs(validator, [miner], {})
    assert validator.completed_cycles_since_start == 3
    numbers = [call.kwargs["cycle_snapshot_block"] for call in rented_list.await_args_list]
    assert numbers == [225, 226, 227, 227]
    assert validator.last_completed_job_block == 227

    # the chain moves again: the next round is due by blocks
    validator.subtensor_client.get_current_block.return_value = 243 + 75
    await _run_sync_with_jobs(validator, [miner], {})
    assert validator.completed_cycles_since_start == 4
    assert rented_list.await_args.kwargs["cycle_snapshot_block"] == 300


@pytest.mark.asyncio
@pytest.mark.parametrize(("head_age_seconds", "submissions"), [(12, 1), (600, 0)])
async def test_weights_wait_with_their_scores_while_the_chain_stands_still(
    validator_with_mocks, mock_settings, head_age_seconds, submissions
):
    validator = validator_with_mocks
    validator.miner_scores = {"miner": 1.0}
    validator.completed_cycles_since_start = 1
    validator.settlement.redis_service.get = AsyncMock(return_value=None)
    client = validator.subtensor_client
    client.should_set_weights = AsyncMock(return_value=True)
    client.set_weights = AsyncMock(return_value=(True, 243))
    head_time = datetime.now() - timedelta(seconds=head_age_seconds)
    client.get_time_from_block = AsyncMock(return_value=head_time.strftime("%Y-%m-%d %H:%M:%S"))

    await validator.set_weights_if_due()

    assert client.set_weights.await_count == submissions
    assert validator.miner_scores == ({} if submissions else {"miner": 1.0})


@pytest.mark.asyncio
@pytest.mark.parametrize(("round_age_minutes", "rounds"), [(5, 0), (30, 1)])
async def test_restart_after_a_stalled_round_waits_from_that_rounds_start(
    validator_with_mocks, create_neuron_info, mock_settings, round_age_minutes, rounds
):
    validator = validator_with_mocks
    mock_settings.BLOCKS_FOR_JOB = 75
    validator.subtensor_client.get_current_block.return_value = 243
    round_id = (datetime.now() - timedelta(minutes=round_age_minutes)).strftime("%Y-%m-%d %H:%M:%S")
    validator.redis_service.mget.return_value = [None, json.dumps([round_id]), b"228"]
    await validator.restore_miner_scores()
    validator.redis_service.hgetall.return_value = {}
    validator.an_operator_asked_for_a_cycle_now = AsyncMock(return_value=False)
    miner = create_neuron_info(uid=2, hotkey="miner")

    await _run_sync_with_jobs(validator, [miner], {})  # the job block itself is years old
    await _run_sync_with_jobs(validator, [miner], {})

    assert validator.completed_cycles_since_start == rounds
    if rounds:
        assert validator.cycle_inputs.job_block == 229


@pytest.mark.asyncio
@pytest.mark.parametrize(("block_age_minutes", "rounds"), [(5, 0), (30, 1)])
async def test_restart_on_a_stopped_chain_starts_the_overdue_round(
    validator_with_mocks, create_neuron_info, mock_settings, block_age_minutes, rounds
):
    validator = validator_with_mocks
    mock_settings.BLOCKS_FOR_JOB = 75
    validator.subtensor_client.get_current_block.return_value = 243
    validator.redis_service.mget.return_value = [None, None, b"225"]
    await validator.restore_miner_scores()
    validator.redis_service.hgetall.return_value = {}
    validator.an_operator_asked_for_a_cycle_now = AsyncMock(return_value=False)
    miner = create_neuron_info(uid=2, hotkey="miner")
    block_time = (datetime.now() - timedelta(minutes=block_age_minutes)).strftime("%Y-%m-%d %H:%M:%S")

    await _run_sync_with_jobs(validator, [miner], {}, job_batch_id=block_time)
    await _run_sync_with_jobs(validator, [miner], {}, job_batch_id=block_time)

    assert validator.completed_cycles_since_start == rounds


@pytest.mark.asyncio
async def test_operator_can_repeat_a_completed_cycle(validator_with_mocks, create_neuron_info, mock_settings):
    validator = validator_with_mocks
    mock_settings.BLOCKS_FOR_JOB = 75
    validator.subtensor_client.get_current_block.return_value = 207
    validator.redis_service.mget.return_value = [None, None, b"150"]
    await validator.restore_miner_scores()
    validator.redis_service.hgetall.return_value = {}
    validator.an_operator_asked_for_a_cycle_now = AsyncMock(return_value=True)

    await _run_sync_with_jobs(validator, [create_neuron_info(uid=2, hotkey="miner")], {})

    validator.miner_service.request_job_to_miner.assert_awaited_once()
    validator.redis_service.clear_forced_validation_cycle_request.assert_awaited_once()


@pytest.mark.asyncio
async def test_interrupted_publication_does_not_mark_the_cycle_complete(validator_with_mocks, create_neuron_info):
    validator = validator_with_mocks
    validator.redis_service.hgetall.return_value = {}
    with patch("core.validator.WavePublisher.publish_cycle", side_effect=ConnectionError("publication interrupted")) as publish:
        await _run_sync_with_jobs(validator, [create_neuron_info(uid=2, hotkey="miner")], {})

    publish.assert_awaited_once()
    assert validator.live_cycle_ids
    saved, = validator.redis_service.mset.await_args.args
    assert validator.completed_job_block_key not in saved


@pytest.mark.asyncio
async def test_dry_run_ignores_the_saved_cycle_and_leaves_it_alone(
    validator_with_mocks, create_neuron_info, mock_settings
):
    validator = validator_with_mocks
    mock_settings.DRY_RUN = True
    mock_settings.BLOCKS_FOR_JOB = 75
    validator.subtensor_client.get_current_block.return_value = 207
    validator.redis_service.mget.return_value = [None, None, b"150"]
    await validator.restore_miner_scores()
    validator.redis_service.hgetall.return_value = {}
    validator.an_operator_asked_for_a_cycle_now = AsyncMock(return_value=False)

    await _run_sync_with_jobs(validator, [create_neuron_info(uid=2, hotkey="miner")], {})

    validator.miner_service.request_job_to_miner.assert_awaited_once()
    saved, = validator.redis_service.mset.await_args.args
    assert validator.completed_job_block_key not in saved


@pytest.mark.asyncio
async def test_a_failed_restore_cannot_overwrite_saved_scores(validator_with_mocks):
    validator = validator_with_mocks
    validator.redis_service.mget.side_effect = [
        ConnectionError("unavailable"),
        ConnectionError("still unavailable"),
        [b'{"earlier": 0.25}', b'["earlier-cycle"]', None],
    ]
    await validator.restore_miner_scores()
    validator.get_miners_or_none = AsyncMock(return_value=None)

    await validator.sync()

    validator.get_miners_or_none.assert_not_awaited()
    validator.redis_service.mset.assert_not_awaited()

    await validator.sync()

    validator.get_miners_or_none.assert_awaited_once()
    saved, = validator.redis_service.mset.await_args.args
    assert json.loads(saved[MINER_SCORES_KEY]) == {"earlier": 0.25}
    assert json.loads(saved[LIVE_CYCLE_IDS_KEY]) == ["earlier-cycle"]
    assert validator.completed_job_block_key not in saved


@pytest.mark.asyncio
async def test_cycle_saves_the_check_schedule_store_once_at_its_end(validator_with_mocks, create_neuron_info):
    validator = validator_with_mocks
    validator.redis_service.hgetall.return_value = {}
    miner = create_neuron_info(uid=2, hotkey="miner")

    await _run_sync_with_jobs(validator, [miner], {})

    validator.snapshot_backup.save_store_to_redis.assert_awaited_once()


@pytest.mark.asyncio
async def test_cycle_saves_its_scores_before_the_check_schedule_store(validator_with_mocks, create_neuron_info):
    validator = validator_with_mocks
    validator.redis_service.hgetall.return_value = {}
    writes_in_order: list[str] = []
    validator.redis_service.mset.side_effect = lambda state: writes_in_order.append("scores")
    validator.snapshot_backup.save_store_to_redis.side_effect = lambda: writes_in_order.append("check schedule store")
    miner = create_neuron_info(uid=2, hotkey="miner")

    await _run_sync_with_jobs(validator, [miner], {})

    assert writes_in_order[:2] == ["scores", "check schedule store"]


@pytest.mark.asyncio
async def test_cycle_that_raises_still_saves_the_check_schedule_store(validator_with_mocks, create_neuron_info):
    validator = validator_with_mocks
    miner = create_neuron_info(uid=2, hotkey="miner")

    with patch("core.validator.os") as filesystem:
        filesystem.listdir.side_effect = PermissionError("access denied")
        await _run_sync_with_jobs(validator, [miner], {})

    assert validator.completed_cycles_since_start == 0
    validator.snapshot_backup.save_store_to_redis.assert_awaited_once()


@pytest.mark.asyncio
async def test_dry_run_cycle_does_not_replace_the_saved_check_schedule_store(
    validator_with_mocks, create_neuron_info, monkeypatch
):
    validator = validator_with_mocks
    validator.redis_service.hgetall.return_value = {}
    monkeypatch.setattr("core.validator.settings.DRY_RUN", True)
    miner = create_neuron_info(uid=2, hotkey="miner")

    await _run_sync_with_jobs(validator, [miner], {})

    validator.snapshot_backup.save_store_to_redis.assert_not_awaited()


@pytest.mark.asyncio
async def test_stop_saves_the_check_schedule_store(validator_with_mocks):
    validator = validator_with_mocks

    with patch("core.validator.SubtensorClient.shutdown", new=AsyncMock()):
        await validator.stop()

    validator.snapshot_backup.save_store_to_redis.assert_awaited_once()
