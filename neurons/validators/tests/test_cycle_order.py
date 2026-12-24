import json
from unittest.mock import AsyncMock

import pytest
from core.validator import LIVE_CYCLE_IDS_KEY, MINER_SCORES_KEY

pytest_plugins = ["fixtures.incentive_fixtures"]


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
