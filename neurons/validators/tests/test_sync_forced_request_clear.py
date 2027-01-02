"""A lost forced-request clear does not stop the cycle."""

from unittest.mock import AsyncMock, patch

import pytest

pytest_plugins = ["fixtures.incentive_fixtures"]


def _digests():
    return (
        patch("core.validator.fetch_default_image_digests", new=AsyncMock(return_value={})),
        patch("core.wave_rollout.fetch_executor_image_digest", new=AsyncMock(return_value=None)),
    )


@pytest.mark.asyncio
async def test_a_failed_forced_request_clear_still_publishes_the_new_cycle_inputs(validator_with_mocks):
    validator = validator_with_mocks
    before = validator.cycle_inputs
    validator.an_operator_asked_for_a_cycle_now = AsyncMock(return_value=True)
    validator.redis_service.clear_forced_validation_cycle_request = AsyncMock(side_effect=ConnectionError("reply lost"))
    first, second = _digests()
    with first, second:
        await validator.sync()

    assert validator.cycle_inputs is not None and validator.cycle_inputs is not before


