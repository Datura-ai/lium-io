"""DAH-4272: the verified record (count, spec, GPU anchor) is per (miner hotkey, executor id).

An executor id is self-declared and unique only per hotkey (the backend's uq_miner_executor), so a hotkey that
lists another's executor id writes and resets only its own record.
"""

import asyncio
from unittest.mock import AsyncMock

import pytest
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from services.redis_service import (
    RESET_VERIFIED_JOB_CHANNEL,
    RedisService,
)

B8717923 = "b8717923-0000-4000-8000-000000000000"
RUNNING_HOTKEY = "5C8CG5Jk-running-hotkey"
OTHER_HOTKEY = "5Other-hotkey"


@pytest.fixture
def service():
    service = RedisService.__new__(RedisService)
    service.redis = FakeRedis(server=FakeServer())
    service.lock = asyncio.Lock()
    service.publish = AsyncMock()
    return service


@pytest.mark.asyncio
async def test_a_reset_by_another_hotkey_leaves_the_record_alone(service):
    await service.set_verified_job_info(RUNNING_HOTKEY, B8717923, prev_info={}, success=True, spec="B300:8", uuids="GPU-a")
    honest = await service.get_verified_job_info(RUNNING_HOTKEY, B8717923)

    await service.clear_verified_job_info(OTHER_HOTKEY, B8717923, prev_info={})

    assert await service.get_verified_job_info(RUNNING_HOTKEY, B8717923) == honest
    assert (await service.get_verified_job_info(OTHER_HOTKEY, B8717923))["count"] == 0
    channel, published = service.publish.await_args.args
    assert (channel, published["miner_hotkey"], published["executor_uuid"]) == (
        RESET_VERIFIED_JOB_CHANNEL, OTHER_HOTKEY, B8717923
    )
