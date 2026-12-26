"""A node check that hangs while it is being stopped costs only that node its result."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse

import services.miner_service as miner_service
from tests.test_express_lane import _job_result
from tests.test_rented_executor_not_listed import LISTED, MISSING, request, rest_service  # noqa: F401


@pytest.mark.asyncio
async def test_a_check_that_hangs_in_its_cleanup_leaves_the_other_nodes_their_results(rest_service, monkeypatch):  # noqa: F811
    hung = MISSING
    monkeypatch.setattr(miner_service.settings, "JOB_TIME_OUT", 120.1)  # a node's limit is 120 s less
    monkeypatch.setattr(miner_service, "CANCELLED_CHECK_GRACE_SECONDS", 0.1)
    cleaned_up = asyncio.Event()

    async def create_task(miner_info, executor_info, **_):
        if str(executor_info.uuid) != hung:
            return _job_result(LISTED)
        try:
            await asyncio.sleep(60)
        finally:
            await asyncio.sleep(3)  # a kill over a dead SSH session
            cleaned_up.set()

    rest_service.task_service.create_task = AsyncMock(side_effect=create_task)
    rest_service.miner_returns(hung, LISTED)

    out = await request(rest_service, RentedExecutorsResponse(executors={}))

    assert not cleaned_up.is_set()
    assert [r.executor_info.uuid for r in out["results"]] == [LISTED]
    await cleaned_up.wait()
