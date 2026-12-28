"""A node check that hangs while it is being stopped costs only that node its result."""

import asyncio
import time
from unittest.mock import AsyncMock

import pytest
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.node_check_locks import CheckOwner, NodeOfMiner

import services.miner_service as miner_service
from tests.test_express_lane import _job_result
from tests.test_rented_executor_not_listed import LISTED, MISSING, request, rest_service  # noqa: F401


def _uuids(out) -> list[str]:
    return [r.executor_info.uuid for r in out["results"]]


@pytest.mark.asyncio
async def test_a_check_that_hangs_in_its_cleanup_leaves_the_other_nodes_their_results(rest_service, monkeypatch):  # noqa: F811
    hung = MISSING
    monkeypatch.setattr(miner_service.settings, "JOB_TIME_OUT", 120.1)  # a node's limit is 120 s less
    monkeypatch.setattr(miner_service, "CANCELLED_CHECK_GRACE_SECONDS", 0.1)
    connection_ended, cleaned_up = asyncio.Event(), asyncio.Event()

    async def create_task(miner_info, executor_info, **_):
        if str(executor_info.uuid) != hung:
            return _job_result(LISTED)
        try:
            await asyncio.sleep(60)
        finally:
            await connection_ended.wait()  # a kill over a dead SSH session
            cleaned_up.set()

    rest_service.task_service.create_task = AsyncMock(side_effect=create_task)
    rest_service.miner_returns(hung, LISTED)

    out = await request(rest_service, RentedExecutorsResponse(executors={}))

    assert not cleaned_up.is_set()
    assert _uuids(out) == [LISTED]
    assert rest_service.node_locks.is_held(hung) and not rest_service.node_locks.is_held(LISTED)

    # the cleanup releases the node's ports: until it ends, the next wave starts no second check there
    checks = rest_service.task_service.create_task
    checks.reset_mock()
    assert _uuids(await request(rest_service, RentedExecutorsResponse(executors={}))) == [LISTED]
    assert [str(call.kwargs["executor_info"].uuid) for call in checks.await_args_list] == [LISTED]

    connection_ended.set()
    await cleaned_up.wait()
    await asyncio.sleep(0)
    checks.side_effect = lambda executor_info, **_: _job_result(str(executor_info.uuid))
    assert sorted(_uuids(await request(rest_service, RentedExecutorsResponse(executors={})))) == sorted([hung, LISTED])


@pytest.mark.asyncio
async def test_a_slow_answer_of_the_miner_shortens_the_checks_not_the_wave(rest_service, monkeypatch):  # noqa: F811
    # the wave takes results for 0.6 s and a node's own limit is far longer; the answer alone takes 0.3 s
    monkeypatch.setattr(miner_service, "CANCELLED_CHECK_GRACE_SECONDS", 0.1)
    monkeypatch.setattr(
        miner_service,
        "CYCLE_JOB_WAIT_SECONDS",
        miner_service.settings.JOB_TIME_OUT - miner_service.PROBE_TAIL_MARGIN_SECONDS - 0.6,
    )

    async def create_task(miner_info, executor_info, **_):
        if str(executor_info.uuid) == MISSING:
            await asyncio.sleep(60)
        return _job_result(LISTED)

    rest_service.task_service.create_task = AsyncMock(side_effect=create_task)
    rest_service.miner_returns(MISSING, LISTED)
    answer = rest_service.rest.request

    async def slow_answer(**kwargs):
        await asyncio.sleep(0.3)
        return await answer(**kwargs)

    rest_service.rest.request = slow_answer

    out = await asyncio.wait_for(request(rest_service, RentedExecutorsResponse(executors={})), timeout=5)

    assert _uuids(out) == [LISTED]


@pytest.mark.asyncio
async def test_a_stopped_check_that_still_gives_a_result_keeps_it(rest_service, monkeypatch):  # noqa: F811
    monkeypatch.setattr(miner_service.settings, "JOB_TIME_OUT", 120.1)

    async def create_task(miner_info, executor_info, **_):
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            return _job_result(LISTED, score=0)

    rest_service.task_service.create_task = AsyncMock(side_effect=create_task)
    rest_service.miner_returns(LISTED)

    out = await request(rest_service, RentedExecutorsResponse(executors={}))

    assert _uuids(out) == [LISTED]
    assert rest_service.cleaning_up == {}


@pytest.mark.asyncio
async def test_an_express_check_stopped_at_its_limit_keeps_the_nodes_lock_until_it_has_cleaned_up(rest_service, monkeypatch):  # noqa: F811
    monkeypatch.setattr(miner_service, "CANCELLED_CHECK_GRACE_SECONDS", 0)
    node, connection_ended = NodeOfMiner.of("miner-a", LISTED), asyncio.Event()
    lease = rest_service.node_locks.take(node, CheckOwner.EXPRESS)

    async def check():
        try:
            await asyncio.sleep(60)
        finally:
            await connection_ended.wait()

    with pytest.raises(TimeoutError):
        await rest_service._run_node_check(node, check(), time.monotonic() + 0.01)
    rest_service.release_node_check(lease)
    assert rest_service.node_locks.is_held(LISTED)

    connection_ended.set()
    await asyncio.wait_for(lease.released.wait(), 5)
    assert not rest_service.node_locks.is_held(LISTED)
