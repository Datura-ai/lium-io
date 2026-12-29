"""DAH-8886: one record per request to check a node outside the cycle, closed by whoever answers it."""

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from clients.compute_client import ComputeClient
from core.express_lane import _run_outcome
from payload_models.payloads import RecheckExecutorRequest
from services.check_requests import (
    CHECK_REQUEST_CLOSED,
    OPEN_CHECK_REQUESTS_HASH,
    UNANSWERED_AFTER,
    CheckRequestReason,
    CheckRequestRecorder,
    ExpressRunOutcome,
    OpenCheckRequest,
    background_writes,
)
from services.task.availability import AvailabilityErrorCode
from test_express_lane import (  # noqa: F401  (job_files_root is autouse)
    _Harness,
    _job_result,
    _Neuron,
    _portal_executor,
    job_files_root,
)

pytest_plugins = ["fixtures.incentive_fixtures", "fixtures.rest_miner_fixtures"]

BATCH = "2026-12-28 09:00:00"


@pytest.fixture
def closed(caplog):
    caplog.set_level(logging.INFO, logger="services.check_requests")
    return lambda: [record.msg.extra for record in caplog.records if str(record.msg) == CHECK_REQUEST_CLOSED]


@pytest.fixture
def lane_of(monkeypatch, wallet):
    def build(node: str, registered_seconds_ago: float = 7 * 86400) -> _Harness:
        executor = _portal_executor(node, registered_seconds_ago=registered_seconds_ago)
        harness = _Harness(monkeypatch, {"miner-a": [executor]}, [_Neuron("miner-a")])
        harness.lane.check_requests.redis_service = harness.redis_service
        return harness

    return build


async def _records_written() -> None:
    while background_writes:
        await asyncio.gather(*background_writes)


async def _tick(harness: _Harness) -> None:
    await harness.tick_and_settle()
    await _records_written()


async def _request_recheck(harness: _Harness, node: str, reason: str | None = "provider_recheck") -> None:
    # as the connector does: another process with a recorder of its own
    await harness.redis_service.mark_executors_validated([node])
    connector = SimpleNamespace(
        logging_extra={}, container_service=SimpleNamespace(redis_service=harness.redis_service)
    )
    request = RecheckExecutorRequest(message_type="RecheckExecutorRequest", executor_id=node, reason=reason)
    await ComputeClient.handle_recheck_executor(connector, request)
    await _records_written()


async def _open_records(harness: _Harness) -> list[OpenCheckRequest]:
    stored = await harness.redis_service.hgetall(OPEN_CHECK_REQUESTS_HASH)
    return [OpenCheckRequest.model_validate_json(raw) for raw in stored.values()]


def _checked_by_cycle(node: str, *, score: float = 1.0):
    result = _job_result(node, score=score, job_batch_id=BATCH)
    result.check_started_at = datetime.now(UTC)
    result.check_finished_at = datetime.now(UTC)
    return result


async def _publish_cycle_result(harness: _Harness, result) -> None:
    await harness.miner_service.spec_publisher.publish_machine_specs([result], "miner-a", "miner-coldkey")
    await _records_written()


@pytest.mark.asyncio
async def test_a_recheck_answered_by_the_express_lane_is_recorded_with_all_its_moments(lane_of, closed) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    answer = _job_result(node, score=0.0, job_batch_id=BATCH)
    answer.failure_reason_code = "EXECUTOR_IMAGE_OUTDATED"
    answer.check_finished_at = datetime.now(UTC)
    harness.job_for = lambda payload, executor_id: {"results": [answer]}
    await _request_recheck(harness, node)

    await _tick(harness)

    [record] = closed()
    assert (record["executor_uuid"], record["miner_hotkey"], record["reason"]) == (node, "miner-a", "provider_recheck")
    assert (record["answered_by"], record["passed"]) == ("express", False)
    assert record["failure_reason"] == "EXECUTOR_IMAGE_OUTDATED"
    assert record["requested_at"] < record["check_started_at"] < record["answered_at"]
    assert [run["outcome"] for run in record["express_runs"]] == ["failed"]
    assert await _open_records(harness) == []


@pytest.mark.asyncio
async def test_a_request_the_lane_could_not_answer_is_closed_by_the_cycle_and_keeps_the_lanes_run(
    lane_of, closed
) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    harness.job_for = lambda payload, executor_id: {"results": []}
    await _request_recheck(harness, node)
    await _tick(harness)

    await _publish_cycle_result(harness, _checked_by_cycle(node))

    [record] = closed()
    assert (record["answered_by"], record["passed"]) == ("cycle", True)
    assert [run["outcome"] for run in record["express_runs"]] == ["unreachable"]


@pytest.mark.asyncio
async def test_a_request_nobody_answered_is_recorded_without_an_answer(lane_of, closed) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    asked_at = datetime.now(UTC) - UNANSWERED_AFTER - timedelta(seconds=1)
    CheckRequestRecorder(harness.redis_service).open(node, CheckRequestReason.PROVIDER_RECHECK, asked_at)
    harness.inputs = None  # no cycle has started: the lane itself does nothing

    await harness.lane.tick()
    await _records_written()

    [record] = closed()
    assert record["requested_at"].startswith(asked_at.isoformat()[:19])
    assert "answered_at" not in record
    assert await _open_records(harness) == []


@pytest.mark.asyncio
async def test_one_check_answers_both_earlier_requests_and_not_one_made_during_it(lane_of, closed) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    recorder = harness.lane.check_requests
    now = datetime.now(UTC)
    for seconds in (-20, -10, 30):
        recorder.open(node, CheckRequestReason.PROVIDER_RECHECK, now + timedelta(seconds=seconds))

    await _publish_cycle_result(harness, _checked_by_cycle(node))

    assert len(closed()) == 2
    [still_open] = await _open_records(harness)
    assert still_open.requested_at == now + timedelta(seconds=30)


@pytest.mark.asyncio
async def test_a_request_outlives_a_validator_restart(lane_of, closed) -> None:
    node = str(uuid4())
    before, after = lane_of(node), lane_of(node)
    await _request_recheck(before, node)
    after.lane.check_requests.redis_service = before.redis_service

    after.lane.check_requests.refresh()
    await _publish_cycle_result(after, _checked_by_cycle(node))

    assert [record["answered_by"] for record in closed()] == ["cycle"]


@pytest.mark.asyncio
@pytest.mark.parametrize("why", ["never-checked", "checked-before-the-request", "session-lost", "nobody-received-it"])
async def test_a_report_that_is_no_answer_leaves_the_request_open(lane_of, closed, why: str) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    report = _checked_by_cycle(node, score=0.0)
    if why == "never-checked":
        report.check_started_at = None
    elif why == "checked-before-the-request":
        report.check_started_at -= timedelta(minutes=5)
    elif why == "session-lost":
        report.session_lost_in_port_check = True
    else:
        harness.miner_service.spec_publisher.redis_service.publish = AsyncMock(return_value=0)
    harness.lane.check_requests.open(
        node, CheckRequestReason.PROVIDER_RECHECK, datetime.now(UTC) - timedelta(minutes=1)
    )

    await _publish_cycle_result(harness, report)

    assert closed() == []
    assert len(await _open_records(harness)) == 1


@pytest.mark.asyncio
async def test_the_cycles_report_that_the_miner_cannot_reach_the_node_is_an_answer(lane_of, closed) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    harness.lane.check_requests.open(
        node, CheckRequestReason.PROVIDER_RECHECK, datetime.now(UTC) - timedelta(minutes=1)
    )
    report = _job_result(node, score=0.0, job_batch_id=BATCH)
    report.failure_reason_code = AvailabilityErrorCode.EXECUTOR_UNREACHABLE_BY_MINER

    await _publish_cycle_result(harness, report)

    [record] = closed()
    assert (record["passed"], record["failure_reason"]) == (False, "EXECUTOR_UNREACHABLE_BY_MINER")
    assert record["check_started_at"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sent", "recorded"),
    [("notice_finished", "notice_finished"), ("address_changed", "address_changed"), (None, "unspecified"), ("a_later_one", "unspecified")],
)
async def test_the_connector_records_the_backends_reason(lane_of, sent: str | None, recorded: str) -> None:
    node = str(uuid4())
    harness = lane_of(node)

    await _request_recheck(harness, node, reason=sent)

    assert [record.reason for record in await _open_records(harness)] == [recorded]
    assert await harness.redis_service.get_executor_recheck_requests() == {node}


@pytest.mark.asyncio
async def test_a_new_node_is_recorded_once_from_its_registration(lane_of, closed) -> None:
    node = str(uuid4())
    harness = lane_of(node, registered_seconds_ago=40)
    harness.job_for = lambda payload, executor_id: {"results": [_job_result(executor_id, score=0.0)]}

    await _tick(harness)
    await _tick(harness)  # it failed, so it is still not validated

    [record] = closed()
    registered_at = harness.portal_api.get_all_executors.return_value["miner-a"][0].created_at
    assert record["reason"] == "new_node"
    assert datetime.fromisoformat(record["requested_at"]) == registered_at
    assert await _open_records(harness) == []


@pytest.mark.asyncio
async def test_a_recheck_at_the_end_of_maintenance_is_recorded(lane_of, closed) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    await harness.redis_service.mark_executors_validated([node])
    harness.inputs.maintenance_ends = {node: datetime.now(UTC) - timedelta(seconds=5)}

    await _tick(harness)

    assert [(record["reason"], record["answered_by"]) for record in closed()] == [("maintenance_ended", "express")]


@pytest.mark.asyncio
async def test_a_run_that_raised_is_recorded_as_an_error(lane_of) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    harness.miner_service.request_job_to_miner = AsyncMock(side_effect=TimeoutError)
    await _request_recheck(harness, node)

    await _tick(harness)

    [record] = await _open_records(harness)
    assert [(run.outcome, run.failure_reason) for run in record.express_runs] == [("error", "TimeoutError")]


@pytest.mark.parametrize(
    ("score", "reason_code", "session_lost", "outcome"),
    [
        (1.0, None, False, ExpressRunOutcome.PASSED),
        (0.0, "RENTAL_NOT_VERIFIED", False, ExpressRunOutcome.FAILED),
        (0.0, "EXECUTOR_UNREACHABLE_BY_MINER", False, ExpressRunOutcome.UNREACHABLE),
        (0.0, None, True, ExpressRunOutcome.NO_VERDICT),
    ],
)
def test_run_outcome(score: float, reason_code: str | None, session_lost: bool, outcome: ExpressRunOutcome) -> None:
    result = _job_result(str(uuid4()), score=score)
    result.failure_reason_code = reason_code
    result.session_lost_in_port_check = session_lost

    assert _run_outcome(result) == outcome


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["hsetnx", "hset", "hgetall", "hdel"])
async def test_a_redis_error_in_a_record_never_stops_the_check_or_its_answer(lane_of, command: str) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    setattr(harness.redis_service, command, AsyncMock(side_effect=ConnectionError("redis is down")))
    await _request_recheck(harness, node)

    await _tick(harness)

    published = harness.miner_service.spec_publisher.redis_service.publish.await_args_list
    assert [call.args[1]["executor_uuid"] for call in published] == [node]
    assert await harness.redis_service.get_executor_recheck_requests() == set()


@pytest.mark.asyncio
async def test_a_check_and_its_answer_do_not_wait_for_a_hanging_record(lane_of, closed) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    await _request_recheck(harness, node)
    redis_answers = asyncio.Event()
    write_now = harness.redis_service.hset

    async def write_late(*args: str) -> None:
        await redis_answers.wait()
        await write_now(*args)

    harness.redis_service.hset = write_late

    await asyncio.wait_for(harness.tick_and_settle(), timeout=5)

    assert harness.miner_service.spec_publisher.redis_service.publish.await_count == 1
    assert closed() == []
    redis_answers.set()
    await _records_written()
    assert [record["answered_by"] for record in closed()] == ["express"]


@pytest.mark.asyncio
async def test_a_request_added_after_the_lanes_last_read_is_still_answered(lane_of, closed) -> None:
    node = str(uuid4())
    harness = lane_of(node)
    harness.lane.check_requests.refresh = lambda: None
    await _request_recheck(harness, node)

    await _tick(harness)

    assert [record["answered_by"] for record in closed()] == ["express"]


@pytest.mark.asyncio
async def test_a_result_the_lane_got_without_a_check_has_no_check_times(lane_of, closed) -> None:
    node = str(uuid4())
    harness = lane_of(node)  # its results have no check_finished_at, like a manual rental's
    await _request_recheck(harness, node)

    await _tick(harness)

    [record] = closed()
    assert (record["check_started_at"], record["check_finished_at"]) == (None, None)
