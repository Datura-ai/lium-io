"""DAH-8886: a report of an older check of a node never replaces what a newer check published."""

import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from datura.requests.miner_requests import ExecutorSSHInfo
from services.machine_spec_publisher import MachineSpecPublisher
from services.task.availability import AvailabilityErrorCode
from services.redis_service import MACHINE_SPEC_CHANNEL
from services.task.models import JobResult

NODE = "0b0e6c0c-5f0e-4f5e-9d0a-2c1b7a3d4e5f"


def _result(gpu_uuid: str, *, run_id: int | None, scored: bool = False) -> JobResult:
    return JobResult(
        spec={"gpu": {"count": 1, "details": [{"uuid": gpu_uuid}]}},
        executor_info=ExecutorSSHInfo(
            uuid=NODE, address="10.0.0.5", port=8080, ssh_username="root", ssh_port=2200,
            python_path="/usr/bin/python3", root_dir="/root/app",
        ),
        score=1.0,
        job_score=1.0,
        job_batch_id="2026-12-24 11:00:00",
        log_status="info",
        log_text="x",
        gpu_model="NVIDIA H100 80GB HBM3",
        gpu_count=1,
        run_id=run_id,
        scored_at=datetime.now(UTC) if scored else None,
    )


def _publisher() -> MachineSpecPublisher:
    redis_service = AsyncMock()
    redis_service.publish = AsyncMock(return_value=1)
    return MachineSpecPublisher(redis_service)


def _published_specs(publisher: MachineSpecPublisher) -> list[dict]:
    return [
        call.args[1] for call in publisher.redis_service.publish.await_args_list if call.args[0] == MACHINE_SPEC_CHANNEL
    ]


async def _publish_one_node(publisher: MachineSpecPublisher, result: JobResult) -> None:
    await publisher.publish_machine_specs([result], "miner-a", "coldkey-a", is_whole_miner_batch=False)


@pytest.mark.asyncio
async def test_an_unscored_report_of_an_older_check_is_not_sent_after_a_newer_one() -> None:
    publisher = _publisher()
    await _publish_one_node(publisher, _result("GPU-new", run_id=2))

    await _publish_one_node(publisher, _result("GPU-old", run_id=1))

    assert len(_published_specs(publisher)) == 1
    assert publisher.published_gpu_uuids[NODE] == {"gpu-new"}


@pytest.mark.asyncio
async def test_a_scored_report_of_an_older_check_is_sent_but_leaves_what_the_validator_holds() -> None:
    publisher = _publisher()
    await _publish_one_node(publisher, _result("GPU-new", run_id=2))

    await _publish_one_node(publisher, _result("GPU-old", run_id=1, scored=True))

    assert len(_published_specs(publisher)) == 2
    assert publisher.published_gpu_uuids[NODE] == {"gpu-new"}


@pytest.mark.asyncio
async def test_a_row_built_without_checking_the_node_is_always_sent() -> None:
    publisher = _publisher()
    await _publish_one_node(publisher, _result("GPU-new", run_id=2))

    await _publish_one_node(publisher, _result("GPU-new", run_id=None))

    assert len(_published_specs(publisher)) == 2


@pytest.mark.asyncio
async def test_an_unscored_whole_miner_batch_of_an_older_check_is_still_sent() -> None:
    publisher = _publisher()
    await _publish_one_node(publisher, _result("GPU-new", run_id=2))

    await publisher.publish_machine_specs([_result("GPU-old", run_id=1)], "miner-a", "coldkey-a")

    assert len(_published_specs(publisher)) == 2
    assert publisher.published_gpu_uuids[NODE] == {"gpu-new"}


@pytest.mark.asyncio
async def test_the_same_run_published_again_as_the_cycles_scored_copy_is_recorded() -> None:
    publisher = _publisher()
    await _publish_one_node(publisher, _result("GPU-new", run_id=2))

    await publisher.publish_machine_specs([_result("GPU-new", run_id=2, scored=True)], "miner-a", "coldkey-a")

    assert len(_published_specs(publisher)) == 2


def _row_from_the_miners_answer() -> JobResult:
    unreachable_by_miner = _result("GPU-new", run_id=None)
    unreachable_by_miner.score = 0.0
    unreachable_by_miner.job_score = 0.0
    unreachable_by_miner.failure_reason_code = AvailabilityErrorCode.EXECUTOR_UNREACHABLE_BY_MINER
    return unreachable_by_miner


async def _publish_express_pass(publisher: MachineSpecPublisher) -> None:
    await publisher.publish_machine_specs(
        [_result("GPU-new", run_id=1)], "miner-a", "coldkey-a", is_whole_miner_batch=False, is_express_lane_run=True
    )


@pytest.mark.asyncio
async def test_a_miner_answer_row_waiting_for_the_nodes_publish_is_not_sent_after_an_express_pass() -> None:
    publisher = _publisher()
    express_pass_is_being_sent = asyncio.Event()
    backend_took_the_express_pass = asyncio.Event()

    async def send_once_the_backend_takes_it(channel: str, message: dict) -> int:
        express_pass_is_being_sent.set()
        await backend_took_the_express_pass.wait()
        return 1

    publisher.redis_service.publish = AsyncMock(side_effect=send_once_the_backend_takes_it)
    row_from_the_miners_answer = _row_from_the_miners_answer()
    express_publish = asyncio.create_task(_publish_express_pass(publisher))
    await express_pass_is_being_sent.wait()
    miner_answer_publish = asyncio.create_task(_publish_one_node(publisher, row_from_the_miners_answer))
    await asyncio.sleep(0)

    backend_took_the_express_pass.set()
    await asyncio.gather(express_publish, miner_answer_publish)

    assert [spec["score"] for spec in _published_specs(publisher)] == [1.0]


@pytest.mark.asyncio
async def test_an_express_pass_that_failed_to_send_is_not_remembered_as_published() -> None:
    publisher = _publisher()
    publisher.redis_service.publish = AsyncMock(side_effect=ConnectionError("redis is down"))

    await _publish_express_pass(publisher)

    assert not publisher.express_passed(NODE, "2026-12-24 11:00:00", "miner-a")


@pytest.mark.asyncio
async def test_an_express_pass_no_connector_received_is_not_remembered_as_published() -> None:
    publisher = _publisher()
    publisher.redis_service.publish = AsyncMock(return_value=0)

    await _publish_express_pass(publisher)

    assert not publisher.express_passed(NODE, "2026-12-24 11:00:00", "miner-a")
    assert publisher.newest_published_run_id == {}


@pytest.mark.asyncio
async def test_an_unscored_report_is_not_sent_after_the_scored_report_of_the_same_check() -> None:
    publisher = _publisher()
    await _publish_one_node(publisher, _result("GPU-new", run_id=1, scored=True))

    await _publish_one_node(publisher, _result("GPU-new", run_id=1))

    assert len(_published_specs(publisher)) == 1


@pytest.mark.asyncio
async def test_a_pass_no_connector_received_does_not_move_the_gpus_held_as_published() -> None:
    publisher = _publisher()
    publisher.redis_service.publish = AsyncMock(return_value=0)

    await _publish_one_node(publisher, _result("GPU-new", run_id=1))

    assert NODE not in publisher.published_gpu_uuids
