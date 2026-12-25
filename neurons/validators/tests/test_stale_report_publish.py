"""DAH-8886: a report of an older check of a node never replaces what a newer check published."""

import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock

import pytest
from core.config import settings
from datura.requests.miner_requests import ExecutorSSHInfo
from services.machine_spec_publisher import MachineSpecPublisher
from services.node_check_locks import NodeOfMiner
from services.redis_service import MACHINE_SPEC_CHANNEL
from services.task.models import JobResult

NODE = "0b0e6c0c-5f0e-4f5e-9d0a-2c1b7a3d4e5f"
NODE_OF_MINER = NodeOfMiner.of("miner-a", NODE)
BATCH = "2026-12-24 11:00:00"


@pytest.fixture(autouse=True)
def _publish_for_real(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "DRY_RUN", False)


def _result(gpu_uuid: str, *, run_id: int | None, scored: bool = False) -> JobResult:
    return JobResult(
        spec={"gpu": {"count": 1, "details": [{"uuid": gpu_uuid}]}},
        executor_info=ExecutorSSHInfo(
            uuid=NODE, address="10.0.0.5", port=8080, ssh_username="root", ssh_port=2200,
            python_path="/usr/bin/python3", root_dir="/root/app",
        ),
        score=1.0,
        job_score=1.0,
        job_batch_id=BATCH,
        log_status="info",
        log_text="x",
        gpu_model="NVIDIA H100 80GB HBM3",
        gpu_count=1,
        run_id=run_id,
        scored_at=datetime.now(UTC) if scored else None,
    )


def _publisher(receivers: int = 1) -> MachineSpecPublisher:
    return MachineSpecPublisher(Mock(publish=AsyncMock(return_value=receivers)))


def _sent_gpu_uuids(publisher: MachineSpecPublisher) -> list[str]:
    return [
        call.args[1]["specs"]["gpu"]["details"][0]["uuid"]
        for call in publisher.redis_service.publish.await_args_list
        if call.args[0] == MACHINE_SPEC_CHANNEL
    ]


async def _publish(publisher: MachineSpecPublisher, result: JobResult, **kwargs: bool) -> None:
    await publisher.publish_machine_specs([result], "miner-a", "coldkey-a", **{"is_whole_miner_batch": False, **kwargs})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("older", "is_whole_miner_batch", "is_sent"),
    [
        (_result("GPU-old", run_id=1), False, False),
        (_result("GPU-old", run_id=1, scored=True), False, True),
        (_result("GPU-old", run_id=1), True, True),
        (_result("GPU-old", run_id=None), False, True),
    ],
    ids=["unscored", "scored", "whole-batch", "built-without-a-check"],
)
async def test_after_a_newer_check_only_an_unscored_report_of_an_older_one_is_dropped(
    older: JobResult, is_whole_miner_batch: bool, is_sent: bool
) -> None:
    publisher = _publisher()
    await _publish(publisher, _result("GPU-new", run_id=2))

    await _publish(publisher, older, is_whole_miner_batch=is_whole_miner_batch)

    assert _sent_gpu_uuids(publisher) == ["GPU-new", "GPU-old"][: 1 + is_sent]
    assert publisher.newest_published_run_id[NODE_OF_MINER] == 2
    if older.run_id is not None:
        assert publisher.published_gpu_uuids[NODE] == {"gpu-new"}


@pytest.mark.asyncio
async def test_an_unscored_report_is_dropped_after_the_scored_report_of_the_same_check() -> None:
    publisher = _publisher()
    await _publish(publisher, _result("GPU-new", run_id=2, scored=True), is_whole_miner_batch=True)

    await _publish(publisher, _result("GPU-new", run_id=2))

    assert len(_sent_gpu_uuids(publisher)) == 1


@pytest.mark.asyncio
async def test_a_report_no_connector_received_leaves_the_local_state_alone() -> None:
    publisher = _publisher(receivers=0)

    await _publish(publisher, _result("GPU-new", run_id=2, scored=True), is_express_run=True)

    assert publisher.newest_published_run_id == {} and publisher.newest_scored_run_id == {}
    assert publisher.express_published == {} and publisher.published_gpu_uuids == {}


@pytest.mark.asyncio
async def test_an_older_report_waiting_for_the_newer_one_to_be_sent_is_dropped() -> None:
    publisher = _publisher()
    is_being_sent, is_taken = asyncio.Event(), asyncio.Event()

    async def send_once_taken(channel: str, message: dict) -> int:
        is_being_sent.set()
        await is_taken.wait()
        return 1

    publisher.redis_service.publish = AsyncMock(side_effect=send_once_taken)
    newer = asyncio.create_task(_publish(publisher, _result("GPU-new", run_id=2), is_express_run=True))
    await is_being_sent.wait()
    older = asyncio.create_task(_publish(publisher, _result("GPU-old", run_id=1)))
    await asyncio.sleep(0)

    is_taken.set()
    await asyncio.gather(newer, older)

    assert _sent_gpu_uuids(publisher) == ["GPU-new"]
    assert publisher.express_passed(NODE, BATCH, "miner-a")
    assert not publisher._publish_locks  # a lock lives only while a report of its node needs it
