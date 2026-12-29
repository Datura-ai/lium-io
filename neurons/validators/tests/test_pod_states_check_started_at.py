"""Both reports of one node check carry the check's own start, so the later pod-states report dates the pods the same."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from neurons.validators.src.protocol.vc_protocol.validator_requests import (
    ContainerState,
    PodContainerState,
    PodStatesReport,
)
from neurons.validators.src.services.machine_spec_publisher import MachineSpecPublisher

# test_protocol_compat puts lium_protocol on sys.path
from tests.test_protocol_compat import lium_protocol

STARTED = datetime(2026, 12, 14, 11, 0, 7, tzinfo=UTC)


@pytest.mark.asyncio
async def test_each_pod_states_chunk_carries_the_checks_own_start():
    publisher = SimpleNamespace(redis_service=AsyncMock())
    result = SimpleNamespace(
        executor_info=SimpleNamespace(uuid="node-1"),
        job_batch_id="batch-1",
        check_started_at=STARTED,
        pod_states=[
            PodContainerState(pod_id="pod-1", container_state=ContainerState.ABSENT, observed_at=STARTED)
        ],
    )

    await MachineSpecPublisher._publish_pod_states_report(publisher, result, miner_hotkey="miner-a", miner_log=Mock())

    chunk = publisher.redis_service.publish.await_args.args[1]
    # the spec publishes result.check_started_at.isoformat(); the chunk must say the same
    assert chunk["check_started_at"] == STARTED.isoformat()


def test_both_sides_read_the_pod_states_check_start_the_same():
    message = {
        "message_type": "PodStatesReport",
        "validator_hotkey": "v",
        "miner_hotkey": "m",
        "executor_uuid": "node-1",
        "job_batch_id": "batch-1",
        "chunk_index": 0,
        "chunk_total": 1,
        "pod_states": [{"pod_id": "pod-1", "container_state": "absent", "observed_at": STARTED.isoformat()}],
        "check_started_at": STARTED.isoformat(),
    }

    ours = lium_protocol.VALIDATOR_MESSAGES.parse_obj(message)
    theirs = PodStatesReport.model_validate(message)

    assert ours.check_started_at == theirs.check_started_at == STARTED
