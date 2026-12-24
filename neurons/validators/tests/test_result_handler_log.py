from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from neurons.validators.src.services.task.result_handler import ResultHandler
from protocol.vc_protocol.validator_requests import ValidationEvent

from tests.helpers import build_state


@pytest.mark.asyncio
async def test_link_measurements_a_host_reports_about_itself_are_dropped(context_factory):
    # Arrange
    forged = [{"peer_executor_uuid": "peer", "peer_address": "10.0.0.2", "gigabits_per_second": 400.0}]
    ctx = context_factory(
        state=build_state(
            specs={"gpu": {"count": 1}, "roce_link_measurements": forged, "efa_link_measurements": forged}
        )
    )
    event = ValidationEvent(
        event="x", reason_code="X", severity="info", impact="x", when=datetime(2026, 12, 18, tzinfo=UTC)
    )

    # Act
    result = await ResultHandler(redis_service=None, dry_run=True).handle_result(
        context=ctx,
        miner_info=SimpleNamespace(miner_hotkey="miner-hotkey", job_batch_id="2026-12-18 13:00:00"),
        executor_info=ctx.executor,
        verified_job_info={},
        log_text="x",
        success=True,
        validation_event=event,
    )

    # Assert
    assert "roce_link_measurements" not in result.spec
    assert "efa_link_measurements" not in result.spec
