import asyncio
from types import SimpleNamespace

import pytest

from services import validation_observations
from services.task.models import JobResult


@pytest.mark.asyncio
async def test_attempt_freezes_excluded_fields_and_empty_batches(monkeypatch, sample_executor_info):
    saved = []

    async def save(observation):
        saved.append(observation.payload)

    monkeypatch.setattr(validation_observations, "save_observation", save)
    result = JobResult(executor_info=sample_executor_info, score=1, job_score=1, log_status="ok",
                       log_text="", job_batch_id="batch", observed_at=12.3, incentive_logs=["original"])
    result._wave_checks = [{"check": "example", "outcome": "not_run"}]

    validation_observations.snapshot_wave_attempt(
        [SimpleNamespace(hotkey="first"), SimpleNamespace(hotkey="empty")], {}, 12, "batch",
        {"first": [result], "empty": []},
    )
    result.incentive_logs.append("later")
    await asyncio.gather(*validation_observations.pending_writes)

    assert saved[0]["batches"]["empty"] == []
    stored = saved[0]["batches"]["first"][0]
    assert stored["result"]["observed_at"] == 12.3
    assert stored["result"]["incentive_logs"] == ["original"]
    assert "_mixed_formula_inputs" in stored["result"]
    assert stored["checks"] == result._wave_checks


@pytest.mark.asyncio
async def test_unserializable_observation_does_not_escape_to_wave():
    validation_observations.queue_observation("wave_message", {"invalid": object()})
    assert not validation_observations.pending_writes
