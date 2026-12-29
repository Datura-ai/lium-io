import asyncio
from types import SimpleNamespace
from unittest.mock import sentinel

import pytest

from core.config import settings
from core.miner_wave import MinerWave
from services.wave_node_results import WaveNodeResults


def _miner_wave() -> MinerWave:
    return MinerWave(SimpleNamespace(wave_results=WaveNodeResults({})), {})


def _wave_start() -> SimpleNamespace:
    return SimpleNamespace(inputs=SimpleNamespace(job_batch_id="batch"), miners=[])


@pytest.mark.asyncio
async def test_empty_wave_returns_without_waiting_for_jobs():
    wave = await _miner_wave().collect_results({}, _wave_start())

    assert wave.results_by_hotkey == {}
    assert wave.coldkeys == {}
    assert wave.timed_out_miners == 0


@pytest.mark.asyncio
async def test_wave_keeps_completed_answers_when_other_miners_fail_or_time_out(monkeypatch):
    monkeypatch.setattr(settings, "JOB_TIME_OUT", 50)
    loop = asyncio.get_running_loop()
    answered = loop.create_future()
    answered.set_result({"miner_hotkey": "ready", "miner_coldkey": "owner", "results": [sentinel.executor]})
    missing = loop.create_future()
    missing.set_result(None)
    failed = loop.create_future()
    failed.set_exception(RuntimeError("miner offline"))
    pending = loop.create_future()
    jobs = {answered: "ready", missing: "missing", failed: "failed", pending: "slow"}

    wave = await _miner_wave().collect_results(jobs, _wave_start())

    assert wave.results_by_hotkey == {"ready": [sentinel.executor]}
    assert wave.coldkeys == {"ready": "owner"}
    assert wave.timed_out_miners == 1
    assert pending.cancelled()
