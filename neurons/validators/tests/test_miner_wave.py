import asyncio
from unittest.mock import sentinel

import pytest

from core.config import settings
from core.miner_wave import MinerWave
from core.wave_node_results import WaveNodeResults
from services.node_check_locks import NodeOfMiner


@pytest.mark.asyncio
async def test_empty_wave_returns_without_waiting_for_jobs():
    wave = await MinerWave(sentinel.miner_service, {}).collect_results(
        {}, "batch", WaveNodeResults("batch", None, lambda node: None)
    )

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

    wave = await MinerWave(sentinel.miner_service, {}).collect_results(
        jobs, "batch", WaveNodeResults("batch", None, lambda node: None)
    )

    assert wave.results_by_hotkey == {"ready": [sentinel.executor]}
    assert wave.coldkeys == {"ready": "owner"}
    assert wave.timed_out_miners == 1
    assert pending.cancelled()


@pytest.mark.asyncio
async def test_the_wave_closes_only_once_the_recheck_of_a_node_it_yielded_has_ended() -> None:
    node_results = WaveNodeResults("batch", None, lambda node: None)
    yielded_node = NodeOfMiner.of("miner-a", "node")
    node_results.note_node_yielded_to_recheck(yielded_node)
    collect = asyncio.create_task(MinerWave(sentinel.miner_service, {}).collect_results({}, "batch", node_results))
    await asyncio.sleep(0)
    closed_while_the_recheck_ran = node_results.is_closed

    node_results.note_recheck_of_node_ended(yielded_node, wave_checks_node_left_without_verdict=False)
    await asyncio.wait_for(collect, timeout=1)

    assert not closed_while_the_recheck_ran
    assert node_results.is_closed
