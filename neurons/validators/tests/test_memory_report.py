import asyncio
import logging

from core import memory_report


class _Held:
    pass


def _is_report(record) -> bool:
    # a report is the INFO line only; the ERROR line of a failed report carries the same prefix
    return (
        record.levelno == logging.INFO and memory_report.MEMORY_REPORT_EVENT in record.getMessage()
    )


def _reports(caplog) -> int:
    return sum(_is_report(r) for r in caplog.records)


def test_a_type_that_grows_between_reports_is_named_first():
    before = memory_report.count_types()
    leak = [_Held() for _ in range(5000)]

    async def in_loop():  # it runs on the connector's loop
        current = memory_report.count_types()
        return memory_report.report(before, current), memory_report.report(None, before)

    summary, first = asyncio.run(in_loop())

    assert summary["grew_most"][0] == (f"{__name__}._Held", 5000)
    assert summary["objects"] > 5000 and summary["tasks"] == 1
    assert summary["rss_bytes"] is None or summary["rss_bytes"] > 0
    assert "grew_most" not in first
    del leak


def test_an_untracked_str_cache_shows_as_allocated_blocks_growth_with_flat_tracked_counts():
    async def in_loop():
        before = memory_report.count_types()
        last = memory_report.report(None, before)
        # one tracked dict, 400k untracked strings
        cache = {f"key-{i}": f"value-{i}" for i in range(200_000)}
        summary = memory_report.report(before, memory_report.count_types(), last)
        return cache, summary

    cache, summary = asyncio.run(in_loop())

    assert summary["allocated_blocks_delta"] >= 400_000
    assert sum(n for _, n in summary["grew_most"]) < 1000
    del cache


def test_a_failed_report_is_logged_and_the_next_one_still_runs(monkeypatch, caplog):
    monkeypatch.setattr(memory_report, "REPORT_SECONDS", 0.01)
    real_count = memory_report.count_types
    calls = []

    def count_types():
        calls.append(1)
        if len(calls) == 1:
            raise MemoryError
        return real_count()

    monkeypatch.setattr(memory_report, "count_types", count_types)

    async def run():
        task = asyncio.create_task(memory_report.run_memory_report())
        for _ in range(500):
            if _reports(caplog) >= 1:
                break
            await asyncio.sleep(0.02)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    with caplog.at_level(logging.INFO, logger=memory_report.__name__):
        asyncio.run(run())

    records = caplog.records
    failed = [i for i, r in enumerate(records) if "report failed" in r.getMessage() and r.exc_info]
    reported = [i for i, r in enumerate(records) if _is_report(r)]
    assert failed and reported and reported[0] > failed[0]  # a report came after the failure
    assert len(calls) >= 2


def test_the_report_task_logs_every_interval_until_cancelled(monkeypatch, caplog):
    monkeypatch.setattr(memory_report, "REPORT_SECONDS", 0.01)

    async def run():
        task = asyncio.create_task(memory_report.run_memory_report())
        # each report walks every live object, which takes a while in a full test process
        for _ in range(500):
            if _reports(caplog) >= 2:
                break
            await asyncio.sleep(0.02)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return task

    with caplog.at_level(logging.INFO, logger=memory_report.__name__):
        task = asyncio.run(run())

    assert task.cancelled()
    assert _reports(caplog) >= 2
