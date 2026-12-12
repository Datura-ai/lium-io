import asyncio
import logging

from core import memory_report


class _Held:
    pass


def _reports(caplog) -> int:
    return sum(memory_report.MEMORY_REPORT_EVENT in r.getMessage() for r in caplog.records)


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
