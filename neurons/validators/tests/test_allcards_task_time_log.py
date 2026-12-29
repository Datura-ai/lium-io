import logging
import time

from core.config import settings
from helpers import make_context

from neurons.validators.src.services.task.checks.task_time import (
    TASK_TIMEOUT_MARGIN_SECONDS,
    log_allcards_task_time,
)


def test_the_all_cards_start_logs_the_task_time_left(caplog, monkeypatch):
    monkeypatch.setattr(settings, "JOB_TIME_OUT", 600)
    ctx = make_context(started_at_monotonic=time.monotonic() - 100, deadline_monotonic=None)

    with caplog.at_level(logging.INFO):
        log_allcards_task_time(ctx, "ssh")

    [record] = [r for r in caplog.records if r.getMessage() == "All-cards task time"]
    extra = record.msg.extra
    assert extra["transport"] == "ssh"
    # a second of slack for the time the test itself takes
    assert abs(extra["task_seconds_left_at_start"] - (600 - TASK_TIMEOUT_MARGIN_SECONDS - 100)) < 1
