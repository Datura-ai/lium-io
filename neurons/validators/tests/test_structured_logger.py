import json
import logging
import sys

import pytest

from core.log_message import StructuredLogger
from core.utils import JSONFormatter, get_extra_info
from core.validator import Validator


@pytest.mark.asyncio
@pytest.mark.parametrize("level", ["info", "warning", "error"])
async def test_validator_log_preserves_caller_and_fields(level, caplog):
    validator = Validator()
    job_log = validator.log.bind(job_batch_id="batch", current_block=1)
    emit = getattr(job_log, level)
    formatter = JSONFormatter(include_validator_hotkey=False)

    with caplog.at_level(logging.INFO, logger="core.validator"):
        call_line = sys._getframe().f_lineno + 1
        emit("Current block", current_block=2)

    entry = json.loads(formatter.format(caplog.records[-1]))
    assert entry["logger"] == "core.validator"
    assert entry["level"] == level.upper()
    assert entry["message"] == "Current block"
    assert entry["function"] == "test_validator_log_preserves_caller_and_fields"
    assert entry["file"] == "test_structured_logger.py"
    assert entry["line"] == call_line
    assert entry["extra"] == get_extra_info({"job_batch_id": "batch", "current_block": 2})
    assert job_log.message("Next").extra["current_block"] == 1
    assert "exc_info" not in entry


def test_validator_log_includes_requested_traceback(caplog):
    validator = Validator()
    formatter = JSONFormatter(include_validator_hotkey=False)

    try:
        raise RuntimeError("example")
    except RuntimeError:
        validator.log.error("Failed", exc_info=True)

    entry = json.loads(formatter.format(caplog.records[-1]))
    assert "RuntimeError: example" in entry["exc_info"]


def test_validator_and_bound_logs_follow_changes_to_the_shared_context():
    validator = Validator()
    batch = validator.log.bind(job_batch_id="batch")

    validator.default_extra.update(version=1, job_batch_id="default")
    recorded = batch.message("first")
    validator.default_extra.update(version=2, netuid=51)
    del validator.default_extra["job_batch_id"]

    assert recorded.extra == get_extra_info({"version": 1, "job_batch_id": "batch"})
    assert validator.log.message("root").extra == get_extra_info({"version": 2, "netuid": 51})
    assert batch.message("next").extra == get_extra_info({"version": 2, "netuid": 51, "job_batch_id": "batch"})


def test_bound_logs_keep_separate_contexts_and_override_defaults():
    defaults = {"version": 1}
    log = StructuredLogger(logging.getLogger("test"), defaults)
    batch = log.bind(job_batch_id="batch")
    first = batch.bind(miner_hotkey="first")
    second = batch.bind(miner_hotkey="second")

    defaults.update(version=2, miner_hotkey="default")

    assert log.message("root").extra == get_extra_info(defaults)
    assert batch.message("batch").extra == get_extra_info({**defaults, "job_batch_id": "batch"})
    for child, hotkey in [(first, "first"), (second, "second")]:
        assert child.message("job").extra == get_extra_info(
            {"version": 2, "job_batch_id": "batch", "miner_hotkey": hotkey}
        )
