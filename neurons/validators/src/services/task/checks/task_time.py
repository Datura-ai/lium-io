import logging
import time

from core.config import settings
from core.utils import _m, get_extra_info

from ..pipeline import Context

logger = logging.getLogger(__name__)

# the executor task is cancelled at JOB_TIME_OUT - 120 (miner_service)
TASK_TIMEOUT_MARGIN_SECONDS = 120


def task_seconds_left(ctx: Context) -> float:
    """Seconds before the executor task is cancelled: by its own timeout, or by an express recheck's earlier deadline."""
    left = settings.JOB_TIME_OUT - TASK_TIMEOUT_MARGIN_SECONDS - (time.monotonic() - ctx.started_at_monotonic)
    if ctx.deadline_monotonic is None:
        return left
    return min(left, ctx.deadline_monotonic - time.monotonic())


def log_allcards_task_time(ctx: Context, transport: str) -> None:
    """One line per node as its all-cards proof starts: the task time left then. Log only.

    All-cards enforcement waits on a week of these lines: how often the proof starts with too little time left.
    """
    logger.info(
        _m(
            "All-cards task time",
            extra=get_extra_info(
                {
                    **ctx.default_extra,
                    "transport": transport,
                    "task_seconds_left_at_start": round(task_seconds_left(ctx), 1),
                }
            ),
        )
    )
