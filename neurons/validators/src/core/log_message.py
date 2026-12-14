import asyncio
import json


def get_extra_info(extra: dict) -> dict:
    try:
        task = asyncio.current_task()
        coro_name = task.get_coro().__name__ if task else "NoTask"
        task_id = id(task) if task else "NoTaskID"
    except Exception:
        coro_name = "NoTask"
        task_id = "NoTaskID"
    extra_info = {
        "coro_name": coro_name,
        "task_id": task_id,
        **extra,
    }
    return extra_info


class _StructuredMessage:
    """Holds message and extra data for structured logging."""
    def __init__(self, message: str, extra: dict = None):
        self.message = message
        self.extra = extra or {}

    def __str__(self):
        # Just return the message for JSON formatter (extra is extracted separately)
        return self.message

    def to_full_string(self) -> str:
        """Return message with full JSON extra data for database storage."""
        return "%s >>> %s" % (self.message, json.dumps(self.extra, default=str))


def _m(message: str, extra: dict = None):
    """Helper to create structured log messages."""
    return _StructuredMessage(message, extra)
