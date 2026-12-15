import asyncio
import json
import logging
from collections.abc import Mapping
from typing import Self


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


class StructuredLogger:
    def __init__(self, logger: logging.Logger, default_extra: Mapping[str, object] | None = None):
        self._logger = logger
        self._default_extra = default_extra if default_extra is not None else {}
        self._bound_fields: dict[str, object] = {}

    def bind(self, /, **fields: object) -> Self:
        bound = type(self)(self._logger, self._default_extra)
        bound._bound_fields = {**self._bound_fields, **fields}
        return bound

    def message(self, message: str, /, **fields: object) -> _StructuredMessage:
        return _m(message, extra=get_extra_info({**self._default_extra, **self._bound_fields, **fields}))

    def info(self, message: str, /, **fields: object) -> None:
        self._logger.info(self.message(message, **fields), stacklevel=2)

    def warning(self, message: str, /, **fields: object) -> None:
        self._logger.warning(self.message(message, **fields), stacklevel=2)

    def error(self, message: str, /, *, exc_info: bool | None = None, **fields: object) -> None:
        self._logger.error(self.message(message, **fields), exc_info=exc_info, stacklevel=2)
