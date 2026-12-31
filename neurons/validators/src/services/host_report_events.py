"""Tells subscribers when a host stops sending its liumd reports and when it sends them again."""

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from core.log_message import StructuredLogger
from services.telemetry_registry import FRESH_REPORT_SECONDS, TelemetryRegistry

log = StructuredLogger(logging.getLogger(__name__))

HOST_REPORT_READ_SECONDS = 30
# past this the validator itself was late, and the reports in between are unknown
STALLED_READ_SECONDS = 60
MASS_SILENCE_SHARE = 0.2
SILENT_HOST_MEMORY_SECONDS = 24 * 3600


@dataclass(frozen=True)
class HostWentSilent:
    executor_id: str


@dataclass(frozen=True)
class HostReportsResumed:
    executor_id: str
    silent_seconds: float


HostReportEvent = HostWentSilent | HostReportsResumed


class HostReportSubscriber(Protocol):
    async def handle(self, events: list[HostReportEvent]) -> None: ...


class HostSilenceDetector:
    """No I/O: times of the last reports in, events out."""

    def __init__(self) -> None:
        # executor id -> when its last report was received, or when counting began anew if that is later
        self._last_report_times: dict[str, float] = {}
        self._silent_executor_ids: set[str] = set()
        self._is_our_outage = False
        self._read_at = float("-inf")

    def advance(self, last_report_times: dict[str, float], now: float) -> list[HostReportEvent]:
        # the last report time of every host with a stored report, all on one clock with now
        events: list[HostReportEvent] = []
        if self._is_mass_silence(last_report_times, now):
            if not self._is_our_outage:
                log.error("Host reports stopped for too many hosts at once", hosts=len(last_report_times))
            self._is_our_outage = True
        elif self._is_our_outage:
            self._is_our_outage = False
            self._start_counting_anew(last_report_times, now)
        else:
            is_stalled_read = now - self._read_at > STALLED_READ_SECONDS
            events = [*self._resumed(last_report_times, is_stalled_read, now), *self._went_silent(now)]
        self._read_at = now
        return events

    def _is_mass_silence(self, last_report_times: dict[str, float], now: float) -> bool:
        silent = sum(now - reported_at >= FRESH_REPORT_SECONDS for reported_at in last_report_times.values())
        return not last_report_times or silent / len(last_report_times) > MASS_SILENCE_SHARE

    def _start_counting_anew(self, last_report_times: dict[str, float], now: float) -> None:
        self._last_report_times = dict.fromkeys([*self._last_report_times, *last_report_times], now)
        self._silent_executor_ids.clear()

    def _resumed(
        self, last_report_times: dict[str, float], is_stalled_read: bool, now: float
    ) -> list[HostReportsResumed]:
        # hosts whose newest report ended a silence; a host seen for the first time has none
        resumed = []
        for executor_id, reported_at in last_report_times.items():
            previous = self._last_report_times.get(executor_id)
            if previous is None:
                self._last_report_times[executor_id] = reported_at
                continue
            self._last_report_times[executor_id] = max(previous, reported_at)
            silent_until = min(reported_at, self._read_at) if is_stalled_read else reported_at
            is_heard_again = executor_id in self._silent_executor_ids and now - reported_at < FRESH_REPORT_SECONDS
            if is_heard_again or silent_until - previous >= FRESH_REPORT_SECONDS:
                self._silent_executor_ids.discard(executor_id)
                resumed.append(HostReportsResumed(executor_id, silent_until - previous))
        return resumed

    def _went_silent(self, now: float) -> list[HostWentSilent]:
        # hosts whose silence has just become a fact; one silent for longer than the memory lasts is forgotten
        self._last_report_times = {
            executor_id: reported_at
            for executor_id, reported_at in self._last_report_times.items()
            if now - reported_at <= SILENT_HOST_MEMORY_SECONDS
        }
        silent_executor_ids = {
            executor_id
            for executor_id, reported_at in self._last_report_times.items()
            if now - reported_at >= FRESH_REPORT_SECONDS
        }
        newly_silent = silent_executor_ids - self._silent_executor_ids
        self._silent_executor_ids = silent_executor_ids
        return [HostWentSilent(executor_id) for executor_id in sorted(newly_silent)]


class HostReportWatcher:
    def __init__(
        self,
        telemetry_registry: TelemetryRegistry,
        silence_detector: HostSilenceDetector,
        subscribers: list[HostReportSubscriber],
    ) -> None:
        self.telemetry_registry = telemetry_registry
        self.silence_detector = silence_detector
        self.subscribers = subscribers

    async def run(self, should_exit: Callable[[], bool]) -> None:
        while not should_exit():
            try:
                last_report_times = await self.telemetry_registry.get_last_report_times()
                events = self.silence_detector.advance(last_report_times, time.monotonic())
                if events:
                    await self._hand_to_subscribers(events)
            except Exception as exc:
                log.error("Host reports not read", error=repr(exc))
            await asyncio.sleep(HOST_REPORT_READ_SECONDS)

    async def _hand_to_subscribers(self, events: list[HostReportEvent]) -> None:
        for subscriber in self.subscribers:
            try:
                await subscriber.handle(events)
            except Exception as exc:
                log.error(
                    "Host report events not handled",
                    subscriber=type(subscriber).__name__,
                    events=len(events),
                    error=repr(exc),
                    exc_info=True,
                )
