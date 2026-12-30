"""DAH-9226: when a host's reports stop and resume, by the times of its last reports."""

import logging
from unittest.mock import AsyncMock, Mock

import pytest
from services.host_report_events import (
    HOST_REPORT_READ_SECONDS,
    HostReportEvent,
    HostReportsResumed,
    HostReportWatcher,
    HostSilenceDetector,
    HostWentSilent,
)
from services.telemetry_registry import LATEST_REPORT_TTL_SECONDS

from services import host_report_events

HOST = "host"


def last_report_times_at(now: float, reports_by_host: dict[str, list[float]]) -> dict[str, float]:
    # what Redis holds at now: each host's newest report, for as long as it is stored
    received = {host: [at for at in reports if at <= now] for host, reports in reports_by_host.items()}
    return {host: max(at) for host, at in received.items() if at and now - max(at) < LATEST_REPORT_TTL_SECONDS}


def read_all(
    detector: HostSilenceDetector, reports_by_host: dict[str, list[float]], reads: list[float]
) -> list[HostReportEvent]:
    return [event for now in reads for event in detector.advance(last_report_times_at(now, reports_by_host), now)]


def every_30_s(start: float, end: float) -> list[float]:
    return [start + 30 * n for n in range(int((end - start) // 30) + 1)]


def with_reporting_neighbours(reports: list[float], end: float) -> dict[str, list[float]]:
    # enough healthy hosts that one silent host is not a mass silence
    return {HOST: reports} | {f"neighbour-{n}": every_30_s(n, end) for n in range(9)}


def test_a_silence_makes_one_event_and_the_return_another() -> None:
    reports = with_reporting_neighbours([0, 30, *every_30_s(270, 400)], 400)

    events = read_all(HostSilenceDetector(), reports, every_30_s(10, 400))

    assert events == [HostWentSilent(HOST), HostReportsResumed(HOST, 240)]


def test_one_missed_report_makes_no_event() -> None:
    reports = with_reporting_neighbours([0, 30, *every_30_s(90, 300)], 300)

    assert read_all(HostSilenceDetector(), reports, every_30_s(10, 300)) == []


@pytest.mark.parametrize("read_phase", range(1, 31))
def test_a_return_carries_the_time_between_the_two_reports_at_every_phase_of_the_reads(read_phase: int) -> None:
    reports = with_reporting_neighbours([0, *every_30_s(180, 300)], 300)

    events = read_all(HostSilenceDetector(), reports, every_30_s(read_phase, 300))

    assert [event for event in events if isinstance(event, HostReportsResumed)] == [HostReportsResumed(HOST, 180)]


def test_a_host_returns_after_its_stored_report_expired() -> None:
    returned_at = 2 * LATEST_REPORT_TTL_SECONDS
    reports = with_reporting_neighbours([0, returned_at], returned_at + 30)

    events = read_all(HostSilenceDetector(), reports, every_30_s(10, returned_at + 30))

    assert events == [HostWentSilent(HOST), HostReportsResumed(HOST, returned_at)]


def test_a_host_silent_for_over_a_day_is_new_again() -> None:
    detector = HostSilenceDetector()
    read_all(detector, with_reporting_neighbours([0], 200), every_30_s(10, 200))
    after_a_day = 25 * 3600.0
    neighbours = {f"neighbour-{n}": after_a_day for n in range(9)}

    detector.advance(neighbours, after_a_day)
    events = detector.advance({**neighbours, HOST: after_a_day + 20}, after_a_day + 30)

    assert events == []


def test_a_silence_that_began_before_the_validator_started_keeps_its_whole_length() -> None:
    reports = with_reporting_neighbours([0, 1200], 1230)

    events = read_all(HostSilenceDetector(), reports, every_30_s(1000, 1230))

    assert events == [HostWentSilent(HOST), HostReportsResumed(HOST, 1200)]


def test_a_host_never_seen_before_makes_no_event() -> None:
    reports = with_reporting_neighbours(every_30_s(100, 200), 200)

    assert read_all(HostSilenceDetector(), reports, every_30_s(10, 200)) == []


def test_a_stalled_reader_does_not_blame_hosts_that_kept_reporting() -> None:
    reports = with_reporting_neighbours(every_30_s(0, 500), 500)

    assert read_all(HostSilenceDetector(), reports, [10, 40, 340, 370, 400]) == []


def test_a_host_that_stayed_silent_through_the_stall_keeps_its_whole_silence() -> None:
    reports = with_reporting_neighbours([0, 400], 430)

    events = read_all(HostSilenceDetector(), reports, [10, 40, 340, 370, 401])

    assert events == [HostWentSilent(HOST), HostReportsResumed(HOST, 400)]


def test_a_host_that_returned_during_the_stall_counts_as_silent_up_to_the_read_before_it() -> None:
    reports = with_reporting_neighbours([0, *every_30_s(260, 500)], 500)

    events = read_all(HostSilenceDetector(), reports, [*every_30_s(10, 220), 490])

    assert events == [HostWentSilent(HOST), HostReportsResumed(HOST, 220)]


def test_an_outage_of_the_receiver_makes_no_events_and_one_error(caplog) -> None:
    # 100 hosts report until 100 s; after the outage 81 are back at 700 s and the rest within the next minute
    reports = {
        f"host-{n}": [*every_30_s(n % 30, 100), *every_30_s(700 + (0 if n < 81 else n - 40), 1000)] for n in range(100)
    }

    events = read_all(HostSilenceDetector(), reports, every_30_s(10, 1000))

    assert [event for event in events if isinstance(event, HostReportsResumed)] == []
    assert [record.levelno for record in caplog.records] == [logging.ERROR]


def test_a_host_that_died_in_the_outage_is_silent_from_the_recovery_on() -> None:
    reports = {f"host-{n}": [*every_30_s(n % 30, 100), *every_30_s(700, 1300)] for n in range(9)}
    reports[HOST] = [0, 1000]

    events = read_all(HostSilenceDetector(), reports, every_30_s(10, 1030))

    resumed = [event for event in events if isinstance(event, HostReportsResumed)]
    assert resumed == [HostReportsResumed(HOST, 300)]


def test_no_stored_report_at_all_is_our_outage(caplog) -> None:
    detector = HostSilenceDetector()

    assert [detector.advance({}, now) for now in every_30_s(0, 90)] == [[], [], [], []]
    assert len(caplog.records) == 1


def test_a_provider_site_that_goes_down_gets_its_events() -> None:
    reports = {
        f"host-{n}": [*every_30_s(n % 30, 100), *every_30_s(400, 500)] if n < 65 else every_30_s(n % 30, 500)
        for n in range(1000)
    }

    events = read_all(HostSilenceDetector(), reports, every_30_s(10, 500))

    site = {f"host-{n}" for n in range(65)}
    for event_type in (HostWentSilent, HostReportsResumed):
        assert sorted(event.executor_id for event in events if isinstance(event, event_type)) == sorted(site)


@pytest.fixture
def reads_left(monkeypatch) -> list[bool]:
    # should_exit answers of a watcher that reads twice; no real waiting in between
    monkeypatch.setattr(host_report_events.asyncio, "sleep", AsyncMock())
    return [False, False, True]


@pytest.mark.asyncio
async def test_a_failing_subscriber_stops_neither_the_other_one_nor_the_next_read(reads_left) -> None:
    events = [HostWentSilent(HOST)]
    failing, healthy = Mock(handle=AsyncMock(side_effect=RuntimeError("boom"))), Mock(handle=AsyncMock())
    watcher = HostReportWatcher(
        Mock(get_last_report_times=AsyncMock(return_value={})), Mock(advance=Mock(return_value=events)), [failing, healthy]
    )

    await watcher.run(lambda: reads_left.pop(0))

    assert [call.args for call in healthy.handle.await_args_list] == [(events,), (events,)]
    host_report_events.asyncio.sleep.assert_awaited_with(HOST_REPORT_READ_SECONDS)


@pytest.mark.asyncio
async def test_a_redis_error_does_not_stop_the_next_read(reads_left) -> None:
    subscriber = Mock(handle=AsyncMock())
    registry = Mock(get_last_report_times=AsyncMock(side_effect=[ConnectionError("redis"), {}]))
    watcher = HostReportWatcher(registry, Mock(advance=Mock(return_value=[HostWentSilent(HOST)])), [subscriber])

    await watcher.run(lambda: reads_left.pop(0))

    subscriber.handle.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_read_without_events_calls_nobody(reads_left) -> None:
    subscriber = Mock(handle=AsyncMock())
    watcher = HostReportWatcher(
        Mock(get_last_report_times=AsyncMock(return_value={})), Mock(advance=Mock(return_value=[])), [subscriber]
    )

    await watcher.run(lambda: reads_left.pop(0))

    subscriber.handle.assert_not_awaited()
