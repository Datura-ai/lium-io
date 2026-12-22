"""services/telemetry_reports.py: one signed liumd report every 30 seconds."""

import asyncio
import json
import os

import pytest

from services import telemetry_reports


@pytest.fixture
def fake_liumd(tmp_path, monkeypatch):
    def install(script):
        path = tmp_path / "liumd"
        path.write_text(f"#!/bin/sh\n{script}\n")
        path.chmod(0o755)
        monkeypatch.setattr(telemetry_reports, "LIUMD", str(path))

    return install


@pytest.mark.parametrize(
    "api_url, origin",
    [("https://lium.io/api", "https://lium.io"), ("https://dev.lium.io/api/", "https://dev.lium.io")],
)
def test_reports_go_to_the_host_of_the_configured_backend(api_url, origin):
    assert telemetry_reports.report_origin(api_url) == origin


def test_liumd_gets_the_origin_and_the_configured_host_key(fake_liumd, monkeypatch, tmp_path):
    seen = tmp_path / "seen"
    fake_liumd(
        f'echo "$1 $2 $LIUMD_REPORT_ORIGIN $SSH_HOST_KEY_PATH" > {seen}; echo \'{json.dumps({"status": 204})}\''
    )
    monkeypatch.setattr(telemetry_reports.settings, "SSH_HOST_KEY_PATH", "/keys/host.pub")

    status = asyncio.run(telemetry_reports.send_report("https://lium.io"))

    assert status == 204
    assert seen.read_text().strip() == "telemetry send https://lium.io /keys/host.pub"


def test_a_refused_report_returns_its_status(fake_liumd):
    fake_liumd(f"echo '{json.dumps({'status': 401})}'; exit 1")

    assert asyncio.run(telemetry_reports.send_report("https://lium.io")) == 401


def test_a_report_without_a_receipt_raises(fake_liumd):
    fake_liumd("echo 'liumd telemetry: HTTPS request failed' >&2; exit 1")

    with pytest.raises(ValueError):
        asyncio.run(telemetry_reports.send_report("https://lium.io"))


def test_a_hung_liumd_is_killed(fake_liumd, monkeypatch, tmp_path):
    pid_file = tmp_path / "pid"
    fake_liumd(f"echo $$ > {pid_file}; exec sleep 30")
    monkeypatch.setattr(telemetry_reports, "SEND_TIMEOUT_SECONDS", 1)

    with pytest.raises(TimeoutError):
        asyncio.run(telemetry_reports.send_report("https://lium.io"))

    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)


@pytest.mark.parametrize(
    "refused_in_a_row, delay", [(0, 30), (1, 60), (3, 240), (20, telemetry_reports.MAX_BACKOFF_SECONDS)]
)
def test_refused_reports_back_off_up_to_the_cap(refused_in_a_row, delay):
    assert telemetry_reports.report_interval(refused_in_a_row) == delay


def test_loop_backs_off_while_refused_and_survives_errors(monkeypatch):
    answers = iter([204, 401, 404, TimeoutError(), 204])
    pauses = []

    async def fake_send(origin):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def fake_sleep(seconds):
        pauses.append(round(seconds))
        if len(pauses) == 6:
            raise asyncio.CancelledError

    monkeypatch.setattr(telemetry_reports, "send_report", fake_send)
    monkeypatch.setattr(telemetry_reports.random, "uniform", lambda low, high: high)
    monkeypatch.setattr(telemetry_reports.asyncio, "sleep", fake_sleep)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(telemetry_reports.run_telemetry_reports())

    # the first pause spreads the fleet; an error is not an answer and keeps the last back-off
    assert pauses == [30, 30, 60, 120, 120, 30]


@pytest.mark.parametrize("name, value", [("TELEMETRY_REPORTS_ENABLED", False), ("COMPUTE_REST_API_URL", "")])
def test_nothing_is_sent_when_off(monkeypatch, name, value):
    monkeypatch.setattr(telemetry_reports.settings, name, value)

    asyncio.run(asyncio.wait_for(telemetry_reports.run_telemetry_reports(), timeout=1))
