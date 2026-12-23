"""services/telemetry_reports.py: one signed liumd report every 30 seconds."""

import asyncio
import json
import os

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from datura.telemetry import key_id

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


def test_a_report_without_a_receipt_raises_the_last_line_of_liumd(fake_liumd):
    fake_liumd("echo 'first line' >&2; echo 'liumd telemetry: HTTPS request failed' >&2; exit 1")

    with pytest.raises(RuntimeError, match="^liumd telemetry: HTTPS request failed$"):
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


def write_host_key(path):
    public_key = Ed25519PrivateKey.generate().public_key()
    path.write_bytes(public_key.public_bytes(Encoding.OpenSSH, PublicFormat.OpenSSH) + b" root@host\n")
    return public_key


def test_the_host_number_comes_from_the_host_key(monkeypatch, tmp_path):
    path = tmp_path / "host.pub"
    monkeypatch.setattr(telemetry_reports.settings, "SSH_HOST_KEY_PATH", str(path))

    public_key = write_host_key(path)

    assert telemetry_reports.read_host_number() == int(key_id(public_key), 16)


@pytest.mark.parametrize("host_number, reports", [(509, True), (510, False)])
def test_a_host_reports_when_its_number_falls_into_the_percent(monkeypatch, host_number, reports):
    monkeypatch.setattr(telemetry_reports, "REPORTING_HOSTS_PERCENT", 10)

    assert telemetry_reports.is_reporting_host(host_number) is reports


@pytest.mark.parametrize("now, pause", [(1_800_000_000.0, 12.345), (1_800_000_012.345, 0), (1_800_000_020.0, 22.345)])
def test_a_host_waits_for_its_own_send_time(now, pause):
    host_number = 12_345 * 100 + 7

    assert telemetry_reports.seconds_until_host_send_time(host_number, now) == pytest.approx(pause, abs=1e-3)


def test_send_times_of_hosts_spread_over_the_interval(monkeypatch, tmp_path):
    path = tmp_path / "host.pub"
    monkeypatch.setattr(telemetry_reports.settings, "SSH_HOST_KEY_PATH", str(path))
    hosts_per_second = [0] * telemetry_reports.REPORT_INTERVAL_SECONDS

    for _ in range(3000):
        write_host_key(path)
        send_time = telemetry_reports.seconds_until_host_send_time(telemetry_reports.read_host_number(), now=0)
        hosts_per_second[int(send_time)] += 1

    assert 50 < min(hosts_per_second) and max(hosts_per_second) < 160


def test_about_a_tenth_of_hosts_report(monkeypatch, tmp_path):
    path = tmp_path / "host.pub"
    monkeypatch.setattr(telemetry_reports.settings, "SSH_HOST_KEY_PATH", str(path))
    reporting = 0

    for _ in range(2000):
        write_host_key(path)
        reporting += telemetry_reports.is_reporting_host(telemetry_reports.read_host_number())

    assert 120 < reporting < 280


def test_a_host_outside_the_percent_sends_nothing(monkeypatch):
    monkeypatch.setattr(telemetry_reports, "read_host_number", lambda: telemetry_reports.REPORTING_HOSTS_PERCENT)

    asyncio.run(asyncio.wait_for(telemetry_reports.run_telemetry_reports(), timeout=1))


def test_a_host_without_a_readable_key_sends_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(telemetry_reports.settings, "SSH_HOST_KEY_PATH", str(tmp_path / "missing.pub"))

    asyncio.run(asyncio.wait_for(telemetry_reports.run_telemetry_reports(), timeout=1))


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

    monkeypatch.setattr(telemetry_reports, "read_host_number", lambda: 0)
    monkeypatch.setattr(telemetry_reports, "send_report", fake_send)
    monkeypatch.setattr(telemetry_reports, "seconds_until_host_send_time", lambda host_number, now: 7)
    monkeypatch.setattr(telemetry_reports.asyncio, "sleep", fake_sleep)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(telemetry_reports.run_telemetry_reports())

    # the first pause waits for the host's send time; an error is not an answer and keeps the last back-off
    assert pauses == [7, 30, 60, 120, 120, 30]


@pytest.mark.parametrize("name, value", [("TELEMETRY_REPORTS_ENABLED", False), ("COMPUTE_REST_API_URL", "")])
def test_nothing_is_sent_when_off(monkeypatch, name, value):
    monkeypatch.setattr(telemetry_reports.settings, name, value)

    asyncio.run(asyncio.wait_for(telemetry_reports.run_telemetry_reports(), timeout=1))
