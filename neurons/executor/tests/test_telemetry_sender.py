import asyncio
import base64
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from datura.telemetry import Report, signing_bytes

from services import telemetry_sender as sender


def test_disabled_sender_does_not_read_key():
    load = Mock()
    asyncio.run(sender.run_reports("", load))
    load.assert_not_called()


def test_report_covers_origin_and_exact_bytes():
    key = Ed25519PrivateKey.generate()
    session = Mock()
    session.post.return_value = AsyncMock()
    session.post.return_value.__aenter__.return_value.status = 204
    report = Mock()
    report.model_dump_json.return_value = '{"version":1}'
    origin = "https://receiver.example"

    assert asyncio.run(sender.send_report(session, origin, key, report)) == 204

    request = session.post.call_args
    assert request.args == ("https://receiver.example/v1/liumd-reports",)
    assert not request.kwargs["allow_redirects"]
    signature = base64.b64decode(request.kwargs["headers"]["X-Lium-Signature"])
    key.public_key().verify(signature, signing_bytes(origin, request.kwargs["data"]))


@pytest.mark.parametrize("origin", ["http://receiver", "https://user@receiver", "https://receiver/api"])
def test_invalid_destination_never_posts(origin):
    session = Mock()
    with pytest.raises(ValueError):
        asyncio.run(sender.send_report(session, origin, Mock(), Mock()))
    session.post.assert_not_called()


def test_collector_timeout_kills_and_reaps(monkeypatch):
    child = Mock(returncode=None)
    child.communicate = AsyncMock(side_effect=TimeoutError)
    child.wait = AsyncMock()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=child))
    with pytest.raises(TimeoutError):
        asyncio.run(sender.collect())
    child.kill.assert_called_once()
    child.wait.assert_awaited_once()


def reading(boot_id, uptime, counters):
    return sender.LocalObservation(
        boot_id=boot_id, uptime_s=uptime, os=None, kernel=None, cpu=None, cpu_busy_pct=0,
        load_1m=None, memory=None, root_disk=None, docker_disk=None, io_interval_ms=150,
        disk_io=dict(devices=2, read_bytes_s=0, write_bytes_s=0, read_iops=0, write_iops=0, max_busy_pct=0),
        disk_counters=counters, network=None, gpu=None, processes=None, containers=None, docker_version=None,
    )


def test_disk_wait_uses_completed_operations_over_the_actual_reporting_interval():
    boot = uuid4()
    first = reading(boot, 10, {"a": (10, 2, 20, 5, 400), "b": (10, 4, 20, 5, 400)})
    second = reading(boot, 42, {"a": (11, 2, 28, 5, 32400), "b": (13, 6, 24, 14, 16400)})

    second.add_disk_latency(first)

    disk = second.disk_io
    assert (disk.read_await_ms, disk.write_await_ms) == (3, 4.5)
    assert (disk.avg_queue_depth, disk.disk_latency_interval_ms) == (1.5, 32000)
    body = Report(version=1, measured_at_ms=1, collection_ms=150, observation=second).model_dump_json()
    assert "disk_counters" not in body
    assert Report.model_validate_json(body).observation.disk_io == disk


def test_disk_wait_distinguishes_no_completions_from_zero_ms():
    boot = uuid4()
    first = reading(boot, 10, {"a": (1, 0, 0, 0, 0)})
    second = reading(boot, 40, {"a": (2, 0, 0, 0, 0)})

    second.add_disk_latency(first)

    assert second.disk_io.read_await_ms == 0
    assert second.disk_io.write_await_ms is None
    assert second.disk_io.avg_queue_depth == 0


@pytest.mark.parametrize("reason", ["first", "boot", "devices", "reset", "missing", "clock"])
def test_disk_wait_requires_comparable_snapshots(reason):
    boot = uuid4()
    first = reading(boot, 10, {"a": (1, 2, 3, 4, 5)})
    second = reading(boot, 40, {"a": (2, 3, 4, 5, 6)})
    if reason == "first":
        first = None
    elif reason == "boot":
        second.boot_id = uuid4()
    elif reason == "devices":
        second.disk_counters = {"b": (2, 3, 4, 5, 6)}
    elif reason == "reset":
        second.disk_counters["a"] = (2, 3, 4, 0, 6)
    elif reason == "missing":
        first.disk_counters = None
    elif reason == "clock":
        second.uptime_s = first.uptime_s

    second.add_disk_latency(first)

    assert second.disk_io.disk_latency_interval_ms is None
    assert second.disk_io.read_await_ms is None
    assert second.disk_io.write_await_ms is None
    assert second.disk_io.avg_queue_depth is None
