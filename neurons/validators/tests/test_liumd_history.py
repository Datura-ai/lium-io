"""Authenticated admission and connector delivery on an isolated Redis."""

import asyncio
import json
import os
import time
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import pytest_asyncio
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from datura.telemetry import Observation, Report, key_id, signing_bytes
from liumd_reports.forwarder import TelemetryForwarder
from liumd_reports.projection import COUNTERS, STREAM, project
from liumd_reports.store import ObservationStore, Registration
from protocol.vc_protocol.validator_requests import TelemetryBatch
from pydantic import ValidationError
from redis.asyncio import Redis

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def history():
    url = os.getenv("TEST_TELEMETRY_REDIS")
    if not url:
        pytest.skip("requires a disposable Redis")
    async with Redis.from_url(url) as redis:
        assert await redis.dbsize() == 0
        try:
            yield ObservationStore(redis, history_limit=3)
        finally:
            owned = [key async for key in redis.scan_iter("reports:*")]
            if owned:
                await redis.delete(*owned)


def sample():
    return Report(
        version=1, measured_at_ms=time.time_ns() // 1_000_000, collection_ms=201,
        observation=Observation(
            boot_id=uuid4(), uptime_s=10, os=None, kernel=None, cpu=None, cpu_busy_pct=0, load_1m=None,
            memory=None, root_disk=None, docker_disk=None, io_interval_ms=150, disk_io=None, network=None,
            gpu=None, processes=None, containers=None, docker_version=None,
        ),
    )


async def provision(store):
    key = Ed25519PrivateKey.generate()
    registration = Registration("pilot", uuid4())
    await store.pin(registration, key.public_key())
    body = sample().model_dump_json().encode()
    signature = key.sign(signing_bytes("https://trial", body))
    return registration, (key_id(key.public_key()), signature, "https://trial", body)


async def test_signed_admission_is_atomic_and_replay_safe(history):
    registration, request = await provision(history)

    statuses = await asyncio.gather(*(history.accept(*request) for _ in range(8)))

    assert sorted(statuses) == [204] + [409] * 7
    latest = await history.latest(registration)
    [(_, fields)] = await history.redis.xrange(STREAM)
    assert int(fields[b"received"]) == latest.received_at_ms
    assert fields[b"sample"] == project(latest.report, registration.name)
    assert 0 < await history.redis.pttl(f"reports:latest:{registration.name}") <= 90_000


async def test_disabled_history_updates_only_latest(history):
    store = ObservationStore(history.redis)
    registration, request = await provision(store)

    assert await store.accept(*request) == 204

    assert await store.latest(registration)
    assert not await history.redis.exists(STREAM)


async def test_wrong_stream_type_refuses_before_latest(history):
    registration, request = await provision(history)
    await history.redis.set(STREAM, "wrong")

    assert await history.accept(*request) == 503
    assert await history.latest(registration) is None


async def test_age_capacity_poison_and_socket_failure(history):
    redis = history.redis
    await redis.xadd(STREAM, {"sample": "{}"}, id="1-0")
    for _ in range(4):
        _, request = await provision(history)
        assert await history.accept(*request) == 204
    assert await redis.xlen(STREAM) == 3
    assert await redis.hget(COUNTERS, "expired") == b"1"
    assert await redis.hget(COUNTERS, "trimmed") == b"1"
    await redis.xadd(STREAM, {"sample": "invalid"})
    socket = AsyncMock()
    socket.send.side_effect = ConnectionError
    forwarder = TelemetryForwarder(redis, socket, lambda: True)

    with pytest.raises(ConnectionError):
        await forwarder.send_oldest()
    assert await redis.xlen(STREAM) == 3
    assert await redis.hget(COUNTERS, "invalid") == b"1"
    socket.send.side_effect = None
    assert await forwarder.send_oldest() == 3

    assert await redis.xlen(STREAM) == 0
    frame = TelemetryBatch.model_validate_json(socket.send.call_args.args[0])
    assert len(frame.samples) == 3
    assert all(s.cpu_busy_pct == 0 and s.gpu_count is None for s in frame.samples)
    socket.recv.assert_not_called()


async def test_lead_loss_keeps_inflight_ids_for_next_leader(history):
    _, request = await provision(history)
    assert await history.accept(*request) == 204
    socket = AsyncMock()
    ready = False
    forwarder = TelemetryForwarder(history.redis, socket, lambda: ready)
    assert await forwarder.send_oldest() == 0
    socket.send.assert_not_called()

    async def handoff(frame):
        nonlocal ready
        ready = False

    ready = True
    socket.send.side_effect = handoff
    await forwarder.send_oldest()
    assert await history.redis.xlen(STREAM) == 1
    assert await TelemetryForwarder(history.redis, AsyncMock(), lambda: True).send_oldest() == 1
    assert await history.redis.xlen(STREAM) == 0


async def test_projection_keeps_disk_latency_in_the_connector_batch(history):
    report = sample()
    raw = report.observation.model_dump()
    raw["disk_io"] = dict(
        devices=1, read_bytes_s=0, write_bytes_s=0, read_iops=0, write_iops=0, max_busy_pct=0,
        read_await_ms=0, write_await_ms=None, avg_queue_depth=1.5, disk_latency_interval_ms=30000,
    )
    report.observation = Observation.model_validate(raw)
    key = Ed25519PrivateKey.generate()
    await history.pin(Registration("pilot", uuid4()), key.public_key())
    body = report.model_dump_json().encode()
    signature = key.sign(signing_bytes("https://trial", body))
    socket = AsyncMock()

    assert await history.accept(key_id(key.public_key()), signature, "https://trial", body) == 204
    assert await TelemetryForwarder(history.redis, socket, lambda: True).send_oldest() == 1

    [host] = TelemetryBatch.model_validate_json(socket.send.call_args.args[0]).samples
    assert (host.read_await_ms, host.write_await_ms) == (0, None)
    assert (host.avg_queue_depth, host.disk_latency_interval_ms) == (1.5, 30000)


async def test_projection_keeps_gpu_measurements_without_tenant_fields():
    report = sample()
    gpu = dict(
        uuid=f"GPU-{uuid4()}", model="model", vram_total_mib=300, vram_used_mib=50,
        utilization_pct=98, memory_utilization_pct=15, temperature_c=60, power_mw=35000,
        power_limit_w=70, clock_mhz=1100, compute_process_count=1, process_vram_bytes=[1200],
    )
    raw = report.observation.model_dump()
    raw["gpu"] = dict(count=2, incomplete=False, driver="driver", devices=[gpu, {**gpu, "uuid": f"GPU-{uuid4()}"}])
    raw["processes"] = dict(count=10, running_observed=4, scan_limited=False, top_rss_bytes=[1200])
    raw["containers"] = dict(count=2, running=1, states=["running", "exited"])
    report.observation = Observation.model_validate(raw)

    event = json.loads(project(report, Registration("pilot", uuid4()).name))

    assert len(event["gpus"]) == 2
    assert event["gpus"][0]["power_mw"] == 35000
    assert not {"process_vram_bytes", "model"} & event["gpus"][0].keys()
    assert not {"top_rss_bytes", "states", "processes", "containers"} & event.keys()
    raw["gpu"]["devices"] = [gpu, gpu]
    with pytest.raises(ValidationError):
        Observation.model_validate(raw)


async def test_revoke_before_admission_and_expired_binding(history):
    registration, request = await provision(history)
    await history.redis.delete(f"reports:node:{registration.name}")
    assert await history.accept(*request) == 403
    await history.redis.delete(f"reports:key:{request[0]}")
    assert await history.accept(*request) == 403
    assert not await history.redis.exists(STREAM)


async def test_cancelled_removal_repeats_only_unretired_samples(history, monkeypatch):
    _, request = await provision(history)
    assert await history.accept(*request) == 204
    socket = AsyncMock()
    forwarder = TelemetryForwarder(history.redis, socket, lambda: True)
    with monkeypatch.context() as patch:
        patch.setattr(history.redis, "xdel", AsyncMock(side_effect=asyncio.CancelledError))
        with pytest.raises(asyncio.CancelledError):
            await forwarder.send_oldest()

    assert await forwarder.send_oldest() == 1
    assert not await history.redis.xlen(STREAM)
    first, second = socket.send.call_args_list
    assert json.loads(first.args[0])["samples"] == json.loads(second.args[0])["samples"]


async def test_byte_limit_and_reply_priority(history, monkeypatch):
    for _ in range(3):
        _, request = await provision(history)
        assert await history.accept(*request) == 204
    socket = AsyncMock()
    ready = False
    forwarder = TelemetryForwarder(history.redis, socket, lambda: ready, lambda: True)
    assert await forwarder.send_oldest() == 0
    socket.send.assert_not_called()
    monkeypatch.setattr("liumd_reports.forwarder.MAX_BATCH_BYTES", 1500)
    ready = True
    assert await forwarder.send_oldest() == 1
    assert len(socket.send.call_args.args[0].encode()) <= 1500
    assert await history.redis.xlen(STREAM) == 2


async def test_oversize_event_rejected_before_admission(history, monkeypatch):
    registration, request = await provision(history)
    monkeypatch.setattr("liumd_reports.store.MAX_EVENT_BYTES", 20)
    assert await history.accept(*request) == 413
    assert await history.latest(registration) is None
    assert not await history.redis.exists(STREAM)


async def test_runtime_sample_model_matches_protocol_source():
    root = Path(__file__).resolve().parents[3]
    protocol = root / "lium_protocol/lium_protocol/telemetry.py"
    runtime = root / "neurons/validators/src/liumd_reports/telemetry.py"
    assert runtime.read_bytes() == protocol.read_bytes()
