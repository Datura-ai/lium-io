"""Use only the disposable TLS receiver and Redis described in the pilot guide."""

import asyncio
import base64
import os
import time
from contextlib import suppress
from uuid import uuid4

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from datura.telemetry import REPORT_PATH, Observation, Report, key_id, signing_bytes
from liumd_reports.store import ObservationStore, Registration
from redis.asyncio import Redis
from services.dial import trusted_session
from services.telemetry_sender import send_report

from services import telemetry_sender

ORIGIN = os.environ.get("LIUMD_REPORT_ORIGIN")
pytestmark = [pytest.mark.asyncio, pytest.mark.skipif(
    not os.getenv("TEST_LIUMD_RECEIVER"), reason="requires an isolated receiver"
)]


def sample():
    return Report(version=1, measured_at_ms=time.time_ns() // 1_000_000, collection_ms=200,
                  observation=Observation(boot_id=uuid4(), uptime_s=3600, os=None, kernel="6.12", cpu=None,
                      memory=None, cpu_busy_pct=0, load_1m=0, network=None, disk_io=None, root_disk=None,
                      docker_disk=None, io_interval_ms=150, docker_version=None, gpu=None, processes=None,
                      containers=None))


async def test_simultaneous_posts_expiry_and_revocation():
    key = Ed25519PrivateKey.generate()
    registration = Registration("test", uuid4())
    async with Redis.from_url(os.environ["LIUMD_REPORT_REDIS"]) as redis, trusted_session() as session:
        store = ObservationStore(redis)
        assert await send_report(session, ORIGIN, key, sample()) == 403
        await store.pin(registration, key.public_key())
        try:
            with pytest.raises(ValueError):
                await store.pin(registration, Ed25519PrivateKey.generate().public_key())
            report = sample()
            statuses = await asyncio.gather(*(send_report(session, ORIGIN, key, report) for _ in range(8)))
            assert sorted(statuses) == [204] + [409] * 7
            first = await store.latest(registration)
            assert first.report == report
            assert first == await store.latest(registration)
            assert await store.latest(Registration("other", registration.executor)) is None
            assert await send_report(session, ORIGIN, key, sample()) == 429
            latest = f"reports:latest:{registration.name}"
            assert 0 < await redis.pttl(latest) <= 90_000
            await redis.pexpire(latest, 1)
            await asyncio.sleep(0.02)
            assert await store.latest(registration) is None
        finally:
            assert await store.revoke(registration, key.public_key())
        assert await send_report(session, ORIGIN, key, sample()) == 403


async def test_bad_reports_do_not_replace_a_good_sample():
    key = Ed25519PrivateKey.generate()
    registration = Registration("test", uuid4())
    async with Redis.from_url(os.environ["LIUMD_REPORT_REDIS"]) as redis, trusted_session() as session:
        store = ObservationStore(redis)
        await store.pin(registration, key.public_key())
        try:
            report = sample()
            assert await send_report(session, ORIGIN, key, report) == 204
            for offset in (-91_000, 8_000):
                invalid = report.model_copy(update={"measured_at_ms": report.measured_at_ms + offset})
                assert await send_report(session, ORIGIN, key, invalid) == 422

            body = report.model_dump_json().encode()
            private = body.replace(b'"gpu":null', b'"gpu":null,"cmdline":"forbidden"')
            for sent, signed, audience, expected in (
                (body + b" ", body, ORIGIN, 401),
                (body, body, "https://other", 401),
                (private, private, ORIGIN, 422),
                (b" " * 65537, body, ORIGIN, 413),
            ):
                signature = key.sign(signing_bytes(audience, signed))
                headers = {"Content-Type":"application/json", "X-Lium-Key":key_id(key.public_key()),
                           "X-Lium-Signature":base64.b64encode(signature).decode()}
                async with session.post(ORIGIN + REPORT_PATH, headers=headers, data=sent) as response:
                    assert response.status == expected
            assert (await store.latest(registration)).report == report
        finally:
            await store.revoke(registration, key.public_key())
        assert await store.latest(registration) is None


@pytest.mark.skipif(not os.getenv("LIUMD_TEST_BINARY"), reason="requires a Linux collector")
async def test_real_report_schedule_and_expiry(monkeypatch):
    registration = Registration("periodic", uuid4())
    key = Ed25519PrivateKey.generate()
    collector = telemetry_sender.collect
    monkeypatch.setattr(telemetry_sender, "collect", lambda: collector(os.environ["LIUMD_TEST_BINARY"]))
    monkeypatch.setattr(telemetry_sender.random, "uniform", lambda *_: 0.0)
    async with Redis.from_url(os.environ["LIUMD_REPORT_REDIS"]) as redis:
        store = ObservationStore(redis)
        await store.pin(registration, key.public_key())
        try:
            sender = asyncio.create_task(telemetry_sender.run_reports(ORIGIN, lambda: key))
            try:
                async with asyncio.timeout(45):
                    first = None
                    while first is None:
                        await asyncio.sleep(0.2)
                        first = await store.latest(registration)
                    latest = first
                    while latest == first:
                        await asyncio.sleep(0.2)
                        latest = await store.latest(registration)
                    assert 29_000 <= latest.report.measured_at_ms - first.report.measured_at_ms < 32_000
                    first_disk = first.report.observation.disk_io
                    latest_disk = latest.report.observation.disk_io
                    if first_disk and latest_disk:
                        assert first_disk.disk_latency_interval_ms is None
                        assert 29_000 <= latest_disk.disk_latency_interval_ms < 32_000
                        assert latest_disk.avg_queue_depth >= 0
            finally:
                sender.cancel()
                with suppress(asyncio.CancelledError):
                    await sender
            async with asyncio.timeout(95):
                while await store.latest(registration) is not None:
                    await asyncio.sleep(0.5)
            assert 90_000 <= time.time_ns() // 1_000_000 - latest.report.measured_at_ms < 93_000
        finally:
            await store.revoke(registration, key.public_key())


async def test_clock_skew_does_not_allow_replay_after_payload_expiry():
    key = Ed25519PrivateKey.generate()
    registration = Registration("skew", uuid4())
    async with Redis.from_url(os.environ["LIUMD_REPORT_REDIS"]) as redis, trusted_session() as session:
        store = ObservationStore(redis)
        await store.pin(registration, key.public_key())
        try:
            report = sample()
            report.measured_at_ms += 4000
            assert await send_report(session, ORIGIN, key, report) == 204

            # An ahead-of-clock sample remains within the age limit after its payload expires.
            latest = f"reports:latest:{registration.name}"
            assert 0 < await redis.pttl(latest) <= 90_000
            await redis.delete(latest)
            assert await send_report(session, ORIGIN, key, report) == 409
            assert await store.latest(registration) is None
        finally:
            await store.revoke(registration, key.public_key())
