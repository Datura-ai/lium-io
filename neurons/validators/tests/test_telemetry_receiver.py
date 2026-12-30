import base64
import json
import logging
import socket
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import requests
import uvicorn
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from datura.telemetry import MAX_BYTES, REPORT_PATH, key_id, signing_bytes
from redis.exceptions import ConnectionError as RedisConnectionError
from telemetry_receiver import REPLAY_RETENTION_SECONDS, create_app, create_registered_app

from services.telemetry_registry import REGISTRY

ORIGIN = "https://telemetry.example"


@pytest.fixture
def receiver(monkeypatch):
    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes(Encoding.OpenSSH, PublicFormat.OpenSSH).decode()
    executor = str(uuid4())
    monkeypatch.setenv("LIUMD_REPORT_ORIGIN", ORIGIN)
    monkeypatch.setenv("LIUMD_PUBLIC_KEY", public)
    monkeypatch.setenv("LIUMD_EXECUTOR_UUID", executor)
    with running_receiver(create_app()) as base:
        yield base, key, executor


@contextmanager
def running_receiver(app):
    config = uvicorn.Config(app, log_config=None, access_log=False, lifespan="on")
    server = uvicorn.Server(config)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{listener.getsockname()[1]}"
        finally:
            server.should_exit = True
            thread.join(timeout=5)
            assert not thread.is_alive()


def headers(key, body, origin=ORIGIN):
    return {
        "content-type": "application/json",
        "x-lium-key": key_id(key.public_key()),
        "x-lium-signature": base64.b64encode(key.sign(signing_bytes(origin, body))).decode(),
    }


def report(offset=0, collection_ms=1000, **readings):
    observation = json.loads(
        (Path(__file__).resolve().parents[3] / "datura/tests/telemetry.json").read_text()
    )
    return json.dumps(
        dict(
            version=1,
            measured_at_ms=time.time_ns() // 1_000_000 + offset,
            collection_ms=collection_ms,
            observation=observation | readings,
        ),
        separators=(",", ":"),
    ).encode()


def logged_requests(caplog):
    lines = [record.getMessage() for record in caplog.records if record.name == "telemetry_receiver"]
    return [json.loads(line)["extra"] for line in lines]


def test_accepted_report_is_logged_once_with_key_readings(receiver, caplog):
    base, key, executor = receiver
    gpu = {
        "uuid": "GPU-00000000-0000-4000-8000-000000000001",
        "vram_total_mib": 8192.0,
        "vram_used_mib": 87.0,
        "utilization_pct": 42.0,
        "temperature_c": 61,
        "power_mw": 7764,
        "power_limit_w": 180.0,
        "clock_mhz": 139,
        "clocks_event_reasons": 1,
    }
    body = report(
        docker_disk={"free_bytes": 4096, "free_inodes": 10, "read_only": False},
        network={
            "rx_bytes_s": 113.5,
            "tx_bytes_s": 65.5,
            "rx_errors": 0,
            "tx_errors": 0,
            "rx_drops": 0,
            "tx_drops": 0,
        },
        gpu={"count": 1, "incomplete": False, "devices": [gpu]},
        containers=[
            {"name": "pod_1", "state": "running", "since": 1797896100},
            {"name": "filler_2", "state": "exited", "since": 1797897677, "exit_code": 137},
            {"name": "pod_3", "state": "stopping", "since": 1797897600},
        ],
    )
    signed = headers(key, body)
    caplog.set_level(logging.INFO, logger="telemetry_receiver")

    response = requests.post(base + REPORT_PATH, timeout=3, data=body, headers=signed)
    repeated = requests.post(base + REPORT_PATH, timeout=3, data=body, headers=signed)

    assert response.status_code == 204 and not response.content
    assert repeated.status_code == 409
    accepted, rejected = logged_requests(caplog)
    assert accepted["executor_uuid"] == rejected["executor_uuid"] == executor
    assert accepted["status"] == 204 and accepted["bytes"] == len(body)
    assert accepted["readings"] == {
        "cpu_busy_pct": 0.0,
        "ram_available_bytes": 2048,
        "docker_disk": {"free_bytes": 4096},
        "disk_io": {"read_bytes_s": 0.0, "write_bytes_s": 1024.0, "write_await_ms": 0.5},
        "network": {"rx_bytes_s": 113.5, "tx_bytes_s": 65.5},
        "gpu": {
            "count": 1,
            "devices": [
                {
                    "uuid": gpu["uuid"],
                    "vram_used_mib": 87.0,
                    "utilization_pct": 42.0,
                    "temperature_c": 61,
                }
            ],
        },
        "docker_info_ok": False,
        "containers": [
            {"name": "pod_1", "state": "running", "since": 1797896100, "exit_code": None},
            {"name": "filler_2", "state": "exited", "since": 1797897677, "exit_code": 137},
            {"name": "pod_3", "state": "stopping", "since": 1797897600, "exit_code": None},
        ],
    }
    assert rejected["status"] == 409 and rejected["readings"] is None
    assert signed["x-lium-signature"] not in caplog.text
    assert signed["x-lium-key"] not in caplog.text


@pytest.mark.parametrize(
    "missing", [("x-lium-key",), ("x-lium-signature",), ("x-lium-key", "x-lium-signature")]
)
def test_missing_credentials_cannot_claim_a_sample(receiver, caplog, missing):
    base, key, executor = receiver
    body = report()
    signed = headers(key, body)
    incomplete = {name: value for name, value in signed.items() if name not in missing}
    caplog.set_level(logging.INFO, logger="telemetry_receiver")

    response = requests.post(base + REPORT_PATH, timeout=3, data=body, headers=incomplete)

    assert response.status_code == 401
    assert executor not in caplog.text
    assert (
        requests.post(base + REPORT_PATH, timeout=3, data=body, headers=signed).status_code == 204
    )


@pytest.mark.parametrize("failure", ["tampered", "unbound", "wrong_origin", "bad_signature"])
def test_unverified_request_has_no_executor_identity(receiver, caplog, failure):
    base, key, executor = receiver
    body = report()
    signed = headers(key, body)
    if failure == "tampered":
        body += b" "
    elif failure == "unbound":
        signed = headers(Ed25519PrivateKey.generate(), body)
    elif failure == "wrong_origin":
        signed = headers(key, body, "https://other.example")
    else:
        signed["x-lium-signature"] = "!" * 88
    caplog.set_level(logging.INFO, logger="telemetry_receiver")

    response = requests.post(base + REPORT_PATH, timeout=3, data=body, headers=signed)

    assert response.status_code == 401
    assert executor not in caplog.text
    (rejected,) = logged_requests(caplog)
    assert rejected["executor_uuid"] is None and rejected["readings"] is None


@pytest.mark.parametrize(
    "make_body",
    [
        lambda: b"{",
        lambda: b"{}",
        lambda: report(-660_000),
        lambda: report(660_000),
        lambda: report().replace(b'"dirty_bytes":100', b'"dirty_bytes":-1'),
        lambda: report(collection_ms=12_001),
    ],
    ids=["malformed", "empty", "expired", "future", "negative-dirty", "slow-collection"],
)
def test_invalid_reports_are_rejected_without_advancing_time(receiver, make_body):
    base, key, _ = receiver
    body = make_body()
    valid = report()

    assert (
        requests.post(
            base + REPORT_PATH, timeout=3, data=body, headers=headers(key, body)
        ).status_code
        == 422
    )
    assert (
        requests.post(
            base + REPORT_PATH, timeout=3, data=valid, headers=headers(key, valid)
        ).status_code
        == 204
    )


def test_report_that_took_12_seconds_to_collect_is_accepted(receiver):
    base, key, _ = receiver
    body = report(collection_ms=12_000)

    response = requests.post(base + REPORT_PATH, timeout=3, data=body, headers=headers(key, body))

    assert response.status_code == 204


@pytest.mark.parametrize(
    "change", [{"name": "postgres"}, {"state": "Exited (137)"}, {"since": -1}, {"exit_code": "137"}, {"image": "private"}]
)
def test_malformed_or_foreign_containers_are_rejected(receiver, change):
    base, key, _ = receiver
    body = report(containers=[{"name": "pod_1", "state": "exited", "since": 1797897677, "exit_code": 0} | change])

    response = requests.post(base + REPORT_PATH, timeout=3, data=body, headers=headers(key, body))

    assert response.status_code == 422


@pytest.mark.parametrize("offset", [-540_000, 540_000], ids=["behind", "ahead"])
def test_a_host_with_a_wrong_clock_is_heard(receiver, offset):
    base, key, _ = receiver

    assert submit(base, key, time.time_ns() // 1_000_000 + offset) == 204


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(
        "telemetry_receiver.time",
        SimpleNamespace(monotonic=lambda: clock.now, time_ns=time.time_ns),
    )
    return clock


# clock comes first: the receiver schedules its first cleanup when it is created
def test_repeated_report_is_rejected_until_retention_ends(clock, receiver):
    base, key, _ = receiver
    measured = time.time_ns() // 1_000_000
    assert submit(base, key, measured) == 204

    clock.now = REPLAY_RETENTION_SECONDS - 1
    assert submit(base, key, measured) == 409
    clock.now = REPLAY_RETENTION_SECONDS
    assert submit(base, key, measured) == 204


def test_limits_and_route(receiver):
    base, key, _ = receiver
    body = b"x" * (MAX_BYTES + 1)
    signed = headers(key, body)

    assert (
        requests.post(base + REPORT_PATH, timeout=3, data=body, headers=signed).status_code == 413
    )
    assert (
        requests.post(
            base + REPORT_PATH, timeout=3, data=body, headers={**signed, "content-encoding": "gzip"}
        ).status_code
        == 415
    )
    assert requests.get(base + "/docs", timeout=3).status_code == 404
    assert requests.get(base + REPORT_PATH, timeout=3).status_code == 405
    assert requests.post(base + REPORT_PATH + "/", timeout=3).status_code == 404


@pytest.fixture
def registered_receiver(monkeypatch):
    redis = AsyncMock()
    monkeypatch.setenv("LIUMD_REPORT_ORIGIN", ORIGIN)
    monkeypatch.setenv("REDIS_HOST", "redis.example")
    monkeypatch.setenv("REDIS_PORT", "6379")
    monkeypatch.setenv("TELEMETRY_READER_PASSWORD", "test")
    monkeypatch.setattr("telemetry_receiver.Redis", lambda **kwargs: redis)
    with running_receiver(create_registered_app()) as client:
        yield client, redis
    redis.aclose.assert_awaited_once()


def binding(executor, key):
    return (
        str(executor).encode()
        + b" "
        + key.public_key().public_bytes(Encoding.OpenSSH, PublicFormat.OpenSSH)
    )


def submit(client, key, measured, *, tamper=False):
    observation = json.loads(
        (Path(__file__).resolve().parents[3] / "datura/tests/telemetry.json").read_text()
    )
    body = json.dumps(
        dict(version=1, measured_at_ms=measured, collection_ms=1000, observation=observation)
    ).encode()
    signed = headers(key, body)
    return requests.post(
        client + REPORT_PATH, timeout=3, headers=signed, data=body + (b" " if tamper else b"")
    ).status_code


def test_verified_key_is_required_and_rate_is_per_executor(registered_receiver, caplog):
    client, redis = registered_receiver
    key, another = Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()
    executor = uuid4()
    now = time.time_ns() // 1_000_000
    caplog.set_level(logging.INFO, logger="telemetry_receiver")

    redis.hget.return_value = None
    assert submit(client, key, now) == 401
    redis.hget.return_value = binding(executor, key)
    assert submit(client, key, now, tamper=True) == 401
    assert str(executor) not in caplog.text
    assert submit(client, key, now) == 204
    redis.hget.assert_called_with(REGISTRY, key_id(key.public_key()))
    assert str(executor) in caplog.text
    assert submit(client, key, now) == 409
    assert submit(client, key, now + 1) == 429
    redis.hget.return_value = binding(uuid4(), another)
    assert submit(client, another, now) == 204
    redis.hget.return_value = None
    assert submit(client, key, now + 2) == 401


def test_a_late_retry_does_not_block_the_next_report(clock, registered_receiver):
    client, redis = registered_receiver
    key = Ed25519PrivateKey.generate()
    redis.hget.return_value = binding(uuid4(), key)
    measured = time.time_ns() // 1_000_000
    clock.now = 25
    assert submit(client, key, measured) == 204

    clock.now = 29
    assert submit(client, key, measured + 30_000) == 429
    clock.now = 30
    assert submit(client, key, measured + 30_000) == 204


def test_same_measurement_stays_rejected_after_reregistration(registered_receiver):
    client, redis = registered_receiver
    key = Ed25519PrivateKey.generate()
    measured = time.time_ns() // 1_000_000
    redis.hget.return_value = binding(uuid4(), key)
    assert submit(client, key, measured) == 204

    redis.hget.return_value = binding(uuid4(), key)

    assert submit(client, key, measured) == 409
    assert submit(client, key, measured + 1) == 204


def test_accepted_report_is_saved_for_its_executor(registered_receiver, caplog):
    client, redis = registered_receiver
    key = Ed25519PrivateKey.generate()
    executor = uuid4()
    redis.hget.return_value = binding(executor, key)
    measured = time.time_ns() // 1_000_000

    assert submit(client, key, measured) == 204
    assert submit(client, key, measured) == 409

    redis.set.assert_awaited_once()
    name, body = redis.set.await_args.args
    assert name == f"telemetry:latest:{executor}" and json.loads(body)["measured_at_ms"] == measured
    assert [request["saved"] for request in logged_requests(caplog)] == [True, False]


def test_report_is_accepted_when_redis_cannot_save_it(registered_receiver, caplog):
    client, redis = registered_receiver
    key = Ed25519PrivateKey.generate()
    redis.hget.return_value = binding(uuid4(), key)
    redis.set.side_effect = RedisConnectionError()

    assert submit(client, key, time.time_ns() // 1_000_000) == 204

    (accepted,) = logged_requests(caplog)
    assert accepted["saved"] is False and accepted["readings"]["ram_available_bytes"] == 2048


def test_registry_outage_and_mismatched_binding_fail_closed(registered_receiver):
    client, redis = registered_receiver
    now = time.time_ns() // 1_000_000
    key = Ed25519PrivateKey.generate()

    redis.hget.side_effect = RedisConnectionError()
    assert submit(client, key, now) == 503
    redis.hget.side_effect = None
    redis.hget.return_value = binding(uuid4(), Ed25519PrivateKey.generate())
    assert submit(client, key, now) == 503


@pytest.mark.parametrize("fingerprint", ["Z" * 64, "0" * 64])
def test_malformed_headers_do_not_read_redis(registered_receiver, fingerprint):
    client, redis = registered_receiver
    headers = {
        "Content-Type": "application/json",
        "X-Lium-Key": fingerprint,
        "X-Lium-Signature": "!" * 88,
    }

    assert (
        requests.post(client + REPORT_PATH, timeout=3, data=b"{}", headers=headers).status_code
        == 401
    )
    redis.hget.assert_not_called()
