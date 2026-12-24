import base64
import json
import logging
import socket
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Thread
from uuid import uuid4

import pytest
import requests
import uvicorn
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from datura.telemetry import REPORT_PATH, key_id, signing_bytes
from telemetry_receiver import (
    create_app,
)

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


def report(offset=0, **readings):
    observation = json.loads(
        (Path(__file__).resolve().parents[3] / "datura/tests/telemetry.json").read_text()
    )
    return json.dumps(
        dict(
            version=1,
            measured_at_ms=time.time_ns() // 1_000_000 + offset,
            collection_ms=1000,
            observation=observation | readings,
        ),
        separators=(",", ":"),
    ).encode()


def logged_requests(caplog):
    lines = [record.getMessage() for record in caplog.records if record.name == "telemetry_receiver"]
    return [json.loads(line)["extra"] for line in lines]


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
