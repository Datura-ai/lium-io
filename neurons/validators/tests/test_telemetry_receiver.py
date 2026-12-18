import base64
import json
import logging
import socket
import time
from pathlib import Path
from threading import Thread
from uuid import uuid4

import pytest
import requests
import uvicorn
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from datura.telemetry import MAX_BYTES, REPORT_PATH, key_id, signing_bytes
from telemetry_receiver import create_app

ORIGIN = "https://telemetry.example"


@pytest.fixture
def receiver(monkeypatch):
    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes(Encoding.OpenSSH, PublicFormat.OpenSSH).decode()
    executor = str(uuid4())
    monkeypatch.setenv("LIUMD_REPORT_ORIGIN", ORIGIN)
    monkeypatch.setenv("LIUMD_PUBLIC_KEY", public)
    monkeypatch.setenv("LIUMD_EXECUTOR_UUID", executor)
    config = uvicorn.Config(create_app(), log_config=None, access_log=False, lifespan="off")
    server = uvicorn.Server(config)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{listener.getsockname()[1]}", key, executor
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


def report(offset=0):
    observation = json.loads(
        (Path(__file__).resolve().parents[3] / "datura/tests/telemetry.json").read_text()
    )
    return json.dumps(
        dict(
            version=1,
            measured_at_ms=time.time_ns() // 1_000_000 + offset,
            collection_ms=1000,
            observation=observation,
        ),
        separators=(",", ":"),
    ).encode()


def test_accept_once_and_log_only_metadata(receiver, caplog):
    base, key, executor = receiver
    body = report()
    signed = headers(key, body)
    caplog.set_level(logging.INFO, logger="uvicorn.error")

    response = requests.post(base + REPORT_PATH, timeout=3, data=body, headers=signed)

    assert response.status_code == 204 and not response.content
    assert executor in caplog.text and f"bytes={len(body)}" in caplog.text
    assert "dirty_bytes" not in caplog.text
    assert signed["x-lium-signature"] not in caplog.text
    assert signed["x-lium-key"] not in caplog.text
    assert (
        requests.post(base + REPORT_PATH, timeout=3, data=body, headers=signed).status_code == 409
    )


@pytest.mark.parametrize(
    "missing", [("x-lium-key",), ("x-lium-signature",), ("x-lium-key", "x-lium-signature")]
)
def test_missing_credentials_cannot_claim_a_sample(receiver, caplog, missing):
    base, key, executor = receiver
    body = report()
    signed = headers(key, body)
    incomplete = {name: value for name, value in signed.items() if name not in missing}
    caplog.set_level(logging.INFO, logger="uvicorn.error")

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
    caplog.set_level(logging.INFO, logger="uvicorn.error")

    response = requests.post(base + REPORT_PATH, timeout=3, data=body, headers=signed)

    assert response.status_code == 401
    assert executor not in caplog.text and "executor=-" in caplog.text


@pytest.mark.parametrize(
    "make_body",
    [
        lambda: b"{",
        lambda: b"{}",
        lambda: report(-95000),
        lambda: report(60000),
        lambda: report().replace(b'"dirty_bytes":100', b'"dirty_bytes":-1'),
    ],
    ids=["malformed", "empty", "expired", "future", "negative-dirty"],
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
