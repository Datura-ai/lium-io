import asyncio
import base64
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from datura.telemetry import REPORT_PATH, Report, signing_bytes

from services import telemetry_once


@pytest.mark.parametrize("status", [204, 302, 403, 503])
def test_one_invocation_collects_and_posts_exactly_once(monkeypatch, status):
    process = MagicMock(returncode=0)
    observation = (Path(__file__).resolve().parents[3] / "datura/tests/telemetry.json").read_bytes()
    process.communicate = AsyncMock(return_value=(observation, None))
    spawn = AsyncMock(return_value=process)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    session = MagicMock()
    session.__aenter__.return_value = session
    session.post.return_value.__aenter__.return_value.status = status
    monkeypatch.setattr(telemetry_once, "trusted_session", lambda: session)
    key = Ed25519PrivateKey.generate()
    origin = "https://telemetry.example"

    assert asyncio.run(telemetry_once.send_once(origin, key)) == status

    spawn.assert_awaited_once()
    assert spawn.await_args.args == ("/usr/local/bin/liumd", "telemetry")
    session.post.assert_called_once()
    request = session.post.call_args
    assert request.args == (origin + REPORT_PATH,)
    assert request.kwargs["allow_redirects"] is False
    body = request.kwargs["data"]
    assert Report.model_validate_json(body).observation.dirty_bytes == 100
    signature = base64.b64decode(request.kwargs["headers"]["X-Lium-Signature"])
    key.public_key().verify(signature, signing_bytes(origin, body))


@pytest.mark.parametrize(
    "origin",
    ["", "http://example", "https://user@example", "https://example/path", "https://example?x"],
)
def test_bad_destination_stops_before_collection(monkeypatch, origin):
    collect = AsyncMock()
    monkeypatch.setattr(telemetry_once, "collect", collect)

    with pytest.raises(ValueError):
        asyncio.run(telemetry_once.send_once(origin, Ed25519PrivateKey.generate()))

    collect.assert_not_awaited()


def test_timeout_kills_child_without_sending(monkeypatch):
    process = MagicMock(returncode=None)
    process.communicate = AsyncMock(side_effect=TimeoutError)
    process.wait = AsyncMock()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=process))
    session = MagicMock()
    monkeypatch.setattr(telemetry_once, "trusted_session", session)

    with pytest.raises(TimeoutError):
        asyncio.run(
            telemetry_once.send_once("https://telemetry.example", Ed25519PrivateKey.generate())
        )

    process.kill.assert_called_once()
    process.wait.assert_awaited_once()
    session.assert_not_called()
