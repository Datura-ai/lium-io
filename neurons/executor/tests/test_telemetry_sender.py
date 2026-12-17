import asyncio
import base64
from unittest.mock import AsyncMock, Mock

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from datura.telemetry import signing_bytes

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
