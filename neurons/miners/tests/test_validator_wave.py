import asyncio
import json
import logging
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import bittensor
import pytest
from datura.requests.validator_requests import AuthenticationPayload
from fastapi import FastAPI, Request

from clients.miner_portal_api import MinerPortalAPI
from core.config import settings
from dependencies import auth
from dependencies.signer import get_central_signer
from routes import validator_interface
from services.executor_service import ExecutorService, PubkeyRegistration

NOW = 1_800_000_000
VALIDATOR = bittensor.Keypair.create_from_uri("//WaveValidator")


async def _send_signed_request(app, action, timestamp):
    # The signature covers whole seconds for either timestamp unit.
    payload = AuthenticationPayload(
        validator_hotkey=VALIDATOR.ss58_address,
        miner_hotkey="miner",
        timestamp=timestamp // 1000 if timestamp > 1e12 else timestamp,
    )
    headers = {
        "content-type": "application/json",
        "x-validator-hotkey": VALIDATOR.ss58_address,
        "x-miner-hotkey": payload.miner_hotkey,
        "x-timestamp": str(timestamp),
        "x-signature": VALIDATOR.sign(payload.blob_for_signing()).hex(),
    }
    scope = {
        "type": "http", "method": "POST", "path": f"/api/validator/ssh-pubkey-{action}",
        "query_string": b"", "headers": [(k.encode(), v.encode()) for k, v in headers.items()],
    }
    body = {"public_key": "test", "validator_signature": "test", "miner_hotkey": payload.miner_hotkey}

    async def receive():
        return {"type": "http.request", "body": json.dumps(body).encode()}

    send = AsyncMock()
    await app(scope, receive, send)
    return send.await_args_list[0].args[0]["status"]


@pytest.mark.parametrize("action", ["submit", "remove"])
@pytest.mark.parametrize("offset", [-16, -12, -8, 0, 8, 12])
@pytest.mark.parametrize("milliseconds", [False, True])
async def test_validator_timing_before_and_after_authentication(
    monkeypatch, caplog, action, offset, milliseconds
):
    monkeypatch.setattr(settings, "CENTRAL_MODE", True)
    caplog.set_level(logging.INFO)
    elapsed = 0
    monkeypatch.setattr(auth, "time", SimpleNamespace(time=lambda: NOW + elapsed))
    monkeypatch.setattr(validator_interface, "time", SimpleNamespace(monotonic=lambda: 100 + elapsed))
    app = FastAPI()
    app.include_router(validator_interface.validator_router)
    service = Mock(spec=ExecutorService)
    service.register_pubkey.return_value = PubkeyRegistration(accepted=[], known_executor_ids=[])
    service.deregister_pubkey.return_value = []

    async def delayed_executor_service():
        nonlocal elapsed
        elapsed += 16
        return service

    app.dependency_overrides[auth.validator_dependency] = lambda: Mock(is_valid_validator=lambda _: True)
    app.dependency_overrides[validator_interface.key_service_dependency] = delayed_executor_service
    timestamp = (NOW + offset) * 1000 + 250 if milliseconds else NOW + offset

    status = await _send_signed_request(app, action, timestamp)

    operation = service.register_pubkey if action == "submit" else service.deregister_pubkey
    if abs(offset) > 10:
        assert status == 401
        assert "validator_timestamp_rejected" in caplog.text
        assert VALIDATOR.ss58_address not in caplog.text
        assert elapsed == 0
        operation.assert_not_awaited()
    else:
        assert status == 200
        assert elapsed == 16
        assert '"elapsed_ms": 16000' in caplog.text
        assert operation.await_args.kwargs["received_at"] == 100
        assert operation.await_args.kwargs["requested_at"] == NOW + offset + (0.25 if milliseconds else 0)


@pytest.fixture
def portal(monkeypatch):
    monkeypatch.setattr(MinerPortalAPI, "_refresh_task", None)
    monkeypatch.setattr(MinerPortalAPI, "_snapshot", {})
    monkeypatch.setattr(MinerPortalAPI, "_snapshot_fetched_at", None)
    monkeypatch.setattr(MinerPortalAPI, "_last_refresh_attempt_at", None)
    return MinerPortalAPI


async def test_cancelled_lookup_leaves_a_single_refresh_for_other_callers(portal):
    started = asyncio.Event()
    release = asyncio.Event()

    async def fetch(signer):
        started.set()
        await release.wait()
        return {"other": [{"id": "node"}]}

    with patch.object(portal, "_fetch_bulk_snapshot", side_effect=fetch) as refresh:
        first = asyncio.create_task(portal.fetch_executors("first", None, signer=VALIDATOR))
        async with asyncio.timeout(1):
            await started.wait()
        second = asyncio.create_task(portal.fetch_executors("other", None, signer=VALIDATOR))
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        release.set()

        assert await second == [{"id": "node"}]
        assert await portal.fetch_executors("absent", None, signer=VALIDATOR) == []
        refresh.assert_awaited_once_with(VALIDATOR)


async def test_unavailable_first_snapshot_is_not_an_empty_roster(portal):
    with patch.object(portal, "_fetch_bulk_snapshot", side_effect=TimeoutError) as refresh:
        for _ in range(2):
            with pytest.raises(RuntimeError, match="snapshot unavailable"):
                await portal.fetch_executors("first", None)
        refresh.assert_awaited_once()


@pytest.fixture
def miner_app(monkeypatch):
    with patch("core.utils.wait_for_services_sync"), patch("core.utils.configure_logs_of_other_modules"):
        miner = import_module("miner")
    monkeypatch.setattr(settings, "CENTRAL_MODE", True)
    monkeypatch.setattr(miner.validator_trust, "load", Mock())
    monkeypatch.setattr(miner, "run_validator_trust_refresh", AsyncMock())
    process = Mock(start=AsyncMock(), stop=AsyncMock())
    monkeypatch.setattr(miner, "Miner", lambda: process)
    return miner, process


async def test_central_signer_is_loaded_once_per_start_and_used_for_portal(portal, miner_app):
    miner, process = miner_app
    app = FastAPI()
    request = Request({"type": "http", "app": app})
    first, second = (bittensor.Keypair.create_from_uri(uri) for uri in ("//First", "//Second"))
    process.wallet.get_hotkey.side_effect = [first, second]
    session = Mock()
    session.get.return_value.__aenter__ = AsyncMock(return_value=Mock(status=200, json=AsyncMock(return_value={})))
    session.get.return_value.__aexit__ = AsyncMock(return_value=False)

    with (
        patch.object(type(settings), "get_bittensor_wallet", side_effect=AssertionError),
        patch("clients.miner_portal_api.trusted_session") as trusted,
    ):
        trusted.return_value.__aenter__.return_value = session
        async with miner.app_lifespan(app):
            signer = await get_central_signer(request)
            assert signer is first
            assert await get_central_signer(request) is first
            await portal.fetch_executors("first", None, signer=signer)
            assert session.get.call_args.kwargs["headers"]["hotkey"] == first.ss58_address
        async with miner.app_lifespan(app):
            assert await get_central_signer(request) is second
    assert process.wallet.get_hotkey.call_count == 2


async def test_signer_load_failure_prevents_startup(miner_app):
    miner, process = miner_app
    process.wallet.get_hotkey.side_effect = OSError("wallet unavailable")

    with pytest.raises(OSError, match="wallet unavailable"):
        async with miner.app_lifespan(FastAPI()):
            pytest.fail("served requests without a signer")
    process.start.assert_not_called()


async def test_standard_miner_does_not_preload_a_signer(miner_app, monkeypatch):
    miner, process = miner_app
    monkeypatch.setattr(settings, "CENTRAL_MODE", False)
    app = FastAPI()

    async with miner.app_lifespan(app):
        assert await get_central_signer(Request({"type": "http", "app": app})) is None
    process.wallet.get_hotkey.assert_not_called()
