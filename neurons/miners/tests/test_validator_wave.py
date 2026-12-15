import asyncio
from importlib import import_module
from unittest.mock import AsyncMock, Mock, patch

import bittensor
import pytest
from fastapi import FastAPI, Request

from clients.miner_portal_api import MinerPortalAPI
from core.config import settings
from dependencies.signer import get_central_signer


@pytest.fixture
def portal(monkeypatch):
    monkeypatch.setattr(MinerPortalAPI, "_refresh_lock", asyncio.Lock())
    monkeypatch.setattr(MinerPortalAPI, "_snapshot", {})
    monkeypatch.setattr(MinerPortalAPI, "_snapshot_fetched_at", None)
    monkeypatch.setattr(MinerPortalAPI, "_last_refresh_attempt_at", None)
    return MinerPortalAPI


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
