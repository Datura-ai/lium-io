"""MinerMiddleware decides on the path the router dispatches on.

The router matches the ASGI scope path. The middleware must read that same value, never one rebuilt from
request headers, so the route that runs is always the route the decision was made for.

Ephemeral keypairs, the real middleware and the real routes; only the log store is replaced.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest
from bittensor_wallet import Keypair
from fastapi import FastAPI
from fastapi.testclient import TestClient
from middlewares.miner import MinerMiddleware
from routes.apis import apis_router
from services.pod_log_service import PodLogService

# conftest.py already inserted src/ into sys.path and set required env vars.
from core.config import settings

_CONTAINER = "pod_0b2a6d1e-9e2e-4e2e-8e2e-00000000a11e"


@pytest.fixture()
def store():
    service = MagicMock(spec=PodLogService)
    service.find_by_continer_name = AsyncMock(return_value=[{"event": "start", "container_name": _CONTAINER}])
    return service


@pytest.fixture()
def client(store, monkeypatch):
    monkeypatch.setattr(settings, "MINER_HOTKEY_SS58_ADDRESS", Keypair.create_from_uri("//LiumTestMinerScope").ss58_address)
    monkeypatch.setattr(settings, "DEFAULT_MINER_HOTKEY", Keypair.create_from_uri("//LiumTestPortalScope").ss58_address)
    app = FastAPI()
    app.add_middleware(MinerMiddleware)
    app.include_router(apis_router)
    app.dependency_overrides[PodLogService] = lambda: store

    @app.get("/scope_probe")
    async def _unlisted():  # pragma: no cover - the body must never run
        return {"reached": True}

    return TestClient(app)


def _stranger_signed(container_name: str) -> dict:
    stranger = Keypair.create_from_uri("//LiumTestStrangerScope")
    return {"container_name": container_name, "data_to_sign": container_name,
            "signature": "0x" + stranger.sign(container_name).hex()}


@pytest.mark.parametrize("host", ["a/ping?", "a/verify?", "a/hardware_utilization#", "a/containers?"])
def test_pod_logs_without_a_valid_miner_signature_is_401_whatever_the_host_header(client, store, host):
    response = client.post("/pod_logs", json=_stranger_signed(_CONTAINER), headers={"Host": host})

    assert response.status_code == 401, response.text
    store.find_by_continer_name.assert_not_awaited()


def test_pod_logs_with_a_garbage_signature_is_401_whatever_the_host_header(client, store):
    body = {"container_name": _CONTAINER, "data_to_sign": _CONTAINER, "signature": "0x00"}

    response = client.post("/pod_logs", json=body, headers={"Host": "a/ping?"})

    assert response.status_code == 401, response.text
    store.find_by_continer_name.assert_not_awaited()


@pytest.mark.parametrize("host", ["a/version?", "a/miner-identity?"])
def test_an_unlisted_get_is_401_whatever_the_host_header(client, host):
    response = client.get("/scope_probe", headers={"Host": host})

    assert response.status_code == 401, response.text


def test_a_plain_host_still_reaches_a_listed_get(client):
    response = client.get("/version", headers={"Host": "executor.example:8001"})

    assert response.status_code != 401, response.text
