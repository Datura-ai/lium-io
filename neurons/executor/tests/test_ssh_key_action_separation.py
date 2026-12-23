"""A validator signature is good for one action: a removal never re-adds a key, an upload never removes one.
"""

from unittest.mock import AsyncMock, MagicMock

from bittensor_wallet import Keypair
import pytest
from datura.requests.validator_requests import (
    fresh_upload_nonce,
    ssh_pubkey_removal_blob,
    ssh_pubkey_signing_blob,
)
from fastapi import FastAPI
from fastapi.testclient import TestClient

# conftest.py already inserted src/ into sys.path and set required env vars.
from core.config import settings
from middlewares.miner import MinerMiddleware
from routes.apis import apis_router
from services.miner_service import MinerService

_SSH_KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFdStYghocJM65d3WyCC6wtbXYeqq4wUyfjS3e6wskzJ user@host"


@pytest.fixture(scope="module")
def validator_kp():
    return Keypair.create_from_uri("//LiumTestValidator")


@pytest.fixture(scope="module")
def miner_kp():
    return Keypair.create_from_uri("//LiumTestMiner")


@pytest.fixture()
def service():
    mock_service = MagicMock()
    mock_service.upload_ssh_key = AsyncMock(return_value={"ssh_username": "u", "ssh_port": 2200})
    mock_service.remove_ssh_key = AsyncMock(return_value=None)
    return mock_service


@pytest.fixture()
def client(validator_kp, miner_kp, service, monkeypatch):
    monkeypatch.setattr(settings, "MINER_HOTKEY_SS58_ADDRESS", miner_kp.ss58_address)
    monkeypatch.setattr(settings, "DEFAULT_MINER_HOTKEY", miner_kp.ss58_address)
    monkeypatch.setattr(settings, "REQUIRE_ATTESTATION_NONCE", False)
    monkeypatch.setattr(settings, "REQUIRE_MINER_BOUND_SSH_KEY", False)
    monkeypatch.setattr("dependencies.auth.VALIDATOR_HOTKEYS_SS58", {"current": validator_kp.ss58_address})
    app = FastAPI()
    app.add_middleware(MinerMiddleware)
    app.include_router(apis_router)
    app.dependency_overrides[MinerService] = lambda: service
    return TestClient(app)


def _body(miner_kp, validator_kp, signed_blob: str, nonce: str | None = None) -> dict:
    body = {
        "public_key": _SSH_KEY,
        "data_to_sign": _SSH_KEY,
        "signature": "0x" + miner_kp.sign(_SSH_KEY).hex(),
        "validator_signature": "0x" + validator_kp.sign(signed_blob).hex(),
    }
    if nonce is not None:
        body["nonce"] = nonce
    return body


@pytest.mark.parametrize(
    "form, upload_status, removal_status",
    [
        ("removal", 401, 200),
        ("bare", 200, 401),
        ("dated", 200, 401),
    ],
)
def test_signature_is_scoped_to_one_action(client, service, miner_kp, validator_kp, form, upload_status, removal_status):
    nonce = fresh_upload_nonce() if form == "dated" else None
    blob = ssh_pubkey_removal_blob(_SSH_KEY) if form == "removal" else ssh_pubkey_signing_blob(_SSH_KEY, nonce)
    body = _body(miner_kp, validator_kp, blob, nonce)
    assert client.post("/upload_ssh_key", json=body).status_code == upload_status
    assert client.post("/remove_ssh_key", json=body).status_code == removal_status
    assert service.upload_ssh_key.await_count == int(upload_status == 200)
    assert service.remove_ssh_key.await_count == int(removal_status == 200)


@pytest.mark.parametrize("form", ["removal", "bare"])
def test_removal_signature_covers_the_key(client, service, miner_kp, validator_kp, form):
    other = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICiJ9rsVylv9MVj+4GMNeNOv1VbRmVqbJhLWMNcihfal other@host"
    signed = ssh_pubkey_removal_blob(other) if form == "removal" else other
    assert client.post("/remove_ssh_key", json=_body(miner_kp, validator_kp, signed)).status_code == 401
    service.remove_ssh_key.assert_not_awaited()


def test_remove_refuses_a_signature_from_no_validator(client, service, miner_kp):
    stranger = Keypair.create_from_uri("//NotAValidator")
    for signed in (ssh_pubkey_removal_blob(_SSH_KEY), _SSH_KEY):
        assert client.post("/remove_ssh_key", json=_body(miner_kp, stranger, signed)).status_code == 401
    service.remove_ssh_key.assert_not_awaited()


def test_removal_blob_never_equals_an_upload_blob():
    removal = ssh_pubkey_removal_blob(_SSH_KEY)
    for nonce in (None, fresh_upload_nonce()):
        for miner in (None, "5Miner"):
            assert removal != ssh_pubkey_signing_blob(_SSH_KEY, nonce, miner)
    assert removal.splitlines()[1] == _SSH_KEY
