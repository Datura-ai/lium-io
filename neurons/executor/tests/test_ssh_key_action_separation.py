"""A validator signature is good for one action: a removal never re-adds a key, an upload never removes one.

/remove_ssh_key used to take the validator's signature over the bare public key, the same message
/upload_ssh_key takes from a miner that relays no nonce, so a captured removal replayed to /upload_ssh_key
re-added the key it removed and restarted its expiry. Removals now sign ssh_pubkey_removal_blob.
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


def test_removal_signature_is_refused_on_upload(client, service, miner_kp, validator_kp):
    removal = _body(miner_kp, validator_kp, ssh_pubkey_removal_blob(_SSH_KEY))
    assert client.post("/remove_ssh_key", json=removal).status_code == 200
    assert client.post("/upload_ssh_key", json=removal).status_code == 401
    service.upload_ssh_key.assert_not_awaited()


@pytest.mark.parametrize("with_nonce", [False, True])
def test_upload_signature_is_refused_on_remove(client, service, miner_kp, validator_kp, with_nonce):
    nonce = fresh_upload_nonce() if with_nonce else None
    upload = _body(miner_kp, validator_kp, ssh_pubkey_signing_blob(_SSH_KEY, nonce), nonce)
    assert client.post("/upload_ssh_key", json=upload).status_code == 200
    assert client.post("/remove_ssh_key", json=upload).status_code == 401
    service.remove_ssh_key.assert_not_awaited()


def test_removal_signature_covers_the_key(client, service, miner_kp, validator_kp):
    other = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICiJ9rsVylv9MVj+4GMNeNOv1VbRmVqbJhLWMNcihfal other@host"
    assert client.post("/remove_ssh_key", json=_body(miner_kp, validator_kp, ssh_pubkey_removal_blob(other))).status_code == 401
    service.remove_ssh_key.assert_not_awaited()


def test_removal_blob_never_equals_an_upload_blob():
    removal = ssh_pubkey_removal_blob(_SSH_KEY)
    for nonce in (None, fresh_upload_nonce()):
        for miner in (None, "5Miner"):
            assert removal != ssh_pubkey_signing_blob(_SSH_KEY, nonce, miner)
    assert removal.splitlines()[1] == _SSH_KEY
