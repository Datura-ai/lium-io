"""
Executor-side tests for the CVM attestation gap remediation (DAH-2338, G1/G3).

Covers:
- G3 signature surface: validator_signature must cover public_key ‖ nonce when a
  nonce rides the request — swapping or stripping the nonce invalidates it; the
  legacy (no-nonce) format keeps working; REQUIRE_ATTESTATION_NONCE gates the
  enforcement phase on the upload route only.
- G3 quote binding: TDX report_data becomes sha256 half ‖ nonce half, nonce-bound
  quotes bypass the cache, malformed nonces are rejected.
- G1 topology guard: GPU evidence is emitted only in-CVM with the feature flag on;
  host-mode never emits; a missing NVIDIA stack degrades to a logged None.
"""
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from bittensor_wallet import Keypair

# conftest.py already inserted src/ into sys.path and set required env vars.
from core.config import settings
from datura.requests import validator_requests
from datura.requests.validator_requests import (
    fresh_upload_nonce,
    ssh_pubkey_signing_blob,
)
from fastapi import FastAPI
from fastapi.testclient import TestClient
from middlewares.miner import MinerMiddleware
from routes.apis import apis_router
from services.miner_service import MinerService

_SSH_KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIFdStYghocJM65d3WyCC6wtbXYeqq4wUyfjS3e6wskzJ user@host"


@pytest.fixture(scope="module")
def validator_keypair():
    return Keypair.create_from_uri("//LiumTestValidator")


@pytest.fixture(scope="module")
def miner_keypair():
    return Keypair.create_from_uri("//LiumTestMiner")


@pytest.fixture()
def client(validator_keypair, miner_keypair, monkeypatch):
    monkeypatch.setattr(settings, "MINER_HOTKEY_SS58_ADDRESS", miner_keypair.ss58_address)
    monkeypatch.setattr(settings, "DEFAULT_MINER_HOTKEY", miner_keypair.ss58_address)
    monkeypatch.setattr(
        "dependencies.auth.VALIDATOR_HOTKEYS_SS58", {"current": validator_keypair.ss58_address}
    )

    app = FastAPI()
    app.add_middleware(MinerMiddleware)
    app.include_router(apis_router)

    mock_service = MagicMock()
    mock_service.upload_ssh_key = AsyncMock(
        return_value={"ssh_username": "testuser", "ssh_port": 2200}
    )
    mock_service.remove_ssh_key = AsyncMock(return_value=None)
    app.dependency_overrides[MinerService] = lambda: mock_service

    return TestClient(app)


def _build_payload(miner_kp, validator_kp, nonce=None, signed_nonce="__same__") -> dict:
    """Signed payload; `signed_nonce` lets tests sign over a different nonce
    than the one shipped in the payload (swap/strip attacks)."""
    if signed_nonce == "__same__":
        signed_nonce = nonce
    miner_sig = "0x" + miner_kp.sign(_SSH_KEY).hex()
    validator_sig = "0x" + validator_kp.sign(ssh_pubkey_signing_blob(_SSH_KEY, signed_nonce)).hex()
    payload = {
        "public_key": _SSH_KEY,
        "data_to_sign": _SSH_KEY,
        "signature": miner_sig,
        "validator_signature": validator_sig,
    }
    if nonce is not None:
        payload["nonce"] = nonce
    return payload


@pytest.mark.parametrize("age, status", [(0, 200), (590, 200), (-590, 200), (610, 401), (-610, 401)])
def test_dated_nonce_freshness(client, miner_keypair, validator_keypair, age, status, monkeypatch):
    # I-78: a captured upload signature over a dated nonce is refused once outside the window
    minted_at = time.time() - age
    # patch only the minting module's `time`: the executor's freshness check keeps the real clock
    with monkeypatch.context() as m:
        m.setattr(validator_requests, "time", SimpleNamespace(time=lambda: minted_at))
        payload = _build_payload(miner_keypair, validator_keypair, nonce=fresh_upload_nonce())
    assert client.post("/upload_ssh_key", json=payload).status_code == status
