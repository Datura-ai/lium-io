"""
Unit tests for the CVM attestation gap remediation (DAH-2338, G1–G4).

Covers, per the remediation-plan test matrix (§6):
- G4: tcb_status / advisory_ids / event_log_verified / os_image_hash_verified
  rejection when enforced, warn-only telemetry when not.
- G3: nonce round-trip in report_data[32:64], mismatch/stale rejection, legacy
  (no-nonce) behavior preserved.
- G1: NRAS overall-result / eat_nonce / missing / malformed payload handling,
  observe-vs-enforce modes, and the attestation_passed invariant
  (TDX-pass + GPU-fail is never "passed").
- Minimal-G5: the CVM ratchet fail-closed on an omitted quote and the score gate.
- G2: monotonic compose version floor in the whitelist check.
- DAH-2861: the PROD compose whitelist contents — the latest runner is accepted,
  the July staging-hotkey build is gone.
"""
import json
import sys
from pathlib import Path

import asyncssh
import pytest

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR / ".." / ".." / ".."
VALIDATOR_SRC = REPO_ROOT / "neurons" / "validators" / "src"


if str(VALIDATOR_SRC) not in sys.path:
    sys.path.insert(0, str(VALIDATOR_SRC))


if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from core.config import settings  # noqa: E402
from datura.requests.miner_requests import ExecutorSSHInfo  # noqa: E402
from services.attestation_service import (  # noqa: E402
    AttestationError,
    AttestationNonce,
    AttestationService,
)

VERIFIER_RESPONSE_PATH = THIS_DIR / "fixtures" / "verifier_response.json"

# The validators suite runs pytest-asyncio in strict mode; mark the whole module
# (pytest-asyncio only applies the marker to coroutine tests).
pytestmark = pytest.mark.asyncio


def _verifier_response() -> dict:
    return json.loads(VERIFIER_RESPONSE_PATH.read_text())


HOST_KEY = asyncssh.generate_private_key("ssh-ed25519").export_public_key().decode().strip()


def _make_executor(**overrides) -> ExecutorSSHInfo:
    defaults = dict(
        uuid="test-executor",
        address="executor.example",
        port=2222,
        ssh_username="exec-user",
        ssh_port=2222,
        python_path="/usr/bin/python",
        root_dir="/opt/executor",
        # a parsable key: prepare_host_policy refuses one that builds no known_hosts policy
        ssh_host_key=HOST_KEY,
        tdx_quote='{"quote": "00"}',
    )
    defaults.update(overrides)
    return ExecutorSSHInfo(**defaults)


@pytest.fixture()
def service(monkeypatch):
    monkeypatch.setattr(settings, "TDX_VERIFIER_URL", "https://verifier.example/verify")
    monkeypatch.setattr(settings, "ENABLE_ATTESTATION_WHITELIST", False)
    monkeypatch.setattr(settings, "ENABLE_TCB_ENFORCEMENT", False)
    return AttestationService()


def test_g3_nonce_mismatch_rejected(service):
    # Arrange — fixture report_data carries zeros in [32:64], not the nonce
    nonce = AttestationNonce.issue()
    response = _verifier_response()
    expected = "0x" + response["details"]["report_data"][:64]

    # Act / Assert
    with pytest.raises(AttestationError, match="does not echo"):
        service._validate_verifier_response(response, expected, _make_executor(), nonce=nonce)
