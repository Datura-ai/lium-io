import sys
from pathlib import Path

import bittensor

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "lium_protocol") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "lium_protocol"))

from lium_protocol.validator_to_backend import AuthenticateRequest as BackendAuthenticateRequest  # noqa: E402
from lium_protocol.validator_to_backend import AuthenticationPayload  # noqa: E402
from protocol.vc_protocol.validator_requests import AuthenticateRequest  # noqa: E402


def keypair() -> bittensor.Keypair:
    return bittensor.Keypair.create_from_uri("//LiumTestValidator")


def test_the_validator_announces_it_keeps_reset_answers_until_their_receipt():
    sent = AuthenticateRequest.from_keypair(keypair())

    received = BackendAuthenticateRequest.model_validate_json(sent.model_dump_json())

    assert received.answers_until_receipt is True


def test_the_signature_verifies_over_the_payload_without_the_flag():
    sent = AuthenticateRequest.from_keypair(keypair())

    received = BackendAuthenticateRequest.model_validate_json(sent.model_dump_json())

    assert keypair().verify(received.blob_for_signing(), bytes.fromhex(received.signature.removeprefix("0x")))
    assert received.blob_for_signing() == AuthenticationPayload(**sent.payload.model_dump()).blob_for_signing()
    assert "answers_until_receipt" not in received.blob_for_signing()
