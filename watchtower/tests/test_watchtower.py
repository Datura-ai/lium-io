"""
Tests for watchtower.py - Docker image monitoring and update service.
"""

import os
import sys
import time
from unittest.mock import DEFAULT, Mock, patch

import docker
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from models import WatchtowerDigestResponse

from watchtower import (
    RUNTIME_PROBE_LABEL,
    DigestMismatchError,
    pull_image_by_digest,
    verify_watchtower_signature,
)


@patch('watchtower.bittensor.Keypair')
def test_verify_watchtower_signature_raises_on_invalid_signature(mock_keypair_class):
    """Should raise when keypair.verify returns False."""
    # Arrange
    mock_keypair = Mock()
    mock_keypair.verify.return_value = False
    mock_keypair_class.return_value = mock_keypair
    payload = WatchtowerDigestResponse(
        digest="sha256:abc123",
        timestamp=int(time.time()),
        signature="0xinvalid_signature",
    )

    # Act / Assert — False from verify triggers an exception with a clear message
    with pytest.raises(Exception, match="Invalid signature"):
        verify_watchtower_signature(payload)


@patch('watchtower.bittensor.Keypair')
def test_verify_watchtower_signature_raises_on_stale_timestamp(mock_keypair_class):
    """Should raise when payload timestamp is more than 10 minutes in the past."""
    # Arrange
    mock_keypair = Mock()
    mock_keypair.verify.return_value = True
    mock_keypair_class.return_value = mock_keypair
    payload = WatchtowerDigestResponse(
        digest="sha256:abc123",
        timestamp=1000,  # far in the past
        signature="0xsig",
    )

    # Act / Assert — stale timestamp is rejected even with an otherwise valid signature
    with pytest.raises(Exception, match="timestamp out of allowed range"):
        verify_watchtower_signature(payload)


OLD_DIGEST = "sha256:" + "8c" * 32
NEW_DIGEST = "sha256:" + "d1" * 32
IMAGE = "daturaai/compute-subnet-executor-runner"


def _fake_image(digest: str, cmd=None, entrypoint=None):
    image = Mock()
    image.attrs = {
        "RepoDigests": [f"{IMAGE}@{digest}"],
        "Config": {"Cmd": cmd, "Entrypoint": entrypoint or ["/entrypoint.sh"]},
    }
    return image


def _client_with(container, old_image=None, pulled_image=None, stale_probes=()):
    client = Mock()
    client.images.get.return_value = old_image or _fake_image(OLD_DIGEST)
    client.images.pull.return_value = pulled_image or _fake_image(NEW_DIGEST)
    created = Mock()
    created.name, created.short_id = "executor-executor-runner-1", "newid"

    def containers_get(reference):
        if reference == "executor-runner":
            raise docker.errors.NotFound("no CVM-named runner")
        return created

    client.containers.get.side_effect = containers_get
    client.containers.list.return_value = [container] if container else []
    # the probe's own listing (B-176, stale probes by label) answers `client.stale_probes`; every
    # other listing keeps `return_value`, which the runner-lookup tests set per case
    client.stale_probes = list(stale_probes)

    def containers_list(all=False, filters=None):
        if (filters or {}).get("label") == RUNTIME_PROBE_LABEL:
            return list(client.stale_probes)
        return DEFAULT

    client.containers.list.side_effect = containers_list
    # the runtime probe container (B-176): starts and exits 0 unless a test says otherwise
    client.containers.create.return_value.wait.return_value = {"StatusCode": 0}
    client.api.create_container.return_value = {"Id": "newid"}
    client.api.create_endpoint_config.side_effect = lambda aliases=None: {"Aliases": aliases}
    client.api.create_networking_config.side_effect = lambda endpoints: {"EndpointsConfig": endpoints}
    return client


def test_pull_image_by_digest_rejects_an_image_without_the_requested_digest():
    """Regression: the daemon resolves the reference to a cached image whose RepoDigests
    do not carry the digest. Both attempts return such an image; the pull fails instead
    of restarting the runner on the wrong image."""
    client = _client_with(None)
    client.images.pull.return_value = _fake_image(OLD_DIGEST)

    with pytest.raises(DigestMismatchError):
        pull_image_by_digest(client, IMAGE, NEW_DIGEST)

    assert client.images.pull.call_count == 2


@pytest.fixture(autouse=True)
def _no_own_container(monkeypatch, tmp_path):
    """Outside a container by default (CVM stack, `docker run`): the runner lookup is not scoped."""
    monkeypatch.setattr("watchtower.MOUNTINFO_PATH", str(tmp_path / "absent"))

import json

import validator_trust_service as trust_service
from bittensor_wallet import Keypair
from datura.validator_trust import SignedTrustMessage, trust_line
from validator_trust_service import ValidatorTrust

OWNER = Keypair.create_from_uri("//WatchtowerTrustOwner")
NEW_OWNER = Keypair.create_from_uri("//WatchtowerTrustNewOwner")
OLD_VALIDATOR = Keypair.create_from_uri("//WatchtowerTrustOldValidator")
NEW_VALIDATOR = Keypair.create_from_uri("//WatchtowerTrustNewValidator")


def _signed_digest(keypair, digest="sha256:rotation", ts=None):
    ts = int(time.time()) if ts is None else ts
    return WatchtowerDigestResponse(
        digest=digest, timestamp=ts, signature="0x" + keypair.sign(f"{digest}:{ts}").hex()
    )


def _message(owner: Keypair, validator: Keypair, revision: int) -> SignedTrustMessage:
    line = trust_line(validator.ss58_address, revision)
    return SignedTrustMessage(message=line, signature="0x" + owner.sign(line).hex())


def _image(tmp_path, signed: SignedTrustMessage):
    image = tmp_path / f"image-{signed.message.rsplit(':', 1)[1]}.json"
    image.write_text(json.dumps(signed._asdict()))
    return image


def _start(tmp_path, image=None) -> ValidatorTrust:
    """A watchtower process starting from the image copy `image` (none when absent)."""
    trust = ValidatorTrust(image_message=image or tmp_path / "absent.json")
    trust.load()
    return trust


def _accepts(monkeypatch, trust: ValidatorTrust, keypair: Keypair) -> bool:
    """Whether a digest signed by `keypair` passes the watchtower's check while it holds `trust`."""
    import watchtower

    monkeypatch.setattr(watchtower, "validator_trust", trust)
    try:
        verify_watchtower_signature(_signed_digest(keypair))
        return True
    except Exception as e:
        assert "Invalid signature" in str(e)
        return False


@pytest.fixture(autouse=True)
def _release_owner(monkeypatch):
    monkeypatch.setattr(trust_service, "RELEASE_SUBNET_OWNER_COLDKEY", OWNER.ss58_address)
    monkeypatch.setattr("watchtower.WATCHTOWER_VALIDATOR_HOTKEY", OLD_VALIDATOR.ss58_address)


def test_higher_revision_wins_and_a_lower_or_equal_one_is_refused(tmp_path):
    trust = _start(tmp_path, _image(tmp_path, _message(OWNER, OLD_VALIDATOR, 5)))
    assert not trust.offer(_message(OWNER, NEW_VALIDATOR, 4))
    assert not trust.offer(_message(OWNER, NEW_VALIDATOR, 5))
    assert trust.report()["validator"] == OLD_VALIDATOR.ss58_address
    assert trust.offer(_message(OWNER, NEW_VALIDATOR, 6))
    assert trust.report()["validator"] == NEW_VALIDATOR.ss58_address
    # a rollback needs a higher revision too
    assert not trust.offer(_message(OWNER, OLD_VALIDATOR, 5))
    assert trust.offer(_message(OWNER, OLD_VALIDATOR, 7))
    assert trust.report() == {
        "validator": OLD_VALIDATOR.ss58_address, "revision": 7, "subnet_owner": OWNER.ss58_address
    }


def test_an_image_copy_not_signed_by_the_release_owner_is_ignored(tmp_path, monkeypatch):
    trust = _start(tmp_path, _image(tmp_path, _message(NEW_OWNER, NEW_VALIDATOR, 1)))
    assert trust.report()["validator"] is None
    assert _accepts(monkeypatch, trust, OLD_VALIDATOR)
    assert not _accepts(monkeypatch, trust, NEW_VALIDATOR)
