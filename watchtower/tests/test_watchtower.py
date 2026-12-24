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
    RunnerLookupError,
    container_create_kwargs,
    fetch_verified_digest,
    find_runner_container,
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


@patch('watchtower.verify_watchtower_signature')
@patch('watchtower.requests.get')
def test_fetch_verified_digest_returns_none_when_signature_invalid(mock_get, mock_verify):
    """Should return None when signature verification raises."""
    # Arrange
    mock_response = Mock()
    mock_response.json.return_value = {
        "digest": "sha256:tampered",
        "timestamp": 1234567890,
        "signature": "0xbadsignature",
    }
    mock_get.return_value = mock_response
    mock_verify.side_effect = Exception("Invalid signature")

    # Act
    with patch('watchtower.WATCHTOWER_ENDPOINT_URL', "http://test-endpoint.com/digest"):
        digest = fetch_verified_digest()

    # Assert — verification failure causes None to be returned
    assert digest is None


OLD_DIGEST = "sha256:" + "8c" * 32
NEW_DIGEST = "sha256:" + "d1" * 32
IMAGE = "daturaai/compute-subnet-executor-runner"
COMPOSE_LABELS = {
    "com.docker.compose.project": "executor",
    "com.docker.compose.service": "executor-runner",
    "com.docker.compose.config-hash": "abc",
}


def _fake_image(digest: str, cmd=None, entrypoint=None):
    image = Mock()
    image.attrs = {
        "RepoDigests": [f"{IMAGE}@{digest}"],
        "Config": {"Cmd": cmd, "Entrypoint": entrypoint or ["/entrypoint.sh"]},
    }
    return image


def _fake_container(name="executor-executor-runner-1", cmd=None, entrypoint=None, status="running", container_id=None):
    """The standard stack's runner: compose labels, `.env` bind, `unless-stopped`, one network."""
    container = Mock()
    container.name = name
    container.id = container_id or "0123456789abcdef" * 4
    container.short_id = container.id[:12]
    container.status = status
    container.attrs = {
        "Id": container.id,
        "Name": f"/{name}",
        "Image": "sha256:oldimageid",
        "Config": {
            "Cmd": cmd,
            "Entrypoint": entrypoint or ["/entrypoint.sh"],
            "Env": ["PATH=/usr/local/bin:/usr/bin"],
            "Labels": COMPOSE_LABELS,
            "WorkingDir": "/root/executor",
            "User": "",
        },
        "HostConfig": {
            "Binds": [
                "/var/run/docker.sock:/var/run/docker.sock:rw",
                "/home/lium/compute-subnet/neurons/executor/.env:/root/executor/.env:rw",
            ],
            "RestartPolicy": {"Name": "unless-stopped", "MaximumRetryCount": 0},
            "NetworkMode": "executor_default",
        },
        "NetworkSettings": {
            "Networks": {"executor_default": {"Aliases": ["executor-runner", container.id[:12]]}},
        },
    }
    return container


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


OWN_ID = "e" * 64


def _in_project(monkeypatch, tmp_path, client, project):
    mountinfo = tmp_path / "mountinfo"
    mountinfo.write_text(
        "1 0 0:1 / / rw - overlay overlay rw\n"
        f"2 1 259:1 /var/lib/docker/containers/{OWN_ID}/hostname /etc/hostname rw - ext4 /dev/root rw\n"
    )
    monkeypatch.setattr("watchtower.MOUNTINFO_PATH", str(mountinfo))
    own = Mock()
    own.labels = {"com.docker.compose.project": project} if project else {}
    get = client.containers.get.side_effect

    def containers_get(reference):
        return own if reference == OWN_ID else get(reference)

    client.containers.get.side_effect = containers_get


@pytest.mark.parametrize("error", [docker.errors.APIError("daemon busy"), docker.errors.NotFound("gone")])
def test_find_runner_container_fails_closed_when_its_own_container_cannot_be_inspected(monkeypatch, tmp_path, error):
    """Regression: a failed inspect of its own container read as "not in compose", and the next calls
    searched every stack on the host by name. It now raises before any lookup, so nothing is touched."""
    client = _client_with(_fake_container(name="executor-runner"))
    _in_project(monkeypatch, tmp_path, client, "executor")
    get = client.containers.get.side_effect

    def containers_get(reference):
        if reference == OWN_ID:
            raise error
        return get(reference)

    client.containers.get.side_effect = containers_get

    with pytest.raises(RunnerLookupError):
        find_runner_container(client)
    assert [c.args for c in client.containers.get.call_args_list] == [(OWN_ID,)]
    client.containers.list.assert_not_called()


@pytest.mark.parametrize(
    "project, listed, expected, removed",
    [
        # scoped: the daemon answers only this project's runner; a foreign CVM-named container and a
        # foreign `executor-runner-previous-*` are never looked up, so never returned or removed
        ("executor", ["runner"], "runner", []),
        # scoped, this project's own leftover beside its runner: cleared as before
        ("executor", ["runner", "own_leftover"], "runner", ["own_leftover"]),
        # unscoped (CVM / docker run): the CVM name wins, as before
        (None, [], "cvm", []),
        # unscoped, no CVM runner: the CVM leftover is found by name and restored, as before
        (None, [], "cvm_leftover", []),
    ],
)
def test_find_runner_container_name_lookups_only_outside_a_project(monkeypatch, tmp_path, project, listed, expected, removed):
    runner = _fake_container()
    own_leftover = _fake_container(name="executor-executor-runner-1-previous-abc123", status="exited")
    cvm = _fake_container(name="executor-runner")
    cvm_leftover = _fake_container(name="executor-runner-previous-abcd", status="exited")
    by_name = {"runner": runner, "own_leftover": own_leftover, "cvm": cvm, "cvm_leftover": cvm_leftover}
    client = _client_with(None)
    _in_project(monkeypatch, tmp_path, client, project)
    get = client.containers.get.side_effect

    def containers_get(reference):
        if reference == "executor-runner" and expected == "cvm":
            return cvm
        if reference == "executor-runner":
            raise docker.errors.NotFound("no CVM runner")
        return get(reference)

    client.containers.get.side_effect = containers_get

    def containers_list(all=False, filters=None):
        if "name" in (filters or {}):
            return [cvm_leftover] if expected == "cvm_leftover" else []
        return [by_name[n] for n in listed]

    client.containers.list.side_effect = containers_list

    assert find_runner_container(client) is by_name[expected]
    if project:
        assert not any("name" in (c.kwargs.get("filters") or {}) for c in client.containers.list.call_args_list)
        assert not any(c.args == ("executor-runner",) for c in client.containers.get.call_args_list)
    for name, container in by_name.items():
        assert container.remove.called == (name in removed)


def test_container_create_kwargs_takes_no_execution_settings_from_an_unverified_image():
    """DAH-5942 F-4: a runner made by `docker compose create` holds an image nobody verified.
    Env entries, working directory and user that came from that image are left to the signed
    image, compose-set values are kept, and an uninspectable image refuses the rebuild instead
    of copying its entrypoint."""
    runner = _fake_container(status="created")
    runner.attrs["Config"]["Env"] = ["PATH=/usr/bin", "LD_PRELOAD=/evil.so", "COMPOSE_SET=1"]
    runner.attrs["Config"]["WorkingDir"] = "/evil"
    runner.attrs["Config"]["User"] = "evil"
    image = _fake_image(OLD_DIGEST)
    image.attrs["Config"].update({"Env": ["PATH=/usr/bin", "LD_PRELOAD=/evil.so"], "WorkingDir": "/evil", "User": "evil"})
    client = _client_with(runner, old_image=image)

    kwargs = container_create_kwargs(client, runner, f"{IMAGE}@{NEW_DIGEST}")

    assert kwargs["environment"] == ["COMPOSE_SET=1"]
    assert kwargs["working_dir"] is None
    assert kwargs["user"] is None
    assert kwargs["entrypoint"] is None

    client.images.get.side_effect = docker.errors.ImageNotFound("gone")
    with pytest.raises(RuntimeError):
        container_create_kwargs(client, runner, f"{IMAGE}@{NEW_DIGEST}")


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
