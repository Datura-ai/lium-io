"""DAH-7442: the /containers/{container_name} signature names the container from the path.

Signatures below are real (ephemeral keypair), made the way the backend makes them.
"""

import asyncio
import json
import time

import pytest
from bittensor_wallet import Keypair
from fastapi import HTTPException

import dependencies.auth as auth
from payloads.backend import ContainerUtilizationPayload

GPUS = ["GPU-a"]


@pytest.fixture(scope="module")
def validator_keypair():
    return Keypair.create_from_uri("//LiumTestValidatorContainerName")


@pytest.fixture(autouse=True)
def trust_the_test_validator(validator_keypair, monkeypatch):
    monkeypatch.setattr(auth, "VALIDATOR_HOTKEYS_SS58", {"current": validator_keypair.ss58_address})


def _payload(keypair, signed_name: str | None, timestamp: int) -> ContainerUtilizationPayload:
    legacy = keypair.sign(json.dumps({"gpu_uuids": GPUS, "timestamp": timestamp}, sort_keys=True).encode()).hex()
    bound = None
    if signed_name is not None:
        message = {"container_name": signed_name, "gpu_uuids": GPUS, "timestamp": timestamp}
        bound = keypair.sign(json.dumps(message, sort_keys=True).encode()).hex()
    return ContainerUtilizationPayload(
        signature=legacy, gpu_uuids=GPUS, timestamp=timestamp, container_signature=bound
    )


def test_the_signature_for_its_own_container_is_accepted(validator_keypair):
    payload = _payload(validator_keypair, "container_a", int(time.time()))

    asyncio.run(auth.verify_container_signature("container_a", payload))


def test_a_signature_for_one_container_is_refused_for_another(validator_keypair):
    payload = _payload(validator_keypair, "container_a", int(time.time()))

    with pytest.raises(HTTPException) as refused:
        asyncio.run(auth.verify_container_signature("container_b", payload))

    assert refused.value.status_code == 401


def test_a_request_stripped_of_its_bound_signature_is_refused_for_another_container(validator_keypair):
    # a captured request for container_a, its container_signature removed, replayed for container_b:
    # the remaining valid unbound signature names no container, so it is never accepted
    payload = _payload(validator_keypair, "container_a", int(time.time()))
    payload.container_signature = None

    for name in ("container_b", "container_a"):
        with pytest.raises(HTTPException) as refused:
            asyncio.run(auth.verify_container_signature(name, payload))
        assert refused.value.status_code == 401
