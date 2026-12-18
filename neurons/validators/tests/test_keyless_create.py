"""A pod can be created with no SSH public key (keyless deploy) only when Jupyter is enabled.

The renter reaches a keyless pod only through Jupyter, and adds a key later through the add-key
route. Create refuses an empty key list without Jupyter; add-key and remove-key still refuse an
empty request.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, Mock

import pytest

from payload_models.payloads import (
    ContainerCreated,
    FailedContainerErrorCodes,
    FailedContainerRequest,
)
from test_deploy_optimizations import _patch_happy, _payload, _run, _ssh_client

from services.docker_service import DockerService


@pytest.fixture
def svc():
    return DockerService(
        ssh_service=Mock(),
        redis_service=Mock(
            get=AsyncMock(return_value=None),
            mget=AsyncMock(side_effect=lambda keys: [None] * len(keys)),
            set=AsyncMock(),
            write_atomically=AsyncMock(),
            get_rented_machine=AsyncMock(return_value=None),
            rented_machines_synced=AsyncMock(return_value=True),
        ),
        attestation_service=Mock(),
    )


@pytest.mark.asyncio
async def test_a_create_with_no_public_key_and_jupyter_is_created(svc, monkeypatch):
    _patch_happy(svc, monkeypatch, _ssh_client(inspect_exit=0))
    monkeypatch.setattr(
        svc,
        "generate_portMappings",
        AsyncMock(return_value=([(22, 20001, 20001), (8888, 20002, 20002)], (8888, 20002))),
    )

    result = await _run(svc, _payload(user_public_keys=[], enable_jupyter=True))

    assert isinstance(result, ContainerCreated), result


@pytest.mark.asyncio
async def test_a_create_with_no_public_key_and_no_jupyter_is_refused(svc, monkeypatch):
    _patch_happy(svc, monkeypatch, _ssh_client(inspect_exit=0))

    result = await _run(svc, _payload(user_public_keys=[]))

    assert isinstance(result, FailedContainerRequest), result
    assert result.error_code == FailedContainerErrorCodes.NoSshKeys
    assert result.failure_step == "validate_request"
