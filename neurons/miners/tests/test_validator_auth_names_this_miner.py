"""
A validator's signed REST headers are accepted only when they name this miner, within the time window, and
every request names the same miner.

Ephemeral keypairs sign the real payload shape (AuthenticationPayload.blob_for_signing); the services are the
only things replaced. The REST dependency and the route functions are called directly
(the miners lock has no httpx, so no TestClient); lium-io#1312's e2e stack exercises the same routes over HTTP.
"""

import time
from unittest.mock import AsyncMock, MagicMock

import bittensor
import pytest
from datura.requests.validator_requests import AuthenticationPayload, SimpleValidatorRequest
from fastapi import HTTPException

import dependencies.auth as auth_module
import routes.validator_interface as routes
from services.executor_service import ExecutorService
from services.validator_service import ValidatorService



@pytest.fixture(scope="module")
def validator_keypair():
    return bittensor.Keypair.create_from_uri("//LiumTestValidatorNames")


@pytest.fixture(scope="module")
def miner_keypair():
    return bittensor.Keypair.create_from_uri("//LiumTestMinerNames")


@pytest.fixture(scope="module")
def other_miner_keypair():
    return bittensor.Keypair.create_from_uri("//LiumTestOtherMinerNames")


def _settings(miner_keypair, central_mode: bool) -> MagicMock:
    # Pydantic Settings refuses setattr of non-fields, so the module's settings object is replaced whole
    wallet = MagicMock()
    wallet.get_hotkey.return_value = miner_keypair
    settings = MagicMock()
    settings.get_bittensor_wallet.return_value = wallet
    settings.CENTRAL_MODE = central_mode
    settings.RENTAL_REQUEST_HOOK = None
    return settings


# ---------------------------------------------------------------- REST dependency and routes -------------------------


def _headers(validator_keypair, miner_hotkey: str, *, signer=None, timestamp: int | None = None) -> dict:
    """The four headers MinerService._generate_auth_headers sends, as the dependency receives them."""
    payload = AuthenticationPayload(
        validator_hotkey=validator_keypair.ss58_address,
        miner_hotkey=miner_hotkey,
        timestamp=int(time.time()) if timestamp is None else timestamp,
    )
    signer = signer or validator_keypair
    return {
        "x_validator_hotkey": validator_keypair.ss58_address,
        "x_miner_hotkey": miner_hotkey,
        "x_timestamp": payload.timestamp,
        "x_signature": f"0x{signer.sign(payload.blob_for_signing()).hex()}",
    }


@pytest.fixture()
def rest(miner_keypair, monkeypatch):
    def make(central_mode: bool = False) -> tuple[MagicMock, MagicMock]:
        monkeypatch.setattr(
            auth_module.core_config, "settings", _settings(miner_keypair, central_mode)
        )
        validator_service = MagicMock(spec=ValidatorService)
        validator_service.is_valid_validator.return_value = True
        executor_service = MagicMock(spec=ExecutorService)
        executor_service.get_pod_logs = AsyncMock(return_value=[])
        executor_service.register_pubkey = AsyncMock(return_value=[])
        executor_service.deregister_pubkey = AsyncMock(return_value=None)
        return validator_service, executor_service

    return make


async def test_rest_headers_naming_another_miner_are_refused_403(
    rest, validator_keypair, other_miner_keypair
):
    """The docstring always promised this 403; the signature is valid, the miner is not us."""
    validator_service, _ = rest()

    with pytest.raises(HTTPException) as refused:
        await auth_module.verify_validator_auth_from_headers(
            **_headers(validator_keypair, other_miner_keypair.ss58_address),
            validator_service=validator_service,
        )

    assert refused.value.status_code == 403
    assert refused.value.detail == "Authentication names another miner"


@pytest.mark.parametrize("stranger_signs, registered, expected", [(True, True, 401), (False, False, 403)])
async def test_rest_headers_of_a_stranger_or_an_unregistered_validator_are_refused(
    rest, validator_keypair, miner_keypair, other_miner_keypair, stranger_signs, registered, expected
):
    validator_service, _ = rest()
    validator_service.is_valid_validator.return_value = registered
    signer = other_miner_keypair if stranger_signs else validator_keypair

    with pytest.raises(HTTPException) as refused:
        await auth_module.verify_validator_auth_from_headers(
            **_headers(validator_keypair, miner_keypair.ss58_address, signer=signer),
            validator_service=validator_service,
        )

    assert refused.value.status_code == expected


@pytest.mark.parametrize("stranger_signs, registered, expected", [(True, True, 401), (False, False, 403)])
async def test_the_executor_list_is_refused_to_a_stranger_or_an_unregistered_validator(
    rest, validator_keypair, other_miner_keypair, stranger_signs, registered, expected
):
    validator_service, _ = rest()
    validator_service.is_valid_validator.return_value = registered
    signer = other_miner_keypair if stranger_signs else validator_keypair
    hotkey = validator_keypair.ss58_address
    request = SimpleValidatorRequest(validator_hotkey=hotkey, signature=f"0x{signer.sign(hotkey).hex()}")

    with pytest.raises(HTTPException) as refused:
        await auth_module.verify_simple_validator_signature(request, validator_service)

    assert refused.value.status_code == expected


@pytest.mark.parametrize("offset", [-60, 60])
async def test_rest_headers_outside_the_time_window_are_refused_401(
    rest, validator_keypair, miner_keypair, offset
):
    """Signed headers are bounded in both directions: too old, and too far in the future."""
    validator_service, _ = rest()

    with pytest.raises(HTTPException) as refused:
        await auth_module.verify_validator_auth_from_headers(
            **_headers(
                validator_keypair, miner_keypair.ss58_address, timestamp=int(time.time()) + offset
            ),
            validator_service=validator_service,
        )

    assert refused.value.status_code == 401


async def test_rest_headers_with_a_huge_timestamp_are_refused_401_not_500(rest, validator_keypair, miner_keypair):
    """A 401-digit integer X-Timestamp is a far-future timestamp, not an OverflowError."""
    validator_service, _ = rest()
    headers = _headers(validator_keypair, miner_keypair.ss58_address)
    headers["x_timestamp"] = 10**400

    with pytest.raises(HTTPException) as refused:
        await auth_module.verify_validator_auth_from_headers(**headers, validator_service=validator_service)

    assert refused.value.status_code == 401


@pytest.mark.parametrize(
    "offset_ms, expected",
    [
        pytest.param(-10_001, 401, id="past-10s-plus-1ms"),
        pytest.param(-10_000, 200, id="past-10s"),
        pytest.param(10_000, 200, id="future-10s"),
        pytest.param(10_001, 401, id="future-10s-plus-1ms"),
    ],
)
async def test_millisecond_headers_use_an_exact_window(
    rest, validator_keypair, miner_keypair, monkeypatch, offset_ms, expected
):
    """A millisecond X-Timestamp is compared in milliseconds; the signature covers its whole-second floor."""
    now = 1_763_500_000
    monkeypatch.setattr(auth_module.time, "time", lambda: now + 0.5)
    validator_service, _ = rest()
    timestamp_ms = now * 1000 + offset_ms
    headers = _headers(validator_keypair, miner_keypair.ss58_address, timestamp=timestamp_ms // 1000)
    headers["x_timestamp"] = timestamp_ms

    if expected == 200:
        assert await auth_module.verify_validator_auth_from_headers(
            **headers, validator_service=validator_service
        ) == validator_keypair.ss58_address
    else:
        with pytest.raises(HTTPException) as refused:
            await auth_module.verify_validator_auth_from_headers(**headers, validator_service=validator_service)
        assert refused.value.status_code == expected


def _dependency_names(dependant) -> set[str]:
    names = {dependant.call.__name__} if dependant.call is not None else set()
    for sub in dependant.dependencies:
        names |= _dependency_names(sub)
    return names


def test_the_three_rest_routes_are_wired_to_the_miner_binding():
    """FastAPI resolves both dependencies on each route: the signed headers and the miner hotkey they named."""
    from fastapi.routing import APIRoute

    wanted = {
        "/api/validator/ssh-pubkey-submit",
        "/api/validator/ssh-pubkey-remove",
        "/api/validator/pod-logs",
    }
    seen = set()
    for route in routes.validator_router.routes:
        if isinstance(route, APIRoute) and route.path in wanted:
            names = _dependency_names(route.dependant)
            assert {"verify_validator_auth_from_headers", "authenticated_miner_hotkey"} <= names, (
                route.path,
                names,
            )
            seen.add(route.path)
    assert seen == wanted
