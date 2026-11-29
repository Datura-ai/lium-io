"""DAH-6430: /hardware_utilization and /ping accept a signature bound to this executor's miner hotkey
and a fresh timestamp; the legacy fixed-string form stays accepted while ACCEPT_UNBOUND_SIGNATURES."""

import asyncio
import time

import pytest
from bittensor_wallet import Keypair
from fastapi import HTTPException
from datura.rental_egress import RENTAL_EGRESS_APPLY_PATH, RENTAL_EGRESS_APPLY_PURPOSE
from payloads.backend import HardwareUtilizationPayload, PingPayload, RentalEgressApplyPayload

import dependencies.auth as auth
from core.config import settings

OWN = Keypair.create_from_uri("//LiumTestMinerOwn").ss58_address
OTHER = Keypair.create_from_uri("//LiumTestMinerOther").ss58_address


@pytest.fixture(scope="module")
def validator():
    return Keypair.create_from_uri("//LiumTestValidatorBound")


@pytest.fixture(autouse=True)
def setup(validator, monkeypatch):
    monkeypatch.setattr(auth, "VALIDATOR_HOTKEYS_SS58", {"current": validator.ss58_address})
    monkeypatch.setattr(settings, "MINER_HOTKEY_SS58_ADDRESS", OWN)
    monkeypatch.setattr(settings, "LIUM_POOL_HOTKEY", "")
    monkeypatch.setattr(settings, "CONTAINER_SIGNATURE_MAX_AGE_SECONDS", 5)


def _bound(validator, purpose, miner_hotkey, timestamp, payload_cls):
    sig = validator.sign(auth.bound_signing_message(purpose, miner_hotkey, timestamp).encode()).hex()
    legacy = validator.sign(purpose.encode()).hex()
    return payload_cls(signature=legacy, miner_hotkey=miner_hotkey, timestamp=timestamp, bound_signature=sig)


@pytest.mark.parametrize(
    "purpose,payload_cls,verifier",
    [
        ("hardware_utilization_request", HardwareUtilizationPayload, auth.verify_allowed_hotkey_signature),
        ("ping_request", PingPayload, auth.verify_ping_signature),
    ],
)
def test_bound_form(validator, purpose, payload_cls, verifier, monkeypatch):
    now = int(time.time())
    asyncio.run(verifier(_bound(validator, purpose, OWN, now, payload_cls)))  # accepted

    monkeypatch.setattr(auth, "ACCEPT_UNBOUND_SIGNATURES", False)
    asyncio.run(verifier(_bound(validator, purpose, OWN, now, payload_cls)))  # accepted without the legacy path
    for refused in (
        _bound(validator, purpose, OWN, now - 60, payload_cls),  # stale
        _bound(validator, purpose, OTHER, now, payload_cls),  # another miner's nodes
        _bound(validator, "ping_request" if purpose != "ping_request" else "hardware_utilization_request",
               OWN, now, payload_cls),  # signed for the other endpoint
    ):
        with pytest.raises(HTTPException) as err:
            asyncio.run(verifier(refused))
        assert err.value.status_code == 401


def test_a_refused_bound_form_falls_back_to_the_legacy_one_while_accepted(validator):
    # a stale bound signature (host clock off) with a valid legacy one: accepted during the rollout
    asyncio.run(auth.verify_ping_signature(_bound(validator, "ping_request", OWN, int(time.time()) - 60, PingPayload)))


def test_legacy_form_only_while_accepted(validator, monkeypatch):
    legacy = PingPayload(signature=validator.sign(b"ping_request").hex())
    asyncio.run(auth.verify_ping_signature(legacy))

    monkeypatch.setattr(auth, "ACCEPT_UNBOUND_SIGNATURES", False)
    with pytest.raises(HTTPException) as err:
        asyncio.run(auth.verify_ping_signature(legacy))
    assert err.value.status_code == 401


def test_the_rental_egress_apply_takes_the_bound_form_only(validator):
    # DAH-6855: a new endpoint, so the legacy fixed string is never enough, even while it is accepted elsewhere
    purpose, now = RENTAL_EGRESS_APPLY_PURPOSE, int(time.time())
    verify = auth.verify_rental_egress_apply_signature
    asyncio.run(verify(_bound(validator, purpose, OWN, now, RentalEgressApplyPayload)))  # accepted

    stranger = Keypair.create_from_uri("//LiumTestNotAValidator")
    for refused in (
        RentalEgressApplyPayload(),  # unsigned
        RentalEgressApplyPayload(signature=validator.sign(purpose.encode()).hex()),  # legacy form only
        _bound(stranger, purpose, OWN, now, RentalEgressApplyPayload),  # signed by a key that is no validator's
        _bound(validator, purpose, OWN, now - 60, RentalEgressApplyPayload),  # stale
        _bound(validator, purpose, OTHER, now, RentalEgressApplyPayload),  # another miner's nodes
        _bound(validator, "ping_request", OWN, now, RentalEgressApplyPayload),  # signed for another endpoint
    ):
        with pytest.raises(HTTPException) as err:
            asyncio.run(verify(refused))
        assert err.value.status_code == 401


def test_the_rental_egress_apply_is_reached_through_the_miner_middleware(validator, monkeypatch):
    # PR review: the middleware asks every unlisted POST for the miner's signature, which the validator's call
    # never carries; the route checks the validator's own, so it is on the middleware's self-authenticated list
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from middlewares.miner import MinerMiddleware
    from routes.apis import apis_router
    from services import rental_egress_service

    applied = []
    monkeypatch.setattr(rental_egress_service, "_apply_once", lambda: applied.append(1) or True)
    app = FastAPI()
    app.add_middleware(MinerMiddleware)
    app.include_router(apis_router)
    client = TestClient(app)

    now = int(time.time())
    signed = _bound(validator, RENTAL_EGRESS_APPLY_PURPOSE, OWN, now, RentalEgressApplyPayload)
    wire = {"miner_hotkey": OWN, "timestamp": now, "bound_signature": signed.bound_signature}  # the validator's body
    answer = client.post(RENTAL_EGRESS_APPLY_PATH, json=wire)
    assert (answer.status_code, answer.json(), applied) == (200, {"applied": True}, [1])

    other_purpose = _bound(validator, "ping_request", OWN, now, RentalEgressApplyPayload).bound_signature
    for refused in ({}, {**wire, "bound_signature": other_purpose}):
        assert client.post(RENTAL_EGRESS_APPLY_PATH, json=refused).status_code == 401
    assert applied == [1]

    # the same signed call again, as sent or re-encoded, is refused: each signed call is accepted once
    for replayed in (wire, {**wire, "bound_signature": "0x" + wire["bound_signature"].upper()}):
        answer = client.post(RENTAL_EGRESS_APPLY_PATH, json=replayed)
        assert (answer.status_code, answer.json()["detail"]) == (401, "Signed request already used")
    assert applied == [1]

    fresh = _bound(validator, RENTAL_EGRESS_APPLY_PURPOSE, OWN, now, RentalEgressApplyPayload).bound_signature
    admit = rental_egress_service.admit_requested_apply
    monkeypatch.setattr(rental_egress_service, "admit_requested_apply", lambda: False)
    busy = client.post(RENTAL_EGRESS_APPLY_PATH, json={**wire, "bound_signature": fresh})
    assert busy.status_code == 503  # busy: nothing more queued
    assert applied == [1]

    # stand check: a call turned away busy keeps its signature unspent, so the same call is taken once capacity frees
    monkeypatch.setattr(rental_egress_service, "admit_requested_apply", admit)
    resent = client.post(RENTAL_EGRESS_APPLY_PATH, json={**wire, "bound_signature": fresh})
    assert (resent.status_code, applied) == (200, [1, 1])
    # and a refused replay frees the slot it was admitted to: both slots still take a new call
    for _ in range(3):
        client.post(RENTAL_EGRESS_APPLY_PATH, json={**wire, "bound_signature": fresh})
    assert rental_egress_service.admit_requested_apply() and rental_egress_service.admit_requested_apply()
    rental_egress_service.release_requested_apply()
    rental_egress_service.release_requested_apply()


def test_a_spent_signature_stays_spent_through_the_last_second_it_is_fresh(validator, monkeypatch):
    # stand check: the window is whole seconds, so at T+max_age+0.5 the timestamp still passes; the replay must not
    signed_at = int(time.time())
    payload = _bound(validator, RENTAL_EGRESS_APPLY_PURPOSE, OWN, signed_at, RentalEgressApplyPayload)
    monkeypatch.setattr(auth, "_rental_egress_apply_signatures", auth.NonceCache())
    auth.spend_rental_egress_apply_signature(payload)

    late = signed_at + settings.CONTAINER_SIGNATURE_MAX_AGE_SECONDS + 0.5
    monkeypatch.setattr(time, "time", lambda: late)
    asyncio.run(auth.verify_rental_egress_apply_signature(payload))  # still fresh
    with pytest.raises(HTTPException) as err:
        auth.spend_rental_egress_apply_signature(payload)
    assert (err.value.status_code, err.value.detail) == (401, "Signed request already used")
