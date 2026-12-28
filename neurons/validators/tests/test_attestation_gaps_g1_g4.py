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

import base64
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import asyncssh
import pytest
from clients.miner_rest import MinerRestClient

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR / ".." / ".." / ".."
VALIDATOR_SRC = REPO_ROOT / "neurons" / "validators" / "src"
if str(VALIDATOR_SRC) not in sys.path:
    sys.path.insert(0, str(VALIDATOR_SRC))
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from datura.requests.miner_requests import ExecutorSSHInfo  # noqa: E402
from datura.requests.validator_requests import ssh_pubkey_signing_blob  # noqa: E402

from core.config import settings  # noqa: E402
from services.attestation_service import (  # noqa: E402
    TDX_ATTESTED_EXECUTOR_SET,
    TDX_ATTESTED_HOST_KEYS,
    AttestationError,
    AttestationNonce,
    AttestationService,
    HostPolicyResult,
)
from services.task.score_calculator import calculate_scores  # noqa: E402

VERIFIER_RESPONSE_PATH = THIS_DIR / "fixtures" / "verifier_response.json"
TDX_FIXTURE_PATH = THIS_DIR / "fixtures" / "tdx_quote.json"

# The validators suite runs pytest-asyncio in strict mode; mark the whole module
# (pytest-asyncio only applies the marker to coroutine tests).
pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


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


class FakeRedis:
    def __init__(self):
        self.sets: dict[str, set] = {}
        self.kv: dict[str, str] = {}

    async def sadd(self, key, elem):
        self.sets.setdefault(key, set()).add(elem)

    async def is_elem_exists_in_set(self, key, elem):
        return elem in self.sets.get(key, set())

    async def get(self, key):
        return self.kv.get(key)

    async def set(self, key, value):
        self.kv[key] = value

    async def hset(self, key, field, value):
        self.kv[f"{key}:{field}"] = value

    async def hget(self, key, field):
        return self.kv.get(f"{key}:{field}")


def _jwt(claims: dict) -> str:
    def seg(obj):
        raw = base64.urlsafe_b64encode(json.dumps(obj).encode()).decode()
        return raw.rstrip("=")

    return f"{seg({'alg': 'none'})}.{seg(claims)}.sig"


def _nras_response(
    overall: bool = True,
    nonce: str | None = None,
    per_gpu: dict | None = None,
) -> list:
    overall_claims = {"x-nvidia-overall-att-result": overall}
    if nonce is not None:
        overall_claims["eat_nonce"] = nonce
    response = [["JWT", _jwt(overall_claims)]]
    if per_gpu is not None:
        response.append({name: _jwt(claims) for name, claims in per_gpu.items()})
    return response


@pytest.fixture()
def service(monkeypatch):
    monkeypatch.setattr(settings, "TDX_VERIFIER_URL", "https://verifier.example/verify")
    monkeypatch.setattr(settings, "ENABLE_ATTESTATION_WHITELIST", False)
    return AttestationService()


# ---------------------------------------------------------------------------
# G4 — TCB / advisory enforcement
# ---------------------------------------------------------------------------


def test_g4_bad_tcb_status_only_warns_on_rental_teardown(service):
    # Arrange — rental teardown verifies with enforce_tcb=False: the pinned host key suffices
    response = _verifier_response()
    response["details"]["tcb_status"] = "OutOfDate"
    expected = "0x" + response["details"]["report_data"][:64]

    # Act — must not raise
    service._validate_verifier_response(response, expected, _make_executor(), enforce_tcb=False)

    # Assert — the validation path still rejects the same quote
    with pytest.raises(AttestationError, match="tcb_status_not_allowed"):
        service._validate_verifier_response(response, expected, _make_executor())


@pytest.mark.parametrize("bad_status", ["OutOfDate", "SWHardeningNeeded", "ConfigurationNeeded"])
def test_g4_bad_tcb_status_rejected_when_enforced(service, monkeypatch, bad_status):
    # Arrange
    response = _verifier_response()
    response["details"]["tcb_status"] = bad_status
    expected = "0x" + response["details"]["report_data"][:64]

    # Act / Assert
    with pytest.raises(AttestationError, match="tcb_status_not_allowed"):
        service._validate_verifier_response(response, expected, _make_executor())


def test_g4_allowlisted_tcb_status_accepted(service, monkeypatch):
    # Arrange
    monkeypatch.setattr(settings, "TDX_ALLOWED_TCB_STATUSES", "UpToDate,SWHardeningNeeded")
    response = _verifier_response()
    response["details"]["tcb_status"] = "SWHardeningNeeded"
    expected = "0x" + response["details"]["report_data"][:64]

    # Act — must not raise
    service._validate_verifier_response(response, expected, _make_executor())


def test_g4_unexpected_advisory_rejected_when_enforced(service, monkeypatch):
    # Arrange
    response = _verifier_response()
    response["details"]["advisory_ids"] = ["INTEL-SA-00837"]
    expected = "0x" + response["details"]["report_data"][:64]

    # Act / Assert
    with pytest.raises(AttestationError, match="advisory_present"):
        service._validate_verifier_response(response, expected, _make_executor())


def test_g4_allowlisted_advisory_accepted(service, monkeypatch):
    # Arrange
    monkeypatch.setattr(settings, "TDX_ALLOWED_ADVISORY_IDS", "INTEL-SA-00837")
    response = _verifier_response()
    response["details"]["advisory_ids"] = ["INTEL-SA-00837"]
    expected = "0x" + response["details"]["report_data"][:64]

    # Act — must not raise
    service._validate_verifier_response(response, expected, _make_executor())


@pytest.mark.parametrize("flag", ["event_log_verified", "os_image_hash_verified"])
@pytest.mark.parametrize("enforce_tcb", [True, False])
def test_g4_unverified_flags_always_rejected(service, flag, enforce_tcb):
    # Arrange — also beside a TCB status that alone would be passed over
    response = _verifier_response()
    response["details"][flag] = False
    response["details"]["tcb_status"] = "OutOfDate"
    expected = "0x" + response["details"]["report_data"][:64]

    # Act / Assert
    with pytest.raises(AttestationError, match=flag.replace("_verified", "_not_verified")):
        service._validate_verifier_response(response, expected, _make_executor(), enforce_tcb=enforce_tcb)


# ---------------------------------------------------------------------------
# G3 — freshness nonce
# ---------------------------------------------------------------------------


def test_g3_nonce_round_trip_accepted(service):
    # Arrange — report_data[32:64] echoes the issued nonce
    nonce = AttestationNonce.issue()
    response = _verifier_response()
    prefix = response["details"]["report_data"][:64]
    response["details"]["report_data"] = prefix + nonce.value_hex

    # Act — must not raise
    service._validate_verifier_response(response, "0x" + prefix, _make_executor(), nonce=nonce)


def test_g3_nonce_mismatch_rejected(service):
    # Arrange — fixture report_data carries zeros in [32:64], not the nonce
    nonce = AttestationNonce.issue()
    response = _verifier_response()
    expected = "0x" + response["details"]["report_data"][:64]

    # Act / Assert
    with pytest.raises(AttestationError, match="does not echo"):
        service._validate_verifier_response(response, expected, _make_executor(), nonce=nonce)


def test_g3_stale_nonce_rejected(service, monkeypatch):
    # Arrange — nonce issued beyond the TTL window
    monkeypatch.setattr(settings, "ATTESTATION_NONCE_TTL_SECONDS", 600)
    nonce = AttestationNonce.issue()
    nonce.issued_at = time.time() - 601
    response = _verifier_response()
    prefix = response["details"]["report_data"][:64]
    response["details"]["report_data"] = prefix + nonce.value_hex

    # Act / Assert
    with pytest.raises(AttestationError, match="nonce expired"):
        service._validate_verifier_response(response, "0x" + prefix, _make_executor(), nonce=nonce)


def test_g3_legacy_no_nonce_still_accepted(service):
    # Arrange — no nonce issued: the legacy prefix-only check applies
    response = _verifier_response()
    expected = "0x" + response["details"]["report_data"][:64]

    # Act — must not raise
    service._validate_verifier_response(response, expected, _make_executor(), nonce=None)


# ---------------------------------------------------------------------------
# DAH-5314 — verifier reject: reason in the error, one retry on a transient reject
# ---------------------------------------------------------------------------


def test_verifier_reject_error_carries_reason_and_flags(service):
    # Arrange
    response = _verifier_response()
    response["is_valid"] = False
    response["reason"] = "collateral fetch timed out"
    expected = "0x" + response["details"]["report_data"][:64]

    # Act / Assert
    with pytest.raises(AttestationError) as exc:
        service._validate_verifier_response(response, expected, _make_executor())
    msg = str(exc.value)
    assert "is_valid=False" in msg
    assert "quote_verified=True" in msg
    assert "report_data_match=True" in msg
    assert "collateral fetch timed out" in msg


def _tdx_executor(service) -> tuple[ExecutorSSHInfo, str]:
    executor = _make_executor()
    return executor, service._expected_report_data(executor.ssh_host_key)


@pytest.mark.parametrize("flag", ["is_valid", "quote_verified"])
async def test_verify_tdx_retries_once_on_transient_reject(service, monkeypatch, flag):
    # Arrange — first answer rejects a quote that binds our report_data, second passes
    good = _verifier_response()
    executor, expected = _tdx_executor(service)
    good["details"]["report_data"] = expected[2:] + "00" * 32
    bad = json.loads(json.dumps(good))
    if flag == "is_valid":
        bad["is_valid"] = False
    else:
        bad["details"]["quote_verified"] = False
    answers = [bad, good]
    calls = []

    async def fake_call(self, quote_json, ex):
        calls.append(quote_json)
        return answers.pop(0)

    monkeypatch.setattr(AttestationService, "_call_verifier", fake_call)

    # Act
    await service._verify_tdx(executor)

    # Assert — same quote posted twice
    assert len(calls) == 2 and calls[0] == calls[1]


async def test_verify_tdx_retries_once_on_verifier_internal_error(service, monkeypatch):
    # Arrange — shape dstack verifier v0.5.11 returns for an internal error, then success
    good = _verifier_response()
    executor, expected = _tdx_executor(service)
    good["details"]["report_data"] = expected[2:] + "00" * 32
    bad = json.loads(json.dumps(good))
    bad["is_valid"] = False
    bad["reason"] = "Internal error: failed to fetch collateral"
    bad["details"]["quote_verified"] = False
    bad["details"]["report_data"] = None
    answers = [bad, good]
    calls = []

    async def fake_call(self, quote_json, ex):
        calls.append(quote_json)
        return answers.pop(0)

    monkeypatch.setattr(AttestationService, "_call_verifier", fake_call)

    # Act
    await service._verify_tdx(executor)

    # Assert
    assert len(calls) == 2


async def test_verify_tdx_no_retry_on_genuine_reject_with_no_report_data(service, monkeypatch):
    # Arrange — quote invalid, no report_data, reason is not an internal error
    bad = _verifier_response()
    executor, _ = _tdx_executor(service)
    bad["is_valid"] = False
    bad["reason"] = "quote verification failed"
    bad["details"]["quote_verified"] = False
    bad["details"]["report_data"] = None
    calls = []

    async def fake_call(self, quote_json, ex):
        calls.append(quote_json)
        return bad

    monkeypatch.setattr(AttestationService, "_call_verifier", fake_call)

    # Act / Assert
    with pytest.raises(AttestationError):
        await service._verify_tdx(executor)
    assert len(calls) == 1


async def test_verify_tdx_gives_up_after_one_retry(service, monkeypatch):
    # Arrange
    bad = _verifier_response()
    executor, expected = _tdx_executor(service)
    bad["details"]["report_data"] = expected[2:] + "00" * 32
    bad["is_valid"] = False
    calls = []

    async def fake_call(self, quote_json, ex):
        calls.append(quote_json)
        return bad

    monkeypatch.setattr(AttestationService, "_call_verifier", fake_call)

    # Act / Assert
    with pytest.raises(AttestationError, match="Verifier rejected"):
        await service._verify_tdx(executor)
    assert len(calls) == 2


@pytest.mark.parametrize("case", ["report_data", "nonce"])
async def test_verify_tdx_no_retry_on_report_data_or_nonce_mismatch(service, monkeypatch, case):
    # Arrange — report_data does not bind our host key, or does not echo the nonce
    bad = _verifier_response()
    executor, expected = _tdx_executor(service)
    nonce = None
    if case == "report_data":
        bad["details"]["report_data"] = "11" * 64
    else:
        nonce = AttestationNonce.issue()
        bad["details"]["report_data"] = expected[2:] + "00" * 32
    bad["is_valid"] = False
    calls = []

    async def fake_call(self, quote_json, ex):
        calls.append(quote_json)
        return bad

    monkeypatch.setattr(AttestationService, "_call_verifier", fake_call)

    # Act / Assert
    with pytest.raises(AttestationError):
        await service._verify_tdx(executor, nonce=nonce)
    assert len(calls) == 1


async def test_g3_every_wave_is_challenged_with_the_nonce_the_miner_is_sent(service):
    upload_nonce = AttestationNonce.issue().value_hex

    sent = await service.maybe_issue_nonce(upload_nonce)
    unsent = await service.maybe_issue_nonce(None)

    assert sent.value_hex == upload_nonce
    assert unsent is not None and unsent.value_hex != upload_nonce


def test_g3_signing_blob_covers_nonce():
    # Arrange
    nonce = AttestationNonce.issue()

    # Act
    legacy_blob = ssh_pubkey_signing_blob("ssh-ed25519 AAAA key")
    nonce_blob = ssh_pubkey_signing_blob("ssh-ed25519 AAAA key", nonce.value_hex)

    # Assert — stripping or swapping the nonce changes the signed message
    assert legacy_blob == "ssh-ed25519 AAAA key"
    assert nonce_blob != legacy_blob
    assert nonce.value_hex in nonce_blob
    assert ssh_pubkey_signing_blob("ssh-ed25519 AAAA key", "ff" * 32) != nonce_blob


def test_miner_bound_signature_covers_the_miner_hotkey():
    import bittensor

    kp = bittensor.Keypair.create_from_uri("//LiumTestValidator")
    svc = MinerRestClient()
    key, nonce = "ssh-ed25519 AAAA key", "ab" * 32
    sig = svc.sign_validator_pubkey(kp, key, nonce=nonce, miner_hotkey="5Miner")
    assert kp.verify(ssh_pubkey_signing_blob(key, nonce, "5Miner"), sig)
    assert not kp.verify(ssh_pubkey_signing_blob(key, nonce, "5Other"), sig)
    # the legacy validator_signature blob is unchanged, so executors that predate the check keep working
    assert not kp.verify(ssh_pubkey_signing_blob(key, nonce), sig)
    assert kp.verify(ssh_pubkey_signing_blob(key, nonce), svc.sign_validator_pubkey(kp, key, nonce=nonce))


# ---------------------------------------------------------------------------
# G1 — NVIDIA GPU attestation (validator verification side)
# ---------------------------------------------------------------------------


def _gpu_payload(nonce_hex: str) -> str:
    return json.dumps(
        {"nonce": nonce_hex, "evidence_list": [{"evidence": "ZXY=", "certificate": "chain"}],
         "arch": "HOPPER"}
    )


async def test_g1_missing_payload_none_on_attestation_event(service):
    # Act / Assert — observe-only: not performed, never raised
    assert await service._verify_gpu(_make_executor(nvidia_payload=None), AttestationNonce.issue()) is None


async def test_g1_missing_payload_none_outside_event(service):
    # Act / Assert — observe-only: not performed
    assert await service._verify_gpu(_make_executor(nvidia_payload=None), None) is None


async def test_g1_malformed_payload_observed_as_false(service):
    # Act / Assert
    assert await service._verify_gpu(_make_executor(nvidia_payload="not-json{"), AttestationNonce.issue()) is False


async def test_g1_unbound_nonce_is_logged_not_raised(service, monkeypatch):
    # Arrange — payload carries a self-generated nonce, not the issued challenge
    nonce = AttestationNonce.issue()
    self_nonce = "ab" * 32
    executor = _make_executor(nvidia_payload=_gpu_payload(self_nonce))

    async def fake_post(payload, executor_):
        return _nras_response(overall=True, nonce=self_nonce)

    monkeypatch.setattr(service, "_post_nras", fake_post)

    # Act / Assert — checked against its own nonce; the caller never claims nvcc for it
    assert await service._verify_gpu(executor, nonce) is True


async def test_g1_nras_outage_on_a_challenged_wave_never_rejects_the_node(service, monkeypatch):
    # Arrange — every wave carries a nonce; NRAS is down (nothing listens on port 9)
    monkeypatch.setattr(settings, "NVIDIA_NRAS_URL", "http://127.0.0.1:9/")
    nonce = AttestationNonce.issue()
    executor = _make_executor(nvidia_payload=_gpu_payload(nonce.value_hex))

    # Act
    gpu = await service._verify_gpu(executor, nonce)

    # Assert — undeterminable, not raised and not verified-bad: the TDX result alone decides
    assert gpu is None
    assert HostPolicyResult(attestation_digest="0xabc", gpu_attestation_passed=gpu).attestation_passed is True


CHALLENGE = "aa" * 32


@pytest.mark.parametrize(
    "challenged, payload, nras, expected_tee_type",
    [
        (True, _gpu_payload(CHALLENGE), "pass", "dstack/tdx+nvcc"),  # bound to the issued challenge
        (True, _gpu_payload("ab" * 32), "pass", "dstack/tdx"),  # replayable self-nonce
        (False, _gpu_payload(CHALLENGE), "pass", "dstack/tdx"),  # no challenge issued
        (True, None, "pass", "dstack/tdx"),  # evidence missing
        (True, "not-json{", "pass", "dstack/tdx"),  # evidence malformed
        (True, _gpu_payload(CHALLENGE), "fail", "dstack/tdx"),  # failed verdict
        (True, _gpu_payload(CHALLENGE), "outage", "dstack/tdx"),  # NRAS unreachable
    ],
)
async def test_g1_only_a_passed_verdict_bound_to_the_challenge_claims_gpu_cc(
    service, monkeypatch, challenged, payload, nras, expected_tee_type
):
    # Arrange
    nonce = AttestationNonce(value_hex=CHALLENGE) if challenged else None
    executor = _make_executor(nvidia_payload=payload)

    async def fake_tdx(executor_, nonce=None, enforce_tcb=True):
        return "digest", "dstack/tdx"

    async def fake_post(payload_, executor_):
        if nras == "outage":
            raise AttestationError("NRAS unreachable")
        echoed = json.loads(payload_)["nonce"] if isinstance(payload_, str) else payload_["nonce"]
        return _nras_response(overall=nras == "pass", nonce=echoed)

    monkeypatch.setattr(service, "_verify_tdx", fake_tdx)
    monkeypatch.setattr(service, "_post_nras", fake_post)
    monkeypatch.setattr(service, "_build_known_hosts", lambda executor_: object())

    # Act
    result = await service.prepare_host_policy(executor, nonce=nonce)

    # Assert — observe-only: the node is never rejected, only the label differs
    assert result.tee_type == expected_tee_type
    assert result.attestation_digest == "digest"


async def test_g1_gpu_is_not_verified_without_a_tdx_digest(service, monkeypatch):
    # Arrange — the verifier accepted the quote but sent no os_image_hash (no digest); the GPU evidence is garbage
    async def fake_tdx(executor_, nonce=None, enforce_tcb=True):
        return None, "dstack/tdx"

    monkeypatch.setattr(service, "_verify_tdx", fake_tdx)
    monkeypatch.setattr(service, "_build_known_hosts", lambda executor_: object())

    # Act
    result = await service.prepare_host_policy(_make_executor(nvidia_payload="x"), nonce=AttestationNonce.issue())

    # Assert — no GPU verdict, so the score gate cannot read garbage evidence as a passed TDX attestation
    assert result.gpu_attestation_passed is None
    assert result.attestation_passed is False


async def test_g1_nras_overall_failure_observed_as_false(service, monkeypatch):
    # Arrange — verified-bad is recorded, never raised
    nonce = AttestationNonce.issue()
    executor = _make_executor(nvidia_payload=_gpu_payload(nonce.value_hex))

    async def fake_post(payload, executor_):
        return _nras_response(overall=False, nonce=nonce.value_hex)

    monkeypatch.setattr(service, "_post_nras", fake_post)

    # Act / Assert
    assert await service._verify_gpu(executor, nonce) is False


async def test_g1_eat_nonce_mismatch_observed_as_false(service, monkeypatch):
    # Arrange — NRAS echoes a different nonce than the payload claimed
    nonce = AttestationNonce.issue()
    executor = _make_executor(nvidia_payload=_gpu_payload(nonce.value_hex))

    async def fake_post(payload, executor_):
        return _nras_response(overall=True, nonce="cd" * 32)

    monkeypatch.setattr(service, "_post_nras", fake_post)

    # Act / Assert
    assert await service._verify_gpu(executor, nonce) is False


async def test_g1_per_gpu_claims_checked(service, monkeypatch):
    # Arrange — one GPU reports measres failure
    nonce = AttestationNonce.issue()
    executor = _make_executor(nvidia_payload=_gpu_payload(nonce.value_hex))

    async def fake_post(payload, executor_):
        return _nras_response(
            overall=True,
            nonce=nonce.value_hex,
            per_gpu={"GPU-0": {"measres": "success", "eat_nonce": nonce.value_hex},
                     "GPU-1": {"measres": "fail", "eat_nonce": nonce.value_hex}},
        )

    monkeypatch.setattr(service, "_post_nras", fake_post)

    # Act / Assert
    assert await service._verify_gpu(executor, nonce) is False


async def test_g1_nras_pass_returns_true(service, monkeypatch):
    # Arrange
    nonce = AttestationNonce.issue()
    executor = _make_executor(nvidia_payload=_gpu_payload(nonce.value_hex))

    async def fake_post(payload, executor_):
        return _nras_response(
            overall=True,
            nonce=nonce.value_hex,
            per_gpu={"GPU-0": {"measres": "success", "eat_nonce": nonce.value_hex,
                               "dbgstat": "disabled", "secboot": True}},
        )

    monkeypatch.setattr(service, "_post_nras", fake_post)

    # Act / Assert
    assert await service._verify_gpu(executor, nonce) is True


async def test_g1_nras_unreachable_is_undeterminable(service, monkeypatch):
    # Arrange
    nonce = AttestationNonce.issue()
    executor = _make_executor(nvidia_payload=_gpu_payload(nonce.value_hex))

    async def fake_post(payload, executor_):
        raise AttestationError("NRAS unreachable for executor x: boom")

    monkeypatch.setattr(service, "_post_nras", fake_post)

    # Act / Assert — observe-only: undeterminable, not verified-bad
    assert await service._verify_gpu(executor, nonce) is None


def test_g1_attestation_passed_invariant():
    # Assert — TDX pass + GPU fail can never surface as passed
    assert HostPolicyResult(attestation_digest="d", gpu_attestation_passed=False).attestation_passed is False
    assert HostPolicyResult(attestation_digest="d", gpu_attestation_passed=True).attestation_passed is True
    assert HostPolicyResult(attestation_digest="d", gpu_attestation_passed=None).attestation_passed is True
    assert HostPolicyResult(attestation_digest=None).attestation_passed is False


# ---------------------------------------------------------------------------
# Minimal-G5 — CVM ratchet + score gate
# ---------------------------------------------------------------------------


async def test_g5_a_verified_quote_stores_the_host_key_it_came_with(monkeypatch):
    # Arrange
    monkeypatch.setattr(settings, "TDX_VERIFIER_URL", "https://verifier.example/verify")
    redis = FakeRedis()
    service = AttestationService(redis_service=redis)
    monkeypatch.setattr(service, "_verify_tdx", AsyncMock(return_value=("digest", "tdx")))
    monkeypatch.setattr(service, "_verify_gpu", AsyncMock(return_value=None))

    # Act
    await service.prepare_host_policy(_make_executor())

    # Assert
    assert await redis.hget(TDX_ATTESTED_HOST_KEYS, "test-executor") == " ".join(HOST_KEY.split()[:2])


async def test_g5_ratcheted_executor_omitting_quote_fails_closed(monkeypatch):
    # Arrange — executor previously attested, now no quote
    monkeypatch.setattr(settings, "TDX_VERIFIER_URL", "https://verifier.example/verify")
    service = AttestationService(redis_service=FakeRedis())
    await service._record_attested_executor(_make_executor())
    executor = _make_executor(tdx_quote=None)

    # Act / Assert
    with pytest.raises(AttestationError, match="omitted its TDX quote"):
        await service.prepare_host_policy(executor)


async def test_g5_ratcheted_executor_omitting_quote_can_be_torn_down_on_its_pinned_key(monkeypatch):
    # Arrange — stop/delete/key removal must still reach a CVM whose quote collection failed
    monkeypatch.setattr(settings, "TDX_VERIFIER_URL", "https://verifier.example/verify")
    import asyncssh

    pinned = object()
    monkeypatch.setattr(asyncssh, "import_known_hosts", lambda value: pinned)
    redis = FakeRedis()
    service = AttestationService(redis_service=redis)
    await service._record_attested_executor(_make_executor())
    executor = _make_executor(tdx_quote=None)

    # Act
    host_policy = await service.prepare_host_policy(executor, teardown=True)

    # Assert — the host key stays pinned and nothing is claimed as attested
    assert host_policy.known_hosts is pinned
    assert host_policy.attestation_digest is None


@pytest.mark.parametrize("address", ["203.0.113.7", "executor.example"], ids=["ip-addressed", "hostname"])
async def test_g5_quote_less_teardown_refuses_a_host_key_other_than_the_attested_one(monkeypatch, address):
    # Arrange — attested with one key, now no quote and another key (an IP node has no registered key to catch it)
    monkeypatch.setattr(settings, "TDX_VERIFIER_URL", "https://verifier.example/verify")
    import asyncssh

    monkeypatch.setattr(asyncssh, "import_known_hosts", lambda value: object())
    redis = FakeRedis()
    service = AttestationService(redis_service=redis)
    await service._record_attested_executor(_make_executor(address=address))
    replaced = _make_executor(
        address=address, tdx_quote=None, ssh_host_key="ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOtherKey other@host"
    )

    # Act / Assert — fail closed
    with pytest.raises(AttestationError, match="omitted its TDX quote"):
        await service.prepare_host_policy(replaced, teardown=True, check_registered_key=False)


async def test_g5_a_node_attested_before_host_keys_were_kept_is_refused_except_for_teardown(monkeypatch):
    # Arrange — only the old uuid-only record exists
    monkeypatch.setattr(settings, "TDX_VERIFIER_URL", "https://verifier.example/verify")
    import asyncssh

    monkeypatch.setattr(asyncssh, "import_known_hosts", lambda value: object())
    redis = FakeRedis()
    await redis.sadd(TDX_ATTESTED_EXECUTOR_SET, "test-executor")
    service = AttestationService(redis_service=redis)
    quote_less = _make_executor(tdx_quote=None)

    # Act / Assert — its pods can be stopped and deleted
    assert (await service.prepare_host_policy(quote_less, teardown=True)).known_hosts is not None

    # Act / Assert — nothing else goes ahead without a quote
    with pytest.raises(AttestationError, match="omitted its TDX quote"):
        await service.prepare_host_policy(quote_less)


async def test_g5_the_host_key_is_kept_from_a_full_verification_only(service, monkeypatch):
    # Arrange
    async def fake_tdx(executor_, nonce=None, enforce_tcb=True):
        return "digest", "dstack/tdx"

    monkeypatch.setattr(service, "_verify_tdx", fake_tdx)
    service.redis_service = FakeRedis()

    # Act / Assert — a teardown records the node, not its host key
    await service.prepare_host_policy(_make_executor(), teardown=True)
    assert await service.redis_service.is_elem_exists_in_set(TDX_ATTESTED_EXECUTOR_SET, "test-executor")
    assert await service.redis_service.hget(TDX_ATTESTED_HOST_KEYS, "test-executor") is None

    # Act / Assert
    await service.prepare_host_policy(_make_executor())
    kept = await service.redis_service.hget(TDX_ATTESTED_HOST_KEYS, "test-executor")
    assert kept == " ".join(HOST_KEY.split()[:2])

    # Act / Assert — another key needs the full verification also on a teardown: once passed, that key is kept, and a
    # later teardown without a quote goes ahead on it
    other = asyncssh.generate_private_key("ssh-ed25519").export_public_key().decode().strip()
    await service.prepare_host_policy(_make_executor(ssh_host_key=other), teardown=True, check_registered_key=False)
    assert await service.redis_service.hget(TDX_ATTESTED_HOST_KEYS, "test-executor") == " ".join(other.split()[:2])
    quote_less = _make_executor(ssh_host_key=other, tdx_quote=None)
    assert (await service.prepare_host_policy(quote_less, teardown=True, check_registered_key=False)).known_hosts


async def test_g5_a_teardown_skips_the_tcb_status_on_the_kept_host_key_or_when_none_is_kept(service, monkeypatch):
    # Arrange — a quote that verifies, with a TCB status that is not allowed
    async def fake_tdx(executor_, nonce=None, enforce_tcb=True):
        if enforce_tcb:
            raise AttestationError("TCB enforcement failed")
        return "digest", "dstack/tdx"

    monkeypatch.setattr(service, "_verify_tdx", fake_tdx)
    service.redis_service = FakeRedis()

    # Act / Assert — no key kept yet
    assert (await service.prepare_host_policy(_make_executor(), teardown=True)).known_hosts is not None

    # Act / Assert — the kept key
    await service._record_attested_executor(_make_executor())
    assert (await service.prepare_host_policy(_make_executor(), teardown=True)).known_hosts is not None

    # Act / Assert — another key
    other = asyncssh.generate_private_key("ssh-ed25519").export_public_key().decode().strip()
    with pytest.raises(AttestationError, match="TCB enforcement failed"):
        await service.prepare_host_policy(_make_executor(ssh_host_key=other), teardown=True, check_registered_key=False)

    # Act / Assert — the kept key cannot be read
    monkeypatch.setattr(service.redis_service, "hget", AsyncMock(side_effect=ConnectionError("redis down")))
    with pytest.raises(AttestationError, match="TCB enforcement failed"):
        await service.prepare_host_policy(_make_executor(), teardown=True)


async def test_g5_an_existing_pods_operation_goes_ahead_only_on_a_kept_host_key(service, monkeypatch):
    # Arrange — a quote that verifies, with a TCB status that is not allowed
    async def fake_tdx(executor_, nonce=None, enforce_tcb=True):
        if enforce_tcb:
            raise AttestationError("TCB enforcement failed")
        return "digest", "dstack/tdx"

    monkeypatch.setattr(service, "_verify_tdx", fake_tdx)
    redis = service.redis_service = FakeRedis()
    await redis.sadd(TDX_ATTESTED_EXECUTOR_SET, "test-executor")
    other = asyncssh.generate_private_key("ssh-ed25519").export_public_key().decode().strip()

    async def refused(match, **overrides):
        with pytest.raises(AttestationError, match=match):
            await service.prepare_host_policy(
                _make_executor(**overrides), existing_pod=True, check_registered_key=False
            )

    # Act / Assert — attested before, no key kept
    await refused("TCB enforcement failed")
    await refused("omitted its TDX quote", tdx_quote=None)

    # Act / Assert — the kept key, with a refused status and without a quote
    await service._record_attested_executor(_make_executor())
    for executor in (_make_executor(), _make_executor(tdx_quote=None)):
        assert (await service.prepare_host_policy(executor, existing_pod=True)).known_hosts is not None

    # Act / Assert — another key, or none
    await refused("TCB enforcement failed", ssh_host_key=other)
    await refused("omitted its TDX quote", tdx_quote=None, ssh_host_key=other)
    await refused("omitted its TDX quote", tdx_quote=None, ssh_host_key=None)

    # Act / Assert — the kept key cannot be read
    monkeypatch.setattr(redis, "hget", AsyncMock(side_effect=ConnectionError("redis down")))
    await refused("TCB enforcement failed")


async def test_g5_ratcheted_executor_without_a_host_key_fails_closed_even_on_teardown(monkeypatch):
    # Arrange
    monkeypatch.setattr(settings, "TDX_VERIFIER_URL", "https://verifier.example/verify")
    service = AttestationService(redis_service=FakeRedis())
    await service._record_attested_executor(_make_executor())
    executor = _make_executor(tdx_quote=None, ssh_host_key=None)

    # Act / Assert — no unpinned SSH
    with pytest.raises(AttestationError, match="omitted its TDX quote"):
        await service.prepare_host_policy(executor, teardown=True)


async def test_g5_unknown_executor_without_quote_unaffected(monkeypatch):
    # Arrange — bare-metal executor (never attested) stays on the legacy path
    monkeypatch.setattr(settings, "TDX_VERIFIER_URL", "https://verifier.example/verify")
    import asyncssh

    monkeypatch.setattr(asyncssh, "import_known_hosts", lambda value: object())
    service = AttestationService(redis_service=FakeRedis())
    executor = _make_executor(tdx_quote=None)

    # Act
    host_policy = await service.prepare_host_policy(executor)

    # Assert — no attestation claimed, no rejection
    assert host_policy.attestation_digest is None
    assert host_policy.gpu_attestation_passed is None


def _score_ctx(tdx_quote, attestation_passed, gpu_attestation_passed=None):
    executor = SimpleNamespace(price_per_gpu=None, tdx_quote=tdx_quote)
    state = SimpleNamespace(
        gpu_model="",
        specs={"network": {"ema_verifyx_download_speed": 500.0}},
    )
    return SimpleNamespace(
        state=state,
        executor=executor,
        tdx_attestation_passed=attestation_passed,
        gpu_attestation_passed=gpu_attestation_passed,
        cpu_truth_passed=True,
        spec_floor_passed=True,
        provider_side_load_passed=True,
        rented_pod_resources_passed=True,
        rented_throughput_passed=True,
        gpu_attestation_identity_passed=True,
        cc_vbios_passed=True,
        kernel_gpu_view_passed=True,
        gpu_kernel_count_passed=True,
        gpu_model_passed=True,
        hardware_identity_passed=True,
        node_account_passed=True,
    )


def test_g5_score_gate_zeroes_failed_cvm(monkeypatch):
    # Arrange
    monkeypatch.setattr(settings, "TDX_VERIFIER_URL", "https://verifier.example/verify")

    # Act
    actual, job, warning = calculate_scores(_score_ctx('{"quote":"00"}', False), rented=False)

    # Assert
    assert actual == 0.0
    assert job == 0.0
    assert "CVM attestation not passed" in warning


def test_g5_score_gate_needs_the_tdx_verifier(monkeypatch):
    # Arrange — plain compose: no verifier, so nothing is attested
    monkeypatch.setattr(settings, "TDX_VERIFIER_URL", None)

    # Act
    actual, _, warning = calculate_scores(_score_ctx('{"quote":"00"}', False), rented=False)

    # Assert
    assert actual == 1.0
    assert "CVM attestation not passed" not in warning


def test_g5_score_gate_ignores_a_failed_gpu_verdict_alone(monkeypatch):
    # Arrange — GPU-CC is observe-only: a bad GPU verdict alone never zeroes the score
    monkeypatch.setattr(settings, "TDX_VERIFIER_URL", "https://verifier.example/verify")

    # Act
    actual, _, warning = calculate_scores(
        _score_ctx('{"quote":"00"}', False, gpu_attestation_passed=False), rented=False
    )

    # Assert
    assert actual == 1.0
    assert "CVM attestation not passed" not in warning


def test_g5_score_gate_passes_attested_cvm_and_bare_metal():
    # Act / Assert — attested CVM keeps its score
    actual, _, _ = calculate_scores(_score_ctx('{"quote":"00"}', True), rented=False)
    assert actual == 1.0

    # Act / Assert — bare-metal node (no quote) is untouched by the gate
    actual, _, _ = calculate_scores(_score_ctx(None, False), rented=False)
    assert actual == 1.0


# ---------------------------------------------------------------------------
# G2 — monotonic compose version floor
# ---------------------------------------------------------------------------


async def test_g2_compose_version_floor(service, monkeypatch):
    # Arrange
    from services import const

    monkeypatch.setattr(settings, "DEPLOY_ENV", "LOCAL")
    monkeypatch.setitem(
        const.TDX_WHITELIST["COMPOSE_HASH"], "LOCAL", {"old-hash": 1, "new-hash": 2}
    )
    os_image = next(iter(const.TDX_WHITELIST["OS_IMAGE_HASH"]))
    executor = _make_executor()

    # Act / Assert — floor 0 (default): every whitelisted hash accepted
    monkeypatch.setattr(settings, "TDX_MINIMUM_COMPOSE_VERSION", 0)
    assert await service._check_whitelist("old-hash", os_image, executor) is True

    # Act / Assert — floor 2: version-1 release rejected, version-2 accepted
    monkeypatch.setattr(settings, "TDX_MINIMUM_COMPOSE_VERSION", 2)
    assert await service._check_whitelist("old-hash", os_image, executor) is False
    assert await service._check_whitelist("new-hash", os_image, executor) is True

    # Act / Assert — unknown hash always rejected
    assert await service._check_whitelist("unknown-hash", os_image, executor) is False

    # Act / Assert — unknown OS image always rejected
    assert await service._check_whitelist("new-hash", "bad-os-image", executor) is False


# ---------------------------------------------------------------------------
# DAH-2861 — the PROD compose whitelist itself
# ---------------------------------------------------------------------------

# executor-v1.123 runner sha256:8c07d3a9… (2026-08-19), the prod build.
LATEST_RUNNER_COMPOSE_HASH = "8224d58801af6333561f116e2d566b179b399f1d1d700f0e8a5ab9326ae901d9"
# executor-v1.108 runner sha256:f85b948b… (2026-07-07), which bakes the staging validator hotkey.
JULY_STAGING_RUNNER_COMPOSE_HASH = "ab4d14336f0762c0d8ec7631a69148246661de84ceead7a215f8a33b74fd43e6"


async def test_prod_whitelist_accepts_latest_runner_compose(service, monkeypatch):
    # Arrange
    from services import const

    monkeypatch.setattr(settings, "DEPLOY_ENV", "PROD")
    os_image = next(iter(const.TDX_WHITELIST["OS_IMAGE_HASH"]))
    executor = _make_executor()

    # Act / Assert — default floor
    monkeypatch.setattr(settings, "TDX_MINIMUM_COMPOSE_VERSION", 0)
    assert await service._check_whitelist(LATEST_RUNNER_COMPOSE_HASH, os_image, executor) is True

    # Act / Assert — floor raised to this release: still at/above it
    monkeypatch.setattr(settings, "TDX_MINIMUM_COMPOSE_VERSION", 4)
    assert await service._check_whitelist(LATEST_RUNNER_COMPOSE_HASH, os_image, executor) is True


async def test_prod_whitelist_rejects_july_staging_runner_compose(service, monkeypatch):
    # Arrange — the July runner is gone from the dict, so rejection cannot depend on the floor
    from services import const

    monkeypatch.setattr(settings, "DEPLOY_ENV", "PROD")
    monkeypatch.setattr(settings, "TDX_MINIMUM_COMPOSE_VERSION", 0)
    os_image = next(iter(const.TDX_WHITELIST["OS_IMAGE_HASH"]))
    executor = _make_executor()

    # Act / Assert
    assert JULY_STAGING_RUNNER_COMPOSE_HASH not in const.TDX_WHITELIST["COMPOSE_HASH"]["PROD"]
    assert (
        await service._check_whitelist(JULY_STAGING_RUNNER_COMPOSE_HASH, os_image, executor)
        is False
    )
