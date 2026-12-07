"""The wire shared with liumd run, and the executor `/version` + rental-egress client."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import bittensor
import pytest
import services.matrix_validation_service as mvs
import services.verifyx_validation_service as vvs
from aiohttp import web
from aiohttp.test_utils import TestServer
from datura.requests.miner_requests import ExecutorSSHInfo
from datura.requests.validator_requests import MatmulStep
from neurons.validators.src.services.task.pipeline_factory import PipelineFactory
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.local_verify_client import (
    CAPABILITY,
    EXECUTOR_DEADLINE_MARGIN_SECONDS,
    EXECUTOR_DEADLINE_MAX_SECONDS,
    EXECUTOR_VERSION_MAX_CHARS,
    SCHEMA,
    Advertised,
    LocalVerifyClient,
    LocalVerifyOutcome,
    LocalVerifyUnavailable,
    build_intent,
    canonical_intent_message,
    executor_deadline_s,
    parse_answer,
    sign_intent,
)

from core.config import settings
from tests.helpers import build_context_config, build_services, build_state, make_context
from tests.test_verifyx_cold_sample_retry import _run as _verifyx_then_cold_retry

SPECS = {"gpu": {"count": 1, "details": [{"uuid": "GPU-1", "name": "H100", "capacity": 81559}]}}
EXECUTOR_UUID = "executor-123"
MINER_HOTKEY = "5MinerHotkeyOfTheExecutorUnderTest"


# --- fakes -------------------------------------------------------------------------------------


@pytest.fixture
def keypair():
    return bittensor.Keypair.create_from_uri("//LiumTestValidator")


@pytest.fixture
def short_local_verify_timeouts(monkeypatch):
    monkeypatch.setattr(settings, "LOCAL_VERIFY_TIMEOUT_SECONDS", 5)
    monkeypatch.setattr(settings, "LOCAL_VERIFY_CONNECT_TIMEOUT_SECONDS", 2)


def matmul_service(monkeypatch, *, sealed: str | None = "challenge") -> mvs.ValidationService:
    """A ValidationService over a fake libdmcompverify: the challenge cipher is `deadbeef`."""
    wrapper = MagicMock(name="DMCompVerifyWrapper")
    wrapper.DMCompVerify_new.return_value = "ptr"
    wrapper.getCipherText.return_value = "deadbeef"
    wrapper._has_sealed = True
    last_uuid: list[str] = []
    wrapper.generateChallenge.side_effect = lambda ptr, seed, info, uuid: last_uuid.append(uuid)

    def unseal(ptr, blob):
        if sealed is None:
            return ""
        proven = last_uuid[-1] if sealed == "challenge" else sealed
        return json.dumps({"uuid": proven, "metrics": {"tflops": 42.0}})

    wrapper.unsealResult.side_effect = unseal
    monkeypatch.setattr(mvs, "DMCompVerifyWrapper", lambda *_a, **_kw: wrapper)
    return mvs.ValidationService()


def client_factory(keypair):
    return lambda ctx: LocalVerifyClient(
        keypair,
        timeout_s=settings.LOCAL_VERIFY_TIMEOUT_SECONDS,
        connect_timeout_s=settings.LOCAL_VERIFY_CONNECT_TIMEOUT_SECONDS,
    )


# --- the client and the wire ---------------------------------------------------------------------


def test_intent_is_signed_over_the_canonical_document(keypair):
    intent = build_intent(
        executor_uuid="e",
        miner_hotkey=MINER_HOTKEY,
        matmul=MatmulStep(dim_n=1, dim_k=2, seed=3, cipher_text="c"),
        verifyx=None,
        parallel_gpu=True,
        deadline_s=60,
        now=1_000_000,
    )
    signed = sign_intent(intent, keypair)
    assert (
        signed["schema"] == SCHEMA
        and signed["issued_at"] == 1_000_000
        and signed["expires_at"] == 1_000_120
    )
    assert keypair.verify(canonical_intent_message(signed), signed["signature"])
    tampered = {**signed, "executor_uuid": "other"}
    assert not keypair.verify(canonical_intent_message(tampered), tampered["signature"])
    # the miner the intent is for is under the signature too: the executor refuses an intent
    # naming another miner (401), and a relay cannot re-address one it captured
    assert signed["miner_hotkey"] == MINER_HOTKEY
    readdressed = {**signed, "miner_hotkey": "5AnotherMiner"}
    assert not keypair.verify(canonical_intent_message(readdressed), readdressed["signature"])
    assert canonical_intent_message(signed) == canonical_intent_message(
        dict(reversed(list(signed.items())))
    )


def test_answer_must_echo_the_intent():
    intent = {"nonce": "n1", "executor_uuid": "e"}
    good = {
        "schema": SCHEMA,
        "nonce": "n1",
        "executor_uuid": "e",
        "steps": {"matmul": {"status": "ok", "stdout": "x"}},
    }
    answer = parse_answer(good, intent=intent, round_trip_ms=5)
    assert answer.step("matmul").stdout == "x" and answer.step("verifyx").status == "skipped"
    for bad, reason in (
        ({**good, "nonce": "n2"}, "nonce_mismatch"),
        ({**good, "executor_uuid": "z"}, "executor_mismatch"),
        ({**good, "schema": "lium.local_verify/0"}, "schema_mismatch"),
        ({**good, "steps": []}, "malformed"),
        ([], "malformed"),
    ):
        with pytest.raises(LocalVerifyUnavailable) as exc:
            parse_answer(bad, intent=intent, round_trip_ms=5)
        assert exc.value.reason == reason


def test_wire_contract_with_the_executor_side(keypair):
    """The intent this client builds is what the executor's own wire types accept, the signed bytes
    are the same function on both ends (datura), and the executor's result document parses here.
    The executor module (#1339, same repo) is loaded from its file: it needs only pydantic + datura."""
    import importlib.util
    import pathlib

    path = (
        pathlib.Path(__file__).resolve().parents[2] / "executor" / "src" / "payloads" / "verify.py"
    )
    spec = importlib.util.spec_from_file_location("executor_payloads_verify", path)
    exe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exe)
    from datura.requests.validator_requests import local_verify_signing_blob

    assert exe.SCHEMA == SCHEMA and exe.CAPABILITY == CAPABILITY
    assert canonical_intent_message is local_verify_signing_blob

    intent = build_intent(
        executor_uuid="e",
        miner_hotkey=MINER_HOTKEY,
        matmul=MatmulStep(dim_n=1900, dim_k=2_000_000, seed=3, cipher_text="c0ffee"),
        verifyx=None,
        parallel_gpu=True,
        deadline_s=executor_deadline_s(240),
    )
    signed = sign_intent(intent, keypair)
    # The executor validates the whole document, then rebuilds the message from the raw body.
    parsed = exe.VerifyIntent.model_validate(signed)
    assert parsed.steps.matmul.cipher_text == "c0ffee" and parsed.steps.verifyx is None
    assert parsed.deadline_s == 210 and parsed.schema_id == SCHEMA
    body = exe.VerifyIntentBody.model_validate(
        {k: v for k, v in signed.items() if k != "signature"}
    )
    assert keypair.verify(canonical_intent_message(signed), signed["signature"])
    assert body.nonce == intent["nonce"]

    result = exe.VerifyResult(
        nonce=intent["nonce"],
        executor_uuid="e",
        executor_version="4.1.0",
        started_at=1,
        elapsed_ms=2,
        steps={
            "matmul": exe.StepResult(status="ok", stdout="RESULT_JSON: {}", exit_status=0),
            "verifyx": exe.StepResult(status="timeout", error="timed out after 600s"),
            "docker": exe.StepResult(status="skipped"),
        },
    )
    answer = parse_answer(result.model_dump(by_alias=True), intent=intent, round_trip_ms=7)
    assert answer.step("matmul").stdout == "RESULT_JSON: {}"
    assert answer.step("verifyx").status == "timeout" and answer.step("ports").status == "skipped"

    # A number the executor got wrong reads as 0 and labels nothing else: the other steps' evidence
    # stays parseable instead of the whole answer becoming an internal error.
    doc = result.model_dump(by_alias=True)
    doc["elapsed_ms"] = "fast"
    doc["steps"]["matmul"]["ms"] = None
    answer = parse_answer(doc, intent=intent, round_trip_ms=7)
    assert answer.elapsed_ms == 0 and answer.step("matmul").ms == 0
    assert answer.step("matmul").stdout == "RESULT_JSON: {}"


@pytest.mark.parametrize("body", [b'{"version": "1.2.3"}', b"[]", b'"ok"', b'{"capabilities": "x"}'])
@pytest.mark.asyncio
async def test_a_version_answered_without_a_capability_list_is_an_answer_without_any(keypair, body):
    # stand checks 2544-03/04: an older image's 200 is a downgrade answer, so a remembered capability is dropped
    from types import SimpleNamespace

    from services import local_verify_client
    from services.local_verify_client import applies_rental_egress

    class _Content:
        async def iter_chunked(self, _n):
            yield body

    class _Get:
        async def __aenter__(self):
            return SimpleNamespace(status=200, content=_Content())

        async def __aexit__(self, *exc):
            return False

    class _Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def get(self, *_a, **_k):
            return _Get()

    client = LocalVerifyClient(keypair, timeout_s=5, connect_timeout_s=2, session_factory=lambda **_k: _Session())
    executor = SimpleNamespace(uuid="e1", address="203.0.113.7", port=8080)
    key = ("e1", "203.0.113.7", 8080)
    local_verify_client._APPLIES_RENTAL_EGRESS.add(key)
    try:
        assert await client.advertised(executor) == Advertised(set(), answered=True)
        assert await applies_rental_egress(client, executor) is False
        assert key not in local_verify_client._APPLIES_RENTAL_EGRESS
    finally:
        local_verify_client._APPLIES_RENTAL_EGRESS.discard(key)


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "answer", "applied"), [(200, True, True), (200, False, False), (401, True, False)])
async def test_the_rental_egress_apply_is_signed_for_this_miners_nodes_and_now(
    keypair, short_local_verify_timeouts, status, answer, applied
):
    # DAH-6855: the create's synchronous write on the executor, signed "<purpose>:<miner hotkey>:<timestamp>"
    from datura.rental_egress import RENTAL_EGRESS_APPLY_PATH, RENTAL_EGRESS_APPLY_PURPOSE

    seen = []

    async def apply(request):
        seen.append(await request.json())
        return web.json_response({"applied": answer}, status=status)

    app = web.Application()
    app.router.add_post(RENTAL_EGRESS_APPLY_PATH, apply)
    async with TestServer(app, host="127.0.0.1") as server:
        info = ExecutorSSHInfo(
            uuid=EXECUTOR_UUID, address="127.0.0.1", port=server.port, ssh_username="r", ssh_port=22,
            python_path="/p", root_dir="/r",
        )
        assert await client_factory(keypair)(None).apply_rental_egress(info, MINER_HOTKEY) is applied

    [body] = seen
    assert body["miner_hotkey"] == MINER_HOTKEY and abs(body["timestamp"] - time.time()) < 5
    message = f"{RENTAL_EGRESS_APPLY_PURPOSE}:{MINER_HOTKEY}:{body['timestamp']}"
    assert keypair.verify(message, body["bound_signature"])


# --- the check and its consumers ------------------------------------------------------------------


def test_executor_deadline_leaves_the_answer_room_inside_the_client_timeout():
    """The intent's `deadline_s` is the client's whole-call timeout minus a margin, never below the
    executor's minimum, so a cut answer can be consumed instead of timing out on the wire."""
    assert executor_deadline_s(240) == 240 - EXECUTOR_DEADLINE_MARGIN_SECONDS == 210
    assert executor_deadline_s(31) == 5 and executor_deadline_s(5) == 5
    # …and never above what the executor's `deadline_s` field accepts (le=3600 → a 422 otherwise).
    assert executor_deadline_s(10_000) == EXECUTOR_DEADLINE_MAX_SECONDS == 3600
    assert EXECUTOR_DEADLINE_MARGIN_SECONDS >= 10


def test_executor_controlled_strings_never_reach_a_label_uncapped():
    """PR_PROCESS §5: a status outside the executor's closed set is `malformed` (so every
    `step_<status>` label is from a closed set), unknown step keys are dropped, `executor_version`
    is capped, `exit_status` must be an int."""
    intent = build_intent(
        executor_uuid="e",
        miner_hotkey=MINER_HOTKEY,
        matmul=None,
        verifyx=None,
        parallel_gpu=False,
        deadline_s=5,
    )
    junk = "x" * 5000 + "\n"
    answer = parse_answer(
        {
            "schema": SCHEMA,
            "nonce": intent["nonce"],
            "executor_uuid": "e",
            "executor_version": "v" * 10_000,
            "elapsed_ms": 1,
            "steps": {
                "matmul": {"status": junk, "stdout": "RESULT_JSON: {}"},
                "verifyx": {"status": "ok", "exit_status": "0", "stdout": "x"},
                **{f"junk{i}": {"status": "ok"} for i in range(2000)},
            },
        },
        intent=intent,
        round_trip_ms=3,
    )
    assert set(answer.steps) == {"matmul", "verifyx"}
    assert answer.step("matmul").status == "malformed" and answer.step("matmul").stdout is None
    assert answer.step("verifyx").exit_status is None
    assert len(answer.executor_version) == EXECUTOR_VERSION_MAX_CHARS


def test_pipeline_runs_local_verify_after_tenant_enforcement_and_before_both_consumers(monkeypatch):
    monkeypatch.setattr("core.config.settings.VALIDATOR_LIUMD_MATMUL", "enforce")
    names = [type(c).__name__ for c in PipelineFactory.build_checks()]
    assert names.index("TenantEnforcementCheck") < names.index("LiumdVerifyCheck")
    assert (
        names.index("LiumdVerifyCheck")
        < names.index("VerifyXCheck")
        < names.index("CapabilityCheck")
    )
    assert "LiumdVerifyCheck" not in [
        type(c).__name__ for c in PipelineFactory.build_dry_run_checks()
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("retry_download", "used", "transport"),
    [(760.0, "retry", "ssh"), (30.0, "first", "local_verify")],
)
async def test_transport_names_the_sample_the_cold_retry_kept(
    monkeypatch, retry_download, used, transport
):
    """DAH-2959's cold-sample retry always runs over SSH. When it wins, the event's `transport`
    must say so; a consumed local answer that lost to it is not what the event describes.
    First pass, so the kept-first case ends in the DAH-3011 deferred-gate success event too."""
    local_answer = vvs.VerifyXResponse(
        data={
            "success": True,
            # clears the disk floor: the retry check judges the disk of the sample it keeps (DiskSpaceCheck)
            "hard_disk": {"total": 1000, "utilization": 50.0, "free": 500 * 1024 * 1024},
            "network": {"download_speed": 59.9, "upload_speed": 20.0},
        }
    )
    ssh_answer = vvs.VerifyXResponse(
        data={
            "success": True,
            # clears the disk floor: an adopted retry's disk is judged again (DiskSpaceCheck)
            "hard_disk": {"total": 1000, "utilization": 50.0, "free": 500 * 1024 * 1024},
            "network": {"download_speed": retry_download, "upload_speed": 1.0},
        }
    )
    ssh = SimpleNamespace(validate_verifyx_and_process_job=AsyncMock(return_value=ssh_answer))
    ctx = make_context(
        services=build_services(verifyx=ssh),
        config=build_context_config(first_pass=True),
        state=build_state(
            specs=SPECS,
            rented_data=RentedExecutorsResponse(executors={}, banned_guids=[], network_ema={}),
            local_verify=LocalVerifyOutcome(verifyx=local_answer),
        ),
    )

    result = await _verifyx_then_cold_retry(ctx)

    ssh.validate_verifyx_and_process_job.assert_awaited_once()
    assert result.event.what_we_saw["cold_sample_retry"]["used"] == used
    assert result.event.what_we_saw["transport"] == transport


# --- equivalence: one judge for both transports ------------------------------------------------
