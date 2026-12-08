"""`LiumdCollectClient`: the `collect host` channel, answer validation and refusal mapping."""

from __future__ import annotations

import json

import bittensor
import pytest
from services.executor_api_client import COLLECT_SCHEMA, LiumdUnavailable, build_collect_intent
from services.liumd_exec_client import (
    LiumdCollectClient,
    LiumdCollectSnapshot,
    LiumdGpuHealthSnapshot,
    LiumdHostSnapshot,
    LiumdRefusal,
)
from test_liumd_exec_client import FakeConnection, FakeProcess


@pytest.fixture
def keypair():
    return bittensor.Keypair.create_from_uri("//LiumdClientTest")


@pytest.fixture
def collect_intent():
    return build_collect_intent(
        executor_uuid="exec-1", miner_hotkey="5Miner", domain="host", deadline_s=60
    )


def _snapshot(intent, *, nonce=None, domain=None) -> bytes:
    return json.dumps(
        {
            "schema": COLLECT_SCHEMA,
            "domain": domain or intent["domain"],
            "nonce": nonce or intent["nonce"],
            "executor_uuid": intent["executor_uuid"],
            "collected_at": 1_800_000_000,
            "elapsed_ms": 42,
            "executor_version": "liumd/0.1.0",
            "build_sha": "abc1234",
            "signer": "none",
            "signature": None,
            "snapshot": {
                "cpu": {"model": "Xeon", "threads": 16, "sockets": 1},
                "gpus": [{"index": 0, "uuid": "GPU-1"}],
                "raw": {"data_cpu": {"cpu_model": "Xeon"}},
            },
        }
    ).encode()


async def _collect(keypair, intent, conn, timeout_s=5):
    return await LiumdCollectClient(keypair, timeout_s=timeout_s).collect_host(conn, intent)


@pytest.mark.asyncio
async def test_exit_0_is_one_typed_snapshot_and_the_signed_intent_goes_on_stdin(
    keypair, collect_intent
):
    process = FakeProcess(_snapshot(collect_intent), 0)
    conn = FakeConnection(process)

    answer = await _collect(keypair, collect_intent, conn)

    assert isinstance(answer, LiumdHostSnapshot)
    assert answer.nonce == collect_intent["nonce"]
    assert answer.executor_uuid == "exec-1"
    assert answer.snapshot["gpus"][0]["uuid"] == "GPU-1"
    assert answer.build_sha == "abc1234"
    assert "collect host" in conn.calls[0][0]
    sent = json.loads(process.stdin.data)
    assert sent["schema"] == COLLECT_SCHEMA
    assert sent["domain"] == "host"
    assert sent["nonce"] == collect_intent["nonce"]
    assert sent["signature"].startswith("0x")


@pytest.mark.asyncio
async def test_an_answer_that_does_not_echo_the_intent_is_refused_as_malformed(
    keypair, collect_intent
):
    conn = FakeConnection(FakeProcess(_snapshot(collect_intent, nonce="other"), 0))
    with pytest.raises(LiumdUnavailable) as exc:
        await _collect(keypair, collect_intent, conn)
    assert exc.value.reason == "malformed"


@pytest.mark.asyncio
async def test_a_refusal_keeps_its_typed_code_and_exit_status(keypair, collect_intent):
    doc = {
        "schema": COLLECT_SCHEMA,
        "error": "busy",
        "detail": "another verify is running",
        "nonce": collect_intent["nonce"],
        "executor_uuid": collect_intent["executor_uuid"],
    }
    conn = FakeConnection(FakeProcess(json.dumps(doc).encode(), 5))
    answer = await _collect(keypair, collect_intent, conn)
    assert isinstance(answer, LiumdRefusal)
    assert answer.error == "busy"
    assert answer.echoed is True


@pytest.mark.asyncio
async def test_a_host_without_liumd_is_not_supported(keypair, collect_intent):
    conn = FakeConnection(FakeProcess(b"", 127))
    with pytest.raises(LiumdUnavailable) as exc:
        await _collect(keypair, collect_intent, conn)
    assert exc.value.reason == "not_supported"


@pytest.mark.asyncio
async def test_a_missing_or_non_object_snapshot_is_malformed(keypair, collect_intent):
    doc = {
        "schema": COLLECT_SCHEMA,
        "nonce": collect_intent["nonce"],
        "executor_uuid": collect_intent["executor_uuid"],
        "snapshot": [],
    }
    conn = FakeConnection(FakeProcess(json.dumps(doc).encode(), 0))
    with pytest.raises(LiumdUnavailable) as exc:
        await _collect(keypair, collect_intent, conn)
    assert exc.value.reason == "malformed"


@pytest.mark.asyncio
async def test_collect_docker_runs_the_docker_domain_on_the_same_channel(keypair):
    intent = build_collect_intent(
        executor_uuid="exec-1", miner_hotkey="5Miner", domain="docker", deadline_s=60
    )
    process = FakeProcess(_snapshot(intent, domain="docker"), 0)
    conn = FakeConnection(process)
    answer = await LiumdCollectClient(keypair, timeout_s=5).collect_docker(conn, intent)
    assert isinstance(answer, LiumdCollectSnapshot)
    assert "collect docker" in conn.calls[0][0]
    sent = json.loads(process.stdin.data)
    assert sent["domain"] == "docker"


@pytest.mark.asyncio
async def test_an_answer_for_another_domain_is_refused_as_malformed(keypair):
    intent = build_collect_intent(
        executor_uuid="exec-1", miner_hotkey="5Miner", domain="docker", deadline_s=60
    )
    conn = FakeConnection(FakeProcess(_snapshot(intent, domain="host"), 0))
    with pytest.raises(LiumdUnavailable) as exc:
        await LiumdCollectClient(keypair, timeout_s=5).collect_docker(conn, intent)
    assert exc.value.reason == "malformed"


@pytest.mark.asyncio
async def test_gpu_health_uses_its_own_command_and_domain(keypair):
    intent = build_collect_intent(
        executor_uuid="exec-1", miner_hotkey="5Miner", domain="gpu_health", deadline_s=60
    )
    process = FakeProcess(_snapshot(intent), 0)
    conn = FakeConnection(process)

    answer = await LiumdCollectClient(keypair, timeout_s=5).collect_gpu_health(conn, intent)

    assert isinstance(answer, LiumdGpuHealthSnapshot)
    assert answer.nonce == intent["nonce"]
    assert answer.snapshot["gpus"][0]["uuid"] == "GPU-1"
    command = conn.calls[0][0]
    assert "collect gpu-health" in command
    assert json.loads(process.stdin.data)["domain"] == "gpu_health"


@pytest.mark.asyncio
async def test_an_answer_for_another_domain_is_refused_for_gpu_health(keypair):
    intent = build_collect_intent(
        executor_uuid="exec-1", miner_hotkey="5Miner", domain="gpu_health", deadline_s=60
    )
    conn = FakeConnection(FakeProcess(_snapshot(intent, domain="host"), 0))
    with pytest.raises(LiumdUnavailable) as exc:
        await LiumdCollectClient(keypair, timeout_s=5).collect_gpu_health(conn, intent)
    assert exc.value.reason == "malformed"
