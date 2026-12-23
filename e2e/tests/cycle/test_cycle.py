"""One validation cycle, run by the validator's own services against the stack's miner and executor.

`MinerService.request_job_to_miner` is what `Validator.sync` calls for every miner: sign in over REST, have the miner
install the validator's key on each executor, SSH in, upload and run the obfuscated scrape, walk the check pipeline,
build a JobResult. Nothing is mocked below the chain: the same pyarmor/PyInstaller scrape build, the same asyncssh
hop, the same checks. `publish_machine_specs` then puts the verdict on the redis channel the connector forwards to
the platform — the message a node's "verification" state on lium.io is made from.

Without a GPU (CI) the executor has no libnvidia-ml, so liumd's machine scrape returns no GPUs and the
pipeline halts with a scrape failure, score 0 — the verdict a provider whose GPU read fails gets today. With
E2E_GPU=1 the executor sees the host's GPUs and the cycle must report them.
"""

import json
import time
import uuid

import pytest
import redis
from payload_models.payloads import MinerJobRequestPayload
from protocol.vc_protocol.compute_requests import RentedExecutorsResponse
from services.ioc import (
    ioc,  # constructs the validator's services from the tester's env (tests/conftest.py stubs the chain first)
)
from services.redis_service import MACHINE_SPEC_CHANNEL

from tests import lib

pytestmark = pytest.mark.timeout(900)


@pytest.fixture(scope="module")
def services():
    return ioc


async def _one_cycle(svc, miner_address=lib.MINER_IP, miner_port=lib.MINER_PORT, *, rented_data=None):
    payload = MinerJobRequestPayload(
        job_batch_id=f"e2e-{uuid.uuid4()}",
        miner_hotkey=lib.MINER_HOTKEY,
        miner_coldkey=lib.MINER_HOTKEY,
        miner_address=miner_address,
        miner_port=miner_port,
    )
    t0 = time.monotonic()
    encrypted_files = svc["FileEncryptService"].ecrypt_miner_job_files()
    t_build = time.monotonic() - t0
    result = await svc["MinerService"].request_job_to_miner(
        payload=payload,
        encrypted_files=encrypted_files,
        rented_data=rented_data or RentedExecutorsResponse(executors={}),
        default_docker_image_digests={},
        executor_image_snapshot=None,
    )
    return payload, result, {"scrape_build_s": round(t_build, 1), "cycle_s": round(time.monotonic() - t0, 1)}


def test_cycle_reaches_the_executor_and_returns_a_verdict(services):
    payload, result, timing = lib.run(_one_cycle(services))
    lib.write_artifact("cycle-result.json", {"timing": timing, "result": {k: (v if k != "results" else [r.model_dump(mode="json") for r in v]) for k, v in result.items()}})
    assert result["miner_hotkey"] == lib.MINER_HOTKEY
    results = result["results"]
    assert len(results) == 1, [r.log_text for r in results]
    job = results[0]
    # the job ran on OUR executor (not the synthetic 1111… failure result the validator builds when the miner is unreachable)
    assert job.executor_info.uuid == lib.EXECUTOR_UUID, job.log_text
    assert job.executor_info.address == lib.EXECUTOR_IP and job.executor_info.ssh_port == lib.EXECUTOR_SSH_PORT
    assert job.job_batch_id == payload.job_batch_id
    if lib.GPU:
        assert job.gpu_count >= 1, job.log_text
        assert job.spec and job.spec.get("gpu", {}).get("count", 0) >= 1, job.log_text
        assert job.gpu_model, job.log_text
    else:
        # no GPU on this host: the key was installed, liumd ran the machine scrape on the executor, and the
        # pipeline halted with a scrape verdict and score 0.
        assert job.score == 0 and job.gpu_count == 0
        assert '"delivery": "liumd"' in job.log_text, job.log_text
        assert "SCRAPE_FAILED_" in job.log_text, job.log_text
        assert "GPU unverified" in job.log_text, job.log_text


def test_cycle_verdict_is_published_for_the_platform(services):
    """publish_machine_specs → MACHINE_SPEC_CHANNEL: the connector relays exactly this to the compute app."""
    r = redis.Redis(host=lib.ENV["REDIS_HOST"], port=int(lib.ENV.get("REDIS_PORT", "6379")))
    sub = r.pubsub(ignore_subscribe_messages=True)
    sub.subscribe(MACHINE_SPEC_CHANNEL)
    time.sleep(0.5)

    # Reuse this cycle to carry a provider's Spot listing from the platform feed
    # through the real validator. No filler runs on this stack.
    listing = RentedExecutorsResponse(
        executors={}, spot_executor_ids=[lib.EXECUTOR_UUID], provider_spot_executor_ids=[lib.EXECUTOR_UUID]
    )
    payload, result, _ = lib.run(_one_cycle(services, rented_data=listing))
    job, = result["results"]
    assert job.is_spot and job.is_on_spot_pay_list
    assert not job.has_lium_filler
    lib.run(
        services["MinerService"].spec_publisher.publish_machine_specs(
            result["results"], payload.miner_hotkey, payload.miner_coldkey
        )
    )

    msg = lib.wait_for(lambda: sub.get_message(timeout=1.0), timeout=30, interval=0.2, what="MACHINE_SPEC_CHANNEL message")
    body = json.loads(msg["data"])
    lib.write_artifact("machine-spec-message.json", body)
    assert body["specs"]["is_spot"] is True
    assert body["executor_uuid"] == lib.EXECUTOR_UUID
    assert body["miner_hotkey"] == lib.MINER_HOTKEY and body["job_batch_id"] == payload.job_batch_id
    assert body["executor_ip"] == lib.EXECUTOR_IP and body["executor_ssh_port"] == lib.EXECUTOR_SSH_PORT
    for key in ("specs", "score", "log_status", "log_text", "incentive_reasons", "netuid", "batch_total"):
        assert key in body, f"{key} missing from the published verdict"
    assert body["batch_total"] == 1
    if not lib.GPU:
        from tests.cycle.listing_checks import check_failed_validation_reason

        check_failed_validation_reason(job)
        assert body["score"] == 0 and "SCRAPE_FAILED_" in body["log_text"]
