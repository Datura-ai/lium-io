"""DAH-8353. CPU preflight and rental-tier accounting in the validator tester."""

import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from preflight.base import CheckStatus
from preflight.checks import GPUCheck
from preflight.main import create_default_context
from protocol.vc_protocol.compute_requests import RentedExecutor, RentedExecutorsResponse, RentedPod
from services.gpu_power_limit import rental_start_ratio_key
from services.redis_service import RedisService
from services.task.checks.gpu_power_limit import GpuPowerLimitCheck

from tests import lib


@pytest.mark.skipif(lib.GPU, reason="The CPU-only tester has no NVIDIA devices")
def test_preflight_stops_at_the_missing_gpu():
    result = lib.run(GPUCheck().run(create_default_context()))
    assert result.status == CheckStatus.FAILED
    assert result.message.startswith(("No GPUs detected", "NVIDIA driver query (NVML) failed:"))


def test_the_lower_power_floor_follows_the_rental_and_cannot_leak_to_its_successor():
    # Replay only the rental metadata on the stack's Redis. There is no
    # measurement, device, NVML write or claim that a cap was applied.
    redis = RedisService()
    slot = str(uuid4())
    key = rental_start_ratio_key(lib.EXECUTOR_UUID, slot)
    pod_id = str(uuid4())
    rented = RentedExecutor(
        miner_hotkey=lib.MINER_HOTKEY,
        executor_ip_address=lib.EXECUTOR_IP,
        executor_ip_port=str(lib.EXECUTOR_PORT),
        pods=[RentedPod(pod_id=pod_id, container_name=f"pod_{pod_id}", gpu_count=1)],
    )
    feed = RentedExecutorsResponse(executors={lib.EXECUTOR_UUID: rented})
    ctx = SimpleNamespace(
        state=SimpleNamespace(rented_data=feed, gpu_details=[{"uuid": slot}]),
        executor=SimpleNamespace(uuid=lib.EXECUTOR_UUID),
        services=SimpleNamespace(redis=redis),
    )
    check = GpuPowerLimitCheck(restore_stale_caps=False)

    async def verify():
        try:
            assert await check._rented_floors(ctx) == {"": 0.9}
            await redis.set(key, json.dumps({"pod_id": pod_id, "ratio": 0.8}), ex=60)
            assert await check._rented_floors(ctx) == {slot: 0.8, "": 0.8}
            await redis.set(key, json.dumps({"pod_id": str(uuid4()), "ratio": 0.8}), ex=60)
            assert await check._rented_floors(ctx) == {"": 0.9}
        finally:
            await redis.delete(key)

    lib.run(verify())
