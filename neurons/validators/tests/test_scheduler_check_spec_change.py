from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from scheduler.checks.base import CheckInput, Verdict
from scheduler.checks.gpu_fingerprint import GpuFingerprintCheck
from scheduler.checks.spec_change import SpecChangeCheck
from scheduler.commands.verified_gpu_inventory import ReadVerifiedGpuInventory, VerifiedGpuInventory
from scheduler.commands.machine_specs import ReadMachineSpecs
from services.redis_service import RedisService


@pytest.mark.parametrize(
    "previous,current,expected",
    [
        (None, "model:2", Verdict.OK),
        ("model:2", "model:2", Verdict.OK),
        ("model:2", "model:4", Verdict.FAILED),
        ("model:2", None, Verdict.UNKNOWN),
    ],
)
def test_shadow_spec_change_uses_verified_history_and_current_reading(previous, current, expected):
    readings = {ReadVerifiedGpuInventory: VerifiedGpuInventory(previous, None), ReadMachineSpecs: SimpleNamespace(gpu_model_count=current)}
    check_input = CheckInput(target=None, readings=readings, backend_data=None, memory=None, checked_at=0)

    decision = SpecChangeCheck(AsyncMock()).decide_verdict(check_input)

    assert decision.verdict == expected
    assert decision.evidence == {"previous": previous, "current": current}


@pytest.mark.asyncio
@pytest.mark.parametrize("owner,expected,reads", [("miner", "model:2", 2), ("other", None, 1)])
async def test_shadow_history_reads_only_the_listed_owners_legacy_spec(owner, expected, reads):
    redis = AsyncMock(spec=RedisService)
    redis.hget.side_effect = [None, '{"spec":"model:2"}']
    redis.get_verified_job_info = RedisService.get_verified_job_info.__get__(redis)
    command = ReadVerifiedGpuInventory("miner", "executor", owner, redis)

    previous = await command.run_on_validator()

    assert previous == VerifiedGpuInventory(expected, None)
    assert redis.hget.await_count == reads
    redis.hset.assert_not_awaited()
    redis.hdel.assert_not_awaited()


@pytest.mark.parametrize("previous,current,expected", [
    (None, "card-a", Verdict.OK),
    ("card-a,card-b", "card-b,card-a", Verdict.OK),
    ("card-a,card-b", "card-a", Verdict.FAILED),
    ("card-a", "", Verdict.UNKNOWN),
    ("card-a", "card-c", Verdict.OK),
])
def test_shadow_card_identity_uses_the_registered_baseline(previous, current, expected):
    readings = {ReadVerifiedGpuInventory: VerifiedGpuInventory(None, previous),
                ReadMachineSpecs: SimpleNamespace(gpu_uuids=current)}

    decision = GpuFingerprintCheck(AsyncMock()).decide_verdict(CheckInput(None, readings, None, None, 0))

    assert decision.verdict == expected
