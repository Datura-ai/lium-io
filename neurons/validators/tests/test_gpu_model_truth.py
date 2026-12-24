"""DAH-6241: a node whose card is not the model it reports earns nothing."""

import pytest
from neurons.validators.src.services.task.checks import capability
from neurons.validators.src.services.task.checks.capability import CapabilityCheck
from neurons.validators.src.services.task.messages import CapabilityMessages as Msg

from tests.helpers import FakeRedis, build_context_config, build_services, build_state
from tests.test_capability_check import DummyValidationService


def _specs(model: str) -> dict:
    return {"gpu": {"count": 1, "details": [{"name": model}]}}


async def _run(context_factory, model: str, cc: str, sm_count: int, redis=None):
    service = DummyValidationService(success=True, metrics={"cc": cc, "sm_count": sm_count})
    ctx = context_factory(
        services=build_services(validation=service, redis=redis or FakeRedis()),
        config=build_context_config(),
        state=build_state(specs=_specs(model)),
    )
    return await CapabilityCheck().run(ctx)


@pytest.mark.asyncio
async def test_the_capability_check_fails_a_faked_model_with_its_own_reason(context_factory):
    result = await _run(context_factory, "NVIDIA H100 80GB HBM3", "8.0", 108)

    assert result.passed is False
    assert result.event.reason_code == Msg.GPU_MODEL_MISMATCH.reason
    assert "gpu_metrics" not in str(result.updates)


@pytest.fixture(autouse=True)
def _no_card_wait(monkeypatch):
    monkeypatch.setattr(capability, "_CARDS_FREE_WAIT_SECONDS", 0)
    monkeypatch.setattr(capability, "_CARDS_FREE_POLL_SECONDS", 0)
