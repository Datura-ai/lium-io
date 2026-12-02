"""The shadow differential matmul: a second, smaller run is logged and never changes the check result."""

import logging

import pytest

from core.config import settings
from neurons.validators.src.services.matrix_validation_service import (
    ELAPSED_SOURCE_VALIDATOR,
    ValidationResult,
)
from neurons.validators.src.services.task.checks.capability import CapabilityCheck
from neurons.validators.src.services.task.checks.matmul_speed_log import (
    MATMUL_DIFFERENTIAL_SHADOW_EVENT,
    differential_matmul_tflops,
)
from neurons.validators.src.services.task.messages import CapabilityMessages as Msg

from tests.helpers import build_context_config, build_services, build_state

# No model name, so the GPU model judge has nothing to compare; only the capacity sizes the runs.
SPECS = {"gpu": {"count": 1, "details": [{"capacity": 24576}]}}


def _run(*, dim_k: int, elapsed: float, success: bool = True, source: str = ELAPSED_SOURCE_VALIDATOR):
    return ValidationResult(
        success=success,
        expected_uuid="u",
        returned_uuid="u",
        dim_n=2000,
        dim_k=dim_k,
        elapsed_seconds=elapsed,
        elapsed_source=source,
    )


def test_the_figure_is_the_extra_work_over_the_extra_time():
    # (2*2000^2*2e6 - 2*2000^2*5e5) / (30 - 12) s = 1.2e13 / 18 = 0.6667 TFLOPS
    assert differential_matmul_tflops(_run(dim_k=2_000_000, elapsed=30), _run(dim_k=500_000, elapsed=12)) == 0.6667


@pytest.mark.parametrize(
    "small",
    [
        _run(dim_k=500_000, elapsed=12, success=False),
        _run(dim_k=500_000, elapsed=12, source="node"),
        _run(dim_k=500_000, elapsed=31),  # the small run took longer: no figure
        _run(dim_k=2_000_000, elapsed=12),  # not smaller: no figure
    ],
)
def test_no_figure_without_two_right_answers_timed_on_our_clock(small):
    assert differential_matmul_tflops(_run(dim_k=2_000_000, elapsed=30), small) is None


class _Service:
    """Answers the scored run, then the small run (or raises / fails on it)."""

    def __init__(self, small):
        self.small = small
        self.calls: list[dict] = []

    def get_gpu_memory(self, machine_spec):
        return machine_spec["gpu"]["details"][0]["capacity"]

    async def validate_gpu_model_and_process_job(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            return _run(dim_k=2_000_000, elapsed=30)
        if isinstance(self.small, Exception):
            raise self.small
        return self.small


@pytest.mark.parametrize(
    "small,figure",
    [
        (_run(dim_k=500_000, elapsed=12), 0.6667),
        (_run(dim_k=500_000, elapsed=12, success=False), None),
        (RuntimeError("ssh dropped"), None),
    ],
)
@pytest.mark.asyncio
async def test_the_small_run_is_logged_and_the_check_passes_as_before(
    small, figure, context_factory, monkeypatch, caplog
):
    monkeypatch.setattr(settings, "MATMUL_DIFFERENTIAL_SHADOW_EVERY_N_CYCLES", 1)
    service = _Service(small)
    ctx = context_factory(
        services=build_services(validation=service), config=build_context_config(), state=build_state(specs=SPECS)
    )
    caplog.set_level(logging.INFO)

    result = await CapabilityCheck().run(ctx)

    assert result.passed is True
    assert result.event.reason_code == Msg.VERIFY_OK.reason
    assert len(service.calls) == 2
    assert service.calls[1]["probe_all_cards"] is False
    assert service.calls[1]["vram_budget_mb"] == 24576 // 4
    shadow = [r for r in caplog.records if MATMUL_DIFFERENTIAL_SHADOW_EVENT in r.getMessage()]
    if isinstance(small, Exception):
        assert shadow and all("not written" in r.getMessage() for r in shadow)
    else:
        (line,) = shadow
        assert line.msg.extra["differential_tflops"] == figure
        assert line.msg.extra["small_success"] is small.success


class _OneRun:
    def __init__(self, result):
        self.result = result

    async def validate_gpu_model_and_process_job(self, **kwargs):
        return self.result


@pytest.mark.asyncio
async def test_poc_a_correct_answer_with_a_claimed_cards_numbers_passes_at_cpu_speed(context_factory):
    """The gap this shadow line starts to measure: a correct answer carrying an RTX 3070's numbers
    passes even when the run took 81 s for a challenge a real 3070 answers in under 30 s. Timing does
    not gate today; enforcing it waits on the design ticket."""
    specs = {"gpu": {"count": 1, "details": [{"name": "NVIDIA GeForce RTX 3070", "capacity": 8192}]}}
    cpu_slow = ValidationResult(
        success=True,
        expected_uuid="u",
        returned_uuid="u",
        sealed=True,
        metrics={"fp32_tflops": 20.3, "cc": "8.6", "sm_count": 46, "device": "NVIDIA GeForce RTX 3070"},
        dim_n=2000,
        dim_k=1_000_000,
        elapsed_seconds=81.0,
        elapsed_source=ELAPSED_SOURCE_VALIDATOR,
    )
    ctx = context_factory(
        services=build_services(validation=_OneRun(cpu_slow)),
        config=build_context_config(),
        state=build_state(specs=specs),
    )

    result = await CapabilityCheck().run(ctx)

    assert result.passed is True


@pytest.mark.asyncio
async def test_no_small_run_when_off(context_factory):
    service = _Service(_run(dim_k=500_000, elapsed=12))  # conftest sets the cadence to 0
    ctx = context_factory(
        services=build_services(validation=service), config=build_context_config(), state=build_state(specs=SPECS)
    )

    result = await CapabilityCheck().run(ctx)

    assert result.passed is True
    assert len(service.calls) == 1
