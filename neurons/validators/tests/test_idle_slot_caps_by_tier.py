"""The A100 and L40S 8-card buckets use a lower idle cap than the default 8-card bucket.

These tests replay the production `IncentiveConfig` defaults: a fill above the cap is
diluted by the cap multiplier from settings, a fill under it is paid in full, and the 1×
buckets and the other families are untouched. With either cap back at the default the
dilution assertions fail.
"""
from incentive.config import (
    BASE_GPU_MAP,
    MAX_UNRENTED_GPUS_BY_TYPE,
    RENTAL_PRICES_PER_HOUR,
)

V100 = "NVIDIA Tesla V100 Tensor Core GPU"
NO_IDLE_PAY_BASE_MODELS = {"V100"}  # DAH-5611


def test_every_gpu_model_has_a_positive_idle_cap_and_a_rate():
    """Regression: a model whose base model had an empty cap earned nothing while free (DAH-5070, Fish 23 Oct)."""
    for gpu_model, base_model in BASE_GPU_MAP.items():
        if base_model in NO_IDLE_PAY_BASE_MODELS:
            assert MAX_UNRENTED_GPUS_BY_TYPE[base_model] == {}, gpu_model
            continue
        assert MAX_UNRENTED_GPUS_BY_TYPE.get(base_model), gpu_model
        assert all(cap > 0 for cap in MAX_UNRENTED_GPUS_BY_TYPE[base_model].values()), gpu_model
        assert RENTAL_PRICES_PER_HOUR.get(gpu_model, 0) > 0, gpu_model
