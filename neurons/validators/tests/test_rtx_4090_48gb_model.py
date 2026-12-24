"""DAH-5508/DAH-6595: memory-modded cards (RTX 4090 48GB, RTX 4080 / 4080 SUPER 32GB, RTX 4090 D 48GB, RTX 3080 20GB,
RTX 2080 Ti 22GB) are their own models, named from VRAM."""
from services.gpu_spec_table import (
    RTX_4090,
    RTX_4090_48GB,
    classify_gpu_model,
)
from services.task.checks.gpu_model_truth import gpu_model_mismatch

RTX_4080 = "NVIDIA GeForce RTX 4080"
RTX_4080_32GB = "NVIDIA GeForce RTX 4080 32GB"


def test_a_card_reporting_a_modded_name_is_judged_by_its_vram():
    assert classify_gpu_model(RTX_4090_48GB, 24564) == RTX_4090
    assert classify_gpu_model(RTX_4090_48GB, 49140) == RTX_4090_48GB
    assert classify_gpu_model(RTX_4080_32GB, 16376) == RTX_4080


def test_a_4090_d_chip_cannot_pass_as_the_4090_48gb():
    # lio#2234 review: 114 SMs under the 48GB name would be paid at the 48GB anchor
    specs = {"gpu": {"count": 1, "details": [{"name": "NVIDIA GeForce RTX 4090 48GB"}]}}

    mismatch = gpu_model_mismatch(specs, {"cc": "8.9", "sm_count": 114})

    assert mismatch is not None
    assert mismatch.expected_sm_count == 128
