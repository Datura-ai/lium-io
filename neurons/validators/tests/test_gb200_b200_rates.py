"""DAH-6008: GB200 is its own base model, with its own idle tier, rate and caps.

An idle GB200 never fills the B200 tier. Its single-card tier pays one card at $1.50 (test_idle_slot_caps_by_tier.py).
A GB200 NVL72 compute tray is a 4-GPU host: no idle tier pays 4 cards, so it is paid only through GPU splitting.
"""

import pytest
from services import gpu_spec_table
from services.gpu_reference_table import pick_reference

from tests.test_idle_slot_caps_by_tier import _run_with_production_config
from tests.test_rental_price_incentive_flow import _make_pcc_job

B200 = "NVIDIA B200"
GB200 = "NVIDIA GB200"


@pytest.mark.asyncio
async def test_an_idle_4x_gb200_is_paid_in_its_own_1x_tier_only_when_split_to_one_card():
    jobs = {
        "unsplit": [_make_pcc_job("gb200-4x", GB200, 4)],
        "split": [_make_pcc_job("gb200-4x-split", GB200, 4, supports_gpu_splitting=True, gpu_splitting_min_count=1)],
        "b200": [_make_pcc_job("b200-1x", B200, 1)],
    }

    incentive = await _run_with_production_config(jobs)

    unsplit, split, b200 = jobs["unsplit"][0], jobs["split"][0], jobs["b200"][0]
    assert unsplit.effective_rate == 0.0
    assert split.count_bucket == 1
    assert split.effective_rate == pytest.approx(1.5 * 1 / 4)  # four cards share the one paid slot
    assert b200.unrented_cap_multiplier == pytest.approx(1.0)
    assert incentive.unrented_count_by_bucket[("GB200", 1)] == 4
    assert incentive.unrented_count_by_bucket[("B200", 1)] == 1


def test_gb200_is_accepted_by_name() -> None:
    assert gpu_spec_table.reference_gpu_model(GB200, 189471) == GB200


def test_an_unknown_192gb_card_still_references_the_b200() -> None:
    assert pick_reference(183359) == B200
