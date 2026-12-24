"""DAH-5088: an unknown NVIDIA model passes validation and is scored as its reference model.

The reference is the cheapest model in services/gpu_reference_table.py whose nominal VRAM is
within 0.90-1.10x of the card's reported VRAM, else the cheapest with the largest size below it,
else none (still unsupported).
"""

import pytest
import services.gpu_reference_table as gpu_reference_table
from services.gpu_reference_table import GPU_REFERENCE_TABLE
from services.gpu_spec_table import (
    reference_gpu_model,
)

UNKNOWN = "NVIDIA RTX Future 9000"
PRICES = {model: price for model, (price, _) in GPU_REFERENCE_TABLE.items()}
CANDIDATES = [m for m in GPU_REFERENCE_TABLE if m not in gpu_reference_table.NEVER_A_REFERENCE]


def _in_band(model: str, vram_mb: int) -> bool:
    return any(0.90 * vram_mb <= size * 1024 <= 1.10 * vram_mb for size in GPU_REFERENCE_TABLE[model][1])


@pytest.mark.parametrize("vram_mb", [8000, 15352, 23028, 46068, 81559, 140000, 183359, 275040])
def test_an_unknown_card_gets_the_cheapest_known_model_of_its_memory(vram_mb):
    reference = reference_gpu_model(UNKNOWN, vram_mb)
    in_band = [m for m in CANDIDATES if _in_band(m, vram_mb)]
    assert reference in in_band
    cheapest = min(PRICES[m] for m in in_band)
    assert PRICES[reference] == cheapest
    assert reference == min(m for m in in_band if PRICES[m] == cheapest)
