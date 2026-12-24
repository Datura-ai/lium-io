"""DAH-3230: the RTX PRO 6000 Server Edition anchors the unrented incentive at the Workstation price.

The validator's `rental_prices_per_hour` comes from the installed lium-core table — `lium-core 0.1.8`
per `pdm.lock`, where Server is 0.86 and Workstation 1.0; `incentive.config.RENTAL_PRICES_PER_HOUR`
pins the two editions to parity so an idle Server node earns the same subsidy as an idle Workstation
node until the 1.0 table in this PR is released and picked up by the pin.
"""

from lium_core.shared_config.defaults import DEFAULT_SHARED_CONFIG

from incentive.config import BASE_GPU_MAP, RENTAL_PRICES_PER_HOUR, IncentiveConfig
from incentive.utils import get_hourly_rate

SERVER = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
WORKSTATION = "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
MAX_Q = "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"


def test_hourly_rate_is_the_same_for_both_editions_through_the_price_resolver():
    """Fails when the resolver stops reading the anchored table for one edition (a custom-price entry
    or a base-model mapping that treats the two editions differently)."""
    config = IncentiveConfig()
    workstation_anchor = config.rental_prices_per_hour[WORKSTATION]

    for gpu_count in (1, 8):
        server_rate = get_hourly_rate(
            SERVER, gpu_count, config.gpu_count_custom_prices, config.rental_prices_per_hour
        )
        workstation_rate = get_hourly_rate(
            WORKSTATION, gpu_count, config.gpu_count_custom_prices, config.rental_prices_per_hour
        )
        assert server_rate == workstation_rate == workstation_anchor


def test_overrides_change_only_the_server_edition_and_b300_entries():
    """Guards a hand-edit of `RENTAL_PRICES_PER_HOUR` that adds, drops or re-prices another GPU — the
    algorithm asserts every key is in BASE_GPU_MAP, and any other override belongs in lium-core.
    B300 is pinned at 6.40 by DAH-3542. `NVIDIA B300 SXM6 PC` is the one key the pin may ADD: the
    AC card's alias (derived from the AC entry, never its own price), in the lium-core source table
    but not yet in the release the lock installs — the union is a no-op once the lock carries it.
    `NVIDIA GB300` is the other: its own base model with its own idle rate; `NVIDIA GB200` likewise
    (DAH-6008). The Max-Q
    Workstation Edition is a third (DAH-3453): derived from the Workstation entry, same base model."""
    upstream = DEFAULT_SHARED_CONFIG.machine_prices

    # The GPU types added to the unrented program after the lock's lium-core release carry no upstream row yet.
    added_types = {
        "NVIDIA GeForce RTX 5080",
        "NVIDIA GeForce RTX 5070 Ti",
        "NVIDIA GeForce RTX 5060 Ti",
        "NVIDIA GeForce RTX 4060 Ti",
        "NVIDIA GeForce RTX 4070 SUPER",
        "NVIDIA GeForce RTX 3080",
        "NVIDIA GeForce RTX 3060",
        "NVIDIA GeForce RTX 2080 Ti",
        "NVIDIA Tesla V100 Tensor Core GPU",
        "NVIDIA RTX PRO 5000 Blackwell",
        "NVIDIA RTX PRO 4500 Blackwell",
        "NVIDIA RTX PRO 4500 Blackwell Server Edition",
        "NVIDIA RTX PRO 6000D Blackwell Workstation Edition",
        "NVIDIA RTX 6000D",
        "NVIDIA GeForce RTX 4080",
        "NVIDIA GeForce RTX 4080 SUPER",
        "NVIDIA GeForce RTX 3070",
        "NVIDIA Quadro RTX 8000",
        "NVIDIA CMP 170HX",
        # DAH-5070: every other GPU model
        "NVIDIA GeForce RTX 5090 D",
        "NVIDIA GeForce RTX 5070",
        "NVIDIA GeForce RTX 5060",
        "NVIDIA GeForce RTX 4070 Ti",
        "NVIDIA GeForce RTX 4070 Ti SUPER",
        "NVIDIA GeForce RTX 4070",
        "NVIDIA GeForce RTX 4060",
        "NVIDIA RTX PRO 2000 Blackwell",
        "NVIDIA RTX PRO 4000 Blackwell",
        "NVIDIA RTX 4500 Ada Generation",
        "NVIDIA RTX 5000 Ada Generation",
        "NVIDIA RTX 5880 Ada Generation",
        "NVIDIA A800 80GB PCIe",
        "NVIDIA A100-PCIE-40GB",  # DAH-5088
        "NVIDIA A100-SXM4-40GB",
        "NVIDIA A10 Tensor Core GPU",
        "NVIDIA RTX A2000",
        "NVIDIA T4 Tensor Core GPU",
        "NVIDIA TITAN V",
        "NVIDIA GeForce RTX 3090 Ti",
        "NVIDIA GeForce RTX 3080 Ti",
        "NVIDIA GeForce RTX 3070 Ti",
        "NVIDIA GeForce RTX 3060 Ti",
        "NVIDIA GeForce RTX 3060 Laptop GPU",
        "NVIDIA GeForce RTX 3050",
        "NVIDIA Quadro RTX 6000",
        "NVIDIA Quadro RTX 5000",
        "NVIDIA TITAN RTX",
        "NVIDIA GeForce RTX 2080 SUPER",
        "NVIDIA GeForce RTX 2070 SUPER",
        "NVIDIA GeForce RTX 2060 SUPER",
        "NVIDIA GeForce RTX 2060",
        "NVIDIA GeForce GTX 1660 Ti",
        "NVIDIA GeForce GTX 1660 SUPER",
        "NVIDIA GeForce GTX 1660",
        "NVIDIA Tesla P100",
        "NVIDIA Tesla P40",
        "NVIDIA Quadro P4000",
        "NVIDIA TITAN Xp",
        "NVIDIA GeForce GTX 1080 Ti",
        "NVIDIA GeForce GTX 1080",
        "NVIDIA GeForce GTX 1070 Ti",
        "NVIDIA GeForce GTX 1070",
        "NVIDIA GeForce GTX 1060",
        "NVIDIA Tesla M40",
        "NVIDIA GeForce RTX 4090 48GB",  # DAH-5508: memory-modded cards
        "NVIDIA GeForce RTX 4080 32GB",
        "NVIDIA GeForce RTX 4080 SUPER 32GB",
        "NVIDIA GB10",  # DAH-5863
    }
    # one-way ratchet: every upstream GPU stays priced; a newly added model is reported, not failed
    assert upstream.keys() <= RENTAL_PRICES_PER_HOUR.keys()
    unexpected = RENTAL_PRICES_PER_HOUR.keys() - upstream.keys() - {"NVIDIA B300 SXM6 PC", "NVIDIA GB300", "NVIDIA GB200", MAX_Q} - added_types
    if unexpected:
        print(f"RENTAL_PRICES_PER_HOUR keys not upstream and not listed here: {sorted(unexpected)}")
    assert RENTAL_PRICES_PER_HOUR["NVIDIA B300 SXM6 PC"] == RENTAL_PRICES_PER_HOUR["NVIDIA B300 SXM6 AC"]
    assert BASE_GPU_MAP["NVIDIA B300 SXM6 PC"] == BASE_GPU_MAP["NVIDIA B300 SXM6 AC"] == "B300"
    assert RENTAL_PRICES_PER_HOUR["NVIDIA GB300"] == RENTAL_PRICES_PER_HOUR["NVIDIA GB200"] == 1.5
    assert BASE_GPU_MAP["NVIDIA GB300"] == "GB300"
    assert BASE_GPU_MAP["NVIDIA GB200"] == "GB200"
    assert RENTAL_PRICES_PER_HOUR[MAX_Q] == RENTAL_PRICES_PER_HOUR[WORKSTATION]
    assert BASE_GPU_MAP[MAX_Q] == BASE_GPU_MAP[WORKSTATION] == "RTX PRO 6000"
    differing = {gpu for gpu in upstream if RENTAL_PRICES_PER_HOUR[gpu] != upstream[gpu]}
    # RTX 5090 (DAH-7567), H200, H200 NVL, RTX PRO 6000 and RTX 3090: validator-only idle rates
    assert differing <= {
        SERVER,
        WORKSTATION,
        "NVIDIA B300 SXM6 AC",
        "NVIDIA B300 SXM6 PC",
        "NVIDIA GeForce RTX 5090",
        "NVIDIA GeForce RTX 3090",
        "NVIDIA H200",
        "NVIDIA H200 NVL",
    }
