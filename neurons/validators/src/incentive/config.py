"""Configuration models for incentive algorithms.

This module defines per-GPU-type caps for the rental price incentive system.
Different GPU types have different cap values based on expected supply/demand dynamics.
High-end GPUs (B300, B200, H200) have lower caps due to scarcity, while mid-range
GPUs have higher caps to accommodate larger deployments.
"""

from dataclasses import dataclass

from pydantic import BaseModel, Field, ValidationInfo, field_validator
from lium_core.shared_config.defaults import DEFAULT_SHARED_CONFIG


@dataclass(frozen=True)
class DefaultPrice:
    """Sentinel: resolve to rental_prices_per_hour[gpu_model] * multiplier."""
    multiplier: float = 1.0


DEFAULT_PRICE = DefaultPrice()


# Hourly anchor per GPU model for the unrented incentive. The table is lium-core's, installed from
# PyPI at the version pinned in pdm.lock, which anchors the RTX PRO 6000 Server Edition at 0.86 and
# the Workstation Edition at 1.0. The two are the same card for a renter (DAH-3230: the source table
# in packages/lium-core and the backend's MACHINE_PRICES move the Server Edition to 1.0), so the
# validator pins the two editions to parity here; the override can go once the validator's lock
# carries a lium-core release with the parity table. B300 is pinned at 6.40 the same way (DAH-3542:
# the pinned lium-core still has 5.10).
RENTAL_PRICES_PER_HOUR: dict[str, float] = {
    **DEFAULT_SHARED_CONFIG.machine_prices,
    "NVIDIA RTX PRO 6000 Blackwell Server Edition": DEFAULT_SHARED_CONFIG.machine_prices[
        "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
    ],
    "NVIDIA B300 SXM6 AC": 6.4,
}
# Max-Q (300 W) Workstation Edition: priced at parity with the Workstation (DAH-3453). Derived from the
# Workstation entry; the pinned lium-core release lacks the key, so this pin adds it until the lock catches up.
RENTAL_PRICES_PER_HOUR["NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"] = RENTAL_PRICES_PER_HOUR[
    "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
]
# RTX 5090 idle rate = 0.40 for every node size (DAH-7567, Rustam, 2 Dec 2026). At 0.65 an idle 8-card
# node got $0.47 per GPU-hour after cap dilution, close to the $0.50 median rent price,
# so idle pay competed with renting. A validator-only pin: lium-core keeps 0.65 for its other readers.
RENTAL_PRICES_PER_HOUR["NVIDIA GeForce RTX 5090"] = 0.40
# H200 and H200 NVL idle rate = 2.00 for every node size (Rustam, 7 Dec 2026): renter demand for H200 fell
# and idle supply grew. A validator-only pin: lium-core keeps its own value for its other readers.
RENTAL_PRICES_PER_HOUR["NVIDIA H200"] = 2.0
RENTAL_PRICES_PER_HOUR["NVIDIA H200 NVL"] = 2.0
# `NVIDIA B300 SXM6 PC`: provider-observed on real hardware, 21 Sep 2026 (nvidia-smi: name NVIDIA B300
# SXM6 PC, memory.total 275040 MiB, all 8 GPUs of the host); not in NVIDIA's public chip list, which has
# only the AC spelling. Listed as the AC card's alias and never a row of its own: every table derives it
# from the AC entry, so a re-price of the AC card moves both names.
RENTAL_PRICES_PER_HOUR["NVIDIA B300 SXM6 PC"] = RENTAL_PRICES_PER_HOUR["NVIDIA B300 SXM6 AC"]
# `NVIDIA GB300` is a different card from the B300, so its own base model and idle tier (it never fills
# the B300 cap). Idle rate = 1.50 (Rustam, 7 Dec 2026): renter demand is low, idle pay at the B300 rate
# was far above it, and no Lium filler runs on its ARM host.
RENTAL_PRICES_PER_HOUR["NVIDIA GB300"] = 1.5
# DAH-6008: `NVIDIA GB200` (Grace Blackwell superchip GPU), its own base model as GB300 is. Idle rate = 1.50,
# as GB300: no rental so far.
RENTAL_PRICES_PER_HOUR["NVIDIA GB200"] = 1.5
# DAH-5508: memory-modded cards (gpu_spec_table.MODDED_VRAM_MODELS), each its own model and idle tier. Anchor = the
# backend's MACHINE_PRICES: the base card x the same-chip Quadro RTX 8000/6000 double-memory ratio (0.21/0.13):
# RTX 4080 / 4080 SUPER 0.16 -> 0.26. Set numbers, not this ratio: RTX 4090 48GB 0.42 (1.4x the RTX 4090),
# RTX 4090 D 48GB 0.16, RTX 3080 20GB 0.09 and RTX 2080 Ti 22GB 0.08 (the last two at their base cards' prices).
RENTAL_PRICES_PER_HOUR["NVIDIA GeForce RTX 4090 48GB"] = 0.42
RENTAL_PRICES_PER_HOUR["NVIDIA GeForce RTX 4080 32GB"] = 0.26
RENTAL_PRICES_PER_HOUR["NVIDIA GeForce RTX 4080 SUPER 32GB"] = 0.26
RENTAL_PRICES_PER_HOUR["NVIDIA GeForce RTX 4090 D 48GB"] = 0.16
RENTAL_PRICES_PER_HOUR["NVIDIA GeForce RTX 3080 20GB"] = 0.09
RENTAL_PRICES_PER_HOUR["NVIDIA GeForce RTX 2080 Ti 22GB"] = 0.08
# DAH-5863: `NVIDIA GB10` (DGX Spark), its own model and idle tier. Idle rate 0.20 (owner, 1 Dec 2026), below the
# backend's listing price 0.25 (DAH-5864): 53% of the 5 Nov Vast median 0.376, the share an idle RTX 4090 is paid
# of its rented price. The host is arm64 and no Lium filler has an arm64 build, so nothing earns this pay back.
RENTAL_PRICES_PER_HOUR["NVIDIA GB10"] = 0.20

# Unrented incentive for more GPU types (DAH-4042). Anchors are the backend's MACHINE_PRICES, the listing
# price renters see; the rows are in lium-core's defaults too, so this override drops on the next lium-core release.
RENTAL_PRICES_PER_HOUR.update({
    "NVIDIA GeForce RTX 5080": 0.15,
    "NVIDIA GeForce RTX 5070 Ti": 0.12,
    "NVIDIA GeForce RTX 5060 Ti": 0.12,
    "NVIDIA GeForce RTX 4060 Ti": 0.11,
    "NVIDIA GeForce RTX 4070 SUPER": 0.09,
    "NVIDIA GeForce RTX 3080": 0.09,
    "NVIDIA GeForce RTX 3060": 0.06,
    "NVIDIA GeForce RTX 2080 Ti": 0.08,
    "NVIDIA Tesla V100 Tensor Core GPU": 0.17,
    "NVIDIA RTX PRO 5000 Blackwell": 0.67,
    "NVIDIA RTX PRO 4500 Blackwell": 0.40,
    "NVIDIA RTX PRO 4500 Blackwell Server Edition": 0.40,
    "NVIDIA RTX PRO 6000D Blackwell Workstation Edition": 0.82,
    "NVIDIA RTX 6000D": 0.82,
    "NVIDIA GeForce RTX 4080": 0.16,
    "NVIDIA GeForce RTX 4080 SUPER": 0.16,
    "NVIDIA GeForce RTX 3070": 0.07,
    "NVIDIA Quadro RTX 8000": 0.21,
    "NVIDIA CMP 170HX": 0.30,
})
# Every other GPU model gets the unrented incentive too (DAH-5070, Fish 23 Oct 2026: "make sure all gpu types get idle
# pay"). Anchors are the backend's MACHINE_PRICES, except the two noted below; rows are in lium-core's defaults too.
RENTAL_PRICES_PER_HOUR.update({
    "NVIDIA GeForce RTX 5090 D": 0.15,
    "NVIDIA GeForce RTX 5070": 0.09,
    "NVIDIA GeForce RTX 5060": 0.11,
    "NVIDIA GeForce RTX 4070 Ti": 0.11,
    "NVIDIA GeForce RTX 4070 Ti SUPER": 0.18,
    "NVIDIA GeForce RTX 4070": 0.08,
    "NVIDIA GeForce RTX 4060": 0.06,
    "NVIDIA RTX PRO 2000 Blackwell": 0.17,
    "NVIDIA RTX PRO 4000 Blackwell": 0.20,
    "NVIDIA RTX 4500 Ada Generation": 0.20,
    "NVIDIA RTX 5000 Ada Generation": 0.27,
    "NVIDIA RTX 5880 Ada Generation": 0.34,
    "NVIDIA A800 80GB PCIe": 0.31,
    "NVIDIA A10 Tensor Core GPU": 0.20,
    "NVIDIA RTX A2000": 0.06,
    "NVIDIA T4 Tensor Core GPU": 0.15,
    "NVIDIA TITAN V": 0.10,
    "NVIDIA GeForce RTX 3090 Ti": 0.16,
    "NVIDIA GeForce RTX 3080 Ti": 0.10,
    "NVIDIA GeForce RTX 3070 Ti": 0.09,
    "NVIDIA GeForce RTX 3060 Ti": 0.06,
    "NVIDIA GeForce RTX 3060 Laptop GPU": 0.08,
    "NVIDIA GeForce RTX 3050": 0.05,
    "NVIDIA Quadro RTX 6000": 0.13,
    "NVIDIA Quadro RTX 5000": 0.07,
    "NVIDIA TITAN RTX": 0.12,
    "NVIDIA GeForce RTX 2080 SUPER": 0.08,  # backend 0.74 is above an RTX 4090; the 2080 Ti rate
    "NVIDIA GeForce RTX 2070 SUPER": 0.07,
    "NVIDIA GeForce RTX 2060 SUPER": 0.06,
    "NVIDIA GeForce RTX 2060": 0.04,
    "NVIDIA GeForce GTX 1660 Ti": 0.07,
    "NVIDIA GeForce GTX 1660 SUPER": 0.05,
    "NVIDIA GeForce GTX 1660": 0.07,
    "NVIDIA Tesla P100": 0.08,
    "NVIDIA Tesla P40": 0.07,
    "NVIDIA Quadro P4000": 0.05,
    "NVIDIA TITAN Xp": 0.04,
    "NVIDIA GeForce GTX 1080 Ti": 0.04,
    "NVIDIA GeForce GTX 1080": 0.03,
    "NVIDIA GeForce GTX 1070 Ti": 0.04,
    "NVIDIA GeForce GTX 1070": 0.04,  # backend 0.37 is above an RTX 3090; the 1070 Ti rate
    "NVIDIA GeForce GTX 1060": 0.09,
    "NVIDIA Tesla M40": 0.08,
})
# A100 40GB (DAH-5088, Fish 30 Oct 2026: "give idle rates once you figure out what they are worth"): no Lium rentals
# yet, so the anchor is the 30 Oct vast.ai median (listed and rented offers) times 0.668, the median Lium/vast price
# ratio of the A100 80GB PCIe and SXM4, RTX A6000, L40S and RTX 4090, rounded to the cent. Not an A100 80GB rate.
RENTAL_PRICES_PER_HOUR.update({
    "NVIDIA A100-PCIE-40GB": 0.37,  # vast 0.553 x 0.668
    "NVIDIA A100-SXM4-40GB": 0.48,  # vast 0.715 x 0.668 = 0.477
})
# RTX PRO 5000 idle rate = 0.47 and RTX PRO 6000 idle rate = 0.70 (each edition), for every node size
# (Rustam, 15 Dec 2026): idle pay was close to the rent price, so it competed with renting. Validator-only
# pins, set after the tables above: lium-core keeps its own values for its other readers.
RENTAL_PRICES_PER_HOUR["NVIDIA RTX PRO 5000 Blackwell"] = 0.47
RENTAL_PRICES_PER_HOUR["NVIDIA RTX PRO 6000 Blackwell Server Edition"] = 0.70
RENTAL_PRICES_PER_HOUR["NVIDIA RTX PRO 6000 Blackwell Workstation Edition"] = 0.70
RENTAL_PRICES_PER_HOUR["NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"] = 0.70
# RTX 3090 idle rate = 0.13 for every node size (Rustam, 24 Dec 2026): 0.16 was the median rent price, so an idle
# node earned as much as a rented one. Validator-only pin, as above.
RENTAL_PRICES_PER_HOUR["NVIDIA GeForce RTX 3090"] = 0.13


# Maximum unrented GPUs per `(base_model, gpu_count_bucket)` before cap dilution.
#
# Each value is a `dict[int, int]` mapping a positive `gpu_count_bucket` to its
# own non-negative cap. Each executor is placed in the bucket matching its
# `gpu_splitting_min_count` when GPU splitting is enabled, otherwise its
# `gpu_count`. Cap dilution is computed independently per `(base_model, bucket)`.
#
# An empty dict `{}` means the base model is known but not eligible for rental
# subsidy (no buckets → no subsidy path). Since DAH-5070 every base model has buckets,
# except V100 (DAH-5611).
#
# The cap is expressed in GPUs (the per-bucket sum of executor `gpu_count`), so a
# bucket cap equals `machines × gpus_per_machine`. Eligible families default to
# `{1: 10, 8: 64}` — 10 single-GPU machines (10 GPUs) and 8 full chassis (8×8 = 64
# GPUs), matching `GPU_COUNT_CUSTOM_PRICES` eligibility.
#
# Lower, demand-based caps: B300 1× (DAH-3601), RTX 6000 Ada 1× and 8×, A100 8× and
# CMP 170HX (DAH-7495), RTX PRO 5000 1× (DAH-7567), and L40S 8×. Each follows the renter
# demand seen for that card, so idle pay does not fund idle capacity beyond it; the values
# are in the table below.
#
# H100 and RTX PRO 6000 = 5 single cards and 4 full chassis (Rustam, 7 Dec 2026): idle supply grew
# faster than renter demand.
#
# B300, B200 and H200 = 2 single cards and 2 full chassis (Rustam, 11 Dec 2026): idle pay follows renter demand.
#
# RTX PRO 5000 = 5 single cards (DAH-7567) and 4 full chassis (Rustam, 15 Dec 2026): idle pay follows renter demand.
#
# GTX 1660 SUPER and GTX 1660 Ti = 10 single cards and 2 full chassis (Rustam, 24 Dec 2026): idle pay follows
# renter demand.
#
# GB300 and GB200 = 1 single card and 1 full chassis (Rustam, 7 Dec 2026): see their idle rate above.
#
# The 1× cap also dilutes the free GPUs of partially rented split 8× nodes: their free
# portion is scored as a virtual result (DAH-2467) that is always rated at the node's
# `gpu_splitting_min_count` tier (`_resolve_bucket`: a remainder never claims a bundle
# tier), the 1× bucket for a 1-card split minimum, so those cards share that cap with
# the idle single-card nodes.
MAX_UNRENTED_GPUS_BY_TYPE: dict[str, dict[int, int]] = {
    "B300": {1: 2, 8: 16},
    "B200": {1: 2, 8: 16},
    "H200": {1: 2, 8: 16},
    "H100": {1: 5, 8: 32},
    "RTX 4090": {1: 10, 8: 64},
    "A100": {1: 10, 8: 32},
    "RTX A6000": {1: 10, 8: 64},
    "RTX 3090": {1: 10, 8: 64},
    "H800": {1: 10, 8: 64},
    "A800": {1: 10, 8: 64},
    "A100 40GB": {1: 10, 8: 64},  # own family: no demand data yet, the default caps
    "CMP 170HX": {1: 1, 8: 8},
    "RTX 5090": {1: 10, 8: 64},
    "RTX 5090 D": {1: 10, 8: 64},
    "RTX 4000 Ada Generation": {1: 10, 8: 64},
    "RTX 6000 Ada Generation": {1: 5, 8: 32},
    "RTX PRO 6000": {1: 5, 8: 32},
    "L4": {1: 10, 8: 64},
    "L40S": {1: 10, 8: 16},
    "L40": {1: 10, 8: 64},
    "RTX 2000 Ada Generation": {1: 10, 8: 64},
    "RTX A5000": {1: 10, 8: 64},
    "RTX A4500": {1: 10, 8: 64},
    "RTX A4000": {1: 10, 8: 64},
    "A40": {1: 10, 8: 64},
    "A30": {1: 10, 8: 64},
    "RTX 5080": {1: 10, 8: 64},
    "RTX 5070 Ti": {1: 10, 8: 64},
    "RTX 5070": {1: 10, 8: 64},
    "RTX 5060 Ti": {1: 10, 8: 64},
    "RTX 5060": {1: 10, 8: 64},
    "RTX 4080 SUPER": {1: 10, 8: 64},
    "RTX 4080": {1: 10, 8: 64},
    "RTX 4070 Ti": {1: 10, 8: 64},
    "RTX 4070 Ti SUPER": {1: 10, 8: 64},
    "RTX 4070 SUPER": {1: 10, 8: 64},
    "RTX 4070": {1: 10, 8: 64},
    "RTX 4060 Ti": {1: 10, 8: 64},
    "RTX 4060": {1: 10, 8: 64},
    "RTX PRO 2000": {1: 10, 8: 64},
    "RTX PRO 4000": {1: 10, 8: 64},
    "RTX PRO 4500": {1: 10, 8: 64},
    "RTX PRO 5000": {1: 5, 8: 32},
    "RTX PRO 6000D": {1: 10, 8: 64},
    "RTX 4500 Ada Generation": {1: 10, 8: 64},
    "RTX 5000 Ada Generation": {1: 10, 8: 64},
    "RTX 5880 Ada Generation": {1: 10, 8: 64},
    "A10": {1: 10, 8: 64},
    "RTX A2000": {1: 10, 8: 64},
    "T4": {1: 10, 8: 64},
    "V100": {},  # DAH-5611: no idle pay; renters rent none and no filler can run on it
    "TITAN V": {1: 10, 8: 64},
    "RTX 3090 Ti": {1: 10, 8: 64},
    "RTX 3080 Ti": {1: 10, 8: 64},
    "RTX 3080": {1: 10, 8: 64},
    "RTX 3070 Ti": {1: 10, 8: 64},
    "RTX 3070": {1: 10, 8: 64},
    "RTX 3060 Ti": {1: 10, 8: 64},
    "RTX 3060 Laptop": {1: 10, 8: 64},
    "RTX 3060": {1: 10, 8: 64},
    "RTX 3050": {1: 10, 8: 64},
    "Quadro RTX 8000": {1: 10, 8: 64},
    "Quadro RTX 6000": {1: 10, 8: 64},
    "Quadro RTX 5000": {1: 10, 8: 64},
    "TITAN RTX": {1: 10, 8: 64},
    "RTX 2080 Ti": {1: 10, 8: 64},
    "RTX 2080 SUPER": {1: 10, 8: 64},
    "RTX 2070 SUPER": {1: 10, 8: 64},
    "RTX 2060 SUPER": {1: 10, 8: 64},
    "RTX 2060": {1: 10, 8: 64},
    "GTX 1660 Ti": {1: 10, 8: 16},
    "GTX 1660 SUPER": {1: 10, 8: 16},
    "GTX 1660": {1: 10, 8: 64},
    "Tesla P100": {1: 10, 8: 64},
    "Tesla P40": {1: 10, 8: 64},
    "Quadro P4000": {1: 10, 8: 64},
    "TITAN Xp": {1: 10, 8: 64},
    "GTX 1080 Ti": {1: 10, 8: 64},
    "GTX 1080": {1: 10, 8: 64},
    "GTX 1070 Ti": {1: 10, 8: 64},
    "GTX 1070": {1: 10, 8: 64},
    "GTX 1060": {1: 10, 8: 64},
    "Tesla M40": {1: 10, 8: 64},
}
MAX_UNRENTED_GPUS_BY_TYPE["GB300"] = {1: 1, 8: 8}
MAX_UNRENTED_GPUS_BY_TYPE["GB200"] = {1: 1, 8: 8}
# DAH-5508: memory-modded cards get the default tier (DAH-5070)
MAX_UNRENTED_GPUS_BY_TYPE["RTX 4090 48GB"] = {1: 10, 8: 64}
MAX_UNRENTED_GPUS_BY_TYPE["RTX 4080 32GB"] = {1: 10, 8: 64}
MAX_UNRENTED_GPUS_BY_TYPE["RTX 4080 SUPER 32GB"] = {1: 10, 8: 64}
MAX_UNRENTED_GPUS_BY_TYPE["RTX 4090 D 48GB"] = {1: 10, 8: 64}
MAX_UNRENTED_GPUS_BY_TYPE["RTX 3080 20GB"] = {1: 10, 8: 64}
MAX_UNRENTED_GPUS_BY_TYPE["RTX 2080 Ti 22GB"] = {1: 10, 8: 64}
# GB10 = 5 single cards and 2 full chassis (Rustam, 24 Dec 2026): idle pay follows renter demand.
MAX_UNRENTED_GPUS_BY_TYPE["GB10"] = {1: 5, 8: 16}
# Per-(gpu_model, gpu_count) hourly prices in USD.
# Keys are full NVIDIA GPU names; values are dicts of {count_str: price_or_default}.
# Use DEFAULT_PRICE sentinel to fall back to rental_prices_per_hour.
# Price of 0 means the (gpu_model, gpu_count) combo is not eligible for rental incentive.
# Resolution order: specific GPU name > "*"; specific count > "*".
D = DEFAULT_PRICE
GPU_COUNT_CUSTOM_PRICES: dict[str, dict[str, float | DefaultPrice]] = {
    "*": {"*": 0, "1": D, "8": D},
    # B200
    "NVIDIA B200": {"*": 0, "1": D, "8": D},
    # H100
    "NVIDIA H100 80GB HBM3": {"*": 0, "1": D, "8": D},
    "NVIDIA H100 NVL": {"*": 0, "1": D, "8": D},
    "NVIDIA H100 PCIe": {"*": 0, "1": D, "8": D},
    # A100
    "NVIDIA A100 80GB PCIe": {"*": 0, "1": D, "8": D},
    "NVIDIA A100-SXM4-80GB": {"*": 0, "1": D, "8": D},
    # RTX A6000
    "NVIDIA RTX A6000": {"*": 0, "1": D, "8": D},
    # RTX PRO 6000
    "RTX PRO 6000": {"*": 0, "1": D, "8": D},
}


BASE_GPU_MAP = {
    "NVIDIA B300 SXM6 AC": "B300",
    "NVIDIA B200": "B200",
    "NVIDIA H200": "H200",
    "NVIDIA H200 NVL": "H200",
    "NVIDIA H100 80GB HBM3": "H100",
    "NVIDIA H100 NVL": "H100",
    "NVIDIA H100 PCIe": "H100",
    "NVIDIA H800 80GB HBM3": "H800",
    "NVIDIA H800 NVL": "H800",
    "NVIDIA H800 PCIe": "H800",
    "NVIDIA GeForce RTX 5090": "RTX 5090",
    "NVIDIA GeForce RTX 5090 D": "RTX 5090 D",
    "NVIDIA GeForce RTX 5080": "RTX 5080",
    "NVIDIA GeForce RTX 5070 Ti": "RTX 5070 Ti",
    "NVIDIA GeForce RTX 5070": "RTX 5070",
    "NVIDIA GeForce RTX 5060 Ti": "RTX 5060 Ti",
    "NVIDIA GeForce RTX 5060": "RTX 5060",
    "NVIDIA GeForce RTX 4090": "RTX 4090",
    "NVIDIA GeForce RTX 4090 D": "RTX 4090",
    "NVIDIA GeForce RTX 4080 SUPER": "RTX 4080 SUPER",
    "NVIDIA GeForce RTX 4080": "RTX 4080",
    "NVIDIA GeForce RTX 4070 Ti": "RTX 4070 Ti",
    "NVIDIA GeForce RTX 4070 Ti SUPER": "RTX 4070 Ti SUPER",
    "NVIDIA GeForce RTX 4070 SUPER": "RTX 4070 SUPER",
    "NVIDIA GeForce RTX 4070": "RTX 4070",
    "NVIDIA GeForce RTX 4060 Ti": "RTX 4060 Ti",
    "NVIDIA GeForce RTX 4060": "RTX 4060",
    "NVIDIA RTX 4000 Ada Generation": "RTX 4000 Ada Generation",
    "NVIDIA RTX PRO 2000 Blackwell": "RTX PRO 2000",
    "NVIDIA RTX PRO 4000 Blackwell": "RTX PRO 4000",
    "NVIDIA RTX PRO 4500 Blackwell": "RTX PRO 4500",
    "NVIDIA RTX PRO 4500 Blackwell Server Edition": "RTX PRO 4500",
    "NVIDIA RTX PRO 5000 Blackwell": "RTX PRO 5000",
    "NVIDIA RTX 4500 Ada Generation": "RTX 4500 Ada Generation",
    "NVIDIA RTX 5000 Ada Generation": "RTX 5000 Ada Generation",
    "NVIDIA RTX 5880 Ada Generation": "RTX 5880 Ada Generation",
    "NVIDIA RTX 6000 Ada Generation": "RTX 6000 Ada Generation",
    "NVIDIA RTX PRO 6000 Blackwell Server Edition": "RTX PRO 6000",
    "NVIDIA RTX PRO 6000 Blackwell Workstation Edition": "RTX PRO 6000",
    "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition": "RTX PRO 6000",
    "NVIDIA RTX PRO 6000D Blackwell Workstation Edition": "RTX PRO 6000D",
    "NVIDIA RTX 6000D": "RTX PRO 6000D",
    "NVIDIA L4": "L4",
    "NVIDIA L40S": "L40S",
    "NVIDIA L40": "L40",
    "NVIDIA RTX 2000 Ada Generation": "RTX 2000 Ada Generation",
    "NVIDIA A100 80GB PCIe": "A100",
    "NVIDIA A100-SXM4-80GB": "A100",
    "NVIDIA A100-PCIE-40GB": "A100 40GB",
    "NVIDIA A100-SXM4-40GB": "A100 40GB",
    "NVIDIA A800 80GB PCIe": "A800",
    "NVIDIA CMP 170HX": "CMP 170HX",
    "NVIDIA A10 Tensor Core GPU": "A10",
    "NVIDIA RTX A6000": "RTX A6000",
    "NVIDIA RTX A5000": "RTX A5000",
    "NVIDIA RTX A4500": "RTX A4500",
    "NVIDIA RTX A4000": "RTX A4000",
    "NVIDIA RTX A2000": "RTX A2000",
    "NVIDIA A40": "A40",
    "NVIDIA A30": "A30",
    "NVIDIA T4 Tensor Core GPU": "T4",
    "NVIDIA Tesla V100 Tensor Core GPU": "V100",
    "NVIDIA TITAN V": "TITAN V",
    "NVIDIA GeForce RTX 3090 Ti": "RTX 3090 Ti",
    "NVIDIA GeForce RTX 3090": "RTX 3090",
    "NVIDIA GeForce RTX 3080 Ti": "RTX 3080 Ti",
    "NVIDIA GeForce RTX 3080": "RTX 3080",
    "NVIDIA GeForce RTX 3070 Ti": "RTX 3070 Ti",
    "NVIDIA GeForce RTX 3070": "RTX 3070",
    "NVIDIA GeForce RTX 3060 Ti": "RTX 3060 Ti",
    "NVIDIA GeForce RTX 3060 Laptop GPU": "RTX 3060 Laptop",
    "NVIDIA GeForce RTX 3060": "RTX 3060",
    "NVIDIA GeForce RTX 3050": "RTX 3050",
    "NVIDIA Quadro RTX 8000": "Quadro RTX 8000",
    "NVIDIA Quadro RTX 6000": "Quadro RTX 6000",
    "NVIDIA Quadro RTX 5000": "Quadro RTX 5000",
    "NVIDIA TITAN RTX": "TITAN RTX",
    "NVIDIA GeForce RTX 2080 Ti": "RTX 2080 Ti",
    "NVIDIA GeForce RTX 2080 SUPER": "RTX 2080 SUPER",
    "NVIDIA GeForce RTX 2070 SUPER": "RTX 2070 SUPER",
    "NVIDIA GeForce RTX 2060 SUPER": "RTX 2060 SUPER",
    "NVIDIA GeForce RTX 2060": "RTX 2060",
    "NVIDIA GeForce GTX 1660 Ti": "GTX 1660 Ti",
    "NVIDIA GeForce GTX 1660 SUPER": "GTX 1660 SUPER",
    "NVIDIA GeForce GTX 1660": "GTX 1660",
    "NVIDIA Tesla P100": "Tesla P100",
    "NVIDIA Tesla P40": "Tesla P40",
    "NVIDIA Quadro P4000": "Quadro P4000",
    "NVIDIA TITAN Xp": "TITAN Xp",
    "NVIDIA GeForce GTX 1080 Ti": "GTX 1080 Ti",
    "NVIDIA GeForce GTX 1080": "GTX 1080",
    "NVIDIA GeForce GTX 1070 Ti": "GTX 1070 Ti",
    "NVIDIA GeForce GTX 1070": "GTX 1070",
    "NVIDIA GeForce GTX 1060": "GTX 1060",
    "NVIDIA Tesla M40": "Tesla M40",
}
BASE_GPU_MAP["NVIDIA B300 SXM6 PC"] = BASE_GPU_MAP["NVIDIA B300 SXM6 AC"]  # derived, see RENTAL_PRICES_PER_HOUR
BASE_GPU_MAP["NVIDIA GB300"] = "GB300"  # own family, see RENTAL_PRICES_PER_HOUR
BASE_GPU_MAP["NVIDIA GB200"] = "GB200"  # own family, see RENTAL_PRICES_PER_HOUR
# memory-modded cards: own family each, never filling the base card's tier
BASE_GPU_MAP["NVIDIA GeForce RTX 4090 48GB"] = "RTX 4090 48GB"
BASE_GPU_MAP["NVIDIA GeForce RTX 4080 32GB"] = "RTX 4080 32GB"
BASE_GPU_MAP["NVIDIA GeForce RTX 4080 SUPER 32GB"] = "RTX 4080 SUPER 32GB"
BASE_GPU_MAP["NVIDIA GeForce RTX 4090 D 48GB"] = "RTX 4090 D 48GB"
BASE_GPU_MAP["NVIDIA GeForce RTX 3080 20GB"] = "RTX 3080 20GB"
BASE_GPU_MAP["NVIDIA GeForce RTX 2080 Ti 22GB"] = "RTX 2080 Ti 22GB"
BASE_GPU_MAP["NVIDIA GB10"] = "GB10"  # own family, see RENTAL_PRICES_PER_HOUR


class IncentiveConfig(BaseModel):
    """Configuration for incentive algorithm selection and parameters.

    Attributes:
        algorithm: Algorithm name (default: "default", options: "default", "rental_price")
        rental_incentive_gpu_types: GPU types eligible for rental incentives
        max_unrented_gpus: Per-`(base_model, gpu_count_bucket)` caps before cap dilution
        rental_prices_per_hour: Rental prices per GPU type in USD/hour
    """

    algorithm: str = Field(
        default="rental_price",
        description="Incentive algorithm to use"
    )

    rental_incentive_gpu_types: list[str] = Field(
        default=[
            gpu_type
            for gpu_type, cap in MAX_UNRENTED_GPUS_BY_TYPE.items()
            if any(v > 0 for v in cap.values())
        ],
        description="GPU types eligible for rental price incentives (excludes types with no positive bucket cap)"
    )

    max_unrented_gpus: dict[str, dict[int, int]] = Field(
        default=MAX_UNRENTED_GPUS_BY_TYPE,
        description=(
            "Per-`(base_model, gpu_count_bucket)` caps before cap dilution. "
            "Empty dict `{}` means the base model is not eligible for subsidy."
        ),
    )

    rental_prices_per_hour: dict[str, float] = Field(
        default=RENTAL_PRICES_PER_HOUR,
        description="Rental prices per GPU type in USD/hour"
    )

    gpu_count_custom_prices: dict[str, dict[str, float | DefaultPrice]] = Field(
        default=GPU_COUNT_CUSTOM_PRICES,
        description="Per-(gpu_model, gpu_count) hourly prices. Use DEFAULT_PRICE for rental_prices_per_hour fallback."
    )

    @field_validator("algorithm")
    @classmethod
    def validate_algorithm(cls, v: str) -> str:
        """Validate that algorithm is one of the supported values."""
        supported = ["default", "rental_price"]
        if v not in supported:
            raise ValueError(
                f"Algorithm must be one of {supported}, got: {v}"
            )
        return v

    @field_validator("max_unrented_gpus", mode="before")
    @classmethod
    def validate_max_unrented_gpus(
        cls,
        v: dict[str, dict[int, int]],
        info: ValidationInfo,
    ) -> dict[str, dict[int, int]]:
        """Every value must be a `dict[int, int]` with positive bucket keys and
        non-negative integer caps. An empty dict is allowed (opts out of subsidy).
        """
        for gpu_type, cap in v.items():
            if not isinstance(cap, dict):
                raise ValueError(
                    f"max_unrented_gpus[{gpu_type!r}] must be dict[int, int], got: {cap!r}"
                )
            for bucket, bucket_cap in cap.items():
                # JSON object keys are strings. Only accept the canonical spelling of an integer.
                if info.mode == "json" and isinstance(bucket, str) and bucket == str(int(bucket)):
                    bucket = int(bucket)
                if not isinstance(bucket, int) or isinstance(bucket, bool) or bucket <= 0:
                    raise ValueError(
                        f"max_unrented_gpus[{gpu_type!r}] bucket key must be positive int, "
                        f"got {bucket!r}"
                    )
                if (
                    not isinstance(bucket_cap, int)
                    or isinstance(bucket_cap, bool)
                    or bucket_cap < 0
                ):
                    raise ValueError(
                        f"max_unrented_gpus[{gpu_type!r}][{bucket}] cap must be "
                        f"non-negative int, got {bucket_cap!r}"
                    )
        return v

    @field_validator("rental_prices_per_hour")
    @classmethod
    def validate_rental_prices(cls, v: dict[str, float]) -> dict[str, float]:
        """Validate rental prices are non-negative."""
        for gpu_type, price in v.items():
            if price < 0:
                raise ValueError(
                    f"Rental price for {gpu_type} must be non-negative, got: {price}"
                )
        return v
