"""GPU model -> VRAM size table for validator-side pre-check.

# SYNC: This table mirrors compile-time data inside libdmcompverify.so.
# libdmcompverify is LIEF-obfuscated; its internal VRAM table cannot be
# extracted programmatically, so parity is enforced via a CI test against
# const.GPU_MODEL_RATES (see tests/test_gpu_precheck.py::test_gpu_model_rates_parity).
# Whenever a model is added to GPU_MODEL_RATES, it MUST be added here (with
# one or more nominal VRAM sizes) or to KNOWN_UNRANGED (intentional passthrough).

Source of truth:
    - Each model maps to a LIST of nominal VRAM sizes in MB — one entry per real
      shipping VRAM SKU. Single-SKU cards have a 1-element list; multi-variant
      cards have one entry per variant (e.g. RTX 3060 8/12 GB -> [8192, 12288]).
    - The acceptance (vram_mb_min, vram_mb_max) windows are NOT stored. They are
      computed on demand by `vram_window_for_size` as nominal × [0.90, 1.05].
      Storing only the size removes the duplicated derived bounds and makes the
      nominal size the single source of truth.

Window calibration (applied by vram_window_for_size):
    - Per-window bounds are nominal × [VRAM_FLOOR_RATIO, VRAM_CEIL_RATIO].
    - The 0.90 floor exists because NVML's `.total` is NOT marketing capacity —
      it is `physical_VRAM - vendor_reserved_regions - ECC_overhead - driver_firmware
      reservation`. In production we observed NVML reporting up to ~6.3% below the
      marketing nominal (e.g. RTX A4000 reports 15352 MB on a 16 GB card; RTX 4090
      reports 23028 MB on a 24 GB card; L40 reports 46068 MB on a 48 GB card).
      The 0.90 floor gives ~10% headroom to absorb this reservation safely.
    - The 1.05 ceiling absorbs upward vendor drift (e.g. H100 80GB reports
      81559 MB, slightly above 80×1024).
    - DISCRETE windows (one per nominal size, not one widened span) are deliberate:
      a single span from the smallest variant's floor to the largest variant's
      ceiling would accept every intermediate capacity that corresponds to no real
      SKU — e.g. a 24 GB card masquerading as a 16/32 GB V100, or an 80 GB H100
      masquerading as a 192 GB B200. Per-variant windows reject those intermediate
      impostors while the matmul check downstream remains authoritative.
    - B200: only the 192 GB size is listed. Prod data showed 99.75% of B200
      entries at 183359 MB (correct for 192 GB) and 0.25% at 49140 MB (a ~48 GB
      MIG slice or mislabel). The ~48 GB outlier is intentionally NOT given a
      size — it must fail precheck rather than widen acceptance into the
      64/80/94/96/141 GB range that real impostors would land in.

Calibration source: prod executor_gpu.capacity samples (lium_db); see PR #1043
follow-up calibration query.

Pre-check policy:
    - Models present here -> VRAM window-checked (windows computed from size).
    - Models in KNOWN_UNRANGED -> passthrough with code='unranged'.
    - Models in neither -> raises UnsupportedGpuModelError.
"""

from __future__ import annotations

import re
from typing import Any

from services.const import GPU_MODEL_RATES
from services.gpu_reference_table import pick_reference

# Per-window bounds are nominal × [VRAM_FLOOR_RATIO, VRAM_CEIL_RATIO].
# See the module docstring for why 0.90 / 1.05 (NVML under-reporting + vendor drift).
# These ratios encode the libdmcompverify.so contract and must stay in sync with it.
VRAM_FLOOR_RATIO = 0.90
VRAM_CEIL_RATIO = 1.05

# --- Nominal VRAM sizes (canonical model -> [vram_mb, ...]) -------------------
# Annotations:
#   `observed: X` notes the prod NVML-reported value(s) we've seen for that
#   model (most-common first). Used to verify the computed window covers reality.
#   Multi-variant cards list one nominal size per real SKU (flagged `# multi-variant`).
GPU_VRAM_SIZES_MB: dict[str, list[int]] = {
    # Blackwell data-center
    "NVIDIA B300 SXM6 AC": [294912],  # 288 GB; observed: 275040
    "NVIDIA B200": [196608],  # 192 GB; observed: 183359 (49140 ~48GB outlier rejected)
    # Hopper data-center
    "NVIDIA H200": [144384],  # 141 GB; observed: 143771
    "NVIDIA H200 NVL": [144384],  # 141 GB; observed: 143771
    "NVIDIA H100 80GB HBM3": [81920],  # 80 GB; observed: 81559
    "NVIDIA H100 NVL": [96256],  # 94 GB; observed: 95830
    "NVIDIA H100 PCIe": [81920],  # 80 GB; observed: 81559
    "NVIDIA H800 80GB HBM3": [81920],  # 80 GB
    "NVIDIA H800 NVL": [96256],  # 94 GB
    "NVIDIA H800 PCIe": [81920],  # 80 GB
    # Blackwell consumer
    "NVIDIA GeForce RTX 5090": [32768],  # 32 GB; observed: 32607
    "NVIDIA GeForce RTX 5090 D": [32768],  # 32 GB; China SKU
    "NVIDIA GeForce RTX 5080": [16384],  # 16 GB
    "NVIDIA GeForce RTX 5070 Ti": [16384],  # 16 GB
    "NVIDIA GeForce RTX 5070": [12288],  # 12 GB
    "NVIDIA GeForce RTX 5060 Ti": [8192, 16384],  # 8/16 GB multi-variant
    "NVIDIA GeForce RTX 5060": [8192],  # 8 GB
    # Ada consumer
    "NVIDIA GeForce RTX 4090": [24576],  # 24 GB; observed: 24564 (99.6%), 23028 (0.4%)
    "NVIDIA GeForce RTX 4090 D": [24576],  # 24 GB
    "NVIDIA GeForce RTX 4080 SUPER": [16384],  # 16 GB
    "NVIDIA GeForce RTX 4080": [16384],  # 16 GB
    "NVIDIA GeForce RTX 4070 Ti SUPER": [16384],  # 16 GB
    "NVIDIA GeForce RTX 4070 Ti": [12288],  # 12 GB
    "NVIDIA GeForce RTX 4070 SUPER": [12288],  # 12 GB
    "NVIDIA GeForce RTX 4070": [12288],  # 12 GB
    "NVIDIA GeForce RTX 4060 Ti": [8192, 16384],  # 8/16 GB multi-variant
    "NVIDIA GeForce RTX 4060": [8192],  # 8 GB
    # Blackwell pro / Ada pro / Quadro-class
    "NVIDIA RTX PRO 2000 Blackwell": [16384],  # 16 GB; observed: 16311
    "NVIDIA RTX PRO 4000 Blackwell": [24576],  # 24 GB
    "NVIDIA RTX PRO 4500 Blackwell": [32768],  # 32 GB
    "NVIDIA RTX PRO 4500 Blackwell Server Edition": [32768],  # 32 GB
    "NVIDIA RTX PRO 5000 Blackwell": [49152, 73728],  # 48/72 GB multi-variant
    "NVIDIA RTX PRO 6000 Blackwell Server Edition": [98304],  # 96 GB; observed: 97887
    "NVIDIA RTX PRO 6000 Blackwell Workstation Edition": [98304],  # 96 GB; observed: 97887
    "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition": [98304],  # 96 GB
    "NVIDIA RTX PRO 6000D Blackwell Workstation Edition": [86016],  # 84 GB; China SKU, 448-bit bus
    "NVIDIA RTX 6000D": [86016],  # 84 GB; China SKU, 448-bit bus
    "NVIDIA RTX 4500 Ada Generation": [24576],  # 24 GB; observed: 23034
    "NVIDIA RTX 5000 Ada Generation": [32768],  # 32 GB
    "NVIDIA RTX 5880 Ada Generation": [49152],  # 48 GB
    "NVIDIA RTX 6000 Ada Generation": [49152],  # 48 GB; observed: 49140 (92%), 46068 (8%)
    # Lovelace data-center
    "NVIDIA L4": [24576],  # 24 GB; observed: 23034
    "NVIDIA L40S": [49152],  # 48 GB; observed: 46068 (91%), 49140 (9%)
    "NVIDIA L40": [49152],  # 48 GB; observed: 46068 (75%), 49140 (25%)
    # Ampere data-center
    "NVIDIA A100 80GB PCIe": [81920],  # 80 GB; observed: 81920
    "NVIDIA A100-SXM4-80GB": [81920],  # 80 GB; observed: 81920
    "NVIDIA A100-PCIE-40GB": [40960],  # 40 GB
    "NVIDIA A100-SXM4-40GB": [40960],  # 40 GB; observed: 40960
    "NVIDIA A800 80GB PCIe": [81920],  # 80 GB
    "NVIDIA A10 Tensor Core GPU": [24576],  # 24 GB
    # Only 8 GB is a factory SKU; 40/64/80 GB come from the community driver unlock.
    "NVIDIA CMP 170HX": [8192, 40960, 65536, 81920],  # 8/40/64/80 GB multi-variant
    # Ampere pro
    "NVIDIA RTX A6000": [49152],  # 48 GB; observed: 49140
    "NVIDIA RTX A5000": [24576],  # 24 GB; observed: 24564
    "NVIDIA RTX A4500": [20480],  # 20 GB
    "NVIDIA RTX A4000": [16384],  # 16 GB; observed: 16376 (71%), 15352 (29%)
    "NVIDIA RTX A2000": [6144, 12288],  # 6/12 GB multi-variant
    # Turing data-center / pro
    "NVIDIA T4 Tensor Core GPU": [16384],  # 16 GB
    "NVIDIA Tesla V100 Tensor Core GPU": [16384, 32768],  # 16/32 GB multi-variant
    "NVIDIA Quadro RTX 8000": [49152],  # 48 GB
    "NVIDIA Quadro RTX 6000": [24576],  # 24 GB
    "NVIDIA Quadro RTX 5000": [16384],  # 16 GB
    "NVIDIA TITAN V": [12288],  # 12 GB
    "NVIDIA TITAN RTX": [24576],  # 24 GB
    # Ampere consumer
    "NVIDIA GeForce RTX 3090 Ti": [24576],  # 24 GB
    "NVIDIA GeForce RTX 3090": [24576],  # 24 GB; observed: 24576
    "NVIDIA GeForce RTX 3080 Ti": [12288],  # 12 GB
    "NVIDIA GeForce RTX 3080": [10240, 12288],  # 10/12 GB multi-variant
    "NVIDIA GeForce RTX 3070 Ti": [8192],  # 8 GB; observed: 8192
    "NVIDIA GeForce RTX 3070": [8192],  # 8 GB
    "NVIDIA GeForce RTX 3060 Ti": [8192],  # 8 GB
    "NVIDIA GeForce RTX 3060": [8192, 12288],  # 8/12 GB multi-variant
    "NVIDIA GeForce RTX 3060 Laptop GPU": [6144],  # 6 GB
    "NVIDIA GeForce RTX 3050": [6144, 8192],  # 6/8 GB multi-variant
    # Turing consumer
    "NVIDIA GeForce RTX 2080 Ti": [11264],  # 11 GB
    "NVIDIA GeForce RTX 2080 SUPER": [8192],  # 8 GB
    "NVIDIA GeForce RTX 2070 SUPER": [8192],  # 8 GB
    "NVIDIA GeForce RTX 2060 SUPER": [8192],  # 8 GB
    "NVIDIA GeForce RTX 2060": [6144, 12288],  # 6/12 GB multi-variant
    "NVIDIA GeForce GTX 1660 Ti": [6144],  # 6 GB
    "NVIDIA GeForce GTX 1660 SUPER": [6144],  # 6 GB
    "NVIDIA GeForce GTX 1660": [6144],  # 6 GB
    # Pascal
    "NVIDIA Tesla P100": [12288, 16384],  # 12/16 GB multi-variant
    "NVIDIA Tesla P40": [24576],  # 24 GB
    "NVIDIA Quadro P4000": [8192],  # 8 GB
    "NVIDIA TITAN Xp": [12288],  # 12 GB
    "NVIDIA GeForce GTX 1080 Ti": [11264],  # 11 GB
    "NVIDIA GeForce GTX 1080": [8192],  # 8 GB
    "NVIDIA GeForce GTX 1070 Ti": [8192],  # 8 GB
    "NVIDIA GeForce GTX 1070": [8192],  # 8 GB
    "NVIDIA GeForce GTX 1060": [3072, 6144],  # 3/6 GB multi-variant (rare 5GB SKU not covered)
    # Maxwell
    "NVIDIA Tesla M40": [12288, 24576],  # 12/24 GB multi-variant
}
# `NVIDIA B300 SXM6 PC` (provider-observed on real hardware, 21 Sep 2026: memory.total 275040 MiB on all
# 8 GPUs — the AC row's observed total, inside the [0.90, 1.05] band for both names; not in NVIDIA's
# public chip list) takes the AC card's sizes. Derived, never a row of its own: a corrected AC size moves
# both names. The precheck fails closed on a reading outside the window.
GPU_VRAM_SIZES_MB["NVIDIA B300 SXM6 PC"] = list(GPU_VRAM_SIZES_MB["NVIDIA B300 SXM6 AC"])
# `NVIDIA GB300`: 288 GB HBM3e per GPU like the B300 (NVL72 trays), plus the DGX Station GB300 desktop, which
# ships with 252 GB HBM3e; no GB300 reading observed yet. Multi-variant.
GPU_VRAM_SIZES_MB["NVIDIA GB300"] = [258048, *GPU_VRAM_SIZES_MB["NVIDIA B300 SXM6 AC"]]
# DAH-5863: `NVIDIA GB10` (DGX Spark) has no memory of its own; its GPU uses the host's 128 GB, which the
# scrape reports as its capacity (machine_scrape read_gpu_memory_mb).
GPU_VRAM_SIZES_MB["NVIDIA GB10"] = [131072]
# `NVIDIA GB200` (DAH-6008): 192 GB HBM3e nominal per GPU like the B200 (~186 GB usable), so the B200 size; no reading yet.
GPU_VRAM_SIZES_MB["NVIDIA GB200"] = list(GPU_VRAM_SIZES_MB["NVIDIA B200"])

# --- Memory-modded cards (DAH-5508) -------------------------------------------
# Boards rebuilt with more memory than any factory SKU. The driver reports the base card's name, so
# classify_gpu_model names one from its VRAM reading: model -> (base card, nominal VRAM MB). Each is its own
# model with its own VRAM window, price, idle tier and rate; the base card is unchanged.
RTX_4090_48GB = "NVIDIA GeForce RTX 4090 48GB"
MODDED_VRAM_MODELS: dict[str, tuple[str, int]] = {
    RTX_4090_48GB: ("NVIDIA GeForce RTX 4090", 49152),  # 48 GB; observed: 49140
    "NVIDIA GeForce RTX 4080 32GB": ("NVIDIA GeForce RTX 4080", 32768),  # 32 GB
    "NVIDIA GeForce RTX 4080 SUPER 32GB": ("NVIDIA GeForce RTX 4080 SUPER", 32768),  # 32 GB
    "NVIDIA GeForce RTX 4090 D 48GB": ("NVIDIA GeForce RTX 4090 D", 49152),  # 48 GB
    "NVIDIA GeForce RTX 3080 20GB": ("NVIDIA GeForce RTX 3080", 20480),  # 20 GB
    "NVIDIA GeForce RTX 2080 Ti 22GB": ("NVIDIA GeForce RTX 2080 Ti", 22528),  # 22 GB
}
for _modded, (_base, _size_mb) in MODDED_VRAM_MODELS.items():
    GPU_VRAM_SIZES_MB[_modded] = [_size_mb]

# --- Intentionally unranged models (passthrough) -----------------------------
# Models that are in GPU_MODEL_RATES but for which we intentionally do not
# enforce a VRAM range (e.g., legacy data, awaiting spec confirmation).
# Pre-check returns None for these.
KNOWN_UNRANGED: set[str] = set()


# --- Normalization (CUDA deviceProp.name -> canonical key) -------------------
# Lookup table, NOT regex suffix-strip. CUDA can report names like
# "Tesla V100-SXM2-32GB" or "Tesla H100" that don't match GPU_MODEL_RATES
# keys directly. Add entries as new mismatches are observed in production
# logs. Unmapped names pass through unchanged (and will likely produce
# UnsupportedGpuModelError until added here).
NORMALIZATION_MAP: dict[str, str] = {
    # Tesla V100 boards ("Tesla V100-SXM2-32GB", ...): V100_BOARD_NAME_RE below
    # H100 — some driver/OS combos report without the "NVIDIA " prefix
    "Tesla H100 80GB HBM3": "NVIDIA H100 80GB HBM3",
    # 80 GB HBM2e H100 (PCI 10de:2336, board 900-21010) the driver names bare "NVIDIA H100": paid as the PCIe
    # card; a bigger SXM card under the PCIe name still passes gpu_model_truth and is not paid more (15 Nov)
    "NVIDIA H100": "NVIDIA H100 PCIe",
    # T4 / A10 — CUDA sometimes drops the "Tensor Core GPU" suffix
    "Tesla T4": "NVIDIA T4 Tensor Core GPU",
    "NVIDIA T4": "NVIDIA T4 Tensor Core GPU",
    "NVIDIA A10": "NVIDIA A10 Tensor Core GPU",
    # A10G is the AWS-only SKU of the A10 (GA102, 24 GB GDDR6; g5 instances report it as
    # "NVIDIA A10G"). Rentable as an A10; A10's rate is 0.0, so no incentive either way.
    "NVIDIA A10G": "NVIDIA A10 Tensor Core GPU",
    # Add observed CUDA names here as production logs surface them.
}


# Every V100 board the driver names "Tesla V100-<board>-<16|32>GB[-LS]": SXM2, SXM3 (DGX-2), PCIE, FHHL, DGXS (DGX
# Station). Listing boards one by one refused each one not listed yet (DGXS, 18 Nov); the VRAM range still judges the
# card. The V100S ("Tesla V100S-PCIE-32GB") is the same chip with higher clocks: listed and paid as a V100.
V100_BOARD_NAME_RE = re.compile(r"Tesla V100S?-[A-Z0-9]+-(16|32)GB(-LS)?")
V100 = "NVIDIA Tesla V100 Tensor Core GPU"
# Every other Tesla the driver names without the "NVIDIA " prefix, bare or with its board and size ("Tesla P40",
# "Tesla P100-PCIE-16GB", "Tesla M40 24GB"): its rate key is "NVIDIA Tesla <model>". A name whose key is not in
# GPU_MODEL_RATES passes through; the VRAM range still judges the card (ticket-1398, P100 refused 25 Nov).
TESLA_BOARD_NAME_RE = re.compile(r"Tesla ([A-Z]\d+)(?:-[A-Z0-9]+)?(?:[- ]\d+GB)?")
# The driver can put a board's memory size inside the name ("NVIDIA RTX PRO 5000 72GB Blackwell"): a size variant
# of a model with its own key is that model, and the VRAM range still judges the card.
MID_NAME_MEMORY_SIZE_RE = re.compile(r" \d+ ?GB(?= )")
# Or at its end ("NVIDIA GeForce GTX 1060 3GB", "NVIDIA RTX A2000 12GB"): that model too, but only for a size the model
# comes in. A size it does not (a memory mod) is no factory variant and keeps its own name.
END_NAME_MEMORY_SIZE_RE = re.compile(r"(.+) (\d+) ?GB")


def normalize_gpu_model(name: str | None) -> str:
    """Map a CUDA-reported GPU name to a canonical GPU_MODEL_RATES key.

    Returns:
        - "" if `name` is empty/None.
        - The mapped canonical name if `name.strip()` is in NORMALIZATION_MAP, names a V100 board, or names
          another Tesla whose "NVIDIA Tesla <model>" is a GPU_MODEL_RATES key, or is such a key without
          "NVIDIA ", or carries a memory size inside
          a GPU_MODEL_RATES key's name, or ends in a size that key's model comes in.
        - Otherwise `name.strip()` unchanged (caller decides what to do).
    """
    if not name:
        return ""
    stripped = name.strip()
    if V100_BOARD_NAME_RE.fullmatch(stripped):
        return V100
    if stripped in NORMALIZATION_MAP:
        return NORMALIZATION_MAP[stripped]
    tesla = TESLA_BOARD_NAME_RE.fullmatch(stripped)
    if tesla and f"NVIDIA Tesla {tesla.group(1)}" in GPU_MODEL_RATES:
        return f"NVIDIA Tesla {tesla.group(1)}"
    # an older workstation card is named without the "NVIDIA " prefix ("Quadro P4000")
    if f"NVIDIA {stripped}" in GPU_MODEL_RATES:
        return f"NVIDIA {stripped}"
    family = MID_NAME_MEMORY_SIZE_RE.sub("", stripped, count=1)
    if stripped not in GPU_MODEL_RATES and family in GPU_MODEL_RATES:
        return family
    sized = END_NAME_MEMORY_SIZE_RE.fullmatch(stripped)
    if (
        sized
        and stripped not in GPU_MODEL_RATES
        and sized.group(1) in GPU_MODEL_RATES
        and int(sized.group(2)) * 1024 in GPU_VRAM_SIZES_MB.get(sized.group(1), ())
    ):
        return sized.group(1)
    return stripped


RTX_4090 = "NVIDIA GeForce RTX 4090"
H100_SXM = "NVIDIA H100 80GB HBM3"
H100_PCIE = "NVIDIA H100 PCIe"


def is_sxm_on_pcie_adapter(specs: dict[str, Any]) -> bool:
    """DAH-5677 (Rustam): H100 SXM modules on SXM-to-PCIe adapter boards, listed and paid as H100 PCIe.

    The driver names them "H100 80GB HBM3" like an HGX board, but there is no NVLink: the scrape reads
    `interconnect.nvlink` False with no NVLink pair at all (`nvlink_pairs` 0: an HGX board with only some pairs
    down keeps its name; None on one GPU or an old executor, never this).
    No signal tells such a build from an HGX board whose fabric is down; only this one node was ever
    caught, so both are listed as what renters get, a PCIe card with no NVLink.
    """
    interconnect = specs.get("interconnect")
    if not (
        isinstance(interconnect, dict) and interconnect.get("nvlink") is False and interconnect.get("nvlink_pairs") == 0
    ):
        return False
    details = (specs.get("gpu") or {}).get("details") or []
    return {normalize_gpu_model(gpu.get("name")) for gpu in details if isinstance(gpu, dict)} == {H100_SXM}


def list_sxm_on_pcie_adapter_as_pcie(specs: dict[str, Any], gpu_details: list[Any]) -> list[Any]:
    """gpu_details (already canonical) with the adapter build's name set to H100 PCIe, else unchanged."""
    if not is_sxm_on_pcie_adapter(specs):
        return gpu_details
    return [{**gpu, "name": H100_PCIE} if isinstance(gpu, dict) and gpu.get("name") else gpu for gpu in gpu_details]


def classify_gpu_model(name: str | None, capacity_mb: int | float | None) -> str:
    """normalize_gpu_model, plus the memory-modded models (MODDED_VRAM_MODELS; DAH-5508).

    A base card whose VRAM is in a modded model's window is that model. No driver reports a modded
    name itself, so a card that does is treated as its base card: only its VRAM makes it the modded
    model. Every other card is normalize_gpu_model.
    """
    canonical = name_reported_by_driver(normalize_gpu_model(name))
    if isinstance(capacity_mb, (int, float)):
        for model, (base, size_mb) in MODDED_VRAM_MODELS.items():
            low, high = vram_window_for_size(size_mb)
            if base == canonical and low <= capacity_mb <= high:
                return model
    return canonical


def name_reported_by_driver(model: str) -> str:
    """The name the driver reports for `model`: a modded model's base card, else the model itself. The
    native verifier keys its challenge on the driver's name, so machine_info must carry this one."""
    return MODDED_VRAM_MODELS.get(model, (model, 0))[0]


def vram_window_for_size(nominal_mb: int) -> tuple[int, int]:
    """Compute the (vram_mb_min, vram_mb_max) acceptance window for one nominal size.

    Bounds are nominal × [VRAM_FLOOR_RATIO, VRAM_CEIL_RATIO], rounded to int. This
    is the single place min/max VRAM is derived; the table stores only the size.
    """
    return (round(nominal_mb * VRAM_FLOOR_RATIO), round(nominal_mb * VRAM_CEIL_RATIO))


def reference_gpu_model(name: str | None, vram_mb: int | None) -> str | None:
    """The known model whose tables (rate, base, caps, price anchor) a card is scored by (DAH-5088).

    A known name is its own reference. An unknown NVIDIA name gets the model
    services.gpu_reference_table picks for its reported VRAM, the same one lium-platform lists it
    as; None otherwise. The name is self-reported, so an unknown name never earns more than the
    cheapest honest card of that VRAM.
    """
    canonical = normalize_gpu_model(name)
    if canonical in GPU_MODEL_RATES:
        return canonical
    if not canonical.startswith("NVIDIA "):
        return None
    return pick_reference(vram_mb)


def matmul_probe_vram_mb(model: str | None, reported_vram_mb: int | None = None) -> int | None:
    """VRAM (MB) to size the all-cards work-proof from — registry-derived and floored to usable.

    Normalizes the CUDA-reported name, takes the SMALLEST nominal size for a multi-variant model
    (e.g. RTX 3060 8/12 GB -> 8192), then applies VRAM_FLOOR_RATIO (0.90) — the same floor
    GpuVramPrecheck uses. NVML `.total` is physical VRAM minus vendor/ECC/driver-reserved regions,
    observed up to ~6.7% below the marketing nominal (e.g. B200 reports 183359 on a 192 GB card,
    L40S 46068 on 48 GB); sizing the matmul from the raw nominal would ask an honest B200/B300/L40S
    to allocate past its usable VRAM and OOM (DAH-2671). The floor is registry-derived, NOT host
    self-report, so a spoofing host still cannot shrink its own challenge. An unknown model scored as a
    reference model (DAH-5088) has no registry size, so it is sized from `reported_vram_mb`, floored the
    same way. Returns None for other unknown models — the caller then skips rather than guessing.
    A memory-modded card arrives under its base card's raw name; its reading names it (classify_gpu_model), so
    every card of a host claiming 48 GB 4090s gets a 48 GB-sized challenge, not a factory 24 GB one.
    """
    canonical = classify_gpu_model(model, reported_vram_mb) if reported_vram_mb else normalize_gpu_model(model)
    sizes = GPU_VRAM_SIZES_MB.get(canonical)
    if not sizes:
        if reported_vram_mb and reference_gpu_model(canonical, reported_vram_mb):
            return round(reported_vram_mb * VRAM_FLOOR_RATIO)
        return None
    return round(min(sizes) * VRAM_FLOOR_RATIO)


# Seconds one wave of the all-cards work-proof took per GB of its sized VRAM (matmul_probe_vram_mb) in the slowest
# honest pass seen, per canonical model (source on the ticket): the work is sized from VRAM and runs at the card's FP64
# rate, so it differs ~40x by model. Keyed by the normalize_gpu_model name; a model not listed keeps the fixed bound
# (matrix_validation_service.allcards_wall_clock_seconds).
MATMUL_PROOF_SECONDS_PER_GB: dict[str, float] = {
    "NVIDIA GeForce RTX 5090": 1.264,
    "NVIDIA GeForce RTX 3090": 3.805,
    "NVIDIA B300 SXM6 AC": 0.346,
    "NVIDIA GeForce GTX 1660 Ti": 6.268,
    "NVIDIA GeForce GTX 1080": 9.25,
    "NVIDIA GeForce RTX 4090": 2.19,
    "NVIDIA H100 80GB HBM3": 0.594,
    "NVIDIA L40S": 1.02,
    "NVIDIA GeForce RTX 5060 Ti": 4.924,
    "NVIDIA GeForce RTX 3080": 3.657,
    "NVIDIA H200": 0.29,
    "NVIDIA L40": 1.183,
    "NVIDIA GB300": 0.459,
    "NVIDIA RTX PRO 6000 Blackwell Server Edition": 0.858,
    "NVIDIA RTX A4000": 4.566,
    "NVIDIA B200": 0.378,
    "NVIDIA RTX A6000": 2.7,
    "NVIDIA RTX PRO 6000 Blackwell Workstation Edition": 0.84,
    "NVIDIA RTX 6000 Ada Generation": 1.44,
    "NVIDIA Tesla V100 Tensor Core GPU": 2.653,
    "NVIDIA GeForce RTX 5080": 1.114,
    "NVIDIA GeForce RTX 3060": 5.155,
    "NVIDIA A100-SXM4-80GB": 0.774,
    "NVIDIA GeForce RTX 4060 Ti": 3.257,
    "NVIDIA CMP 170HX": 3.793,
    "NVIDIA GeForce RTX 4070 Ti SUPER": 2.267,
    "NVIDIA GeForce RTX 4080 SUPER": 1.49,
    "NVIDIA RTX PRO 2000 Blackwell": 1.226,
}
# the PC name is an alias of the AC card, as in GPU_VRAM_SIZES_MB
MATMUL_PROOF_SECONDS_PER_GB["NVIDIA B300 SXM6 PC"] = MATMUL_PROOF_SECONDS_PER_GB["NVIDIA B300 SXM6 AC"]


def matmul_proof_seconds_per_gb(model: str | None) -> float | None:
    """The calibrated seconds per GB per wave of the all-cards work-proof for this model, or None if uncalibrated."""
    return MATMUL_PROOF_SECONDS_PER_GB.get(normalize_gpu_model(model))


# DAH-5863: GPUs with no memory of their own that use the host RAM (UNIFIED_MEMORY_GPU_NAMES in the scrape)
UNIFIED_MEMORY_GPU_MODELS = frozenset({"NVIDIA GB10"})
# shortcut: a fixed share of the host RAM leaves room for the OS, docker and page cache; measure on a real GB10
UNIFIED_MEMORY_MATMUL_SHARE = 0.75


def matmul_memory_mb(model: str | None, capacity_mb: int | float | None) -> int | float | None:
    """The memory (MB) a matmul is sized from: the card's capacity, or on a unified-memory card the matmul share
    of it, since the host fills the rest of that memory."""
    if capacity_mb and normalize_gpu_model(model) in UNIFIED_MEMORY_GPU_MODELS:
        return int(capacity_mb * UNIFIED_MEMORY_MATMUL_SHARE)
    return capacity_mb


def get_expected_vram_windows(canonical_model: str) -> list[tuple[int, int]] | None:
    """Return the list of (vram_mb_min, vram_mb_max) windows for `canonical_model`.

    Windows are computed from the model's nominal VRAM size(s) via
    `vram_window_for_size`. Returns None if the model is unknown. A reading passes
    the pre-check if it falls within ANY returned window.
    """
    sizes = GPU_VRAM_SIZES_MB.get(canonical_model)
    if sizes is None:
        return None
    return [vram_window_for_size(size_mb) for size_mb in sizes]
