"""Shadow log of the speed the capability matmul measured, next to the GPU model the node reports.

The GPU model is a name the node reports about itself. This module writes one line per validation
that ran the matmul, with the reported model and what the run measured, so measured speed can be
read per reported model across the fleet. It is a log only: nothing reads it back, and no verdict,
score or published spec depends on it. The differential line (MATMUL_DIFFERENTIAL_SHADOW) is the
same: a second, smaller run whose time is subtracted from the first, logged for calibration only.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from core.utils import _m, get_extra_info
from services.matrix_validation_service import ELAPSED_SOURCE_VALIDATOR

if TYPE_CHECKING:
    from services.matrix_validation_service import ValidationResult

logger = logging.getLogger(__name__)

MATMUL_SPEED_SHADOW_EVENT = "MATMUL_SPEED_SHADOW"
# The same challenge run twice at two sizes, timed on the validator's clock (DAH design ticket).
MATMUL_DIFFERENTIAL_SHADOW_EVENT = "MATMUL_DIFFERENTIAL_SHADOW"

# The capability run does not select a device, so CUDA's default device runs it: index 0.
MATMUL_MEASURED_DEVICE_INDEX = 0

# Strings from the node are cut to this length before they are logged.
_TEXT_MAX_CHARS = 128


def _number(value: Any) -> float | int | None:
    """A finite, non-negative number, else None. The metrics are the node's when unsealed."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return value


def _text(value: Any) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    return value[:_TEXT_MAX_CHARS]


@dataclass(frozen=True)
class ReportedGpu:
    """The GPU model and count the node reports about itself; None when it did not say."""

    model: str | None = None
    count: int | None = None


def _reported_gpu(machine_spec: Any) -> ReportedGpu:
    gpu = machine_spec.get("gpu") if isinstance(machine_spec, dict) else None
    if not isinstance(gpu, dict):
        return ReportedGpu()
    count = gpu.get("count")
    count = count if isinstance(count, int) and not isinstance(count, bool) else None
    details = gpu.get("details")
    first = details[0] if isinstance(details, list) and details else None
    name = first.get("name") if isinstance(first, dict) else None
    return ReportedGpu(model=_text(name), count=count)


def computed_matmul_tflops(dim_n: Any, dim_k: Any, elapsed_seconds: Any) -> float | None:
    """Throughput computed on the validator from the challenge size and the elapsed time.

    It counts one (dim_n x dim_k) by (dim_k x dim_n) product, 2 * dim_n^2 * dim_k operations, over
    the whole elapsed time. That time also holds the SSH round trip, process start, allocation and
    the node's own benchmark, so the figure is far below the card's real throughput. It is a rough
    lower bound to compare runs of the same size, not a benchmark.
    """
    n, k, elapsed = _number(dim_n), _number(dim_k), _number(elapsed_seconds)
    if not n or not k or not elapsed:
        return None
    return round(2.0 * n * n * k / elapsed / 1e12, 4)


@dataclass(frozen=True)
class MatmulSpeedRecord:
    """The fields of one speed line. A value the run did not give is None."""

    reported_gpu_model: str | None
    reported_gpu_count: int | None
    device_index: int
    transport: str
    success: bool
    timed_out: bool
    # True: the node_* metrics came out of the authenticated sealed blob. False: they are the
    # executor's plaintext, which its own wrapper can edit. None: no answer was judged.
    sealed: bool | None
    # None when the run carried no elapsed time; the computed figure is then None too.
    elapsed_seconds: float | None
    elapsed_source: str | None
    dim_n: float | int | None
    dim_k: float | int | None
    # Reported by the node's verifier library (sealed or not, see `sealed`).
    node_metrics_present: bool
    node_fp32_tflops: float | int | None
    node_fp32_median_tflops: float | int | None
    node_fp32_cov_pct: float | int | None
    node_benchmark_n: float | int | None
    node_device_name: str | None
    node_compute_capability: str | None
    node_sm_count: float | int | None
    node_clock_mhz: float | int | None
    node_vram_gb: float | int | None
    # Computed here, not reported by the node; only for a run that answered correctly.
    computed_matmul_tflops: float | None


def build_matmul_speed_record(
    machine_spec: Any, result: ValidationResult, *, transport: str
) -> MatmulSpeedRecord:
    """The speed line of one run. A value the run did not give is None."""
    reported = _reported_gpu(machine_spec)
    metrics = result.metrics if isinstance(result.metrics, dict) else {}
    dim_n, dim_k = _number(result.dim_n), _number(result.dim_k)
    elapsed = _number(result.elapsed_seconds)
    return MatmulSpeedRecord(
        reported_gpu_model=reported.model,
        reported_gpu_count=reported.count,
        device_index=MATMUL_MEASURED_DEVICE_INDEX,
        transport=transport,
        success=bool(result.success),
        timed_out=bool(result.timed_out),
        sealed=result.sealed,
        elapsed_seconds=round(elapsed, 3) if elapsed is not None else None,
        elapsed_source=result.elapsed_source if elapsed is not None else None,
        dim_n=dim_n,
        dim_k=dim_k,
        node_metrics_present=bool(metrics),
        node_fp32_tflops=_number(metrics.get("fp32_tflops")),
        node_fp32_median_tflops=_number(metrics.get("fp32_median_tflops")),
        node_fp32_cov_pct=_number(metrics.get("fp32_cov_pct")),
        node_benchmark_n=_number(metrics.get("n")),
        node_device_name=_text(metrics.get("device")),
        node_compute_capability=_text(metrics.get("cc")),
        node_sm_count=_number(metrics.get("sm_count")),
        node_clock_mhz=_number(metrics.get("clock_mhz")),
        node_vram_gb=_number(metrics.get("vram_gb")),
        computed_matmul_tflops=(
            computed_matmul_tflops(dim_n, dim_k, elapsed) if result.success else None
        ),
    )


def _ops(result: Any) -> float | None:
    n, k = _number(getattr(result, "dim_n", None)), _number(getattr(result, "dim_k", None))
    return 2.0 * n * n * k if n and k else None


def differential_matmul_tflops(full: Any, small: Any) -> float | None:
    """(ops of the full run - ops of the small run) / (its time - the small run's time), in TFLOPS.

    Both runs pay the same SSH round trip, process start and setup, so the difference cancels most
    of that and leaves the work the extra size cost, timed on the validator's clock. None unless both
    runs answered correctly on the validator's clock and the full run is the bigger and slower one.
    """
    if not (getattr(full, "success", False) and getattr(small, "success", False)):
        return None
    if any(getattr(r, "elapsed_source", None) != ELAPSED_SOURCE_VALIDATOR for r in (full, small)):
        return None
    full_ops, small_ops = _ops(full), _ops(small)
    full_t, small_t = _number(full.elapsed_seconds), _number(small.elapsed_seconds)
    if full_ops is None or small_ops is None or full_t is None or small_t is None:
        return None
    if full_ops <= small_ops or full_t <= small_t:
        return None
    return round((full_ops - small_ops) / (full_t - small_t) / 1e12, 4)


async def log_matmul_differential(
    machine_spec: Any,
    full: ValidationResult,
    run_small: Callable[[], Awaitable[ValidationResult]],
    *,
    default_extra: dict | None = None,
) -> None:
    """Run the challenge again at a smaller size and log the differential figure. A log only: it
    never raises (except a cancel) and nothing reads the line back for a verdict."""
    try:
        small = await run_small()
        reported = _reported_gpu(machine_spec)
        record = {
            "reported_gpu_model": reported.model,
            "reported_gpu_count": reported.count,
            "full_dim_n": _number(full.dim_n),
            "full_dim_k": _number(full.dim_k),
            "full_elapsed_seconds": _number(full.elapsed_seconds),
            "small_dim_n": _number(small.dim_n),
            "small_dim_k": _number(small.dim_k),
            "small_elapsed_seconds": _number(small.elapsed_seconds),
            "small_success": bool(small.success),
            "small_sealed": small.sealed,
            "differential_tflops": differential_matmul_tflops(full, small),
        }
        logger.info(
            _m(MATMUL_DIFFERENTIAL_SHADOW_EVENT, extra=get_extra_info({**(default_extra or {}), **record}))
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - a log line must not fail a validation
        logger.warning("%s not written: %s", MATMUL_DIFFERENTIAL_SHADOW_EVENT, exc)


def log_matmul_speed(
    machine_spec: Any,
    result: ValidationResult | None,
    *,
    transport: str,
    default_extra: dict | None = None,
) -> None:
    """Write the speed line for one matmul run. Never raises and never changes the result."""
    if result is None:
        return
    try:
        record = build_matmul_speed_record(machine_spec, result, transport=transport)
        logger.info(
            _m(MATMUL_SPEED_SHADOW_EVENT, extra=get_extra_info({**(default_extra or {}), **asdict(record)}))
        )
    except Exception as exc:  # noqa: BLE001 - a log line must not fail a validation
        logger.warning("%s not written: %s", MATMUL_SPEED_SHADOW_EVENT, exc)
