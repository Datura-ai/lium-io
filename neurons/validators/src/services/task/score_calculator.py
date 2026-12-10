"""Score calculation logic for executor validation.

This module contains the business logic for calculating actual and job scores
based on executor checks and rental state.
"""

from dataclasses import dataclass

from core.config import settings, shared_client
from services.executor_image_policy import ImageVerdict
from services.gpu_spec_table import normalize_gpu_model, reference_gpu_model
from services.task.pipeline import Context


@dataclass(frozen=True)
class ScoreInputs:
    image_refused: bool
    price_per_gpu: float | None
    price_limit: float | None
    tdx_refused: bool
    cpu_truth_passed: bool
    spec_floor_passed: bool
    provider_side_load_passed: bool
    rented_pod_resources_passed: bool
    rented_throughput_passed: bool
    rented_throughput_not_run: bool
    rented_throughput_slow_detail: str | None
    gpu_attestation_identity_passed: bool
    cc_vbios_passed: bool
    hardware_identity_passed: bool
    kernel_gpu_view_passed: bool
    gpu_kernel_count_passed: bool
    gpu_kernel_unattachable: bool
    gpu_model_passed: bool
    node_account_passed: bool
    required_ema_missing: bool
    rented: bool


def zero_score_gate_failed(ctx: Context) -> bool:
    """What the run read before it stopped has already zeroed this cycle's score, whatever the checks after it find.

    The same calculate_scores the score check runs, so no zero-score branch is left out. A VerifyX speed not on
    record is no failure here: the stop may have cut the sample off, or the node is too new to have one (review at
    ea74f37); a measured speed below the floor already failed VerifyXCheck itself."""
    return calculate_scores(ctx, ctx.rented, verifyx_ema_required=False)[0] <= 0


def _tdx_gate_failed(ctx: Context) -> bool:
    # GPU attestation is observe-only: tdx_attestation_passed also drops on a verified-bad GPU verdict
    tdx_passed = ctx.tdx_attestation_passed or ctx.gpu_attestation_passed is False
    return bool(settings.ENABLE_TCB_ENFORCEMENT and ctx.executor.tdx_quote and not tdx_passed)


def calculate_scores(
    ctx: Context,
    rented: bool = False,
    verifyx_ema_required: bool = True,
) -> tuple[float, float, str]:
    """Calculate actual and job scores for an executor validation.

    Args:
        ctx: pipeline context
        rented: Whether the executor is currently rented

    Returns:
        Tuple of (actual_score, job_score, warning_message)
        - actual_score: Score used for validator rewards
        - job_score: Score reported in logs (1.0 for rented machines)
        - warning_message: Empty string or warning message with leading " WARNING: "
    """
    gpu_model = ctx.state.gpu_model or ""
    gpu_details = getattr(ctx.state, "gpu_details", None) or []
    capacity_mb = gpu_details[0].get("capacity") if gpu_details else None
    price_limit = gpu_price_limit(gpu_model, capacity_mb, shared_client.config.machine_prices.get(gpu_model, 0),
                                  shared_client.config.machine_max_price_rate)
    image = getattr(ctx.state, "executor_image_report", None)
    ema = ((ctx.state.specs or {}).get("network") or {}).get("ema_verifyx_download_speed")
    return scores_from_inputs(ScoreInputs(
        image_refused=bool(image and executor_image_refused(image.status, image.rented_when_read)),
        price_per_gpu=ctx.executor.price_per_gpu, price_limit=price_limit, tdx_refused=_tdx_gate_failed(ctx),
        cpu_truth_passed=ctx.cpu_truth_passed,
        spec_floor_passed=ctx.spec_floor_passed,
        provider_side_load_passed=ctx.provider_side_load_passed,
        rented_pod_resources_passed=ctx.rented_pod_resources_passed,
        rented_throughput_passed=ctx.rented_throughput_passed,
        rented_throughput_not_run=ctx.rented_throughput_not_run,
        rented_throughput_slow_detail=ctx.rented_throughput_slow_detail,
        gpu_attestation_identity_passed=ctx.gpu_attestation_identity_passed,
        cc_vbios_passed=ctx.cc_vbios_passed,
        hardware_identity_passed=ctx.hardware_identity_passed,
        kernel_gpu_view_passed=ctx.kernel_gpu_view_passed,
        gpu_kernel_count_passed=ctx.gpu_kernel_count_passed,
        gpu_kernel_unattachable=ctx.gpu_kernel_unattachable,
        gpu_model_passed=ctx.gpu_model_passed,
        node_account_passed=ctx.node_account_passed,
        required_ema_missing=verifyx_ema_required and not rented and ema is None, rented=rented,
    ))


def executor_image_refused(status: ImageVerdict, rented_when_read: bool) -> bool:
    return status is ImageVerdict.UNOFFICIAL or (status is ImageVerdict.OUTDATED and not rented_when_read)


def gpu_price_limit(model: str, capacity_mb: int | None, base_price: float, max_price_rate: float) -> float | None:
    # A reference model supplies a floor, never a ceiling on the unknown card's price.
    if reference_gpu_model(model, capacity_mb) not in (None, normalize_gpu_model(model)):
        return None
    return base_price * max_price_rate


def scores_from_inputs(facts: ScoreInputs) -> tuple[float, float, str]:
    # Evaluate the ordered gates for a run that reached scoring, using only its observed policy and inputs.
    warning_messages = []
    job_score = 1.0
    actual_score = 1.0
    if facts.image_refused:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append("Required executor image is outdated")
    if facts.price_per_gpu and facts.price_limit is not None and facts.price_per_gpu > facts.price_limit:
        actual_score = 0.0
        warning_messages.append(f"GPU price exceeds the limit. limit: {facts.price_limit}, actual: {facts.price_per_gpu}")

    # Minimal-G5 CVM attestation gate: a CVM-flagged executor (it presented a TDX
    # quote) whose TDX attestation did not pass earns nothing while TCB enforcement is
    # on. Non-CVM executors (no quote) are untouched — omitted-quote bypass by a
    # known CVM is rejected upstream by the attestation ratchet. GPU attestation is
    # observe-only: tdx_attestation_passed also drops on a verified-bad GPU verdict
    # (only verified beside a TDX digest, so False implies one), and that alone must not zero the score.
    if facts.tdx_refused:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append("CVM attestation not passed (TDX attestation required)")

    # CPU-truth gate: the advertised CPU(s) count is contradicted by the kernel-present
    # population. CpuTruthCheck is non-fatal and runs before this, so passed=False alone would
    # not survive — only this gate actually zeroes the score. Shadow leaves the flag True.
    if not facts.cpu_truth_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append("Advertised CPU cores exceed the host's physical cores")

    if not facts.spec_floor_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append("Reported specs below the hardware floor")

    # Provider-side load gate (DAH-2734): the host burns CPU or disk outside Lium's containers
    # while it sells that capacity — the CPU/disk twin of the foreign-GPU gate. Same mechanics
    # as the CPU-truth gate above: the check is non-fatal, so only this line zeroes the score,
    # and shadow leaves the flag True.
    if not facts.provider_side_load_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append("Provider-side workload consumes the machine's CPU or disk")

    # Rented-pod resources gate (DAH-4564): same mechanics as the CPU-truth gate above.
    if not facts.rented_pod_resources_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append("Host pinned or throttled a rented pod below its deployed CPUs")

    # Rented throughput gate: same mechanics.
    if not facts.rented_throughput_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append(
            "Rented throughput reading could not run in several cycles in a row"
            if facts.rented_throughput_not_run
            # the portal matches the prefix; the detail after it names the side and its values
            else "A rented pod gets far too little network or disk throughput"
            + (f" ({facts.rented_throughput_slow_detail})" if facts.rented_throughput_slow_detail else "")
        )

    # GPU identity gate (DAH-4551): non-fatal on a live rental, so only this line zeroes the
    # score there; shadow leaves the flag True.
    if not facts.gpu_attestation_identity_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append("GPU identity changed or could not be verified against the card")

    # CC VBIOS gate (DAH-5329): same mechanics; shadow leaves the flag True.
    if not facts.cc_vbios_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append("GPU VBIOS is below NVIDIA's minimum for multi-GPU Confidential Computing")

    # Host hardware identity gate (DAH-4547): non-fatal on a live rental, so only this line zeroes it.
    if not facts.hardware_identity_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append("Host hardware identity does not match the hardware")

    # Kernel GPU view gate: BannedProviderCheck is non-fatal on a live rental, so only this
    # line zeroes the score there.
    if not facts.kernel_gpu_view_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append("Kernel GPU list was overlaid and could not be trusted")
    # Kernel GPU-count gate (DAH-4982): same mechanics as the CPU-truth gate above.
    if not facts.gpu_kernel_count_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append(
            "A reported GPU cannot be attached to a container"
            if facts.gpu_kernel_unattachable
            else "The kernel lists fewer GPUs than the node reports"
        )

    # GPU model gate (DAH-6241): same mechanics; the renter's pod keeps running, the provider is not paid.
    if not facts.gpu_model_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append("A GPU is not the model the node reports")

    # Node account gate (DAH-6539): a rented node on another account's machine scores 0; its renter's pod runs on and
    # is billed as usual.
    if not facts.node_account_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append("The node is not on the machine its account registered")

    # EMA verifyx download speed check — threshold enforced upstream in VerifyXCheck
    if facts.required_ema_missing:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append(
            "EMA verifyx download speed unavailable (probe failed or never measured)"
        )

    return _format_return(actual_score, job_score, warning_messages, facts.rented)


def _format_return(
    actual_score: float,
    job_score: float,
    warning_messages: list[str],
    rented: bool,
) -> tuple[float, float, str]:
    """Format the return values for score calculation."""
    # Rented machines always report job_score=1.0
    final_job_score = 1.0 if rented else job_score

    warning_text = ""
    if warning_messages:
        warning_text = " WARNING: " + " | ".join(warning_messages)

    return actual_score, final_job_score, warning_text
