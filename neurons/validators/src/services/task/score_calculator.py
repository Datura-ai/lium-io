"""Score calculation logic for executor validation.

This module contains the business logic for calculating actual and job scores
based on executor checks and rental state.
"""

from typing import Tuple

from core.config import settings, shared_client
from services.executor_image_policy import ImageVerdict
from services.gpu_spec_table import normalize_gpu_model, reference_gpu_model
from services.task.pipeline import Context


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
) -> Tuple[float, float, str]:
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
    price_per_gpu = ctx.executor.price_per_gpu

    warning_messages = []
    job_score = 1.0
    actual_score = 1.0

    # Executor image (DAH-2701, DAH-6845): an unofficial build scores 0; an outdated one scores 0 only when the node was
    # free when its image was read, so a rented node on an old image keeps its score and rental, a rental ending later
    # in the cycle included, and leaves the rent list on the next cycle that reads it free
    image_report = getattr(ctx.state, "executor_image_report", None)
    if image_report and (
        image_report.status is ImageVerdict.UNOFFICIAL
        or (image_report.status is ImageVerdict.OUTDATED and not image_report.rented_when_read)
    ):
        actual_score = 0.0
        job_score = 0.0
        # an UNOFFICIAL verdict with no digest read is an unread image, not a mismatch (executor_image_policy)
        unread = image_report.status is ImageVerdict.UNOFFICIAL and image_report.observed_digest is None
        warning_messages.append(
            "Executor image could not be verified" if unread else "Required executor image is outdated"
        )

    # Machine price check
    # DAH-5088: no cap for an unknown model priced like a reference (the backend's worker skips it too): the
    # cheapest same-memory model is a payout floor, not a fair price; the soft limit still gates its idle pay
    gpu_details = getattr(ctx.state, "gpu_details", None) or []
    capacity_mb = gpu_details[0].get("capacity") if gpu_details else None
    referenced = reference_gpu_model(gpu_model, capacity_mb) not in (None, normalize_gpu_model(gpu_model))
    base_price = shared_client.config.machine_prices.get(gpu_model, 0)
    max_price_rate = shared_client.config.machine_max_price_rate
    if price_per_gpu and not referenced and price_per_gpu > base_price * max_price_rate:
        actual_score = 0.0
        warning_messages.append(
            f"GPU price exceeds the limit. limit: {base_price * max_price_rate}, actual: {price_per_gpu}"
        )

    # Minimal-G5 CVM attestation gate: a CVM-flagged executor (it presented a TDX
    # quote) whose TDX attestation did not pass earns nothing while TCB enforcement is
    # on. Non-CVM executors (no quote) are untouched — omitted-quote bypass by a
    # known CVM is rejected upstream by the attestation ratchet. GPU attestation is
    # observe-only: tdx_attestation_passed also drops on a verified-bad GPU verdict
    # (only verified beside a TDX digest, so False implies one), and that alone must not zero the score.
    if _tdx_gate_failed(ctx):
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append("CVM attestation not passed (TDX attestation required)")

    # CPU-truth gate: the advertised CPU(s) count is contradicted by the kernel-present
    # population. CpuTruthCheck is non-fatal and runs before this, so passed=False alone would
    # not survive — only this gate actually zeroes the score. Shadow leaves the flag True.
    if not ctx.cpu_truth_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append("Advertised CPU cores exceed the host's physical cores")

    if not ctx.spec_floor_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append("Reported specs below the hardware floor")

    # Provider-side load gate (DAH-2734): the host burns CPU or disk outside Lium's containers
    # while it sells that capacity — the CPU/disk twin of the foreign-GPU gate. Same mechanics
    # as the CPU-truth gate above: the check is non-fatal, so only this line zeroes the score,
    # and shadow leaves the flag True.
    if not ctx.provider_side_load_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append("Provider-side workload consumes the machine's CPU or disk")

    # Rented-pod resources gate (DAH-4564): same mechanics as the CPU-truth gate above.
    if not ctx.rented_pod_resources_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append(
            "Host memory outside Lium containers exceeds what the rented pods' limits leave"
            if ctx.rented_pod_host_ram_taken
            else "Host pinned or throttled a rented pod below its deployed CPUs"
        )

    # Rented throughput gate: same mechanics.
    if not ctx.rented_throughput_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append(
            "A rented pod has no outbound internet"
            if ctx.rented_outbound_failed
            else "Rented throughput reading could not run in several cycles in a row"
            if ctx.rented_throughput_not_run
            # the portal matches the prefix; the detail after it names the side and its values
            else "A rented pod gets far too little network or disk throughput"
            + (f" ({ctx.rented_throughput_slow_detail})" if ctx.rented_throughput_slow_detail else "")
        )

    # GPU identity gate (DAH-4551): non-fatal on a live rental, so only this line zeroes the
    # score there; shadow leaves the flag True.
    if not ctx.gpu_attestation_identity_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append("GPU identity changed or could not be verified against the card")

    # CC VBIOS gate (DAH-5329): same mechanics; shadow leaves the flag True.
    if not ctx.cc_vbios_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append("GPU VBIOS is below NVIDIA's minimum for multi-GPU Confidential Computing")

    # Host hardware identity gate (DAH-4547): non-fatal on a live rental, so only this line zeroes it.
    if not ctx.hardware_identity_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append(
            "Kernel GPU list could not be read (/proc/driver/nvidia/gpus)"
            if ctx.kernel_gpu_uuids_missing
            else "Host hardware identity does not match the hardware"
        )

    # Kernel GPU view gate: BannedProviderCheck is non-fatal on a live rental, so only this
    # line zeroes the score there.
    if not ctx.kernel_gpu_view_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append("Kernel GPU list was overlaid and could not be trusted")
    # Kernel GPU-count gate (DAH-4982): same mechanics as the CPU-truth gate above.
    if not ctx.gpu_kernel_count_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append(
            "A reported GPU cannot be attached to a container"
            if ctx.gpu_kernel_unattachable
            else "The kernel lists fewer GPUs than the node reports"
        )

    # GPU model gate (DAH-6241): same mechanics; the renter's pod keeps running, the provider is not paid.
    if not ctx.gpu_model_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append("A GPU is not the model the node reports")

    # Node account gate (DAH-6539): a rented node on another account's machine scores 0; its renter's pod runs on and
    # is billed as usual.
    if not ctx.node_account_passed:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append("The node is not on the machine its account registered")

    # EMA verifyx download speed check — threshold enforced upstream in VerifyXCheck
    ema_verifyx_download = ((ctx.state.specs or {}).get("network") or {}).get(
        "ema_verifyx_download_speed"
    )
    if verifyx_ema_required and not rented and ema_verifyx_download is None:
        actual_score = 0.0
        job_score = 0.0
        warning_messages.append(
            "EMA verifyx download speed unavailable (probe failed or never measured)"
        )

    return _format_return(actual_score, job_score, warning_messages, rented)


def _format_return(
    actual_score: float,
    job_score: float,
    warning_messages: list[str],
    rented: bool,
) -> Tuple[float, float, str]:
    """Format the return values for score calculation."""
    # Rented machines always report job_score=1.0
    final_job_score = 1.0 if rented else job_score

    warning_text = ""
    if warning_messages:
        warning_text = " WARNING: " + " | ".join(warning_messages)

    return actual_score, final_job_score, warning_text
