from __future__ import annotations

import logging
import re
from typing import Any

from pydantic import BaseModel

from core.log_message import _m
from incentive.miner_incentive_log import ZeroIncentiveReason
from incentive.policy import ScoringPolicy
from services.const import (
    MIN_IDLE_PAY_KERNEL,
    MIN_PORT_COUNT,
)
from services.task.models import JobResult

logger = logging.getLogger("incentive.rental_price")

# DAH-2520 — unrented incentive disk/VRAM gate. An unrented executor whose total disk
# is below its summed GPU VRAM times this multiplier forfeits the unrented rental
# incentive but stays active.
MIN_DISK_TO_VRAM_RATE = 1.5

# DAH-2621 — unrented incentive RAM/VRAM gate. An unrented executor whose system RAM is below this share of its
# summed GPU VRAM cannot stage a model into its GPUs, so it forfeits the unrented incentive but stays active.
# Half, not all of it: stock 8x B200/B300 boards carry 0.9x and real offenders sit far below (DAH-2621 fleet data).
MIN_RAM_TO_VRAM_RATE = 0.5
# MemTotal reports a few percent less than the installed RAM (24 GB installed reads 23.5 GB)
RAM_MEMTOTAL_TOLERANCE = 1.05

# DAH-2546 — full 8x capability gate. An unrented 8x machine of these base models must
# have NCU profiling counters open on the host, real GPU splitting enabled, or a verified TDX
# quote (DAH-2594) to earn the unrented incentive; with none of the three it forfeits
# the incentive but stays active.
FULL_8X_CAPABILITY_BASE_MODELS = frozenset({"H200", "B200", "B300", "GB200", "GB300"})  # GB200/GB300 gated as B200/B300
FULL_8X_CAPABILITY_GPU_COUNT = 8
# Value the machine scrape reports when RmProfilingAdminOnly is 0 on the host (DAH-2182).
NCU_PROFILING_UNRESTRICTED = "unrestricted"

# DAH-2715 — GPU power cap capability gate. An unrented executor whose container provably
# cannot apply a GPU power cap forfeits the unrented incentive but stays active. The scrape
# (DAH-2705) reports the two readings `nvidia-smi -pl` needs: the container's effective
# capability mask and the owner of /dev/nvidiactl, which sysbox maps away from root.
CAP_SYS_ADMIN_BIT = 21
NVIDIACTL_ROOT_UID = 0

# ── Spec measurements ────────────────────────────────────────────────────────

# liumd prefixes every "cannot find the containerd store's root" scrape error with this
CONTAINERD_ROOT_UNKNOWN = "containerd root unknown"
# the one liumd reason whose fix is installing containerd's ctr CLI
CONTAINERD_NO_CTR = "no ctr on the host"


class InsufficientDisk(BaseModel):
    """Measured totals of a machine whose disk is below the required margin over its GPU VRAM."""

    vram_gb: float
    disk_gb: float
    rate: float  # required disk-to-VRAM margin the machine failed to clear
    disk_unknown: bool = False  # the containerd store's root could not be found: disk_gb is not a reading
    unknown_cause: str = ""  # the scrape's own reason for that, from the marker on
    needs_ctr: bool = False  # that reason is a missing ctr CLI, the only cause installing ctr fixes


class InsufficientRam(BaseModel):
    """Measured totals of a machine whose system RAM is below the required share of its GPU VRAM."""

    vram_gb: float
    ram_gb: float
    rate: float  # required RAM-to-VRAM share the machine failed to clear
    required_ram_gb: float  # the RAM reading that clears it


class MissingFull8xCapability(BaseModel):
    """What the scrape reported about NCU profiling on a full 8x machine that offers no open
    profiling counters, real GPU splitting or attested CVM. Sole owner of these scrape keys."""

    ncu_profiling_access: str | None  # None = the scrape carries no observation at all
    ncu_profiling_scrape_error: str | None  # set when the probe could not read the driver params


class PowerCapIncapable(BaseModel):
    """The two scrape readings that prove a container cannot apply a GPU power cap.

    Both are carried verbatim so the miner is shown the numbers that were judged, and a
    sysbox host (full caps, device owned by 65534) reads differently from a host that
    simply dropped CAP_SYS_ADMIN. Sole owner of these scrape keys."""

    container_cap_eff: str  # effective capability mask of the executor container, hex
    nvidiactl_owner_uid: int  # owner uid of /dev/nvidiactl inside the container


class PortLimitedRemainder(BaseModel):
    """The free remainder of a partially rented split node with fewer usable free ports than it
    has minimum-size splits (DAH-3698, owner rule 26 Oct 2026: one usable, unique renter port per
    minimum-size split). `available_port_count` is the distinct free verified ports PortCountCheck
    wrote into the spec (the tenant's ports are already left out); `required_port_count` is one per
    free split, and never below MIN_PORT_COUNT, the free ports the rent path needs for any rental."""

    available_port_count: int
    required_port_count: int
    free_split_count: int
    paid_split_count: int  # splits that have a port: their GPUs keep the idle pay
    unpaid_gpu_count: int
    # the count is this deferred cycle's filler ports (DAH-5851), not a measure of the node's free ports
    port_check_deferred: bool = False
    # why it was deferred (ContextState.port_check_deferred_cause): the provider is told this cause
    port_check_deferred_cause: str = "disk_pressure"


class DiskLimitedRemainder(BaseModel):
    """The free remainder of a partially rented split node that SplitDiskCheck (`specs.split_disk`) lists fewer
    free GPUs of than it has (DAH-4961): only the listed ones earn idle pay."""

    free_split_count: int
    paid_split_count: int  # splits with disk room: their GPUs keep the idle pay
    unpaid_gpu_count: int


def is_over_soft_price_limit(policy: ScoringPolicy, result: JobResult) -> bool:
    # miner price_per_gpu above the market p90 ceiling (p90 * soft_limit_price_rate)
    price_per_gpu = result.executor_info.price_per_gpu
    if not price_per_gpu:
        return False
    # machine_prices_p90 is partial: GPUs without market data keep full incentive
    p90 = policy.machine_prices_p90.get(result.gpu_model)
    if not p90:
        return False
    return price_per_gpu > p90 * policy.soft_limit_price_rate


def log_soft_price_limit(policy: ScoringPolicy, result: JobResult) -> None:
    # structured log for every unrented executor over the p90 soft ceiling
    p90 = policy.machine_prices_p90.get(result.gpu_model)
    rate = policy.soft_limit_price_rate
    logger.info(
        _m(
            "Unrented executor over market p90 soft price limit",
            extra={
                "executor_id": str(result.executor_info.uuid),
                "gpu_model": result.gpu_model,
                "gpu_count": result.gpu_count,
                "price_per_gpu": result.executor_info.price_per_gpu,
                "machine_price_p90": p90,
                "soft_limit_rate": rate,
                "soft_limit_threshold": p90 * rate if p90 else None,
                "enforced": True,
                "reason": ZeroIncentiveReason.PRICE_ABOVE_MARKET_P90_SOFT_LIMIT,
                "pool": "rental_excluded",
            },
        )
    )


def insufficient_disk(result: JobResult, log_if_cannot_measure: bool = True) -> InsufficientDisk | None:
    # machine whose disk is below the required margin over its GPU VRAM; None when it
    # clears the margin or the scrape is unusable. log_if_cannot_measure is False for a node that
    # is already excluded: "unrented incentive kept" would be false for it
    spec = result.spec
    if not spec:
        # no scrape at all: a synthetic or estimated job result, nothing to measure
        return None
    try:
        gpu_details = (spec.get("gpu") or {}).get("details") or []
        vram_gb = sum(float(gpu.get("capacity") or 0) for gpu in gpu_details) / 1024  # capacity is MB
        # total size of the filesystem the scrape reports, not free space: free is
        # distorted by preallocated volumes
        disk_gb = float((spec.get("hard_disk") or {}).get("total") or 0) / 1024 ** 2  # total is kB
    except (AttributeError, TypeError, ValueError) as exc:
        # the scrape is produced on the miner's machine, and calculate_mining_scores has no
        # per-result guard: raising here would cost EVERY miner this cycle's weights
        if log_if_cannot_measure:
            _log_insufficient_disk_unmeasured(result, f"unreadable scrape: {exc!r}")
        return None
    scrape_error = str(spec.get("hard_disk_scrape_error") or "")
    marker_at = scrape_error.find(CONTAINERD_ROOT_UNKNOWN)
    if vram_gb > 0 and marker_at >= 0:
        # the scrape could not find where Docker's containerd store keeps containers: fail closed,
        # or hiding the store's root would pass the gate (liumd's CONTAINERD_ROOT_UNKNOWN).
        # The marker wins over any total: VerifyX later fills totals from another filesystem
        return InsufficientDisk(
            vram_gb=round(vram_gb, 1),
            disk_gb=0.0,
            rate=MIN_DISK_TO_VRAM_RATE,
            disk_unknown=True,
            # miner-supplied text, shown back to that miner: bounded so it cannot flood the log line
            unknown_cause=scrape_error[marker_at:][:300].rstrip("\"')"),
            needs_ctr=CONTAINERD_NO_CTR in scrape_error[marker_at:],
        )
    if vram_gb <= 0 or disk_gb <= 0:
        # either number missing or zeroed: fail open, nobody loses incentive over telemetry
        if log_if_cannot_measure:
            _log_insufficient_disk_unmeasured(result, "vram or disk missing from the scrape")
        return None
    # round before comparing, so the numbers the miner is shown are the ones that were compared
    vram_gb = round(vram_gb, 1)
    disk_gb = round(disk_gb, 1)
    if vram_gb * MIN_DISK_TO_VRAM_RATE <= disk_gb:
        return None
    return InsufficientDisk(vram_gb=vram_gb, disk_gb=disk_gb, rate=MIN_DISK_TO_VRAM_RATE)


def insufficient_ram(result: JobResult, log_if_cannot_measure: bool = True) -> InsufficientRam | None:
    # machine whose RAM is below the required share of its GPU VRAM; None when it clears it or the
    # scrape is unusable (fail open, as the disk gate: nobody loses incentive over telemetry)
    spec = result.spec
    if not spec:
        return None
    try:
        gpu_details = (spec.get("gpu") or {}).get("details") or []
        vram_gb = sum(float(gpu.get("capacity") or 0) for gpu in gpu_details) / 1024  # capacity is MB
        ram_gb = float((spec.get("ram") or {}).get("total") or 0) / 1024**2  # MemTotal, kB
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        if log_if_cannot_measure:
            _log_insufficient_ram_unmeasured(result, f"unreadable scrape: {exc!r}")
        return None
    if not (vram_gb > 0 and ram_gb > 0):
        if log_if_cannot_measure:
            _log_insufficient_ram_unmeasured(result, "vram or ram missing from the scrape")
        return None
    if ram_gb * RAM_MEMTOTAL_TOLERANCE >= vram_gb * MIN_RAM_TO_VRAM_RATE:
        return None
    required_ram_gb = round(vram_gb * MIN_RAM_TO_VRAM_RATE / RAM_MEMTOTAL_TOLERANCE, 1)
    if required_ram_gb * RAM_MEMTOTAL_TOLERANCE < vram_gb * MIN_RAM_TO_VRAM_RATE:
        # nearest rounding went below the floor: name the next reading the check above accepts
        required_ram_gb = round(required_ram_gb + 0.1, 1)
    # rounded only for the report: the check above must use the raw readings
    return InsufficientRam(
        vram_gb=round(vram_gb, 1),
        ram_gb=round(ram_gb, 1),
        rate=MIN_RAM_TO_VRAM_RATE,
        required_ram_gb=required_ram_gb,
    )


def _log_insufficient_ram_unmeasured(result: JobResult, cause: str) -> None:
    # gate could not run: a shadow report must not read this executor as "RAM is fine"
    logger.warning(
        _m(
            "Cannot measure system RAM against GPU VRAM; unrented incentive kept",
            extra={
                "executor_id": str(result.executor_info.uuid),
                "gpu_model": result.gpu_model,
                "gpu_count": result.gpu_count,
                "cause": cause,
                "reason": "insufficient_ram_unmeasured",
            },
        )
    )


def kernel_below_minimum(policy: ScoringPolicy, result: JobResult) -> str | None:
    # The node's kernel release when it is older than MIN_IDLE_PAY_KERNEL; None when it is new enough or not reported
    # (fail open). The free part of a partly rented node is exempt: its host cannot reboot under the rental. An
    # attested CVM is exempt: it reports the kernel of the guest image, which the provider cannot change.
    if not policy.enforce_min_kernel or result.is_split_remainder or result.attestation_digest is not None:
        return None
    kernel = str((result.spec or {}).get("kernel") or "")
    # the node reports this text: at most 4 digits, so int() cannot raise on a huge number and stop the cycle
    version = re.match(r"(\d{1,4})\.(\d{1,4})", kernel)
    if version is None or (int(version[1]), int(version[2])) >= MIN_IDLE_PAY_KERNEL:
        return None
    return kernel


def log_insufficient_ram(result: JobResult, measured: InsufficientRam) -> None:
    # structured log for every rental-eligible unrented executor short on RAM for its VRAM
    logger.info(
        _m(
            "Unrented executor has less system RAM than its GPU VRAM requires",
            extra={
                "executor_id": str(result.executor_info.uuid),
                "gpu_model": result.gpu_model,
                "gpu_count": result.gpu_count,
                "total_vram_gb": measured.vram_gb,
                "total_ram_gb": measured.ram_gb,
                "required_ram_gb": measured.required_ram_gb,
                "min_ram_to_vram_rate": measured.rate,
                "enforced": True,
                "reason": ZeroIncentiveReason.INSUFFICIENT_RAM_FOR_VRAM,
                "pool": "rental_excluded",
            },
        )
    )


def _log_insufficient_disk_unmeasured(result: JobResult, cause: str) -> None:
    # gate could not run: a shadow report must not read this executor as "disk is fine"
    logger.warning(
        _m(
            "Cannot measure total disk against GPU VRAM; unrented incentive kept",
            extra={
                "executor_id": str(result.executor_info.uuid),
                "gpu_model": result.gpu_model,
                "gpu_count": result.gpu_count,
                "cause": cause,
                "reason": "insufficient_disk_unmeasured",
            },
        )
    )


def log_insufficient_disk(result: JobResult, measured: InsufficientDisk) -> None:
    # structured log for every rental-eligible unrented executor short on disk for its VRAM
    logger.info(
        _m(
            "Unrented executor has less total disk than its GPU VRAM requires",
            extra={
                "executor_id": str(result.executor_info.uuid),
                "gpu_model": result.gpu_model,
                "gpu_count": result.gpu_count,
                "total_vram_gb": measured.vram_gb,
                "total_disk_gb": None if measured.disk_unknown else measured.disk_gb,
                # unknown is not measured-short: a dashboard on this line must not count it as disk-short
                "disk_unknown": measured.disk_unknown,
                "min_disk_to_vram_rate": measured.rate,
                "enforced": True,
                "reason": ZeroIncentiveReason.INSUFFICIENT_DISK_FOR_VRAM,
                "pool": "rental_excluded",
            },
        )
    )


def missing_full_8x_capability(
    result: JobResult, base_model: str
) -> MissingFull8xCapability | None:
    # None also when the machine is out of the gate's scope: not a full 8x machine, or unscraped
    if result.gpu_count != FULL_8X_CAPABILITY_GPU_COUNT:
        return None
    if base_model not in FULL_8X_CAPABILITY_BASE_MODELS:
        return None
    if result.spec is None:
        # no scrape at all: a synthetic or estimated job result, nothing to measure
        return None
    ncu_profiling_access = result.spec.get("ncu_profiling_access")
    # min_gpu_count equal to the node size is whole-host-only in practice (rent_executor
    # rejects smaller requests), so it does not count as splitting
    has_real_splitting: bool = bool(
        result.supports_gpu_splitting
        and result.gpu_splitting_min_count
        and result.gpu_splitting_min_count < result.gpu_count
    )
    # DAH-2594 — a CVM provider has no access to the host GPU drivers, so NCU counters are
    # unreachable by construction; a verified TDX quote is that machine's capability path.
    # The quote alone, not JobResult.tdx_attestation_passed: that flag also drops on a failed
    # GPU-CC verdict, which is observe-only today, so a CVM submitting failing GPU evidence
    # would earn less than one submitting none. GPU attestation is observe-only (DAH-4904).
    attested_cvm: bool = result.attestation_digest is not None
    if (
        ncu_profiling_access == NCU_PROFILING_UNRESTRICTED
        or has_real_splitting
        or attested_cvm
    ):
        return None
    return MissingFull8xCapability(
        ncu_profiling_access=ncu_profiling_access,
        ncu_profiling_scrape_error=result.spec.get("ncu_profiling_scrape_error"),
    )


def log_full_8x_capability_limit(
    result: JobResult, missing: MissingFull8xCapability
) -> None:
    # structured log for every rental-eligible 8x executor lacking all capabilities
    logger.info(
        _m(
            "Unrented full 8x executor has no NCU profiling, GPU splitting "
            "or confidential computing",
            extra={
                "executor_id": str(result.executor_info.uuid),
                "gpu_model": result.gpu_model,
                "gpu_count": result.gpu_count,
                "ncu_profiling_access": missing.ncu_profiling_access,
                # tells a shadow report apart: probe failed vs provider left counters closed
                "ncu_profiling_scrape_error": missing.ncu_profiling_scrape_error,
                "supports_gpu_splitting": result.supports_gpu_splitting,
                "gpu_splitting_min_count": result.gpu_splitting_min_count,
                # separates a self-declared CVM whose TDX quote did not verify from an
                # ordinary host; attestation_digest is None on every line emitted here
                "tdx_quote_present": bool(result.executor_info.tdx_quote),
                "enforced": True,
                "reason": ZeroIncentiveReason.FULL_8X_WITHOUT_NCU_OR_SPLIT,
                "pool": "rental_excluded",
            },
        )
    )


def power_cap_incapable(result: JobResult, log_if_cannot_measure: bool = True) -> PowerCapIncapable | None:
    # None whenever the scrape does not PROVE the container cannot cap: a missing or
    # unreadable probe (validator older than DAH-2705, probe error) must never cost a
    # miner the incentive, so every unknown fails open. log_if_cannot_measure as in insufficient_disk
    if result.spec is None:
        # no scrape at all: a synthetic or estimated job result, nothing to measure
        return None
    cap_eff: Any = result.spec.get("container_cap_eff")
    owner_uid: Any = result.spec.get("nvidiactl_owner_uid")
    # the scrape is written on the miner's machine: a wrong JSON type is a missing
    # reading, not a breach. bool is excluded explicitly - it passes isinstance(int)
    # and would otherwise read as uid 1, i.e. "not root", i.e. a penalty.
    if not isinstance(cap_eff, str) or not isinstance(owner_uid, int) or isinstance(owner_uid, bool):
        if log_if_cannot_measure:
            _log_power_cap_unmeasured(result, "cap_eff or nvidiactl owner missing from the scrape")
        return None
    try:
        capability_mask: int = int(cap_eff, 16)
    except ValueError:
        if log_if_cannot_measure:
            _log_power_cap_unmeasured(result, f"unreadable capability mask: {cap_eff!r}")
        return None
    has_sys_admin: bool = bool(capability_mask >> CAP_SYS_ADMIN_BIT & 1)
    if has_sys_admin and owner_uid == NVIDIACTL_ROOT_UID:
        return None
    return PowerCapIncapable(container_cap_eff=cap_eff, nvidiactl_owner_uid=owner_uid)


def _log_power_cap_unmeasured(result: JobResult, cause: str) -> None:
    # gate could not run: a shadow report must not read this executor as "can be capped".
    # The probe's own error is carried so a broken probe is separable from a host that
    # simply never reported the readings.
    logger.warning(
        _m(
            "Cannot measure whether the executor container can apply a GPU power cap; "
            "unrented incentive kept",
            extra={
                "executor_id": str(result.executor_info.uuid),
                "gpu_model": result.gpu_model,
                "gpu_count": result.gpu_count,
                "cause": cause,
                "power_cap_probe_error": (result.spec or {}).get("power_cap_probe_error"),
                "reason": "power_cap_capability_unmeasured",
            },
        )
    )


def log_power_cap_limit(result: JobResult, incapable: PowerCapIncapable) -> None:
    logger.info(
        _m(
            "Unrented executor cannot apply a GPU power cap",
            extra={
                "executor_id": str(result.executor_info.uuid),
                "gpu_model": result.gpu_model,
                "gpu_count": result.gpu_count,
                "container_cap_eff": incapable.container_cap_eff,
                "nvidiactl_owner_uid": incapable.nvidiactl_owner_uid,
                "enforced": True,
                "reason": ZeroIncentiveReason.CANNOT_APPLY_GPU_POWER_CAP,
                "pool": "rental_excluded",
            },
        )
    )


def port_limited_remainder(result: JobResult) -> PortLimitedRemainder | None:
    # None whenever the spec does not carry a readable count: a synthetic result or an
    # older validator must never cost a miner the incentive.
    if not result.is_split_remainder or result.spec is None or not result.gpu_splitting_min_count:
        return None
    # a single failed port verification is not a verdict (PortConnectivityCheck's first miss)
    if result.spec.get("port_verify_first_miss") is True:
        return None
    # a Lium filler does not exempt it: not rentable on Lium means no idle pay
    available: Any = result.spec.get("available_port_count")
    # bool is excluded explicitly - it passes isinstance(int) and would read True as 1
    if not isinstance(available, int) or isinstance(available, bool):
        return None
    verified: Any = result.spec.get("verified_ports")
    if isinstance(verified, list):
        # a port two mappings both publish can still serve only one renter
        available = min(available, len(set(verified)))
    free_gpu_count: int = result.gpu_count + result.port_unpaid_gpu_count
    free_split_count: int = free_gpu_count // result.gpu_splitting_min_count
    # DAH-5851: a deferred port check lists the last completed check's ports but pays only from this cycle's
    deferred: Any = result.spec.get("deferred_idle_pay_port_count")
    # the listed ports would pay every free split: only the deferral limits the pay, not the node's ports
    port_check_deferred: bool = free_split_count > 0 and available >= max(free_split_count, MIN_PORT_COUNT)
    if isinstance(deferred, int) and not isinstance(deferred, bool):
        available = min(available, deferred)
    else:
        port_check_deferred = False
    # the rent path refuses any pod below MIN_PORT_COUNT free ports, so below it no split is rentable
    paid_split_count: int = min(free_split_count, available) if available >= MIN_PORT_COUNT else 0
    # free GPUs below one whole split can't be listed or rented, so they get no idle pay either
    if free_split_count > 0 and available >= MIN_PORT_COUNT and paid_split_count >= free_split_count:
        return None
    cause: Any = result.spec.get("port_check_deferred_cause")
    return PortLimitedRemainder(
        available_port_count=available,
        required_port_count=max(free_split_count, MIN_PORT_COUNT),
        free_split_count=free_split_count,
        paid_split_count=paid_split_count,
        # GPUs left over below one split ride with the last paid split, so only whole splits go unpaid
        unpaid_gpu_count=free_gpu_count
        if paid_split_count == 0
        else (free_split_count - paid_split_count) * result.gpu_splitting_min_count,
        port_check_deferred=port_check_deferred,
        # an older validator's spec carries no cause: its deferrals were all disk pressure
        port_check_deferred_cause=cause if isinstance(cause, str) else "disk_pressure",
    )


def disk_limited_remainder(result: JobResult) -> DiskLimitedRemainder | None:
    # None when the spec carries no readable sizing (unsplit node, older validator): no change to idle pay
    if not result.is_split_remainder or result.spec is None or not result.gpu_splitting_min_count:
        return None
    sizing: Any = result.spec.get("split_disk")
    if not isinstance(sizing, dict):
        return None
    listable: Any = sizing.get("listable_split_count")
    # the listing offers exactly listable_gpu_count free GPUs, so scoring pays the same count
    listable_gpus: Any = sizing.get("listable_gpu_count")
    if any(not isinstance(v, int) or isinstance(v, bool) for v in (listable, listable_gpus)):
        return None
    free_gpu_count: int = result.gpu_count + result.port_unpaid_gpu_count
    paid_gpu_count: int = min(free_gpu_count, max(listable_gpus, 0))
    if paid_gpu_count >= free_gpu_count:
        return None
    return DiskLimitedRemainder(
        free_split_count=free_gpu_count // result.gpu_splitting_min_count,
        paid_split_count=max(listable, 0) if paid_gpu_count else 0,
        unpaid_gpu_count=free_gpu_count - paid_gpu_count,
    )


def log_disk_limited_remainder(result: JobResult, disk_limited: DiskLimitedRemainder) -> None:
    logger.info(
        _m(
            "Free remainder of a partially rented split node has too little free disk to be listed",
            extra={
                "executor_id": str(result.executor_info.uuid),
                "gpu_model": result.gpu_model,
                "gpu_count": result.gpu_count,
                "free_split_count": disk_limited.free_split_count,
                "paid_split_count": disk_limited.paid_split_count,
                "unpaid_gpu_count": disk_limited.unpaid_gpu_count,
                "enforced": True,
                "reason": ZeroIncentiveReason.DISK_LIMITED_REMAINDER,
                "pool": "rental_partial" if disk_limited.paid_split_count else "rental_excluded",
            },
        )
    )


def log_port_limited_remainder(
    result: JobResult, port_limited: PortLimitedRemainder
) -> None:
    # structured log for every split remainder under the marketplace port floor; the reason
    # code is what Loki and the provider dashboard (DAH-3699) key off
    logger.info(
        _m(
            "Free remainder of a partially rented split node is below the marketplace port floor",
            extra={
                "executor_id": str(result.executor_info.uuid),
                "gpu_model": result.gpu_model,
                "gpu_count": result.gpu_count,
                "available_port_count": port_limited.available_port_count,
                "required_port_count": port_limited.required_port_count,
                "free_split_count": port_limited.free_split_count,
                "paid_split_count": port_limited.paid_split_count,
                "unpaid_gpu_count": port_limited.unpaid_gpu_count,
                "enforced": True,
                "reason": ZeroIncentiveReason.PORT_CHECK_DEFERRED_REMAINDER
                if port_limited.port_check_deferred
                else ZeroIncentiveReason.PORT_LIMITED_REMAINDER,
                "pool": "rental_partial" if port_limited.paid_split_count else "rental_excluded",
            },
        )
    )
