from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import TYPE_CHECKING, Any

from services.executor_image_policy import UNVERIFIED_IMAGE_REMEDIATION

from .models import AVAILABILITY_CATEGORY, build_msg

if TYPE_CHECKING:  # pragma: no cover
    from .pipeline import Context


# Where every failing verdict sends the provider when its template names no page of its
# own: the docs table that lists each reason code with its cause and fix. The miner portal
# renders `help_uri` as the "Learn more" link on the node's error panel.
REASON_CODE_DOCS_URL = "https://docs.lium.io/providers/troubleshooting#6-validator-reason-codes"
_HELP_URI_SEVERITIES = frozenset({"error", "warning"})


@dataclass(frozen=True)
class MessageTemplate:
    event: str
    reason: str
    severity: str
    category: str
    impact: str
    remediation: str | None = None
    help_uri: str | None = None


def shown(value: float, decimals: int, *, failed_below: bool) -> str:
    """Format a failing reading so rounding never makes it look like it meets the limit.

    A value below a minimum rounds down and a value above a maximum rounds up (49.96 GB free
    shows as 49.9, not 50.0, against a 50 GB minimum).
    """
    # decimal from the shortest str(): no float noise (49.9 stays 49.9) and no pre-rounding (99.99999999 stays below 100)
    step = Decimal(1).scaleb(-decimals)
    return f"{Decimal(str(value)).quantize(step, rounding=ROUND_FLOOR if failed_below else ROUND_CEILING):.{decimals}f}"


def render_message(
    template: MessageTemplate,
    *,
    ctx: Context | None,
    check_id: str,
    what: dict[str, Any] | None = None,
    severity: str | None = None,
    category: str | None = None,
    impact: str | None = None,
    remediation: str | None = None,
    help_uri: str | None = None,
    extra: dict[str, Any] | None = None,
) -> Any:
    """Render a `MessageTemplate` into a structured message via `build_msg`.

    `ctx` is None for a verdict the cycle reaches after every pipeline has ended."""
    resolved_severity = severity or template.severity
    resolved_help_uri = help_uri or template.help_uri
    if resolved_help_uri is None and resolved_severity in _HELP_URI_SEVERITIES:
        resolved_help_uri = REASON_CODE_DOCS_URL
    return build_msg(
        event=template.event,
        reason=template.reason,
        severity=resolved_severity,
        category=category or template.category,
        impact=impact or template.impact,
        remediation=(remediation if remediation is not None else template.remediation) or "",
        what=what or {},
        check_id=check_id,
        pipeline_id=ctx.pipeline_id if ctx is not None else None,
        ctx={**(ctx.default_extra if ctx is not None else {}), **(extra or {})},
        help_uri=resolved_help_uri,
    )


class StartGpuMonitorMessages:
    CONFIG_MISSING = MessageTemplate(
        event="GPU monitor configuration missing",
        reason="MONITOR_CONFIG_MISSING",
        severity="error",
        category="prep",
        impact="Validation halted",
        remediation="Validator bug: missing monitor configuration in context.",
    )
    ALREADY_RUNNING = MessageTemplate(
        event="GPU monitor already running",
        reason="MONITOR_RUNNING",
        severity="info",
        category="prep",
        impact="Proceed",
    )
    STARTED = MessageTemplate(
        event="GPU monitor started",
        reason="MONITOR_STARTED",
        severity="info",
        category="prep",
        impact="Proceed with monitoring enabled",
    )
    START_FAILED = MessageTemplate(
        event="Failed to start GPU monitor",
        reason="MONITOR_START_FAILED",
        severity="warning",
        category="prep",
        impact="Validation continues without real-time GPU monitoring",
        remediation="Check Python installation and script permissions on executor.",
    )


class UploadFilesMessages:
    CONFIG_MISSING = MessageTemplate(
        event="Upload configuration missing",
        reason="UPLOAD_CONFIG_MISSING",
        severity="error",
        category="prep",
        impact="Validation halted",
        remediation="Validator bug: missing upload metadata in context",
    )
    UPLOAD_OK = MessageTemplate(
        event="Validation files uploaded",
        reason="UPLOAD_OK",
        severity="info",
        category="prep",
        impact="Proceed to validation",
    )
    UPLOAD_SKIPPED = MessageTemplate(
        event="Validation files not uploaded",
        reason="UPLOAD_SKIPPED",
        severity="info",
        category="prep",
        impact="Proceed to validation",
    )
    UPLOAD_FAILED = MessageTemplate(
        event="Failed to upload validation files",
        reason="UPLOAD_FAILED",
        severity="error",
        category="prep",
        impact="Validation halted",
        remediation="Check network connectivity, disk space on executor, and SSH permissions",
    )


class MachineSpecMessages:
    REMOTE_DIR_MISSING = MessageTemplate(
        event="Remote directory not set",
        reason="MISSING_REMOTE_DIR",
        severity="error",
        category="prep",
        impact="Cannot locate scrape script",
        remediation="Internal error - UploadFilesCheck must run before MachineSpecScrapeCheck",
    )
    CONFIG_MISSING = MessageTemplate(
        event="Machine scrape configuration missing",
        reason="SCRAPE_CONFIG_MISSING",
        severity="error",
        category="prep",
        impact="Validation halted",
        remediation="Validator bug: missing scrape configuration in context",
    )
    DECRYPT_MISSING = MessageTemplate(
        event="SSH service unavailable",
        reason="SCRAPE_DECRYPT_MISSING",
        severity="error",
        category="prep",
        impact="Validation halted",
        remediation="Validator bug: missing SSH service in context",
    )
    # What a validator before the split reported for every scrape failure below. Kept because the
    # backend still reads it from those validators.
    SCRAPE_FAILED = MessageTemplate(
        event="Machine specs scrape failed",
        reason="SCRAPE_FAILED",
        severity="error",
        category="env",
        impact="Validation halted — GPU unverified",
        remediation=(
            "Ensure the scrape script exists and is executable:"
            "\n  chmod +x <script>\nCheck stderr and environment on the executor."
        ),
    )
    # Host side: the scrape ran on the executor and the host sent back an exit status (or a signal)
    # with a failure.
    SCRAPE_FAILED_NO_GPU = MessageTemplate(
        event="Machine specs scrape found zero GPUs",
        reason="SCRAPE_FAILED_NO_GPU",
        severity="error",
        category="env",
        impact="Validation halted — GPU unverified",
        remediation=(
            "NVML answered on the host and listed zero GPUs. Run `nvidia-smi` on the host and make sure"
            " the executor container starts with GPU access (NVIDIA container runtime, `--gpus all`)."
        ),
    )
    SCRAPE_FAILED_DRIVER = MessageTemplate(
        event="Machine specs scrape hit a GPU driver error",
        reason="SCRAPE_FAILED_DRIVER",
        severity="error",
        category="env",
        impact="Validation halted — GPU unverified",
        remediation=(
            "NVML raised on the host (driver unloaded, a GPU fallen off the bus, or a driver/library"
            " version mismatch). Run `nvidia-smi` on the host, check `dmesg` for Xid errors, then"
            " reboot or reinstall the driver."
        ),
    )
    # DAH-4658: the renter's own reset takes the cards out of NVML; the cycle withholds the verdict
    SCRAPE_GPU_RESET_IN_PROGRESS = MessageTemplate(
        event="Machine specs scrape found no GPU: the renter is resetting the pod's GPUs",
        reason="SCRAPE_GPU_RESET_IN_PROGRESS",
        severity="info",
        category="env",
        impact="Validation halted — no verdict this cycle, the previous result stands",
    )
    SCRAPE_FAILED_ON_HOST = MessageTemplate(
        event="Machine specs scrape failed on the executor",
        reason="SCRAPE_FAILED_ON_HOST",
        severity="error",
        category="env",
        impact="Validation halted — GPU unverified",
        remediation=(
            "The scrape exited with an error on the executor, or ended without output. Check the"
            " stderr tail in this event, keep the executor image up to date, and make sure the host"
            " has free disk and memory."
        ),
    )
    # Undetermined: no exit status came back from the host, and a host fault and a validator fault
    # both end this way.
    SCRAPE_TIMEOUT = MessageTemplate(
        event="Machine specs scrape timed out",
        reason="SCRAPE_TIMEOUT",
        severity="error",
        category="env",
        impact="Validation halted — GPU unverified",
        remediation=(
            "The validator stopped waiting for the scrape at its timeout. Either side can cause this:"
            " a GPU query that hangs on the host, a host link that drops packets, or a busy validator."
            " If it repeats, check that `nvidia-smi` answers within seconds on the host."
        ),
    )
    SCRAPE_TRANSPORT_FAILED = MessageTemplate(
        event="Machine specs scrape returned no exit status",
        reason="SCRAPE_TRANSPORT_FAILED",
        severity="error",
        category="env",
        impact="Validation halted — GPU unverified",
        remediation=(
            "The SSH session ended before the host sent the scrape's exit status, or the scrape could"
            " not be delivered. Either side can cause this: the host's network, sshd or container going"
            " down, a full disk on the host during the upload, or the validator's own network. The next"
            " cycle retries; if it fails on every cycle, check that the host's SSH port answers from"
            " outside and that the host has free disk."
        ),
    )
    SCRAPE_OK = MessageTemplate(
        event="Machine specs scraped",
        reason="SCRAPE_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )
    # DAH-2834: the scrape's own NVML, driver procfs and PCI sysfs descriptions of the cards do
    # not agree. A fact, not a timing measurement.
    GPU_IDENTITY_MISMATCH = MessageTemplate(
        event="Machine specs hardware identity mismatch",
        reason="GPU_IDENTITY_MISMATCH",
        severity="error",
        category="env",
        impact="Validation halted — GPU unverified",
        remediation=(
            "The node's NVML, driver procfs and PCI sysfs do not describe the same cards: a card is"
            " duplicated, its kernel device is missing, or a source names a different UUID, bus or"
            " model. Check `nvidia-smi -L`, /proc/driver/nvidia/gpus and /sys/bus/pci/devices on"
            " the host, remove any overlay, then reboot or reinstall the driver."
        ),
    )
    SCRAPE_PARSE_FAILED = MessageTemplate(
        event="Machine specs parse/decrypt failed",
        reason="SCRAPE_PARSE_FAILED",
        severity="error",
        category="env",
        impact="Validation halted — GPU unverified",
        remediation="Confirm encryption key, payload, and repo versions on both validator and executor.",
    )


SCRAPE_HOST_SIDE_FAILURE_REASONS = frozenset(
    {
        MachineSpecMessages.SCRAPE_FAILED_NO_GPU.reason,
        MachineSpecMessages.SCRAPE_FAILED_DRIVER.reason,
        MachineSpecMessages.SCRAPE_FAILED_ON_HOST.reason,
    }
)
# No split code is validator-side: each one without an exit status can come from the host's link,
# sshd, disk or a hung GPU query as much as from the validator.
SCRAPE_UNDETERMINED_FAILURE_REASONS = frozenset(
    {
        MachineSpecMessages.SCRAPE_TIMEOUT.reason,
        MachineSpecMessages.SCRAPE_TRANSPORT_FAILED.reason,
    }
)


class GpuCountMessages:
    POLICY_MISSING = MessageTemplate(
        event="GPU count policy missing",
        reason="GPU_COUNT_POLICY_MISSING",
        severity="error",
        category="policy",
        impact="Validation halted",
        remediation="Validator bug: max GPU count not configured in context",
    )
    COUNT_EXCEEDS = MessageTemplate(
        event="GPU count exceeds policy",
        reason="GPU_COUNT_EXCEEDS_MAX",
        severity="error",
        category="policy",
        impact="Score set to 0",
        remediation="Reduce visible GPU count to policy limit (e.g., via CUDA_VISIBLE_DEVICES).",
    )
    COUNT_OK = MessageTemplate(
        event="GPU count within limits",
        reason="GPU_COUNT_OK",
        severity="info",
        category="policy",
        impact="Proceed",
    )


class GpuModelMessages:
    POLICY_MISSING = MessageTemplate(
        event="GPU model policy missing",
        reason="GPU_MODEL_POLICY_MISSING",
        severity="error",
        category="policy",
        impact="Validation halted",
        remediation="Validator bug: GPU model rates not configured in context",
    )
    MODEL_UNSUPPORTED = MessageTemplate(
        event="GPU model not supported",
        reason="GPU_MODEL_UNSUPPORTED",
        severity="warning",
        category="policy",
        impact="Job skipped; score set to 0",
    )
    MODEL_MIXED = MessageTemplate(
        event="Mixed GPU models on one node",
        reason="GPU_MODEL_MIXED",
        severity="warning",
        category="policy",
        impact="Job skipped; score set to 0",
        remediation="Every GPU on a node must be the same model.",
    )
    COUNT_ZERO = MessageTemplate(
        event="No GPUs detected",
        reason="GPU_COUNT_ZERO",
        severity="warning",
        category="env",
        impact="Job skipped; score set to 0",
        remediation="Ensure GPUs are properly installed and visible to the system",
    )
    DETAILS_MISMATCH = MessageTemplate(
        event="GPU count mismatch",
        reason="GPU_DETAILS_MISMATCH",
        severity="warning",
        category="env",
        impact="Verification reset; score set to 0 until the scrape lists every GPU again",
        remediation=(
            "The GPUs the scrape enumerated do not match the count the node reports. Check `nvidia-smi -L` and `dmesg` on the host; "
            "the node is verified again when every card is listed."
        ),
    )
    MODEL_OK = MessageTemplate(
        event="GPU model validated",
        reason="GPU_MODEL_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )


class GpuVramMessages:
    VRAM_REJECTED = MessageTemplate(
        event="GPU model/VRAM precheck rejected",
        reason="GPU_VRAM_MISMATCH",
        severity="warning",
        category="policy",
        impact="Job skipped; score set to 0",
        remediation="Reported GPU model and VRAM capacity are inconsistent. "
        "Ensure the executor advertises unmodified, matching GPU specs.",
    )
    VRAM_OK = MessageTemplate(
        event="GPU model/VRAM precheck passed",
        reason="GPU_VRAM_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )


class DiskHealthMessages:
    NOT_WRITABLE = MessageTemplate(
        event="Executor disk refuses writes",
        reason="DISK_NOT_WRITABLE",
        severity="warning",
        category="env",
        impact="Proceed; score not changed (observation only until proven on live executors)",
        remediation="The filesystem holding the docker root is mounted read-only or refused a write "
        "probe (read_only, io_error, no_space or quota in write_probe_error). For no_space or quota: "
        "free space on the docker root (docker system prune, a larger disk or quota). Otherwise: check "
        "dmesg for I/O errors, run a filesystem check, replace the disk if it is failing, then remount "
        "read-write and restart the executor.",
    )
    UNKNOWN = MessageTemplate(
        event="Executor disk health not reported",
        reason="DISK_HEALTH_UNKNOWN",
        severity="info",
        category="env",
        impact="Proceed",
    )
    OK = MessageTemplate(
        event="Executor disk health ok",
        reason="DISK_HEALTH_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )


class GpuThermalThrottleMessages:
    THROTTLED = MessageTemplate(
        # the check names the cause in the event and remediation (gpu_thermal_throttle.CAUSES)
        event="GPU throttled under load",
        reason="GPU_THERMAL_THROTTLE",
        severity="warning",
        category="env",
        impact="Proceed; score not changed (observation only)",
        remediation="See gpus[]: causes, temperature_c, graphics_clock_mhz, max_graphics_clock_mhz, "
        "clocks_event_reasons. A renter on this card gets a fraction of its speed. On a rented node, pause new "
        "rentals and wait for running ones to end before work that shuts the node down.",
    )
    COLLAPSED = MessageTemplate(
        # the check names the cause when this cycle saw one; a retained hold may be a brake at full clock
        event="GPU on hold after a slowdown or power brake under load",
        reason="GPU_THERMAL_COLLAPSE",
        severity="error",
        # an availability error: the backend hides the node and refuses new rentals at once
        category=AVAILABILITY_CATEGORY,
        impact="Node hidden, job skipped and score set to 0 until the hold ends (see remediation)",
        remediation="A busy GPU runs below half its max clock with a slowdown the driver reports, or under a "
        "hardware power brake seen on two busy readings (see gpus[], held_gpu_uuids: causes, temperature_c, "
        "graphics_clock_mhz, max_graphics_clock_mhz, reasons). The hold ends when the card runs busy at half its "
        "max clock or more with no thermal slowdown or power brake (for example under the Lium filler or the "
        "host's own load), or after 7 days, or when the card is replaced.",
    )
    OK = MessageTemplate(
        event="GPU clocks not throttled",
        reason="GPU_THERMAL_THROTTLE_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )


# Docker accepting --storage-opt is not proof (the containerd snapshotter ignores it): the container must see a small root
STORAGE_LIMIT_CHECK_SENTENCE = (
    "Check with `sudo docker run --rm --storage-opt size=1g daturaai/compute-subnet-executor:latest df -kP /`: the "
    "limit holds only when the size it prints for / is about 1048576 (1 GiB, 2097152 at most), not the host disk."
)


class StorageLimitMessages:
    MISSING = MessageTemplate(
        event="Docker cannot limit a container's disk",
        reason="STORAGE_LIMIT_MISSING",
        severity="warning",
        category="env",
        impact="Proceed; score not changed while the requirement is not enforced (see enforced). A renter who "
        "fills their disk fills the host's Docker storage and takes the host and every pod on it down",
        remediation="Set up Docker storage that enforces a per-container limit (overlay2 on xfs mounted with "
        "pquota): https://docs.lium.io/providers/nodes/docker-storage . "
        + STORAGE_LIMIT_CHECK_SENTENCE,
    )
    REQUIRED = MessageTemplate(
        event="Node rejected: Docker cannot limit a container's disk",
        reason="STORAGE_LIMIT_REQUIRED",
        severity="error",
        category="env",
        impact="Job skipped; score set to 0 until the host enforces a per-container storage limit",
        remediation="Set up Docker storage that enforces a per-container limit (overlay2 on xfs mounted with "
        "pquota): https://docs.lium.io/providers/nodes/docker-storage . The node passes again on the next "
        "validation once the limit holds. " + STORAGE_LIMIT_CHECK_SENTENCE,
    )
    OK = MessageTemplate(
        event="Docker limits a container's disk",
        reason="STORAGE_LIMIT_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )


class RentedGpuDropMessages:
    DROP = MessageTemplate(
        event="Rented node lost a GPU",
        reason="RENTED_GPU_DROP",
        severity="error",
        category="env",
        impact="Proceed; score not changed here. Reported to the backend unless held for a second cycle or a dry "
        "run (see pods[].posted, held and delivery); provider, support and renter are told once per incident",
        remediation="A card fell out of NVML on a rented node (see faults, missing_uuids, nvml_error_code). Check "
        "`nvidia-smi` and `dmesg` for Xid 79 / 'fallen off the bus', then reset or reboot the host; the renter's "
        "workload on the missing card is already broken.",
    )
    RECOVERED = MessageTemplate(
        event="Rented node shows every GPU again",
        reason="RENTED_GPU_RECOVERED",
        severity="info",
        category="env",
        impact="Proceed; the end of the incident is reported to the backend (see pods[].delivery; one with no "
        "answer is sent again next cycle)",
    )
    OK = MessageTemplate(
        event="Rented node shows every rented GPU",
        reason="RENTED_GPU_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )
    NOT_RENTED = MessageTemplate(
        event="Rented GPU drop check skipped: no running rental",
        reason="RENTED_GPU_DROP_NOT_RENTED",
        severity="info",
        category="env",
        impact="Proceed",
    )
    GPU_RESET_IN_PROGRESS = MessageTemplate(
        event="Rented GPU drop check skipped: the renter is resetting the pod's GPUs",
        reason="RENTED_GPU_DROP_GPU_RESET_IN_PROGRESS",
        severity="info",
        category="env",
        impact="Proceed",
    )


class GpuLossHoldMessages:
    LOST = MessageTemplate(
        event="A GPU dropped out on this node",
        reason="GPU_LOST",
        severity="error",
        # an availability error: the backend hides the node and refuses new rentals, a rental on it runs on
        category=AVAILABILITY_CATEGORY,
        impact="The node is hidden and takes no new rentals until every GPU reads clean again and passes a load "
        "test on every card; an idle node scores 0 meanwhile, a rental already on it is not touched",
        remediation="A card fell out of NVML (see faults, missing_uuids, nvml_error_code). Run `nvidia-smi` and "
        "`dmesg | grep -i xid` on the host; 'Unknown Error' or Xid 79 ('fallen off the bus') means the card must "
        "be reseated, reset or replaced. On the first check that sees every GPU again while the node is not "
        "rented, every card is load-tested, and the node is listed again when they pass.",
    )
    # DAH-5393: same code as LOST (an availability error that is never silenced as our own outage)
    POD_GPUS_GONE = MessageTemplate(
        event="A rented pod on this node was made for GPUs the node no longer has",
        reason="GPU_LOST",
        severity="error",
        category=AVAILABILITY_CATEGORY,
        impact="The node is hidden, takes no new rentals and scores 0 while the pod has none of its GPUs",
        remediation="The node came back with other GPUs while a pod made for the old ones was running (see "
        "missing_uuids). The pod cannot use the new cards until it is recreated; the node is verified on its new "
        "cards on the first check after that, or after the rental ends.",
    )
    # DAH-6546: no verdict on the pod's GPUs, so not GPU_LOST; the run stops (nothing re-anchors) and is checked again
    POD_UNREAD = MessageTemplate(
        event="A rented pod's container could not be read after the node's GPUs changed; checked again shortly",
        reason="GPU_LOST_POD_UNREAD",
        severity="warning",
        category="env",
        impact="This check scores 0 and the node is checked again within minutes; a pod being recreated on the new "
        "GPUs reads clean then",
        remediation="Usually the pod is being recreated on the new GPUs and nothing is needed. If it repeats, run "
        "`docker inspect <container>` on the host for the pods in pods_unread (see inspect_exit_status and "
        "inspect_stderr).",
    )
    # the run's reason (a partial report), with the pod's GPU_LOST riding along: no pod is moved onto cards the GPU
    # identity check refuses; judged again every cycle
    CARDS_WITHHELD = MessageTemplate(
        event="A rented pod's GPUs are gone and the node's new GPUs did not pass the identity check; the pod is not "
        "moved onto them",
        reason="GPU_LOST_CARDS_WITHHELD",
        severity="warning",
        category="env",
        impact="This check scores 0 and nothing is re-anchored until the new GPUs pass the identity check",
        remediation="Report the GPUs the host really has under their real UUIDs (see the GPU identity check's event).",
    )
    CLEAN_AGAIN = MessageTemplate(
        event="Every GPU is listed again; each card is load-tested before the node is listed",
        reason="GPU_LOST_CLEAN_AGAIN",
        severity="info",
        category="env",
        impact="Proceed; the node is listed if every card passes the load test in this check",
    )
    PENDING = MessageTemplate(
        event="A GPU may have dropped out; judged again next cycle",
        reason="GPU_LOST_PENDING",
        severity="warning",
        category="env",
        impact="Proceed; the node is hidden if the next cycle shows it again",
    )
    OK = MessageTemplate(
        event="Every GPU is listed",
        reason="GPU_LOST_NONE",
        severity="info",
        category="env",
        impact="Proceed",
    )
    GPU_RESET_IN_PROGRESS = MessageTemplate(
        event="GPU loss hold skipped: the renter is resetting the pod's GPUs",
        reason="GPU_LOST_GPU_RESET_IN_PROGRESS",
        severity="info",
        category="env",
        impact="Proceed",
    )
    # DAH-4658: the reason of the zero-GPU scrape hold, so the cycle carries the last score the same way
    MISSING_GPUS_UNDER_RESET = MessageTemplate(
        event="GPUs missing from the scrape: the renter is resetting them",
        reason=MachineSpecMessages.SCRAPE_GPU_RESET_IN_PROGRESS.reason,
        severity="info",
        category="env",
        impact="Validation halted — no verdict this cycle, the previous result stands",
    )


class PostRentalGpuRecheckMessages:
    """DAH-4482 — the recheck a node owes after the rented GPU health read flagged it."""

    NO_MARKER = MessageTemplate(
        event="Post-rental GPU recheck not needed",
        reason="POST_RENTAL_GPU_RECHECK_NOT_NEEDED",
        severity="info",
        category="env",
        impact="Proceed",
    )
    INCONCLUSIVE = MessageTemplate(
        event="Post-rental GPU recheck gave no verdict",
        reason="POST_RENTAL_GPU_RECHECK_INCONCLUSIVE",
        severity="info",
        category="env",
        impact="Proceed; the recheck runs again next cycle.",
    )
    # a node back from a GPU dropout: no listing until the every-card test has passed. GPU_LOST, an availability
    # error: a failed cycle alone does not hide a node the backend still holds active, this entry does.
    WAITING_AFTER_GPU_LOSS = MessageTemplate(
        event="GPUs back; waiting for the load test on every card",
        reason="GPU_LOST",
        severity="error",
        category=AVAILABILITY_CATEGORY,
        impact="Not listed until every card has passed the load test; it runs again on the next check",
        remediation="Nothing to do while every GPU stays visible; the test runs again on the next check.",
    )
    PASSED = MessageTemplate(
        event="Post-rental GPU recheck passed",
        reason="POST_RENTAL_GPU_RECHECK_PASSED",
        severity="info",
        category="env",
        impact="Proceed",
    )
    FAILED = MessageTemplate(
        event="Post-rental GPU recheck failed",
        reason="POST_RENTAL_GPU_RECHECK_FAILED",
        severity="error",
        category="env",
        impact="Score set to 0",
        remediation=(
            "A GPU showed a fault (during a rental, or it dropped out), and after it at least one card failed the "
            "all-cards matmul or the kernel-fault probe. Check `nvidia-smi -q` and the host `dmesg` for NVRM "
            "Xid lines; reset the card once its processes stop (`nvidia-smi -r -i <index>`) or reboot the host, replace a card that still fails, "
            "and wait one cycle."
        ),
    )


class GpuClockLockMessages:
    OK = MessageTemplate(
        event="No stuck GPU clock lock",
        reason="GPU_CLOCK_LOCK_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )
    RESET = MessageTemplate(
        event="A GPU clock lock left by an ended rental was reset",
        reason="GPU_CLOCK_LOCK_RESET",
        severity="info",
        category="env",
        impact="Proceed",
    )
    STUCK = MessageTemplate(
        event="GPU clocks an ended rental locked could not be reset",
        reason="GPU_CLOCK_LOCK_STUCK",
        severity="warning",
        category="env",
        impact="Job skipped; score set to 0 until the clock reset succeeds",
        remediation="Make sure nvidia-smi -i <uuid> -rgc succeeds on every GPU of the host.",
    )


class GpuPowerLimitMessages:
    LIMIT_BELOW_DEFAULT = MessageTemplate(
        event="GPU power limit below default threshold",
        reason="GPU_POWER_LIMIT_BELOW_DEFAULT",
        severity="warning",
        category="policy",
        impact="Job skipped; score set to 0",
        remediation=(
            "Restore the GPU power limit to at least 80% of the default limit "
            "reported by NVML, or during a rental to at least 90% (or the limit "
            "the rental started on, if lower)."
        ),
    )
    DATA_INCOMPLETE_REJECTED = MessageTemplate(
        event="GPU power limit could not be read",
        reason="GPU_POWER_LIMIT_UNREADABLE",
        severity="warning",
        category="policy",
        impact="Job skipped; score set to 0",
        remediation="Ensure NVML exposes the current and default power limits for every GPU.",
    )
    LIMIT_OK = MessageTemplate(
        event="GPU power limit check passed",
        reason="GPU_POWER_LIMIT_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )
    # F-43: a kept 80 % tier reading whose clear is not confirmed (Redis failed): neither zero nor show stock
    TIER_STATE_UNKNOWN = MessageTemplate(
        event="GPU power limit at stock, but the validator could not clear its earlier tier reading",
        reason="GPU_POWER_TIER_STATE_UNKNOWN",
        severity="info",
        category="env",
        impact="Validation halted — no verdict this cycle, the previous result stands",
    )
    SKIPPED_ACTIVE_LIUM_FILLER = MessageTemplate(
        event="GPU power limit check skipped for active Lium default job",
        reason="GPU_POWER_LIMIT_SKIPPED_LIUM_FILLER",
        severity="info",
        category="policy",
        impact="Proceed; Lium lowered the limit for its own idle filler, node stays rentable",
    )
    RESTORED_STALE_CAP = MessageTemplate(
        event="Below-floor GPU power limits are Lium's own filler caps",
        reason="GPU_POWER_LIMIT_RESTORED_STALE_CAP",
        severity="warning",
        category="policy",
        impact="Proceed without penalty; stale caps past the grace period were restored to the pre-cap limit",
    )
    RESCUE_STATE_UNAVAILABLE = MessageTemplate(
        event="GPU power limit records unreadable, cannot rule out Lium's own cap",
        reason="GPU_POWER_LIMIT_STATE_UNAVAILABLE",
        severity="warning",
        category="env",
        impact="Proceed without penalty this cycle; the check re-runs once Redis answers again",
        remediation="Check the validator's Redis health.",
    )


class NvmlDigestMessages:
    DIGEST_MISMATCH = MessageTemplate(
        event="NVML library digest mismatch",
        reason="NVML_DIGEST_MISMATCH",
        severity="error",
        category="env",
        impact="Score set to 0; previous verification cleared",
        remediation="Reinstall the NVIDIA driver matching this version and ensure libnvidia-ml is not tampered.",
    )
    DIGEST_UNREAD = MessageTemplate(
        event="NVML library digest mismatch not confirmed",
        reason="NVML_DIGEST_UNREAD",
        severity="warning",
        category="env",
        impact="Score set to 0 for this cycle; verification kept",
        remediation=(
            "No action needed if the next check passes. "
            "If it repeats, reinstall the NVIDIA driver matching this version."
        ),
    )
    DRIVER_UNKNOWN = MessageTemplate(
        event="Unknown NVIDIA driver version",
        reason="NVML_DRIVER_UNKNOWN",
        severity="error",
        category="env",
        impact="Score set to 0 for this cycle",
        remediation="Update to a supported NVIDIA driver version. Your current driver version is not recognized.",
    )
    DRIVER_MISSING = MessageTemplate(
        event="NVIDIA driver version not reported",
        reason="NVML_DRIVER_MISSING",
        severity="error",
        category="env",
        impact="Score set to 0 for this cycle",
        remediation="Make sure `nvidia-smi` reports the driver version on the host.",
    )
    DIGEST_OK = MessageTemplate(
        event="NVML library digest verified",
        reason="NVML_DIGEST_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )


class SpecChangeMessages:
    SPEC_CHANGED = MessageTemplate(
        event="GPU inventory changed",
        reason="SPEC_CHANGED",
        severity="warning",
        category="env",
        impact="Verification reset; score set to 0",
        remediation="Keep GPU configuration stable between checks. If you added GPUs or took some out, wait: the node is "
        "verified with them in its next checks.",
    )
    SPEC_MODEL_CHANGED = MessageTemplate(
        event="Other GPUs of another model",
        reason="SPEC_CHANGED",
        severity="warning",
        category="env",
        impact="Node stays unverified; score set to 0",
        remediation=(
            "Restore this node's original GPUs or point it back to its original machine. To register another machine "
            "at the same IP and port, first free that address by updating the existing node's address or deleting "
            "the existing node. A rented node cannot be deleted."
        ),
    )
    SPEC_UNCHANGED = MessageTemplate(
        event="GPU inventory stable",
        reason="SPEC_UNCHANGED",
        severity="info",
        category="env",
        impact="Proceed",
    )


class GpuFingerprintMessages:
    # A set with cards outside the anchor (a full set of other cards is re-anchored, not this). Its what_we_saw
    # carries `anchor_hard_would_be`: ANCHOR_BROKEN.
    UUID_CHANGED = MessageTemplate(
        event="GPU fingerprints changed",
        reason="GPU_UUID_CHANGED",
        severity="warning",
        category="env",
        impact="Verification reset; score set to 0",
        remediation="Put in as many cards of the same model as before and make sure every GPU is visible. You can "
        "replace any or all of them: the node is verified again automatically and keeps its ID. When no rental is "
        "open, the same applies if you kept all the original GPUs and added more of the same model. If you "
        "replace GPUs and change the count at the same time, wait until no rental is open on the node, then remove "
        "it and add it again.",
    )
    # The scrape lists a strict subset of the anchored set. Transient by definition: the node
    # scores again on the first cycle that shows the full set.
    GPU_MISSING = MessageTemplate(
        event="GPU missing from the listed set",
        reason="GPU_MISSING",
        severity="warning",
        category="env",
        impact="Verification reset; score set to 0 until every listed GPU is visible again",
        remediation=(
            "One or more GPUs this node listed are not visible. Check `nvidia-smi -L` and `dmesg` on the host. "
            "The node scores again when the full set is back."
        ),
    )
    UUID_OK = MessageTemplate(
        event="GPU fingerprints stable",
        reason="GPU_UUID_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )


class BannedGpuMessages:
    UUID_EMPTY = MessageTemplate(
        event="No GPU fingerprints captured",
        reason="GPU_UUID_EMPTY",
        severity="info",
        category="env",
        impact="Proceed",
        remediation="Ensure the scrape script emits GPU UUIDs via nvidia-smi.",
    )
    GPU_BANNED = MessageTemplate(
        event="GPU model temporarily ineligible",
        reason="GPU_BANNED",
        severity="warning",
        category="policy",
        impact="Score set to 0; verification cleared",
        remediation="Swap to eligible GPUs or wait for policy updates before retrying validation.",
    )
    GPU_ALLOWED = MessageTemplate(
        event="GPU fingerprints allowed",
        reason="GPU_BANNED_CHECK_OK",
        severity="info",
        category="policy",
        impact="Proceed",
    )


class BannedProviderMessages:
    PROVIDER_BANNED = MessageTemplate(
        # every ban match lands here (hotkey, coldkey, node or one of its GPUs), whatever the ban was for
        event="Provider or a GPU on this node is banned",
        reason="PROVIDER_BANNED",
        severity="warning",
        category="policy",
        impact="Score set to 0; verification and active rentals retained",
        remediation="Contact Lium support to appeal the provider ban.",
    )
    PROVIDER_ALLOWED = MessageTemplate(
        event="Provider allowed",
        reason="PROVIDER_BANNED_CHECK_OK",
        severity="info",
        category="policy",
        impact="Proceed",
    )
    # DAH-2662: a mount that is not procfs sits on /proc/driver/nvidia/gpus, so the kernel's GPU
    # list cannot be read (the 2026-08-19 kit).
    KERNEL_GPU_VIEW_OVERLAID = MessageTemplate(
        event="A foreign mount covers the kernel's GPU list",
        reason="KERNEL_GPU_VIEW_OVERLAID",
        severity="warning",
        category="policy",
        impact="Score set to 0 while the mount is in place",
        remediation="Remove the mount over /proc/driver/nvidia/gpus on the host.",
    )


class HardwareIdentityMessages:
    SPOOFED = MessageTemplate(
        event="Host hardware identity does not match the hardware",
        reason="HARDWARE_IDENTITY_SPOOFED",
        severity="warning",
        category="policy",
        impact="Score set to 0 while the finding stands",
        remediation="Remove any mount or script over /sys/class/dmi/id on the host and in the executor "
        "container, and make sure every GPU NVML reports is listed in /proc/driver/nvidia/gpus.",
    )
    KERNEL_GPU_UUIDS_MISSING = MessageTemplate(
        event="The kernel's GPU list could not be read",
        reason="KERNEL_GPU_UUIDS_MISSING",
        severity="warning",
        category="policy",
        impact="Score set to 0 until the list is readable",
        remediation="Make /proc/driver/nvidia/gpus readable in the executor container (the NVIDIA driver "
        "must be loaded and the directory must not be hidden or replaced).",
    )
    OK = MessageTemplate(
        event="Host hardware identity ok",
        reason="HARDWARE_IDENTITY_OK",
        severity="info",
        category="policy",
        impact="Proceed",
    )


class ExecutorImageMessages:
    CURRENT = MessageTemplate(
        event="Executor image is current",
        reason="EXECUTOR_IMAGE_CURRENT",
        severity="info",
        category="policy",
        impact="Proceed",
    )
    SKIPPED = MessageTemplate(
        event="Executor image check skipped",
        reason="EXECUTOR_IMAGE_SKIPPED",
        severity="info",
        category="policy",
        impact="No image penalty this cycle",
    )
    OUTDATED = MessageTemplate(
        event="Executor image is outdated",
        reason="EXECUTOR_IMAGE_OUTDATED",
        severity="error",
        category="policy",
        impact="Free node: validation failed, off the rent list until the image is current",
    )
    # DAH-6845: a rented node on an OUTDATED image passes and keeps its incentive, so the event is a warning
    RENTED_OUTDATED = MessageTemplate(
        event="Executor image is outdated",
        reason="EXECUTOR_IMAGE_OUTDATED",
        severity="warning",
        category="policy",
        impact="Rental and incentive continue; update the image before the rental ends",
    )
    UNOFFICIAL = MessageTemplate(
        event="Executor is not an official build",
        reason="EXECUTOR_IMAGE_UNOFFICIAL",
        severity="error",
        category="policy",
        impact="Score set to 0 until the node runs the official executor image",
    )
    # the UNOFFICIAL verdict when no image digest was read (the scrape could not bind the executor's own container):
    # nothing showed a mismatch, so the provider is told the image could not be verified
    UNVERIFIED = MessageTemplate(
        event="Executor image could not be verified",
        reason="EXECUTOR_IMAGE_UNOFFICIAL",
        severity="error",
        category="policy",
        impact="Score set to 0 until the executor's image can be verified",
        remediation=UNVERIFIED_IMAGE_REMEDIATION,
    )


class SysboxRequiredMessages:
    SYSBOX_MISSING = MessageTemplate(
        event="Sysbox required for unrented executor",
        reason="SYSBOX_REQUIRED_MISSING",
        severity="warning",
        category="policy",
        impact="Score set to 0 for this cycle; verification is kept until repeated failures deactivate the executor",
        remediation="Install the sysbox runtime; unrented machines without sysbox are not allowed on the network.",
    )
    # DAH-3634: the probe's `docker run` was refused by the NVIDIA container hook, so no sysbox
    # verdict was measured and the node cannot start any GPU container. Same impact as
    # SYSBOX_MISSING (the check still fails, score 0); the reason code and the advice are truthful.
    # The call site prefixes the remediation with the probe's cause (dind_probe.DOCKER_RUN_CAUSES).
    # Same code as the executor updater's hold for this host condition (DAH-3481).
    NVIDIA_RUNTIME_MISMATCH = MessageTemplate(
        event="NVIDIA driver/library version mismatch on the host",
        reason="NVIDIA_RUNTIME_MISMATCH",
        severity="warning",
        category="runtime",
        impact="Score set to 0 for this cycle; verification is kept until repeated failures deactivate the executor",
        remediation=(
            "Reboot the host after the NVIDIA driver update, or reinstall the NVIDIA container toolkit. "
            "Sysbox was not measured; fix this first and the sysbox check runs again on the next cycle."
        ),
    )
    NVIDIA_CONTAINER_HOOK_FAILED = MessageTemplate(
        event="NVIDIA container hook refused the GPU container",
        reason="NVIDIA_CONTAINER_HOOK_FAILED",
        severity="warning",
        category="runtime",
        impact="Score set to 0 for this cycle; verification is kept until repeated failures deactivate the executor",
        remediation=(
            "Make `nvidia-smi` work on the host (reset or reboot), then reinstall the NVIDIA container "
            "toolkit; the sysbox check runs again on the next cycle."
        ),
    )
    # Only nvidia-cdi-hook prints this error: Docker routes --gpus through CDI (a driver, toolkit or Docker
    # update turns it on), and that hook cannot read config.json from inside a sysbox container.
    NVIDIA_HOOK_SPEC_UNREADABLE = MessageTemplate(
        event="NVIDIA container hook cannot read the container spec",
        reason="NVIDIA_HOOK_SPEC_UNREADABLE",
        severity="warning",
        category="runtime",
        impact="Score set to 0 for this cycle; verification is kept until repeated failures deactivate the executor",
        remediation=(
            "The GPUs work, but Docker starts them in NVIDIA's CDI mode, which does not work with sysbox. An NVIDIA "
            "or Docker update often turns it on. With no rented pods on the host, run `curl -fsSL "
            "https://raw.githubusercontent.com/Datura-ai/lium-io/main/neurons/executor/nvidia_docker_sysbox_setup.sh "
            "| sudo bash`: it turns CDI off and restarts Docker. The sysbox check runs again on the next cycle."
        ),
    )
    NVIDIA_TOOLKIT_CDI_MODE = MessageTemplate(
        event="NVIDIA container toolkit is in CDI mode",
        reason="NVIDIA_TOOLKIT_CDI_MODE",
        severity="warning",
        category="runtime",
        impact="Score set to 0 for this cycle; verification is kept until repeated failures deactivate the executor",
        remediation=(
            'Set mode = "auto" under [nvidia-container-runtime] in /etc/nvidia-container-runtime/config.toml '
            "then `sudo systemctl restart docker`; "
            "the sysbox check runs again on the next cycle."
        ),
    )
    # DAH-5844: the test container started but its sshd never answered and its log names no cause
    # (dind_probe.DIND_SSHD_NOT_READY), so nothing about sysbox was measured. Same impact as SYSBOX_MISSING.
    DIND_PROBE_UNREACHABLE = MessageTemplate(
        event="Sysbox test container never became reachable",
        reason="DIND_PROBE_UNREACHABLE",
        severity="warning",
        category="runtime",
        impact="Score set to 0 for this cycle; verification is kept until repeated failures deactivate the executor",
        remediation=(
            "Sysbox was not measured. Check that the node's mapped ports accept SSH from outside and that the "
            "host is not overloaded; the sysbox check runs again on the next cycle."
        ),
    )
    # The probe's `docker run` ended while the node still downloaded the test image (dind_probe names the image).
    DIND_IMAGE_PULL_UNFINISHED = MessageTemplate(
        event="Sysbox test image not downloaded in time",
        reason="DIND_IMAGE_PULL_UNFINISHED",
        severity="warning",
        category="runtime",
        impact="Score set to 0 for this cycle; verification is kept until repeated failures deactivate the executor",
        remediation="Sysbox was not measured; the sysbox check runs again on the next cycle.",
    )
    # Same reason code as SYSBOX_MISSING: the backend, the provider portal and the docs already treat it as
    # "up but not listed"; the event and the remediation say what is wrong.
    SYSBOX_OUTDATED = MessageTemplate(
        event="Sysbox older than the minimum on an unrented executor",
        reason="SYSBOX_REQUIRED_MISSING",
        severity="warning",
        category="policy",
        impact="Score set to 0 for this cycle; verification is kept until repeated failures deactivate the executor",
        remediation="Re-run the executor installer (nvidia_docker_sysbox_setup.sh) while the node has no rental.",
    )
    SYSBOX_OUTDATED_RENTED = MessageTemplate(
        event="Sysbox older than the minimum on a rented executor",
        reason="SYSBOX_BELOW_MINIMUM_VERSION",
        severity="error",
        # an availability error: the backend hides the node and refuses new rentals, a rental on it runs on
        category=AVAILABILITY_CATEGORY,
        impact="Node hidden and not rentable until its Sysbox is at the minimum version (a running rental is kept)",
        remediation="Re-run the executor installer (nvidia_docker_sysbox_setup.sh) once the current rental ends.",
    )
    SYSBOX_OK = MessageTemplate(
        event="Sysbox requirement satisfied",
        reason="SYSBOX_REQUIRED_OK",
        severity="info",
        category="policy",
        impact="Proceed",
    )


class NeedrestartGuardMessages:
    MISSING = MessageTemplate(
        event="Host apt can restart the container runtime under running pods",
        reason="NEEDRESTART_GUARD_MISSING",
        severity="warning",
        category="env",
        impact="Proceed; score not changed",
        remediation=(
            "An apt upgrade's needrestart may restart sysbox, Docker, containerd or the NVIDIA fabric manager "
            "under running pods, which breaks those pods. Hosts set up before 16 Nov 2026 lack the guard. Create "
            "/etc/needrestart/conf.d/lium-container-runtime.conf containing these five lines: "
            "$nrconf{override_rc}->{qr(^sysbox)} = 0; "
            "$nrconf{override_rc}->{qr(^docker)} = 0; "
            "$nrconf{override_rc}->{qr(^containerd)} = 0; "
            "$nrconf{override_rc}->{qr(^nvidia-fabricmanager)} = 0; "
            "$nrconf{override_rc}->{qr(^nvidia-persistenced)} = 0; "
            "(one per line). Writing the file restarts nothing."
        ),
    )
    WRITTEN = MessageTemplate(
        event="Host needrestart guard added",
        reason="NEEDRESTART_GUARD_WRITTEN",
        severity="info",
        category="env",
        impact="Proceed",
    )
    UNKNOWN = MessageTemplate(
        event="Host needrestart guard not reported",
        reason="NEEDRESTART_GUARD_UNKNOWN",
        severity="info",
        category="env",
        impact="Proceed",
    )
    OK = MessageTemplate(
        event="Host needrestart guard ok",
        reason="NEEDRESTART_GUARD_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )


class SysboxUpgradeMessages:
    OK = MessageTemplate(
        event="Sysbox not older than the setup script installs",
        reason="SYSBOX_UPGRADE_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )
    OUTDATED = MessageTemplate(
        event="Sysbox older than the setup script installs",
        reason="SYSBOX_UPGRADE_OUTDATED",
        severity="info",
        category="env",
        impact="Proceed; score not changed",
        remediation="Re-run the executor installer (nvidia_docker_sysbox_setup.sh) while the node has no rental.",
    )
    LAUNCHED = MessageTemplate(
        event="Sysbox upgrade started on the host",
        reason="SYSBOX_UPGRADE_LAUNCHED",
        severity="info",
        category="env",
        impact="Proceed; the executor restarts within minutes",
    )
    LAUNCH_FAILED = MessageTemplate(
        event="Sysbox upgrade could not be started on the host",
        reason="SYSBOX_UPGRADE_LAUNCH_FAILED",
        severity="warning",
        category="env",
        impact="Proceed; score not changed",
        remediation=OUTDATED.remediation,
    )


class SysboxLayerResetMessages:
    OUTDATED = MessageTemplate(
        event="Host boot-time layer reset missing or old",
        reason="SYSBOX_LAYER_RESET_OUTDATED",
        severity="info",
        category="env",
        impact="Proceed; score not changed",
        remediation=(
            "After a power loss or hard reset, rented pods on this host come back with their files owned by the "
            "host's root, so sudo and apt fail inside them. Run `sudo bash nvidia_docker_sysbox_setup.sh "
            "--install-layer-reset` from lium-io neurons/executor on the host: it installs "
            "lium-sysbox-layer-reset.service, runs nothing and restarts nothing."
        ),
    )
    INSTALLED = MessageTemplate(
        event="Host boot-time layer reset installed",
        reason="SYSBOX_LAYER_RESET_INSTALLED",
        severity="info",
        category="env",
        impact="Proceed",
    )
    INSTALL_FAILED = MessageTemplate(
        event="Host boot-time layer reset could not be installed",
        reason="SYSBOX_LAYER_RESET_INSTALL_FAILED",
        severity="warning",
        category="env",
        impact="Proceed; score not changed",
        remediation=OUTDATED.remediation,
    )
    # the setup script's own "skipped <reason>": the host cannot run it (no systemd, ...), so installing again would
    # skip again; the reason is in what_we_saw["install"]
    INSTALL_SKIPPED = MessageTemplate(
        event="Host boot-time layer reset not installable on this host",
        reason="SYSBOX_LAYER_RESET_INSTALL_SKIPPED",
        severity="info",
        category="env",
        impact="Proceed; score not changed",
    )
    REMOVE_PENDING = MessageTemplate(
        event="Host boot-time layer reset to be removed",
        reason="SYSBOX_LAYER_RESET_REMOVE_PENDING",
        severity="info",
        category="env",
        impact="Proceed",
    )
    REMOVED = MessageTemplate(
        event="Host boot-time layer reset removed",
        reason="SYSBOX_LAYER_RESET_REMOVED",
        severity="info",
        category="env",
        impact="Proceed",
    )
    REMOVE_FAILED = MessageTemplate(
        event="Host boot-time layer reset could not be removed",
        reason="SYSBOX_LAYER_RESET_REMOVE_FAILED",
        severity="warning",
        category="env",
        impact="Proceed; score not changed",
        remediation=(
            "Run `sudo bash nvidia_docker_sysbox_setup.sh --remove-layer-reset` from lium-io neurons/executor on the "
            "host: it removes lium-sysbox-layer-reset.service and Docker's drop-in for it, and restarts nothing. If it "
            "reports recovery_needed, a cut-off reset left setuid bits to restore: with Docker stopped, run "
            "`sudo python3 -I /usr/local/sbin/lium-sysbox-layer-reset --replay-only`, then remove again."
        ),
    )
    UNKNOWN = MessageTemplate(
        event="Host boot-time layer reset not reported",
        reason="SYSBOX_LAYER_RESET_UNKNOWN",
        severity="info",
        category="env",
        impact="Proceed",
    )
    OK = MessageTemplate(
        event="Host boot-time layer reset ok",
        reason="SYSBOX_LAYER_RESET_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )


class HostKtlsBlockMessages:
    OFF = MessageTemplate(
        event="Host TLS module check disabled",
        reason="HOST_KTLS_BLOCK_OFF",
        severity="info",
        category="env",
        impact="Proceed",
    )
    STATE = MessageTemplate(
        event="Host TLS module state",
        reason="HOST_KTLS_BLOCK_STATE",
        severity="info",
        category="env",
        impact="Proceed",
    )


class SysboxRuntimeWrapperMessages:
    OUTDATED = MessageTemplate(
        event="Host Sysbox runtime wrapper missing or old",
        reason="SYSBOX_RUNTIME_WRAPPER_OUTDATED",
        severity="info",
        category="env",
        impact="Proceed; score not changed",
        remediation=(
            "A Sysbox start that fails can leave a pod's files shifted, so its next start has no sudo or apt. Run "
            "`sudo bash nvidia_docker_sysbox_setup.sh --install-runtime-wrapper` from lium-io neurons/executor on the "
            "host: it installs lium-sysbox-runc as Docker's sysbox-runc runtime and reloads Docker; it restarts no "
            "container."
        ),
    )
    INSTALLED = MessageTemplate(
        event="Host Sysbox runtime wrapper installed",
        reason="SYSBOX_RUNTIME_WRAPPER_INSTALLED",
        severity="info",
        category="env",
        impact="Proceed",
    )
    INSTALL_FAILED = MessageTemplate(
        event="Host Sysbox runtime wrapper could not be installed",
        reason="SYSBOX_RUNTIME_WRAPPER_INSTALL_FAILED",
        severity="warning",
        category="env",
        impact="Proceed; score not changed",
        remediation=OUTDATED.remediation,
    )
    REMOVE_PENDING = MessageTemplate(
        event="Host Sysbox runtime wrapper to be removed",
        reason="SYSBOX_RUNTIME_WRAPPER_REMOVE_PENDING",
        severity="info",
        category="env",
        impact="Proceed",
    )
    REMOVED = MessageTemplate(
        event="Host Sysbox runtime wrapper removed",
        reason="SYSBOX_RUNTIME_WRAPPER_REMOVED",
        severity="info",
        category="env",
        impact="Proceed",
    )
    REMOVE_FAILED = MessageTemplate(
        event="Host Sysbox runtime wrapper could not be removed",
        reason="SYSBOX_RUNTIME_WRAPPER_REMOVE_FAILED",
        severity="warning",
        category="env",
        impact="Proceed; score not changed",
        remediation=(
            "Run `sudo bash nvidia_docker_sysbox_setup.sh --remove-runtime-wrapper` from lium-io neurons/executor on "
            "the host: it points Docker's sysbox-runc runtime back at sysbox-runc and reloads Docker."
        ),
    )
    SHIFTED_BACK = MessageTemplate(
        event="A pod's files were shifted back before its start",
        reason="SYSBOX_RUNTIME_WRAPPER_SHIFTED_BACK",
        severity="info",
        category="env",
        impact="Proceed",
    )
    CREATE_REFUSED = MessageTemplate(
        event="A pod start was refused: its files could not be shifted back",
        reason="SYSBOX_RUNTIME_WRAPPER_CREATE_REFUSED",
        severity="warning",
        category="env",
        impact="Proceed; score not changed",
    )
    UNRESOLVED = MessageTemplate(
        event="The Sysbox runtime wrapper could not check a pod's files",
        reason="SYSBOX_RUNTIME_WRAPPER_UNRESOLVED",
        severity="info",
        category="env",
        impact="Proceed",
    )
    UNKNOWN = MessageTemplate(
        event="Host Sysbox runtime wrapper not reported",
        reason="SYSBOX_RUNTIME_WRAPPER_UNKNOWN",
        severity="info",
        category="env",
        impact="Proceed",
    )
    OK = MessageTemplate(
        event="Host Sysbox runtime wrapper ok",
        reason="SYSBOX_RUNTIME_WRAPPER_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )


class PidHostRequiredMessages:
    MISSING = MessageTemplate(
        event="Executor not in the host PID namespace",
        reason="EXECUTOR_PID_HOST_MISSING",
        severity="warning",
        category="policy",
        impact="Score set to 0 for this cycle; verification is kept until repeated failures deactivate the executor",
        remediation=(
            "The executor must run with pid: host (see docker-compose.app.yml); encrypted pod backups and "
            "restores cannot run. Standard stack (one-time updater move, then wait 5 minutes): cd "
            "~/compute-subnet/neurons/executor && git pull && docker compose pull watchtower && docker compose "
            "up -d watchtower. Custom stack: docker compose -f docker-compose.app.yml up -d --force-recreate."
        ),
    )
    RENTED_WARNING = MessageTemplate(
        event="Executor not in the host PID namespace",
        reason="EXECUTOR_PID_HOST_MISSING",
        severity="warning",
        category="policy",
        impact="Warning only while the node is rented: score and incentive unchanged",
        remediation=(
            "The executor must run with pid: host (see docker-compose.app.yml); encrypted pod backups and "
            "restores cannot run. Standard stack (one-time updater move, then wait 5 minutes): cd "
            "~/compute-subnet/neurons/executor && git pull && docker compose pull watchtower && docker compose "
            "up -d watchtower. Custom stack: docker compose -f docker-compose.app.yml up -d --force-recreate."
        ),
    )
    OK = MessageTemplate(
        event="Executor PID namespace check passed",
        reason="EXECUTOR_PID_HOST_OK",
        severity="info",
        category="policy",
        impact="Proceed",
    )


class HostPidMaxMessages:
    # DAH-7041: the create refuses every rental on this host (docker_service HOST_READ_PID_MAX_STEP)
    UNUSABLE = MessageTemplate(
        event="Host kernel.pid_max is not usable for a rental",
        reason="HOST_PID_MAX_UNUSABLE",
        severity="error",
        # an availability error: the backend hides the node and refuses new rentals, a rental on it runs on
        category=AVAILABILITY_CATEGORY,
        impact="Verification failed; node hidden and not rentable until the host reports a usable kernel.pid_max "
        "(a running rental is kept)",
        remediation=(
            "Every rental on this node is refused: `cat /proc/sys/kernel/pid_max` over the executor's SSH must print "
            "one number and nothing else (the Linux default is 4194304 on 64-bit hosts). Check that the root shell "
            "prints no banner or profile text for a command, and that sysctl kernel.pid_max has not been lowered."
        ),
    )
    NOT_READ = MessageTemplate(
        event="Host kernel.pid_max not read this cycle",
        reason="HOST_PID_MAX_NOT_READ",
        severity="info",
        category="policy",
        impact="Proceed; the read got no answer, which says nothing about the host's setting",
    )
    OK = MessageTemplate(
        event="Host kernel.pid_max is usable for a rental",
        reason="HOST_PID_MAX_OK",
        severity="info",
        category="policy",
        impact="Proceed",
    )


class RentalNetworkMessages:
    # the create refuses every rental on a lium-rentals network that is not an isolated bridge
    UNUSABLE = MessageTemplate(
        event="The lium-rentals Docker network is not usable for a rental",
        reason="RENTAL_NETWORK_UNUSABLE",
        severity="error",
        category=AVAILABILITY_CATEGORY,
        impact="Verification failed; node hidden and not rentable until the lium-rentals network is recreated "
        "(a running rental is kept)",
        remediation=(
            "Every rental on this node is refused: the lium-rentals network must be a bridge with inter-container "
            "traffic off. While no Lium pod or filler container exists, running or stopped, run "
            "`docker network rm lium-rentals`; "
            "the validator recreates it at the next rental, or create it yourself with `docker network create -d "
            "bridge -o com.docker.network.bridge.enable_icc=false lium-rentals` (add "
            "`-o com.docker.network.driver.mtu=<MTU>` if the uplink MTU is below 1500)."
        ),
    )
    NOT_READ = MessageTemplate(
        event="The lium-rentals Docker network not read this cycle",
        reason="RENTAL_NETWORK_NOT_READ",
        severity="info",
        category="policy",
        impact="Proceed; the read got no answer, which says nothing about the network",
    )
    OK = MessageTemplate(
        event="The lium-rentals Docker network is usable for a rental",
        reason="RENTAL_NETWORK_OK",
        severity="info",
        category="policy",
        impact="Proceed",
    )


class HostIpForwardMessages:
    # with forwarding off Docker gives every pod a network that reaches nothing ("IPv4 forwarding is disabled")
    DISABLED = MessageTemplate(
        event="Host IPv4 forwarding is disabled; rental pods get no network",
        reason="HOST_IP_FORWARD_DISABLED",
        severity="error",
        category=AVAILABILITY_CATEGORY,
        impact="Verification failed; node hidden and not rentable while the host answers forwarding off, listed "
        "again on the first cycle that reads it on (a running rental is kept)",
        remediation=(
            "Every rental on this node fails: net.ipv4.ip_forward is 0, so containers cannot reach the network "
            '(Docker warns "IPv4 forwarding is disabled. Networking will not work."). Enable it with '
            "`sysctl -w net.ipv4.ip_forward=1` and keep it across reboots with `net.ipv4.ip_forward = 1` in "
            "/etc/sysctl.d/99-ip-forward.conf, and check that no other sysctl file or firewall tool sets it back to 0."
        ),
    )
    NOT_READ = MessageTemplate(
        event="Host IPv4 forwarding not read this cycle",
        reason="HOST_IP_FORWARD_NOT_READ",
        severity="info",
        category="policy",
        impact="Proceed; the read got no answer, which says nothing about the host's setting",
    )
    OK = MessageTemplate(
        event="Host IPv4 forwarding is enabled",
        reason="HOST_IP_FORWARD_OK",
        severity="info",
        category="policy",
        impact="Proceed",
    )


class SystemDiskMessages:
    FAILED = MessageTemplate(
        event="The host's system disk failed",
        reason="SYSTEM_DISK_FAILED",
        severity="error",
        category=AVAILABILITY_CATEGORY,
        impact="Verification failed; score 0, node inactive, no new rentals (a running pod is kept)",
        remediation=(
            "Reading the host's own files gave an I/O error, or the kernel turned the system disk read-only. A reboot "
            "does not repair it. Check `dmesg` for the disk and replace it. The node comes back by itself once this "
            "check passes."
        ),
    )
    NOT_READ = MessageTemplate(
        event="Host system disk not read this cycle",
        reason="SYSTEM_DISK_NOT_READ",
        severity="info",
        category="policy",
        impact="Proceed; the read got no answer, which says nothing about the disk",
    )
    OK = MessageTemplate(
        event="Host system disk answers",
        reason="SYSTEM_DISK_OK",
        severity="info",
        category="policy",
        impact="Proceed",
    )


class DuplicateExecutorMessages:
    DUPLICATE = MessageTemplate(
        event="Duplicate executor registration",
        reason="EXECUTOR_DUPLICATE",
        severity="warning",
        category="policy",
        impact="Score set to 0; verification cleared",
        remediation="Ensure every executor has a unique UUID and deregister duplicates before retrying.",
    )
    UNIQUE = MessageTemplate(
        event="Executor registration unique",
        reason="EXECUTOR_NOT_DUPLICATE",
        severity="info",
        category="policy",
        impact="Proceed",
    )
    ACROSS_MINERS = MessageTemplate(
        event="Executor also scored under another miner this cycle",
        reason="EXECUTOR_DUPLICATE_ACROSS_MINERS",
        severity="warning",
        category="policy",
        impact="Score set to 0 for this cycle; the other miner keeps it",
        remediation="One machine earns under one miner per cycle. Register it under one miner only.",
    )
    GPU_ALIAS = MessageTemplate(
        event="GPU also reported by another executor of this miner this cycle",
        reason="EXECUTOR_GPU_ALIAS",
        severity="warning",
        category="policy",
        impact="Score set to 0 for this cycle; the other executor keeps it",
        remediation="Each physical GPU earns under one executor. Register every machine once.",
    )


class ProviderMaintenanceMessages:
    IN_WINDOW = MessageTemplate(
        event="Node in a provider maintenance window",
        reason="PROVIDER_MAINTENANCE",
        severity="warning",
        category="policy",
        impact="Score set to 0 for this cycle; verification kept",
        remediation="The provider scheduled maintenance on this node; it is validated as usual once the window ends.",
    )
    NONE = MessageTemplate(
        event="Node not in a provider maintenance window",
        reason="PROVIDER_MAINTENANCE_NONE",
        severity="info",
        category="policy",
        impact="Proceed",
    )


class CollateralStatusMessages:
    DEPOSITED = MessageTemplate(
        event="Collateral verified",
        reason="COLLATERAL_OK",
        severity="info",
        category="policy",
        impact="None; collateral has no score effect",
    )
    NOT_DEPOSITED = MessageTemplate(
        event="No collateral deposited",
        reason="COLLATERAL_MISSING",
        severity="info",
        category="policy",
        impact="None; collateral has no score effect",
    )
    READ_FAILED = MessageTemplate(
        event="Collateral read failed",
        reason="COLLATERAL_READ_FAILED",
        severity="info",
        category="policy",
        impact="None; the last known collateral status is reported, or none deposited when there is none",
    )


class LoginUserMessages:
    ROOT = MessageTemplate(
        event="Validator logged in as root",
        reason="LOGIN_USER_ROOT",
        severity="info",
        category="policy",
        impact="Proceed",
    )
    NOT_ROOT = MessageTemplate(
        event="Executor SSH user must be root",
        reason="LOGIN_USER_NOT_ROOT",
        severity="error",
        category="policy",
        impact="Verification failed; the node is not validated while its SSH login is not root",
        remediation="Run the executor from the standard image, which logs the validator in as root.",
    )


class NodeAccountMessages:
    MATCH = MessageTemplate(
        event="Node is the one its account registered",
        reason="NODE_ACCOUNT_OK",
        severity="info",
        category="policy",
        impact="Proceed",
    )
    SKIPPED = MessageTemplate(
        event="Node account check not applicable",
        reason="NODE_ACCOUNT_SKIPPED",
        severity="info",
        category="policy",
        impact="Proceed",
    )
    MISMATCH = MessageTemplate(
        event="Node at this address is not the one its account registered",
        reason="NODE_ACCOUNT_MISMATCH",
        severity="error",
        # an availability error: the backend hides the node and refuses new rentals, a rental on it runs on
        category=AVAILABILITY_CATEGORY,
        impact="Verification failed; node hidden and not rentable while the mismatch stands (a running rental is "
        "kept)",
        remediation="Point the node's hostname at the machine registered under this account, or register the node again.",
    )
    # DAH-6539: the address leads to a machine set up for another account
    BINDING_MISMATCH = MessageTemplate(
        event="Node at this address is not set up for the account that lists it",
        reason="NODE_ACCOUNT_MISMATCH",
        severity="error",
        # an availability error: the backend hides the node and refuses new rentals, a rental on it runs on
        category=AVAILABILITY_CATEGORY,
        impact="Verification failed; node hidden and not rentable while the mismatch stands (a running rental is "
        "kept)",
        remediation="Ensure this address reaches a node configured for this account, update the node if needed, and retry "
        "verification.",
    )
    # DAH-6539: the read of the node's account files failed, timed out or closed without an exit status
    BINDING_UNVERIFIED = MessageTemplate(
        event="Node account ownership could not be verified at this address",
        reason="NODE_ACCOUNT_UNVERIFIED",
        severity="error",
        # an availability error: hidden and not rentable until a cycle reads the files, a running rental runs on
        category=AVAILABILITY_CATEGORY,
        impact="Verification failed; node hidden and not rentable until the next check reads it (a running rental "
        "is kept)",
        remediation="The validator could not read this node's account files over SSH. Make sure the executor is up "
        "and reachable at this address; the node is listed again after the next successful check.",
    )


class StaleContainerCleanupMessages:
    CLEANED = MessageTemplate(
        event="Stale container cleanup complete",
        reason="STALE_CLEANUP_DONE",
        severity="info",
        category="prep",
        impact="Proceed",
    )
    RENTED_LIST_UNKNOWN = MessageTemplate(
        event="Stale container removal skipped: rented list empty or unknown",
        reason="STALE_CLEANUP_RENTED_LIST_UNKNOWN",
        severity="warning",
        category="prep",
        impact="No rental container removed this cycle; live pods and fillers are left alone",
    )
    TIMED_OUT = MessageTemplate(
        event="Stale container cleanup timed out",
        reason="STALE_CLEANUP_TIMED_OUT",
        severity="warning",
        category="prep",
        impact="Cleanup stopped for this cycle; the rest of the validation runs",
        remediation="Docker on the node answers slowly; check that dockerd is responsive.",
    )


class CustomBuildOrphanSweepMessages:
    """DAH-2211 — Phase 3.4(ii) — periodic GC of `lium-build-*` image+scratch
    orphans left behind by validator crashes / aborted releases. The happy
    path (inline cleanup at pod release) means this sweep usually finds
    nothing."""

    SKIPPED = MessageTemplate(
        event="Custom build orphan sweep skipped (cadence)",
        reason="CUSTOM_BUILD_SWEEP_SKIPPED",
        severity="info",
        category="prep",
        impact="Proceed",
    )
    SWEPT = MessageTemplate(
        event="Custom build orphan sweep complete",
        reason="CUSTOM_BUILD_SWEEP_DONE",
        severity="info",
        category="prep",
        impact="Proceed",
    )


class RentalEgressGuardMessages:
    """Link-local egress drop for the rental network (see checks/rental_egress_guard.py)."""

    SKIPPED = MessageTemplate(
        event="Rental egress guard skipped",
        reason="RENTAL_EGRESS_GUARD_SKIPPED",
        severity="info",
        category="prep",
        impact="Proceed",
    )
    APPLIED = MessageTemplate(
        event="Rental egress guard applied",
        reason="RENTAL_EGRESS_GUARD_APPLIED",
        severity="info",
        category="prep",
        impact="Proceed",
    )
    NOT_APPLIED = MessageTemplate(
        event="Rental egress guard not applied",
        reason="RENTAL_EGRESS_GUARD_NOT_APPLIED",
        severity="warning",
        category="prep",
        impact="Proceed; retried at the next interval",
    )
    # An executor that applies the rules itself: the validator only reads them back.
    PRESENT = MessageTemplate(
        event="Rental egress rules in place",
        reason="RENTAL_EGRESS_GUARD_PRESENT",
        severity="info",
        category="prep",
        impact="Proceed",
    )
    NOT_READ = MessageTemplate(
        event="Rental egress rules could not be read",
        reason="RENTAL_EGRESS_GUARD_NOT_READ",
        severity="warning",
        category="prep",
        impact="Proceed; read again at the next interval",
    )
    MISSING = MessageTemplate(
        event="Rental egress rules missing on this node",
        reason="RENTAL_EGRESS_RULES_MISSING",
        severity="error",
        # an availability error: no new rental is placed on the node, a running rental is kept
        category=AVAILABILITY_CATEGORY,
        impact="Not rentable until the executor's rental network rules are back (a running rental is kept)",
        remediation="The executor puts these rules back itself: when it starts, whenever a rental network or rental "
        "container starts, and every 10 minutes (30 seconds after a failed try). Restarting the executor container "
        "(docker restart with its name from docker ps) applies them at once. Its log says RENTAL_EGRESS_APPLIED when "
        "they went in and RENTAL_EGRESS_NOT_APPLIED with the reason when they did not; the node is listed again on "
        "the next check that finds them. Write to support with that log line if the log shows "
        "RENTAL_EGRESS_NOT_APPLIED, or if this error stays for more than 30 minutes while it shows "
        "RENTAL_EGRESS_APPLIED (then a host firewall rule ahead of Docker's own likely lets rental traffic past them).",
    )


class InspectorMessages:
    SKIPPED = MessageTemplate(
        event="Inspector validation skipped",
        reason="INSPECTOR_SKIPPED_NOT_RENTED",
        severity="info",
        category="runtime",
        impact="No active customer rental on this executor",
    )
    CLEAN = MessageTemplate(
        event="Inspector validation clean",
        reason="INSPECTOR_CLEAN",
        severity="info",
        category="runtime",
        impact="No malicious findings reported",
    )
    COLLECTOR_RECENTLY_STARTED = MessageTemplate(
        event="Inspector collector recently started",
        reason="INSPECTOR_COLLECTOR_RECENTLY_STARTED",
        severity="warning",
        category="runtime",
        impact="Collection window may be incomplete; possible evasion",
        remediation="Review collector uptime before trusting a clean result.",
    )
    COLLECTOR_NOT_RUNNING = MessageTemplate(
        event="Inspector collector not running",
        reason="INSPECTOR_COLLECTOR_NOT_RUNNING",
        severity="warning",
        category="runtime",
        impact="No collector telemetry; possible evasion",
        remediation="Verify the collector process is running and reachable.",
    )
    CANARY_FAILED = MessageTemplate(
        event="Inspector canary check failed",
        reason="INSPECTOR_CANARY_FAILED",
        severity="warning",
        category="runtime",
        impact="Canary check failed; result not trustworthy",
        remediation="Investigate collector integrity and libinspector canary state.",
    )
    MALICIOUS_FINDINGS = MessageTemplate(
        event="Inspector malicious findings detected",
        reason="INSPECTOR_MALICIOUS_FINDINGS",
        severity="warning",
        category="runtime",
        impact="Provider-origin findings recorded; score unchanged",
        remediation="Review the verdict's evidence; findings are recorded only, no score or marketplace effect.",
    )
    PLATFORM_ORIGIN_ONLY = MessageTemplate(
        event="Inspector findings were the platform's own execs",
        reason="INSPECTOR_PLATFORM_ORIGIN_ONLY",
        severity="info",
        category="runtime",
        impact="Only validator/executor execs seen (sshd ancestry lost on this host); nothing provider-side",
    )
    VALIDATION_ERROR = MessageTemplate(
        event="Inspector validation error",
        reason="INSPECTOR_VALIDATION_ERROR",
        severity="warning",
        category="runtime",
        impact="Inspector result unavailable; score unchanged",
        remediation="Check libinspector installation and executor SSH process logs.",
    )
    UNREADABLE = MessageTemplate(
        event="Inspector executor response unreadable",
        reason="INSPECTOR_UNREADABLE",
        severity="warning",
        category="runtime",
        impact="Inspector result unavailable on this executor; score unchanged; the node is counted as unreadable, not as clean",
        remediation=(
            "The inspector_executor.py --interactive stdout line for this command was not one JSON "
            "object (payload_head / json_error_pos say where it broke; payload_terminated=false "
            "means the line was cut at EOF or at the size cap). Check the executor container logs "
            "for what else wrote to its stdout, and the response size against "
            "INSPECTOR_RESPONSE_MAX_BYTES."
        ),
    )
    FAILED_LIB_MISMATCH = MessageTemplate(
        event="Inspector libinspector.so mismatch",
        reason="INSPECTOR_FAILED_LIB_MISMATCH",
        severity="warning",
        category="runtime",
        impact="Inspector result unavailable; score unchanged",
        remediation=(
            "The executor's libinspector.so SHA256 does not match the validator's. "
            "Verify both sides ship the same libinspector build and restart the executor "
            "container (docker compose restart) if it does not."
        ),
    )
    FAILED_SSH_TRANSPORT = MessageTemplate(
        event="Inspector SSH transport failed",
        reason="INSPECTOR_FAILED_SSH_TRANSPORT",
        severity="warning",
        category="runtime",
        impact="Inspector result unavailable; score unchanged",
        remediation=(
            "Validator could not reach the executor over SSH. Verify the executor is running "
            "and reachable on its SSH port, and that the validator's SSH key is present in the "
            "executor's authorized_keys."
        ),
    )
    FAILED_EXECUTOR_CRASH = MessageTemplate(
        event="Inspector executor crashed",
        reason="INSPECTOR_FAILED_EXECUTOR_CRASH",
        severity="warning",
        category="runtime",
        impact="Inspector result unavailable; score unchanged",
        remediation=(
            "The inspector_executor.py process exited before completing the interactive session. "
            "Check executor container logs (docker logs <executor-container>) for tracebacks."
        ),
    )
    FAILED_CIPHER_REJECTED = MessageTemplate(
        event="Inspector cipher rejected",
        reason="INSPECTOR_FAILED_CIPHER_REJECTED",
        severity="warning",
        category="runtime",
        impact="Inspector result unavailable; score unchanged",
        remediation=(
            "The executor returned a response that the validator's libinspector.so rejected. "
            "Verify the executor's libinspector.so SHA256 matches the validator's, and restart "
            "the executor container (docker compose restart) if it does not."
        ),
    )
    FAILED_TIMEOUT = MessageTemplate(
        event="Inspector interactive command timed out",
        reason="INSPECTOR_FAILED_TIMEOUT",
        severity="warning",
        category="runtime",
        impact="Inspector result unavailable; score unchanged",
        remediation=(
            "The inspector_executor.py REPL did not respond within the configured timeout. "
            "Check for host load, stuck collector startup, or OOM on the executor."
        ),
    )
    FAILED_INTERACTIVE = MessageTemplate(
        event="Inspector executor command failed",
        reason="INSPECTOR_FAILED_INTERACTIVE",
        severity="warning",
        category="runtime",
        impact="Inspector result unavailable; score unchanged",
        remediation=(
            "The executor REPL returned an error for a handshake, collect, or collector command. "
            "Read executor_stderr in the validation event and inspect libinspector on the executor."
        ),
    )


class CheckScheduleMessages:
    MEASUREMENT_REUSED = MessageTemplate(
        event="Check not run: its last measurement stands",
        reason="CHECK_MEASUREMENT_REUSED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )


class TenantEnforcementMessages:
    HALF_STARTED_STOPS_RETRIED = MessageTemplate(
        event="Pending stops of half-started pods retried",
        reason="HALF_STARTED_STOPS_RETRIED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    MISSING_GPU_LINKS_CHECKED = MessageTemplate(
        event="Containers refused for a missing GPU link started",
        reason="MISSING_GPU_LINKS_CHECKED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    NOT_RENTED = MessageTemplate(
        event="Executor not rented",
        reason="EXECUTOR_NOT_RENTED",
        severity="info",
        category="policy",
        impact="Proceed",
    )
    STILL_NOT_RENTED = MessageTemplate(
        event="Executor still not rented after the parallel checks",
        reason="EXECUTOR_STILL_NOT_RENTED",
        severity="info",
        category="policy",
        impact="Proceed",
    )
    POD_NOT_RUNNING = MessageTemplate(
        event="Pod not running",
        reason="POD_NOT_RUNNING",
        severity="error",
        category="runtime",
        impact="Score set to 0; verification cleared",
        remediation="Start container and ensure it stays healthy.",
    )
    POD_CONTAINER_REPLACED = MessageTemplate(
        event="Another container runs under the rented pod's name",
        reason="POD_CONTAINER_REPLACED",
        severity="error",
        category="runtime",
        impact="Score set to 0; verification cleared",
        remediation=(
            "The container running under the pod's name is not the one created for the pod. Leave the pod's own"
            " container in place; never rename, recreate or replace it."
        ),
    )
    REBOOT_FAILED_HOST_FAULT = MessageTemplate(
        event="Host cannot start a GPU container after a failed pod reboot",
        reason="REBOOT_FAILED_HOST_FAULT",
        severity="error",
        category="runtime",
        impact="Score set to 0; verification cleared; executor inactive until the host passes again",
        remediation=(
            "Run `docker run --rm --gpus all <image> nvidia-smi -L` on the host and fix the Docker daemon or"
            " the NVIDIA container runtime; check `dmesg` for Xid errors and reboot if a GPU is lost."
        ),
    )
    POD_RESTARTING = MessageTemplate(
        event="Pod restarting under its own restart policy",
        reason="POD_RESTARTING",
        severity="warning",
        category="runtime",
        impact="No verdict for this cycle - verification kept",
        remediation=(
            "The pod is restarting under its restart policy; the host cannot tell whether the renter's process or "
            "the host caused the exits."
        ),
    )
    STALE_POD_NOT_RUNNING = MessageTemplate(
        event="Stale rented pod not running signal skipped",
        reason="STALE_POD_NOT_RUNNING",
        severity="info",
        category="runtime",
        impact="No reset sent because backend no longer considers the pod rental active",
        remediation="No action needed.",
    )
    EXECUTOR_TRANSPORT_UNREACHABLE = MessageTemplate(
        event="Executor unreachable over SSH",
        reason="EXECUTOR_TRANSPORT_UNREACHABLE",
        severity="warning",
        category="transport",
        impact="The node could not be checked, so this cycle scores 0",
        remediation=(
            "The validator's SSH session to the node dropped mid-check (`transport_error` names how). The next cycle "
            "checks again. A drop in the port check or during an executor release is left out instead of scored 0. "
            "If it repeats, check that the node's SSH port answers from outside and that the executor container is "
            "running."
        ),
    )
    GPU_OUTSIDE_TENANT = MessageTemplate(
        event="Provider is using the GPU",
        reason="GPU_USAGE_OUTSIDE_TENANT",
        severity="warning",
        category="runtime",
        impact="Validation failed; score set to 0",
        remediation="Terminate host-level GPU processes, ensure nvidia-smi shows no extra workloads.",
    )
    ALREADY_RENTED = MessageTemplate(
        event="Executor already rented",
        reason="RENTED",
        severity="info",
        category="policy",
        impact="Proceed",
    )
    # the run gives no verdict of its own: the idle pass of the cycle before stands in, else the run is withheld
    RENTED_SINCE_CYCLE_START = MessageTemplate(
        event="Executor rented since the cycle started",
        reason="RENTED_SINCE_CYCLE_START",
        severity="info",
        category="policy",
        impact="Validation halted — the last idle result stands, or no verdict this cycle",
    )


class GpuUsageMessages:
    USAGE_OK = MessageTemplate(
        event="GPU usage within limits",
        reason="GPU_USAGE_OK",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    GPU_RESET_IN_PROGRESS = MessageTemplate(
        event="GPU usage check skipped: the renter is resetting the pod's GPUs",
        reason="GPU_USAGE_GPU_RESET_IN_PROGRESS",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    USAGE_HIGH = MessageTemplate(
        event="GPU busy outside validator",
        reason="GPU_USAGE_HIGH",
        severity="warning",
        category="runtime",
        impact="Validation skipped; score set to 0",
        remediation="Stop all GPU processes and re-run your node. If using Docker, ensure no host processes are running.",
    )
    USAGE_HIGH_MEASURED_REMEDIATION = (
        "GPU {gpu_index}: utilization {gpu_utilization} and memory utilization {vram_utilization}; "
        "an idle node must stay below {gpu_limit}% utilization and at most {memory_limit}% memory "
        "utilization. GPU processes on the node: {processes}. Stop these processes and re-run your "
        "node. If using Docker, ensure no host processes are running."
    )
    USAGE_HIGH_BESIDE_A_FILLER_REMEDIATION = (
        "GPU {gpu_index}: utilization {gpu_utilization} and memory utilization "
        "{vram_utilization}, with Lium's filler running on the node. Stop the GPU processes "
        "outside Lium's containers and re-run your node: {processes}. Leave Lium's own filler "
        "running: {fillers}."
    )
    USAGE_HIGH_FILLER_COPY_REMEDIATION = (
        "GPU {gpu_index}: utilization {gpu_utilization} and memory utilization {vram_utilization}. "
        "The load comes from a copy of Lium's idle job of another of your nodes: {processes}. Lium "
        "did not start it on this node. Remove only this copy and re-run your node; leave Lium's "
        "jobs on your other nodes running."
    )
    FOREIGN_PROCESS_IN_FILLER_REMEDIATION = (
        "A GPU process that is not the workload of Lium's filler runs inside the filler container: "
        "{processes}. Stop it, run nothing else inside Lium's containers, and re-run your node."
    )
    USAGE_HIGH_BESIDE_A_RENTAL_REMEDIATION = (
        "Stop the GPU processes outside Lium's containers and re-run your node: {outside_processes}. "
        "Do not stop the pod container of the rental on this node ({pod_containers}): Lium stops or "
        "starts it itself."
    )
    ORPHANED_CONTAINER = MessageTemplate(
        event="Orphaned rental container detected",
        reason="ORPHANED_RENTAL_CONTAINER",
        severity="error",
        category="runtime",
        impact="Validation skipped; score set to 0",
        remediation=(
            "{orphaned_container} is named like a Lium pod container{pod}, and no live rental on this "
            "node uses it: {rental_status}. The validator removes a leftover pod container by itself "
            "within about 30 minutes and the node passes again. Do not remove pod containers yourself, "
            "by hand or by script: a mistake deletes a live rental. If it is still there after an hour, "
            "contact Lium support with the container name."
        ),
    )
    # DAH-5117: no pod id Lium issued, or no backend record placing the ended rental on this node. Whether the
    # stale cleanup removes it depends on its label, which this check does not see: promise neither way
    ORPHANED_CONTAINER_NOT_LIUMS_REMEDIATION = (
        "{orphaned_container} is named like a Lium pod container{pod}, but Lium cannot confirm a rental "
        "of it on this node: {rental_status}. If it is your own workload, run it without Lium's pod_ "
        "name and io.lium.pod_id label, or free the GPU; otherwise leave it running and contact Lium "
        "support with the container name."
    )
    # the process runs on this node's own GPU, so a live rental of another node on it means one GPU listed as two nodes
    ORPHANED_CONTAINER_OF_A_LIVE_RENTAL_REMEDIATION = (
        "{orphaned_container}{pod} runs on this node's GPU, but its rental is live on another node: "
        "the same physical GPU is listed as two nodes. Each GPU can be listed as one node only, so this "
        "node scores 0 while that rental runs. Do not stop or remove the container: it is a renter's "
        "live pod. Remove this node's listing and keep the rented one. If this GPU is listed only once, "
        "contact Lium support with the container name."
    )
    FOREIGN_PROCESS = MessageTemplate(
        event="Foreign GPU process on idle executor",
        reason="GPU_FOREIGN_PROCESS",
        severity="error",
        category="runtime",
        impact="Validation skipped; score set to 0",
        remediation=(
            "A GPU process outside Lium pod/filler containers is holding the card "
            "(foreign container or bare host process). Stop all non-Lium GPU workloads "
            "and re-run your node."
        ),
    )
    VRAM_HELD = MessageTemplate(
        event="VRAM held on idle executor with no visible owner",
        reason="GPU_VRAM_HELD",
        severity="error",
        category="runtime",
        impact="Validation skipped; score set to 0",
        remediation=(
            "GPU memory is occupied but no owning process is visible to the validator. "
            "Free the VRAM (stop hidden or host-side GPU workloads) and re-run your node."
        ),
    )
    GPU_WEDGE_CURED = MessageTemplate(
        event="Ghost GPU cured in place",
        reason="GPU_WEDGE_CURED",
        severity="warning",
        category="runtime",
        impact="Latched busy counter cleared by a CUDA context cycle; validation continues",
    )
    GPU_WEDGED = MessageTemplate(
        event="Wedged GPU detected",
        reason="GPU_WEDGED",
        severity="error",
        category="runtime",
        impact="Validation skipped; score set to 0; the CUDA context cure did not clear the card",
        remediation=(
            "GPU pinned at full utilization with no memory and no process — a latched Blackwell "
            "busy counter left by a hard-killed GPU process (ghost GPU, DAH-2427). If the "
            "automatic cure did not clear it, run a CUDA context open/close on the card "
            "(CUDA_VISIBLE_DEVICES=<uuid> python3 + cuInit/cuCtxCreate/cuCtxDestroy); "
            "nvidia-smi -r is unreliable across driver builds."
        ),
    )


class PortConnectivityMessages:
    SKIPPED_RENTED = MessageTemplate(
        event="Port connectivity skipped for rented executor",
        reason="PORT_CONNECTIVITY_SKIPPED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    RENTING_IN_PROGRESS = MessageTemplate(
        event="Renting already in progress",
        reason="RENTING_IN_PROGRESS",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    CONFIG_MISSING = MessageTemplate(
        event="Port connectivity configuration missing",
        reason="PORT_CONNECTIVITY_CONFIG_MISSING",
        severity="error",
        category="runtime",
        impact="Validation halted",
        remediation="Validator bug: missing port verification config in context",
    )
    VERIFY_FAILED = MessageTemplate(
        event="Port verification failed",
        reason="PORT_VERIFY_FAILED",
        severity="error",
        category="runtime",
        impact="Score set to 0",
        remediation="Check Docker access and port mappings, then retry validation.",
    )
    VERIFY_OK = MessageTemplate(
        event="Port verification completed",
        reason="PORT_VERIFY_OK",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    SKIPPED_ALL_PORTS_RENTED = MessageTemplate(
        event="Port verification skipped: the rental holds every port",
        reason="PORT_CHECK_SKIPPED_ALL_PORTS_RENTED",
        severity="info",
        category="runtime",
        impact="Proceed; the ports are checked again once one is free",
    )
    VERIFY_DEFERRED = MessageTemplate(
        event="Port verification deferred: the Docker filesystem is backed up with a tenant's writes",
        reason="PORT_VERIFY_DEFERRED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    VERIFY_DEFERRED_NO_TEST_CONTAINER = MessageTemplate(
        event="Port verification deferred: Docker started no port test container",
        reason="PORT_VERIFY_DEFERRED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )


class DiskSpaceMessages:
    OK = MessageTemplate(
        event="Disk space inspected",
        reason="DISK_SPACE_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )
    NOT_REPORTED = MessageTemplate(
        event="No disk usage reported",
        reason="DISK_NOT_REPORTED",
        severity="warning",
        category="env",
        impact="Score set to 0",
        remediation="Make sure the executor can read its data disk (`df -h` on the host), then wait for the next validation.",
    )
    TOO_FULL = MessageTemplate(
        event="Disk too full",
        reason="DISK_TOO_FULL",
        severity="warning",
        category="env",
        impact="Score set to 0",
        remediation="Free disk space on the node: check `docker system df` and `df -h`, delete what you no longer "
        "need, or grow the disk. The next validation reads the disk again.",
    )
    FREE_TOO_LOW = MessageTemplate(
        event="Too little free disk space",
        reason="DISK_FREE_TOO_LOW",
        severity="warning",
        category="env",
        impact="Score set to 0",
        remediation="Free space on the node's data disk: check `docker system df` and `df -h`, delete what you no "
        "longer need, or grow the disk. The next validation reads the disk again.",
    )
    SPLIT_DISK = MessageTemplate(
        event="Disk space per free split inspected",
        reason="SPLIT_DISK_SIZED",
        severity="info",
        category="env",
        impact="Proceed",
    )


class PortCountMessages:
    PORT_COUNT_RECORDED = MessageTemplate(
        event="Port availability inspected",
        reason="PORT_COUNT_RECORDED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    # DAH-5851: an idle node's cycle whose port check was deferred for disk pressure: the run is withheld at the
    # cycle's end (executor_rollout.withhold_renter_gpu_reset_verdicts), neither scored nor hidden
    VERDICT_WITHHELD_PORT_CHECK_DEFERRED = MessageTemplate(
        event="Port check deferred for disk pressure; this cycle's verdict is withheld",
        reason="PORT_VERDICT_WITHHELD_DEFERRED",
        severity="info",
        category="runtime",
        impact="No score this cycle; the listing stays as the last completed port check left it",
    )
    # DAH-7833: the same withholding when the deferral was a batch start that launched no port test container
    VERDICT_WITHHELD_NO_TEST_CONTAINER = MessageTemplate(
        event="Port check deferred: Docker started no port test container; this cycle's verdict is withheld",
        reason="PORT_VERDICT_WITHHELD_DEFERRED",
        severity="info",
        category="runtime",
        impact="No score this cycle; the listing stays as the last completed port check left it",
    )
    INSUFFICIENT_PORTS = MessageTemplate(
        event="Insufficient available ports",
        reason="INSUFFICIENT_PORTS",
        severity="warning",
        category="runtime",
        impact="Score set to 0",
        remediation=(
            "Widen RENTING_PORT_RANGE or add RENTING_PORT_MAPPINGS so enough renting ports answer from outside, "
            "then run `docker compose restart executor-runner` in neurons/executor."
        ),
    )


NO_OUTBOUND_INTERNET_REMEDIATION = "containers on this host cannot reach the internet; check the docker bridge / FORWARD chain and DNS"


class OutboundInternetMessages:
    # the rental probe's egress step
    NO_OUTBOUND_INTERNET = MessageTemplate(
        event="Containers cannot reach the internet",
        reason="NO_OUTBOUND_INTERNET",
        severity="warning",
        category="runtime",
        impact="Score set to 0",
        remediation=NO_OUTBOUND_INTERNET_REMEDIATION,
    )


REGISTRY_PULL_REMEDIATION = (
    "this node's Docker daemon could not pull a small public image (the registry is in the pull's image), so a "
    "renter's image that is not cached fails to start; check the registry mirrors in /etc/docker/daemon.json "
    "(`docker info`, Registry Mirrors) resolve and answer from the host, or remove the broken mirror and restart "
    "docker; on a TLS error (x509), the host's DNS or a proxy answers for the registry with another certificate: "
    "fix the resolver or the daemon's proxy settings; then `docker pull hello-world` and "
    "`docker pull ghcr.io/containerd/busybox:1.36` on the host must finish"
)


class RegistryPullMessages:
    REGISTRY_PULL_FAILED = MessageTemplate(
        event="Public registry image pull fails through this node's registry path",
        reason="REGISTRY_PULL_FAILED",
        severity="warning",
        category="runtime",
        impact="Score set to 0",
        remediation=REGISTRY_PULL_REMEDIATION,
    )
    # a failed pull: a finding only once a later pull confirms it
    REGISTRY_PULL_FAILED_ONCE = MessageTemplate(
        event="Public registry image pull failed once; not confirmed yet",
        reason="REGISTRY_PULL_FAILED_ONCE",
        severity="info",
        category="runtime",
        impact="Proceed",
        remediation=REGISTRY_PULL_REMEDIATION,
    )
    REGISTRY_PULL_OK = MessageTemplate(
        event="Public registry image pulls verified",
        reason="REGISTRY_PULL_OK",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    # the pull failed, but the validator's own GET of Docker Hub failed too: an outage, not this node
    REGISTRY_PULL_NO_VERDICT_HUB_DOWN = MessageTemplate(
        event="Public registry image pull failed while that registry was unreachable from the validator; no verdict",
        reason="REGISTRY_PULL_NO_VERDICT_HUB_DOWN",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    # the pull ran but says nothing about the path: Docker Hub's 429, an auth or unclassified error, or
    # the probe itself did not run
    REGISTRY_PULL_UNMEASURED = MessageTemplate(
        event="Public registry image pull reached no verdict",
        reason="REGISTRY_PULL_UNMEASURED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    SKIPPED = MessageTemplate(
        event="Registry pull check skipped",
        reason="REGISTRY_PULL_SKIPPED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )


_CONTAINER_NETWORK_FIX = (
    "if the error is `bad address`, set a DNS server that works from your network under \"dns\" in "
    "/etc/docker/daemon.json and restart docker; "
    "remove any traffic shaping or extra firewall rules added on docker "
    "traffic (keep docker's own NAT rules); "
    "if the uplink MTU (`ip link`) is below 1500, recreate the rentals network with it while no pod container exists, running or stopped: "
    "`docker network rm lium-rentals` then `docker network create -d bridge -o "
    "com.docker.network.bridge.enable_icc=false -o com.docker.network.driver.mtu=<MTU> lium-rentals`; then "
    "`docker run --rm --network lium-rentals alpine:3.19 wget -O /dev/null "
    "https://files.pythonhosted.org/packages/9b/b4/e3c7e6fab0f77fff6194afa173d1f2342073d91b1d3b4b30b17c3fb4407a/"
    "numpy-2.1.2-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl` on the host must finish in seconds"
)


def container_network_remediation(*, upload: bool = False, download: bool = True) -> str:
    """The provider instructions for the side that failed: downloads, the upload, or both."""
    sides = [
        s
        for s, on in (("downloads from PyPI or Hugging Face", download), ("uploads", upload))
        if on
    ]
    uses = [
        u
        for u, on in (("`pip install` or model download", download), ("upload of results", upload))
        if on
    ]
    return (
        f"a container on this node {' and '.join(sides)} too slowly or cannot connect, so a renter's "
        f"{' and '.join(uses)} crawls; {_CONTAINER_NETWORK_FIX}"
    )


CONTAINER_DOWNLOAD_SLOW_REMEDIATION = container_network_remediation()


class ContainerDownloadSpeedMessages:
    SLOW = MessageTemplate(
        event="Downloads from inside a container on this node are too slow",
        reason="CONTAINER_DOWNLOAD_SLOW",
        severity="warning",
        category="runtime",
        impact="Score set to 0",
        remediation=CONTAINER_DOWNLOAD_SLOW_REMEDIATION,
    )
    # a failing reading not taken on the rentals network: logged, score unchanged
    SLOW_OBSERVED = MessageTemplate(
        event="Downloads from inside a container on this node are too slow (not enforced)",
        reason="CONTAINER_DOWNLOAD_SLOW_OBSERVED",
        severity="warning",
        category="runtime",
        impact="None: a failing reading was not taken on the rentals network",
        remediation=CONTAINER_DOWNLOAD_SLOW_REMEDIATION,
    )
    SLOW_ONCE = MessageTemplate(
        event="A container download was slow once; not confirmed yet",
        reason="CONTAINER_DOWNLOAD_SLOW_ONCE",
        severity="info",
        category="runtime",
        impact="Proceed",
        remediation=CONTAINER_DOWNLOAD_SLOW_REMEDIATION,
    )
    OK = MessageTemplate(
        event="Container download speed verified",
        reason="CONTAINER_DOWNLOAD_SPEED_OK",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    # an endpoint the validator cannot reach either, an HTTP error, or a container that did not run
    UNMEASURED = MessageTemplate(
        event="Container download speed reached no verdict",
        reason="CONTAINER_DOWNLOAD_SPEED_UNMEASURED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    SKIPPED = MessageTemplate(
        event="Container download speed check skipped",
        reason="CONTAINER_DOWNLOAD_SPEED_SKIPPED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )


def rented_throughput_remediation(*, upload: bool = False, download: bool = True) -> str:
    """RENTED_THROUGHPUT_SLOW's instructions, naming the network side that failed (downloads, the upload, or both)."""
    sides = (
        ("downloading from PyPI or Hugging Face below 10 Mbps", download),
        ("uploading below the upload minimum", upload),
    )
    net = [s for s, on in sides if on]
    return (
        f"repeated readings found a container on this rented node {', or '.join(net)}, or writing to its disk below "
        "50 MB/s, while the node's own traffic on that resource stayed "
        "under its busy threshold (200 Mbps on the network cards, 200 MB/s on the docker disk). Remove any "
        "traffic shaping or I/O "
        "throttling on docker traffic and containers, check the docker bridge MTU against the uplink "
        "(`ip link`), and check the disk under the docker root (`docker info -f '{{.DockerRootDir}}'`) "
        "for a failing or full drive"
    )


class RentedThroughputMessages:
    """A renter on a node listed at ~3 Gbps downloaded at 0.7-2 MB/s and the disk crawled."""

    SLOW = MessageTemplate(
        event="A rented pod on this node gets far too little network or disk throughput",
        reason="RENTED_THROUGHPUT_SLOW",
        severity="error",
        category="runtime",
        impact="Score set to 0",
        remediation=rented_throughput_remediation(),  # the check passes the failed side's version
    )
    # DAH-5453: the reading was due but the earlier checks left too little cycle time, several cycles in a row
    NOT_RUN = MessageTemplate(
        event="The rented throughput reading could not run in several validation cycles in a row",
        reason="RENTED_THROUGHPUT_NOT_RUN",
        severity="error",
        category="runtime",
        impact="Score set to 0",
        remediation=(
            "the earlier checks on this rented node used up most of each validation cycle, so the network and "
            "disk throughput reading never ran. Check that the node answers SSH and docker commands promptly "
            "(load, a slow or full disk under the docker root, a slow uplink). The score returns once a reading "
            "completes"
        ),
    )
    SLOW_ONCE = MessageTemplate(
        event=(
            "A rented pod's network or disk throughput was slow on this reading; a second slow reading among the "
            "last three on the same side sets the score to 0"
        ),
        reason="RENTED_THROUGHPUT_SLOW_ONCE",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    OK = MessageTemplate(
        event="Rented pod network and disk throughput verified",
        reason="RENTED_THROUGHPUT_OK",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    # the renter kept the link or the disk busy, an endpoint the validator cannot reach either, or no container
    UNMEASURED = MessageTemplate(
        event="Rented pod throughput reached no verdict",
        reason="RENTED_THROUGHPUT_UNMEASURED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    SKIPPED = MessageTemplate(
        event="Rented pod throughput check skipped",
        reason="RENTED_THROUGHPUT_SKIPPED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )


class ContainerOutboundMessages:
    """The per-cycle outbound check's passing outcomes; its failure is OutboundInternetMessages.NO_OUTBOUND_INTERNET."""

    NO_OUTBOUND_ONCE = MessageTemplate(
        event="A container on this node could not reach the internet once; the next reading decides",
        reason="CONTAINER_NO_OUTBOUND_ONCE",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    OK = MessageTemplate(
        event="Container outbound internet verified",
        reason="CONTAINER_OUTBOUND_OK",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    # the probe container did not run, the validator cannot reach the targets either, or many nodes failed together
    UNMEASURED = MessageTemplate(
        event="Container outbound internet reached no verdict",
        reason="CONTAINER_OUTBOUND_UNMEASURED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    SKIPPED = MessageTemplate(
        event="Container outbound internet check skipped",
        reason="CONTAINER_OUTBOUND_SKIPPED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    # the stored readings could not be read: no hold is known, so the run keeps the backend's stored one
    STATE_UNREAD = MessageTemplate(
        event="Container outbound internet check skipped: its stored readings could not be read",
        reason="CONTAINER_OUTBOUND_STATE_UNREAD",
        severity="info",
        category="runtime",
        impact="Proceed",
    )


class GpuProofMessages:
    # log only; the figures are the GPU_PROOF_SHADOW log line
    LOGGED = MessageTemplate(
        event="GPU work proof logged (not enforced)",
        reason="GPU_PROOF_LOGGED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )


class IdleDiskWriteMessages:
    # DAH-5320: shadow only; the reading itself is the IDLE_DISK_WRITE log line
    LOGGED = MessageTemplate(
        event="Idle node disk write speed logged (not enforced)",
        reason="IDLE_DISK_WRITE_LOGGED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )


VERIFYX_DEBUG_DOC_URL = (
    "https://github.com/Datura-ai/lium-io/blob/main/docs/lium-io/verifyx-debug.md"
)


def _verify_failed(label: str, reason_suffix: str, remediation: str) -> MessageTemplate:
    """Build a `VerifyX validation failed` template. event/severity/category/impact/help_uri
    are identical across all failure classes; only label, reason suffix, and remediation vary."""
    event = "VerifyX validation failed" + (f" ({label})" if label else "")
    reason = "VERIFYX_FAILED" + (f"_{reason_suffix}" if reason_suffix else "")
    return MessageTemplate(
        event=event,
        reason=reason,
        severity="error",
        category="env",
        impact="Score set to 0",
        remediation=remediation,
        help_uri=VERIFYX_DEBUG_DOC_URL,
    )


class VerifyXMessages:
    FILLER_SKIPPED = MessageTemplate(
        event="VerifyX validation skipped",
        reason="VERIFYX_SKIPPED_ACTIVE_FILLER",
        severity="info",
        category="policy",
        impact="Active filler runtime preserved; reused last-known VerifyX EMA when available",
    )
    STANDING_PROBE_FAILURE_SKIPPED = MessageTemplate(
        event="VerifyX validation skipped",
        reason="VERIFYX_SKIPPED_STANDING_PROBE_FAILURE",
        severity="info",
        category="policy",
        impact="Rental probe gets this cycle's time to clear its standing failure; reused last-known VerifyX EMA",
    )
    NO_TASK_TIME = MessageTemplate(
        event="VerifyX not finished: not enough task time left",
        reason="VERIFYX_NO_TASK_TIME",
        severity="warning",
        category="policy",
        impact=(
            "No verdict this cycle; the node's last scored result stands. The validator's budget, not the node, "
            "ended it"
        ),
        remediation=(
            "The checks before VerifyX used most of the executor task's time, and VerifyX gets only what the checks "
            "after it can spare. The next cycle runs it again."
        ),
    )
    NO_SPECS = MessageTemplate(
        event="VerifyX validation skipped (no specs)",
        reason="VERIFYX_NO_SPECS",
        severity="error",
        category="env",
        impact="Validation halted",
        remediation="Run the machine scrape before executing VerifyX.",
    )
    VERIFY_SUCCESS = MessageTemplate(
        event="VerifyX validation passed",
        reason="VERIFYX_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )
    VERIFY_FAILED = _verify_failed(
        label="",
        reason_suffix="",
        remediation="Run VerifyX locally to debug network, disk, and RAM probes. See the debug doc for detailed steps.",
    )
    VERIFY_FAILED_SSH_TRANSPORT = _verify_failed(
        label="SSH transport",
        reason_suffix="SSH_TRANSPORT",
        remediation=(
            "Validator could not reach the executor over SSH. Verify the executor is running "
            "and reachable on its SSH port, and that the validator's SSH key is present in the "
            "executor's authorized_keys."
        ),
    )
    VERIFY_FAILED_EXECUTOR_CRASH = _verify_failed(
        label="executor crashed",
        reason_suffix="EXECUTOR_CRASH",
        remediation=(
            "The verifyx_executor.py process exited with a non-zero status. Read the executor "
            "container logs (docker logs <executor-container>) for the traceback, then reproduce "
            "by running verifyx_executor.py directly with the seed and cipher_text captured in "
            "the validator log line."
        ),
    )
    VERIFY_FAILED_EMPTY_RESPONSE = _verify_failed(
        label="empty response",
        reason_suffix="EMPTY_RESPONSE",
        remediation=(
            "The executor returned empty or truncated stdout. Check for OOM-killer events "
            "(dmesg) and disk-full conditions (df -h) on the executor host."
        ),
    )
    VERIFY_FAILED_CIPHER_REJECTED = _verify_failed(
        label="cipher rejected",
        reason_suffix="CIPHER_REJECTED",
        remediation=(
            "The executor returned a response that the validator's libverifyx.so rejected. "
            "Verify the executor's libverifyx.so SHA256 matches the validator's, and restart "
            "the executor container (docker compose restart) if it does not."
        ),
    )
    VERIFY_FAILED_NETWORK_SPEED_TOO_SLOW = _verify_failed(
        label="network speed too slow",
        reason_suffix="NETWORK_SPEED_TOO_SLOW",
        remediation=(
            "EMA download speed (100 Mbps) or upload speed (10 Mbps) is below the minimum "
            "threshold. "
            "Improve the executor's network connection or wait for the EMA to recover "
            "once speeds improve."
        ),
    )


class TdxHostMessages:
    TDX_SUPPORTED = MessageTemplate(
        event="Intel TDX CPU capability detected",
        reason="TDX_HOST_SUPPORTED",
        severity="info",
        category="env",
        impact="CPU silicon supports Intel TDX workloads",
    )
    TDX_NOT_SUPPORTED = MessageTemplate(
        event="Intel TDX CPU capability not detected",
        reason="TDX_HOST_NOT_SUPPORTED",
        severity="info",
        category="env",
        impact="CPU does not support TDX; tdx_host_supported=False recorded in spec",
    )


class CapabilityMessages:
    NO_SPECS = MessageTemplate(
        event="GPU capability verification skipped (no specs)",
        reason="GPU_VERIFY_NO_SPECS",
        severity="error",
        category="env",
        impact="Validation halted",
        remediation="Run machine scrape before capability validation.",
    )
    VERIFY_OK = MessageTemplate(
        event="GPU capability validated",
        reason="GPU_VERIFY_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )
    FILLER_SKIPPED = MessageTemplate(
        event="GPU capability validation skipped for active filler",
        reason="GPU_VERIFY_SKIPPED_ACTIVE_FILLER",
        severity="info",
        category="policy",
        impact="Active filler runtime preserved; capability probe would compete for VRAM.",
    )
    RENTED_SKIPPED = MessageTemplate(
        event="GPU capability verification not scored: a Lium workload took the cards during this cycle",
        reason="GPU_VERIFY_SKIPPED_RENTED",
        severity="info",
        category="policy",
        impact=(
            "Score unchanged; the probe could not get the GPU because a Lium pod or default job "
            "started after this cycle's rental snapshot. The next cycle verifies again."
        ),
        remediation="No action needed.",
    )
    ALLCARDS_DEFERRED = MessageTemplate(
        event="GPU capability verification not scored: the connection to the node was lost during the all-cards work proof",
        reason="GPU_VERIFY_DEFERRED_CONNECTION_LOST",
        severity="warning",
        category="runtime",
        impact="Not scored this cycle; every card proves itself in the next idle cycle.",
        remediation="Keep the node reachable over SSH.",
    )
    # impact of a deferral (RENTED_SKIPPED / ALLCARDS_DEFERRED) on a node with no live all-cards pass: the rental
    # probe then does not pass the cycle (CYCLE_WITHOUT_ALLCARDS), so the score is not left unchanged
    ALLCARDS_DEFERRED_WITHOUT_PASS_IMPACT = (
        "Score set to 0 this cycle: the node has no valid all-cards pass, so it is not offered until every card "
        "proves itself in the next idle cycle."
    )
    # DAH-6332: the full check run with Lium's filler stopped gave no verdict
    FULL_CHECK_INCONCLUSIVE = MessageTemplate(
        event="GPU capability check after the filler stop gave no verdict",
        reason="GPU_VERIFY_FULL_CHECK_INCONCLUSIVE",
        severity="warning",
        category="policy",
        impact=(
            "Score unchanged; no answer, a timeout or a validator-side error proves no GPU model mismatch. "
            "The node is checked again in a day."
        ),
        remediation="No action needed.",
    )
    VERIFY_FAILED = MessageTemplate(
        event="GPU capability verification failed",
        reason="GPU_VERIFY_FAILED",
        severity="error",
        category="env",
        impact="Score set to 0",
        remediation="Run Docker GPU diagnostics (nvidia-smi) and ensure containers can access GPUs.",
    )
    # DAH-6241: the matmul answered, but the card it ran on has another compute capability or SM
    # count than the reported model has
    GPU_MODEL_MISMATCH = MessageTemplate(
        event="GPU model check failed: the card is not the reported model",
        reason="GPU_MODEL_MISMATCH",
        severity="error",
        # an availability error: the backend hides the node and refuses new rentals, a rental on it runs on
        category=AVAILABILITY_CATEGORY,
        impact="Score set to 0; node hidden and not rentable while the mismatch stands (a running "
        "rental is kept)",
        remediation=(
            "The compute capability and SM count measured on the GPU do not match the GPU model "
            "the node reports. Report the model the card really is; a node is paid for the GPU "
            "it has."
        ),
    )
    # DAH-6241: a card of a judged model whose GPU check gave no numbers twice in a row
    GPU_MODEL_NOT_MEASURED = MessageTemplate(
        event="GPU model check failed: the card's model could not be measured",
        reason="GPU_MODEL_NOT_MEASURED",
        severity="error",
        category=AVAILABILITY_CATEGORY,
        impact="Score set to 0; node hidden and not rentable until the card is measured (a running "
        "rental is kept)",
        remediation=(
            "The GPU check finished but returned no compute capability or SM count for the card. Run "
            "the current executor image with its default environment; the next measured pass clears it."
        ),
    )
    # lio#2305: a claimed card gave no right answer to its own work-proof; stored until a run on it passes
    GPU_WORK_PROOF_FAILED = MessageTemplate(
        event="GPU check failed: a claimed card gave no right answer to its own work-proof",
        reason="GPU_WORK_PROOF_FAILED",
        severity="error",
        category=AVAILABILITY_CATEGORY,
        impact="Score set to 0; node hidden and not rentable until a GPU check on that card passes (a "
        "running rental is kept)",
        remediation=(
            "Every GPU the node reports must run the GPU check itself. Make sure CUDA sees each listed card "
            "(nvidia-smi and a CUDA sample inside a container); the next passing check on that card clears it."
        ),
    )
    # DAH-6241: a rented node has no stored GPU model mismatch (or is not rented: judged later)
    GPU_MODEL_VERDICT_OK = MessageTemplate(
        event="GPU model verdict: no stored mismatch",
        reason="GPU_MODEL_VERDICT_OK",
        severity="info",
        category="gpu",
        impact="Proceed",
    )
    # One reason code per CUDA failure the probe can hit (DAH-3362, ticket-0318), as
    # GPU_VERIFY_TIMEOUT and the VERIFYX_FAILED_* family already do; the full steps live in the
    # reason-code table the default help_uri points at. Wording is provider-facing; no backticks,
    # the portal renders it as plain text.
    VERIFY_FAILED_CUDA_NOT_READY = MessageTemplate(
        event="GPU capability verification failed: CUDA cannot start",
        reason="GPU_VERIFY_CUDA_NOT_READY",
        severity="error",
        category="env",
        impact="Score set to 0",
        remediation=(
            "CUDA cannot start on the GPU although nvidia-smi works (CUDA error 802, 'system not "
            "yet initialized'); on HGX H100/H200 boards the NVLink fabric is not ready. Start "
            "Fabric Manager, have the hosting provider activate the fabric partition, or on a "
            "board without NVSwitch reinstall the driver; the steps per case are on the linked "
            "page."
        ),
    )
    VERIFY_FAILED_NO_CUDA_DEVICE = MessageTemplate(
        event="GPU capability verification failed: no CUDA device in the container",
        reason="GPU_VERIFY_NO_CUDA_DEVICE",
        severity="error",
        category="env",
        impact="Score set to 0",
        remediation=(
            "The probe found no usable CUDA device inside the executor container: the NVIDIA "
            "Container Toolkit is not exposing the GPUs to it, or the host driver is older than "
            "the probe's CUDA runtime. docker exec executor-executor-1 nvidia-smi must list every "
            "GPU — the toolkit, nvidia_uvm and driver steps are on the linked page."
        ),
    )
    VERIFY_FAILED_VRAM_UNAVAILABLE = MessageTemplate(
        event="GPU capability verification could not allocate VRAM",
        reason="GPU_VERIFY_VRAM_UNAVAILABLE",
        severity="error",
        category="env",
        impact="Score set to 0",
        remediation=(
            "The matrix-multiplication probe could not allocate GPU memory: another process held "
            "VRAM while it ran. Check nvidia-smi for processes or leftover containers on the GPU; "
            "the next verification cycle retries."
        ),
    )
    VERIFY_TIMEOUT = MessageTemplate(
        event="GPU capability verification timed out",
        reason="GPU_VERIFY_TIMEOUT",
        severity="error",
        category="env",
        impact="Score set to 0",
        remediation=(
            "The matrix-multiplication probe did not finish in time. Check nvidia-smi for "
            "stuck processes or leftover containers holding VRAM on the executor."
        ),
    )


class GpuMemoryHealthMessages:
    FAILED = MessageTemplate(
        event="GPU memory reported broken by NVML",
        reason="GPU_MEMORY_HEALTH_FAILED",
        severity="error",
        # an availability error: the backend hides the node and refuses new rentals, a rental on it runs on
        category=AVAILABILITY_CATEGORY,
        impact="Node hidden and not rentable until the card is reset or replaced (a running rental "
        "is kept)",
        remediation="NVML reports uncorrected ECC errors, a pending or failed row remap, or a "
        "required recovery action on the card(s) in flags; a rented card in this state faults the "
        "renter's jobs. Check `nvidia-smi -q -d ECC,ROW_REMAPPER`: a pending remap or a "
        "DRAIN_AND_RESET / GPU_RESET action needs the card drained and reset (`nvidia-smi -r -i <index>` "
        "with no process on it, or a host reboot); a failed remap, or uncorrected errors that return "
        "after a reset, mean the card must be replaced. The node passes again on the first "
        "validation after NVML reads the card clean.",
    )
    # the same failure when only a recovery action stays required: no ECC or row-remap reading is involved, and
    # cards without ECC (consumer GPUs) report one too
    RESET_REQUIRED_FAILED = MessageTemplate(
        event="GPU recovery action still required by the driver",
        reason="GPU_MEMORY_HEALTH_FAILED",
        severity="error",
        category=AVAILABILITY_CATEGORY,
        impact="Node hidden and not rentable until the card is reset (a running rental is kept)",
        remediation="The NVIDIA driver has asked for the recovery action in flags (a host reboot, "
        "or a GPU reset) on the card(s) named there for several validations in a row, and the "
        "card stays unreliable until it happens. When no process uses the card and the action "
        "is GPU_RESET, reset only that card with `nvidia-smi -r -i <index>`. Reboot the host only "
        "for NODE_REBOOT or when no rental runs on the node: a reboot stops every pod on it. If the "
        "driver asks again after the recovery action, check `dmesg` for Xid lines on that card: it may "
        "need replacing. The node passes again on the first validation that reads the card clean.",
    )
    FLAGGED = MessageTemplate(
        event="GPU memory reported broken by NVML",
        reason="GPU_MEMORY_HEALTH_FLAGGED",
        severity="warning",
        category="gpu",
        impact="Proceed; score not changed (GPU_MEMORY_HEALTH_ENFORCEMENT_ENABLED is off)",
        remediation="NVML reports uncorrected ECC errors, a pending or failed row remap, or a "
        "required recovery action on the card(s) in flags. Check `nvidia-smi -q -d "
        "ECC,ROW_REMAPPER`: a pending remap or a DRAIN_AND_RESET / GPU_RESET action needs the card "
        "drained and reset (`nvidia-smi -r -i <index>` with no process on it, or a host reboot); a failed "
        "remap, or uncorrected errors that return after a reset, mean the card should be replaced.",
    )
    UNKNOWN = MessageTemplate(
        event="GPU memory health not read",
        reason="GPU_MEMORY_HEALTH_UNKNOWN",
        severity="info",
        category="gpu",
        impact="Proceed",
    )
    RESET_ADVISED = MessageTemplate(
        event="GPU memory needs a reset",
        reason="GPU_MEMORY_HEALTH_RESET_ADVISED",
        severity="warning",
        category="gpu",
        impact="Proceed; score not changed",
        remediation="NVML reports a pending row remap or a recovery action from correctable errors "
        "on the card(s) in warnings. The card still works, but the remap takes effect only after "
        "a reset: drain the card and reset it (`nvidia-smi -r -i <index>` with no process on it, "
        "or a host reboot) when it is free.",
    )
    OK = MessageTemplate(
        event="GPU memory health ok",
        reason="GPU_MEMORY_HEALTH_OK",
        severity="info",
        category="gpu",
        impact="Proceed",
    )


class GpuFaultProbeMessages:
    """DAH-3035 — the kernel-fault probe that follows the matmul. It always runs; PROBE_FAILED is an
    error and zeroes the score."""

    FILLER_SKIPPED = MessageTemplate(
        event="GPU kernel-fault probe skipped for active filler",
        reason="GPU_FAULT_PROBE_SKIPPED_ACTIVE_FILLER",
        severity="info",
        category="policy",
        impact="Active filler runtime preserved; the probe would compete for VRAM.",
    )
    PROBE_OK = MessageTemplate(
        event="GPU kernel-fault probe passed",
        reason="GPU_FAULT_PROBE_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )
    PROBE_FAILED = MessageTemplate(
        event="GPU kernel-fault probe failed",
        reason="GPU_FAULT_PROBE_FAILED",
        severity="error",
        category="env",
        impact="Score set to 0",
        remediation=(
            "A GPU returned a CUDA error, wrong data or hung under indexed memory access, or NVML reported "
            "new uncorrected ECC errors / remapped rows. Check `nvidia-smi -q -d ECC,ROW_REMAPPER` and the host "
            "`dmesg` for NVRM Xid lines; reseat or replace the card, or stop its processes, reset only it (`nvidia-smi -r -i <index>`) and wait one cycle."
        ),
    )
    UNKNOWN = MessageTemplate(
        event="GPU kernel-fault probe could not run",
        reason="GPU_FAULT_PROBE_UNKNOWN",
        severity="info",
        category="env",
        impact="Proceed without penalty",
    )


class PinnedMemoryProbeMessages:
    """F-1599 — the pinned-host-memory H2D/D2H round trip on every GPU. On by default: PROBE_FAILED fails
    the fatal check and keeps the node unrentable."""

    DISABLED = MessageTemplate(
        event="Pinned-memory copy probe disabled",
        reason="PINNED_MEMORY_PROBE_DISABLED",
        severity="info",
        category="env",
        impact="Proceed",
    )
    PROBE_OK = MessageTemplate(
        event="Pinned-memory copy probe passed",
        reason="PINNED_MEMORY_PROBE_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )
    PROBE_FAILED = MessageTemplate(
        event="Pinned-memory copy probe failed",
        reason="PINNED_MEMORY_PROBE_FAILED",
        severity="error",
        category="env",
        impact="Score set to 0",
        remediation=(
            "A GPU could not copy a page-locked (pinned) host buffer to the device and back: wrong data, a CUDA "
            "error or a copy that never finished. PyTorch pin_memory() / non_blocking copies fail the same way. "
            "On a TDX guest (Intel TDX confidential VM) the GPUs must be in confidential-computing mode "
            "(`nvidia-smi conf-compute -f` shows CC status: ON) or the VM must run without TDX. A multi-GPU "
            "H100/H200 node runs in Protected PCIe mode instead, where CC status stays OFF: check "
            "`nvidia-smi conf-compute --get-multigpu-mode`. Also check the IOMMU / swiotlb settings and the "
            "host `dmesg` for NVRM Xid lines."
        ),
    )
    UNKNOWN = MessageTemplate(
        event="Pinned-memory copy probe could not run",
        reason="PINNED_MEMORY_PROBE_UNKNOWN",
        severity="info",
        category="env",
        impact="Proceed without penalty",
    )
    FILLER_SKIPPED = MessageTemplate(
        event="Pinned-memory copy probe skipped for active filler",
        reason="PINNED_MEMORY_PROBE_SKIPPED_ACTIVE_FILLER",
        severity="info",
        category="policy",
        impact="Active filler runtime preserved; the probe would compete with it for the GPUs.",
    )
    WORKLOAD_SKIPPED = MessageTemplate(
        event="Pinned-memory copy probe not scored: a Lium workload took the cards during this cycle",
        reason="PINNED_MEMORY_PROBE_SKIPPED_RENTED",
        severity="info",
        category="policy",
        impact=(
            "Score unchanged; a copy hung beside a Lium pod or default job that started after this "
            "cycle's rental snapshot. The next cycle probes again."
        ),
    )


class NvlinkFaultMessages:
    """A sticky NVLink fault: NVLink multicast (NVLS) cannot bind on an all-NVLink board. PROBE_FAILED fails
    the node until a probe passes again; MISSING fails a full SXM board that reports no NVLink at all."""

    PROBE_OK = MessageTemplate(
        event="NVLink multicast probe passed",
        reason="NVLINK_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )
    SKIPPED = MessageTemplate(
        event="NVLink multicast probe not run: not an all-NVLink board",
        reason="NVLINK_SKIPPED",
        severity="info",
        category="env",
        impact="Proceed",
    )
    PROBE_FAILED = MessageTemplate(
        event="NVLink is faulted: multicast memory cannot be bound across the GPUs",
        reason="NVLINK_FAULT",
        severity="error",
        category="env",
        impact="Score set to 0 until NVLink works again",
        remediation=(
            "The GPUs report an uncorrectable NVLink error state: NCCL NVLink SHARP (NVLS) and other "
            "multi-GPU jobs fail. Check the host `dmesg` for NVRM Xid lines and `nvidia-smi nvlink -e`. "
            "Stop the workloads, reset the GPUs (`nvidia-smi -r`) and restart nvidia-fabricmanager, or "
            "reboot. Then restart the executor container (`docker restart executor-executor-1`) so it "
            "sees the GPUs again. If the errors come back, service the board."
        ),
    )
    MULTICAST_FAILED = MessageTemplate(
        event="NVLink multicast is broken: a GPU cannot join a multicast object across the board",
        reason="NVLINK_FAULT",
        severity="error",
        category="env",
        impact="Score set to 0 until NVLink multicast works again",
        remediation=(
            "cuMulticastAddDevice returns CUDA_ERROR_UNKNOWN (999) on a full NVLink board whose GPUs report "
            "multicast support, so NCCL NVLink SHARP (NVLS) cannot start. Check that nvidia-fabricmanager runs "
            "the same version as the driver and that `nvidia-smi -q` shows Fabric State Completed on every "
            "GPU, and check the host `dmesg` for NVRM Xid lines. Stop the workloads, restart "
            "nvidia-fabricmanager or reboot, then restart the executor container "
            "(`docker restart executor-executor-1`). If it comes back, update the driver and fabric manager "
            "together or service the board."
        ),
    )
    MISSING = MessageTemplate(
        event="NVLink is down: a full SXM board reports no NVLink between its GPUs",
        reason="NVLINK_MISSING",
        severity="error",
        category="env",
        impact="Score set to 0 until NVLink works again",
        remediation=(
            "These GPUs ship only as SXM modules on an NVLink baseboard, but `nvidia-smi topo -m` shows "
            "PCIe paths (PIX/NODE/SYS) instead of NV links between them, so multi-GPU jobs run over PCIe. "
            "On an HGX board, start nvidia-fabricmanager (`systemctl enable --now nvidia-fabricmanager`, "
            "same version as the driver), check `nvidia-smi nvlink -s`, then restart the executor container "
            "(`docker restart executor-executor-1`). If the links stay down, service the board. H100 "
            "modules on SXM-to-PCIe adapter boards never get this: they are listed as H100 PCIe."
        ),
    )
    UNKNOWN = MessageTemplate(
        event="NVLink multicast probe could not run",
        reason="NVLINK_UNKNOWN",
        severity="info",
        category="env",
        impact="Proceed without penalty",
    )


class ScoreMessages:
    SCORE_COMPUTED = MessageTemplate(
        event="Scores computed",
        reason="SCORE_COMPUTED",
        severity="info",
        category="policy",
        impact="Proceed",
    )


class RentalVerificationMessages:
    VERIFIED = MessageTemplate(
        event="Rental verification successful",
        reason="RENTAL_VERIFIED",
        severity="info",
        category="policy",
        impact="Proceed",
    )
    # the backend found a customer rental on the node, started after this cycle's snapshot: the node is scored as
    # rented and no further check puts load on it
    RENTED_SINCE_THE_SNAPSHOT = MessageTemplate(
        event="Node rented during this check",
        reason="RENTAL_STARTED_DURING_CHECK",
        severity="info",
        category="policy",
        impact=(
            "No verdict this cycle: the node's rentals changed during it, so no earlier result stands in; the next "
            "cycle scores the node rented"
        ),
        remediation="No action needed.",
    )
    # the backend skipped its probe for a pod it still holds but no longer lists as a rental (one it is removing): no
    # probe ran and the node is not rented, so the check fails instead of being held as a new rental
    PROBE_SKIPPED_FOR_AN_UNLISTED_POD = MessageTemplate(
        event="Rental probe skipped for a pod that is not a listed rental",
        reason="RENTAL_PROBE_SKIPPED_UNLISTED_POD",
        severity="warning",
        category="policy",
        impact="This cycle fails: the rental probe did not run, and the node has no listed rental",
        remediation="No action needed if a rental on this node just ended; the next cycle probes the node again.",
    )
    FAILED = MessageTemplate(
        event="Rental verification failed",
        reason="RENTAL_NOT_VERIFIED",
        severity="error",
        category="policy",
        impact="Validation halted",
        remediation=(
            "The rental check could not confirm this node; `error` in this event names what failed. If it "
            "repeats, run `docker compose restart executor-runner` in neurons/executor."
        ),
    )
    # Same verdict as FAILED; the test container could not reach the package index: DNS or TLS fails in containers.
    CONTAINER_DNS_OR_TLS_FAULT = MessageTemplate(
        event="Rental verification failed",
        reason="RENTAL_NOT_VERIFIED",
        severity="error",
        category="policy",
        impact="Validation halted",
        remediation=(
            "A container on this node could not download from the internet; `error` in this event says whether DNS or "
            "TLS failed. Test it several times with `docker run --rm alpine:3.19 wget -O /dev/null "
            "https://dl-cdn.alpinelinux.org/alpine/v3.19/main/x86_64/APKINDEX.tar.gz`. On `bad address`, set a DNS "
            'server that works from your network under "dns" in /etc/docker/daemon.json; on a TLS error, fix the '
            "proxy or firewall that answers for the site. Then restart docker."
        ),
    )
    # Same verdict as FAILED; the kernel GPU list read from inside the executor container came back empty.
    GPU_LIST_EMPTY = MessageTemplate(
        event="Rental verification failed",
        reason="RENTAL_NOT_VERIFIED",
        severity="error",
        category="policy",
        impact="Validation halted",
        remediation=(
            "The executor container sees no GPU in /proc/driver/nvidia/gpus, usually after a GPU reset "
            "(`nvidia-smi -r`) or an NVIDIA driver reload while it kept running. Restart it "
            "(`docker restart executor-executor-1`) or reboot the host."
        ),
    )
    GPU_RUNTIME_NVML_MISMATCH = MessageTemplate(
        event="GPU runtime health check failed",
        reason="GPU_RUNTIME_NVML_MISMATCH",
        severity="error",
        category="runtime",
        impact="New rentals are disabled because Docker cannot initialize NVIDIA NVML on this host.",
        remediation=(
            "Reconcile the NVIDIA driver, libnvidia-ml.so.1, NVIDIA Container "
            "Toolkit, and Docker runtime. Then reboot the host with `sudo reboot`."
        ),
    )
    GPU_RUNTIME_DEVICE_FAULT = MessageTemplate(
        event="GPU runtime health check failed",
        reason="GPU_RUNTIME_DEVICE_FAULT",
        severity="error",
        category="runtime",
        impact="New rentals are disabled because the GPU is not addressable on this host.",
        remediation=(
            "The GPU has entered a fatal state and needs a hard reset. Reboot the host with "
            "`sudo reboot`, then check `nvidia-smi` and `dmesg` for Xid errors."
        ),
    )
    CPU_QUOTA_EXCEEDS_HOST = MessageTemplate(
        event="Advertised CPU cores exceed the host's physical cores",
        reason="CPU_QUOTA_EXCEEDS_HOST",
        severity="error",
        category="runtime",
        impact="Score set to 0: the rental-verification container demanded the advertised cores and the host's Docker daemon rejected the count.",
        remediation=(
            "Advertise the real CPU(s) count. The host's Docker daemon refused `--cpus=<advertised>` "
            "because the machine has fewer physical cores than reported."
        ),
    )
    API_ERROR = MessageTemplate(
        event="Rental verification API error",
        reason="RENTAL_CHECK_API_ERROR",
        severity="warning",
        category="policy",
        impact="Proceed with existing rental status",
        remediation="Check backend API connectivity and logs",
    )
    NO_TASK_TIME = MessageTemplate(
        event="Rental verification not run: not enough task time left",
        reason="RENTAL_CHECK_NO_TASK_TIME",
        severity="warning",
        category="policy",
        impact="This cycle fails; the backend's rental probe was not sent, so this is not a backend or API error",
        remediation=(
            "The checks before the rental verification used the executor task's time. A slow VerifyX download is "
            "the usual cause: check the host's download speed. The next cycle runs it again."
        ),
    )
    FILLER_VERIFIED = MessageTemplate(
        event="Lium default job runtime verified",
        reason="FILLER_RUNTIME_VERIFIED",
        severity="info",
        category="policy",
        impact="Unrented incentive continues: the Lium default job container is running",
    )
    FILLER_KILLED = MessageTemplate(
        event="Lium default job container was removed on the host",
        reason="FILLER_CONTAINER_MISSING",
        severity="error",
        category="policy",
        impact="Unrented incentive withheld: the Lium default job container disappeared while its run is active",
        remediation=(
            "Do not stop or remove Lium default-job (filler_*) containers. "
            "Incentive resumes once a default job runs undisturbed. "
            "Contact Lium support if this container was not removed by you."
        ),
    )
    FILLER_KILLED_AT_CREATE = MessageTemplate(
        event="Lium default job container is removed on the host right after it is created",
        reason="FILLER_KILLED_AT_CREATE",
        severity="error",
        category="policy",
        impact=(
            "Unrented incentive withheld: Lium default jobs assigned to this machine were "
            "destroyed seconds after they started, repeatedly over the last 24 hours"
        ),
        remediation=(
            "Stop the host-side process that removes containers it does not recognise, or "
            "allow-list Lium default-job (filler_*) containers in it. "
            "Incentive resumes once a default job runs undisturbed. "
            "Contact Lium support if nothing on this host removes containers."
        ),
    )
    FILLER_STOPPED_BY_HOST = MessageTemplate(
        event="Lium default job container was stopped on the host",
        reason="FILLER_STOPPED_BY_HOST",
        severity="error",
        category="policy",
        impact=(
            "Unrented incentive withheld: something on this machine stopped the Lium default job "
            "while its run is active"
        ),
        remediation=(
            "Do not stop or remove Lium default-job (filler_*) containers. "
            "After a stop, leave the machine on: the node comes back by itself, usually within an hour. "
            "Incentive resumes once a default job runs undisturbed. "
            "Contact Lium support if this container was not stopped by you."
        ),
    )
    FILLER_CONTAINER_EXITED = MessageTemplate(
        event="Lium default job container exited on its own",
        reason="FILLER_CONTAINER_EXITED",
        severity="warning",
        category="runtime",
        impact="No penalty: the container is still on the host, so nobody removed it",
        remediation=(
            "The Lium default job stopped by itself on this machine. Check the container's exit "
            "code and logs; incentive is unaffected."
        ),
    )
    FILLER_STATE_UNKNOWN = MessageTemplate(
        event="Lium default job state could not be verified",
        reason="FILLER_STATE_UNKNOWN",
        severity="warning",
        category="policy",
        impact="Proceed without penalty",
    )
    FILLER_TRANSPORT_UNREACHABLE = MessageTemplate(
        event="SSH transport lost while verifying Lium default job",
        reason="FILLER_TRANSPORT_UNREACHABLE",
        severity="error",
        category="runtime",
        impact="Unrented incentive withheld: SSH was lost while checking the Lium default job",
        remediation="Ensure the executor is reachable over SSH and stays online",
    )


class RentalProbeMessages:
    """DAH-3436: the synthetic rental probe. A failed step zeroes the score and clears the verified job
    (RENTAL_PROBE_FAILED) until a probe passes; an idle node with the image pulled is probed again next cycle."""

    SKIPPED = MessageTemplate(
        event="Rental probe skipped",
        reason="RENTAL_PROBE_SKIPPED",
        severity="info",
        category="policy",
        impact="Proceed; the probe runs on an idle node once per interval",
    )
    PROBE_OK = MessageTemplate(
        event="Rental probe passed: a renter container started, sshd listened and the GPUs were visible",
        reason="RENTAL_PROBE_OK",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    CYCLE_WITHOUT_ALLCARDS = MessageTemplate(
        event="Cycle not passed: the all-cards GPU work proof did not prove every card this cycle",
        reason="RENTAL_PROBE_CYCLE_WITHOUT_ALLCARDS",
        severity="warning",
        category="runtime",
        impact="Score set to 0 for this cycle; every card proves itself next cycle",
    )
    CYCLE_WITHOUT_VERIFYX = MessageTemplate(
        event="Cycle not passed: VerifyX did not run this cycle",
        reason="RENTAL_PROBE_CYCLE_WITHOUT_VERIFYX",
        severity="warning",
        category="runtime",
        impact="Score set to 0 for this cycle; VerifyX runs next cycle",
    )
    PROBE_FAILED = MessageTemplate(
        event="Rental probe failed: a renter could not use this node",
        reason="RENTAL_PROBE_FAILED",
        severity="error",
        category="runtime",
        impact="Score set to 0 and the verified job cleared until a probe passes; the node is probed again next cycle while it stays idle",
    )
    # the remediation names the version the node must reach (rendered per node); the provider portal shows it
    DRIVER_BELOW_MINIMUM = MessageTemplate(
        event="Not rentable: the NVIDIA driver is below the required version",
        reason="NVIDIA_DRIVER_BELOW_MINIMUM",
        severity="error",
        category="policy",
        impact="Hidden and takes no new rentals until the driver is upgraded; a rental already on it is not touched",
        remediation="Upgrade the NVIDIA driver to the required version or newer in the same branch.",
    )
    NOT_YET_PROVEN = MessageTemplate(
        event="Not listed yet: no rental probe has passed on this node",
        reason="RENTAL_PROBE_NOT_YET_PROVEN",
        severity="warning",
        category="runtime",
        impact="Score set to 0 until a rental probe passes; the probe runs on the node while it is idle",
        remediation=(
            "Keep the node idle with the default renter image for its GPU and driver pulled; "
            "it is listed after the first rental probe that passes."
        ),
    )
    NOT_RUN_ON_VALIDATOR = MessageTemplate(
        event="Rental probe could not run: the validator lacks what it needs for this node",
        reason="RENTAL_PROBE_NOT_RUN_ON_VALIDATOR",
        severity="warning",
        category="runtime",
        impact="No score this cycle; the listing stays as the last cycle left it",
        remediation="Nothing to do on the node; the probe runs once the validator has what it needs.",
    )
    PROOF_UNREADABLE = MessageTemplate(
        event="Rental probe record could not be read",
        reason="RENTAL_PROBE_PROOF_UNREADABLE",
        severity="warning",
        category="runtime",
        impact="No score this cycle; the listing stays as the last cycle that could read the record left it",
        remediation="Nothing to do on the node; the record is read again next cycle.",
    )
    INCONCLUSIVE = MessageTemplate(
        event="Rental probe could not reach a verdict",
        reason="RENTAL_PROBE_INCONCLUSIVE",
        severity="warning",
        category="runtime",
        impact="Proceed without penalty; the probe runs again next cycle",
    )


class CpuTruthMessages:
    """DAH-2671 item 2a — corroborate advertised CPU(s) against sources the lscpu wrapper does not
    author. CPU_MISMATCH is an error that zeroes the score."""

    CPU_OK = MessageTemplate(
        event="CPU core count corroborated",
        reason="CPU_TRUTH_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )
    CPU_MISMATCH = MessageTemplate(
        event="Advertised CPU cores exceed the kernel-present CPU population",
        reason="CPU_TRUTH_MISMATCH",
        severity="error",
        category="env",
        impact="Score set to 0",
        remediation=(
            "Advertise the real CPU(s) count. The kernel-present CPU population "
            "(/sys/devices/system/cpu/present) is far below the reported core count."
        ),
    )
    CPU_UNKNOWN = MessageTemplate(
        event="CPU core count could not be corroborated",
        reason="CPU_TRUTH_UNKNOWN",
        severity="info",
        category="env",
        impact="Proceed without penalty",
    )


class SpecFloorMessages:
    """Scraped specs below the hardware floor no real GPU host is under. REJECTED fails the validation."""

    OK = MessageTemplate(
        event="Hardware specs above the floor",
        reason="SPEC_FLOOR_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )
    REJECTED = MessageTemplate(
        event="Hardware specs below the floor",
        reason="SPEC_FLOOR_REJECTED",
        severity="error",
        category="env",
        impact="Validation fails; under a live rental the score is set to 0",
        remediation=(
            "Report the machine's real specs: at least one CPU core, 4 GB of RAM per GPU, one card per "
            "counted GPU, and each card's own GPU UUID."
        ),
    )


class ReclaimableSecureMessages:
    """A Secure node on a machine its cloud can take back at any time. REJECTED fails the validation of a free node."""

    OK = MessageTemplate(
        event="Machine type check passed",
        reason="RECLAIMABLE_SECURE_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )
    REJECTED = MessageTemplate(
        event="Secure node on a Spot or preemptible cloud machine",
        reason="RECLAIMABLE_SECURE_REJECTED",
        severity="error",
        category="env",
        impact="Validation fails while the node is Secure and not rented. A running rental is not touched",
        remediation=(
            "The cloud can take this machine back at any time, so it can't be Secure. Open the node in the Provider "
            "Portal, click Change Tier and pick Spot or FLEX. A node can change tier once every 24 hours. Or run it on a "
            "machine that is not Spot or preemptible."
        ),
    )


class GraceHostArchMessages:
    """A Grace-module GPU (GB200, GB300) reported on a host that is not aarch64. REJECTED fails the validation."""

    OK = MessageTemplate(
        event="GPU model matches the host architecture",
        reason="GRACE_HOST_ARCH_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )
    REJECTED = MessageTemplate(
        event="Grace-module GPU on a host that is not aarch64",
        reason="GRACE_HOST_ARCH_REJECTED",
        severity="error",
        category="env",
        impact="Validation fails",
        remediation="GB200 and GB300 are Grace modules with an aarch64 host. Report the GPU model the machine has.",
    )
    REJECTED_WHILE_RENTED = MessageTemplate(
        event="Grace-module GPU on a host that is not aarch64, left alone under a live rental",
        reason="GRACE_HOST_ARCH_REJECTED_WHILE_RENTED",
        severity="warning",
        category="env",
        impact="Proceed while the rental lasts",
        remediation="GB200 and GB300 are Grace modules with an aarch64 host. Report the GPU model the machine has.",
    )


class DockerCpuMessages:
    """The Docker daemon sees fewer CPUs than the machine reports. MISMATCH fails the validation."""

    OK = MessageTemplate(
        event="Docker CPU count check passed",
        reason="DOCKER_CPU_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )
    MISMATCH = MessageTemplate(
        event="Docker sees fewer CPUs than the machine",
        reason="DOCKER_CPU_MISMATCH",
        severity="error",
        category="env",
        impact="Score set to 0 for this cycle; rentals on this node fail until Docker sees every CPU",
    )
    WARNING = MessageTemplate(
        event="Docker sees fewer CPUs than the machine",
        reason="DOCKER_CPU_MISMATCH",
        severity="warning",
        category="env",
        impact="Warning only: score unchanged",
    )


class GpuKernelCountMessages:
    """Reported GPU list against the kernel's list (/proc/driver/nvidia/gpus). COUNT_MISMATCH
    fails the validation; UUID_MISMATCH is logged only."""

    COUNT_OK = MessageTemplate(
        event="Reported GPUs match the kernel's GPU list",
        reason="GPU_KERNEL_COUNT_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )
    COUNT_MISMATCH = MessageTemplate(
        event="Reported GPU count exceeds the kernel's GPU list",
        reason="GPU_KERNEL_COUNT_MISMATCH",
        severity="error",
        category="env",
        impact="Validation failed; score set to 0",
        remediation=(
            "Report only the GPUs this host has. The NVIDIA kernel driver "
            "(/proc/driver/nvidia/gpus) lists fewer cards than the node reports."
        ),
    )
    COUNT_MISMATCH_HOST_SHADOW = MessageTemplate(
        event="Reported GPU count exceeds the host kernel's GPU list",
        reason="GPU_KERNEL_COUNT_HOST_VIEW_SHADOW",
        severity="warning",
        category="env",
        impact="Shadow observation only: the validation result was NOT changed",
    )
    UUID_MISMATCH = MessageTemplate(
        event="Reported GPU UUIDs are missing from the kernel's GPU list",
        reason="GPU_KERNEL_UUID_MISMATCH",
        severity="warning",
        category="env",
        impact="Shadow observation only: the validation result was NOT changed",
    )
    UNATTACHABLE = MessageTemplate(
        event="A reported GPU cannot be attached to a container",
        reason="GPU_KERNEL_UNATTACHABLE",
        severity="error",
        # an availability error: the backend hides the node and refuses new rentals, a rental on it runs on
        category=AVAILABILITY_CATEGORY,
        impact="Validation failed; score set to 0. Node hidden and not rentable until the GPU attaches again "
        "(a running rental is kept)",
        remediation=(
            "Every rent on the listed GPU fails. Restart the executor container, or reboot the host "
            "if the GPU is still missing."
        ),
    )
    NOT_EVALUATED = MessageTemplate(
        event="Kernel GPU list not available; reported GPU count not evaluated",
        reason="GPU_KERNEL_COUNT_NOT_EVALUATED",
        severity="info",
        category="env",
        impact="Proceed without penalty",
    )
    SKIPPED = MessageTemplate(
        event="Kernel GPU count check disabled",
        reason="GPU_KERNEL_COUNT_DISABLED",
        severity="info",
        category="env",
        impact="Proceed",
    )


class ProviderSideLoadMessages:
    """DAH-2734 — the CPU/disk twin of the foreign-GPU gate: a provider who runs another
    subnet's miner on a listed machine sells capacity he already uses himself. Shadow
    (without enforcement) renders LOAD_ABOVE_LIMIT as a
    warning and keeps passed=True; only PROVIDER_SIDE_LOAD_ENFORCEMENT_ENABLED zeroes the
    score, and only for the CPU half — a disk figure above the limit is reported, never
    scored, because it is read once and carries every docker category nobody enumerated."""

    LOAD_OK = MessageTemplate(
        event="Provider-side load within limits",
        reason="PROVIDER_SIDE_LOAD_OK",
        severity="info",
        category="policy",
        impact="Proceed",
    )
    LOAD_ABOVE_LIMIT = MessageTemplate(
        event="Provider-side workload consumes the machine's CPU or disk",
        reason="PROVIDER_SIDE_LOAD_ABOVE_LIMIT",
        severity="error",
        category="policy",
        impact="Score set to 0",
        remediation=(
            "A workload outside Lium containers holds this machine's CPU or disk "
            "(another subnet's miner, or host-side jobs). Stop it, then re-run your node. "
            "Capacity you sell on Lium must be free for the renter."
        ),
    )
    NOT_MEASURABLE = MessageTemplate(
        event="Provider-side load not measurable this cycle",
        reason="PROVIDER_SIDE_LOAD_UNKNOWN",
        severity="info",
        category="policy",
        impact="Proceed without penalty",
    )


class FinalizeMessages:
    COMPLETED = MessageTemplate(
        event="Validation task completed",
        reason="VALIDATION_COMPLETED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )


class CachedTemplateMessages:
    """DAH-2265 — cached-template verification.

    Confirms whether the executor has the recommended default image pre-pulled so
    DOCKER_PULL is a no-op for default-template rentals. Templates carry severity="info"
    (advisory) by default; the check renders the two bad signals (NOT_CACHED,
    DIGEST_MISMATCH) with a severity="error" override and fails verification — see
    ``CachedTemplateVerificationCheck``.
    """

    CACHED = MessageTemplate(
        event="Recommended default image is cached on executor",
        reason="RECOMMENDED_IMAGE_CACHED",
        severity="info",
        category="runtime",
        impact="None — default-template DOCKER_PULL will be a no-op",
    )
    NOT_CACHED = MessageTemplate(
        event="Recommended default image not cached on executor",
        reason="RECOMMENDED_IMAGE_NOT_CACHED",
        severity="info",
        category="runtime",
        impact=(
            "None (advisory) — default-template rentals will pay a docker pull "
            "until the executor pre-pull catches up"
        ),
        remediation=(
            "Pull the recommended image named in this event on the host to see why the "
            "executor's pre-pull could not fetch it; the executor retries on its own."
        ),
    )
    PENDING = MessageTemplate(
        event="Recommended default image not cached yet on a newly seen executor",
        reason="RECOMMENDED_IMAGE_PENDING",
        severity="info",
        category="runtime",
        impact=(
            "None this cycle — a newly seen node is not failed on this check until its first "
            "pre-pull sweep completes or the grace window ends"
        ),
        remediation=(
            "No action needed yet: the executor's pre-pull may still be fetching the image, or "
            "the executor does not report its pre-pull state and the node gets the time bound "
            "only. If the image is still missing when the grace ends, this check fails and "
            "quotes the executor's pull error when it reported one."
        ),
    )
    UPDATE_PENDING = MessageTemplate(
        event="Recommended default image changed and the node does not hold it yet",
        reason="RECOMMENDED_IMAGE_UPDATE_PENDING",
        severity="info",
        category="runtime",
        impact=(
            "None this cycle — a node is not failed against a newly published recommended image "
            "until the switch window ends"
        ),
        remediation=(
            "No action needed yet: the executor's pre-pull fetches the new image on its next "
            "refresh. If the image is still missing or stale when the window ends, this check "
            "fails and quotes the executor's pull error when it reported one."
        ),
    )
    SKIPPED = MessageTemplate(
        event="Cached-template verification skipped",
        reason="RECOMMENDED_IMAGE_CHECK_SKIPPED",
        severity="info",
        category="runtime",
        impact="None — could not determine the recommended image this cycle",
    )
    DIGEST_MATCH = MessageTemplate(
        event="Recommended image digest matches the published manifest",
        reason="RECOMMENDED_IMAGE_DIGEST_MATCH",
        severity="info",
        category="runtime",
        impact="None — node holds current content under this tag",
    )
    DIGEST_MISMATCH = MessageTemplate(
        event="Recommended image digest differs from the published manifest",
        reason="RECOMMENDED_IMAGE_DIGEST_MISMATCH",
        severity="info",
        category="runtime",
        impact="None (advisory) — node serves STALE content under an unchanged tag",
        remediation=(
            "Provider should re-pull repo:tag to fetch the latest content; "
            "the executor cache pre-pull may be broken or disabled."
        ),
    )
    DIGEST_SKIPPED = MessageTemplate(
        event="Recommended image digest check skipped",
        reason="RECOMMENDED_IMAGE_DIGEST_SKIPPED",
        severity="info",
        category="runtime",
        impact="None — digest unknown this cycle (no backend digest / unreadable RepoDigests)",
    )


class LiumdVerifyMessages:
    """The liumd transport's events."""

    SKIPPED = MessageTemplate(
        event="Local verification skipped",
        reason="LOCAL_VERIFY_SKIPPED",
        severity="info",
        category="transport",
        impact="None — nothing for the local path to run this cycle",
    )
    FALLBACK = MessageTemplate(
        event="Local verification not used, SSH path taken",
        reason="LOCAL_VERIFY_FALLBACK",
        severity="info",
        category="transport",
        impact="None on the verdict — the SSH-driven checks decide; only the time saved is lost",
    )
    CONSUMED = MessageTemplate(
        event="Local verification answered in one call",
        reason="LOCAL_VERIFY_OK",
        severity="info",
        category="transport",
        impact="The matmul and VerifyX verdicts below come from the executor's local run, judged by the validator",
    )
    ENFORCE_FAILED = MessageTemplate(
        event="Local verification failed in enforce mode",
        reason="LOCAL_VERIFY_FAILED",
        severity="error",
        category="transport",
        impact="The GPU step could not be proven this cycle; the SSH path is not run in enforce mode",
        remediation="Check liumd, the host's GPU state and the chain fields in the answer.",
    )
    SHADOW = MessageTemplate(
        event="Local verification shadow comparison",
        reason="LOCAL_VERIFY_SHADOW",
        severity="info",
        category="transport",
        impact="None — the SSH verdict stands; this line only records the comparison",
    )


class RentedPodResourcesMessages:
    """DAH-4564 — a host script `docker update --cpuset-cpus`-pins a rented pod, or cuts its CPU quota,
    below 95% of the cores rented, or cuts its reachable memory below 95% of the memory it was created with:
    RESOURCES_REDUCED zeroes the score. A raised oom_score_adj is recorded
    in the event and never scored: a renter running as root can raise it himself."""

    RESOURCES_OK = MessageTemplate(
        event="Rented pod CPU and memory resources match the deployment",
        reason="RENTED_POD_RESOURCES_OK",
        severity="info",
        category="policy",
        impact="Proceed",
    )
    RESOURCES_REDUCED = MessageTemplate(
        event="Host pinned or throttled a rented pod below 95% of its advertised CPUs or memory",
        reason="RENTED_POD_RESOURCES_REDUCED",
        severity="error",
        category="policy",
        impact="Score set to 0",
        remediation=(
            "A host-side script changed the renter's container with `docker update` "
            "(--cpuset-cpus, --cpus, --cpu-quota, --memory or --cpuset-mems) or in its cgroup. A rental must keep "
            "at least 95% of its advertised cores in both its cpuset and its CPU quota, and of the memory it was "
            "created with, counting the RAM of the NUMA nodes it may use; remove the script or loosen it to that."
        ),
    )
    SWAP_ALLOWED = MessageTemplate(
        event="Host lets a rented pod that was created without swap use swap",
        reason="RENTED_POD_SWAP_ALLOWED",
        severity="error",
        category="policy",
        impact="Score set to 0",
        remediation=(
            "The rental was created with no swap (memory equal to memory+swap), but memory.swap.max on the "
            "pod's cgroup and all its parents is above 0 or max, so it was raised after create. On a rental made with "
            "runc before 1.6 a `systemctl daemon-reload` does this. Set memory.swap.max back to 0."
        ),
    )
    SWAP_ALLOWED_RECORDED = MessageTemplate(
        event="Host lets a rented pod that was created without swap use swap (recorded only)",
        reason="RENTED_POD_SWAP_ALLOWED",
        severity="warning",
        category="policy",
        impact="Proceed without penalty; recorded only while RENTED_POD_SWAP_SCORE_ENABLED is off",
        remediation=SWAP_ALLOWED.remediation,
    )
    MEMORY_REDUCED_RECORDED = MessageTemplate(
        event="Host cut a rented pod's memory below 95% of the memory it was created with (recorded only)",
        reason="RENTED_POD_MEMORY_REDUCED",
        severity="warning",
        category="policy",
        impact="Proceed without penalty; recorded only while RENTED_POD_MEMORY_SCORE_ENABLED is off",
        remediation=RESOURCES_REDUCED.remediation,
    )
    HOST_RAM_TAKEN = MessageTemplate(
        event="Host memory outside Lium containers exceeds what the rented pods' limits leave",
        reason="RENTED_POD_HOST_RAM_TAKEN",
        severity="error",
        category="policy",
        impact="Score set to 0",
        remediation=(
            "Processes, VMs or containers outside Lium's pods hold more unreclaimable memory than the host's RAM "
            "less the rented pods' memory limits (see host_ram, in kB), so a renter cannot get the memory it "
            "rented. Stop them or move them off this machine."
        ),
    )
    PROC_FUSE_DISCONNECTED = MessageTemplate(
        event="A rented pod's /proc is disconnected on the host",
        reason="RENTED_POD_PROC_FUSE_DISCONNECTED",
        severity="warning",
        category="runtime",
        impact="Proceed without penalty; the renter's pod cannot read /proc/sys",
        remediation=(
            "The pod's /proc/sys answers 'Transport endpoint is not connected': its FUSE connection to "
            "sysbox-fs is gone. This read does not show why; a sysbox-fs restart under the pod is reported "
            "separately as RENTED_POD_OWNERSHIP_RUNTIME_RESTARTED. Restarting sysbox breaks every other "
            "running pod: contact support before changing anything on the host."
        ),
    )
    RESOURCES_UNKNOWN = MessageTemplate(
        event="Rented pod CPU resources could not be read",
        reason="RENTED_POD_RESOURCES_UNKNOWN",
        severity="info",
        category="policy",
        impact="Proceed without penalty",
    )
    NOT_RENTED = MessageTemplate(
        event="Rented pod resources check skipped: no running rental",
        reason="RENTED_POD_RESOURCES_NOT_RENTED",
        severity="info",
        category="policy",
        impact="Proceed",
    )
    SKIPPED = MessageTemplate(
        event="Rented pod resources check disabled",
        reason="RENTED_POD_RESOURCES_DISABLED",
        severity="info",
        category="policy",
        impact="Proceed",
    )


class RentedPodStorageMessages:
    """DAH-7639 — a rented pod's recorded disk limit (--storage-opt size) is not what the pod's root shows."""

    OK = MessageTemplate(
        event="Rented pods see their disk limit",
        reason="RENTED_POD_STORAGE_LIMIT_OK",
        severity="info",
        category="env",
        impact="Proceed",
    )
    NOT_APPLIED = MessageTemplate(
        event="A rented pod's disk limit is not applied",
        reason="RENTED_POD_STORAGE_LIMIT_NOT_APPLIED",
        severity="error",
        category="env",
        impact="Proceed; score not changed. The renter can fill the host's Docker storage (see pods[]: "
        "storage_opt_size and the root_bytes the pod sees)",
        remediation="Docker took the pod's --storage-opt size but the host does not enforce it. Set up Docker "
        "storage that does (overlay2 on xfs mounted with pquota, without the containerd image store): "
        "https://docs.lium.io/providers/nodes/docker-storage . " + STORAGE_LIMIT_CHECK_SENTENCE,
    )
    UNKNOWN = MessageTemplate(
        event="Rented pod disk limit could not be read",
        reason="RENTED_POD_STORAGE_LIMIT_UNKNOWN",
        severity="info",
        category="env",
        impact="Proceed without penalty",
    )
    NOT_RENTED = MessageTemplate(
        event="Rented pod disk limit check skipped: no running rental",
        reason="RENTED_POD_STORAGE_LIMIT_NOT_RENTED",
        severity="info",
        category="env",
        impact="Proceed",
    )


class RentedPodNetworkMessages:
    SUMMARY = MessageTemplate(
        event="Rented pod network summary",
        reason="RENTED_POD_NETWORK_SUMMARY",
        severity="info",
        category="runtime",
        impact="Proceed; observation only",
    )
    FANOUT = MessageTemplate(
        event="Rented pod network summary needs review",
        reason="RENTED_POD_OUTBOUND_FANOUT",
        severity="warning",
        category="runtime",
        impact="Proceed; observation only",
    )
    UNREAD = MessageTemplate(
        event="Rented pod network summary not read",
        reason="RENTED_POD_NETWORK_UNREAD",
        severity="info",
        category="runtime",
        impact="Proceed; observation only",
    )
    NOT_RENTED = MessageTemplate(
        event="Rented pod network summary skipped: no running rental",
        reason="RENTED_POD_NETWORK_NOT_RENTED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )


class RentedFabricPortMessages:
    OK = MessageTemplate(
        event="Rented node fabric ports up",
        reason="RENTED_FABRIC_PORT_OK",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    DOWN = MessageTemplate(
        event="Rented node lost a fabric port it had active",
        reason="RENTED_FABRIC_PORT_DOWN",
        severity="warning",
        category="runtime",
        impact="Proceed; the backend decides whom to tell",
    )
    UNREAD = MessageTemplate(
        event="Rented node fabric ports not read",
        reason="RENTED_FABRIC_PORT_UNREAD",
        severity="info",
        category="runtime",
        impact="Proceed; no verdict this cycle",
    )
    NOT_RENTED = MessageTemplate(
        event="Fabric port check skipped: no running rental",
        reason="RENTED_FABRIC_PORT_NOT_RENTED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )


class RentedPodOwnershipMessages:
    OK = MessageTemplate(
        event="Rented pod files are owned inside its user namespace",
        reason="RENTED_POD_OWNERSHIP_OK",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    SHIFTED = MessageTemplate(
        event="Rented pod files are owned outside its user namespace",
        reason="RENTED_POD_OWNERSHIP_SHIFTED",
        severity="warning",
        category="runtime",
        impact="Proceed; incorrect ownership can break package installation, root login, or sudo until repaired",
        remediation="The host stopped without a clean shutdown and the pod was restarted with a new "
        "user-namespace range, so its files now belong to nobody inside it. A restart does not repair it. "
        "Contact support: the renter is moved to a fresh pod free of charge. Do not change file ownership "
        "on the host yourself, and shut the host down cleanly to avoid this.",
    )
    SHIFTED_AFTER_CONTAINER_RESTART = MessageTemplate(
        event="Rented pod files are owned outside its user namespace",
        reason="RENTED_POD_OWNERSHIP_SHIFTED",
        severity="warning",
        category="runtime",
        impact="Proceed; incorrect ownership can break package installation, root login, or sudo until repaired",
        remediation="The pod's container was created or restarted while the host kept running (not a host "
        "reboot), and it came back with a user-namespace range its files are not in, so they belong to nobody inside it. "
        "A restart does not repair it. Contact support: the renter is moved to a fresh pod free of charge. "
        "Do not change file ownership on the host or restart a rented pod's container yourself.",
    )
    SHIFTED_MIXED = MessageTemplate(
        event="Rented pod files are owned outside its user namespace",
        reason="RENTED_POD_OWNERSHIP_SHIFTED",
        severity="warning",
        category="runtime",
        impact="Proceed; incorrect ownership can break package installation, root login, or sudo until repaired",
        remediation="The shifted pods do not share one cause. A pod created after the boot, or started 600 seconds "
        "or more after it when its creation time is unknown, was created or restarted while the host kept running. "
        "A pod created before the boot, or started sooner after it when its creation time is unknown, came back "
        "after the host stopped without a clean shutdown. A restart does not repair it. Contact support: the "
        "renters are moved to fresh pods free of charge. Do not change file ownership on the host or restart "
        "a rented pod's container yourself, and shut the host down cleanly.",
    )
    RUNTIME_RESTARTED = MessageTemplate(
        event="Container runtime restarted under running rented pods",
        reason="RENTED_POD_OWNERSHIP_RUNTIME_RESTARTED",
        severity="warning",
        category="runtime",
        impact="Proceed; pods running across a sysbox or NVIDIA fabric manager restart can lose /proc paths or NVLink",
        remediation="A runtime service listed in runtime_restarted_under_pods started after the listed pods, at the "
        'time in runtime_started_at (which can be days before this report; "unknown" when the host\'s boot time '
        "could not be read). "
        "Contact support before changing anything on the host; restarting the pod alone does not repair it.",
    )
    UNREAD = MessageTemplate(
        event="Rented pod file ownership not read",
        reason="RENTED_POD_OWNERSHIP_UNREAD",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    NOT_RENTED = MessageTemplate(
        event="Rented pod file ownership skipped: no running rental",
        reason="RENTED_POD_OWNERSHIP_NOT_RENTED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )


class GpuAttestationIdentityMessages:
    # DAH-4551: warning in shadow; fails the node under GPU_ATTESTATION_IDENTITY_ENFORCEMENT_ENABLED.
    MISMATCH = MessageTemplate(
        event="GPU identity does not match the NVIDIA-signed card identity",
        reason="GPU_IDENTITY_MISMATCH",
        severity="warning",
        category="policy",
        impact="Score set to 0 while the finding stands",
        remediation="Report the GPUs the host really has: each GPU UUID must stay on the same physical card, "
        "and nothing may intercept NVML or nvidia-smi on the host or in the executor container.",
    )
    # The fallback for cards that cannot attest: the same card under a new UUID (serial or slots kept).
    SWAPPED = MessageTemplate(
        # Neutral on purpose: "every UUID new in the same slots" is also what replacing every card looks like.
        event="GPU UUIDs changed: new UUIDs in the same slots, or a known card under a new UUID",
        reason="GPU_UUID_SWAPPED",
        severity="warning",
        category="policy",
        impact="Score set to 0 while the finding stands",
        remediation="Report each GPU under its real UUID; a GPU UUID must not change while the card stays.",
    )
    # A UUID whose model, memory or serial changed, or one host listing several models.
    INCONSISTENT = MessageTemplate(
        event="GPU details are inconsistent with what this UUID reported before",
        reason="GPU_IDENTITY_INCONSISTENT",
        severity="warning",
        category="policy",
        impact="Score set to 0 while the finding stands",
        remediation="Each GPU UUID must keep its model, memory size and serial; a node lists one GPU model.",
    )
    # Fails in every mode: the node keeps its anchored cards and does not verify on the new ones.
    REANCHOR_REFUSED = MessageTemplate(
        event="GPU set change refused: the new GPUs' identity is not verifiable",
        reason="GPU_REANCHOR_REFUSED",
        severity="warning",
        category="policy",
        impact="Score set to 0; the node is verified on its own GPUs again",
        remediation="Report the GPUs the host really has under their real UUIDs. A GPU another node lists, or a card "
        "already known under another UUID, is not accepted as this node's.",
    )
    # Expected on most hosts: NVML only attests Hopper/Blackwell cards in Confidential Computing mode.
    UNAVAILABLE = MessageTemplate(
        event="GPU attestation not available on this node",
        reason="GPU_ATTESTATION_UNAVAILABLE",
        severity="info",
        category="policy",
        impact="Proceed",
    )
    # Fails the node only under CC_VBIOS_MINIMUM_ENFORCEMENT_ENABLED; in shadow it is a log line.
    CC_VBIOS_BELOW_MINIMUM = MessageTemplate(
        event="GPU VBIOS is below NVIDIA's minimum for multi-GPU Confidential Computing",
        reason="CC_VBIOS_BELOW_MINIMUM",
        severity="warning",
        category="policy",
        impact="Score set to 0 while the finding stands",
        remediation="Pause new rentals and wait for running ones to end, since the update restarts the host. Then "
        "update every GPU's VBIOS to at least NVIDIA's minimum for CC in R595 (B200 97.00.E4.00.xx, B300 97.10.64.00.xx).",
    )
    OK = MessageTemplate(
        event="GPU identity verified against NVIDIA's root",
        reason="GPU_IDENTITY_OK",
        severity="info",
        category="policy",
        impact="Proceed",
    )


SSHD_BOOTSTRAP_REMEDIATION = (
    "sshd does not start inside containers on this node, so renters cannot SSH in. Common cause: the host's "
    "container runtime leaves /run/sshd not owned by root or group/world-writable (sshd refuses to start: "
    '"/run/sshd must be owned by root and not group or world-writable"). Fix the runtime/image setup so '
    "a fresh container gets a root-owned /run/sshd with mode 755, then check that `docker run --rm ubuntu sh -c "
    "'apt-get update -qq && apt-get install -y -qq openssh-server && mkdir -p /run/sshd && /usr/sbin/sshd -t'` "
    "succeeds. Each validation cycle starts sshd in a fresh container on the node again; the node is validated again the "
    "cycle sshd starts there."
)


class SshdBootstrapMessages:
    FAILED = MessageTemplate(
        event="sshd does not start in containers on this node",
        reason="SSHD_BOOTSTRAP_FAILED",
        severity="warning",
        category="runtime",
        impact="Score set to 0 and Lium's filler on the node removed until sshd starts in a container on this node",
        remediation=SSHD_BOOTSTRAP_REMEDIATION,
    )
    # the same finding while SSHD_BOOTSTRAP_ENFORCEMENT_ENABLED is off: logged, score unchanged
    FAILED_OBSERVED = MessageTemplate(
        event="sshd does not start in containers on this node (not enforced)",
        reason="SSHD_BOOTSTRAP_FAILED_OBSERVED",
        severity="warning",
        category="runtime",
        impact="None: SSHD_BOOTSTRAP_ENFORCEMENT_ENABLED is off",
        remediation=SSHD_BOOTSTRAP_REMEDIATION,
    )
    OK = MessageTemplate(
        event="No sshd start failure recorded for this node",
        reason="SSHD_BOOTSTRAP_OK",
        severity="info",
        category="runtime",
        impact="Proceed",
    )


class SshdAuthLogMessages:
    LOGINS = MessageTemplate(
        event="Executor sshd logins since the last cycle",
        reason="SSHD_AUTH_LOGINS",
        severity="info",
        category="runtime",
        impact="Proceed; observation only",
    )
    UNREAD = MessageTemplate(
        event="Executor sshd logins not read",
        reason="SSHD_AUTH_LOG_UNREAD",
        severity="info",
        category="runtime",
        impact="Proceed; observation only",
    )


class StaticSshdPushMessages:
    """A pin marked CRITICAL (a critical OpenSSH/OpenSSL CVE) is pushed into running rented pods that run
    an older pinned static sshd. Never scored: the validator's own update, not the node's fault."""

    SKIPPED = MessageTemplate(
        event="Pinned sshd push not needed",
        reason="STATIC_SSHD_PUSH_SKIPPED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    UP_TO_DATE = MessageTemplate(
        event="Rented pods run the current pinned sshd",
        reason="STATIC_SSHD_UP_TO_DATE",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    PUSHED = MessageTemplate(
        event="Pushed the critical pinned sshd into running rented pods",
        reason="STATIC_SSHD_PUSHED",
        severity="info",
        category="runtime",
        impact="Proceed",
    )
    PUSH_FAILED = MessageTemplate(
        event="Could not push the critical pinned sshd into a running rented pod",
        reason="STATIC_SSHD_PUSH_FAILED",
        severity="warning",
        category="runtime",
        impact="Proceed without penalty; retried on the next check",
    )


# DAH-5933: the run left the backend's rental probe, or VerifyX, too little time; the validator's budget, not the
# node, decides that, so it is no failed check: an idle node carries its last scored result too
NO_TASK_TIME_REASONS = (
    RentalVerificationMessages.NO_TASK_TIME.reason,
    VerifyXMessages.NO_TASK_TIME.reason,
)
# results the cycle's snapshot cannot score, held for the cycle-end rented read: a budget stop (above), or a node the
# backend found rented after the snapshot listed it idle (its GPU count and pool come from that read, never the snapshot)
# a rental that started after the cycle-start snapshot: one the backend found during the check, or a renter's create
# the run stopped for (DAH-5750). The cycle saw the rental state change, so its kept result never stands in for it,
# but for an idle pass before a create stop (DAH-7343, executor_rollout.kept_result_stands_in)
RENTED_AFTER_START_REASONS = (
    RentalVerificationMessages.RENTED_SINCE_THE_SNAPSHOT.reason,
    TenantEnforcementMessages.RENTED_SINCE_CYCLE_START.reason,
)
CYCLE_END_READ_REASONS = (*NO_TASK_TIME_REASONS, *RENTED_AFTER_START_REASONS)
# DAH-5933 review at ea74f37: a budget stop after a check that already zeroed the cycle's score. Its own code, since
# the last event before the stop can be one a rollout withholds (a warn-only EXECUTOR_IMAGE_OUTDATED): no rule withholds
# or carries this one, so the zero is published as it is
ZEROED_BEFORE_THE_BUDGET_STOP = "SCORE_ZEROED_BEFORE_THE_TASK_TIME_RAN_OUT"
