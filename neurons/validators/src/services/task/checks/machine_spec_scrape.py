from __future__ import annotations

import asyncio
import json
import logging
import re
import shlex
from collections.abc import Iterator
from dataclasses import dataclass, fields, replace
from typing import Any

from services.file_encrypt_service import ORIGINAL_KEYS
from services.gpu_spec_table import classify_gpu_model, list_sxm_on_pcie_adapter_as_pcie
from services.nvidia_devices import read_kernel_gpu_view

from core.config import settings
from core.utils import _m, get_extra_info
from services import executor_payload

from ..messages import MachineSpecMessages as Msg
from ..messages import MessageTemplate, render_message
from ..models import ValidationEvent
from ..pipeline import CheckResult, Context
from .banned_provider import KernelGpuViews, kernel_gpu_view_with_source
from .gpu_identity import (
    PARTIAL_READ_REASONS,
    enforced,
    evaluate_gpu_identity,
    event_fields,
    log_gpu_identity,
)
from .gpu_loss_hold import GpuLossHoldCheck
from .rented_gpu_drop import RentedGpuDropCheck, missing_gpus_under_reset

logger = logging.getLogger(__name__)

# reasons a container's own read cannot settle: the card list, or a card source it could not see
_KERNEL_VIEW_REASONS = frozenset(
    {"nvidia_module_missing", "proc_driver_missing", "proc_source_missing", "nvml_source_missing"}
)

# The scrape says only two things on stdout: a Fernet token when it worked, and a JSON object
# with an "error" key when it ran but had nothing to report. Every Fernet token is base64url of
# a 0x80 version byte, so this prefix separates ours from whatever the miner's image printed.
FERNET_TOKEN_PREFIX = "gAAAAA"

# How much stdout the miner puts in front of the scrape's own line is his choice, not a bounded
# amount, so only the last lines are searched and only so many candidates are decrypted — both
# run synchronously on the event loop shared with every other executor in the cycle.
STDOUT_SEARCH_TAIL_BYTES = 256 * 1024
MAX_PAYLOAD_DECRYPT_ATTEMPTS = 20


def _lines_from_the_end(stdout: str) -> Iterator[str]:
    # whole lines, newest first, until the window is spent — a token that is itself longer than
    # the window would lose its prefix to a byte-wise cut and be dropped by every reader below
    end = len(stdout)
    scanned = 0
    while end > 0 and scanned < STDOUT_SEARCH_TAIL_BYTES:
        start = stdout.rfind("\n", 0, end)
        yield stdout[start + 1 : end]
        scanned += end - start
        end = start


def _update_keys(data: Any, key_mapping: dict[str, str]) -> Any:
    if isinstance(data, dict):
        updated: dict[str, Any] = {}
        for key, value in data.items():
            original_key = key_mapping.get(key, key)
            updated[original_key] = _update_keys(value, key_mapping)
        return updated
    if isinstance(data, list):
        return [_update_keys(item, key_mapping) for item in data]
    return data


def _deobfuscate(spec: dict[str, Any], obfuscation_keys: dict[str, str] | None) -> dict[str, Any]:
    if not obfuscation_keys:
        return spec
    reverse = {v: k for k, v in obfuscation_keys.items()}
    first_pass = _update_keys(spec, reverse)
    return _update_keys(first_pass, ORIGINAL_KEYS)


def _normalize_liumd_document(raw: dict[str, Any]) -> dict[str, Any]:
    return _update_keys(_deobfuscate(raw, None), ORIGINAL_KEYS)


def normalize_liumd_specs(raw: dict[str, Any]) -> dict[str, Any]:
    """The liumd machine-scrape document in the validator's normalized specs shape."""
    specs = _normalize_liumd_document(raw)
    # the vloopback mount test is reported in the scrape event only; the stored specs do not carry it
    specs.pop("vloopback_check", None)
    return specs


def _normalize_gpu_details(gpu_details: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for detail in gpu_details:
        name = detail.get("name")
        if isinstance(name, str) and name:
            detail = {**detail, "name": classify_gpu_model(name, detail.get("capacity"))}
        elif name is not None and not isinstance(name, str):
            detail = {**detail, "name": None}
        normalized.append(detail)
    return normalized


def _identity_cards(block: Any) -> list[dict[str, Any]]:
    cards = block.get("cards") if isinstance(block, dict) else None
    return [card for card in cards if isinstance(card, dict)] if isinstance(cards, list) else []


async def _identity_kernel_uuids(
    ctx: Context, cards: list[dict[str, Any]]
) -> tuple[list[str] | None, KernelGpuViews | None]:
    """The cycle's kernel card list, else the host's whole list in enforce.

    Shadow must stay outcome-neutral in task time: it uses the cycle's own list and does not add
    the host read. Enforce may use the read's host list, or take that one read, when the list does
    not name every card the block does.
    """
    if ctx.ssh is None:
        return None, None
    wanted = {
        str(card.get("uuid")).strip().lower()
        for card in cards
        if isinstance(card, dict) and card.get("uuid")
    }
    views = await kernel_gpu_view_with_source(ctx)
    own = [uuid for uuid in views.view.uuids or [] if str(uuid).strip()]
    covered = not wanted or bool(own) and wanted <= {str(uuid).strip().lower() for uuid in own}
    if covered or settings.VALIDATOR_LIUMD_EVIDENCE_MODE != "enforce":
        return own or None, views
    host = [uuid for uuid in views.host_all_uuids or [] if str(uuid).strip()]
    if host and wanted <= {str(uuid).strip().lower() for uuid in host}:
        return host, views
    try:
        host_view = await read_kernel_gpu_view(ctx.ssh, host_view=True)
    except Exception:
        return own or None, views
    host = [uuid for uuid in host_view.uuids or [] if str(uuid).strip()]
    if host and (not wanted or wanted <= {str(uuid).strip().lower() for uuid in host}):
        return host, views
    return own or None, views


def _decrypt_payload(ctx: Context, stdout: str) -> str:
    # decrypt the scrape's Fernet token out of whatever else the executor printed
    #
    # The token is the scrape's own print, but the image decides what surrounds it: a .pth or
    # sitecustomize prints before it, an atexit handler after it. Searching newest-first beats
    # betting on a fixed position.
    if not ctx.encrypt_key:
        raise ValueError("Missing encrypt_key in context")

    last_exc: Exception | None = None
    attempts = 0
    for line in _lines_from_the_end(stdout):
        candidate = line.strip()
        if not candidate.startswith(FERNET_TOKEN_PREFIX):
            continue
        try:
            return ctx.services.ssh.decrypt_payload(ctx.encrypt_key, candidate)
        except Exception as exc:
            last_exc = exc
        attempts += 1
        if attempts == MAX_PAYLOAD_DECRYPT_ATTEMPTS:
            break

    raise last_exc or ValueError("No scrape payload on stdout")


@dataclass(frozen=True)
class ScrapeFailure:
    """The reason code a failed scrape run gets, plus the cause fields its event carries."""

    template: MessageTemplate
    error_type: str | None = None
    scrape_error: str | None = None
    gpu_scrape_error: str | None = None

    def cause_event_fields(self) -> dict[str, str]:
        return {
            field.name: getattr(self, field.name)
            for field in fields(self)
            if field.name != "template" and getattr(self, field.name) is not None
        }


def _liumd_no_gpu_failure(specs: dict[str, Any]) -> ScrapeFailure:
    gpu_scrape_error = specs.get("gpu_scrape_error")
    if gpu_scrape_error:
        return ScrapeFailure(
            Msg.SCRAPE_FAILED_DRIVER,
            scrape_error="no_gpu_details",
            gpu_scrape_error=str(gpu_scrape_error)[:200],
        )
    return ScrapeFailure(Msg.SCRAPE_FAILED_NO_GPU, scrape_error="no_gpu_details")


# The scrape's own NVML reading on the host says the node cannot serve a GPU: NVML answered with zero cards
# (SCRAPE_FAILED_NO_GPU), or raised one of these nvml.h return codes (SCRAPE_FAILED_DRIVER): driver not
# loaded, GPU lost, GPU requires reset, GPU not found. Anything else stays a plain halt: the library copied
# to a temp file that a full or read-only disk refuses (LIBRARY_NOT_FOUND), a driver/library mismatch that
# leaves pods started before the upgrade working, a permission or memory error, UNKNOWN (999, which names
# no fault), and SCRAPE_FAILED_ON_HOST (a missing interpreter or a traceback says nothing of the GPU).
HOST_GPU_RUNTIME_DEAD_NVML_CODES = frozenset({9, 15, 16, 28})
_NVML_ERROR_CODE_RX = re.compile(r"^NVMLError\w*\((\d+)\)")
HOST_GPU_RUNTIME_FAULT_IMPACT = (
    "Validation halted — GPU runtime dead on the host of a rented node: verified job cleared, "
    "executor marked inactive until a clean scrape"
)


def _gpu_runtime_is_dead(failure: ScrapeFailure) -> bool:
    if failure.template.reason == Msg.SCRAPE_FAILED_NO_GPU.reason:
        return True
    if failure.template.reason != Msg.SCRAPE_FAILED_DRIVER.reason:
        return False
    match = _NVML_ERROR_CODE_RX.match(failure.gpu_scrape_error or "")
    return match is not None and int(match.group(1)) in HOST_GPU_RUNTIME_DEAD_NVML_CODES


def _host_gpu_fault_reset(ctx: Context, failure: ScrapeFailure, check_id: str) -> dict[str, Any]:
    """The reset a rented node's host-confirmed GPU runtime fault carries, or nothing.

    It clears the verified job as POD_NOT_RUNNING and GPU_MISSING do, so the backend marks the executor inactive
    and billing stops. It is handled like GPU_MISSING: with the matching backend change the backend proposes
    EXECUTOR_INACTIVE_MID_RENTAL for it, and the node is listed again only after a full GPU re-verification.
    A node without a customer pod keeps the plain halt.
    """
    if not settings.RENTED_HOST_GPU_FAULT_RESET_ENABLED:
        return {}
    if not _gpu_runtime_is_dead(failure):
        return {}
    rented_data = ctx.state.rented_data
    rented_executor = rented_data.executors.get(ctx.executor.uuid) if rented_data else None
    if not rented_executor or not rented_executor.pods:
        return {}
    # The executor UUID is the miner's word and the backend resets by UUID alone, so a rental another miner
    # owns must never be cleared on this miner's report.
    if rented_executor.miner_hotkey != ctx.miner_hotkey:
        return {}
    pod_ids = [pod.pod_id for pod in rented_executor.pods]
    evidence: dict[str, Any] = {
        "reason_code": failure.template.reason,
        "check_id": check_id,
        "pod_id": pod_ids[0],
        "rented_pod_ids": pod_ids,
        "scrape_error": failure.scrape_error,
        # DAH-6951: a fault the host confirmed, not a read cut short: the reset is never held for a rollout window
        "host_gpu_fault_reset": True,
    }
    if failure.gpu_scrape_error is not None:
        evidence["gpu_scrape_error"] = failure.gpu_scrape_error
    return {
        "clear_verified_job_info": True,
        "clear_verified_job_evidence": evidence,
    }


async def _report_rented_gpu_loss(
    ctx: Context, specs: dict[str, Any], *, gpu_details: list[dict[str, Any]] | None = None
) -> list[ValidationEvent]:
    # A scrape that lists no GPU (card 0 lost, the only card lost, the driver down) fails here, and
    # this check is fatal, so RentedGpuDropCheck never runs on that cycle: hand it the empty scrape.
    gpu = specs["gpu"]
    count = gpu.get("count")
    state = replace(
        ctx.state,
        specs=specs,
        gpu_count=count if isinstance(count, int) else 0,
        gpu_details=[] if gpu_details is None else gpu_details,
    )
    try:
        lost_ctx = ctx.model_copy(update={"state": state})
        await RentedGpuDropCheck().run(lost_ctx)
        # DAH-4457: the hold starts here too, so the next clean scrape does not list the node again at once.
        # This failed scrape ends the run before GpuLossHoldCheck, so its GPU_LOST entry rides on the scrape's
        # result: without it a node whose driver died stayed listed for as long as the scrape kept failing.
        hold_result = await GpuLossHoldCheck().run(lost_ctx)
        return [hold_result.event] if hold_result.event.is_availability_error else []
    except Exception:
        logger.warning(
            _m("RENTED_GPU_DROP_ON_SCRAPE_FAILURE_ERROR", extra=get_extra_info(ctx.default_extra)),
            exc_info=True,
        )
        return []


def _interconnect_summary(specs: dict[str, Any]) -> dict[str, Any] | None:
    # what the scrape said about GPU-to-GPU wiring, minus the matrix (it is in specs for the backend)
    interconnect = specs.get("interconnect")
    if not isinstance(interconnect, dict):
        return (
            {"scrape_error": specs.get("interconnect_scrape_error")}
            if specs.get("interconnect_scrape_error")
            else None
        )
    summary = {key: value for key, value in interconnect.items() if key != "matrix"}
    if specs.get("interconnect_scrape_error"):
        summary["scrape_error"] = specs["interconnect_scrape_error"]
    return summary


VLOOPBACK_TEXT_FIELDS = ("verdict", "reason_code", "detail", "runtime")
# the host sends these fields; a modified scrape can send any type or length, so the validator keeps
# only strings, cut to the scrape's own detail cap
VLOOPBACK_TEXT_CAP = 300


def _host_text(value: Any) -> str | None:
    return value[:VLOOPBACK_TEXT_CAP] if isinstance(value, str) else None


def _vloopback_fields(vloopback: dict[str, Any]) -> dict[str, Any]:
    return {field: _host_text(vloopback.get(field)) for field in VLOOPBACK_TEXT_FIELDS}


def _storage_limit_summary(specs: dict[str, Any], vloopback: Any) -> dict[str, Any]:
    # the storage-limit verdict and the vloopback mount test's own verdict, in the validator's own log
    supported = bool(specs.get("storage_limit_supported", False))
    summary: dict[str, Any] = {"supported": supported}
    scrape_error = specs.get("storage_limit_scrape_error")
    if not supported and scrape_error:
        summary["detail"] = str(scrape_error)[:VLOOPBACK_TEXT_CAP]
    if isinstance(vloopback, dict):
        summary["vloopback"] = _vloopback_fields(vloopback)
    return summary


def _binary_command(remote_dir: str, script_filename: str) -> str:
    script_path = shlex.quote(f"{remote_dir.rstrip('/')}/{script_filename.lstrip('/')}")
    return f"chmod +x {script_path} && {script_path}"


async def scrape_gpu_details(ctx: Context, timeout: int) -> list[dict[str, Any]]:
    """A fresh scrape's gpu_details, normalised as MachineSpecScrapeCheck stores them; [] when no payload decrypted.

    DAH-6469: GpuThermalThrottleCheck reads the cards under its own load with it. It writes nothing to ctx.state, so
    the checks after it keep the cycle's own scrape."""
    if ctx.config.machine_scrape_source:
        command, stdin_text = (
            f"{shlex.quote(executor_payload.EXECUTOR_PYTHON)} -I -",
            ctx.config.machine_scrape_source,
        )
    elif ctx.state.remote_dir and ctx.config.machine_scrape_filename:
        command, stdin_text = (
            _binary_command(ctx.state.remote_dir, ctx.config.machine_scrape_filename),
            None,
        )
    else:
        return []
    scrape_run = await ctx.runner.run(
        command, timeout=timeout, retryable=False, stdin_text=stdin_text
    )
    if not scrape_run.success:
        return []
    try:
        specs = _deobfuscate(
            json.loads(_decrypt_payload(ctx, scrape_run.stdout)), ctx.config.obfuscation_keys
        )
    except Exception:  # noqa: BLE001 - no token this validator can read: no reading
        return []
    gpu_info = specs.get("gpu") if isinstance(specs, dict) else None
    details = gpu_info.get("details") if isinstance(gpu_info, dict) else None
    if not isinstance(details, list):
        return []
    return list_sxm_on_pcie_adapter_as_pcie(
        specs, _normalize_gpu_details([detail for detail in details if isinstance(detail, dict)])
    )


class MachineSpecScrapeCheck:
    """Run the obfuscated scrape script and unpack the executor's hardware profile.

    This is the backbone for nearly every other check: GPU inventory, UUIDs, process
    lists, and sysbox hints are all extracted here exactly as the legacy flow did.
    Skipping or weakening it would starve later checks of their source data.
    """

    check_id = "gpu.scrape.machine_spec"
    # a replay would advance this cycle's counters a second time
    replays_after_session_drop = False
    fatal = True

    DEFAULT_TIMEOUT = 300

    async def run(self, ctx: Context) -> CheckResult:
        timeout = ctx.config.machine_scrape_timeout or self.DEFAULT_TIMEOUT
        return await self._scrape_with_liumd(ctx, timeout)

    async def _scrape_with_liumd(self, ctx: Context, timeout: int) -> CheckResult:
        """The liumd machine-scrape document; any failure is the check's failure."""
        from services.executor_api_client import LiumdAnswer

        from ..liumd_facts import start_liumd_facts

        task = start_liumd_facts(ctx)
        if task is None:
            return self._fail_liumd(ctx, None, "no early liumd read")
        budget = float(timeout)
        try:
            answer = await asyncio.wait_for(task, timeout=budget)
        except TimeoutError:
            return self._fail_liumd(ctx, None, "liumd read timed out", reason="timeout")
        except Exception as exc:  # an internal read bug must fail the scrape, not escape the check
            return self._fail_liumd(ctx, None, f"{type(exc).__name__}: {exc}"[:300], reason="error")
        if not isinstance(answer, LiumdAnswer):
            return self._fail_liumd(ctx, answer)
        if not answer.specs:
            return self._fail_liumd(ctx, answer, "empty liumd specs")

        specs = _normalize_liumd_document(answer.specs)
        gpu_info = specs.get("gpu")
        raw_gpu_details = gpu_info.get("details", []) if isinstance(gpu_info, dict) else None
        if (
            not isinstance(gpu_info, dict)
            or not isinstance(raw_gpu_details, list)
            or not all(isinstance(detail, dict) for detail in raw_gpu_details)
        ):
            return self._fail_liumd(ctx, answer, "malformed liumd specs")
        if not raw_gpu_details:
            return await self._fail_without_gpus(ctx, answer, specs)
        host_snapshot = await self._collect_host_snapshot(ctx, budget)
        security_snapshot = await self._collect_security_snapshot(ctx, budget)
        rentals_snapshot = await self._collect_rentals_snapshot(ctx, budget)
        docker_snapshot = await self._collect_docker_snapshot(ctx, budget)
        identity = evaluate_gpu_identity(
            specs.get("gpu_identity"),
            len(raw_gpu_details),
            claimed_model=raw_gpu_details[0].get("name"),
        )
        kernel_views = None
        if _KERNEL_VIEW_REASONS & set(identity["reasons"]):
            block = specs.get("gpu_identity")
            kernel_uuids, kernel_views = await _identity_kernel_uuids(ctx, _identity_cards(block))
            if kernel_uuids:
                identity = evaluate_gpu_identity(
                    block,
                    len(raw_gpu_details),
                    claimed_model=raw_gpu_details[0].get("name"),
                    kernel_uuids=kernel_uuids,
                )
        mode = settings.VALIDATOR_LIUMD_EVIDENCE_MODE
        log_gpu_identity(ctx, identity, mode)
        if enforced(mode, identity):
            lost_events: list[ValidationEvent] = []
            if PARTIAL_READ_REASONS & set(identity["reasons"]):
                lost_events = await _report_rented_gpu_loss(
                    ctx, specs, gpu_details=_normalize_gpu_details(raw_gpu_details)
                )
            return self._fail_gpu_identity(ctx, identity, answer, extra_events=lost_events)
        return self._result_from_specs(
            ctx,
            specs,
            kernel_views=kernel_views,
            host_snapshot=host_snapshot,
            security_snapshot=security_snapshot,
            rentals_snapshot=rentals_snapshot,
            docker_snapshot=docker_snapshot,
        )

    @staticmethod
    async def _collect_host_snapshot(ctx: Context, budget: float) -> dict | None:
        from ..liumd_facts import start_liumd_host_snapshot

        task = start_liumd_host_snapshot(ctx)
        if task is None:
            return None
        try:
            return await asyncio.wait_for(task, timeout=min(30.0, budget))
        except Exception:  # noqa: BLE001 — the typed snapshot is optional; the scrape already decided
            task.cancel()
            return None

    @staticmethod
    async def _collect_security_snapshot(ctx: Context, budget: float) -> dict | None:
        from ..liumd_facts import start_liumd_security_snapshot

        task = start_liumd_security_snapshot(ctx)
        if task is None:
            return None
        try:
            return await asyncio.wait_for(task, timeout=min(30.0, budget))
        except Exception:  # noqa: BLE001 — the typed snapshot is optional; the scrape already decided
            task.cancel()
            return None

    @staticmethod
    async def _collect_rentals_snapshot(ctx: Context, budget: float) -> dict | None:
        from ..liumd_facts import start_liumd_rentals_snapshot

        task = start_liumd_rentals_snapshot(ctx)
        if task is None:
            return None
        try:
            return await asyncio.wait_for(task, timeout=min(30.0, budget))
        except Exception:  # noqa: BLE001 — the typed snapshot is optional; the scrape already decided
            task.cancel()
            return None

    @staticmethod
    async def _collect_docker_snapshot(ctx: Context, budget: float) -> dict | None:
        from ..liumd_facts import start_liumd_docker_snapshot

        task = start_liumd_docker_snapshot(ctx)
        if task is None:
            return None
        try:
            return await asyncio.wait_for(task, timeout=min(30.0, budget))
        except Exception:  # noqa: BLE001 — the typed snapshot is optional; the scrape already decided
            task.cancel()
            return None

    async def _fail_without_gpus(
        self, ctx: Context, answer: Any, specs: dict[str, Any]
    ) -> CheckResult:
        failure = _liumd_no_gpu_failure(specs)
        what: dict[str, Any] = {"delivery": "liumd", "round_trip_ms": answer.round_trip_ms}
        # DAH-4658: every card is missing; held only when each one is a GPU the renter resets
        if failure.scrape_error == "no_gpu_details" and await missing_gpus_under_reset(ctx, []):
            event = render_message(
                Msg.SCRAPE_GPU_RESET_IN_PROGRESS,
                ctx=ctx,
                check_id=self.check_id,
                what={
                    **what,
                    "held_reason_code": failure.template.reason,
                    **failure.cause_event_fields(),
                },
            )
            return CheckResult(passed=False, event=event)
        gpu_lost_events = await _report_rented_gpu_loss(ctx, specs)
        reset = _host_gpu_fault_reset(ctx, failure, self.check_id)
        event = render_message(
            failure.template,
            ctx=ctx,
            check_id=self.check_id,
            impact=HOST_GPU_RUNTIME_FAULT_IMPACT if reset else None,
            what={
                **what,
                **failure.cause_event_fields(),
                **({"host_gpu_fault_reset": True} if reset else {}),
            },
        )
        return CheckResult(passed=False, event=event, updates=reset, extra_events=gpu_lost_events)

    def _fail_gpu_identity(
        self,
        ctx: Context,
        judged: dict[str, Any],
        answer: Any,
        *,
        extra_events: list[ValidationEvent] | None = None,
    ) -> CheckResult:
        event = render_message(
            Msg.GPU_IDENTITY_MISMATCH,
            ctx=ctx,
            check_id=self.check_id,
            what={
                "delivery": "liumd",
                "round_trip_ms": answer.round_trip_ms,
                **event_fields(judged),
            },
        )
        return CheckResult(passed=False, event=event, extra_events=extra_events or [])

    def _result_from_specs(
        self,
        ctx: Context,
        specs: dict[str, Any],
        *,
        what: dict[str, Any] | None = None,
        kernel_views: KernelGpuViews | None = None,
        host_snapshot: dict | None = None,
        security_snapshot: dict | None = None,
        rentals_snapshot: dict | None = None,
        docker_snapshot: dict | None = None,
    ) -> CheckResult:
        specs.pop("port_verify_first_miss", None)
        specs.pop("split_disk", None)
        gpu_identity = specs.pop("gpu_identity", None)
        vloopback = specs.pop("vloopback_check", None)
        gpu_info = specs.get("gpu", {}) or {}
        gpu_count = gpu_info.get("count", 0) or 0
        if not isinstance(gpu_count, int) or isinstance(gpu_count, bool):
            gpu_count = 0
        raw_gpu_details = gpu_info.get("details", []) or []
        for detail in raw_gpu_details:
            if isinstance(detail, dict):
                detail.pop("power_host_limit", None)
        gpu_details = list_sxm_on_pcie_adapter_as_pcie(
            specs, _normalize_gpu_details(raw_gpu_details)
        )
        gpu_model = gpu_details[0].get("name") if gpu_count > 0 and gpu_details else None
        gpu_model_count = f"{gpu_model}:{gpu_count}" if gpu_model is not None else None
        gpu_uuids = ",".join(
            detail["uuid"]
            for detail in gpu_details
            if isinstance(detail.get("uuid"), str) and detail["uuid"]
        )
        sysbox_runtime = specs.get("sysbox_runtime", False)
        hardware_supports = specs.get("storage_limit_supported", False)
        gpu_splitting_config = (
            ctx.state.rented_data.gpu_splitting_config if ctx.state.rented_data else {}
        )
        gpu_splitting_min_count = gpu_splitting_config.get(ctx.executor.uuid)
        supports_gpu_splitting = hardware_supports and gpu_splitting_min_count is not None
        extra_info = {
            "sysbox_runtime": sysbox_runtime,
            "supports_gpu_splitting": supports_gpu_splitting,
            "gpu_splitting_min_count": gpu_splitting_min_count,
        }
        event = render_message(
            Msg.SCRAPE_OK,
            ctx=ctx,
            check_id=self.check_id,
            what={
                **(what or {"delivery": "liumd"}),
                "gpu_count": gpu_count,
                "gpu_model": gpu_model,
                "network": specs.get("network"),
                "interconnect": _interconnect_summary(specs),
                "storage_limit": _storage_limit_summary(specs, vloopback),
            },
            extra=extra_info,
        )
        state_updates: dict[str, Any] = dict(
            specs=specs,
            gpu_model=gpu_model,
            gpu_count=gpu_count,
            gpu_details=gpu_details,
            gpu_processes=specs.get("gpu_processes", []) or [],
            sysbox_runtime=sysbox_runtime,
            supports_gpu_splitting=supports_gpu_splitting,
            gpu_splitting_min_count=gpu_splitting_min_count,
            gpu_model_count=gpu_model_count,
            gpu_uuids=gpu_uuids,
            gpu_identity=gpu_identity if isinstance(gpu_identity, dict) else None,
            host_snapshot=host_snapshot,
            security_snapshot=security_snapshot,
            rentals_snapshot=rentals_snapshot,
            docker_snapshot=docker_snapshot,
        )
        if kernel_views is not None:
            # the scrape's own read is the cycle's kernel view; BannedProviderCheck reuses it
            view = kernel_views.view
            state_updates.update(
                kernel_gpu_uuids=view.uuids,
                kernel_gpu_uuids_read_attempted=True,
                kernel_gpu_read_failed=view.read_failed,
                kernel_gpu_foreign_mounts=view.foreign_mounts,
                kernel_gpu_minors=view.minors,
                kernel_gpu_pcis=view.pcis,
                kernel_gpu_view_source=kernel_views.source,
                container_kernel_gpu_uuids=kernel_views.container.uuids,
                container_kernel_gpu_foreign_mounts=kernel_views.container.foreign_mounts,
                host_all_kernel_gpu_uuids=kernel_views.host_all_uuids,
            )
        updated_state = replace(ctx.state, **state_updates)
        return CheckResult(
            passed=True,
            event=event,
            updates={"state": updated_state, "default_extra": {**ctx.default_extra, **extra_info}},
        )

    @staticmethod
    def _fail_liumd(
        ctx: Context,
        answer: Any,
        detail: str | None = None,
        *,
        reason: str | None = None,
    ) -> CheckResult:
        from services.executor_api_client import LiumdUnavailable
        from services.liumd_exec_client import LiumdRefusal

        if reason is None:
            if isinstance(answer, LiumdUnavailable):
                reason = answer.reason or "unavailable"
                detail = detail or answer.detail
            elif isinstance(answer, LiumdRefusal):
                # liumd answered and refused: its own error code and detail say why, not "malformed"
                reason = answer.error or "refused"
                detail = detail or answer.detail or f"liumd exit {answer.exit_status}"
            elif answer is None:
                reason = "no_early_read"
            else:
                reason = "malformed"
        detail = (detail or reason)[:300]
        template = Msg.SCRAPE_TIMEOUT if reason == "timeout" else Msg.SCRAPE_FAILED_ON_HOST
        event = render_message(
            template,
            ctx=ctx,
            check_id=MachineSpecScrapeCheck.check_id,
            what={
                "delivery": "liumd",
                "liumd_reason": reason,
                "scrape_error": reason,
                "detail": detail,
            },
        )
        return CheckResult(passed=False, event=event)
