from __future__ import annotations

import logging
import shlex
import time
from dataclasses import dataclass
from typing import Any

from core.config import settings
from core.utils import _m, get_extra_info
from services.rental_docker_sdk import RENTAL_NETWORK_NAME
from services.verifyx_validation_service import SSHCapture

from ..messages import PodNetworkProbeMessages as Msg, render_message
from ..pipeline import CheckResult, Context
from .rental_owner import rental_of_this_node

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NetworkReading:
    """One network leg of the probe, as the executor measured it inside the container."""

    capacity_mbps: float | None = None
    upload_mbps: float | None = None
    package_mbps: float | None = None
    package: str | None = None
    elapsed_ms: int | None = None


def read_network(data: dict[str, Any] | None) -> NetworkReading:
    """The network block of a verified probe response; every field optional so a partial answer still reports."""
    network = (data or {}).get("network") or {}
    speedtest = network.get("speedtest") or {}
    download = network.get("download") or {}

    def num(value: Any) -> float | None:
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    return NetworkReading(
        capacity_mbps=num(speedtest.get("download_mbps")),
        upload_mbps=num(speedtest.get("upload_mbps")),
        package_mbps=num(download.get("speed_mbps")),
        package=download.get("pkg") if isinstance(download.get("pkg"), str) else None,
        elapsed_ms=network.get("execution_time_ms") if isinstance(network.get("execution_time_ms"), int) else None,
    )


def pod_command(remote_dir: str, seed: int, cipher_text: str, *, image: str, sysbox: bool) -> str:
    """The probe executor inside a throwaway container on the rentals bridge, with the node's GPU.

    The executor defaults its library to /usr/lib/libverifyx.so; the node's own copy is mounted, and the uploaded
    run directory is searched for both files so the same command works whatever layout the upload produced.
    """
    runtime = "--runtime=sysbox-runc " if sysbox else ""
    inner = (
        "set -e; e=$(find /v -name verifyx_executor.py -print -quit); "
        'l=/usr/lib/libverifyx.so; [ -f "$l" ] || l=$(find /v -name libverifyx.so -print -quit); '
        '[ -n "$e" ] && [ -n "$l" ]; '
        f'python3 "$e" --lib "$l" --seed {seed} --cipher_text {cipher_text}'
    )
    return (
        f"/usr/bin/docker run --rm --network {RENTAL_NETWORK_NAME} {runtime}--gpus all "
        f"-v /usr/lib/libverifyx.so:/usr/lib/libverifyx.so:ro "
        f"-v {shlex.quote(remote_dir)}:/v:ro --entrypoint /bin/sh {shlex.quote(image)} "
        f"-c {shlex.quote(inner)}"
    )


class PodNetworkProbeCheck:
    """Run the provider hardware probe's network leg from a container on the rentals bridge.

    The probe is built validator-side with its memory and disk legs at the smallest size they accept. The executor
    runs with the node's GPU in a throwaway container on the same bridge a renter's pod uses, while the node is
    unrented and no filler shares the link, and its answer is
    judged by the same service the host path uses, in this process. Report only: no score depends on it.
    """

    check_id = "executor.validate.pod_network"
    fatal = False

    async def run(self, ctx: Context) -> CheckResult:
        if not settings.POD_NETWORK_PROBE_ENABLED:
            return self._skipped(ctx, "the probe is off")
        rented_executor = rental_of_this_node(ctx)
        if rented_executor is not None and rented_executor.pods:
            return self._skipped(ctx, "rented")
        rented_data = ctx.state.rented_data
        if rented_data is not None and rented_data.get_filler_containers(ctx.executor.uuid):
            return self._skipped(ctx, "filler running")
        if not await self._due(ctx):
            return self._skipped(ctx, "not due")
        remote_dir = ctx.state.remote_dir
        if not remote_dir:
            return self._skipped(ctx, "no uploaded run directory")

        overrides = {
            "memory_allocation_percentage": settings.POD_NETWORK_PROBE_MEMORY_PERCENT,
            "memory_min_test_gb": settings.POD_NETWORK_PROBE_MEMORY_GB,
            "memory_max_test_gb": settings.POD_NETWORK_PROBE_MEMORY_GB,
            "storage_min_available_gb": settings.POD_NETWORK_PROBE_STORAGE_GB,
            "storage_throughput_test_gb": settings.POD_NETWORK_PROBE_STORAGE_GB,
        }
        specs = ctx.state.specs or {}
        try:
            challenge = ctx.services.verifyx.prepare_verifyx_challenge(specs, ctx.default_extra, overrides)
        except Exception as exc:  # noqa: BLE001 — a challenge that cannot be built is no verdict, never a fault
            return self._unmeasured(ctx, "probe build failed"[:200])

        command = pod_command(
            remote_dir,
            challenge.seed,
            challenge.cipher_text,
            image=settings.POD_NETWORK_PROBE_IMAGE,
            sysbox=bool(ctx.state.sysbox_runtime),
        )
        started = time.time()
        await self._mark(ctx)
        result = await ctx.runner.run(
            command, timeout=settings.POD_NETWORK_PROBE_TIMEOUT_SECONDS, retryable=False
        )
        capture = SSHCapture(
            stdout=result.stdout,
            stderr=result.stderr,
            exit_status=result.exit_code,
            transport_error=result.error_type,
        )
        try:
            response = ctx.services.verifyx.evaluate_verifyx_capture(challenge, capture, ctx.default_extra)
        except Exception as exc:  # noqa: BLE001
            return self._unmeasured(ctx, f"evaluate: {exc}"[:200], seconds=time.time() - started)
        if not response.data:
            return self._unmeasured(ctx, response.error or "no answer", seconds=time.time() - started)

        reading = read_network(response.data)
        return self._verdict(ctx, reading, seconds=time.time() - started)

    async def _due(self, ctx: Context) -> bool:
        """Once per interval per node: the probe moves a few hundred MB, far too much for every cycle."""
        key = f"pod_network_probe:{ctx.executor.uuid}"
        try:
            raw = await ctx.services.redis.get(key)
        except Exception:  # noqa: BLE001 — without the record, measuring is the cheaper mistake
            return True
        if raw is None:
            return True
        try:
            at = float(raw)
        except (TypeError, ValueError):
            return True
        return time.time() - at >= settings.POD_NETWORK_PROBE_INTERVAL_HOURS * 3600

    async def _mark(self, ctx: Context) -> None:
        key = f"pod_network_probe:{ctx.executor.uuid}"
        try:
            await ctx.services.redis.set(key, str(time.time()), ex=7 * 86400)
        except Exception:  # noqa: BLE001 — a lost mark costs one extra run, never a verdict
            pass

    def _verdict(self, ctx: Context, reading: NetworkReading, *, seconds: float) -> CheckResult:
        what = {
            "capacity_mbps": reading.capacity_mbps,
            "upload_mbps": reading.upload_mbps,
            "package_mbps": reading.package_mbps,
            "package": reading.package,
            "execution_ms": reading.elapsed_ms,
            "seconds": round(seconds, 1),
        }
        logger.info(_m("POD_VERIFYX_NETWORK", extra=get_extra_info({**ctx.default_extra, **what})))
        return CheckResult(
            passed=True,
            event=render_message(Msg.OK, ctx=ctx, check_id=self.check_id, what=what),
        )

    def _unmeasured(self, ctx: Context, reason: str, *, seconds: float | None = None) -> CheckResult:
        what: dict[str, Any] = {"reason": reason}
        if seconds is not None:
            what["seconds"] = round(seconds, 1)
        return CheckResult(
            passed=True,
            event=render_message(Msg.UNMEASURED, ctx=ctx, check_id=self.check_id, what=what),
        )

    def _skipped(self, ctx: Context, reason: str) -> CheckResult:
        return CheckResult(
            passed=True,
            event=render_message(Msg.SKIPPED, ctx=ctx, check_id=self.check_id, what={"reason": reason}),
        )

