"""Standalone, single-worker receiver for signed observations."""

import asyncio
import base64
import json
import logging
import os
import re
import time
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from typing import NamedTuple
from uuid import UUID

from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import load_ssh_public_key
from datura.telemetry import MAX_BYTES, REPORT_PATH, Report, key_id, signing_bytes, validate_origin
from fastapi import FastAPI, Request, Response
from pydantic import ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError
from starlette.requests import ClientDisconnect

from services.telemetry_registry import READER, TelemetryRegistry, VerifiedHost

LOGGER = "telemetry_receiver"
# writes its message as the whole line: the shared JSON formatter imports the validator settings
logger = logging.getLogger(LOGGER)
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(handler)

LOGGED_READINGS = {
    "cpu_busy_pct": True,
    "ram_available_bytes": True,
    "disk_io": {"read_bytes_s", "write_bytes_s", "write_await_ms"},
    "docker_disk": {"free_bytes"},
    "network": {"rx_bytes_s", "tx_bytes_s"},
    "gpu": {
        "count": True,
        "devices": {"__all__": {"uuid", "utilization_pct", "temperature_c", "vram_used_mib"}},
    },
    "docker_info_ok": True,
    "containers": True,
}

# some hosts cannot reach a time server and drift for months
MAX_CLOCK_OFFSET_SECONDS = 600
# must outlast the measurement time window, or a repeated report would pass again
REPLAY_RETENTION_SECONDS = 2 * MAX_CLOCK_OFFSET_SECONDS + 10
# liumd retries a report for up to 25 s and the next one leaves 30 s after the first try
MIN_REPORT_INTERVAL_SECONDS = 5


class AcceptedReport(NamedTuple):
    measured_ms: int
    received: float


def create_app() -> FastAPI:
    # A pinned key is used only by the isolated GPU copy.
    executor = UUID(os.environ["LIUMD_EXECUTOR_UUID"])
    public_key = load_ssh_public_key(os.environ["LIUMD_PUBLIC_KEY"].encode())
    if not isinstance(public_key, Ed25519PublicKey):
        raise ValueError("expected Ed25519")
    fingerprint = key_id(public_key)

    async def lookup(candidate: str) -> VerifiedHost | None:
        return VerifiedHost(executor, public_key) if candidate == fingerprint else None

    return receiver(lookup, min_interval=0)


def create_registered_app() -> FastAPI:
    # The public service has no validator wallet or general-purpose Redis account.
    redis = Redis(
        host=os.environ["REDIS_HOST"],
        port=int(os.environ["REDIS_PORT"]),
        username=READER,
        password=os.environ["TELEMETRY_READER_PASSWORD"],
        socket_connect_timeout=1,
        socket_timeout=1,
        max_connections=32,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            await redis.aclose()

    registry = TelemetryRegistry(redis)
    return receiver(
        registry.lookup,
        min_interval=MIN_REPORT_INTERVAL_SECONDS,
        save=registry.save_latest_report,
        lifespan=lifespan,
    )


def receiver(
    lookup: Callable[[str], Awaitable[VerifiedHost | None]],
    min_interval: float,
    save: Callable[[UUID, bytes], Awaitable[None]] | None = None,
    lifespan=None,
) -> FastAPI:
    # One worker owns admission state. Only LOGGED_READINGS of an accepted report are kept, in the log.
    origin = os.environ["LIUMD_REPORT_ORIGIN"]
    validate_origin(origin)
    app = FastAPI(openapi_url=None, redirect_slashes=False, lifespan=lifespan)
    last_reports: dict[UUID | str, AcceptedReport] = {}
    next_cleanup = time.monotonic() + REPLAY_RETENTION_SECONDS

    def record_report(executor: UUID, fingerprint: str, measured: int) -> int:
        # A key can move to a new registration and a registration can rotate keys.
        nonlocal next_cleanup, last_reports
        received = time.monotonic()
        if received >= next_cleanup:
            last_reports = {
                identity: entry
                for identity, entry in last_reports.items()
                if received - entry.received < REPLAY_RETENTION_SECONDS
            }
            next_cleanup = received + REPLAY_RETENTION_SECONDS
        for identity in (executor, fingerprint):
            previous = last_reports.get(identity)
            if previous and measured <= previous.measured_ms:
                return 409
        previous = last_reports.get(executor)
        if previous and received - previous.received < min_interval:
            return 429
        last_reports[executor] = last_reports[fingerprint] = AcceptedReport(measured, received)
        return 204

    @app.post(REPORT_PATH)
    async def receive(request: Request) -> Response:
        # Resolve identity before reading a potentially large request.
        executor = None
        start = time.monotonic()
        raw = bytearray()
        verified = False
        measured = None
        report = None
        saved = False

        def finish(status: int) -> Response:
            accepted = status == 204
            line = {
                "level": "INFO",
                "logger": LOGGER,
                "message": "Telemetry report accepted" if accepted else "Telemetry report rejected",
                "extra": {
                    "executor_uuid": str(executor) if verified else None,
                    "status": status,
                    "received_ms": time.time_ns() // 1_000_000,
                    "measured_ms": measured,
                    "bytes": len(raw),
                    "saved": saved,
                    "processing_ms": round((time.monotonic() - start) * 1000, 2),
                    "readings": report.observation.model_dump(mode="json", include=LOGGED_READINGS)
                    if accepted
                    else None,
                },
            }
            logger.info(json.dumps(line, separators=(",", ":")))
            return Response(status_code=status)

        if (
            request.headers.get("content-type") != "application/json"
            or "content-encoding" in request.headers
        ):
            return finish(415)
        signature = request.headers.get("x-lium-signature", "")
        fingerprint = request.headers.get("x-lium-key", "")
        if not re.fullmatch(r"[0-9a-f]{64}", fingerprint) or len(signature) != 88:
            return finish(401)
        try:
            signature_bytes = base64.b64decode(signature, validate=True)
        except ValueError:
            return finish(401)
        if len(signature_bytes) != 64:
            return finish(401)
        try:
            async with asyncio.timeout(1):
                verified_host = await lookup(fingerprint)
        except (RedisError, TimeoutError, ValueError, UnsupportedAlgorithm):
            return finish(503)
        if verified_host is None:
            return finish(401)
        executor = verified_host.executor
        try:
            async with asyncio.timeout(5):
                async for chunk in request.stream():
                    if len(raw) + len(chunk) > MAX_BYTES:
                        return finish(413)
                    raw.extend(chunk)
            verified_host.public_key.verify(signature_bytes, signing_bytes(origin, bytes(raw)))
            verified = True
            report = Report.model_validate_json(raw)
        except ValidationError:
            return finish(422)
        except (InvalidSignature, ValueError):
            return finish(401)
        except (TimeoutError, ClientDisconnect):
            return finish(408)
        measured = report.measured_at_ms
        now = time.time_ns() // 1_000_000
        if abs(now - measured) > MAX_CLOCK_OFFSET_SECONDS * 1000:
            return finish(422)
        status = record_report(executor, fingerprint, measured)
        if status == 204 and save:
            # the report is accepted and logged even when Redis cannot keep it: the next one is 30 s away
            try:
                async with asyncio.timeout(1):
                    await save(executor, bytes(raw))
                saved = True
            except (RedisError, TimeoutError):
                pass
        return finish(status)

    return app
