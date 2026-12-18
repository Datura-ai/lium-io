"""Standalone, single-worker receiver for a manually pinned test executor."""

import asyncio
import base64
import logging
import os
import time
from uuid import UUID

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import load_ssh_public_key
from datura.telemetry import MAX_BYTES, REPORT_PATH, Report, key_id, signing_bytes, validate_origin
from fastapi import FastAPI, Request, Response
from pydantic import ValidationError
from starlette.requests import ClientDisconnect

logger = logging.getLogger("uvicorn.error")


def create_app() -> FastAPI:
    origin = os.environ["LIUMD_REPORT_ORIGIN"]
    validate_origin(origin)
    executor = UUID(os.environ["LIUMD_EXECUTOR_UUID"])
    public_key = load_ssh_public_key(os.environ["LIUMD_PUBLIC_KEY"].encode())
    if not isinstance(public_key, Ed25519PublicKey):
        raise ValueError("expected Ed25519")
    fingerprint = key_id(public_key)
    app = FastAPI(openapi_url=None, redirect_slashes=False)
    last_sample = 0

    @app.post(REPORT_PATH)
    async def receive(request: Request) -> Response:
        # A configured public key binds the sender to the operator-selected executor.
        nonlocal last_sample
        start = time.monotonic()
        raw = bytearray()
        verified = False
        measured = None

        def finish(status: int) -> Response:
            logger.info(
                "telemetry received_ms=%d executor=%s measured_ms=%s status=%d bytes=%d processing_ms=%.2f",
                time.time_ns() // 1_000_000,
                executor if verified else "-",
                measured,
                status,
                len(raw),
                (time.monotonic() - start) * 1000,
            )
            return Response(status_code=status)

        if (
            request.headers.get("content-type") != "application/json"
            or "content-encoding" in request.headers
        ):
            return finish(415)
        signature = request.headers.get("x-lium-signature", "")
        if request.headers.get("x-lium-key") != fingerprint or len(signature) != 88:
            return finish(401)
        try:
            async with asyncio.timeout(5):
                async for chunk in request.stream():
                    if len(raw) + len(chunk) > MAX_BYTES:
                        return finish(413)
                    raw.extend(chunk)
            public_key.verify(
                base64.b64decode(signature, validate=True), signing_bytes(origin, bytes(raw))
            )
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
        if not now - 90_000 < measured <= now + 5000:
            return finish(422)
        if measured <= last_sample:
            return finish(409)
        last_sample = measured
        return finish(204)

    return app
