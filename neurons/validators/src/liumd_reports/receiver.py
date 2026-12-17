"""Independent ASGI entry point. No wallet, rental client or validator startup."""

import asyncio
import base64
import os
import re
from contextlib import asynccontextmanager

from cryptography.exceptions import InvalidSignature
from datura.telemetry import MAX_BYTES, REPORT_PATH
from fastapi import FastAPI, Request, Response
from pydantic import ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError
from starlette.requests import ClientDisconnect

from .store import ObservationStore


def create_app() -> FastAPI:
    origin = os.environ["LIUMD_REPORT_ORIGIN"]
    redis = Redis.from_url(os.environ["LIUMD_REPORT_REDIS"], socket_timeout=1, socket_connect_timeout=1)
    store = ObservationStore(redis, history_limit=int(os.environ.get("LIUMD_HISTORY_LIMIT", "0")))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            await redis.aclose()

    app = FastAPI(lifespan=lifespan, openapi_url=None, redirect_slashes=False)

    @app.post(REPORT_PATH)
    async def receive(request: Request) -> Response:
        if request.headers.get("content-type") != "application/json" or "content-encoding" in request.headers:
            return Response(status_code=415)
        fingerprint = request.headers.get("x-lium-key", "")
        signature = request.headers.get("x-lium-signature", "")
        if not re.fullmatch("[0-9a-f]{64}", fingerprint) or len(signature) != 88:
            return Response(status_code=401)
        try:
            async with asyncio.timeout(5):
                raw = bytearray()
                async for chunk in request.stream():
                    if len(raw) + len(chunk) > MAX_BYTES:
                        return Response(status_code=413)
                    raw.extend(chunk)
                body = bytes(raw)
                status = await store.accept(
                    fingerprint, base64.b64decode(signature, validate=True), origin, body
                )
        except ValidationError:
            status = 422
        except (InvalidSignature, ValueError):
            status = 401
        except (TimeoutError, ClientDisconnect, RedisError):
            status = 503
        return Response(status_code=status)

    return app
