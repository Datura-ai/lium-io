"""Send a fresh, signed observation on each tick. No remote command input."""

import asyncio
import base64
import logging
import random
import time
from collections.abc import Callable
from urllib.parse import urlsplit

import aiohttp
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from datura.telemetry import (
    INTERVAL,
    MAX_BYTES,
    REPORT_PATH,
    Observation,
    Report,
    key_id,
    signing_bytes,
)

from services.dial import trusted_session

logger = logging.getLogger(__name__)


async def collect(binary: str = "/usr/local/bin/liumd") -> Report:
    started = time.monotonic()
    measured_at_ms = time.time_ns() // 1_000_000
    process = await asyncio.create_subprocess_exec(
        binary, "telemetry", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
    )
    try:
        async with asyncio.timeout(5):
            stdout, _ = await process.communicate()
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    if process.returncode or len(stdout) > MAX_BYTES:
        raise ValueError("invalid collector output")
    return Report(
        version=1, measured_at_ms=measured_at_ms, collection_ms=round((time.monotonic() - started) * 1000),
        observation=Observation.model_validate_json(stdout),
    )


async def send_report(session: aiohttp.ClientSession, origin: str, key: Ed25519PrivateKey, report: Report) -> int:  # noqa: TID251
    address = urlsplit(origin)
    if address.scheme != "https" or not address.hostname or address.username is not None or origin != f"https://{address.netloc}":
        raise ValueError("expected an HTTPS origin")
    body = report.model_dump_json().encode()
    if len(body) > MAX_BYTES:
        raise ValueError("report too large")
    headers = {
        "Content-Type": "application/json",
        "X-Lium-Key": key_id(key.public_key()),
        "X-Lium-Signature": base64.b64encode(key.sign(signing_bytes(origin, body))).decode(),
    }
    async with session.post(origin + REPORT_PATH, headers=headers, data=body, allow_redirects=False,
                            timeout=aiohttp.ClientTimeout(total=5)) as response:
        return response.status


async def run_reports(origin: str, get_key: Callable[[], Ed25519PrivateKey]) -> None:
    if not origin:
        return
    await asyncio.sleep(random.uniform(0, INTERVAL))
    async with trusted_session() as session:
        while True:
            started = time.monotonic()
            try:
                key = get_key()
                report = await collect()
                status = await send_report(session, origin, key, report)
                if status != 204:
                    logger.warning("Telemetry receiver returned %d", status)
            except Exception as error:
                logger.warning("Telemetry interval missed (%s)", type(error).__name__)
            await asyncio.sleep(max(0, INTERVAL - (time.monotonic() - started)))
