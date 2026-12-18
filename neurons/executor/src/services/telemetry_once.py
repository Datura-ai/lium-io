"""Explicit local command. No scheduler or executor startup hook."""

import asyncio
import base64
import json
import os
import time
from contextlib import suppress

import aiohttp
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from datura.telemetry import (
    MAX_BYTES,
    REPORT_PATH,
    Observation,
    Report,
    key_id,
    signing_bytes,
    validate_origin,
)
from services.dial import trusted_session
from services.heartbeat_service import host_private_key_path, load_host_key


async def collect() -> Report:
    # A hung kernel call can keep a killed child alive. Bound the final wait too.
    measured_at_ms = time.time_ns() // 1_000_000
    start = time.monotonic()
    process = await asyncio.create_subprocess_exec(
        "/usr/local/bin/liumd",
        "telemetry",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        async with asyncio.timeout(5):
            stdout, _ = await process.communicate()
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
            with suppress(TimeoutError):
                await asyncio.wait_for(process.wait(), timeout=1)
    if process.returncode or len(stdout) > MAX_BYTES:
        raise ValueError("invalid collector output")
    return Report(
        version=1,
        measured_at_ms=measured_at_ms,
        collection_ms=round((time.monotonic() - start) * 1000),
        observation=Observation.model_validate_json(stdout),
    )


async def send_once(origin: str, key: Ed25519PrivateKey) -> int:
    validate_origin(origin)
    report = await collect()
    body = report.model_dump_json().encode()
    if len(body) > MAX_BYTES:
        raise ValueError("report too large")
    headers = {
        "Content-Type": "application/json",
        "X-Lium-Key": key_id(key.public_key()),
        "X-Lium-Signature": base64.b64encode(key.sign(signing_bytes(origin, body))).decode(),
    }
    async with trusted_session() as session:
        async with session.post(
            origin + REPORT_PATH,
            headers=headers,
            data=body,
            allow_redirects=False,
            timeout=aiohttp.ClientTimeout(total=5),
        ) as response:
            print(
                json.dumps(
                    {
                        "measured_at_ms": report.measured_at_ms,
                        "collection_ms": report.collection_ms,
                        "bytes": len(body),
                        "status": response.status,
                    }
                )
            )
            return response.status


if __name__ == "__main__":
    try:
        status = asyncio.run(
            send_once(os.environ["LIUMD_REPORT_ORIGIN"], load_host_key(host_private_key_path()))
        )
    except (KeyError, OSError, ValueError, aiohttp.ClientError) as error:
        raise SystemExit(f"report failed ({type(error).__name__})") from None
    raise SystemExit(0 if status == 204 else 1)
