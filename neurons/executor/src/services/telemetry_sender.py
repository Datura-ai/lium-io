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
    Count,
    Observation,
    Report,
    key_id,
    signing_bytes,
)
from pydantic import Field
from services.dial import trusted_session

logger = logging.getLogger(__name__)


class LocalObservation(Observation):
    # Completed reads and writes, read and write milliseconds, weighted I/O milliseconds.
    disk_counters: dict[str, tuple[Count, Count, Count, Count, Count]] | None = Field(exclude=True)

    def add_disk_latency(self, previous: "LocalObservation | None") -> None:
        # Each window must cover the same devices on a single boot.
        disk = self.disk_io
        if not disk or not previous or previous.boot_id != self.boot_id:
            return
        before, after = previous.disk_counters, self.disk_counters
        interval_ms = round((self.uptime_s - previous.uptime_s) * 1000)
        if not before or not after or before.keys() != after.keys() or interval_ms <= 0:
            return

        totals = [0] * 5
        for device, counters in after.items():
            for index, value in enumerate(counters):
                delta = value - before[device][index]
                if delta < 0:
                    return
                totals[index] += delta

        reads, writes, read_ms, write_ms, weighted_ms = totals
        disk.read_await_ms = read_ms / reads if reads else None
        disk.write_await_ms = write_ms / writes if writes else None
        disk.avg_queue_depth = weighted_ms / interval_ms
        disk.disk_latency_interval_ms = interval_ms


class LocalReport(Report):
    observation: LocalObservation


async def collect(binary: str = "/usr/local/bin/liumd") -> LocalReport:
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
    return LocalReport(
        version=1, measured_at_ms=measured_at_ms, collection_ms=round((time.monotonic() - started) * 1000),
        observation=LocalObservation.model_validate_json(stdout),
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
    previous = None
    async with trusted_session() as session:
        while True:
            started = time.monotonic()
            try:
                key = get_key()
                report = await collect()
                report.observation.add_disk_latency(previous)
                previous = report.observation
                status = await send_report(session, origin, key, report)
                if status != 204:
                    logger.warning("Telemetry receiver returned %d", status)
            except Exception as error:
                logger.warning("Telemetry interval missed (%s)", type(error).__name__)
            await asyncio.sleep(max(0, INTERVAL - (time.monotonic() - started)))
