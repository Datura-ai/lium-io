"""Send one signed liumd observation of this host every REPORT_INTERVAL_SECONDS.

liumd collects, signs with the SSH host key and posts; this loop only decides when. The receiver steers the fleet
with its answer: while it refuses (401 for an unknown host, 404 when the route is off) a host backs off.
"""

import asyncio
import json
import os
import time
from pathlib import Path
from urllib.parse import urlsplit

from core.logger import get_logger
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives.serialization import load_ssh_public_key
from datura.telemetry import key_id

from core.config import settings

logger = get_logger(__name__)

LIUMD = "/usr/local/bin/liumd"
# first rollout step; the validator knows the same key, so it can tell which hosts should report
REPORTING_HOSTS_PERCENT = 10
REPORT_INTERVAL_SECONDS = 30
MAX_BACKOFF_SECONDS = 600
REFUSED_STATUSES = (401, 404)
# liumd bounds collection and the request at 5 s each
SEND_TIMEOUT_SECONDS = 15


def report_origin(api_url: str) -> str:
    address = urlsplit(api_url)
    return f"{address.scheme}://{address.netloc}"


def read_host_number() -> int:
    host_key = load_ssh_public_key(Path(settings.SSH_HOST_KEY_PATH).read_bytes())
    return int(key_id(host_key), 16)


def is_reporting_host(host_number: int) -> bool:
    return host_number % 100 < REPORTING_HOSTS_PERCENT


def seconds_until_host_send_time(host_number: int, now: float) -> float:
    # each host has its own millisecond of the interval, so hosts spread out and a restart keeps the send time
    send_time = host_number // 100 % (REPORT_INTERVAL_SECONDS * 1000) / 1000
    return (send_time - now) % REPORT_INTERVAL_SECONDS


async def send_report(origin: str) -> int:
    # one liumd process per report; a refused report exits 1 but still prints its receipt
    process = await asyncio.create_subprocess_exec(
        LIUMD,
        "telemetry",
        "send",
        env=os.environ | {"LIUMD_REPORT_ORIGIN": origin, "SSH_HOST_KEY_PATH": settings.SSH_HOST_KEY_PATH},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(SEND_TIMEOUT_SECONDS):
            receipt, errors = await process.communicate()
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    if not receipt:
        raise RuntimeError(errors.decode(errors="replace").strip().rpartition("\n")[2])
    return json.loads(receipt)["status"]


def report_interval(refused_in_a_row: int) -> int:
    return min(REPORT_INTERVAL_SECONDS * 2**refused_in_a_row, MAX_BACKOFF_SECONDS)


async def run_telemetry_reports() -> None:
    if not settings.TELEMETRY_REPORTS_ENABLED or not settings.COMPUTE_REST_API_URL:
        return
    try:
        host_number = read_host_number()
    except (OSError, ValueError, UnsupportedAlgorithm) as error:
        logger.error(f"Telemetry reports are off: the host key is unreadable ({error})")
        return
    if not is_reporting_host(host_number):
        return
    origin = report_origin(settings.COMPUTE_REST_API_URL)
    refused_in_a_row = 0
    last_outcome = None
    await asyncio.sleep(seconds_until_host_send_time(host_number, time.time()))
    while True:
        try:
            status = await send_report(origin)
            refused_in_a_row = refused_in_a_row + 1 if status in REFUSED_STATUSES else 0
            outcome = f"answered {status}"
        except Exception as error:
            outcome = f"not sent ({type(error).__name__}: {error})"
        if outcome != last_outcome:
            logger.info(f"Telemetry report {outcome}")
            last_outcome = outcome
        # counted from the host's send time, not from this report, or every pass adds its own delay
        back_off = report_interval(refused_in_a_row) - REPORT_INTERVAL_SECONDS
        await asyncio.sleep(back_off + seconds_until_host_send_time(host_number, time.time()))
