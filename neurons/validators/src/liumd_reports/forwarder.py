"""Low-priority, one-way telemetry on an authenticated connector socket."""

import asyncio
import json
import logging
import random
import time
from collections.abc import Callable

from redis.asyncio import Redis
from websockets.asyncio.client import ClientConnection

from liumd_reports.projection import COUNTERS, MAX_AGE_MS, MAX_BATCH_BYTES, MAX_EVENT_BYTES, MAX_SAMPLES, STREAM
from liumd_reports.telemetry import TelemetrySample
from protocol.vc_protocol.validator_requests import TelemetryBatch

logger = logging.getLogger(__name__)

READ_OLDEST = """
local now = redis.call('TIME')
local cutoff = now[1]*1000 + math.floor(now[2]/1000) - tonumber(ARGV[1])
local expired = redis.call('XTRIM', KEYS[1], 'MINID', cutoff)
if expired > 0 then redis.call('HINCRBY', KEYS[2], 'expired', expired) end
return redis.call('XRANGE', KEYS[1], '-', '+', 'COUNT', ARGV[2])
"""

REJECT = """
redis.call('HSET', KEYS[2], 'last_invalid', ARGV[1], 'reason', ARGV[2])
redis.call('HINCRBY', KEYS[2], 'invalid', 1)
return redis.call('XDEL', KEYS[1], ARGV[1])
"""


class TelemetryForwarder:
    def __init__(self, redis: Redis, socket: ClientConnection, ready: Callable[[], bool], active: Callable[[], bool] | None = None):
        self.redis = redis
        self.socket = socket
        self.ready = ready
        self.active = active or ready
        self.last_warning = 0.0

    async def send_oldest(self) -> int:
        # The lead keeps one batch outside the command queue and checks for pending replies before send.
        if not self.ready():
            return 0
        rows = await self.redis.eval(READ_OLDEST, 2, STREAM, COUNTERS, MAX_AGE_MS, MAX_SAMPLES)
        if rows:
            oldest_ms = int(rows[0][0].split(b"-")[0])
            age = time.time() - oldest_ms / 1000
            if age >= 30 and time.monotonic() - self.last_warning >= 30:
                logger.warning("Oldest pending telemetry is %.1f seconds old", age)
                self.last_warning = time.monotonic()
        ids = []
        samples = []
        keys = set()
        size = 256
        for stream_id, fields in rows:
            try:
                event = dict(zip(fields[::2], fields[1::2], strict=True))
                if len(event[b"sample"]) > MAX_EVENT_BYTES:
                    raise ValueError("oversize event")
                sample = TelemetrySample.model_validate({
                    **json.loads(event[b"sample"]), "received_at_ms": int(event[b"received"])
                })
            except (ValueError, KeyError, TypeError, RecursionError) as exc:
                await self.redis.eval(REJECT, 2, STREAM, COUNTERS, stream_id, type(exc).__name__)
                continue
            identity = (sample.miner_hotkey, sample.executor_uuid, sample.measured_at_ms)
            size += len(sample.model_dump_json(exclude_none=False).encode()) + 1
            if identity in keys or size > MAX_BATCH_BYTES:
                break
            keys.add(identity)
            ids.append(stream_id)
            samples.append(sample)
        if not samples:
            return 0
        frame = TelemetryBatch(samples=samples, version=1, forwarded_at=time.time()).model_dump_json()
        if not self.ready():
            return 0
        async with asyncio.timeout(5):
            await self.socket.send(frame)
        # Send completion is local. The backend never sends a receipt for telemetry.
        if self.active():
            await self.redis.xdel(STREAM, *ids)
        return len(ids)

    async def run(self) -> None:
        delay = 1
        while self.active():
            try:
                sent = await self.send_oldest()
                delay = 1
                await asyncio.sleep(0.01 if sent else 0.5)
            except Exception as exc:
                logger.warning("Telemetry send failed (%s)", type(exc).__name__)
                await asyncio.sleep(random.uniform(delay / 2, delay))
                delay = min(delay * 2, 30)
