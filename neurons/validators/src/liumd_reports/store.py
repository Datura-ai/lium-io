"""Latest observations and bounded history in an isolated, non-persistent Redis instance."""

import time
from dataclasses import dataclass
from uuid import UUID

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from datura.telemetry import Report, key_id, signing_bytes
from redis.asyncio import Redis

from .projection import COUNTERS, MAX_AGE_MS, MAX_EVENT_BYTES, STREAM, project

# The private binding owner is the only writer of the first two keys.
PIN = """
local existing = redis.call('GET', KEYS[1])
local reverse = redis.call('GET', KEYS[2])
if existing or reverse then return 0 end
local now = redis.call('TIME')
local start = now[1]*1000 + math.floor(now[2]/1000)
redis.call('SET', KEYS[1], ARGV[1]..':'..start, 'EX', 86400)
redis.call('SET', KEYS[2], ARGV[2], 'EX', 86400)
redis.call('DEL', KEYS[3])
return 1
"""

REVOKE = """
if redis.call('GET', KEYS[2]) ~= ARGV[1] then return 0 end
redis.call('DEL', KEYS[1], KEYS[2], KEYS[3])
return 1
"""

ACCEPT = """
if redis.call('GET', KEYS[1]) ~= ARGV[1] or redis.call('GET', KEYS[2]) ~= ARGV[2] then return 403 end
local now = redis.call('TIME')
local received = now[1]*1000 + math.floor(now[2]/1000)
local sample = tonumber(ARGV[3])
if sample < tonumber(ARGV[4]) or sample <= received-90000 or sample > received+5000 then return 422 end
if redis.call('TYPE', KEYS[3]).ok ~= 'none' and redis.call('TYPE', KEYS[3]).ok ~= 'hash' then return 503 end
local previous = tonumber(redis.call('GET', KEYS[4]) or '0')
if sample <= previous then return 409 end
if sample - previous < 25000 then return 429 end
if #KEYS == 6 then
    local stream = redis.call('TYPE', KEYS[5]).ok
    local counts = redis.call('TYPE', KEYS[6]).ok
    if (stream ~= 'none' and stream ~= 'stream') or (counts ~= 'none' and counts ~= 'hash') then
        return 503
    end
    local aged = redis.call('XTRIM', KEYS[5], 'MINID', received-tonumber(ARGV[8]))
    redis.call('XADD', KEYS[5], '*', 'received', received, 'sample', ARGV[6])
    local trimmed = redis.call('XTRIM', KEYS[5], 'MAXLEN', ARGV[7])
    if aged > 0 then redis.call('HINCRBY', KEYS[6], 'expired', aged) end
    if trimmed > 0 then redis.call('HINCRBY', KEYS[6], 'trimmed', trimmed) end
end
-- Keep just the signed timestamp until it is too old to replay, even across a re-pin.
redis.call('SET', KEYS[4], ARGV[3], 'PXAT', sample+90000)
redis.call('HSET', KEYS[3], 'received', received, 'body', ARGV[5])
redis.call('PEXPIREAT', KEYS[3], math.min(received, sample)+90000)
return 204
"""

READ = """
if not redis.call('GET', KEYS[1]) then return nil end
return redis.call('HMGET', KEYS[2], 'received', 'body')
"""


@dataclass(frozen=True)
class Registration:
    miner: str
    executor: UUID

    @property
    def name(self) -> str:
        return f"{self.miner}:{self.executor}"


@dataclass(frozen=True)
class Received:
    registration: Registration
    received_at_ms: int
    report: Report


class ObservationStore:
    def __init__(self, redis: Redis, history_limit: int = 0):
        if not 0 <= history_limit <= 50_000:
            raise ValueError("invalid telemetry stream capacity")
        self.history_limit = history_limit
        self.redis = redis

    async def pin(self, registration: Registration, key: Ed25519PublicKey) -> None:
        # Only a trusted operator provisions the verified public key on the pilot copy.
        fingerprint = key_id(key)
        name = registration.name
        public = key.public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
        if not await self.redis.eval(
            PIN, 3, f"reports:key:{fingerprint}", f"reports:node:{name}", f"reports:latest:{name}",
            f"{name}:{public}", fingerprint
        ):
            raise ValueError("registration or key already pinned")

    async def revoke(self, registration: Registration, key: Ed25519PublicKey) -> bool:
        fingerprint = key_id(key)
        name = registration.name
        return bool(await self.redis.eval(
            REVOKE, 3, f"reports:key:{fingerprint}", f"reports:node:{name}", f"reports:latest:{name}", fingerprint
        ))

    async def accept(self, fingerprint: str, signature: bytes, origin: str, body: bytes) -> int:
        binding = await self.redis.get(f"reports:key:{fingerprint}")
        if not binding:
            return 403
        name, public, pinned_at = binding.decode().rsplit(":", 2)
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(public)).verify(signature, signing_bytes(origin, body))
        report = Report.model_validate_json(body)
        keys = [f"reports:key:{fingerprint}", f"reports:node:{name}", f"reports:latest:{name}",
                f"reports:last:{fingerprint}"]
        sample = b""
        if self.history_limit:
            sample = project(report, name)
            if len(sample) + 32 > MAX_EVENT_BYTES:
                return 413
            keys.extend([STREAM, COUNTERS])
        return await self.redis.eval(
            ACCEPT, len(keys), *keys, binding, fingerprint, report.measured_at_ms, pinned_at, body,
            sample, self.history_limit, MAX_AGE_MS,
        )

    async def latest(self, registration: Registration) -> Received | None:
        # One atomic, read-only operation for FAST and full-cycle comparisons.
        name = registration.name
        stored = await self.redis.eval_ro(READ, 2, f"reports:node:{name}", f"reports:latest:{name}")
        if not stored or stored[1] is None:
            return None
        received = int(stored[0])
        report = Report.model_validate_json(stored[1])
        if time.time_ns() // 1_000_000 >= min(received, report.measured_at_ms) + 90_000:
            return None
        return Received(registration, received, report)
