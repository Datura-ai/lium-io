"""One complete wave of verified public host keys, shared with the log-only receiver."""

import asyncio
import logging
from collections import defaultdict
from typing import TYPE_CHECKING, NamedTuple
from uuid import UUID

from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import load_ssh_public_key
from datura.telemetry import key_id
from redis.asyncio import Redis

if TYPE_CHECKING:
    from services.task.models import JobResult

logger = logging.getLogger(__name__)

REGISTRY = "telemetry:verified-hosts"
READER = "liumd-telemetry-reader"
REGISTRY_TTL_SECONDS = 3600


class VerifiedHost(NamedTuple):
    executor: UUID
    public_key: Ed25519PublicKey


def verified_bindings(
    wave: dict[str, list["JobResult"]], carried: frozenset[str] = frozenset()
) -> dict[str, str]:
    # Only one-to-one matches verified by this wave can identify a sender.
    by_key: dict[str, set[UUID]] = defaultdict(set)
    by_executor: dict[UUID, set[str]] = defaultdict(set)
    public_keys: dict[str, str] = {}
    excluded: set[UUID] = set()
    for results in wave.values():
        for result in results:
            if not result.ssh_host_key_verified:
                continue
            node = result.executor_info
            lines = (node.ssh_host_key or "").strip().splitlines()
            if len(lines) != 1 or not lines[0].startswith("ssh-ed25519 "):
                continue
            public = " ".join(lines[0].split()[:2])
            try:
                executor = UUID(str(node.uuid))
                key = load_ssh_public_key(public.encode())
            except (ValueError, UnsupportedAlgorithm):
                continue
            if not isinstance(key, Ed25519PublicKey) or not executor.int:
                continue
            fingerprint = key_id(key)
            by_key[fingerprint].add(executor)
            by_executor[executor].add(fingerprint)
            public_keys[fingerprint] = public
            if (
                not result.node_account_passed
                or result.carried_for_renter_gpu_reset
                or result.carried_for_rental_change
                or str(executor) in carried
            ):
                excluded.add(executor)

    bindings = {}
    for fingerprint, executors in by_key.items():
        if len(executors) == 1:
            executor = next(iter(executors))
            if executor not in excluded and len(by_executor[executor]) == 1:
                bindings[fingerprint] = f"{executor} {public_keys[fingerprint]}"
    if len(bindings) != len(by_key):
        logger.info("Excluded %d telemetry keys", len(by_key) - len(bindings))
    return bindings


class TelemetryRegistry:
    def __init__(self, redis: Redis):
        self.redis = redis

    async def publish(
        self, wave: dict[str, list["JobResult"]], password_hash: str, *, carried: frozenset[str] = frozenset()
    ) -> None:
        # A missed refresh must not hold up scoring or leave permanent credentials for a node.
        try:
            async with asyncio.timeout(2):
                bindings = await asyncio.to_thread(verified_bindings, wave, carried)
                # Redis can lose runtime ACLs on restart. Only the validator has permission to restore this reader.
                await self.redis.acl_setuser(
                    READER,
                    reset=True,
                    enabled=True,
                    hashed_passwords=["+" + password_hash],
                    commands=["+hget"],
                    keys=[REGISTRY],
                )
                async with self.redis.pipeline(transaction=True) as pipe:
                    pipe.delete(REGISTRY)
                    if bindings:
                        pipe.hset(REGISTRY, mapping=bindings)
                        pipe.expire(REGISTRY, REGISTRY_TTL_SECONDS)
                    await pipe.execute()
            logger.info("Published %d verified telemetry keys", len(bindings))
        except Exception as error:
            logger.error("Could not publish telemetry registry (%s)", type(error).__name__)

    async def lookup(self, fingerprint: str) -> VerifiedHost | None:
        # The request supplies only a fingerprint. The validator supplies both identity and key.
        binding = await self.redis.hget(REGISTRY, fingerprint)
        if not binding:
            return None
        executor, public = binding.split(b" ", 1)
        key = load_ssh_public_key(public)
        if not isinstance(key, Ed25519PublicKey) or key_id(key) != fingerprint:
            raise ValueError("Invalid telemetry registry entry")
        return VerifiedHost(UUID(executor.decode()), key)
