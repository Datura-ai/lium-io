"""Verified public host keys for the telemetry receiver, and the latest report it stored per executor."""

import asyncio
import logging
import time
from collections import defaultdict
from typing import TYPE_CHECKING, NamedTuple
from uuid import UUID

from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import load_ssh_public_key
from datura.telemetry import Report, key_id
from redis.asyncio import Redis

if TYPE_CHECKING:
    from services.task.models import JobResult

logger = logging.getLogger(__name__)

REGISTRY = "telemetry:verified-hosts"
READER = "liumd-telemetry-reader"
REGISTRY_TTL_SECONDS = 3600
LATEST_REPORT = "telemetry:latest:"
# keeps the last readings of a silent executor; their age is the part of this hour already spent
LATEST_REPORT_TTL_SECONDS = 3600
# three missed reports
FRESH_REPORT_SECONDS = 90


class VerifiedHost(NamedTuple):
    executor: UUID
    public_key: Ed25519PublicKey


class WaveHostKeys(NamedTuple):
    # fingerprint -> "<executor> <public key>", as the registry stores it
    verified_bindings: dict[str, str]
    executors_by_key: dict[str, set[UUID]]
    keys_by_executor: dict[UUID, set[str]]
    executors_of_other_accounts: set[UUID]

    def contradict(self, fingerprint: str, executor: UUID) -> bool:
        # a stored binding this wave disproved; an executor the wave did not read disproves nothing
        return (
            executor in self.executors_of_other_accounts
            or self.executors_by_key.get(fingerprint, {executor}) != {executor}
            or self.keys_by_executor.get(executor, {fingerprint}) != {fingerprint}
        )


def read_host_keys(
    wave: dict[str, list["JobResult"]], carried: frozenset[str] = frozenset()
) -> WaveHostKeys:
    # Only one-to-one matches verified by this wave can identify a sender.
    by_key: dict[str, set[UUID]] = defaultdict(set)
    by_executor: dict[UUID, set[str]] = defaultdict(set)
    public_keys: dict[str, str] = {}
    excluded: set[UUID] = set()
    of_other_accounts: set[UUID] = set()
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
            if result.node_account_mismatched:
                of_other_accounts.add(executor)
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
    return WaveHostKeys(bindings, by_key, by_executor, of_other_accounts)


def bound_executor(binding: str) -> UUID:
    return UUID(binding.split(" ", 1)[0])


def count_fresh_reports(remaining_ttls_ms: list[int]) -> int:
    # the age since we received the report: the host's own clock can be wrong
    oldest_fresh_ttl_ms = (LATEST_REPORT_TTL_SECONDS - FRESH_REPORT_SECONDS) * 1000
    return sum(ttl_ms >= oldest_fresh_ttl_ms for ttl_ms in remaining_ttls_ms)


def latest_report_key(executor: UUID | str) -> str:
    return f"{LATEST_REPORT}{executor}"


class TelemetryRegistry:
    def __init__(self, redis: Redis):
        self.redis = redis

    async def publish(
        self, wave: dict[str, list["JobResult"]], password_hash: str, *, carried: frozenset[str] = frozenset()
    ) -> None:
        # A missed refresh must not hold up scoring or leave permanent credentials for a node.
        try:
            async with asyncio.timeout(2):
                host_keys = await asyncio.to_thread(read_host_keys, wave, carried)
                verified = host_keys.verified_bindings
                # Redis can lose runtime ACLs on restart. Only the validator has permission to restore this reader.
                await self.redis.acl_setuser(
                    READER,
                    reset=True,
                    enabled=True,
                    hashed_passwords=["+" + password_hash],
                    commands=["+hget"],
                    keys=[REGISTRY],
                    # a selector, so the public receiver can never write the registry it trusts
                    selectors=[("+set", f"{LATEST_REPORT}*")],
                )
                stored = {
                    fingerprint.decode(): binding.decode()
                    for fingerprint, binding in (await self.redis.hgetall(REGISTRY)).items()
                }
                disproved = [
                    fingerprint
                    for fingerprint, binding in stored.items()
                    if fingerprint not in verified and host_keys.contradict(fingerprint, bound_executor(binding))
                ]
                # an executor this wave did not read keeps its key until the key's own hour ends
                kept = {
                    fingerprint: binding
                    for fingerprint, binding in stored.items()
                    if fingerprint not in verified and fingerprint not in disproved
                }
                async with self.redis.pipeline(transaction=True) as pipe:
                    if disproved:
                        pipe.hdel(REGISTRY, *disproved)
                    if kept:
                        # nx: only keys stored before keys had their own expiry
                        pipe.hexpire(REGISTRY, REGISTRY_TTL_SECONDS, *kept, nx=True)
                    if verified:
                        pipe.hset(REGISTRY, mapping=verified)
                        pipe.hexpire(REGISTRY, REGISTRY_TTL_SECONDS, *verified)
                        pipe.expire(REGISTRY, REGISTRY_TTL_SECONDS)
                    await pipe.execute()
                logger.info("Published %d verified telemetry keys, kept %d", len(verified), len(kept))
                executors = {bound_executor(binding) for binding in (kept | verified).values()}
                async with self.redis.pipeline(transaction=False) as pipe:
                    for executor in executors:
                        pipe.pttl(latest_report_key(executor))
                    fresh = count_fresh_reports(await pipe.execute())
                logger.info("%d of %d verified executors have a fresh report", fresh, len(executors))
        except Exception as error:
            logger.error("Telemetry registry update failed (%s)", type(error).__name__)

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

    async def save_latest_report(self, executor: UUID, report: bytes) -> None:
        await self.redis.set(latest_report_key(executor), report, ex=LATEST_REPORT_TTL_SECONDS)

    async def get_latest_report(self, executor: UUID) -> Report | None:
        # can be up to LATEST_REPORT_TTL_SECONDS old; measured_at_ms is the host's clock, which can be wrong
        report = await self.redis.get(latest_report_key(executor))
        return Report.model_validate_json(report) if report else None

    async def get_last_report_times(self) -> dict[str, float]:
        # when we received the last report of each registered executor that has one stored, on the monotonic clock
        executors = sorted({str(bound_executor(binding.decode())) for binding in await self.redis.hvals(REGISTRY)})
        read_at = time.monotonic()
        async with self.redis.pipeline(transaction=False) as pipe:
            for executor in executors:
                pipe.pttl(latest_report_key(executor))
            remaining_ttls_ms = await pipe.execute()
        return {
            executor: read_at - (LATEST_REPORT_TTL_SECONDS - ttl_ms / 1000)
            for executor, ttl_ms in zip(executors, remaining_ttls_ms, strict=True)
            if ttl_ms > 0
        }
