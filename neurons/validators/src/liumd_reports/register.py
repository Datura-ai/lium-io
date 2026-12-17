"""Operator-only registration for a disposable copy."""

import argparse
import asyncio
import os
from pathlib import Path
from uuid import UUID

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import load_ssh_public_key
from redis.asyncio import Redis

from .store import ObservationStore, Registration


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["pin", "revoke"])
    parser.add_argument("miner")
    parser.add_argument("executor", type=UUID)
    parser.add_argument("public_key", type=Path)
    args = parser.parse_args()
    key = load_ssh_public_key(args.public_key.read_bytes())
    if not isinstance(key, Ed25519PublicKey):
        parser.error("expected an Ed25519 host public key")
    registration = Registration(args.miner, args.executor)
    async with Redis.from_url(os.environ["LIUMD_REPORT_REDIS"]) as redis:
        store = ObservationStore(redis)
        if args.action == "pin":
            await store.pin(registration, key)
        elif not await store.revoke(registration, key):
            parser.error("no matching registration")


if __name__ == "__main__":
    asyncio.run(main())
