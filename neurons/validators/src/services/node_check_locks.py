"""DAH-8886: who is checking a node right now, the wave or the express lane."""

import asyncio
import itertools
from dataclasses import dataclass, field
from enum import StrEnum


@dataclass(frozen=True)
class NodeOfMiner:
    """Two miners can list one executor id, and the backend tells their nodes apart by hotkey."""

    miner_hotkey: str
    executor_id: str

    @classmethod
    def of(cls, miner_hotkey: str, executor_id: object) -> "NodeOfMiner":
        return cls(miner_hotkey, str(executor_id).lower())


class CheckOwner(StrEnum):
    WAVE = "wave"
    EXPRESS = "express"


@dataclass(eq=False)
class NodeCheckLease:
    node: NodeOfMiner
    owner: CheckOwner
    # grows with every lease, so the later of two checks of a node has the larger one
    run_id: int
    released: asyncio.Event = field(default_factory=asyncio.Event)


class NodeCheckLocks:
    """The wave and the express lane share one event loop and no method here awaits, so each one is atomic."""

    def __init__(self) -> None:
        self._leases_by_executor: dict[str, list[NodeCheckLease]] = {}
        self._run_ids = itertools.count(1)

    def lease_blocking_wave(self, node: NodeOfMiner) -> NodeCheckLease | None:
        # another miner's wave check of the same executor id does not block: the duplicate pass needs both rows
        for lease in self._leases_by_executor.get(node.executor_id, []):
            if lease.owner is CheckOwner.EXPRESS or lease.node == node:
                return lease
        return None

    def take(self, node: NodeOfMiner, owner: CheckOwner) -> NodeCheckLease:
        if self.lease_blocking_wave(node) if owner is CheckOwner.WAVE else self.is_held(node.executor_id):
            raise RuntimeError(f"{node} is already being checked")
        lease = NodeCheckLease(node, owner, next(self._run_ids))
        self._leases_by_executor.setdefault(node.executor_id, []).append(lease)
        return lease

    def is_held(self, executor_id: str) -> bool:
        return executor_id.lower() in self._leases_by_executor

    def is_held_by_express(self, executor_id: str) -> bool:
        return any(lease.owner is CheckOwner.EXPRESS for lease in self._leases_by_executor.get(executor_id.lower(), []))

    def express_leases(self) -> list[NodeCheckLease]:
        return [
            lease
            for leases in self._leases_by_executor.values()
            for lease in leases
            if lease.owner is CheckOwner.EXPRESS
        ]

    def release(self, lease: NodeCheckLease) -> None:
        # by identity: a late release of an ended run never frees the lease of a newer one
        lease.released.set()
        leases = self._leases_by_executor.get(lease.node.executor_id, [])
        still_held = [held for held in leases if held is not lease]
        if still_held:
            self._leases_by_executor[lease.node.executor_id] = still_held
        else:
            self._leases_by_executor.pop(lease.node.executor_id, None)
