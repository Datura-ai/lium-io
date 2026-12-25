"""DAH-8886: who is checking a node right now, the wave or a recheck of the express lane."""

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
    RECHECK = "recheck"


@dataclass(eq=False)
class NodeCheckLease:
    executor_id: str
    miner_hotkey: str
    owner: CheckOwner
    # grows with every lease taken, so the later of two checks of a node has the larger one
    run_id: int
    yield_requested: asyncio.Event = field(default_factory=asyncio.Event)
    released: asyncio.Event = field(default_factory=asyncio.Event)


class NodeCheckLocks:
    """One check of a node at a time. The wave and the express lane run in one event loop and no method here
    awaits, so each one is atomic.

    A recheck holds a node alone. The wave may check one executor id for two miners at once (the duplicate pass
    needs both rows), never twice for one miner.
    """

    def __init__(self) -> None:
        self._leases_by_executor: dict[str, list[NodeCheckLease]] = {}
        self._run_ids = itertools.count(1)

    def take_for_wave(self, executor_id: str, miner_hotkey: str) -> NodeCheckLease | None:
        leases = self._leases_by_executor.get(executor_id, [])
        if any(lease.owner is CheckOwner.RECHECK or lease.miner_hotkey == miner_hotkey for lease in leases):
            return None
        return self._add_lease(executor_id, miner_hotkey, CheckOwner.WAVE)

    def take_for_recheck(self, executor_id: str, miner_hotkey: str) -> NodeCheckLease | None:
        if executor_id in self._leases_by_executor:
            return None
        return self._add_lease(executor_id, miner_hotkey, CheckOwner.RECHECK)

    def _add_lease(self, executor_id: str, miner_hotkey: str, owner: CheckOwner) -> NodeCheckLease:
        lease = NodeCheckLease(executor_id, miner_hotkey, owner, next(self._run_ids))
        self._leases_by_executor.setdefault(executor_id, []).append(lease)
        return lease

    def owner_of(self, executor_id: str) -> CheckOwner | None:
        leases = self._leases_by_executor.get(executor_id)
        return leases[0].owner if leases else None

    def is_checked_by_wave_for_another_miner(self, executor_id: str, miner_hotkey: str) -> bool:
        return any(
            lease.owner is CheckOwner.WAVE and lease.miner_hotkey != miner_hotkey
            for lease in self._leases_by_executor.get(executor_id, [])
        )

    def recheck_leases(self) -> list[NodeCheckLease]:
        return [
            leases[0] for leases in self._leases_by_executor.values() if leases[0].owner is CheckOwner.RECHECK
        ]

    def recheck_lease_of(self, executor_id: str) -> NodeCheckLease | None:
        leases = self._leases_by_executor.get(executor_id)
        return leases[0] if leases and leases[0].owner is CheckOwner.RECHECK else None

    def ask_wave_to_yield(self, executor_id: str, miner_hotkey: str) -> None:
        # only the check of the miner the recheck is for: another miner's copy has no recheck to wait for
        for lease in self._leases_by_executor.get(executor_id, []):
            if lease.owner is CheckOwner.WAVE and lease.miner_hotkey == miner_hotkey:
                lease.yield_requested.set()

    def cancel_wave_yield(self, executor_id: str) -> None:
        for lease in self._leases_by_executor.get(executor_id, []):
            lease.yield_requested.clear()

    def release(self, lease: NodeCheckLease) -> None:
        # by identity: a late release of an ended run never frees the lease of a newer one
        lease.released.set()
        leases = self._leases_by_executor.get(lease.executor_id, [])
        remaining = [held for held in leases if held is not lease]
        if remaining:
            self._leases_by_executor[lease.executor_id] = remaining
        else:
            self._leases_by_executor.pop(lease.executor_id, None)
