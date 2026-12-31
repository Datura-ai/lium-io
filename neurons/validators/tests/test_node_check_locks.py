"""DAH-8886: one check of a node at a time, the wave's or the express lane's."""

import pytest
from services.node_check_locks import CheckOwner, NodeCheckLocks, NodeOfMiner

NODE_OF_A = NodeOfMiner.of("miner-a", "NODE")
NODE_OF_B = NodeOfMiner.of("miner-b", "node")


def test_a_later_check_has_a_larger_run_id() -> None:
    locks = NodeCheckLocks()
    first = locks.take(NODE_OF_A, CheckOwner.WAVE)
    locks.release(first)

    second = locks.take(NODE_OF_A, CheckOwner.EXPRESS)

    assert second.run_id > first.run_id


@pytest.mark.parametrize("express_node", [NODE_OF_A, NODE_OF_B], ids=["same-miner", "other-miner"])
def test_an_express_check_and_a_wave_check_of_one_executor_exclude_each_other(express_node: NodeOfMiner) -> None:
    locks = NodeCheckLocks()
    wave_lease = locks.take(NODE_OF_A, CheckOwner.WAVE)
    with pytest.raises(RuntimeError):
        locks.take(express_node, CheckOwner.EXPRESS)
    locks.release(wave_lease)

    express_lease = locks.take(express_node, CheckOwner.EXPRESS)

    assert locks.lease_blocking_wave(NODE_OF_A) is express_lease
    with pytest.raises(RuntimeError):
        locks.take(NODE_OF_A, CheckOwner.WAVE)


def test_the_wave_checks_one_executor_for_two_miners_at_once_but_once_per_miner() -> None:
    locks = NodeCheckLocks()
    lease_of_a = locks.take(NODE_OF_A, CheckOwner.WAVE)
    lease_of_b = locks.take(NODE_OF_B, CheckOwner.WAVE)

    assert locks.lease_blocking_wave(NODE_OF_A) is lease_of_a
    locks.release(lease_of_a)
    assert locks.is_held("node")  # the other miner's check still keeps the express lane off
    locks.release(lease_of_b)
    assert not locks.is_held("node")


def test_a_second_release_of_an_ended_check_does_not_free_the_next_checks_lock() -> None:
    locks = NodeCheckLocks()
    ended = locks.take(NODE_OF_A, CheckOwner.WAVE)
    locks.release(ended)
    running = locks.take(NODE_OF_A, CheckOwner.EXPRESS)

    locks.release(ended)

    assert locks.express_leases() == [running]
    assert ended.released.is_set() and not running.released.is_set()
