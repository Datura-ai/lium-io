"""DAH-8886: one check of a node at a time, the wave's or a recheck's."""

from services.node_check_locks import CheckOwner, NodeCheckLease, NodeCheckLocks


def test_a_recheck_holds_a_node_alone() -> None:
    locks = NodeCheckLocks()

    recheck_lease: NodeCheckLease | None = locks.take_for_recheck("node", "miner-a")

    assert recheck_lease is not None and locks.owner_of("node") is CheckOwner.RECHECK
    assert locks.take_for_recheck("node", "miner-a") is None
    assert locks.take_for_wave("node", "miner-a") is None


def test_a_recheck_cannot_take_a_node_the_wave_is_checking() -> None:
    locks = NodeCheckLocks()
    locks.take_for_wave("node", "miner-a")

    assert locks.take_for_recheck("node", "miner-a") is None
    assert locks.owner_of("node") is CheckOwner.WAVE


def test_the_wave_checks_one_node_for_two_miners_and_only_the_rechecked_miners_check_is_asked_to_yield() -> None:
    locks = NodeCheckLocks()

    first_miners_lease = locks.take_for_wave("node", "miner-a")
    second_miners_lease = locks.take_for_wave("node", "miner-b")
    locks.ask_wave_to_yield("node", "miner-a")

    assert locks.is_checked_by_wave_for_another_miner("node", "miner-a")
    assert first_miners_lease.yield_requested.is_set() and not second_miners_lease.yield_requested.is_set()


def test_the_wave_never_checks_one_node_twice_at_once_for_one_miner() -> None:
    locks = NodeCheckLocks()
    locks.take_for_wave("node", "miner-a")

    assert locks.take_for_wave("node", "miner-a") is None


def test_a_node_is_free_for_a_recheck_only_once_every_wave_lease_is_released() -> None:
    locks = NodeCheckLocks()
    first_miners_lease = locks.take_for_wave("node", "miner-a")
    second_miners_lease = locks.take_for_wave("node", "miner-b")

    locks.release(first_miners_lease)
    taken_while_one_wave_lease_is_left = locks.take_for_recheck("node", "miner-a")
    locks.release(second_miners_lease)
    taken_once_free = locks.take_for_recheck("node", "miner-a")

    assert taken_while_one_wave_lease_is_left is None
    assert taken_once_free is not None


def test_a_late_release_of_an_ended_check_does_not_free_the_next_checks_lease() -> None:
    locks = NodeCheckLocks()
    ended_wave_lease = locks.take_for_wave("node", "miner-a")
    locks.release(ended_wave_lease)
    recheck_lease = locks.take_for_recheck("node", "miner-a")

    locks.release(ended_wave_lease)

    assert locks.recheck_leases() == [recheck_lease]
    assert recheck_lease.run_id > ended_wave_lease.run_id


def test_a_cancelled_yield_request_lets_every_wave_check_of_the_node_run_to_its_end() -> None:
    locks = NodeCheckLocks()
    first_miners_lease = locks.take_for_wave("node", "miner-a")
    locks.take_for_wave("node", "miner-b")
    locks.ask_wave_to_yield("node", "miner-a")

    locks.cancel_wave_yield("node")

    assert not first_miners_lease.yield_requested.is_set()
